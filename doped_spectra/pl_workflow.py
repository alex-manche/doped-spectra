"""The photoluminescence workflow behind ``spec pl``: what is written for a
transition, and how a finished directory becomes a 1D model, Huang-Rhys
factors and a lineshape. The physics is elsewhere:

- ``photoluminescence.py``: the 1D model (sampled path, four points);
- ``dscf.py``: constrained occupations on VASP, in stages;
- ``lineshape.py``: the multi-phonon lineshape;
- ``embedding.py``: defect phonons in a larger cell.

Three kinds of directory are parsed, told apart by their manifest:

- ``cc_manifest.yaml``: the sampled path of
  ``photoluminescence.generate_cc_calculation`` (1D only);
- ``dscf_manifest.yaml``: an internal transition by Delta-SCF (``dscf.py``);
- ``pl_manifest.yaml``: a transition between two charge states, written by
  ``generate_charge_transition`` here.

A transition between charge states needs no Delta-SCF. The two geometries
are the two relaxed charge states doped already has, and the only new
runs are the cross statics: ``Ag_star`` (the initial charge state at the
final state's geometry) and ``Ae`` (the final charge state at the initial
state's). "Excited" is the state before the emission, "ground" the state
after. Energies of different charge states are never subtracted: the
zero-phonon line is doped's transition level against the band edge
(``from_doped.charge_transition``), or a number the user gives and
answers for.

The two relaxed points can come from doped's own supercell energies or
from two more statics (``all_four=True``). The first is free and assumes
the new statics run with the settings of the old relaxations; the second
costs two runs and assumes nothing. The manifest says which.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Kpoints, Poscar

from ._convergence import require_scf_converged, scf_gate
from ._files import copy_potcar_if_needed, poscar_sha256
from ._manifest import read_manifest
from .inputs import cc_static_incar

__all__ = [
    "PL_MANIFEST",
    "generate_charge_transition",
    "generate_final_state_phonons",
    "transition_kind",
    "parse_four_points",
    "load_modes",
    "huang_rhys",
    "embed_multiples",
    "run_settings",
    "check_consistent_settings",
    "static_directories",
]

PL_MANIFEST = "pl_manifest.yaml"
_SCHEMA = 1
_POINTS = ("Ag", "Ag_star", "Ae_star", "Ae")
_WHAT = {
    "Ag": "ground (final) charge state, its own geometry",
    "Ag_star": "excited (initial) charge state, ground geometry",
    "Ae_star": "excited (initial) charge state, its own geometry",
    "Ae": "ground (final) charge state, excited geometry",
}
# Tags that may differ between the two charge states' INCARs: the electron
# count and what follows from it.
_STATE_TAGS = ("NELECT", "NUPDOWN", "MAGMOM")
_ENERGY_SOURCE = "doped DefectEntry.sc_entry.energy (the relaxation's own supercell energy)"


def _settings_differences(ground: dict, excited: dict) -> dict:
    keys = (set(ground) | set(excited)) - set(_STATE_TAGS)
    return {key: [ground.get(key), excited.get(key)] for key in sorted(keys)
            if str(ground.get(key)) != str(excited.get(key))}


def generate_charge_transition(
    ground_structure: Structure,
    excited_structure: Structure,
    output_dir: str | Path,
    *,
    ground_incar_settings: dict | None = None,
    excited_incar_settings: dict | None = None,
    kpoints: Kpoints | None = None,
    potcar_path: str | Path | None = None,
    zpl: dict | None = None,
    relaxed_energies: dict | None = None,
    all_four: bool = False,
    labels: dict | None = None,
    reorient: bool = True,
    defect_frac_coords=None,
    level_of_theory: str | None = None,
) -> dict:
    """Write the statics of a transition between two charge states, and
    ``pl_manifest.yaml``.

    ``ground_structure`` and ``excited_structure`` are the relaxed cells of
    the final and initial charge states, same cell and atom order.
    ``*_incar_settings`` hold each state's NELECT (and NUPDOWN); every
    other tag must be the same in both, or the four energies are not on
    one footing, and that is refused.

    Written: ``Ag_star`` and ``Ae``; with ``all_four``, ``Ag`` and
    ``Ae_star`` too. Without it ``relaxed_energies`` must give
    ``{"Ag": eV, "Ae_star": eV}`` from the relaxations themselves.
    ``zpl`` is ``from_doped.charge_transition``'s record, or ``None`` when
    the zero-phonon line will be given at parse time.
    ``defect_frac_coords``, in the ground cell, is kept for the parse.

    ``reorient``: two relaxations parsed by doped need not list their atoms
    in the same order or the same periodic image. The excited cell is
    first re-indexed onto the ground one with doped's
    ``orient_s2_like_s1``, as ``photoluminescence.delta_Q`` does; the
    statics are written from the result, so every later array is in one
    order. The manifest records the largest displacement before and after.
    """
    from .photoluminescence import _require_doped, displacement_vectors

    def largest(a, b):
        try:
            return float(np.linalg.norm(displacement_vectors(a, b), axis=1).max())
        except ValueError:
            return None

    as_given = largest(ground_structure, excited_structure)
    if reorient:
        _require_doped()
        from doped.utils.configurations import orient_s2_like_s1

        excited_structure = orient_s2_like_s1(ground_structure, excited_structure)
    try:
        matched = float(np.linalg.norm(displacement_vectors(ground_structure, excited_structure), axis=1).max())
    except ValueError as exc:
        raise ValueError(f"The two charge states cannot be compared atom by atom: {exc}") from exc
    ground_settings, excited_settings = dict(ground_incar_settings or {}), dict(excited_incar_settings or {})
    differences = _settings_differences(ground_settings, excited_settings)
    if differences:
        listed = "; ".join(f"{key}: {a} (ground) against {b} (excited)" for key, (a, b) in differences.items())
        raise ValueError(
            f"The two charge states would run with different settings ({listed}). Apart from the electron "
            "count and the moment they must be the same calculation: set the tag for both."
        )
    for name, settings in (("ground", ground_settings), ("excited", excited_settings)):
        if "NELECT" not in settings:
            raise ValueError(
                f"No NELECT for the {name} state. The two states differ by one electron and nothing else, so "
                "each static needs its count explicitly (the doped route sets it from the entry's charge)."
            )
    if abs(abs(float(ground_settings["NELECT"]) - float(excited_settings["NELECT"])) - 1.0) > 1e-6:
        raise ValueError(
            f"NELECT is {ground_settings['NELECT']} for the ground state and {excited_settings['NELECT']} for "
            "the excited one: a band-edge transition changes it by exactly one."
        )
    if not all_four:
        missing = [name for name in ("Ag", "Ae_star") if name not in (relaxed_energies or {})]
        if missing:
            raise ValueError(
                f"No energy for {', '.join(missing)}: give relaxed_energies, or all_four=True to run them as statics."
            )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    kpts = kpoints if kpoints is not None else Kpoints.gamma_automatic((1, 1, 1))
    static = {"LORBIT": 11}
    geometry = {"Ag": ground_structure, "Ag_star": ground_structure, "Ae_star": excited_structure,
                "Ae": excited_structure}
    settings_of = {"Ag": ground_settings, "Ae": ground_settings, "Ag_star": excited_settings,
                   "Ae_star": excited_settings}
    points: dict = {}
    for name in _POINTS:
        record = {"what": _WHAT[name], "poscar_sha256": poscar_sha256(geometry[name]),
                  "nelect": float(settings_of[name]["NELECT"])}
        if all_four or name in ("Ag_star", "Ae"):
            directory = output_dir / name
            directory.mkdir(parents=True, exist_ok=True)
            Poscar(geometry[name]).write_file(directory / "POSCAR")
            cc_static_incar(user_incar_settings={**static, **settings_of[name]}).write_file(directory / "INCAR")
            kpts.write_file(directory / "KPOINTS")
            if potcar_path is not None:
                copy_potcar_if_needed(potcar_path, directory / "POTCAR")
            record["dir"] = name
        else:
            record["energy_eV"] = float(relaxed_energies[name])
            record["energy_source"] = (relaxed_energies or {}).get("source", _ENERGY_SOURCE)
        points[name] = record
    Poscar(ground_structure).write_file(output_dir / "POSCAR_ground")
    Poscar(excited_structure).write_file(output_dir / "POSCAR_excited")

    import yaml

    manifest = {
        "schema_version": _SCHEMA,
        "provenance": {
            "generated_by": "doped_spectra.pl_workflow.generate_charge_transition",
            "transition": "charge",
            "convention": "excited = before the emission, ground = after it",
            "labels": labels or {},
            "defect_frac_coords": None if defect_frac_coords is None else [float(c) for c in defect_frac_coords],
            "level_of_theory": level_of_theory,
            "all_four_statics": bool(all_four),
            "excited_reoriented_onto_ground": bool(reorient),
            "largest_displacement_ang": {"as_given": as_given, "used": matched},
            "ground_poscar_sha256": poscar_sha256(ground_structure),
            "excited_poscar_sha256": poscar_sha256(excited_structure),
            "zpl": zpl,
            "ground_incar_settings": {key: str(value) for key, value in ground_settings.items()},
            "excited_incar_settings": {key: str(value) for key, value in excited_settings.items()},
        },
        "points": points,
    }
    manifest_path = output_dir / PL_MANIFEST
    with open(manifest_path, "w") as handle:
        yaml.safe_dump(manifest, handle, sort_keys=False)
    return {"output_dir": output_dir, "manifest_path": manifest_path, "largest_displacement_ang": matched,
            "excited_structure": excited_structure,
            "stage_dirs": [output_dir / record["dir"] for record in points.values() if "dir" in record]}


def generate_final_state_phonons(
    structure: Structure,
    output_dir: str | Path,
    *,
    incar_settings: dict | None = None,
    kpoints: Kpoints | None = None,
    potcar_path: str | Path | None = None,
    displace_within: float | None = None,
    defect_frac_coords=None,
    distance: float = 0.01,
) -> dict:
    """Displacement runs for the phonons of the final electronic state, in
    ``output_dir``: the IR setup (``ir.generate_ir_calculation``), full or
    ``displace_within`` a radius, without its Born-charge step, which a
    lineshape does not use.

    ``structure`` must be the relaxed geometry of the final state, and
    ``incar_settings`` that state's (its NELECT).
    """
    from . import ir

    info = ir.generate_ir_calculation(
        structure, output_dir, distance=distance, phonon_incar_settings=incar_settings or None,
        born_incar_settings=incar_settings or None, kpoints=kpoints, potcar_path=potcar_path,
        displace_within=displace_within, defect_frac_coords=defect_frac_coords,
    )
    born = info.get("born_charges_dir")
    if born is not None and Path(born).is_dir():
        shutil.rmtree(born)
        info["born_charges_dir"] = None
    return info


# ---------------------------------------------------------------------------
# Parse
# ---------------------------------------------------------------------------


def transition_kind(root: str | Path) -> str:
    """``"path"``, ``"dscf"`` or ``"charge"``, from the manifest in ``root``."""
    root = Path(root)
    found = [kind for kind, name in (("path", "cc_manifest.yaml"), ("dscf", "dscf_manifest.yaml"),
                                     ("charge", PL_MANIFEST)) if (root / name).exists()]
    if len(found) != 1:
        raise FileNotFoundError(
            f"{root} holds {'no' if not found else 'more than one'} photoluminescence manifest "
            "(cc_manifest.yaml, dscf_manifest.yaml or pl_manifest.yaml). Run 'spec pl setup' first, one "
            "transition per directory."
        )
    return found[0]


def _parse_charge(root: Path, e_zpl, zpl_source, defect_frac_coords, allow_unconverged) -> dict:
    from . import dscf
    from . import photoluminescence as pl

    manifest = read_manifest(root / PL_MANIFEST, _SCHEMA)
    provenance, points = manifest["provenance"], manifest["points"]
    if defect_frac_coords is None:
        defect_frac_coords = provenance.get("defect_frac_coords")
    ground = Structure.from_file(root / "POSCAR_ground")
    excited = Structure.from_file(root / "POSCAR_excited")
    if (poscar_sha256(ground), poscar_sha256(excited)) != (provenance["ground_poscar_sha256"],
                                                          provenance["excited_poscar_sha256"]):
        raise ValueError(f"{root}: POSCAR_ground or POSCAR_excited is not the geometry the setup wrote.")

    run_dirs = [root / record["dir"] for record in points.values() if "dir" in record]
    with scf_gate(allow_unconverged) as gate:
        require_scf_converged(run_dirs, what="photoluminescence statics")
    energies, sources, forces, checks = {}, {}, {}, {}
    for name, record in points.items():
        if "dir" not in record:
            energies[name], sources[name] = record["energy_eV"], record["energy_source"]
            continue
        directory = root / record["dir"]
        written = Structure.from_file(directory / "POSCAR")
        if poscar_sha256(written) != record["poscar_sha256"]:
            raise ValueError(f"{directory / 'POSCAR'} is not the geometry the setup wrote.")
        run = dscf.read_outcar_run(dscf._require_outcar(directory))
        if abs(run.nelect - record["nelect"]) > 1e-6:
            raise ValueError(
                f"{name}: VASP ran with NELECT = {run.nelect:g}, and the setup wrote {record['nelect']:g} for "
                f"this point ({record['what']}). It is the wrong charge state."
            )
        last = run.steps[-1]
        if (np.abs(last.occupations - np.round(last.occupations)) > 1e-3).any():
            raise ValueError(
                f"{name}: partially occupied levels. The energy is not that of one electronic configuration; "
                "lower SIGMA or fix the occupations."
            )
        energies[name], sources[name], forces[name] = last.energy, str(run.path), last.forces
        checks[name] = {"nelect": run.nelect, "nbands": run.nbands, "ispin": run.ispin}

    zpl = provenance.get("zpl")
    if e_zpl is not None:
        if not zpl_source:
            raise ValueError("A zero-phonon line given by hand needs its source, for the record.")
        zpl_value, zpl_from = float(e_zpl), zpl_source
    elif zpl:
        zpl_value, zpl_from = zpl["E_ZPL_eV"], zpl["zpl_source"]
    else:
        raise ValueError(
            "This transition was set up without a zero-phonon line (no DefectThermodynamics). Give it: "
            "--e-zpl EV, the transition level measured from the band edge the carrier comes from."
        )
    four = pl.FourPoints(
        ground_structure=ground, excited_structure=excited, E_Ag=energies["Ag"], E_Ag_star=energies["Ag_star"],
        E_Ae_star=energies["Ae_star"], E_Ae=energies["Ae"], forces_Ag_star=forces.get("Ag_star"),
        forces_Ae=forces.get("Ae"), transition="charge", E_ZPL=zpl_value, zpl_source=zpl_from,
    )
    metadata = {
        "technique": "photoluminescence",
        "transition": "charge",
        "labels": provenance.get("labels", {}),
        "defect_frac_coords": defect_frac_coords,
        "energy": "energy(sigma->0) of each OUTCAR's last ionic step, or as stated per point",
        "energies_eV": energies,
        "sources": sources,
        "all_four_statics": provenance["all_four_statics"],
        "ground_poscar_sha256": provenance["ground_poscar_sha256"],
        "excited_poscar_sha256": provenance["excited_poscar_sha256"],
        "nelect": {name: record["nelect"] for name, record in points.items()},
        "zpl": zpl if e_zpl is None else {"E_ZPL_eV": zpl_value, "zpl_source": zpl_from},
        "mass_table": pl.MASS_TABLE,
        "approximations": [
            "the free carrier is outside the cell, at its band edge (Alkauskas et al. 2012)",
            "1D model: one effective mode along the line between the two geometries, harmonic",
        ],
        **gate.provenance(),
    }
    return {"four_points": four, "model": pl.four_point_model(four, defect_frac_coords=defect_frac_coords),
            "checks": checks, "metadata": metadata}


def parse_four_points(
    root: str | Path,
    *,
    e_zpl: float | None = None,
    zpl_source: str | None = None,
    defect_frac_coords=None,
    radius: float | None = None,
    allow_state_mismatch: bool = False,
    allow_unconverged: bool = False,
) -> dict:
    """The four points and the 1D model of a ``dscf`` or ``charge``
    directory: ``four_points``, ``model``, ``checks``, ``metadata``.

    ``e_zpl`` (with ``zpl_source``) is for a charge transition set up
    without a ``DefectThermodynamics``; for Delta-SCF the four energies
    give it. ``radius`` and ``allow_state_mismatch`` go to the Delta-SCF
    state checks (``dscf.parse_dscf_calculation``).
    """
    root = Path(root)
    kind = transition_kind(root)
    if kind == "path":
        raise ValueError(
            f"{root} is a sampled path (cc_manifest.yaml): it has no four points. Parse it with the 1D model."
        )
    if kind == "dscf":
        from . import dscf

        if e_zpl is not None:
            raise ValueError("A Delta-SCF transition gives its own zero-phonon line; leave --e-zpl out.")
        return dscf.parse_dscf_calculation(
            root, defect_frac_coords=defect_frac_coords if radius is not None else None, radius=radius,
            allow_state_mismatch=allow_state_mismatch, allow_unconverged=allow_unconverged)
    return _parse_charge(root, e_zpl, zpl_source, defect_frac_coords, allow_unconverged)


def static_directories(root: str | Path) -> dict:
    """``{point: directory}`` of the statics a ``dscf`` or ``charge``
    directory holds, for ``check_consistent_settings``."""
    root = Path(root)
    # The ground state's statics first: the first run is the reference of the comparison.
    return {name: root / name for name in ("Ae", "Ag", "Ag_star", "Ae_star") if (root / name / "INCAR").exists()}


def embed_multiples(n_defect_atoms: int, *, into=None, atoms: int | None = None) -> tuple[int, int, int]:
    """The target cell in defect cells: ``into`` as given, or the smallest
    n x n x n holding at least ``atoms`` atoms."""
    if (into is None) == (atoms is None):
        raise ValueError("Give the target as multiples of the defect cell or as a number of atoms, one of them.")
    if into is not None:
        multiples = tuple(int(n) for n in into)
        if len(multiples) != 3 or min(multiples) < 1:
            raise ValueError(f"The target must be three positive multiples of the defect cell, got {into!r}.")
        return multiples
    n = 1
    while n**3 * n_defect_atoms < atoms:
        n += 1
    return (n, n, n)


def load_modes(
    phonons_dir: str | Path,
    *,
    bulk_phonons=None,
    multiples: tuple[int, int, int] | None = None,
    radii: tuple[float, float | None] | None = None,
    defect_frac_coords=None,
    pair_rule: str | None = None,
    max_atoms: int | None = None,
    allow_unconverged: bool = False,
) -> dict:
    """Gamma modes for a lineshape from an IR-style directory of the final
    electronic state: ``modes`` (``lineshape.PhononModes``), ``embedded``
    (``embedding.EmbeddedPhonons`` or ``None``) and ``record``.

    - A full finite-displacement or DFPT directory alone: its own modes.
    - With ``bulk_phonons`` and ``multiples``: embedded in the target cell
      (``radii = (R_d, R_b)``, both needed in a larger cell unless R_d is
      below a quarter of the defect cell's width).
    - A ``--displace-within`` directory has force constants near the
      defect only, so it needs ``bulk_phonons``; in its own cell
      (``multiples`` (1, 1, 1) or ``None``) that is the hybrid Hessian.
    """
    from . import embedding, ir, lineshape
    from .phonons import phonopy_to_pmg

    phonons_dir = Path(phonons_dir)
    if not phonons_dir.is_dir():
        raise FileNotFoundError(
            f"{phonons_dir} is not a directory. The multi-phonon model needs the phonons of the final state: "
            "'spec pl setup --phonons defect', run, then parse again (or --phonons-dir)."
        )
    partial = ir.is_partial_hessian_directory(phonons_dir)
    same_cell = multiples is None or tuple(multiples) == (1, 1, 1)
    with scf_gate(allow_unconverged) as gate:
        source = ir._partial_hessian_rows(phonons_dir) if partial else ir._mode_phonon(
            phonons_dir, write_force_sets=False)[0]
        if partial and bulk_phonons is None:
            raise ValueError(
                f"{phonons_dir} is a --displace-within calculation: it has force constants for the atoms near the "
                "defect only. Give --bulk-phonons DIR to describe the rest."
            )
        if bulk_phonons is None and not same_cell:
            raise ValueError("Embedding in a larger cell needs the bulk force constants: --bulk-phonons DIR.")
        if bulk_phonons is None:
            structure = phonopy_to_pmg(source.supercell)
            modes = lineshape.PhononModes.from_phonopy(source, source=f"{phonons_dir}: its own force constants")
            return {"modes": modes, "embedded": None,
                    "record": {"phonons_dir": str(phonons_dir.resolve()), "embedded": False,
                               "phonon_atoms": len(structure), **gate.provenance()}}
        if defect_frac_coords is None:
            raise ValueError("Embedding measures its radii from the defect: give --defect-frac-coords.")
        if radii is None or radii[0] is None:
            if not partial:
                raise ValueError("Embedding needs --radii R_d [R_b]: within R_d of the defect the defect cell's "
                                 "force constants are used, bulk ones elsewhere.")
            radii = (source.radius, None if radii is None else radii[1])
        rule = pair_rule or ("either" if same_cell else "both")
        embedded = embedding.embed_force_constants(
            source, bulk_phonons, defect_frac_coords, r_defect=radii[0], r_bulk=radii[1],
            target=multiples or (1, 1, 1), pair_rule=rule,
            **({"max_atoms": max_atoms} if max_atoms is not None else {}),
        )
    modes = lineshape.PhononModes.from_phonopy(
        embedded.phonon, source=f"{phonons_dir} embedded with {embedded.record.get('bulk_fc')}")
    record = {"phonons_dir": str(phonons_dir.resolve()), "embedded": True, "phonon_atoms": len(modes.structure),
              **{key: value for key, value in embedded.record.items()}, **gate.provenance()}
    return {"modes": modes, "embedded": embedded, "record": record}


def huang_rhys(
    parsed: dict,
    loaded: dict,
    *,
    process: str = "emission",
    route: str | None = None,
    defect_frac_coords=None,
    equal_mode_approximation: bool = False,
    allow_soft_modes: bool = False,
    geometry_tolerance: float = 0.3,
) -> dict:
    """Partial Huang-Rhys factors (``lineshape.huang_rhys_factors``) from a
    parsed transition and loaded modes.

    The phonons are those of the final state of an emission, so they must
    sit at the ground geometry; the mapping is made against it and its
    largest residual recorded. ``route``: ``"displacement"`` (the phonon
    cell must be the transition's cell) or ``"force"``; by default
    displacements in the same cell and forces in a larger one. In the same
    cell both are computed and compared whichever is chosen.

    Absorption needs the excited state's phonons; with these (ground-state)
    ones it is the equal-mode approximation and must be asked for.
    """
    from . import lineshape

    if process not in ("emission", "absorption"):
        raise ValueError(f"process must be 'emission' or 'absorption', got {process!r}")
    if process == "absorption" and not equal_mode_approximation:
        raise ValueError(
            "Absorption ends in the excited state, and 'spec pl' prepares the phonons of the ground state only. "
            "With them it is the equal-mode approximation: pass --equal-mode-approximation; it is recorded."
        )
    four, model, modes, embedded = parsed["four_points"], parsed["model"], loaded["modes"], loaded["embedded"]
    if embedded is not None:
        mapping = embedded.mapping()
        placed = embedded.structure
        difference = (placed.cart_coords[mapping["indices"]]
                      - placed.lattice.get_cartesian_coords(embedded.defect_frac_coords)
                      - _offsets(four.ground_structure, defect_frac_coords))
        # Modulo the defect cell: an atom half a cell from the defect may have taken the other image.
        cell = four.ground_structure.lattice
        wrapped = cell.get_fractional_coords(difference)
        residual = float(np.linalg.norm(cell.get_cartesian_coords(wrapped - np.rint(wrapped)), axis=1).max())
        if residual > geometry_tolerance:
            raise ValueError(
                f"The phonon calculation's geometry is up to {residual:.2f} A from the ground-state geometry of "
                "the transition. The phonons must be those of the final state at its relaxed geometry."
            )
        mapping = {**mapping, "max_residual": residual, "tolerance": geometry_tolerance}
    else:
        mapping = lineshape.map_onto_phonon_cell(four.ground_structure, modes.structure, tolerance=geometry_tolerance)
    same_cell = mapping["same_cell"]
    if route is None:
        route = "displacement" if same_cell else "force"
    if route not in ("displacement", "force"):
        raise ValueError(f"route must be 'displacement' or 'force', got {route!r}")
    if route == "displacement" and not same_cell:
        raise ValueError(
            "Displacements can be used only when the phonon cell is the Delta-SCF cell: in a larger cell the "
            "displacement field of the small cell is not that of the isolated defect. Use the force route."
        )
    if process == "emission":
        forces, forces_at, e_fc = four.forces_Ae, "Ae", model["E_FC_g_eV"]
    else:
        forces, forces_at, e_fc = four.forces_Ag_star, "Ag_star", model["E_FC_e_eV"]
    if forces is None and (route == "force" or not same_cell):
        raise ValueError(
            f"The force route needs the forces at point {forces_at}, and this transition has none (its energy "
            "came from the relaxation's record, not from a static). Set up with --all-four, or use the "
            "displacement route in the transition's own cell."
        )
    common = dict(mapping=mapping, allow_soft_modes=allow_soft_modes,
                  e_fc_eV=e_fc if same_cell else None)
    delta_r = model["delta_R_vectors"] if same_cell else None
    if route == "displacement":
        factors = lineshape.huang_rhys_factors(modes, delta_R=delta_r, forces=forces,
                                               forces_at=forces_at if forces is not None else None, **common)
    else:
        factors = lineshape.huang_rhys_factors(modes, forces=forces, forces_at=forces_at, **common)
        if delta_r is not None:
            both = lineshape.huang_rhys_factors(modes, delta_R=delta_r, forces=forces, forces_at=forces_at, **common)
            factors["routes"] = both["routes"]
    if not same_cell:
        factors["harmonic_identity"]["note"] = (
            "not compared with the four-point E_FC: in a larger cell the sum covers modes the small cell lacks"
        )
        factors["harmonic_identity"]["E_FC_four_point_eV"] = float(e_fc)
    factors["process"] = process
    factors["equal_mode_approximation"] = bool(equal_mode_approximation)
    return factors


def _offsets(structure: Structure, defect_frac_coords) -> np.ndarray:
    lattice = structure.lattice
    centre = np.asarray(defect_frac_coords, dtype=float)
    out = np.empty((len(structure), 3))
    for i, site in enumerate(structure):
        _, image = lattice.get_distance_and_image(centre, site.frac_coords)
        out[i] = lattice.get_cartesian_coords(site.frac_coords + image - centre)
    return out


# ---------------------------------------------------------------------------
# One level of theory for everything that is combined
# ---------------------------------------------------------------------------


def _representative_run(directory: Path) -> Path:
    """A run of ``directory`` to read settings from: the directory itself
    when it holds an INCAR or a vasprun.xml, else its first such
    subdirectory (a displacement run of an IR root)."""
    def usable(path: Path) -> bool:
        return (path / "INCAR").exists() or any((path / name).exists() for name in ("vasprun.xml", "vasprun.xml.gz"))

    if usable(directory):
        return directory
    # An IR root: its displacement runs are the phonons. Any other subfolder (a Born-charge donor at
    # another NUPDOWN, a test, a reference) is another calculation, and is not read for them.
    for layout in ("phonon_displacements", "displacements"):
        runs = sorted(p for p in (directory / layout).glob("*") if p.is_dir() and usable(p))
        if runs:
            return runs[0]
    if (directory / "ir_manifest.yaml").exists() or (directory / "partial_hessian.yaml").exists():
        raise FileNotFoundError(
            f"{directory} is an IR setup, but none of its displacement runs has an INCAR or vasprun.xml to read the "
            "settings from."
        )
    for candidate in sorted(p for p in directory.rglob("*") if p.is_dir()):
        if usable(candidate):
            return candidate
    raise FileNotFoundError(f"{directory}: no INCAR or vasprun.xml to read the calculation's settings from.")


def run_settings(directory: str | Path) -> dict:
    """What decides whether two runs may be combined: functional and
    Hubbard U (``backends.mlip.run_level``), ENCUT, ISPIN, whether a moment
    was set, and the POTCAR TITEL of each element when a POTCAR is there."""
    from .backends import mlip
    from .from_doped import _potcar_element, potcar_titels

    run = _representative_run(Path(directory))
    if (run / "INCAR").exists() and (run / "POSCAR").exists():
        from pymatgen.io.vasp.inputs import Incar

        incar = {str(k).upper(): v for k, v in Incar.from_file(run / "INCAR").items()}
    else:
        vasprun = run / "vasprun.xml"
        incar, _ = mlip._vasprun_incar_and_species(vasprun)
        incar = {str(k).upper(): v for k, v in incar.items()}
    level = mlip.run_level(run)

    def numbers(value) -> list[float]:
        if value is None:
            return []
        items = value if isinstance(value, (list, tuple)) else str(value).replace("*", " ").split()
        out = []
        for item in items:
            try:
                out.append(float(item))
            except (TypeError, ValueError):
                pass
        return out

    ispin = int(float(str(incar.get("ISPIN", 1)).split()[0]))
    moment = ispin == 2 and (any(abs(m) > 1e-6 for m in numbers(incar.get("MAGMOM")))
                             or any(abs(m) > 1e-6 for m in numbers(incar.get("NUPDOWN"))))
    potcar = None
    if (run / "POTCAR").exists():
        potcar = {_potcar_element(titel): titel for titel in potcar_titels(run / "POTCAR")}
    encut = numbers(incar.get("ENCUT"))
    return {"read_from": str(run), "functional": level["functional"], "hubbard_u": level["hubbard_u"],
            "encut_eV": encut[0] if encut else None, "ispin": ispin, "moment_set": bool(moment), "potcar": potcar}


def check_consistent_settings(runs: dict, *, spin_settings_equivalent: bool = False,
                              spin_exempt: tuple = ("Ag_star", "Ae_star")) -> dict:
    """Refuse to combine runs at different levels of theory.

    ``runs`` maps a label ("statics", "defect phonons", "bulk phonons",
    ...) to a directory. The first is the reference. Refused, each with
    what to do: another functional, another U on an element both have,
    another ENCUT (a missing ENCUT is the POTCAR's default and is not
    assumed equal to anything), another POTCAR for an element both have.

    ISPIN, or a moment set in one and not the other, is refused too,
    unless ``spin_settings_equivalent`` says the two were shown to give the
    same forces (the check of the validation brief): then it is recorded.
    The runs labelled in ``spin_exempt`` are left out of that comparison:
    the excited-state statics are another electronic state by design
    (another electron count, or constrained occupations), and what must
    agree in spin treatment is the ground state's static, its phonons and
    the bulk's.
    Returns the record: every run's settings and what was not compared.
    """
    settings = {label: run_settings(directory) for label, directory in runs.items()}
    (reference_label, reference), *others = settings.items()
    not_compared: list[str] = []
    spin_differences: list[str] = []
    for label, other in others:
        pair = f"{reference_label} ({reference['read_from']}) and {label} ({other['read_from']})"
        if other["functional"] != reference["functional"]:
            raise ValueError(
                f"{pair} use different functionals: {reference['functional']} and {other['functional']}. Energies, "
                "forces and force constants of two functionals do not belong to one potential-energy surface."
            )
        for element in sorted(set(reference["hubbard_u"]) | set(other["hubbard_u"])):
            in_both = reference["potcar"] is None or other["potcar"] is None or (
                element in reference["potcar"] and element in other["potcar"])
            a, b = reference["hubbard_u"].get(element, 0.0), other["hubbard_u"].get(element, 0.0)
            if in_both and abs(a - b) > 1e-6:
                raise ValueError(f"{pair} use different U on {element}: {a:g} and {b:g} eV.")
        if reference["encut_eV"] is None or other["encut_eV"] is None:
            if reference["encut_eV"] != other["encut_eV"]:
                which = reference_label if reference["encut_eV"] is None else label
                raise ValueError(
                    f"{pair}: {which} sets no ENCUT, so it ran at its POTCARs' default, and the other at "
                    f"{reference['encut_eV'] or other['encut_eV']:g} eV. Set the same ENCUT in both."
                )
        elif abs(reference["encut_eV"] - other["encut_eV"]) > 1e-6:
            raise ValueError(f"{pair} use different ENCUT: {reference['encut_eV']:g} and {other['encut_eV']:g} eV.")
        if reference["potcar"] is None or other["potcar"] is None:
            not_compared.append(f"POTCARs of {reference_label} and {label}: no POTCAR file in one of them")
        else:
            for element in sorted(set(reference["potcar"]) & set(other["potcar"])):
                if reference["potcar"][element] != other["potcar"][element]:
                    raise ValueError(
                        f"{pair} use different POTCARs for {element}: {reference['potcar'][element]!r} and "
                        f"{other['potcar'][element]!r}."
                    )
        exempt = label in spin_exempt or reference_label in spin_exempt
        if not exempt and (other["ispin"], other["moment_set"]) != (reference["ispin"], reference["moment_set"]):
            def spin(s):
                return f"ISPIN = {s['ispin']}" + (" with a moment" if s["moment_set"] else "")

            message = (f"{pair} differ in spin treatment: {spin(reference)} and {spin(other)}")
            if not spin_settings_equivalent:
                raise ValueError(
                    message + ". They may still give the same forces (a closed shell does), but that has to be "
                    "shown, not assumed: on one VASP 6.6.0 build ISPIN = 1 total energies are wrong "
                    "(docs/pitfalls.md). Rerun one displacement pair with the other setting and compare the "
                    "forces; if they agree, pass --spin-settings-equivalent, which is recorded."
                )
            spin_differences.append(message)
    return {"runs": settings, "not_compared": not_compared,
            "spin_differences_declared_equivalent": spin_differences}
