"""Raman tensors of every mode from atomic Raman tensors: d(eps)/du of each
atom, from the displacement statics IR already runs.

0. Why
------
``raman.py`` displaces the cell along one mode at a time and needs two
dielectric runs per mode. On a 208-atom NFPP defect, ten hand-picked modes
are 20 LEPSILON runs, ≈ 900–5,600 core-h, and one LEPSILON on 104-atom
NFPP DFT+U took days. ``spec ir setup --with-epsilon`` makes every
displacement static compute eps as well as the forces. The same runs then
give, for every displaced atom a and direction beta,

    d(eps)/du_(a beta) = (eps(+u e_beta) - eps(-u e_beta)) / 2u,

and the Raman tensor of *any* mode m follows by the chain rule along the
displacement ``raman.py`` uses (``_NORMAL_COORDINATE_CONVENTION``: every
atom moves by Q times the mass-weighted eigendisplacement X_m)::

    alpha'_m = V/(4 pi) d(eps)/dQ_m = V/(4 pi) sum_(a beta) d(eps)/du_(a beta) X_(m, a beta)

with the same V/(4 pi) as the vendored ``calculate_raman_activity_tensor``.
Every mode of the cell, not ten.

1. The atoms outside R: bulk atomic Raman tensors
------------------------------------------------
A ``--displace-within`` run has tensors for the atoms within R only. When
the modes move the atoms outside R too (a hybrid Hessian), those take bulk
tensors:

- computed once in a bulk cell (the primitive, or the supercell), from
  ``spec ir setup --with-epsilon`` on it, with Phonopy's symmetry-reduced
  displacements. Each displaced atom's tensor is fitted to its own runs
  and to their images under its site symmetry: displacing the atom by S d
  changes eps by S (Delta eps) S^T. That also completes a displacement
  Phonopy wrote in one direction only, because the site symmetry maps it
  onto its opposite;
- rotated onto each equivalent site by the space-group operation that
  maps it there, all three indices (``_rotate``): it is a rank-3 tensor;
- rescaled by V_bulk / V_defect, since eps is a cell average: one atom
  moved in a cell N times larger changes it N times less;
- mapped onto the defect cell with the bulk filler's site map
  (``hessian.map_onto_bulk``), with the same refusals.

The atomic *activity* tensor V/(4 pi) d(eps)/du does not depend on the
cell, which is why the rescaling is exact to first order.

2. The sum rule, checked on every parse
---------------------------------------
Moving every atom by the same vector moves the crystal, and changes no
eps: sum_a d(eps)/du_a = 0, the analogue of ``ir.born_charge_sum``. The
residual, relative to the largest atomic tensor, is recorded, and warned
about above ``RAMAN_SUM_RULE_WARN``. Unlike the Born-charge sum, a charged
cell does not break it: its compensating background is uniform and moves
nothing. A residual means noise, a DFT/bulk mismatch at the edge of R
(the analogue of ``dft_rows_against_bulk``), or a convention error.

3. Is the signal above the noise?
---------------------------------
A displacement of 0.01 A, Phonopy's default, may be too small for eps
differences to rise above the SCF noise. Each +/- pair gives two numbers:
the odd part (eps(+) - eps(-))/2, the signal, and the even part
(eps(+) + eps(-))/2, which is the undisplaced eps plus a curvature of
order u^2 and the noise. The scatter of the even parts across all pairs
is therefore an upper bound on the noise, measured in the runs
themselves. Their ratio is recorded for every displacement, and a median
below ``SIGNAL_TO_NOISE_WARN`` warns. The setup's displacement (0.01 A)
and EDIFF (``ir.WITH_EPSILON_EDIFF``, 1e-6) are set from a measurement on
real output, 64-atom CdTe in
``studies/2026-10-15_eps_displacement_noise``: there LEPSILON's
d(eps)/du is 68 times the noise on a symmetry-forbidden component at
EDIFF 1e-6 and 2,400 times at 1e-8, with the same value to five figures,
and LCALCEPS reaches 3.4 times only at 0.02 A.

4. Without the extra DFT: projection onto bulk Gamma modes
----------------------------------------------------------
``projected_raman_spectrum`` follows Hashemi et al., Phys. Rev. Materials
3, 023806 (2019), arXiv:1902.02143, Eqs. 7 and 8. Each mode j of the cell
is projected onto the bulk primitive cell's Gamma modes i, folded into the
cell: w_ij = sum over the cell's atoms of e_i^PC . e_j (mass-weighted
eigenvectors, the primitive's repeated in every cell, signed, not
squared). Its Raman tensor is then sum_i w_ij R_i^PC. Only the bulk's
tensors are needed, so no defect run computes eps at all.

It cannot describe what the bulk does not have: a mode built on a new
bond (v_Cd's Te-Te dimer), on a defect site, or a folded zone-boundary
mode the defect has made Raman-active. Each mode's captured weight, the
fraction of it inside the folded Gamma modes (sum_i w_ij^2 / N_cells), is
recorded; below ``PROJECTION_THRESHOLD`` the mode is listed under
``not_described`` and left out of the spectrum, never given a silently
small intensity.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pymatgen.core import Structure

from ._convergence import require_scf_converged, scf_gate
from ._vendored.spectroscopy.raman import scalar_average_raman_activity_tensor
from .core import Spectrum

__all__ = [
    "AtomicRamanTensors",
    "atomic_raman_tensors",
    "bulk_tensors_on_defect",
    "mode_raman_tensors",
    "atomic_raman_spectrum",
    "projected_raman_spectrum",
    "RAMAN_SUM_RULE_WARN",
    "SIGNAL_TO_NOISE_WARN",
    "PROJECTION_THRESHOLD",
]

#: How far sum_a d(eps)/du_a may sit from zero, as a fraction of the
#: largest atomic tensor, before the parse warns (part 2). The same
#: tenth of a typical value that ``ir._BORN_SUM_WARN_E`` (0.25 e against
#: Z* = 2.3) allows the Born charges; to be calibrated on real output.
RAMAN_SUM_RULE_WARN = 0.1

#: The median signal-to-noise below which the parse warns (part 3): the
#: odd part of a +/- pair three times the scatter of the even parts.
SIGNAL_TO_NOISE_WARN = 3.0

#: The captured weight below which the projection calls a mode not
#: described (part 4): under it, more than a fifth of the mode lies where
#: the bulk Raman tensors say nothing.
PROJECTION_THRESHOLD = 0.8


@dataclass
class AtomicRamanTensors:
    """d(eps_ij)/du_(a beta) of the atoms of a cell, ``tensors[a, beta,
    i, j]`` in 1/A, for the atoms where ``known`` is true (the others are
    zero), and where they came from."""

    structure: Structure
    tensors: np.ndarray
    known: np.ndarray
    record: dict

    @property
    def volume(self) -> float:
        return float(self.structure.volume)

    def activity(self) -> np.ndarray:
        """V/(4 pi) d(eps)/du, in A^2: each atom's share of a mode's Raman
        activity tensor, the same whatever the size of the cell."""
        return self.volume / (4.0 * np.pi) * self.tensors


def _rotate(rotation: np.ndarray, tensor: np.ndarray) -> np.ndarray:
    """A rank-3 tensor T[beta, i, j] under a Cartesian rotation: all three
    indices turn."""
    return np.einsum("ab,ic,jd,bcd->aij", rotation, rotation, rotation, tensor)


def _cartesian(rotation_frac: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """A rotation spglib gives in fractional coordinates (f' = R f), in
    Cartesian ones, with the lattice vectors as rows."""
    return lattice.T @ rotation_frac @ np.linalg.inv(lattice.T)


def _read_eps(path: Path) -> np.ndarray:
    from .raman import _read_epsilon

    return np.asarray(_read_epsilon(path), dtype=float)


def atomic_raman_tensors(
    ir_dir: str | Path, vasprun_name: str = "vasprun.xml", allow_unconverged: bool = False,
) -> AtomicRamanTensors:
    """The atomic Raman tensors of a ``spec ir setup --with-epsilon``
    calculation: central differences for a ``--displace-within`` one (the
    displaced atoms), a fit with the site symmetry for a Phonopy
    finite-displacement one (every atom, via the space group).

    A displacement run whose SCF stopped at NELM short of EDIFF is
    refused; ``allow_unconverged=True`` reads it anyway, recorded in
    ``record["scf_convergence"]`` (``_convergence.py``)."""
    from .ir import is_partial_hessian_directory

    ir_dir = Path(ir_dir)
    if is_partial_hessian_directory(ir_dir) or (ir_dir / "phonopy_disp.yaml").exists():
        with scf_gate(allow_unconverged) as gate:
            if is_partial_hessian_directory(ir_dir):
                tensors = _displaced_atom_tensors(ir_dir, vasprun_name)
            else:
                tensors = _symmetric_tensors(ir_dir, vasprun_name)
        tensors.record.update(gate.provenance())
        return tensors
    raise FileNotFoundError(
        f"{ir_dir} is not a 'spec ir setup' calculation: atomic Raman tensors come from its "
        "displacement statics, run with --with-epsilon"
    )


def _refuse_without_epsilon(ir_dir: Path, provenance: dict) -> None:
    if not provenance.get("with_epsilon"):
        raise ValueError(
            f"{ir_dir} was set up without --with-epsilon: its displacement statics computed "
            "forces and no dielectric tensor, so they give no Raman tensors. Set it up again "
            "with 'spec ir setup --with-epsilon', or use per-mode Raman ('spec raman setup "
            "--ir-dir') or the projection (projected_raman_spectrum), which need no eps here."
        )


def _displaced_atom_tensors(ir_dir: Path, vasprun_name: str) -> AtomicRamanTensors:
    from ._manifest import read_manifest
    from .ir import _PARTIAL_HESSIAN_YAML, _PARTIAL_SCHEMA_VERSION, _force_output

    data = read_manifest(
        ir_dir / _PARTIAL_HESSIAN_YAML, _PARTIAL_SCHEMA_VERSION,
        not_found_hint="run generate_ir_calculation(displace_within=..., with_epsilon=True) first",
    )
    provenance = data["provenance"]
    _refuse_without_epsilon(ir_dir, provenance)
    structure = Structure.from_dict(provenance["structure"])
    distance = float(provenance["distance_ang"])
    atoms = [int(a) for a in provenance["displaced_atoms"]]

    paths = [_force_output(ir_dir / entry["dir"], vasprun_name) for entry in data["displacements"]]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing dielectric output: {path}")
    require_scf_converged(paths, "dielectric displacement runs")
    eps: dict[tuple[int, int, int], np.ndarray] = {}
    for entry, path in zip(data["displacements"], paths):
        eps[(int(entry["atom"]), "xyz".index(entry["axis"]), int(entry["sign"]))] = _read_eps(path)

    tensors = np.zeros((len(structure), 3, 3, 3))
    known = np.zeros(len(structure), dtype=bool)
    even, signal = [], []
    for atom in atoms:
        for axis in range(3):
            try:
                plus, minus = eps[(atom, axis, 1)], eps[(atom, axis, -1)]
            except KeyError as exc:
                raise ValueError(f"atom {atom} lacks its {'xyz'[axis]} +/- pair") from exc
            tensors[atom, axis] = (plus - minus) / (2.0 * distance)
            even.append(0.5 * (plus + minus))
            signal.append(0.5 * float(np.linalg.norm(plus - minus)))
        known[atom] = True

    noise = _even_scatter(np.asarray(even))
    ratio = np.asarray(signal) / noise if noise > 0 else np.full(len(signal), np.inf)
    median = float(np.median(ratio))
    if median < SIGNAL_TO_NOISE_WARN:
        warnings.warn(
            f"The eps differences of {ir_dir} are barely above the noise: the median "
            f"displacement changes eps by {median:.2g} times the scatter of the undisplaced "
            f"eps the runs give (threshold {SIGNAL_TO_NOISE_WARN:g}). Use a larger "
            "displacement (--distance) or a tighter EDIFF; atomic_raman.py's module "
            "docstring, part 3.",
            stacklevel=3,
        )
    return AtomicRamanTensors(structure, tensors, known, {
        "source": "central differences of the displace_within statics",
        "directory": str(ir_dir.resolve()),
        "epsilon_method": provenance.get("epsilon_method"),
        "distance_ang": distance,
        "displaced_atoms": atoms,
        "displace_within_ang": float(provenance["displace_within_ang"]),
        "defect_frac_coords": [float(c) for c in provenance["defect_frac_coords"]],
        "even_part_scatter": noise,
        "signal_to_noise": {"median": median, "min": float(ratio.min())},
    })


def _even_scatter(even: np.ndarray) -> float:
    """The scatter of the even parts of the +/- pairs about their mean
    (Frobenius norm): an upper bound on the eps noise (part 3)."""
    if len(even) < 2:
        return 0.0
    deviations = even - even.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum(deviations**2, axis=(1, 2)))))


def _symmetric_tensors(ir_dir: Path, vasprun_name: str) -> AtomicRamanTensors:
    """Atomic Raman tensors of every atom of a Phonopy finite-displacement
    cell (part 1): each displaced atom's fitted to its runs and their
    images under its site symmetry, then carried to its equivalent sites
    by the space group."""
    from .ir import _force_output, _require_phonopy, read_ir_manifest
    from .phonons import phonopy_to_pmg

    _require_phonopy()
    import phonopy as phonopy_module

    provenance = read_ir_manifest(ir_dir)
    _refuse_without_epsilon(ir_dir, provenance)
    phonon = phonopy_module.load(ir_dir / "phonopy_disp.yaml", produce_fc=False, is_nac=False)
    structure = phonopy_to_pmg(phonon.supercell)
    lattice = np.asarray(structure.lattice.matrix, dtype=float)
    entries = phonon.dataset["first_atoms"]
    disp_dirs = sorted((ir_dir / "phonon_displacements").glob("disp-*"))
    if len(disp_dirs) != len(entries):
        raise ValueError(f"{len(disp_dirs)} disp-* directories for {len(entries)} displacements in {ir_dir}")

    paths = [_force_output(directory, vasprun_name) for directory in disp_dirs]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing dielectric output: {path}")
    require_scf_converged(paths, "dielectric displacement runs")
    by_atom: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    for entry, path in zip(entries, paths):
        by_atom.setdefault(int(entry["number"]), []).append(
            (np.asarray(entry["displacement"], dtype=float), _read_eps(path))
        )

    symmetry = phonon.symmetry
    tensors = np.zeros((len(structure), 3, 3, 3))
    known = np.zeros(len(structure), dtype=bool)
    residuals = []
    for atom, runs in by_atom.items():
        site = [_cartesian(np.asarray(r, dtype=float), lattice) for r in symmetry.get_site_symmetry(atom)]
        tensors[atom], residual = _fit_site_tensor(runs, site, atom)
        known[atom] = True
        residuals.append(residual)

    ops = symmetry.symmetry_operations
    frac = np.asarray(structure.frac_coords)
    fitted = np.flatnonzero(known)
    for b in np.flatnonzero(~known):
        tensors[b] = _carry_to(b, fitted, tensors, frac, lattice, ops)
        known[b] = True

    total = tensors.sum(axis=0)
    largest = float(np.sqrt((tensors**2).sum(axis=(1, 2, 3))).max())
    relative = float(np.linalg.norm(total) / largest) if largest > 0 else 0.0
    if relative > RAMAN_SUM_RULE_WARN:
        warnings.warn(
            f"The atomic Raman tensors of {ir_dir} do not sum to zero: sum_a d(eps)/du_a is "
            f"{relative:.1%} of the largest of them (threshold {RAMAN_SUM_RULE_WARN:.0%}). A rigid "
            "translation changes no eps, so this is noise in the eps runs (see the fit "
            "residual), or runs that do not belong to this dataset: atomic_raman.py's module "
            "docstring, part 2.",
            stacklevel=3,
        )
    return AtomicRamanTensors(structure, tensors, known, {
        "source": "Phonopy displacements, fitted with the site symmetry and carried by the space group",
        "directory": str(ir_dir.resolve()),
        "epsilon_method": provenance.get("epsilon_method"),
        "distance_ang": provenance.get("distance_ang"),
        "displaced_atoms": sorted(int(a) for a in by_atom),
        "n_operations": len(ops["rotations"]),
        "fit_residual_max": float(max(residuals)) if residuals else 0.0,
        "sum_rule_relative": relative,
    })


def _fit_site_tensor(
    runs: list[tuple[np.ndarray, np.ndarray]], site: list[np.ndarray], atom: int
) -> tuple[np.ndarray, float]:
    """Least squares for T[beta, i, j] and the undisplaced eps from
    sum_beta (S d)_beta T[beta] + eps_0 = S eps(d) S^T, over every run d
    and every site-symmetry rotation S. Returns T, symmetrised over the
    site group and in (i, j), and the rms misfit."""
    rows, values = [], []
    for displacement, eps in runs:
        for rotation in site:
            moved = rotation @ displacement
            rotated = rotation @ eps @ rotation.T
            for i in range(3):
                for j in range(3):
                    row = np.zeros(36)
                    row[[9 * beta + 3 * i + j for beta in range(3)]] = moved
                    row[27 + 3 * i + j] = 1.0
                    rows.append(row)
                    values.append(rotated[i, j])
    design = np.asarray(rows)
    spanned = np.linalg.matrix_rank(np.asarray([rotation @ d for d, _ in runs for rotation in site]), tol=1e-8)
    if spanned < 3:
        raise ValueError(
            f"The displacements of atom {atom} and their site-symmetry images span {spanned} "
            "direction(s), not 3: its atomic Raman tensor is not determined by these runs"
        )
    solution, *_ = np.linalg.lstsq(design, np.asarray(values), rcond=None)
    misfit = float(np.sqrt(np.mean((design @ solution - np.asarray(values)) ** 2)))
    tensor = solution[:27].reshape(3, 3, 3)
    tensor = np.mean([_rotate(rotation, tensor) for rotation in site], axis=0)
    return 0.5 * (tensor + tensor.transpose(0, 2, 1)), misfit


def _carry_to(b, fitted, tensors, frac, lattice, ops) -> np.ndarray:
    """The tensor of atom ``b``: a fitted atom's, rotated by a space-group
    operation that takes it onto ``b``."""
    for rotation, translation in zip(ops["rotations"], ops["translations"]):
        for a in fitted:
            delta = np.asarray(rotation, dtype=float) @ frac[a] + translation - frac[b]
            delta -= np.rint(delta)
            if np.linalg.norm(delta @ lattice) < 1e-3:
                return _rotate(_cartesian(np.asarray(rotation, dtype=float), lattice), tensors[a])
    raise ValueError(
        f"No symmetry operation takes a displaced atom onto atom {b}: the displacements do not "
        "cover every orbit of the cell"
    )


def bulk_tensors_on_defect(
    bulk: AtomicRamanTensors, region, tolerance: float | None = None
) -> tuple[np.ndarray, dict]:
    """The bulk's atomic Raman tensors on the atoms of a defect cell outside
    R (``region``, a ``hessian.DefectRegion``), rescaled by V_bulk /
    V_defect, and the site-map record (part 1)."""
    from .hessian import BULK_MATCH_TOLERANCE_ANG, map_onto_bulk

    if not bulk.known.all():
        raise ValueError("bulk Raman tensors must cover every atom of the bulk cell")
    sites = map_onto_bulk(region, bulk.structure, tolerance or BULK_MATCH_TOLERANCE_ANG)
    scale = bulk.volume / float(region.structure.volume)
    tensors = np.zeros((len(region.structure), 3, 3, 3))
    for atom in region.outside():
        tensors[atom] = scale * bulk.tensors[sites.bulk_atom(atom)]
    return tensors, {**sites.record(), "volume_ratio": scale, "bulk_tensors": bulk.record}


def mode_raman_tensors(activity: np.ndarray, eigendisplacements: np.ndarray) -> np.ndarray:
    """``(nmodes, 3, 3)`` Raman activity tensors alpha'_m = sum_(a beta)
    A_(a beta) X_(m, a beta), from atomic activity tensors A = V/(4 pi)
    d(eps)/du and mass-weighted eigendisplacements X (part 0)."""
    return np.einsum("abij,mab->mij", activity, np.asarray(eigendisplacements, dtype=float))


def _sum_rule(tensors: np.ndarray, complete: bool) -> dict:
    largest = float(np.sqrt((tensors**2).sum(axis=(1, 2, 3))).max())
    relative = float(np.linalg.norm(tensors.sum(axis=0)) / largest) if largest > 0 else 0.0
    if not complete:
        return {"status": "not checked: the tensors cover the displaced atoms only",
                "relative": relative}
    return {"status": "passed" if relative <= RAMAN_SUM_RULE_WARN else "failed",
            "relative": relative, "threshold": RAMAN_SUM_RULE_WARN}


def atomic_raman_spectrum(
    ir_dir: str | Path,
    fill=None,
    bulk_tensors=None,
    drop_below_cm1: float = 5.0,
    match_tolerance: float | None = None,
    metadata: dict | None = None,
    modes_from: str | Path | None = None,
    allow_unconverged: bool = False,
) -> Spectrum:
    """Raman of every mode of ``ir_dir``, a ``spec ir setup --with-epsilon``
    calculation: its modes (``ir.gamma_modes(ir_dir, fill)``), the atomic
    Raman tensors of its own displacement statics, and, for the atoms
    outside R that a hybrid Hessian's modes move, ``bulk_tensors`` (a bulk
    ``--with-epsilon`` directory, or ``AtomicRamanTensors``). Parts 0-3 of
    the module docstring.

    ``modes_from``: take the modes from this IR calculation of the same
    cell instead (a full finite-displacement or DFPT run, say), with
    ``fill`` applying to it. Refused for another cell: the atoms must match
    one to one.

    Every VASP run read is refused if its SCF stopped at NELM short of
    EDIFF; ``allow_unconverged=True`` reads them anyway, listed in
    ``metadata["scf_convergence"]`` (``_convergence.py``)."""
    from .hessian import DefectRegion
    from .ir import gamma_modes, mode_cell

    gate = scf_gate(allow_unconverged)
    source = ir_dir if modes_from is None else modes_from
    with gate:
        freqs, eigendisplacements, mode_source = gamma_modes(source, fill=fill)
        local = atomic_raman_tensors(ir_dir)
    structure = local.structure
    if modes_from is not None:
        _check_same_cell(mode_cell(modes_from), structure, modes_from, ir_dir)
        mode_source = {**mode_source, "modes_from": str(Path(modes_from).resolve())}
    if eigendisplacements.shape[1] != len(structure):
        raise ValueError(f"the modes of {source} are for another cell than the eps runs of {ir_dir}")
    tensors = local.tensors.copy()

    moving = np.abs(eigendisplacements).max(axis=(0, 2)) > 1e-12
    missing = np.flatnonzero(moving & ~local.known)
    bulk_record = None
    if missing.size:
        if bulk_tensors is None:
            raise ValueError(
                f"The modes move {missing.size} atoms outside R, whose d(eps)/du the displacement "
                "runs do not give (the hybrid Hessian describes their motion, not their "
                "polarisability). Pass bulk_tensors= (CLI: --bulk-tensors), a bulk "
                "'spec ir setup --with-epsilon' calculation, or use the clamped filler."
            )
        with gate:
            bulk = bulk_tensors if isinstance(bulk_tensors, AtomicRamanTensors) else atomic_raman_tensors(bulk_tensors)
        region = DefectRegion(
            structure=structure, displaced=tuple(int(a) for a in np.flatnonzero(local.known)),
            radius=float(local.record["displace_within_ang"]),
            defect_frac_coords=tuple(local.record["defect_frac_coords"]),
        )
        mapped, bulk_record = bulk_tensors_on_defect(bulk, region, match_tolerance)
        tensors[~local.known] = mapped[~local.known]

    complete = bool(local.known.all()) or missing.size > 0
    sum_rule = _sum_rule(tensors, complete)
    if sum_rule["status"] == "failed":
        warnings.warn(
            f"The atomic Raman tensors behind {ir_dir}'s spectrum do not sum to zero: "
            f"{sum_rule['relative']:.1%} of the largest of them (threshold "
            f"{RAMAN_SUM_RULE_WARN:.0%}). A rigid translation changes no eps. Check that the "
            "bulk tensors come from the same settings as the displacement runs, and that R "
            "reaches past the atoms the defect perturbs: atomic_raman.py, part 2.",
            stacklevel=2,
        )

    activity = structure.volume / (4.0 * np.pi) * tensors
    raman = mode_raman_tensors(activity, eigendisplacements)
    intensities = np.array([scalar_average_raman_activity_tensor(t) for t in raman])
    keep = np.asarray(freqs) > drop_below_cm1
    indices = np.flatnonzero(keep)
    md = {
        "technique": "Raman",
        "raman_route": "atomic Raman tensors",
        **mode_source,
        "epsilon_method": local.record.get("epsilon_method"),
        "atomic_tensors": {k: v for k, v in local.record.items() if k not in ("directory", "scf_convergence")},
        "atomic_tensors_from": local.record.get("directory"),
        "bulk_tensors": bulk_record,
        "sum_rule": sum_rule,
        "mode_indices": indices.tolist(),
        "raman_tensors": {int(j): raman[j].tolist() for j in indices},
        **gate.provenance(),
        **(metadata or {}),
    }
    return Spectrum(
        positions=np.asarray(freqs)[keep], intensities=intensities[keep], kind="raman",
        units="cm-1", is_stick=True, metadata=md,
    )


def _check_same_cell(modes: Structure, eps: Structure, modes_from, ir_dir) -> None:
    """The modes and the eps runs must describe the same atoms, in the same
    order, in the same cell; small relaxation differences only warn."""
    if [site.specie.symbol for site in modes] != [site.specie.symbol for site in eps]:
        raise ValueError(
            f"modes_from={modes_from} and {ir_dir} do not have the same atoms in the same order: "
            "atomic Raman tensors are applied to the modes atom by atom"
        )
    if not np.allclose(modes.lattice.matrix, eps.lattice.matrix, rtol=5e-3, atol=1e-2):
        raise ValueError(f"modes_from={modes_from} and {ir_dir} do not have the same lattice")
    frac = np.asarray(modes.frac_coords) - np.asarray(eps.frac_coords)
    frac -= np.rint(frac)
    moved = float(np.linalg.norm(frac @ np.asarray(eps.lattice.matrix), axis=1).max())
    if moved > 0.05:
        warnings.warn(
            f"modes_from={modes_from}: its atoms sit up to {moved:.3g} A from those of {ir_dir}, so "
            "the modes and the eps runs were computed at different geometries",
            stacklevel=3,
        )


# ---------------------------------------------------------------------------
# Projection onto bulk Gamma modes (part 4)
# ---------------------------------------------------------------------------


def _primitive_gamma(bulk_dir: Path, bulk: AtomicRamanTensors):
    """The bulk primitive cell's Gamma modes and their Raman activity
    tensors, from the bulk calculation's own force constants and atomic
    tensors. Returns (frequencies cm^-1, eigenvectors (3n, n, 3), activity
    tensors (3n, 3, 3), the cell atom of each primitive atom, the
    primitive's volume, and for each atom of the cell the cell atom that
    represents its sublattice)."""
    from phonopy import Phonopy

    from .ir import _mode_phonon
    from .phonons import THZ_TO_CM1

    phonon, _ = _mode_phonon(bulk_dir, write_force_sets=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Phonopy's notice that "auto" picked a primitive
        primitive = Phonopy(phonon.supercell, supercell_matrix=np.eye(3, dtype=int), primitive_matrix="auto")
    primitive.force_constants = phonon.force_constants
    primitive.run_qpoints([[0.0, 0.0, 0.0]], with_eigenvectors=True)
    freqs = primitive.qpoints.frequencies[0] * THZ_TO_CM1
    vectors = np.asarray(primitive.qpoints.eigenvectors[0]).real.T  # (modes, 3n)
    n = len(primitive.primitive)
    vectors = vectors.reshape(len(freqs), n, 3)
    cell_atoms = np.asarray(primitive.primitive.p2s_map)
    masses = np.asarray(primitive.primitive.masses)
    activity = bulk.activity()[cell_atoms]  # the cell-independent per-atom share
    displacements = vectors / np.sqrt(masses)[None, :, None]
    tensors = mode_raman_tensors(activity, displacements)
    return (freqs, vectors, tensors, cell_atoms, float(primitive.primitive.volume),
            np.asarray(primitive.primitive.s2p_map))


def projected_raman_spectrum(
    ir_dir: str | Path,
    bulk_tensors: str | Path,
    fill=None,
    threshold: float = PROJECTION_THRESHOLD,
    drop_below_cm1: float = 5.0,
    metadata: dict | None = None,
    allow_unconverged: bool = False,
) -> Spectrum:
    """Raman of the modes of ``ir_dir`` by projection onto the bulk's Gamma
    modes (Hashemi et al. 2019, Eqs. 7-8; module docstring, part 4).
    ``bulk_tensors`` is a bulk ``spec ir setup --with-epsilon``
    finite-displacement calculation, which gives both the bulk Gamma modes
    and their Raman tensors. No eps is needed from ``ir_dir``. Modes whose
    captured weight is below ``threshold`` are listed in
    ``metadata["not_described"]`` and left out of the spectrum.

    Every VASP run read is refused if its SCF stopped at NELM short of
    EDIFF; ``allow_unconverged=True`` reads them anyway, listed in
    ``metadata["scf_convergence"]`` (``_convergence.py``)."""
    from .hessian import _map_to_bulk, _bulk_in_defect_cell, supercell_matrix
    from .ir import gamma_modes, mode_cell
    from .phonons import pmg_to_phonopy

    bulk_dir = Path(bulk_tensors)
    with scf_gate(allow_unconverged) as gate:
        bulk = atomic_raman_tensors(bulk_dir)
        if not bulk.known.all():
            raise ValueError(f"{bulk_dir} gives Raman tensors for some of its atoms only: it must be a bulk cell")
        pc_freqs, pc_vectors, pc_tensors, pc_cell_atoms, pc_volume, sublattice = _primitive_gamma(bulk_dir, bulk)
        freqs, eigendisplacements, mode_source = gamma_modes(ir_dir, fill=fill)
    structure = mode_cell(ir_dir)
    masses = np.asarray(pmg_to_phonopy(structure).masses)
    vectors = eigendisplacements * np.sqrt(masses)[None, :, None]

    matrix = supercell_matrix(structure.lattice, bulk.structure.lattice)
    tiled, origin = _bulk_in_defect_cell(bulk.structure, matrix, structure.lattice)
    sites = _map_to_bulk(structure, tiled, list(range(len(structure))))
    primitive_of = {int(cell_atom): k for k, cell_atom in enumerate(pc_cell_atoms)}
    folded = np.zeros((len(pc_freqs), len(structure), 3))
    unmatched, farthest = [], 0.0
    for atom in range(len(structure)):
        if atom not in sites:
            unmatched.append(atom)
            continue
        site, distance = sites[atom]
        farthest = max(farthest, distance)
        folded[:, atom] = pc_vectors[:, primitive_of[sublattice[origin[site]]]]

    weights = np.einsum("ian,jan->ij", folded, vectors)  # w_ij, Eq. 7
    n_cells = structure.volume / pc_volume
    captured = (weights**2).sum(axis=0) / n_cells
    raman = np.einsum("ij,ikl->jkl", weights, pc_tensors)  # Eq. 8
    intensities = np.array([scalar_average_raman_activity_tensor(t) for t in raman])

    above = np.asarray(freqs) > drop_below_cm1
    described = captured >= threshold
    keep = above & described
    not_described = [
        {"mode_index": int(j), "frequency_cm1": float(freqs[j]), "captured_weight": float(captured[j])}
        for j in np.flatnonzero(above & ~described)
    ]
    md = {
        "technique": "Raman",
        "raman_route": "projection onto bulk Gamma modes (Hashemi et al. 2019, Eqs. 7-8)",
        **mode_source,
        "projection": {
            "threshold": threshold,
            "bulk_tensors_from": str(bulk_dir.resolve()),
            "primitive_atoms": len(pc_cell_atoms),
            "n_cells": float(n_cells),
            "supercell_matrix": matrix.tolist(),
            "unmatched_atoms": unmatched,
            "largest_site_distance_ang": round(farthest, 4),
            "captured_weight": [round(float(c), 6) for c in captured],
        },
        "not_described": not_described,
        "mode_indices": np.flatnonzero(keep).tolist(),
        "raman_tensors": {int(j): raman[j].tolist() for j in np.flatnonzero(keep)},
        **gate.provenance(),
        **(metadata or {}),
    }
    return Spectrum(
        positions=np.asarray(freqs)[keep], intensities=intensities[keep], kind="raman",
        units="cm-1", is_stick=True, metadata=md,
    )
