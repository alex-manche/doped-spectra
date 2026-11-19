"""IR spectra of defective supercells.

Workflow
--------
1. Relaxed defect supercell (from doped) -> Phonopy finite displacements
   (``phonon_incar``) -> force sets -> Gamma-point frequencies/eigenvectors.
2. Born effective charges from ``born_charges_incar`` (LEPSILON) on the
   undisplaced cell.
3. IR intensity of mode j:  I_j ∝ | Σ_a Z*_a · X_j,a |²  with Z* the Born
   tensors and X the mass-weighted eigendisplacements — this is exactly what
   Phonopy-Spectroscopy implements, so when it is installed we delegate to
   it; a minimal NumPy fallback is provided here.

Alternatively, one VASP run does steps 1 and 2 together: IBRION=7/8
(DFPT, or 5/6 for VASP's own finite differences) with LEPSILON. Its
force constants (vasprun.xml's Hessian or the OUTCAR's SECOND
DERIVATIVES), Born charges and eps_inf are all read from that one
directory (``parse_dfpt_force_constants``, ``is_dfpt_directory``), into
the same Phonopy object the displacement route builds. Such a run also
prints eps_ion, and ``gamma_point_ir_spectrum`` rebuilds it from the
parsed modes and Born charges (``ionic_dielectric_tensor``) and refuses a
mismatch beyond ``EPS_ION_TOLERANCE``: it is the check that the modes and
the Born charges describe the same calculation. ``gamma_modes`` is the
mode source for both layouts, and Raman setup uses it too.

Phonopy I/O (steps 1-2 above) lives in this module too, split into a
"setup" half (``generate_ir_calculation``, wrapped by ``examples/CdTe/
setup_ir.py``) and a "parse" half (``parse_force_sets``,
``parse_born_charges``, ``gamma_point_ir_spectrum``) that turns the VASP
outputs back into the arrays ``ir_spectrum_from_arrays`` needs. The defect
supercell itself is treated as the Phonopy unit cell with an identity
supercell matrix (``primitive_matrix="P"``) — we only ever want the Gamma
point of *that* cell, not a further periodic expansion, so there is no
"primitive cell" in the usual Phonopy sense here.

Defect-specific notes
---------------------
- The defect breaks translational/point symmetry: expect activated modes and
  split degeneracies relative to the pristine cell. Keep the pristine-cell
  spectrum computed in the *same supercell* for a like-for-like comparison.
- Charged defects: the two ingredients do not have the same standing. The
  eigenvectors come from force constants -- derivatives of forces, which
  are perfectly well defined in a charged periodic cell. The Born charges
  come from the dielectric response, which is not: LEPSILON in a charged
  cell answers a field problem that the compensating jellium background
  makes ill-posed, and no post-hoc correction (potential alignment,
  FNV/Kumagai) repairs it, because what is broken is the response itself
  and not an energy zero. Nothing physical requires both to come from the
  same calculation, so ``gamma_point_ir_spectrum(..., born_from=...)``
  takes the modes from the charged cell and the Born charges (and
  ``epsilon_electronic``, which comes with them) from a separate neutral
  calculation of the same supercell -- ideally a single point at *this*
  cell's geometry with NELECT set to the neutral count, since only the
  occupation is out of reach and there is no reason to give up the
  geometry too. That is an approximation, not a fix, and an uneven one:
  frequencies are right everywhere, host-like lines are sound, and the
  defect's own lines are where the borrowed Z* and the mode weight sit on
  the same atoms and multiply. It warns, records the donor and both POSCAR
  hashes in ``Spectrum.metadata``, and refuses a donor that is not the
  same cell. Independently of it, ``born_charge_sum`` checks the acoustic
  sum rule on whatever Born charges were used, on every path -- the only
  charged-cell signal the parse half can see for itself, since
  ``from_doped.CHARGED_CELL_UNSUPPORTED``'s refusal of ``ir setup``
  (overridable with ``--allow-charged``) needs a ``doped`` ``DefectEntry``
  and runs at setup.
- Low symmetry means little to no displacement reduction: expect close to
  6*natoms displacement calculations (+/- x/y/z per atom) for a genuinely
  defective cell — budget accordingly, or displace only the atoms near the
  defect (``generate_ir_calculation(displace_within=...)``): a few dozen
  statics instead of over a thousand for a 208-atom cell, at the price of
  a partial Hessian whose frequencies are the defect's local modes against
  a clamped crystal (``partial_hessian_modes``, ``PARTIAL_HESSIAN_NOTE``).
  Those runs give the forces on every atom, so they give whole rows of the
  force constants; ``gamma_modes(fill=...)`` and
  ``gamma_point_ir_spectrum(fill=...)`` complete the rest of the cell
  from bulk force constants or an interatomic potential instead of
  clamping it, a hybrid Hessian (``hessian.py``).
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Kpoints

from ._convergence import require_scf_converged, scf_gate
from ._files import copy_potcar_if_needed, poscar_sha256
from ._manifest import read_manifest
from .core import Spectrum
from .inputs import born_charges_incar, phonon_incar, raman_dielectric_incar
from .phonons import (
    THZ_TO_CM1,
    gamma_eigendisplacements,
    phonopy_to_pmg,
    pmg_to_phonopy,
)
from .vasp_binary import vasp_binary_for

if TYPE_CHECKING:
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

__all__ = [
    "ir_spectrum_from_arrays",
    "phonopy_available",
    "generate_ir_calculation",
    "write_rattled_statics",
    "read_ir_manifest",
    "parse_force_sets",
    "parse_born_charges",
    "is_dfpt_directory",
    "parse_dfpt_force_constants",
    "ionic_dielectric_tensor",
    "gamma_modes",
    "nep_phonon",
    "EPS_ION_TOLERANCE",
    "is_partial_hessian_directory",
    "partial_hessian_modes",
    "PARTIAL_HESSIAN_NOTE",
    "born_charge_sum",
    "gamma_point_ir_spectrum",
]

# Phonopy treats the (defect) supercell as its own unit cell: no further
# periodic replication, no primitive-cell reduction, only Gamma matters.
_IDENTITY = np.eye(3, dtype=int)

_MANIFEST_SCHEMA_VERSION = 1

# The SCF convergence of the ``with_epsilon`` statics where EDIFF is not
# given, and the displacement below which LCALCEPS warns. Both measured, on
# 64-atom CdTe with one Cd moved along x
# (studies/2026-10-15_eps_displacement_noise). At 0.01 A, EDIFF 1e-6
# gives the d(eps)/du of 1e-8 to five figures and forces within 2e-6 eV/A
# of it, for 0.58 of the compute. What it costs is noise: each component of
# d(eps)/du scatters by 6e-4 per A instead of 2e-5, 68 times below CdTe's
# signal instead of 2,400 times, so a weakly Raman-active defect mode wants
# EDIFF 1e-8 back. LCALCEPS at EDIFF 1e-8 gave a d(eps)/du 1.1 times its
# noise at 0.01 A and 3.4 times at 0.02 A, 7% below LEPSILON's at both.
WITH_EPSILON_EDIFF = 1e-6
LCALCEPS_MIN_DISTANCE_ANG = 0.02

# How far Sum_a Z*_a may sit from zero before ``_warn_if_born_sum_nonzero``
# says so, in units of e. The quantity it guards is an integer away from
# zero when it is wrong (see ``born_charge_sum``), so this only has to
# separate "numerical noise on a neutral cell" from "+/-1": violations of
# the sum rule on a genuinely neutral calculation run ~0.01-0.1 e, and the
# one real neutral fixture in this repo (tests/data/CdTe_bulk_IR/) gives
# 1.3e-14 -- exactly zero, because cubic CdTe's Z*(Cd) and Z*(Te) are
# equal and opposite to the precision VASP prints, so that fixture
# confirms the rule but does not calibrate the noise floor.
_BORN_SUM_WARN_E = 0.25

# Tolerances for the born_from donor/receiver cell comparison. The lattice
# is compared component by component (see _check_born_donor for why), with
# np.isclose semantics: on a ~25 Angstrom supercell diagonal the rtol term
# dominates (~0.12 Angstrom, loose enough for a cell-relaxed charge
# state), and on a near-zero off-diagonal component it falls back to the
# atol term, which is what catches a rotated or re-set cell.
_BORN_LATTICE_RTOL = 5e-3
_BORN_LATTICE_ATOL_ANG = 1e-2
# Positions are *expected* to differ slightly, so this warns rather than
# refusing. Set well below any real relaxation (a polaronic distortion is
# 0.1-0.3 Angstrom, a dimer forming or breaking is past 1) and well above
# the noise of the recommended recipe, which reuses this cell's own POSCAR
# and so gives zero: anything above this means the donor was relaxed
# independently, which is worth saying.
_BORN_POSITION_WARN_ANG = 0.05
# "Some other donor atom is sitting where this one should be" -- the
# signature of a permuted atom ordering, which is the one failure the
# refusals below cannot see.
_BORN_PERMUTATION_HINT_ANG = 0.1


def _phonopy_import_error() -> ImportError | None:
    """The exception a real ``import phonopy`` raises right now, or ``None``
    if it imports cleanly. Shared by ``phonopy_available`` and by both
    ``_require_phonopy`` guards (this module's and ``raman.py``'s), so all
    three agree on what "available" means and the broken case can chain the
    original cause."""
    try:
        import phonopy  # noqa: F401
    except ImportError as exc:
        return exc
    return None


def phonopy_available() -> bool:
    """True if Phonopy is *actually importable right now* -- not merely
    present on disk (the ``phonons`` extra installed).

    Deliberately a real ``import phonopy``, not ``importlib.util.find_spec
    ("phonopy") is not None``, for exactly the reason ``photoemission.
    photoemission_available`` is (see its docstring, which documents the
    observed gap between the two for Galore): a package can be installed
    and still fail to import -- a NumPy ABI mismatch, a partial or
    interrupted install, a broken dependency of its own -- and
    ``find_spec`` never executes the module, so it cannot see any of that
    and returns non-``None`` regardless. With ``find_spec``, ``spec info``
    reported ``[OK] phonopy <version>`` for such an install and the real
    error only surfaced later, raw, from inside whichever technique the
    user then tried to run.
    """
    return _phonopy_import_error() is None


def _phonopy_broken_error(exc: ImportError, requirement: str) -> ImportError:
    """The "installed but won't import" message, shared with ``raman.py``
    -- as distinct from the "not installed" case, which gets an install
    command instead (a reinstall is the fix here, not an install)."""
    return ImportError(
        f"Phonopy is required for {requirement}, and is installed, but "
        f"failed to import:\n"
        f"  {type(exc).__name__}: {exc}\n"
        "That is a problem with this environment's Phonopy install (or one "
        "of Phonopy's own dependencies) rather than with "
        "doped-spectra -- a NumPy ABI mismatch after upgrading NumPy, "
        "and a partial/interrupted install, are the usual causes. Try "
        "reinstalling it:\n"
        '  pip install --force-reinstall "doped-spectra[phonons]"'
    )


def _require_phonopy() -> None:
    exc = _phonopy_import_error()
    if exc is None:
        return
    if getattr(exc, "name", None) != "phonopy":
        # Phonopy itself imported far enough to start executing; something
        # *it* imports is what failed. Not a missing extra.
        raise _phonopy_broken_error(exc, "the IR displacement/force workflow") from exc
    raise ImportError(
        "Phonopy is required for the IR displacement/force workflow but "
        "was not found. Install it with:\n"
        '  pip install "doped-spectra[phonons]"'
    ) from exc


def ir_spectrum_from_arrays(
    frequencies_cm1: np.ndarray,
    eigendisplacements: np.ndarray,
    born_charges: np.ndarray,
    metadata: dict | None = None,
    drop_below_cm1: float = 5.0,
) -> Spectrum:
    """Minimal IR intensity calculation.

    Parameters
    ----------
    frequencies_cm1
        (nmodes,) Gamma-point frequencies in cm^-1 (imaginary as negative).
    eigendisplacements
        (nmodes, natoms, 3) mass-weighted eigendisplacements.
    born_charges
        (natoms, 3, 3) Born effective charge tensors.
    drop_below_cm1
        Discard acoustic/imaginary modes below this frequency.
    """
    freqs = np.asarray(frequencies_cm1, dtype=float)
    disp = np.asarray(eigendisplacements, dtype=float)
    zstar = np.asarray(born_charges, dtype=float)

    nmodes, natoms, _ = disp.shape
    if zstar.shape != (natoms, 3, 3):
        raise ValueError(
            f"born_charges shape {zstar.shape} incompatible with "
            f"{natoms} atoms"
        )

    intensities = np.empty(nmodes)
    for j in range(nmodes):
        # Dipole derivative dmu_i/dQ_j = Sum_a Sum_k Z*_a,ik X_(j,a),k. The
        # first index of Z* is the field (polarisation) direction and the
        # second the displacement, as VASP prints it (Z*_ik = dF_k/dE_i)
        # and as Phonopy-Spectroscopy's calculate_ir_intensity sums it.
        # Contracting the first index instead uses the transpose, which is
        # the same only for a symmetric Z* (cubic bulk) and wrong for a
        # low-symmetry defect cell.
        dmu = np.einsum("aik,ak->i", zstar, disp[j])
        intensities[j] = float(dmu @ dmu)

    mask = freqs > drop_below_cm1
    md = {"technique": "IR", **(metadata or {})}
    return Spectrum(
        positions=freqs[mask],
        intensities=intensities[mask],
        kind="ir",
        units="cm-1",
        is_stick=True,  # discrete Gamma-point mode intensities, not a curve
        metadata=md,
    )


# ---------------------------------------------------------------------------
# Setup: relaxed (defect) supercell -> Phonopy displacements + LEPSILON dirs
# ---------------------------------------------------------------------------


def _build_displacement_phonon(
    structure: Structure,
    distance: float,
    is_diagonal: bool,
    is_plusminus: bool | str,
    symprec: float,
) -> "Phonopy":
    """Build the Phonopy object for ``structure`` treated as its own unit
    cell (identity supercell matrix) and generate its displacement dataset.
    """
    from phonopy import Phonopy

    atoms = pmg_to_phonopy(structure)
    phonon = Phonopy(
        atoms,
        supercell_matrix=_IDENTITY,
        primitive_matrix="P",
        symprec=symprec,
    )
    phonon.generate_displacements(
        distance=distance, is_diagonal=is_diagonal, is_plusminus=is_plusminus
    )
    return phonon


def generate_ir_calculation(
    structure: Structure,
    output_dir: str | Path,
    distance: float = 0.01,
    is_diagonal: bool = True,
    is_plusminus: bool | str = "auto",
    symprec: float = 1e-5,
    phonon_incar_settings: dict | None = None,
    born_incar_settings: dict | None = None,
    kpoints: Kpoints | None = None,
    potcar_path: str | Path | None = None,
    displace_within: float | None = None,
    defect_frac_coords=None,
    with_epsilon: bool = False,
    epsilon_method: str = "lepsilon",
    rattled: int = 0,
    rattle_amplitude: float = 0.04,
    rattle_seed: int = 0,
) -> dict:
    """Write Phonopy finite-displacement + LEPSILON VASP inputs for the IR
    workflow, starting from a relaxed (defect) supercell.

    ``rattled``: also write that many force statics of the cell with every
    atom moved uniformly within ``rattle_amplitude`` A (Zhou et al.'s
    recipe for training an interatomic potential, arXiv:2509.00498), under
    ``rattled_statics/``, for ``backends.mlip.mlip_training_data``.

    ``with_epsilon``: every displacement static also computes the
    dielectric tensor, by ``epsilon_method`` (``"lepsilon"`` or
    ``"lcalceps"``, as ``raman.generate_raman_calculation`` takes it, with
    ``inputs.raman_dielectric_incar``'s NCORE = 1 and hybrid rules). The
    forces are there as before, so the one set of runs gives the force
    constants for IR and d(eps)/du for every displaced atom, from which
    ``atomic_raman.py`` builds the Raman tensor of any mode. Recorded in
    ``ir_manifest.yaml`` (and ``partial_hessian.yaml``). These statics
    converge to ``WITH_EPSILON_EDIFF`` (1e-6) unless ``phonon_incar_settings``
    gives an EDIFF, where the force-only statics, the rattled ones and
    ``born_charges/`` keep 1e-8; the manifest records which
    (``ediff``, ``ediff_from``). LCALCEPS at a ``distance`` below
    ``LCALCEPS_MIN_DISTANCE_ANG`` (0.02 A) warns: see the constants.

    ``displace_within`` (Angstrom, with ``defect_frac_coords``): displace
    only the atoms within that distance of the defect, +/- along x, y and
    z (six statics per atom), and keep every other atom fixed. The parse
    then diagonalises the partial Hessian of the displaced atoms alone
    (``partial_hessian_modes``), so the frequencies are those of a
    partial Hessian: the local modes of the defect and its neighbours,
    with the rest of the crystal clamped. A 208-atom P1 defect cell needs
    over 1200 statics for the full set and about 40 for a dopant and its
    first shell. The dataset is ``partial_hessian.yaml`` instead of
    ``phonopy_disp.yaml``; ``born_charges/`` is unchanged.

    Layout written under ``output_dir``::

        phonopy_disp.yaml              # dataset, reloaded by parse_force_sets
        ir_manifest.yaml               # vasp_binary provenance (see below)
        phonon_displacements/
            disp-001/{POSCAR,INCAR,KPOINTS}
            disp-002/...
        born_charges/{POSCAR,INCAR,KPOINTS}   # undisplaced cell, LEPSILON

    Unlike ``nmr.py``/``raman.py``/``xas.py``/``xps.py``/``optical.py``,
    the *dataset* manifest here is Phonopy's own ``phonopy_disp.yaml`` (an
    opaque, Phonopy-owned format ``parse_force_sets`` reloads via
    ``phonopy.load()`` -- not something to add arbitrary custom fields
    into). ``ir_manifest.yaml`` is a small, separate, doped-spectra-
    owned file that exists purely to carry this package's own provenance
    (currently just ``vasp_binary`` for each of the two INCAR/KPOINTS
    combinations actually written -- displacements and born_charges share
    the same ``kpoints`` here but could in principle use different INCAR
    overrides, hence one value each rather than a single shared one), the
    same role ``*_manifest.yaml`` plays for every other technique in this
    package -- reloaded by ``read_ir_manifest``, e.g. from a later session/
    process that just wants the recorded ``vasp_binary`` values without
    re-deriving them.

    Parameters
    ----------
    structure
        The relaxed (defect) supercell, e.g. read from a doped CONTCAR.
        Treated as the Phonopy unit cell with an identity supercell matrix
        (see module docstring) — only its own Gamma point is computed.
    distance, is_diagonal, is_plusminus, symprec
        Passed to ``Phonopy.generate_displacements``; symmetry (``symprec``)
        is what reduces the number of displacements, so for a low-symmetry
        defect cell expect little to no reduction.
    phonon_incar_settings, born_incar_settings
        Overrides forwarded to ``inputs.phonon_incar`` /
        ``inputs.born_charges_incar`` respectively.
    kpoints
        Shared across all directories; defaults to Gamma-only, appropriate
        for the large supercells this workflow targets.
    potcar_path
        If given, copied verbatim into every directory (displacements don't
        change species/ordering, so the relaxation's POTCAR is reused as-is
        rather than regenerated from a local pseudopotential library).

    Returns
    -------
    dict with keys ``phonon`` (the ``Phonopy`` object, dataset populated but
    *not* force constants — that needs ``parse_force_sets``),
    ``phonopy_yaml``, ``manifest_path`` (``ir_manifest.yaml``),
    ``displacement_dirs``, ``born_charges_dir``, ``epsilon`` (what the
    manifest records of ``with_epsilon``).
    """
    _require_phonopy()
    from phonopy.interface.vasp import write_vasp

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    kpts = kpoints if kpoints is not None else Kpoints.gamma_automatic((1, 1, 1))
    if not with_epsilon and str(epsilon_method).strip().lower() != "lepsilon":
        raise ValueError(
            f"epsilon_method={epsilon_method!r} applies with with_epsilon=True only: without it "
            "the displacement statics compute forces and no dielectric tensor"
        )
    method = str(epsilon_method).strip().lower() if with_epsilon else None
    epsilon_record = {"with_epsilon": bool(with_epsilon), "epsilon_method": method}
    if with_epsilon:
        settings = dict(phonon_incar_settings or {})
        given = any(str(tag).strip().upper() == "EDIFF" for tag in settings)
        if not given:
            settings["EDIFF"] = WITH_EPSILON_EDIFF
        incar = raman_dielectric_incar(settings, method=method)
        epsilon_record["ediff"] = float(incar["EDIFF"])
        epsilon_record["ediff_from"] = "phonon_incar_settings" if given else "the --with-epsilon default"
        if method == "lcalceps" and distance < LCALCEPS_MIN_DISTANCE_ANG - 1e-9:
            warnings.warn(
                f"LCALCEPS at a displacement of {distance:g} A, below {LCALCEPS_MIN_DISTANCE_ANG:g} A: "
                "on 64-atom CdTe its d(eps)/du was 1.1 times the noise at 0.01 A and 3.4 times at "
                "0.02 A, and 7% below LEPSILON's at both "
                "(studies/2026-10-15_eps_displacement_noise). Use a displacement of "
                f"{LCALCEPS_MIN_DISTANCE_ANG:g} A or more (--distance), or LEPSILON where the "
                "functional allows it; the parse measures the signal-to-noise of the runs either way.",
                stacklevel=2,
            )
    else:
        incar = phonon_incar(phonon_incar_settings)
    born_incar = born_charges_incar(born_incar_settings)

    if displace_within is not None:
        info = _generate_partial_ir_calculation(
            structure, output_dir, distance, displace_within, defect_frac_coords,
            incar, born_incar, kpts, potcar_path, epsilon_record,
        )
        info["epsilon"] = dict(epsilon_record)
        return _add_rattled(info, structure, output_dir, rattled, rattle_amplitude, rattle_seed,
                            phonon_incar_settings, kpts, potcar_path)

    phonon = _build_displacement_phonon(
        structure, distance, is_diagonal, is_plusminus, symprec
    )

    disp_root = output_dir / "phonon_displacements"
    disp_root.mkdir(exist_ok=True)
    ndisp = len(phonon.supercells_with_displacements)
    width = max(3, len(str(ndisp)))

    disp_dirs = []
    for i, cell in enumerate(phonon.supercells_with_displacements, start=1):
        d = disp_root / f"disp-{i:0{width}d}"
        d.mkdir(exist_ok=True)
        write_vasp(d / "POSCAR", cell)
        incar.write_file(d / "INCAR")
        kpts.write_file(d / "KPOINTS")
        if potcar_path is not None:
            copy_potcar_if_needed(potcar_path, d / "POTCAR")
        disp_dirs.append(d)

    # Written *after* generate_displacements: phonon.save() serialises the
    # displacement dataset, so parse_force_sets can later reload the exact
    # same ordering via phonopy.load() without re-deriving it (which would
    # need the symmetry search to reduce to the identical set again).
    yaml_path = output_dir / "phonopy_disp.yaml"
    phonon.save(yaml_path)

    born_dir = output_dir / "born_charges"
    born_dir.mkdir(exist_ok=True)
    write_vasp(born_dir / "POSCAR", phonon.supercell)  # undisplaced cell
    born_incar.write_file(born_dir / "INCAR")
    kpts.write_file(born_dir / "KPOINTS")
    if potcar_path is not None:
        copy_potcar_if_needed(potcar_path, born_dir / "POTCAR")

    manifest = {
        "schema_version": _MANIFEST_SCHEMA_VERSION,
        "provenance": {
            "generated_by": "doped_spectra.ir.generate_ir_calculation",
            "displacements_vasp_binary": vasp_binary_for(kpts, incar),
            "born_charges_vasp_binary": vasp_binary_for(kpts, born_incar),
            **epsilon_record,
            "distance_ang": float(distance),
        },
    }
    manifest_path = output_dir / "ir_manifest.yaml"
    import yaml

    with open(manifest_path, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)

    info = {
        "phonon": phonon,
        "phonopy_yaml": yaml_path,
        "manifest_path": manifest_path,
        "displacement_dirs": disp_dirs,
        "born_charges_dir": born_dir,
        "epsilon": dict(epsilon_record),
    }
    return _add_rattled(info, structure, output_dir, rattled, rattle_amplitude, rattle_seed,
                        phonon_incar_settings, kpts, potcar_path)


def write_rattled_statics(
    structure: Structure,
    output_dir: str | Path,
    count: int,
    amplitude: float = 0.04,
    seed: int = 0,
    incar_settings: dict | None = None,
    kpoints: Kpoints | None = None,
    potcar_path: str | Path | None = None,
) -> tuple[list[Path], dict]:
    """``output_dir/rattle-NNN``: ``count`` plain force statics of
    ``structure`` with every atom moved uniformly within ``amplitude`` A
    (Zhou et al.'s recipe for training an interatomic potential,
    arXiv:2509.00498), with ``inputs.phonon_incar(incar_settings)`` and
    Gamma-only k-points by default, as the displacement statics. Returns
    the directories and the record ``ir_manifest.yaml`` keeps. ``spec ir
    setup --rattled N`` writes them next to an IR calculation; this writes
    them alone, for a potential whose validation runs exist already."""
    from pymatgen.io.vasp.inputs import Poscar

    from .backends.mlip import rattled_structures

    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")
    if amplitude <= 0:
        raise ValueError(f"rattle_amplitude must be positive, got {amplitude}")
    root = Path(output_dir)
    incar = phonon_incar(incar_settings)
    kpts = kpoints if kpoints is not None else Kpoints.gamma_automatic((1, 1, 1))
    dirs = []
    for k, moved in enumerate(rattled_structures(structure, count, amplitude, seed), start=1):
        d = root / f"rattle-{k:03d}"
        d.mkdir(parents=True, exist_ok=True)
        Poscar(moved).write_file(d / "POSCAR")
        incar.write_file(d / "INCAR")
        kpts.write_file(d / "KPOINTS")
        if potcar_path is not None:
            copy_potcar_if_needed(potcar_path, d / "POTCAR")
        dirs.append(d)
    record = {
        "count": count, "amplitude_ang": float(amplitude), "seed": seed,
        "recipe": "every atom moved uniformly within the amplitude (Zhou et al., arXiv:2509.00498)",
        "vasp_binary": vasp_binary_for(kpts, incar),
    }
    return dirs, record


def _add_rattled(info: dict, structure: Structure, output_dir: Path, count: int, amplitude: float,
                 seed: int, incar_settings, kpts: Kpoints, potcar_path) -> dict:
    """``rattled_statics/`` next to an IR calculation, recorded in its
    ir_manifest.yaml."""
    if count <= 0:
        return info
    import yaml

    dirs, record = write_rattled_statics(structure, output_dir / "rattled_statics", count, amplitude,
                                         seed, incar_settings, kpts, potcar_path)
    manifest = yaml.safe_load(info["manifest_path"].read_text())
    manifest["provenance"]["rattled_statics"] = record
    info["manifest_path"].write_text(yaml.safe_dump(manifest, sort_keys=False))
    return {**info, "rattled_dirs": dirs}


_PARTIAL_HESSIAN_YAML = "partial_hessian.yaml"
_PARTIAL_SCHEMA_VERSION = 1

#: What the frequencies from a partial Hessian are, said wherever they go.
PARTIAL_HESSIAN_NOTE = (
    "frequencies of a partial Hessian: only the atoms within the radius were "
    "displaced, and every other atom is held fixed, so these are the local "
    "modes of the defect and its neighbours against a clamped crystal, not "
    "the modes of the whole cell"
)


def _generate_partial_ir_calculation(
    structure: Structure,
    output_dir: Path,
    distance: float,
    radius: float,
    defect_frac_coords,
    incar,
    born_incar,
    kpts: Kpoints,
    potcar_path,
    epsilon_record: dict,
) -> dict:
    """``generate_ir_calculation(displace_within=...)``: +/- x, y, z for
    each atom within ``radius`` of the defect, and nothing else."""
    import yaml
    from pymatgen.io.vasp.inputs import Poscar

    from .geometry import sites_within

    if defect_frac_coords is None:
        raise ValueError(
            "displace_within needs defect_frac_coords: the radius is measured "
            "from the defect (CLI: --defect-frac-coords, or --from-json)"
        )
    if radius <= 0:
        raise ValueError(f"displace_within must be positive, got {radius}")
    atoms = sites_within(structure, defect_frac_coords, radius)
    if not atoms:
        raise ValueError(
            f"No atom lies within {radius} A of the defect at {list(defect_frac_coords)}: "
            "nothing to displace. Use a larger radius."
        )

    disp_root = output_dir / "phonon_displacements"
    disp_root.mkdir(exist_ok=True)
    width = max(3, len(str(6 * len(atoms))))
    displacements, disp_dirs = [], []
    for atom in atoms:
        for axis, vector in zip("xyz", np.eye(3)):
            for sign in (1, -1):
                displaced = structure.copy()
                displaced.translate_sites([atom], sign * distance * vector, frac_coords=False)
                d = disp_root / f"disp-{len(disp_dirs) + 1:0{width}d}"
                d.mkdir(exist_ok=True)
                Poscar(displaced).write_file(d / "POSCAR")
                incar.write_file(d / "INCAR")
                kpts.write_file(d / "KPOINTS")
                if potcar_path is not None:
                    copy_potcar_if_needed(potcar_path, d / "POTCAR")
                disp_dirs.append(d)
                displacements.append({
                    "dir": str(d.relative_to(output_dir)), "atom": int(atom),
                    "axis": axis, "sign": sign,
                })

    born_dir = output_dir / "born_charges"
    born_dir.mkdir(exist_ok=True)
    Poscar(structure).write_file(born_dir / "POSCAR")
    born_incar.write_file(born_dir / "INCAR")
    kpts.write_file(born_dir / "KPOINTS")
    if potcar_path is not None:
        copy_potcar_if_needed(potcar_path, born_dir / "POTCAR")

    partial_path = output_dir / _PARTIAL_HESSIAN_YAML
    partial = {
        "schema_version": _PARTIAL_SCHEMA_VERSION,
        "provenance": {
            "generated_by": "doped_spectra.ir.generate_ir_calculation(displace_within=...)",
            "displace_within_ang": float(radius),
            "defect_frac_coords": [float(c) for c in defect_frac_coords],
            "distance_ang": float(distance),
            "displaced_atoms": [int(a) for a in atoms],
            "note": PARTIAL_HESSIAN_NOTE,
            **epsilon_record,
            "poscar_sha256": poscar_sha256(structure),
            # Through JSON: plain types only, whatever numpy site properties
            # the structure arrived with.
            "structure": json.loads(structure.to_json()),
        },
        "displacements": displacements,
    }
    with open(partial_path, "w") as f:
        yaml.safe_dump(partial, f, sort_keys=False)

    manifest_path = output_dir / "ir_manifest.yaml"
    with open(manifest_path, "w") as f:
        yaml.safe_dump({
            "schema_version": _MANIFEST_SCHEMA_VERSION,
            "provenance": {
                "generated_by": "doped_spectra.ir.generate_ir_calculation",
                "displacements_vasp_binary": vasp_binary_for(kpts, incar),
                "born_charges_vasp_binary": vasp_binary_for(kpts, born_incar),
                "partial_hessian": True,
                **epsilon_record,
                "distance_ang": float(distance),
            },
        }, f, sort_keys=False)

    return {
        "phonon": None,
        "phonopy_yaml": None,
        "partial_hessian_yaml": partial_path,
        "displaced_atoms": list(atoms),
        "manifest_path": manifest_path,
        "displacement_dirs": disp_dirs,
        "born_charges_dir": born_dir,
    }


def is_partial_hessian_directory(directory: str | Path) -> bool:
    """True for a ``generate_ir_calculation(displace_within=...)`` root."""
    return (Path(directory) / _PARTIAL_HESSIAN_YAML).exists()


def _force_output(directory: Path, vasprun_name: str) -> Path:
    """``vasprun_name`` in ``directory``, or its gzipped copy if only that
    is there (Phonopy's reader takes either)."""
    path = directory / vasprun_name
    gzipped = directory / f"{vasprun_name}.gz"
    return gzipped if not path.exists() and gzipped.exists() else path


def _partial_hessian_rows(output_dir: Path, vasprun_name: str = "vasprun.xml"):
    """The force-constant rows of every displaced atom of a
    ``displace_within`` calculation, over every atom of the cell, as a
    ``hessian.DisplacementRows``:

        Phi_(a,alpha),(b,beta) = -(F_b,beta(+) - F_b,beta(-)) / (2 d)

    from the central difference of the forces on each atom b when atom a
    is moved by +/- d along alpha. Every vasprun.xml holds the forces on
    all atoms, so each row is complete. A run whose SCF stopped at NELM
    is refused (``_convergence.py``), unless the enclosing ``scf_gate``
    allows it."""
    from .hessian import DisplacementRows

    _require_phonopy()
    from phonopy.interface.vasp import parse_set_of_forces

    data = read_manifest(
        output_dir / _PARTIAL_HESSIAN_YAML, _PARTIAL_SCHEMA_VERSION,
        not_found_hint="run generate_ir_calculation(displace_within=...) first",
    )
    provenance = data["provenance"]
    structure = Structure.from_dict(provenance["structure"])
    atoms = [int(a) for a in provenance["displaced_atoms"]]
    distance = float(provenance["distance_ang"])

    vaspruns = [_force_output(output_dir / entry["dir"], vasprun_name) for entry in data["displacements"]]
    missing = [str(v) for v in vaspruns if not v.exists()]
    if missing:
        raise FileNotFoundError(f"Missing force output(s): {missing}")
    require_scf_converged(vaspruns, "displacement runs")
    charge_info = _runs_charge_info(vaspruns, f"the displacement runs of {output_dir}")
    parsed = parse_set_of_forces(len(structure), vaspruns, verbose=False)
    if not parsed:
        raise ValueError(f"Failed to parse forces from one or more of {vaspruns}")
    forces = np.asarray(parsed["forces"], dtype=float)

    position = {atom: k for k, atom in enumerate(atoms)}
    rows = np.zeros((len(atoms), len(structure), 3, 3))
    plus: dict[tuple[int, int], np.ndarray] = {}
    minus: dict[tuple[int, int], np.ndarray] = {}
    for entry, f in zip(data["displacements"], forces):
        key = (int(entry["atom"]), "xyz".index(entry["axis"]))
        (plus if entry["sign"] > 0 else minus)[key] = f
    for (atom, axis), f_plus in plus.items():
        if (atom, axis) not in minus:
            raise ValueError(f"No minus displacement recorded for atom {atom}, axis {'xyz'[axis]}")
        rows[position[atom], :, axis, :] = -(f_plus - minus[(atom, axis)]) / (2.0 * distance)
    return DisplacementRows(
        structure=structure,
        displaced=tuple(atoms),
        rows=rows,
        distance=distance,
        radius=float(provenance["displace_within_ang"]),
        defect_frac_coords=tuple(float(c) for c in provenance["defect_frac_coords"]),
        n_calcs=len(data["displacements"]),
        poscar_sha256=provenance.get("poscar_sha256"),
        charge=charge_info["charge"] if charge_info["status"] in ("neutral", "charged") else None,
        charge_info=charge_info,
        level=_run_level_or_none(vaspruns[0]),
    )


def _run_level_or_none(vasprun: Path) -> dict | None:
    """The displacement runs' functional and U (``backends.mlip.run_level``),
    or ``None`` where neither the INCAR nor vasprun.xml's echo of it can be
    read: then the mlip filler records the level as not checked."""
    from .backends.mlip import run_level

    try:
        return run_level(vasprun)
    except Exception:  # noqa: BLE001 -- provenance for the mlip level check, never a precondition
        return None


def _runs_charge_info(vaspruns, what: str) -> dict:
    """The charge state of every run of one calculation, from each run's
    NELECT and POTCAR valences (``_model_checks.runs_charge_info``): all of
    them, not the first, and refused when known charges differ. A run that
    does not carry the fields (a trimmed fixture) makes the charge
    ``unknown``, never neutral; one whose fields are malformed makes it
    ``unreadable``."""
    from ._model_checks import require_consistent, runs_charge_info

    return require_consistent(runs_charge_info(vaspruns, what))


def _force_runs(directory: Path) -> list[Path]:
    """The force runs of an IR calculation of any layout: a
    ``displace_within`` calculation's displacements, a Phonopy root's
    ``phonon_displacements/disp-*``, or a VASP IBRION=5-8 run's own
    output."""
    if is_partial_hessian_directory(directory):
        data = read_manifest(directory / _PARTIAL_HESSIAN_YAML, _PARTIAL_SCHEMA_VERSION)
        return [_force_output(directory / entry["dir"], "vasprun.xml") for entry in data["displacements"]]
    if is_dfpt_directory(directory):
        return [directory]
    return [_force_output(d, "vasprun.xml") for d in sorted((directory / "phonon_displacements").glob("disp-*"))]


def calculation_charge_info(directory: str | Path) -> dict:
    """The charge record of the force runs of an IR calculation of any
    layout (``_force_runs``)."""
    directory = Path(directory)
    return _runs_charge_info(_force_runs(directory), f"the force runs of {directory}")


def partial_hessian_modes(
    output_dir: str | Path, vasprun_name: str = "vasprun.xml", allow_unconverged: bool = False,
) -> tuple[np.ndarray, np.ndarray, Structure, dict]:
    """``(frequencies_cm1, eigendisplacements, structure, provenance)``
    from a ``displace_within`` calculation: the modes of the partial
    Hessian of the displaced atoms (the ``clamped`` filler).

    Phi_(a,alpha),(b,beta) = -(F_b,beta(+) - F_b,beta(-)) / (2 d), from
    the central difference of the forces on the displaced atoms b when atom
    a is moved by +/- d along alpha. The block is symmetrised, mass-
    weighted with Phonopy's masses (as the full route's modes are) and
    diagonalised. The eigendisplacements are mass-weighted, with zero
    motion on every fixed atom, in the shape every downstream consumer
    takes; there are 3 x (displaced atoms) modes. No acoustic sum rule
    applies: with the rest of the crystal clamped there are no rigid
    translations. The forces on the fixed atoms are read too, but only a
    filler can use them (``hessian.py``, ``gamma_modes(fill=...)``).

    A displacement run whose SCF stopped at NELM short of EDIFF is
    refused; ``allow_unconverged=True`` reads it anyway and records it
    under ``scf_convergence`` (``_convergence.py``).
    """
    from scipy.constants import atomic_mass, c, e, pi

    output_dir = Path(output_dir)
    with scf_gate(allow_unconverged) as gate:
        rows = _partial_hessian_rows(output_dir, vasprun_name)
    structure = rows.structure
    atoms = list(rows.displaced)
    n = len(atoms)
    hessian = rows.rows[:, atoms].transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    hessian = 0.5 * (hessian + hessian.T)

    masses = np.asarray(pmg_to_phonopy(structure).masses)[atoms]
    weights = np.repeat(np.sqrt(masses), 3)
    eigenvalues, eigenvectors = np.linalg.eigh(hessian / np.outer(weights, weights))
    # eV / (A^2 amu) -> (rad/s)^2 -> cm^-1, imaginary as negative.
    omega = np.sqrt(np.abs(eigenvalues) * e / (1e-20 * atomic_mass))
    freqs_cm1 = np.sign(eigenvalues) * omega / (2.0 * pi * c * 100.0)

    eigendisplacements = np.zeros((3 * n, len(structure), 3))
    for m in range(3 * n):
        eigendisplacements[m, atoms] = (eigenvectors[:, m] / weights).reshape(n, 3)

    imaginary = sorted(freqs_cm1[freqs_cm1 < -20.0].tolist())
    if imaginary:
        warnings.warn(
            f"{len(imaginary)} partial-Hessian mode(s) below -20 cm^-1 in {output_dir}: "
            f"{imaginary} cm^-1 -- check the displacement calculations converged and "
            "that the structure was a genuine minimum.",
            stacklevel=2,
        )
    return freqs_cm1, eigendisplacements, structure, {
        "mode_source": "partial_hessian",
        "partial_hessian": {
            "filler": "clamped",
            "displace_within_ang": rows.radius,
            "displaced_atoms": atoms,
            "defect_frac_coords": list(rows.defect_frac_coords),
            "note": PARTIAL_HESSIAN_NOTE,
        },
        "n_displacement_calcs": rows.n_calcs,
        **gate.provenance(),
    }


def _phonon_with_force_constants(structure: Structure, force_constants: np.ndarray) -> "Phonopy":
    """A Phonopy object of ``structure`` as its own unit cell (like
    ``parse_dfpt_force_constants``'s), holding ``force_constants`` as they
    are: no symmetrisation of Phonopy's on top."""
    from phonopy import Phonopy

    phonon = Phonopy(pmg_to_phonopy(structure), supercell_matrix=_IDENTITY, primitive_matrix="P")
    phonon.force_constants = force_constants
    return phonon


def _hybrid_phonon(output_dir: Path, filler, vasprun_name: str = "vasprun.xml") -> tuple["Phonopy", dict]:
    """The Phonopy object of a hybrid Hessian (``hessian.py``): the DFT
    rows of a ``displace_within`` calculation, ``filler`` for the pairs
    outside R, the acoustic sum rule restored. Returns it with the record
    every spectrum from this route carries."""
    from .hessian import (
        ACOUSTIC_TOLERANCE_CM1,
        HYBRID_HESSIAN_NOTES,
        assemble_hybrid_force_constants,
    )

    rows = _partial_hessian_rows(output_dir, vasprun_name)
    filler_fc, filler_record, cutoff = filler.force_constants(rows)
    force_constants, assembly = assemble_hybrid_force_constants(rows, filler_fc, cutoff=cutoff)
    phonon = _phonon_with_force_constants(rows.structure, force_constants)

    phonon.run_qpoints([[0.0, 0.0, 0.0]])
    freqs = phonon.qpoints.frequencies[0] * THZ_TO_CM1
    acoustic = sorted(freqs.tolist(), key=abs)[:3]
    if max(abs(f) for f in acoustic) > ACOUSTIC_TOLERANCE_CM1:
        warnings.warn(
            f"The three rigid translations of the hybrid Hessian in {output_dir} sit at "
            f"{', '.join(f'{f:.2f}' for f in acoustic)} cm^-1 after the acoustic sum rule "
            f"was restored, not within {ACOUSTIC_TOLERANCE_CM1:g} cm^-1 of zero, so they "
            "would show up in the spectrum. What is left of the sum rule is the "
            "antisymmetric part of each row sum (recorded under acoustic_sum_rule): the "
            "DFT rows and the filler disagree where they meet. Check the bulk or potential "
            "used the same settings as the displacement runs.",
            stacklevel=3,
        )
    _warn_if_imaginary(phonon, output_dir, f"hybrid Hessian, {filler.name} filler")

    provenance = {
        "mode_source": "hybrid_hessian",
        "hybrid_hessian": {
            "filler": filler.name,
            "displace_within_ang": rows.radius,
            "displaced_atoms": list(rows.displaced),
            "defect_frac_coords": list(rows.defect_frac_coords),
            **assembly,
            "acoustic_cm1": [round(f, 4) for f in acoustic],
            "defect_poscar_sha256": rows.poscar_sha256,
            "note": HYBRID_HESSIAN_NOTES[filler.name],
            filler.name: filler_record,
        },
        "n_displacement_calcs": rows.n_calcs,
    }
    return phonon, provenance


def _refuse_fill_off_partial(fill, directory: Path) -> None:
    """A filler only fills what a ``displace_within`` calculation lacks."""
    from .hessian import resolve_filler

    filler = resolve_filler(fill)
    if filler.name != "clamped":
        raise ValueError(
            f"fill={filler!r} applies to a displace_within calculation, and {directory} is "
            "not one: it has the force constants of every atom already."
        )


def read_ir_manifest(output_dir: str | Path) -> dict:
    """Reload ``ir_manifest.yaml``'s ``provenance`` (``displacements_
    vasp_binary``/``born_charges_vasp_binary``, see ``generate_ir_
    calculation``'s docstring for why this manifest is separate from
    Phonopy's own ``phonopy_disp.yaml``) -- written by ``generate_ir_
    calculation`` but, unlike every other technique's manifest, not
    otherwise reloaded anywhere in this package: ``parse_force_sets``
    reloads ``phonopy_disp.yaml`` directly (the dataset it actually needs),
    so ``ir_manifest.yaml``'s own provenance had no reader of its own. This
    is that reader, for the same "check which VASP binary a submission
    script should invoke without re-deriving it" use every other
    technique's manifest supports (see ``vasp_binary.py``'s module
    docstring).
    """
    output_dir = Path(output_dir)
    manifest = read_manifest(
        output_dir / "ir_manifest.yaml", _MANIFEST_SCHEMA_VERSION,
        not_found_hint="run generate_ir_calculation first",
    )
    return manifest["provenance"]


# ---------------------------------------------------------------------------
# Parse: VASP outputs -> force constants, Born charges, Gamma-point spectrum
# ---------------------------------------------------------------------------


def _no_phonopy_yaml_message(output_dir: Path, yaml_path: Path) -> str:
    """The refusal for a folder without phonopy_disp.yaml: what it holds, and
    the two layouts the IR parse reads."""
    names = sorted(p.name for p in output_dir.iterdir()) if output_dir.is_dir() else []
    held = ", ".join(names[:12]) + (f" and {len(names) - 12} more" if len(names) > 12 else "")
    text = (
        f"{yaml_path} not found, so {output_dir} is not a `spec ir setup` folder; "
        "nor is it a finished VASP IBRION = 5-8 run (no vasprun.xml with a dynmat "
        "block, no OUTCAR with SECOND DERIVATIVES), the other layout the IR parse "
        f"reads. It holds: {held or 'nothing'}."
    )
    if "SPOSCAR" in names:
        text += (
            " SPOSCAR is what `phonopy -d` writes, so this looks like a phonopy "
            "setup made outside this package: its phonopy_disp.yaml and every "
            "displacement's vasprun.xml (under phonon_displacements/disp-NNN/) "
            "are needed, and are not here."
        )
    return text


def parse_force_sets(
    output_dir: str | Path,
    vasprun_name: str = "vasprun.xml",
    phonopy_yaml: str | Path | None = None,
    write_force_sets: bool = True,
    allow_unconverged: bool = False,
) -> "Phonopy":
    """Collect forces from finished displacement calculations and build the
    force constants of the (defect) supercell.

    Expects the layout written by ``generate_ir_calculation``:
    ``output_dir/phonopy_disp.yaml`` plus one ``vasprun.xml`` per
    ``output_dir/phonon_displacements/disp-*/`` (in the same order the
    directories were created — enforced by the zero-padded numbering).

    Also writes ``output_dir/FORCE_SETS`` (standard Phonopy bookkeeping, and
    lets you re-run ``phonopy.load`` directly later without repeating the
    parse), unless ``write_force_sets=False``: a calculation only borrowed,
    as the bulk of a hybrid Hessian is, is read and left as it was. Returns
    the ``Phonopy`` object with force constants produced.

    A displacement run whose SCF stopped at NELM short of EDIFF is
    refused: VASP exits normally then, and its forces are noise.
    ``allow_unconverged=True`` reads it anyway, with a warning
    (``_convergence.py``).
    """
    _require_phonopy()
    import phonopy as phonopy_module
    from phonopy.file_IO import write_FORCE_SETS
    from phonopy.interface.vasp import parse_set_of_forces

    output_dir = Path(output_dir)
    yaml_path = Path(phonopy_yaml) if phonopy_yaml else output_dir / "phonopy_disp.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(_no_phonopy_yaml_message(output_dir, yaml_path))
    # is_nac=False: Born charges are applied directly to the raw
    # eigendisplacements in gamma_point_ir_spectrum, not via Phonopy's own
    # non-analytic-term correction (which needs a q-direction we don't have
    # a principled choice for at a bare Gamma point) — so don't let a stray
    # BORN file in the working directory change the dynamical matrix here.
    phonon = phonopy_module.load(yaml_path, produce_fc=False, is_nac=False)

    disp_dirs = sorted((output_dir / "phonon_displacements").glob("disp-*"))
    n_expected = len(phonon.supercells_with_displacements)
    if len(disp_dirs) != n_expected:
        raise ValueError(
            f"Found {len(disp_dirs)} 'disp-*' directories under {output_dir} "
            f"but {yaml_path.name} expects {n_expected} displacements"
        )

    vaspruns = [d / vasprun_name for d in disp_dirs]
    missing = [str(v) for v in vaspruns if not v.exists()]
    if missing:
        raise FileNotFoundError(f"Missing force output(s): {missing}")
    with scf_gate(allow_unconverged):
        require_scf_converged(vaspruns, "displacement runs")

    result = parse_set_of_forces(phonon.dataset["natom"], vaspruns, verbose=False)
    if not result:
        raise ValueError(
            f"Failed to parse forces from one or more of {vaspruns} — check "
            "the calculations converged and wrote consistent atom counts"
        )

    phonon.forces = result["forces"]
    if write_force_sets:
        write_FORCE_SETS(phonon.dataset, filename=output_dir / "FORCE_SETS")
    phonon.produce_force_constants()
    # Acoustic sum rule + permutation symmetry: for a defect cell there is
    # little to no space-group symmetry left to constrain the force
    # constants, so numerical noise in the DFT forces otherwise leaks
    # straight into spurious low-frequency/imaginary modes.
    phonon.symmetrize_force_constants()

    # Cheap sanity check on the bare force constants (no Born charges/NAC
    # yet -- that only matters for the frequencies once gamma_point_ir_
    # spectrum's nac=True is used, see there). A handful of modes a few
    # cm^-1 on the imaginary side is normal numerical noise on the acoustic
    # branch; anything past -20 cm^-1 is not, and usually means an
    # unconverged relaxation, noisy displacement forces (tighten
    # EDIFF/EDIFFG), or a genuine structural instability at this geometry.
    phonon.run_qpoints([[0.0, 0.0, 0.0]])
    freqs_check = phonon.qpoints.frequencies[0] * THZ_TO_CM1
    imaginary = sorted(freqs_check[freqs_check < -20.0].tolist())
    if imaginary:
        warnings.warn(
            f"{len(imaginary)} Gamma-point mode(s) below -20 cm^-1 in "
            f"{output_dir} (bare force constants, no NAC): {imaginary} "
            "cm^-1 -- check the displacement calculations converged and "
            "that the starting structure was a genuine minimum.",
            stacklevel=2,
        )

    return phonon


def parse_born_charges(
    output_dir: str | Path,
    vasprun_name: str = "vasprun.xml",
    outcar_name: str = "OUTCAR",
    allow_unconverged: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Parse the per-atom Born effective-charge tensors and the electronic
    dielectric tensor from the LEPSILON output written to
    ``output_dir/born_charges/`` by ``generate_ir_calculation``.

    Tries ``vasprun_name`` (default ``vasprun.xml``, via Phonopy's own
    ``VasprunxmlExpat`` parser) first; if that file isn't present, falls
    back to ``outcar_name`` (default ``OUTCAR``, via ``pymatgen.io.vasp.
    outputs.Outcar.read_lepsilon()``, which parses both the "BORN EFFECTIVE
    CHARGES" and "MACROSCOPIC STATIC DIELECTRIC TENSOR" blocks from the
    same LEPSILON run). Real VASP writes both files for the same
    calculation, but only one may actually be kept around depending on the
    workflow -- e.g. this package's own real-output test fixture
    (``tests/data/CdTe_bulk_IR/born_charges/``) ships only an ``OUTCAR``.
    Both give the same physical quantities; ``vasprun.xml`` is tried first
    only because that path was implemented and tested here first, not
    because it's more authoritative. The OUTCAR path reads via
    ``_outcar.load_outcar_for_reading`` rather than a bare ``Outcar(
    outcar_path)`` -- see that module's docstring for why a plain
    construction is not safe here (pymatgen's own eager, unrelated
    ``__init__`` parse can crash on a block this function never asked
    about, on a genuinely truncated real OUTCAR just as much as an
    incomplete synthetic test fixture).

    Returns ``(born_charges, epsilon)``: ``born_charges`` has shape
    ``(natoms, 3, 3)`` in POSCAR order, *unreduced* by symmetry — this is
    the full per-atom set ``ir_spectrum_from_arrays`` needs for its sum over
    atoms, as opposed to Phonopy's own ``BORN`` file (used for LO-TO
    non-analytic corrections), which keeps only symmetry-independent atoms.
    ``epsilon`` has shape ``(3, 3)`` (electronic/high-frequency part).

    A LEPSILON run whose SCF stopped at NELM short of EDIFF is refused;
    ``allow_unconverged=True`` reads it anyway, with a warning
    (``_convergence.py``).
    """
    with scf_gate(allow_unconverged):
        return _read_lepsilon(
            Path(output_dir) / "born_charges", vasprun_name, outcar_name,
            missing_hint="run generate_ir_calculation first, or check outcar_name/"
                         "vasprun_name if the LEPSILON output was renamed",
        )


def _read_lepsilon(
    born_dir: Path, vasprun_name: str = "vasprun.xml", outcar_name: str = "OUTCAR",
    missing_hint: str = "is this a finished LEPSILON calculation?",
) -> tuple[np.ndarray, np.ndarray]:
    """Born charges and eps_inf from a LEPSILON run's own directory:
    ``born_charges/`` of a generate_ir_calculation root, or a VASP
    second-derivative run, which carries them itself."""
    vasprun_path = born_dir / vasprun_name

    if vasprun_path.exists():
        _require_phonopy()
        from phonopy.interface.vasp import VasprunxmlExpat, get_io_module_to_decompress

        require_scf_converged([vasprun_path], "LEPSILON runs")
        myio = get_io_module_to_decompress(vasprun_path)
        with myio.open(vasprun_path, "rb") as f:
            vasprun = VasprunxmlExpat(f)
            vasprun.parse()

        born = vasprun.born
        if born.size == 0:
            raise ValueError(
                f"No Born effective charges found in {vasprun_path} — was "
                "this a LEPSILON=.TRUE. calculation?"
            )
        return born, vasprun.epsilon

    outcar_path = born_dir / outcar_name
    if not outcar_path.exists():
        raise FileNotFoundError(
            f"Neither {vasprun_path} nor {outcar_path} found — {missing_hint}"
        )

    from ._outcar import load_outcar_for_reading

    require_scf_converged([outcar_path], "LEPSILON runs")
    outcar = load_outcar_for_reading(outcar_path)
    outcar.read_lepsilon()
    born = np.asarray(outcar.born)
    if born.size == 0:
        raise ValueError(
            f"No Born effective charges found in {outcar_path} — was this "
            "a LEPSILON=.TRUE. calculation?"
        )
    return born, np.asarray(outcar.dielectric_tensor)


# ---------------------------------------------------------------------------
# VASP's own second derivatives: IBRION=7/8 (DFPT) or 5/6 (finite
# differences inside VASP), with LEPSILON in the same run
# ---------------------------------------------------------------------------
#
# One VASP run then holds everything an IR spectrum needs: the force
# constants (vasprun.xml's mass-weighted Hessian, or the OUTCAR's SECOND
# DERIVATIVES block), the Born charges and eps_inf. Both force-constant
# formats are read through Phonopy's own readers -- the ones behind
# `phonopy --fc vasprun.xml` / `--fc OUTCAR` -- into the same Phonopy
# object the finite-displacement route builds, so everything downstream
# (eigendisplacements, intensities, Raman's mode source) is shared.

#: How far eps_ion rebuilt from the parsed modes and Born charges may sit
#: from the ionic dielectric tensor VASP printed for the same run, as
#: ||difference|| / ||eps_ion VASP|| (Frobenius norms), before the parse is
#: refused. A hand check on NFPP (104 atoms, DFT+U) agreed to 0.6%:
#: diag(5.21, 4.55, 4.66) against VASP's diag(5.23, 4.58, 4.69). Anything
#: near 5% means the modes and the Born charges are not describing the
#: same calculation.
EPS_ION_TOLERANCE = 0.05


def _file_mentions(path: Path, needle: str) -> bool:
    with open(path, errors="replace") as handle:
        return any(needle in line for line in handle)


def _second_derivative_source(directory: Path) -> Path | None:
    """The file holding VASP's second derivatives in ``directory``:
    vasprun.xml if it has a dynmat block, else an OUTCAR with SECOND
    DERIVATIVES, else ``None``."""
    vasprun = directory / "vasprun.xml"
    if vasprun.exists() and _file_mentions(vasprun, "<dynmat"):
        return vasprun
    outcar = directory / "OUTCAR"
    if outcar.exists() and _file_mentions(outcar, " SECOND DERIVATIVES"):
        return outcar
    return None


def is_dfpt_directory(directory: str | Path) -> bool:
    """True for a finished VASP second-derivative run (IBRION=5-8) in
    ``directory`` itself, as opposed to a ``generate_ir_calculation`` root
    (which has a ``phonopy_disp.yaml`` and no VASP output of its own)."""
    directory = Path(directory)
    if (directory / "phonopy_disp.yaml").exists():
        return False
    return _second_derivative_source(directory) is not None


def _run_structure(directory: Path) -> Structure:
    for name in ("POSCAR", "CONTCAR"):
        if (directory / name).exists():
            return Structure.from_file(directory / name)
    raise FileNotFoundError(
        f"{directory} has no POSCAR or CONTCAR: the cell the force constants "
        "belong to is needed to build the modes"
    )


def _warn_if_imaginary(phonon: "Phonopy", directory: Path, what: str) -> None:
    """A handful of modes a few cm^-1 imaginary is noise on the acoustic
    branch; past -20 cm^-1 it is not."""
    phonon.run_qpoints([[0.0, 0.0, 0.0]])
    freqs = phonon.qpoints.frequencies[0] * THZ_TO_CM1
    imaginary = sorted(freqs[freqs < -20.0].tolist())
    if imaginary:
        warnings.warn(
            f"{len(imaginary)} Gamma-point mode(s) below -20 cm^-1 in "
            f"{directory} ({what}): {imaginary} cm^-1 -- check the "
            "calculation converged and that the starting structure was a "
            "genuine minimum.",
            stacklevel=3,
        )


def parse_dfpt_force_constants(
    directory: str | Path, symprec: float = 1e-5, allow_unconverged: bool = False,
) -> "Phonopy":
    """Force constants from a finished VASP IBRION=5-8 run in
    ``directory``, as a Phonopy object of that cell (treated as its own
    unit cell, like ``parse_force_sets``'s).

    Read with Phonopy's own readers: vasprun.xml's Hessian, which VASP
    writes mass-weighted (Phonopy multiplies the masses VASP used back
    in, and converts VASP 6's THz^2 unit), or failing that the OUTCAR's
    SECOND DERIVATIVES block. The structure is the run's POSCAR. The force
    constants are symmetrised (acoustic sum rule and index permutation),
    as the finite-displacement route's are. A run whose SCF stopped at
    NELM short of EDIFF is refused unless ``allow_unconverged=True``
    (``_convergence.py``).
    """
    _require_phonopy()
    from phonopy import Phonopy
    from phonopy.interface.vasp import get_force_constants_OUTCAR, parse_force_constants

    directory = Path(directory)
    source = _second_derivative_source(directory)
    if source is None:
        raise FileNotFoundError(
            f"No VASP second derivatives in {directory}: neither a vasprun.xml "
            "with a dynmat block nor an OUTCAR with SECOND DERIVATIVES. Is "
            "this a finished IBRION=7/8 (or 5/6) calculation?"
        )
    with scf_gate(allow_unconverged):
        require_scf_converged([source], "second-derivative runs")
    structure = _run_structure(directory)
    if source.name == "vasprun.xml":
        fc, _ = parse_force_constants(source)
    else:
        fc = get_force_constants_OUTCAR(source)
    fc = np.asarray(fc, dtype=float)
    natoms = len(structure)
    if fc.shape != (natoms, natoms, 3, 3):
        raise ValueError(
            f"{source} holds force constants for {fc.shape[0]} atoms, but the "
            f"run's structure has {natoms}"
        )

    phonon = Phonopy(
        pmg_to_phonopy(structure), supercell_matrix=_IDENTITY,
        primitive_matrix="P", symprec=symprec,
    )
    phonon.force_constants = fc
    phonon.symmetrize_force_constants()
    _warn_if_imaginary(phonon, directory, f"force constants from {source.name}")
    return phonon


def ionic_dielectric_tensor(
    frequencies_cm1: np.ndarray,
    eigendisplacements: np.ndarray,
    born_charges: np.ndarray,
    volume_ang3: float,
    n_acoustic: int = 3,
) -> np.ndarray:
    """The ionic contribution to the static dielectric tensor, from the
    Gamma modes and the Born charges:

        eps_ion_ij = e^2 / (eps_0 V u) Sum_m z_m,i z_m,j / omega_m^2,
        z_m = Sum_a Z*_a . X_m,a

    with ``X`` the mass-weighted eigendisplacements in amu^-1/2 (as
    ``phonons.gamma_eigendisplacements`` returns them), ``V`` the cell
    volume and ``u`` the atomic mass unit. The ``n_acoustic`` modes of
    smallest |omega| are left out: rigid translations, which the sum rule
    makes dipole-free. An imaginary mode enters with omega^2 < 0, as it
    does in the inverse of the force constants VASP uses.
    """
    from scipy.constants import atomic_mass, c, e, epsilon_0, pi

    freqs = np.asarray(frequencies_cm1, dtype=float)
    disp = np.asarray(eigendisplacements, dtype=float)
    zstar = np.asarray(born_charges, dtype=float)
    keep = np.argsort(np.abs(freqs))[n_acoustic:]

    z = np.einsum("aik,mak->mi", zstar, disp[keep])
    omega = 2.0 * pi * c * 100.0 * freqs[keep]  # cm^-1 -> rad/s
    omega_sq = np.sign(omega) * omega**2
    prefactor = e**2 / (epsilon_0 * volume_ang3 * 1e-30 * atomic_mass)
    return prefactor * np.einsum("mi,mj,m->ij", z, z, 1.0 / omega_sq)


def _vasprun_varray(path: Path, name: str) -> np.ndarray | None:
    import xml.etree.ElementTree as ET

    for _, element in ET.iterparse(path):
        if element.tag == "varray" and element.attrib.get("name") == name:
            return np.array([[float(x) for x in v.text.split()] for v in element.findall("v")])
    return None


def _vasp_ionic_dielectric(directory: Path) -> tuple[np.ndarray | None, Path | None]:
    """The eps_ion VASP printed for this run (OUTCAR first, then
    vasprun.xml's epsilon_ion), or ``(None, None)``."""
    outcar = directory / "OUTCAR"
    if outcar.exists():
        from ._outcar import load_outcar_for_reading

        reader = load_outcar_for_reading(outcar)
        try:
            reader.read_lepsilon_ionic()
        except Exception:  # noqa: BLE001 -- absent or truncated: try vasprun.xml
            pass
        else:
            tensor = np.asarray(reader.dielectric_ionic_tensor, dtype=float)
            if np.any(tensor):  # pymatgen leaves zeros when the block is absent
                return tensor, outcar
    vasprun = directory / "vasprun.xml"
    if vasprun.exists():
        tensor = _vasprun_varray(vasprun, "epsilon_ion")
        if tensor is not None and tensor.shape == (3, 3):
            return tensor, vasprun
    return None, None


def _eps_ion_check(
    directory: Path,
    recomputed: np.ndarray,
    tolerance: float = EPS_ION_TOLERANCE,
) -> dict:
    """Compare eps_ion rebuilt from the parsed modes and Born charges with
    the one VASP printed for the same run. Returns the record for the
    Spectrum's metadata, ``status`` "passed", "failed" (with the refusal
    text under ``message``) or "not available"."""
    vasp, source = _vasp_ionic_dielectric(directory)
    if vasp is None:
        return {"status": "not available: VASP printed no ionic dielectric tensor"}
    deviation = float(np.linalg.norm(recomputed - vasp) / np.linalg.norm(vasp))
    record = {
        "status": "passed" if deviation <= tolerance else "failed",
        "vasp": np.round(vasp, 4).tolist(),
        "recomputed": np.round(recomputed, 4).tolist(),
        "relative_deviation": deviation,
        "tolerance": tolerance,
        "source": str(source),
    }
    if deviation > tolerance:
        record["message"] = (
            "eps_ion rebuilt from the parsed modes and Born charges, "
            f"diag({', '.join(f'{v:.3g}' for v in np.diag(recomputed))}), differs "
            f"from the ionic dielectric tensor VASP printed in {source}, "
            f"diag({', '.join(f'{v:.3g}' for v in np.diag(vasp))}), by "
            f"{deviation:.1%} (tolerance {tolerance:.0%}). The modes and the "
            "Born charges are not describing the same calculation: check the "
            "POSCAR is the cell VASP ran and that the Born charges come from "
            "this run. eps_ion goes as 1/omega^2, so a soft or imaginary mode "
            "can also move it. Pass check_eps_ion=False (CLI: "
            "--no-eps-ion-check) to parse anyway."
        )
    return record


def _born_and_epsilon(directory: Path) -> tuple[np.ndarray, np.ndarray]:
    """Born charges and eps_inf for either layout: a VASP second-derivative
    run carries them itself, a generate_ir_calculation root in
    born_charges/."""
    if is_dfpt_directory(directory):
        return _read_lepsilon(directory)
    return parse_born_charges(directory)


def nep_phonon(
    ir_dir: str | Path | None,
    provider,
    structure: Structure | None = None,
    backend: str = "nep",
    fill=None,
    distance: float = 0.01,
    validation: dict | None = None,
    check: bool = True,
    allow_level_mismatch: bool = False,
) -> tuple["Phonopy", dict]:
    """The Phonopy object whose force constants come from a model rather
    than from VASP, and the record a spectrum built on it carries.

    The cell is ``structure`` if given, otherwise ``mode_cell(ir_dir)`` --
    defaulting to the DFT calculation's own cell on purpose, because the
    comparison this backend exists to make is only meaningful on the same
    atoms in the same order: the model's modes against the DFT modes of
    *that* cell, and the model's modes against the DFT Born charges of that
    cell.

    What this does and does not replace
    -----------------------------------
    Force constants only. Born charges still come from DFT -- from the
    directory's own ``born_charges/``, or from a donor through
    ``gamma_point_ir_spectrum(born_from=...)`` for a charged cell. A NEP
    potential model has no dielectric response at all; a qNEP one does
    carry Born charges, and ``NEPForceProvider.born_charges`` exposes them,
    but using them is a separate choice and not what ``--backend nep``
    does today.

    ``fill`` is refused: a filler completes the part of a Hessian that DFT
    did not cover, and here the model covers all of it.

    The checks are the hybrid route's (``hessian.MLIPFiller``), through the
    same ``_model_checks``: the charge state of ``ir_dir``'s force runs
    (all of them) against the model's training charge -- a known mismatch
    raises, anything unchecked warns and is recorded so; the
    finite-difference reciprocity refusal and the residual forces
    (``whole_cell_force_constants``; ``check=False`` lets a non-reciprocal
    model through, recorded); and ``validation``, a
    ``backends.mlip.validate_model`` record, decides ``validated`` only for
    the same weights within its scope. With ``structure`` and no
    ``ir_dir``, the cell's charge is unknown and recorded as such.

    The level of theory is checked as the hybrid route checks it
    (``backends.mlip.compare_levels``, part 1b): the functional and the
    Hubbard U of ``ir_dir``'s force runs against the model's training
    level. There is no seam here, but the cell was relaxed, and the Born
    charges computed, at the runs' level, so a model fitted to another one
    is refused before it is called. ``allow_level_mismatch=True`` accepts
    the difference and records it under ``training_level``; a level that
    cannot be read on either side is recorded as not checked.
    """
    if fill is not None and getattr(fill, "name", fill) != "clamped":
        raise ValueError(
            f"fill={fill!r} and backend={backend!r} are alternatives, not a pair: a filler "
            "completes the atoms a displace_within calculation left out, while this backend "
            "computes the force constants of every atom from the model. Use --fill mlip "
            "--model <nep.txt or any potential> for the hybrid (DFT rows near the defect, the "
            "model outside), or --backend nep --model ... for the whole cell."
        )
    if provider is None:
        raise ValueError(f"backend={backend!r} needs a force provider (CLI: --model)")

    if structure is None:
        if ir_dir is None:
            raise ValueError(
                f"backend={backend!r} needs either a directory to take the cell from or an "
                "explicit structure"
            )
        structure = mode_cell(ir_dir)

    from ._model_checks import check_charge_compatibility, model_charge_capability
    from .backends.mlip import WHOLE_CELL_LEVELS, compare_levels, level_refusal
    from .backends.nep import whole_cell_force_constants
    from .hessian import _validation_record

    model = getattr(provider, "record", None)
    species = sorted({site.specie.symbol for site in structure})
    # Checked before the 6N force calls: a known physical mismatch is
    # refused before any model time is spent.
    calculation = (calculation_charge_info(ir_dir) if ir_dir is not None else
                   {"status": "unknown", "charge": None, "source": None,
                    "detail": "structure= given without a calculation directory"})
    charge_check = check_charge_compatibility(
        model_charge_capability(model, provider), calculation,
        route=f"whole cell, --backend {backend}", stacklevel=4,
    )
    runs = _force_runs(Path(ir_dir)) if ir_dir is not None else []
    levels = compare_levels(model, _run_level_or_none(runs[0]) if runs else None, species)
    if ir_dir is None and (model or {}).get("training_level") is not None:
        levels["status"] = "not checked: structure= given without a calculation directory"
    refusal = level_refusal(levels, WHOLE_CELL_LEVELS)
    if refusal and not allow_level_mismatch:
        raise ValueError(refusal)
    if refusal:
        levels = {**levels, "accepted": "allow_level_mismatch=True"}
    force_constants, record = whole_cell_force_constants(provider, structure, distance=distance, check=check)
    phonon = _phonon_with_force_constants(structure, force_constants)
    _warn_if_imaginary(phonon, Path(ir_dir) if ir_dir else Path("."), f"{backend} force constants")

    return phonon, {
        "mode_source": backend,
        "backend": backend,
        backend: {
            **record,
            "model": model,
            "provider": repr(provider),
            "cell_from": "structure=" if ir_dir is None else str(ir_dir),
            "charge_check": charge_check,
            "training_level": levels,
            **_validation_record(validation, model or {}, charge=calculation, species=species,
                                 route=f"whole cell, --backend {backend}"),
            "note": (
                "force constants of the whole cell from the model; Born charges still from "
                "DFT (ir.nep_phonon)"
            ),
        },
    }


def gamma_modes(
    ir_dir: str | Path,
    fill=None,
    backend: str = "vasp",
    provider=None,
    structure: Structure | None = None,
    backend_options: dict | None = None,
    allow_unconverged: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """``(frequencies_cm1, eigendisplacements, provenance)`` at Gamma, from
    whichever kind of IR calculation ``ir_dir`` holds: a
    ``generate_ir_calculation`` root (Phonopy finite displacements, or a
    ``displace_within`` partial Hessian) or a VASP IBRION=5-8 run. The mode
    source for both ``gamma_point_ir_spectrum`` and Raman setup (``spec
    raman setup --ir-dir``).

    ``fill`` (a ``displace_within`` calculation only): what describes the
    atoms outside R. ``None`` or ``"clamped"`` keeps them fixed (the
    partial Hessian); a ``hessian.BulkFiller`` or ``hessian.MLIPFiller``
    builds a hybrid Hessian of the whole cell (see ``hessian.py``).


    ``backend`` (``"vasp"`` by default, which is every existing caller)
    chooses where the force constants come from: ``"nep"`` takes them from
    ``provider`` for the whole cell instead of from the directory's VASP
    output (``nep_phonon``; ``backend_options`` are its ``validation`` and
    ``check``). The Born charges are not this function's business either
    way.

    A run whose SCF stopped at NELM short of EDIFF is refused, the bulk
    filler's included; ``allow_unconverged=True`` reads it anyway and
    records it in the provenance under ``scf_convergence``
    (``_convergence.py``)."""
    ir_dir = Path(ir_dir)
    if backend != "vasp":
        phonon, provenance = nep_phonon(ir_dir, provider, structure=structure,
                                        backend=backend, fill=fill, **(backend_options or {}))
        freqs_cm1, eigendisplacements = gamma_eigendisplacements(phonon)
        return freqs_cm1, eigendisplacements, provenance
    if backend_options:
        raise ValueError(f"backend_options={sorted(backend_options)} apply to a model backend, not to backend='vasp'")
    with scf_gate(allow_unconverged) as gate:
        if is_partial_hessian_directory(ir_dir):
            from .hessian import resolve_filler

            filler = resolve_filler(fill)
            if filler.name == "clamped":
                freqs_cm1, eigendisplacements, _, provenance = partial_hessian_modes(ir_dir)
            else:
                phonon, provenance = _hybrid_phonon(ir_dir, filler)
                freqs_cm1, eigendisplacements = gamma_eigendisplacements(phonon)
        else:
            _refuse_fill_off_partial(fill, ir_dir)
            phonon, provenance = _mode_phonon(ir_dir)
            freqs_cm1, eigendisplacements = gamma_eigendisplacements(phonon)
    return freqs_cm1, eigendisplacements, {**provenance, **gate.provenance()}


#: How far an atom may sit from its counterpart in the cell the modes were
#: computed on before a structure is refused as a different geometry (A):
#: ``_BORN_POSITION_WARN_ANG``, but a refusal here -- an eigendisplacement
#: applied about another geometry is not that mode, and a 0.05 A offset is
#: five times the default normal-coordinate step.
MODE_CELL_POSITION_TOLERANCE_ANG = _BORN_POSITION_WARN_ANG


def require_same_cell(reference: Structure, other: Structure, reference_name: str, other_name: str,
                      position_tolerance: float = MODE_CELL_POSITION_TOLERANCE_ANG) -> dict:
    """Refuse ``other`` unless it is ``reference``'s cell: the same atom
    count, the same species in the same order, the same lattice component
    by component (the Born-donor tolerances: Cartesian tensors and vectors
    are applied as they are, so a rotated cell is a different one), and
    every atom within ``position_tolerance`` A of its counterpart under the
    minimum image. Returns what was compared, for provenance."""
    if len(reference) != len(other):
        raise ValueError(f"{reference_name} has {len(reference)} atoms and {other_name} {len(other)}: "
                         "they must be the same cell")
    for i, (a, b) in enumerate(zip(reference, other)):
        if a.specie.symbol != b.specie.symbol:
            raise ValueError(
                f"{reference_name} and {other_name} differ in species order: first at atom {i} "
                f"({a.specie.symbol} against {b.specie.symbol}). Modes are applied per atom, by index"
            )
    ref_m, oth_m = np.asarray(reference.lattice.matrix), np.asarray(other.lattice.matrix)
    if not np.allclose(ref_m, oth_m, rtol=_BORN_LATTICE_RTOL, atol=_BORN_LATTICE_ATOL_ANG):
        raise ValueError(
            f"{reference_name} and {other_name} have different lattices (largest component difference "
            f"{float(np.abs(ref_m - oth_m).max()):.4g} A; rtol={_BORN_LATTICE_RTOL:g}, "
            f"atol={_BORN_LATTICE_ATOL_ANG:g} A)"
        )
    delta = np.asarray(other.frac_coords) - np.asarray(reference.frac_coords)
    delta -= np.round(delta)
    moved = np.linalg.norm(delta @ ref_m, axis=1)
    worst = int(np.argmax(moved)) if len(moved) else 0
    if len(moved) and moved[worst] > position_tolerance:
        raise ValueError(
            f"{other_name}'s atom {worst} ({other[worst].specie.symbol}) sits {moved[worst]:.3g} A from "
            f"{reference_name}'s (tolerance {position_tolerance:g} A): a different geometry, or a "
            "different atom order. Modes from one geometry are not the modes of another; use the cell "
            "the IR calculation was run on"
        )
    return {"atoms": len(reference), "largest_position_difference_ang": float(moved.max()) if len(moved) else 0.0,
            "position_tolerance_ang": position_tolerance}


def mode_cell(ir_dir: str | Path) -> Structure:
    """The cell whose modes ``gamma_modes(ir_dir)`` returns, for any of
    its three layouts."""
    ir_dir = Path(ir_dir)
    if is_partial_hessian_directory(ir_dir):
        data = read_manifest(ir_dir / _PARTIAL_HESSIAN_YAML, _PARTIAL_SCHEMA_VERSION)
        return Structure.from_dict(data["provenance"]["structure"])
    if is_dfpt_directory(ir_dir):
        return _run_structure(ir_dir)
    _require_phonopy()
    import phonopy as phonopy_module

    yaml_path = ir_dir / "phonopy_disp.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(
            f"{ir_dir} is none of the IR layouts: no partial_hessian.yaml, no VASP second "
            "derivatives, no phonopy_disp.yaml"
        )
    return phonopy_to_pmg(phonopy_module.load(yaml_path, produce_fc=False, is_nac=False).supercell)


def _mode_phonon(ir_dir: Path, write_force_sets: bool = True) -> tuple["Phonopy", dict]:
    """The Phonopy object with force constants for either layout, and
    where its modes came from. ``write_force_sets=False`` for a
    calculation that is only read (parse_force_sets)."""
    if is_dfpt_directory(ir_dir):
        return parse_dfpt_force_constants(ir_dir), {
            "mode_source": "dfpt",
            "second_derivatives_from": str(_second_derivative_source(ir_dir)),
        }
    phonon = parse_force_sets(ir_dir, write_force_sets=write_force_sets)
    return phonon, {
        "mode_source": "finite_displacement",
        "n_displacement_calcs": len(phonon.dataset["first_atoms"]),
    }


def born_charge_sum(born: np.ndarray) -> float:
    """``Tr(Sum_a Z*_a) / 3`` -- the isotropic part of the Born effective
    charges summed over every atom, in units of e.

    Should be zero, and the reason it should be is the acoustic sum rule:
    translating every ion rigidly through the cell creates no dipole, so
    the per-atom dipole derivatives have to cancel. In a *charged*
    supercell that argument does not hold, because the compensating
    jellium background does not translate with the ions -- the total force
    on the ions+electrons in a uniform field is ``q*E`` rather than zero,
    and the sum comes out near the cell's net charge instead. So this is
    an integer-scale diagnostic, not a precision one: on a neutral cell it
    is numerical noise (1.3e-14 on this repo's own real fixture), and when
    it is wrong it is wrong by about one electron.

    Deliberately reported and warned about here rather than inside
    ``parse_born_charges``, which stays a pure parser -- the diagnostic
    belongs where the physics is assembled (``gamma_point_ir_spectrum``),
    which is also why ``report._adapt_ir`` inherits it without
    ``report.py`` knowing anything about it.

    Only the isotropic part: an anisotropic Z* still has to sum to zero
    component by component, but the trace is what carries the net-charge
    signal and is the number worth putting in metadata. ``born.sum
    (axis=0)`` is available to any caller that wants the full tensor.
    """
    return float(np.trace(np.asarray(born, dtype=float).sum(axis=0)) / 3.0)


# The physics half of the two warnings below, identical in both and stated
# once: why a non-zero sum points at a charged cell rather than at sloppy
# convergence.
_BORN_SUM_WHY = (
    "The acoustic sum rule Sum_a Z*_a = 0 follows from translational "
    "invariance -- translating every ion rigidly creates no dipole. In a "
    "charged supercell that argument fails, because the compensating "
    "jellium background does not translate with the ions: the total force "
    "on ions+electrons in a uniform field is q*E, so the sum lands near "
    "the cell's net charge instead of zero. A sum a whole electron away "
    "from zero therefore points at LEPSILON having been run on a charged "
    "cell, where the dielectric response itself is ill-defined and the "
    "Z* are not the physical ones -- no post-hoc correction (potential "
    "alignment, FNV/Kumagai) repairs that, because what is broken is the "
    "response, not an energy zero."
)


def _warn_if_born_sum_nonzero(
    total: float, source: Path, *, borrowed: bool
) -> None:
    """Warn when ``born_charge_sum`` is an integer-scale distance from
    zero. Phrased on ``abs(total)`` and the nearest integer only: that the
    sum comes out near ``+q`` rather than ``-q`` is a sign convention this
    package has not verified against VASP's output, so nothing here
    depends on it.
    """
    if abs(total) <= _BORN_SUM_WARN_E:
        return
    nearest = int(round(total))
    where = (
        f"Born effective charges borrowed from {source} sum to "
        f"{total:+.3f} e, not 0 (nearest integer: {nearest:+d}) -- so the "
        "donor does not look like a neutral calculation either. "
        if borrowed
        else f"Born effective charges from {source} sum to {total:+.3f} e, "
        f"not 0 (nearest integer: {nearest:+d}). "
    )
    fix = (
        "born_from is meant to point at a *neutral* reference: a donor in "
        "another non-zero charge state swaps one ill-defined dielectric "
        "response for another rather than removing the problem."
        if borrowed
        else "Take the Born charges from a neutral calculation of the same "
        "supercell instead, via born_from= (CLI: --born-from) -- see "
        "gamma_point_ir_spectrum's docstring for what that does and does "
        "not fix."
    )
    warnings.warn(f"{where}{_BORN_SUM_WHY} {fix}", stacklevel=4)


# ---------------------------------------------------------------------------
# born_from: Born charges from a different calculation than the forces
# ---------------------------------------------------------------------------


def _check_born_from_layout(born_from: Path) -> None:
    """``born_from`` must be an IR calculation *root* (the thing
    ``generate_ir_calculation`` writes), not the LEPSILON directory inside
    it -- that way ``parse_born_charges`` works on it unchanged and the
    root's ``phonopy_disp.yaml`` is available as a fallback source for the
    donor cell."""
    if not born_from.exists():
        raise FileNotFoundError(
            f"born_from={born_from} does not exist. It must be a "
            "generate_ir_calculation output directory -- the same kind of "
            "directory as output_dir, containing a born_charges/ "
            "subdirectory."
        )
    if (born_from / "born_charges").is_dir() or is_dfpt_directory(born_from):
        return
    for name in ("vasprun.xml", "OUTCAR"):
        if (born_from / name).exists():
            raise ValueError(
                f"born_from={born_from} looks like a LEPSILON calculation "
                f"directory, not an IR calculation root: it has no "
                f"born_charges/ subdirectory, but it does contain {name}. "
                "born_from takes the same kind of directory as output_dir "
                "-- the generate_ir_calculation root, which *contains* "
                f"born_charges/. Pass {born_from.parent} instead."
            )


def _donor_cell(born_from: Path) -> tuple["PhonopyAtoms", Path]:
    """The donor's undisplaced cell, plus the file it came from (named in
    every error message below, since "which file do I fix" is the actual
    question).

    ``born_charges/POSCAR`` first: it is what the LEPSILON run actually
    read, so it is the direct evidence for the atom ordering the parsed
    Born charges are in. Read with ``phonopy.interface.vasp.read_vasp``
    rather than pymatgen's POSCAR reader because ``write_vasp`` is what
    wrote it. Falling back to ``phonopy_disp.yaml``'s supercell, which is
    the same cell by construction (``generate_ir_calculation`` writes that
    POSCAR *from* it) -- and is not a hypothetical fallback: this repo's
    own real-output fixture, tests/data/CdTe_bulk_IR/, ships an OUTCAR and
    no POSCAR at all, which is how a finished calculation often arrives.
    """
    _require_phonopy()
    if is_dfpt_directory(born_from):
        from phonopy.interface.vasp import read_vasp

        for name in ("POSCAR", "CONTCAR"):
            if (born_from / name).exists():
                return read_vasp(born_from / name), born_from / name
    poscar = born_from / "born_charges" / "POSCAR"
    if poscar.exists():
        from phonopy.interface.vasp import read_vasp

        return read_vasp(poscar), poscar

    yaml_path = born_from / "phonopy_disp.yaml"
    if yaml_path.exists():
        import phonopy as phonopy_module

        donor = phonopy_module.load(yaml_path, produce_fc=False, is_nac=False)
        return donor.supercell, yaml_path

    raise ValueError(
        f"Cannot verify that born_from={born_from} is the same cell as the "
        f"forces it will be combined with: neither {poscar} nor "
        f"{yaml_path} exists, so there is nothing to check the donor's "
        "atom ordering against. Borrowed Born charges are applied per "
        "atom, by index -- a silent ordering mismatch gives plausible, "
        "wrong intensities, which is the one failure mode this option "
        "must not have. Copy the POSCAR the LEPSILON run actually used "
        f"into {born_from / 'born_charges'}."
    )


def _min_image_distances(
    donor: "PhonopyAtoms", receiver: "PhonopyAtoms"
) -> np.ndarray:
    """Per-index distance (Angstrom) between the two cells' atoms, under
    the minimum-image convention. Only called once the lattices have been
    checked to agree, so the receiver's cell is used for both; the naive
    wrap to [-0.5, 0.5) is exact for the near-orthogonal supercells this
    workflow targets.
    """
    delta = np.asarray(donor.scaled_positions) - np.asarray(receiver.scaled_positions)
    delta -= np.round(delta)
    return np.linalg.norm(delta @ np.asarray(receiver.cell), axis=1)


def _permutation_clause(
    donor: "PhonopyAtoms", receiver: "PhonopyAtoms", index: int
) -> str:
    """Does some *other* donor atom sit where receiver atom ``index``
    is? That is what a permuted ordering looks like, and it is the one
    thing the hard refusals cannot see -- same count, same species
    sequence, same lattice. Reported as evidence, not as a verdict:
    a large enough real relaxation can produce the same pattern, so this
    names what was found and leaves the call to the reader.
    """
    delta = np.asarray(donor.scaled_positions) - np.asarray(
        receiver.scaled_positions
    )[index]
    delta -= np.round(delta)
    distances = np.linalg.norm(delta @ np.asarray(receiver.cell), axis=1)
    distances[index] = np.inf
    j = int(np.argmin(distances))
    if distances[j] < _BORN_PERMUTATION_HINT_ANG:
        return (
            f"donor atom {j} ({donor.symbols[j]}) sits {distances[j]:.3g} "
            f"Angstrom from this cell's atom {index}, which is what a "
            "permuted atom ordering looks like."
        )
    return (
        f"no other donor atom sits closer to this cell's atom {index} than "
        "its own index does, which is what a plain relaxation looks like."
    )


def _check_born_donor(
    receiver: "PhonopyAtoms",
    donor: "PhonopyAtoms",
    born: np.ndarray,
    output_dir: Path,
    born_from: Path,
    donor_cell_path: Path,
) -> None:
    """Refuse a donor that is not the same cell; warn about the one
    difference a legitimate donor is allowed to have.

    Compared on ``PhonopyAtoms`` rather than on converted pymatgen
    ``Structure``s even though ``_files.poscar_sha256`` needs the
    conversion anyway: keeping it out of the trust path means a conversion
    quirk can at worst make a recorded hash confusing, never make a
    compatibility check pass when it should not.

    Count, species sequence and lattice raise; per-atom positions only
    warn. That split is not arbitrary -- two charge states of the same
    defect *must* differ in their relaxed positions, so making that an
    error would refuse the legitimate case, whereas none of the other
    three can differ for any good reason.
    """
    n_recv = len(receiver.symbols)
    n_cell = len(donor.symbols)
    n_born = born.shape[0]

    if n_born != n_cell:
        raise ValueError(
            f"born_from={born_from} is internally inconsistent: "
            f"{donor_cell_path} has {n_cell} atoms, but the LEPSILON "
            f"output there returned Born charges for {n_born}. One of the "
            "two is not from the calculation you think it is."
        )

    if n_born != n_recv:
        raise ValueError(
            f"born_from={born_from} has {n_born} atoms; the force "
            f"constants in {output_dir} are for {n_recv}. Born charges are "
            "applied per atom, in supercell order, so the two must be the "
            "same cell -- this is not a tolerance question. The donor must "
            "be the same defect supercell in a different charge state; a "
            "pristine or differently-sized cell is not accepted (see "
            "gamma_point_ir_spectrum's docstring)."
        )

    for i, (donor_symbol, recv_symbol) in enumerate(
        zip(donor.symbols, receiver.symbols)
    ):
        if donor_symbol != recv_symbol:
            raise ValueError(
                f"born_from={born_from} and {output_dir} do not have the "
                f"same species sequence: first difference at atom index "
                f"{i} -- {donor_symbol} in {donor_cell_path}, "
                f"{recv_symbol} in {output_dir}'s supercell. Born charges "
                "are matched to atoms by index, not by species, so this "
                f"would put {donor_symbol}'s Z* tensor on a {recv_symbol} "
                "atom. The donor must be the same supercell -- same sites, "
                "same order -- in a different charge state."
            )

    donor_cell = np.asarray(donor.cell, dtype=float)
    recv_cell = np.asarray(receiver.cell, dtype=float)
    close = np.isclose(
        donor_cell, recv_cell,
        rtol=_BORN_LATTICE_RTOL, atol=_BORN_LATTICE_ATOL_ANG,
    )
    if not close.all():
        diff = np.abs(donor_cell - recv_cell)
        diff[close] = -np.inf  # rank only the components that actually failed
        r, c = np.unravel_index(int(np.argmax(diff)), diff.shape)
        raise ValueError(
            f"born_from={born_from} and {output_dir} do not have the same "
            f"lattice: largest component difference "
            f"{abs(donor_cell[r, c] - recv_cell[r, c]):.4g} Angstrom at "
            f"row {r}, column {c} ({donor_cell[r, c]:.6g} vs "
            f"{recv_cell[r, c]:.6g}), past the tolerance "
            f"(rtol={_BORN_LATTICE_RTOL:g}, "
            f"atol={_BORN_LATTICE_ATOL_ANG:g} Angstrom). The comparison is "
            "component by component rather than on a/b/c/angles on "
            "purpose: Born-charge tensors are Cartesian, so a donor cell "
            "merely rotated relative to this one would give correctly "
            "indexed but wrongly oriented Z*. A donor whose lattice "
            "differs at all was relaxed independently -- rerun it as a "
            "single-point LEPSILON on *this* cell's POSCAR with NELECT set "
            "to the neutral electron count, no relaxation: Z* depends on "
            "geometry and on occupation, and only the occupation is out of "
            f"reach here. Donor lattice read from {donor_cell_path}."
        )

    distances = _min_image_distances(donor, receiver)
    i_max = int(np.argmax(distances))
    if distances[i_max] > _BORN_POSITION_WARN_ANG:
        warnings.warn(
            f"born_from={born_from}: the donor's atoms sit up to "
            f"{distances[i_max]:.3g} Angstrom from the corresponding atoms "
            f"of {output_dir}'s supercell (largest at atom index {i_max}, "
            f"{receiver.symbols[i_max]}), so the donor was relaxed "
            "independently. That still works, but it stacks a geometry "
            "error on top of the occupation error that is unavoidable "
            "here: the better donor is a single-point LEPSILON on this "
            "cell's own POSCAR with NELECT set to the neutral electron "
            "count. Check too that this is a relaxation and not a "
            f"reordering -- {_permutation_clause(donor, receiver, i_max)}",
            stacklevel=3,
        )


def _donor_charge_info(born_from: Path) -> dict:
    """The donor's charge record (``_model_checks.run_charge_info``) from its
    LEPSILON output, refusing a donor known to be charged: the borrowed
    response stands in for a *neutral* one, and a charged donor's LEPSILON
    has the same ill-defined response the donor exists to avoid."""
    from ._model_checks import run_charge_info

    run = born_from if is_dfpt_directory(born_from) else born_from / "born_charges"
    info = run_charge_info(run)
    if info["status"] == "charged":
        raise ValueError(
            f"born_from={born_from} is itself charged (q = {info['charge']:+d}, from {info['source']} in "
            f"{info['path']}). A Born-charge donor stands in for a neutral response: run it at the neutral "
            "electron count (NELECT = neutral(POTCAR)) on this cell's geometry."
        )
    if info["status"] == "unreadable":
        raise ValueError(f"born_from={born_from}: the donor's electron count is unreadable ({info['detail']}, "
                         f"{info['path']}); fix or replace the file")
    return info


#: An occupation further than this fraction of a full band from both empty
#: and full is a partly filled band: the bound of studies' gap guard,
#: which caught the first NFPP donors (Ti's at NUPDOWN 90: spin down, bands
#: 605 and 606 at 0.66 and 0.34).
_PARTLY_FILLED_FRACTION = 0.01

_OUTCAR_SPIN_COMPONENT = re.compile(r"^\s*spin component\s+(\d+)\s*$")
_OUTCAR_KPOINT = re.compile(r"^\s*k-point\s+(\d+)\s*:")
_OUTCAR_BAND_ROW = re.compile(r"^\s*(\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")


def _vasprun_last_occupations(path: Path) -> list[tuple[int, int, int, float]] | None:
    """``(spin, k-point, band, occupation)`` of the last ``<eigenvalues>``
    block that has occupations (vasprun.xml's run 0 to 1 at any ISPIN),
    streamed; ``None`` if there is none."""
    import xml.etree.ElementTree as ET

    from monty.io import zopen

    last = None
    with zopen(str(path), "rb") as handle:
        for _, element in ET.iterparse(handle, events=("end",)):
            if element.tag == "eigenvalues":
                fields = [(f.text or "").strip() for f in element.iter("field")]
                if "occ" in fields:
                    column = fields.index("occ")
                    rows = []
                    for spin_set in element.iterfind("array/set/set"):
                        spin = int(spin_set.get("comment", "spin 1").split()[-1])
                        for kpoint_set in spin_set.iterfind("set"):
                            kpoint = int(kpoint_set.get("comment", "kpoint 1").split()[-1])
                            for band, row in enumerate(kpoint_set.iterfind("r"), start=1):
                                rows.append((spin, kpoint, band, float(row.text.split()[column])))
                    last = rows
                element.clear()
            elif element.tag in ("varray", "dos", "projected", "dielectricfunction", "calculation"):
                element.clear()  # the large blocks, read past and dropped
    return last


def _outcar_last_occupations(path: Path) -> list[tuple[int, int, int, float]] | None:
    """The same from an OUTCAR's ``band No.  band energies  occupation``
    tables, scaled to 0 to 1 (an ISPIN = 1 table runs to 2); the last
    printout only, which starts at its ``E-fermi`` line."""
    from monty.io import zopen

    rows: list[tuple[int, int, int, float]] = []
    spin, kpoint, in_table = 1, 1, False
    with zopen(str(path), "rt", errors="replace") as handle:
        for line in handle:
            if line.lstrip().startswith("E-fermi"):
                rows, spin, kpoint, in_table = [], 1, 1, False
            elif match := _OUTCAR_SPIN_COMPONENT.match(line):
                spin, in_table = int(match.group(1)), False
            elif match := _OUTCAR_KPOINT.match(line):
                kpoint, in_table = int(match.group(1)), False
            elif "band No." in line:
                in_table = True
            elif in_table:
                if match := _OUTCAR_BAND_ROW.match(line):
                    rows.append((spin, kpoint, int(match.group(1)), float(match.group(3))))
                elif line.strip():
                    in_table = False
    if not rows:
        return None
    full = 2.0 if max(r[3] for r in rows) > 1.5 else 1.0  # not 1: Methfessel-Paxton overshoots a little
    return [(sp, k, b, occ / full) for sp, k, b, occ in rows]


def lepsilon_gap_info(run) -> dict:
    """Whether a LEPSILON run had a gap: no band partly filled in its last
    eigenvalue block (vasprun.xml first, else OUTCAR). Linear response
    needs one, so the Born charges and eps_inf of a cell with a partly
    filled band are not a dielectric response. ``run`` is the run's
    directory or its output file.

    ``status`` is ``"gap"``, ``"no_gap"`` (``partly_filled``: up to six of
    the bands, furthest from full or empty first; ``partly_filled_count``:
    all of them) or ``"unknown"`` (no eigenvalue block: a trimmed
    fixture), never assumed. Occupations are fractions of a full band.
    """
    run = Path(run)
    if run.is_dir():
        for name in ("vasprun.xml", "vasprun.xml.gz", "OUTCAR", "OUTCAR.gz"):
            if (run / name).exists():
                run = run / name
                break
    record = {"status": "unknown", "path": str(run), "source": None, "partly_filled_count": None,
              "partly_filled": [], "detail": None}
    if not run.is_file():
        record["detail"] = "no vasprun.xml or OUTCAR"
        return record
    import xml.etree.ElementTree as ET

    try:
        if run.name.startswith("OUTCAR"):
            record["source"] = "the last band-occupation table of the OUTCAR"
            rows = _outcar_last_occupations(run)
        else:
            record["source"] = "the last <eigenvalues> block of vasprun.xml"
            rows = _vasprun_last_occupations(run)
    except (ET.ParseError, ValueError, IndexError) as exc:
        record["detail"] = f"the occupations could not be read: {exc}"
        return record
    if rows is None:
        record["detail"] = "no band occupations in the file"
        return record
    partly = [r for r in rows if _PARTLY_FILLED_FRACTION < r[3] < 1.0 - _PARTLY_FILLED_FRACTION]
    partly.sort(key=lambda r: -min(r[3], 1.0 - r[3]))
    record.update(
        status="no_gap" if partly else "gap", partly_filled_count=len(partly),
        partly_filled=[{"spin": sp, "kpoint": k, "band": b, "occupation": round(occ, 4)}
                       for sp, k, b, occ in partly[:6]])
    return record


def _donor_gap_info(born_from: Path, charge: dict) -> dict:
    """The donor's gap record (``lepsilon_gap_info``), refusing a donor with
    none: half-integer spin channels (a fixed NUPDOWN of the other parity
    from NELECT), or a band partly filled. Born charges borrowed from a
    cell with no gap replace one ill-defined response with another."""
    run = born_from if is_dfpt_directory(born_from) else born_from / "born_charges"
    channels = charge.get("spin_channels")
    if channels and any(float(n) != int(n) for n in channels):
        raise ValueError(
            f"born_from={born_from} runs NELECT = {charge['nelect']} at NUPDOWN = {charge['nupdown']}: spin "
            f"channels of {channels[0]} and {channels[1]} electrons, so a band is partly filled by construction "
            "and the donor has no gap. At the neutral count NUPDOWN must have NELECT's parity: rerun it at the "
            "neutral state's own NUPDOWN, or one either side of the charged state's."
        )
    gap = lepsilon_gap_info(run)
    if gap["status"] == "no_gap":
        bands = ", ".join(f"spin {b['spin']} k-point {b['kpoint']} band {b['band']} at {b['occupation']:g}"
                          for b in gap["partly_filled"][:3])
        raise ValueError(
            f"born_from={born_from} has no gap: {gap['partly_filled_count']} band(s) partly filled in "
            f"{gap['path']} ({bands}). Born charges and eps_inf are a linear response, which needs a gap. "
            "Use a donor that has one (another NUPDOWN at the neutral count), or none: without Born charges "
            "the frequencies are still given (gamma_modes), with no IR intensities."
        )
    return gap


def _born_approximation_text(
    output_dir: Path, born_from: Path, nac: bool, local_lepsilon: Path | None
) -> str:
    """What is being assumed, in the terms that decide whether a reader
    may use the result. Shared verbatim between the runtime warning and
    ``metadata["born_approximation"]``, so the JSON carries exactly what
    was warned about rather than a paraphrase of it.
    """
    text = (
        f"Born effective charges and the electronic dielectric tensor for "
        f"{output_dir} are being taken from {born_from}, not from "
        f"{output_dir / 'born_charges'}. The frequencies are unaffected: "
        "they come from force constants, which are perfectly well defined "
        "in a charged periodic cell. The intensities are not uniformly "
        "affected either. Intensity is |Sum_a Z*_a . X_j,a|^2, so for a "
        "delocalised host-like mode the eigendisplacement spreads over the "
        "whole supercell and the Z* far from the defect are the bulk ones "
        "in either charge state -- those lines are sound. For a mode "
        "localised on the defect, the error in Z* and the weight of the "
        "mode sit on the same atoms and multiply. So use this to identify "
        "modes -- which lines appear, at what frequency, which are active "
        "-- rather than to quote intensity ratios between defect lines."
    )
    if nac:
        text += (
            " nac=True as well: nac_params is built from the same borrowed "
            "Born charges and eps_infinity, so any LO-TO splitting taken "
            "from the returned Phonopy object inherits the approximation "
            "too -- this is not only an intensity question."
        )
    if local_lepsilon is not None:
        text += (
            f" Note that a finished LEPSILON output also exists at "
            f"{local_lepsilon} and is being ignored."
        )
    return text


# How far into a VASP OUTCAR/POTCAR to look for TITEL lines. They live in
# the header (lines 39 and 106 of this repo's own real born_charges/OUTCAR),
# so this is a generous bound that keeps the scan cheap on a 280 kB file.
_TITEL_SCAN_LINES = 2000


def _donor_potcar_titles(born_from: Path) -> list[str] | None:
    """The donor's ``TITEL`` strings, if a POTCAR or OUTCAR happens to be
    there -- ``None`` otherwise.

    Recorded rather than checked, and not worth a parser of its own. The
    gap it half-covers is real: two identical cells run with ``Cd`` and
    with ``Cd_sv`` give Z* that are not comparable, and nothing in
    ``_check_born_donor`` can see that -- the species sequence is ``Cd``
    either way. But a refusal would need the receiver's pseudopotentials
    too, which are not reliably on disk next to its force output, so this
    puts the donor's in metadata and leaves the comparison to a reader who
    has both.
    """
    born_dir = born_from / "born_charges"
    for name in ("POTCAR", "OUTCAR"):
        path = born_dir / name
        if not path.exists():
            continue
        titles: list[str] = []
        with open(path, errors="replace") as f:
            for i, line in enumerate(f):
                if i >= _TITEL_SCAN_LINES:
                    break
                if "TITEL" in line and "=" in line:
                    value = line.split("=", 1)[1].strip()
                    if value and value not in titles:
                        titles.append(value)
        if titles:
            return titles
    return None


def _local_born_sum(output_dir: Path) -> float | None:
    """``born_charge_sum`` of ``output_dir``'s *own* born_charges/, or
    ``None`` if it cannot be had. Only used on the ``born_from`` path,
    where that directory is otherwise never read.

    The point is the *difference* between this and the donor's sum.
    ``_BORN_SUM_WARN_E`` is an uncalibrated judgement: the only real
    fixture here sums to zero by point-group symmetry (Td, with
    Z*(Cd) = -Z*(Te) exactly), not by measurement, so it says nothing
    about the noise floor on a low-symmetry defect cell -- and the residual
    is a sum over N atoms, so if it is systematic rather than random a
    200-atom supercell could clear 0.25 e while being perfectly neutral.
    Two calculations on the same cell with the same settings share most of
    that residual, so it largely cancels in the difference while the charge
    does not. Recorded, never acted on: no threshold, no warning, no effect
    on any intensity. It is a measurement to read out of the JSON once
    there are real charged-defect numbers to calibrate against.

    Best-effort by design. A damaged local file must never cost the user a
    valid donor, so every failure is swallowed and the keys are simply
    absent -- the broad except is the point, not an oversight: a truncated
    OUTCAR can fail in pymatgen in more ways than are worth enumerating
    (the reason ``_outcar.load_outcar_for_reading`` exists at all).
    """
    try:
        born_local, _ = _born_and_epsilon(output_dir)
        return born_charge_sum(born_local)
    except Exception:  # noqa: BLE001 -- best-effort diagnostic, see docstring
        return None


def _local_lepsilon_output(output_dir: Path) -> Path | None:
    """A finished LEPSILON output in ``output_dir``'s own born_charges/,
    if there is one -- worth naming when born_from overrides it, since
    "I pointed at the wrong directory" looks exactly like this."""
    born_dir = output_dir if is_dfpt_directory(output_dir) else output_dir / "born_charges"
    for name in ("vasprun.xml", "OUTCAR"):
        if (born_dir / name).exists():
            return born_dir / name
    return None


def gamma_point_ir_spectrum(
    output_dir: str | Path,
    drop_below_cm1: float = 5.0,
    nac: bool = False,
    metadata: dict | None = None,
    born_from: str | Path | None = None,
    check_eps_ion: bool = True,
    fill=None,
    backend: str = "vasp",
    provider=None,
    structure: Structure | None = None,
    backend_options: dict | None = None,
    allow_unconverged: bool = False,
) -> Spectrum:
    """End-to-end IR post-processing of a completed ``generate_ir_calculation``
    directory: parse forces -> force constants -> Gamma-point frequencies and
    mass-weighted eigendisplacements, parse Born charges, and combine via
    ``ir_spectrum_from_arrays``.

    For a ``displace_within`` calculation, ``fill`` says what describes
    the atoms outside R, as in ``gamma_modes``: ``None``/``"clamped"``
    (the partial Hessian, ``metadata["mode_source"] == "partial_hessian"``)
    or a filler object from ``hessian.py`` (a hybrid Hessian of the whole
    cell, ``"hybrid_hessian"``, with a ``hybrid_hessian`` record: the
    filler, R, the displaced atoms, the cutoff, the acoustic-sum-rule
    correction and ``hessian.HYBRID_HESSIAN_NOTES``' note).

    ``output_dir`` can also be a finished VASP IBRION=7/8 (DFPT) or 5/6
    run with LEPSILON (``is_dfpt_directory``): the force constants, Born
    charges and eps_inf then all come from that one run (see
    ``parse_dfpt_force_constants``). VASP also prints eps_ion for such a
    run, and it is rebuilt here from the parsed modes and Born charges
    (``ionic_dielectric_tensor``) as a consistency check, refused beyond
    ``EPS_ION_TOLERANCE``; ``check_eps_ion=False`` skips the refusal. The
    comparison is recorded as ``metadata["eps_ion_check"]``.

    Parameters
    ----------
    nac
        Whether to attach the non-analytic-term correction (``nac_params``,
        built from the Born charges and the electronic dielectric tensor of
        the LEPSILON calc) to the dynamical matrix before evaluating Gamma.
        Default ``False``.

        TO vs LO-TO for IR absorption: a normal-incidence IR *absorption*
        spectrum probes transverse-optical (TO) phonons — the longitudinal
        (LO) branch only becomes IR-active off-normal or in reflectivity,
        so the frequencies wanted here are the bare, TO-like ones, i.e.
        ``nac=False`` (the default). This also matches Phonopy's own
        convention: with no propagation direction given, evaluating exactly
        at q=[0,0,0] falls back to the non-NAC result regardless of
        ``nac_params`` (see ``DynamicalMatrix.run``'s ``Q_DIRECTION_
        TOLERANCE`` branch) — so today ``nac=True`` does not change the
        frequencies in this Spectrum either; it mainly attaches the
        physically complete ``nac_params`` to the returned ``Phonopy``
        object for downstream reuse (e.g. picking a propagation direction
        to inspect the LO-TO splitting for reflectivity/polarised work,
        which is out of scope for this stick spectrum).

        On a ``displace_within`` calculation it is refused, except with
        the bulk filler when no pair was zeroed: the correction needs
        force constants that carry the dipole-dipole tail, which the
        clamped atoms, a cutoff and an interatomic potential do not
        (``hessian.py``'s module docstring, part 5; ``hessian.nac_refusal``).
    born_from
        Read the Born charges from *this* completed IR calculation
        directory instead of from ``output_dir/born_charges/``. ``None``
        (default) is the existing behaviour, unchanged in every respect.

        What this is for: on a charged defect the two ingredients of an IR
        spectrum do not have the same standing. The eigenvectors come from
        force constants -- derivatives of forces -- which are perfectly
        well defined in a charged periodic cell. The Born charges come
        from the dielectric response, which is not: LEPSILON in a charged
        cell answers a field problem that the compensating jellium
        background makes ill-posed, and no post-hoc correction (potential
        alignment, FNV/Kumagai) repairs it, because what is broken is the
        response and not an energy zero. Nothing physical requires both to
        come from the same calculation, so this takes the modes from the
        charged cell and the Born charges from a neutral reference.

        What it costs: intensity is ``|Sum_a Z*_a . X_j,a|^2``. A
        delocalised host-like mode spreads over the whole supercell, where
        the Z* are the bulk ones in either charge state -- those lines are
        sound. A mode localised on the defect puts the error in Z* and the
        weight of the mode on the same atoms, where they multiply. The
        frequencies are right everywhere. Use the result to identify modes,
        not to quote intensity ratios between defect lines.

        The donor to use: the same defect supercell, *at this cell's
        geometry*, with NELECT set to the neutral electron count and no
        relaxation -- a single-point LEPSILON on this cell's own POSCAR.
        Z* depends on geometry and on occupation; only the occupation is
        out of reach, so there is no reason to give up the geometry too by
        borrowing from an independently relaxed neutral cell. (At a
        relaxed-charged geometry the neutral system sits in a diabatic
        configuration and can converge poorly or to fractional
        occupations: a donor whose LEPSILON run has a partly filled band,
        or half-integer spin channels from a fixed NUPDOWN of the wrong
        parity, has no gap and is refused -- see ``lepsilon_gap_info``.)

        ``born_from`` names the IR calculation *root* -- the directory
        ``generate_ir_calculation`` writes, which contains
        ``born_charges/`` -- not the LEPSILON directory itself. Pointing
        at a donor that is not the same cell (atom count, species
        sequence, or lattice) raises; a donor whose atoms have merely
        moved warns. Passing ``output_dir`` itself is a no-op.

        Out of scope, deliberately: mixing sources per atom (bulk Z* for
        host atoms, neutral-defect Z* for the defect's neighbours). That
        needs a site-to-site map between two differently sized cells,
        which is exactly the indexing this function refuses to guess at.

    Notes
    -----
    ``metadata["born_charge_sum"]`` records ``born_charge_sum(born)``, the
    acoustic-sum-rule check on the Born charges actually used. It should
    be numerical noise; an integer-scale value means the LEPSILON run was
    on a charged cell and warns (see ``born_charge_sum``). This is the
    only charged-cell check the parse half can make on its own -- the
    guard in ``from_doped.CHARGED_CELL_UNSUPPORTED`` runs at setup and
    needs a ``doped`` ``DefectEntry`` to know the charge at all.

    ``metadata["born_charges_gap"]`` records ``lepsilon_gap_info`` on the
    LEPSILON run the Born charges came from: whether any band was partly
    filled. A donor without a gap is refused; the cell's own run without
    one warns, since its frequencies stand either way.

    ``epsilon_electronic`` follows the Born charges: ``parse_born_charges``
    returns both from the same LEPSILON run, and there would be no sense
    in splitting them. With ``nac=True`` that matters beyond intensities --
    ``nac_params`` is built from both, so any LO-TO splitting derived from
    the returned ``Phonopy`` object downstream inherits the approximation
    as well. At a bare Gamma point it changes nothing in *this* Spectrum
    (see ``nac`` above), but it does the moment a propagation direction is
    picked.

    With a donor, ``metadata`` also carries ``born_from``,
    ``born_from_cell``, ``born_from_poscar_sha256``,
    ``supercell_poscar_sha256``, ``epsilon_electronic_from`` and
    ``born_approximation`` (the text of the runtime warning, verbatim), so
    the compatibility check can be replayed from the Spectrum JSON alone,
    and ``born_from_charge``: the donor's NELECT, NUPDOWN and spin channels.
    ``born_charge_sum_local`` and ``born_charge_sum_delta`` (local minus
    borrowed) join them when ``output_dir`` has a LEPSILON output of its
    own -- recorded, never acted on, because the difference of two sums
    over the same cell cancels most of the numerical residual that makes
    ``born_charge_sum`` alone hard to threshold (see ``_local_born_sum``).
    ``born_from_potcar_titel`` joins them when the donor has a POTCAR or
    OUTCAR to read them from: two identical cells run with ``Cd`` and with
    ``Cd_sv`` give Z* that are not comparable, and the species-sequence
    check cannot see that (see ``_donor_potcar_titles``). None of these
    keys appear when ``born_from`` is ``None``.

    Every VASP run read here (displacements, LEPSILON, a DFPT run, the
    donor, a bulk filler's) is refused if its SCF stopped at NELM short of
    EDIFF: VASP exits normally then, and what it printed is noise.
    ``allow_unconverged=True`` reads them anyway, with a warning, and
    ``metadata["scf_convergence"]`` lists the ones let through
    (``_convergence.py``).
    """
    with scf_gate(allow_unconverged) as gate:
        return _gamma_point_ir_spectrum(
            Path(output_dir), drop_below_cm1, nac, metadata, born_from, check_eps_ion, fill, gate,
            backend, provider, structure, backend_options,
        )


def _gamma_point_ir_spectrum(output_dir, drop_below_cm1, nac, metadata, born_from, check_eps_ion, fill,
                             gate, backend, provider, structure, backend_options) -> Spectrum:
    """``gamma_point_ir_spectrum``'s body, inside its ``scf_gate``. Its
    warnings are raised one frame deeper, so their stacklevels count it."""
    partial_modes = None
    if backend == "vasp" and (backend_options or provider is not None):
        raise ValueError("provider= and backend_options= belong to a model backend (backend='nep'), "
                         "not to backend='vasp'")
    if backend != "vasp":
        # The whole cell's force constants come from the model; the Born
        # charges below still come from DFT, which is the point of the
        # split (see nep_phonon's docstring).
        if nac:
            raise ValueError(
                "nac=True needs force constants carrying the dipole-dipole tail, which an "
                "interatomic potential does not have (hessian.py, part 5). Leave nac at its "
                "default for a --backend nep spectrum."
            )
        phonon, mode_metadata = nep_phonon(output_dir, provider, structure=structure,
                                          backend=backend, fill=fill, **(backend_options or {}))
        cell = phonon.supercell
    elif is_partial_hessian_directory(output_dir):
        from .hessian import nac_refusal, resolve_filler

        filler = resolve_filler(fill)
        if nac and filler.name != "bulk":
            raise ValueError(nac_refusal(filler.name))
        if filler.name == "clamped":
            *partial_modes, partial_structure, mode_metadata = partial_hessian_modes(output_dir)
            phonon = None
            cell = pmg_to_phonopy(partial_structure)
        else:
            phonon, mode_metadata = _hybrid_phonon(output_dir, filler)
            refusal = nac_refusal(filler.name, mode_metadata["hybrid_hessian"]["pairs_zeroed"])
            if nac and refusal:
                raise ValueError(refusal)
            cell = phonon.supercell
    else:
        _refuse_fill_off_partial(fill, output_dir)
        phonon, mode_metadata = _mode_phonon(output_dir)
        cell = phonon.supercell

    # A donor that *is* output_dir is not an approximation and must not be
    # described as one -- the warning below would be false, so this is
    # folded back into the default path before anything else looks at it.
    if born_from is not None and Path(born_from).resolve() == output_dir.resolve():
        born_from = None

    donor_metadata: dict = {}
    local_lepsilon: Path | None = None  # only looked for on the donor path
    if born_from is None:
        born, epsilon = _born_and_epsilon(output_dir)
        born_source: Path = output_dir
        born_gap = lepsilon_gap_info(output_dir if is_dfpt_directory(output_dir) else output_dir / "born_charges")
        if born_gap["status"] == "no_gap":
            warnings.warn(
                f"The LEPSILON run of {output_dir} has no gap: {born_gap['partly_filled_count']} band(s) partly "
                f"filled in {born_gap['path']}. Born charges are a linear response, which needs a gap, so the "
                "intensities are not a dielectric response; the frequencies are unaffected.", stacklevel=3)
    else:
        born_from = Path(born_from)
        _check_born_from_layout(born_from)
        try:
            born, epsilon = _born_and_epsilon(born_from)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"No LEPSILON output under born_from={born_from}: {exc}"
            ) from exc
        donor, donor_cell_path = _donor_cell(born_from)
        _check_born_donor(
            cell, donor, born, output_dir, born_from, donor_cell_path
        )
        donor_charge = _donor_charge_info(born_from)
        born_gap = _donor_gap_info(born_from, donor_charge)
        local_lepsilon = _local_lepsilon_output(output_dir)
        approximation = _born_approximation_text(
            output_dir, born_from, nac, local_lepsilon
        )
        warnings.warn(approximation, stacklevel=3)
        donor_metadata = {
            "born_from": str(born_from.resolve()),
            "born_from_cell": str(donor_cell_path.resolve()),
            # poscar_sha256 hashes pymatgen's re-serialisation of a
            # Structure, so these are comparable to the other techniques'
            # manifest hashes -- not to `sha256sum born_charges/POSCAR`.
            # The conversion happens only here, never in the compatibility
            # checks above (see _check_born_donor).
            "born_from_poscar_sha256": poscar_sha256(phonopy_to_pmg(donor)),
            "supercell_poscar_sha256": poscar_sha256(
                phonopy_to_pmg(cell)
            ),
            "epsilon_electronic_from": str(born_from.resolve()),
            "born_approximation": approximation,
            # The donor's own electron count, read from its LEPSILON run
            # (NELECT against the POTCAR valences): "neutral" when checked,
            # "unknown" when the run does not carry the fields -- the
            # neutral-response assumption is then unverified, not assumed.
            "born_from_charge": donor_charge,
            "born_response": ("neutral-donor response: Z* and eps_inf of a neutral-count cell standing in "
                              "for this cell's; an approximation, not the charged cell's own response"),
        }
        donor_titles = _donor_potcar_titles(born_from)
        if donor_titles is not None:
            donor_metadata["born_from_potcar_titel"] = donor_titles
        born_source = born_from

    # Integer-scale check that the LEPSILON run these Z* came from was on
    # a neutral cell -- see born_charge_sum. Runs on every path, including
    # the default one: it is the only thing in the parse half that can
    # notice a charged cell at all (the charge-state guard in from_doped
    # lives at setup), and on the born_from path it is what catches a
    # donor that is itself charged, which the cell comparison cannot see.
    zstar_sum = born_charge_sum(born)
    _warn_if_born_sum_nonzero(
        zstar_sum, born_source, borrowed=born_from is not None
    )

    # With a donor *and* a local LEPSILON output, record both sums and
    # their difference -- the difference is the better charge estimator,
    # since two runs on the same cell share most of their sum-rule
    # residual. See _local_born_sum. Nothing is warned about or acted on
    # here, and a failure leaves both keys absent rather than costing the
    # user a valid donor.
    if born_from is not None and local_lepsilon is not None:
        local_sum = _local_born_sum(output_dir)
        if local_sum is not None:
            donor_metadata["born_charge_sum_local"] = local_sum
            donor_metadata["born_charge_sum_delta"] = local_sum - zstar_sum

    if nac:
        # `born` is already the full per-atom, symmetry-unreduced set from
        # parse_born_charges, in the same atom order as phonon.primitive --
        # exactly what NacParams wants, since primitive == supercell here
        # (identity primitive_matrix, see module docstring). "factor" is the
        # Gonze-Lee dipole-dipole prefactor (e^2/4*pi*eps0 in eV*Angstrom);
        # Phonopy only fills it in for us when loading a BORN file through
        # its own CLI/`load()` machinery, not for a bare `nac_params =`
        # assignment, so it's set explicitly here for the VASP interface.
        #
        # A real, moving-target version split in phonopy.interface.
        # calculator, confirmed directly against upstream source (not
        # assumed) on both sides:
        # - v2.5.0 through (at least) v2.34.1: the *only* name is
        #   ``get_default_physical_units``, returning a plain dict
        #   (subscript access, ``result["nac_factor"]``) --
        #   ``get_calculator_physical_units`` does not exist at all.
        # - v4.4.0 (the current latest, a large jump straight from the
        #   2.x series -- no 3.x was ever installed while checking this):
        #   ``get_calculator_physical_units`` is the name, returning a
        #   ``phonopy.physical_units.CalculatorPhysicalUnits`` object
        #   (attribute access, ``result.nac_factor``); the *old* dict-
        #   style ``get_default_physical_units`` still exists too, as a
        #   deprecated wrapper around the same object (dict-style
        #   subscripting on it also still works, but warns) -- so the
        #   naming didn't just get corrected once, it was later
        #   deliberately reversed back to the original (pre-fix) spelling
        #   as the *preferred* one, with the intermediate spelling now the
        #   deprecated leftover. Same hasattr/try-except robustness
        #   pattern as ``phonons.frequencies_and_eigenvectors_at_q``'s
        #   ``run_qpoints`` vs. ``get_frequencies_with_eigenvectors``
        #   fallback: try the modern (and, it turns out, also the
        #   original) spelling first, fall back to the intermediate one
        #   for a phonopy install old enough to only have that.
        try:
            from phonopy.interface.calculator import get_calculator_physical_units

            nac_factor = get_calculator_physical_units("vasp").nac_factor
        except ImportError:
            from phonopy.interface.calculator import get_default_physical_units

            nac_factor = get_default_physical_units("vasp")["nac_factor"]
        phonon.nac_params = {"born": born, "dielectric": epsilon, "factor": nac_factor}

    # gamma_eigendisplacements (phonons.py): run_qpoints under the hood
    # (with a fallback to Phonopy's now-deprecated get_frequencies_with_
    # eigenvectors for an install old enough to lack run_qpoints
    # entirely), THz->cm^-1, and the raw complex (3*natoms, nmodes)
    # eigenvectors -> real, mass-weighted (nmodes, natoms, 3)
    # eigendisplacements every downstream consumer (this function's own
    # ir_spectrum_from_arrays call below, raman.py's whole Raman
    # workflow, phonons.mode_character/rank_modes_by_character) expects
    # -- see there for why this isn't just inlined.
    if partial_modes is not None:
        freqs_cm1, eigendisplacements = partial_modes
    else:
        freqs_cm1, eigendisplacements = gamma_eigendisplacements(phonon)

    # A VASP second-derivative run also printed eps_ion: rebuilt from the
    # modes and Born charges just parsed, it has to agree. Only with this
    # run's own Born charges -- borrowed ones are a different calculation.
    if mode_metadata["mode_source"] == "dfpt":
        if born_from is not None:
            mode_metadata["eps_ion_check"] = {"status": "skipped: Born charges borrowed (born_from)"}
        else:
            recomputed = ionic_dielectric_tensor(
                freqs_cm1, eigendisplacements, born, phonopy_to_pmg(cell).volume,
            )
            check = _eps_ion_check(output_dir, recomputed)
            if check["status"] == "failed":
                if check_eps_ion:
                    raise ValueError(check["message"])
                check["status"] = "failed, overridden (check_eps_ion=False)"
                warnings.warn(check["message"], stacklevel=3)
            mode_metadata["eps_ion_check"] = check
    elif backend != "vasp":
        # The same rebuild, on model modes, wherever VASP printed an
        # eps_ion to compare against -- which is the point of running it
        # here: eps_ion is dominated by the low-frequency IR-active modes,
        # so it is the sharpest single number available on whether the
        # model got them right, and it costs nothing once the modes exist.
        #
        # It *measures* rather than refuses, and that difference is
        # deliberate. For a DFPT run above, a mismatch means the modes and
        # the Born charges come from different calculations -- a broken
        # parse, worth refusing. Here the modes come from the model and the
        # Born charges from DFT by design, so a mismatch is the model's
        # error, which is the thing we are trying to find out. Refusing
        # would hide the measurement behind an exception.
        vasp_eps_ion, _ = _vasp_ionic_dielectric(output_dir)
        if vasp_eps_ion is None:
            mode_metadata["eps_ion_check"] = {
                "status": f"skipped: {output_dir} printed no eps_ion to compare against "
                          "(only a VASP second-derivative run does)"
            }
        elif born_from is not None:
            mode_metadata["eps_ion_check"] = {"status": "skipped: Born charges borrowed (born_from)"}
        else:
            recomputed = ionic_dielectric_tensor(
                freqs_cm1, eigendisplacements, born, phonopy_to_pmg(cell).volume,
            )
            check = _eps_ion_check(output_dir, recomputed)
            check["measures"] = (
                f"the {backend} modes against this run's own DFT eps_ion, with its DFT Born "
                "charges; a disagreement is the model's error, not an inconsistent parse, so "
                "it is recorded and warned about rather than refused"
            )
            if check["status"] == "failed":
                check["status"] = f"failed: the {backend} modes disagree with DFT's eps_ion"
                warnings.warn(check["message"], stacklevel=3)
            mode_metadata["eps_ion_check"] = check

    md = {
        **mode_metadata,
        "epsilon_electronic": epsilon.tolist(),
        "born_charge_sum": zstar_sum,
        "born_charges_gap": born_gap,
        "nac": nac,
        **donor_metadata,
        **gate.provenance(),
        **(metadata or {}),
    }
    return ir_spectrum_from_arrays(
        freqs_cm1, eigendisplacements, born, metadata=md, drop_below_cm1=drop_below_cm1
    )
