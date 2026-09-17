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
- Charged defects: LEPSILON in a charged cell is ill-defined with jellium;
  start with neutral charge states and document.
- Low symmetry means little to no displacement reduction: expect close to
  6*natoms displacement calculations (+/- x/y/z per atom) for a genuinely
  defective cell — budget accordingly.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Kpoints

from ._files import copy_potcar_if_needed
from ._manifest import read_manifest
from .core import Spectrum
from .inputs import born_charges_incar, phonon_incar
from .phonons import THZ_TO_CM1, gamma_eigendisplacements, pmg_to_phonopy
from .vasp_binary import vasp_binary_for

if TYPE_CHECKING:
    from phonopy import Phonopy

__all__ = [
    "ir_spectrum_from_arrays",
    "phonopy_available",
    "generate_ir_calculation",
    "read_ir_manifest",
    "parse_force_sets",
    "parse_born_charges",
    "born_charge_sum",
    "gamma_point_ir_spectrum",
]

# Phonopy treats the (defect) supercell as its own unit cell: no further
# periodic replication, no primitive-cell reduction, only Gamma matters.
_IDENTITY = np.eye(3, dtype=int)

_MANIFEST_SCHEMA_VERSION = 1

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
        # dipole derivative dμ/dQ_j = Σ_a Z*_a^T · X_(j,a)
        dmu = np.einsum("aij,ai->j", zstar, disp[j])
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
) -> dict:
    """Write Phonopy finite-displacement + LEPSILON VASP inputs for the IR
    workflow, starting from a relaxed (defect) supercell.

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
    ``displacement_dirs``, ``born_charges_dir``.
    """
    _require_phonopy()
    from phonopy.interface.vasp import write_vasp

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    phonon = _build_displacement_phonon(
        structure, distance, is_diagonal, is_plusminus, symprec
    )

    kpts = kpoints if kpoints is not None else Kpoints.gamma_automatic((1, 1, 1))
    incar = phonon_incar(phonon_incar_settings)
    born_incar = born_charges_incar(born_incar_settings)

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
        },
    }
    manifest_path = output_dir / "ir_manifest.yaml"
    import yaml

    with open(manifest_path, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)

    return {
        "phonon": phonon,
        "phonopy_yaml": yaml_path,
        "manifest_path": manifest_path,
        "displacement_dirs": disp_dirs,
        "born_charges_dir": born_dir,
    }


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


def parse_force_sets(
    output_dir: str | Path,
    vasprun_name: str = "vasprun.xml",
    phonopy_yaml: str | Path | None = None,
) -> "Phonopy":
    """Collect forces from finished displacement calculations and build the
    force constants of the (defect) supercell.

    Expects the layout written by ``generate_ir_calculation``:
    ``output_dir/phonopy_disp.yaml`` plus one ``vasprun.xml`` per
    ``output_dir/phonon_displacements/disp-*/`` (in the same order the
    directories were created — enforced by the zero-padded numbering).

    Also writes ``output_dir/FORCE_SETS`` (standard Phonopy bookkeeping, and
    lets you re-run ``phonopy.load`` directly later without repeating the
    parse). Returns the ``Phonopy`` object with force constants produced.
    """
    _require_phonopy()
    import phonopy as phonopy_module
    from phonopy.file_IO import write_FORCE_SETS
    from phonopy.interface.vasp import parse_set_of_forces

    output_dir = Path(output_dir)
    yaml_path = Path(phonopy_yaml) if phonopy_yaml else output_dir / "phonopy_disp.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(
            f"{yaml_path} not found — run generate_ir_calculation first"
        )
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

    result = parse_set_of_forces(phonon.dataset["natom"], vaspruns, verbose=False)
    if not result:
        raise ValueError(
            f"Failed to parse forces from one or more of {vaspruns} — check "
            "the calculations converged and wrote consistent atom counts"
        )

    phonon.forces = result["forces"]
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
    """
    born_dir = Path(output_dir) / "born_charges"
    vasprun_path = born_dir / vasprun_name

    if vasprun_path.exists():
        _require_phonopy()
        from phonopy.interface.vasp import VasprunxmlExpat, get_io_module_to_decompress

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
            f"Neither {vasprun_path} nor {outcar_path} found — run "
            "generate_ir_calculation first, or check outcar_name/"
            "vasprun_name if the LEPSILON output was renamed"
        )

    from ._outcar import load_outcar_for_reading

    outcar = load_outcar_for_reading(outcar_path)
    outcar.read_lepsilon()
    born = np.asarray(outcar.born)
    if born.size == 0:
        raise ValueError(
            f"No Born effective charges found in {outcar_path} — was this "
            "a LEPSILON=.TRUE. calculation?"
        )
    return born, np.asarray(outcar.dielectric_tensor)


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
    warnings.warn(f"{where}{_BORN_SUM_WHY} {fix}", stacklevel=3)


def gamma_point_ir_spectrum(
    output_dir: str | Path,
    drop_below_cm1: float = 5.0,
    nac: bool = False,
    metadata: dict | None = None,
) -> Spectrum:
    """End-to-end IR post-processing of a completed ``generate_ir_calculation``
    directory: parse forces -> force constants -> Gamma-point frequencies and
    mass-weighted eigendisplacements, parse Born charges, and combine via
    ``ir_spectrum_from_arrays``.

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

    Notes
    -----
    ``metadata["born_charge_sum"]`` records ``born_charge_sum(born)``, the
    acoustic-sum-rule check on the Born charges actually used. It should
    be numerical noise; an integer-scale value means the LEPSILON run was
    on a charged cell and warns (see ``born_charge_sum``). This is the
    only charged-cell check the parse half can make on its own -- the
    guard in ``from_doped.CHARGED_CELL_UNSUPPORTED`` runs at setup and
    needs a ``doped`` ``DefectEntry`` to know the charge at all.
    """
    output_dir = Path(output_dir)
    phonon = parse_force_sets(output_dir)
    born, epsilon = parse_born_charges(output_dir)

    # Integer-scale check that this LEPSILON run was on a neutral cell --
    # see born_charge_sum. Runs on every path, including this default one:
    # it is the only thing in the parse half that can notice a charged
    # cell at all (the charge-state guard in from_doped lives at setup).
    zstar_sum = born_charge_sum(born)
    _warn_if_born_sum_nonzero(zstar_sum, output_dir, borrowed=False)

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
    freqs_cm1, eigendisplacements = gamma_eigendisplacements(phonon)

    md = {
        "n_displacement_calcs": len(phonon.dataset["first_atoms"]),
        "epsilon_electronic": epsilon.tolist(),
        "born_charge_sum": zstar_sum,
        "nac": nac,
        **(metadata or {}),
    }
    return ir_spectrum_from_arrays(
        freqs_cm1, eigendisplacements, born, metadata=md, drop_below_cm1=drop_below_cm1
    )
