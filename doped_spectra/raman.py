"""Raman spectra via the finite-difference workflow (vendored Phonopy-
Spectroscopy).

VASP has no direct Raman-tensor output; the standard route is:

1. Gamma-point phonons of the (defect) supercell -> eigendisplacements (the
   same ones ``doped_spectra.ir.gamma_point_ir_spectrum`` computes --
   reuse them rather than redoing the finite-displacement/force-constant
   step for a second time).
2. For each Raman-candidate mode, displace the structure by +/-step along
   the eigendisplacement and write LEPSILON inputs
   (``generate_raman_calculation``, ``raman_dielectric_incar`` from
   ``inputs.py`` -- or LCALCEPS for hybrids).
3. Raman activity tensor of mode j: alpha'_j = V/(4*pi) * d(eps)/dQ_j by
   central differences (``collect_dielectric_tensors``, reloaded via
   ``parse_raman_calculation``); scalar-average for powder spectra, or keep
   the full tensor for polarised/oriented spectra (``raman_spectrum``).

The maths for steps 2-3 is vendored from Phonopy-Spectroscopy (MIT; see
``_vendored/README.md`` for provenance and what was and wasn't brought in)
rather than kept as an external dependency -- both projects are MIT, so this
doesn't change doped-spectra's licence. This module is a thin,
pymatgen/``core.Spectrum``-flavoured wrapper around it; the vendored code
itself is untouched apart from relative imports.

Two layers, mirroring ir.py
----------------------------
- Arrays in, arrays/structures out, no I/O: ``generate_raman_displacements``,
  ``collect_dielectric_tensors``, ``raman_spectrum`` (given the ``dirs``
  mapping by hand). Useful standalone, or from a driver script/notebook
  that manages its own directories.
- Setup/parse, with persistence across sessions:
  ``generate_raman_calculation`` writes the displaced-structure LEPSILON
  inputs to disk *and* a self-describing ``raman_manifest.yaml`` (mode/step
  -> directory, which modes were filtered out and why, the normal-
  coordinate convention used, a POSCAR hash); ``parse_raman_calculation``
  reloads that manifest and drives the three functions above without the
  caller having to reconstruct the ``dirs`` mapping from scratch in a later
  session. This mirrors ``ir.py``'s ``generate_ir_calculation`` writing
  ``phonopy_disp.yaml`` for ``parse_force_sets`` to reload.

LO-TO / q_direction caveat
---------------------------
If you want the LO component of a polar mode (rather than the bare/TO-like
result), the eigendisplacements passed in must come from a Gamma-point
diagonalisation with an **explicit** non-analytic-term ``q_direction`` --
evaluating exactly at q=[0,0,0] with no direction given makes Phonopy
silently fall back to the non-NAC (TO-like) result regardless of
``nac_params`` (see ``doped_spectra.ir.gamma_point_ir_spectrum``'s
docstring for the same caveat on the IR side). In a low-symmetry defect
cell this matters more than in the pristine cell: symmetry no longer
guarantees LO-TO splitting is negligible or that it decouples cleanly from
other modes, so a silent fall-back to Gamma-nu (no direction) can quietly
give you the wrong tensor for a mode that is nominally LO-active.

Mode selection
--------------
A low-symmetry defect cell can have hundreds of modes; doing full
+/-step LEPSILON calculations for every one is normally intractable
(2 supercell dielectric-tensor calculations per mode). ``mode_filter`` is
the hook for cutting that down -- typically a frequency window combined
with a defect-localisation cut via ``doped_spectra.phonons.
localization_ratio``/``doped_spectra.geometry.sites_within``; see
``generate_raman_displacements``'s
docstring for a worked example. There's no built-in default beyond
dropping non-positive (acoustic/imaginary) frequencies -- the localisation
cutoff and frequency window are physically/system-specific choices for the
caller to make (and, via ``mode_filter_description``, to record).

Frequency alone is not a reliable proxy for "this mode carries the
defect", though: on neutral v_Cd in CdTe, the Te-Te dimer's stretch mode
sits at 153.6 cm^-1 (89% of its weight on the two dimer atoms), while the
*highest*-frequency modes nearby (173.5, 167.3 cm^-1) turn out to be
carried by Cd atoms 5.4 Angstrom from the defect -- ranking by frequency
picks exactly the wrong modes. ``character_filter`` builds a ``mode_filter``
from ``doped_spectra.phonons.mode_character`` instead, so a defect
motif (typically a bonded pair, e.g. via ``geometry.find_shortest_pair``)
can be targeted directly rather than hoping frequency correlates with it;
see ``character_filter``'s docstring for a worked example.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Kpoints, Poscar

from ._convergence import require_scf_converged, scf_gate
from ._files import copy_potcar_if_needed, poscar_sha256
from ._manifest import read_manifest
from ._vendored.spectroscopy import raman as _raman
from .core import Spectrum
from .inputs import raman_dielectric_incar
from .ir import _phonopy_broken_error, _phonopy_import_error
from .phonons import _warn_if_looks_like_thz, mode_character
from .vasp_binary import vasp_binary_for

__all__ = [
    "generate_raman_displacements",
    "tensor_raman_spectrum",
    "collect_dielectric_tensors",
    "raman_spectrum",
    "generate_raman_calculation",
    "parse_raman_calculation",
    "character_filter",
]

# Recorded verbatim in raman_manifest.yaml's provenance, and referenced from
# docstrings below, so the normal-mode-coordinate convention behind `step`
# is pinned down in one place rather than left implicit in the vendored
# code's step_type argument.
_NORMAL_COORDINATE_CONVENTION = (
    "step_type='delta_q' (upstream Phonopy-Spectroscopy convention -- see "
    "_vendored/spectroscopy/raman.py:generate_displaced_structures): the "
    "displaced Cartesian position of each atom is "
    "original_cartesian + (step_multiple * step) * eigendisplacement, where "
    "eigendisplacement is assumed MASS-WEIGHTED (phonopy eigenvector "
    "components divided by sqrt(atomic mass in amu), as produced by "
    "doped_spectra.ir.gamma_point_ir_spectrum / "
    "_vendored.spectroscopy.utilities.eigenvectors_to_eigendisplacements). "
    "'step' therefore has units of the normal-mode coordinate Q "
    "(amu^1/2 * Angstrom), NOT a pure Cartesian Angstrom offset -- pass "
    "step_type='max_r' instead if you want to fix the maximum Cartesian "
    "displacement across atoms regardless of eigendisplacement magnitude. "
    "This convention is inherited as-is from upstream Phonopy-Spectroscopy "
    "and is not independently re-derived here."
)

_MANIFEST_SCHEMA_VERSION = 1


_RAMAN_PHONOPY_REQUIREMENT = (
    "the Raman disk workflow -- to parse the LEPSILON vasprun.xml outputs "
    "(collect_dielectric_tensors)"
)


def _require_phonopy() -> None:
    exc = _phonopy_import_error()
    if exc is None:
        return
    if getattr(exc, "name", None) != "phonopy":
        # Installed but unimportable -- see ir._phonopy_broken_error.
        raise _phonopy_broken_error(exc, _RAMAN_PHONOPY_REQUIREMENT) from exc
    raise ImportError(
        "Phonopy is required for the Raman disk workflow -- to parse "
        "the LEPSILON vasprun.xml outputs (collect_dielectric_tensors) "
        "-- but was not found. Install it with:\n"
        '  pip install "doped-spectra[phonons]"\n'
        "(PyYAML, used to read/write raman_manifest.yaml, is already "
        "a core dependency of doped-spectra itself -- not "
        "something Phonopy pulls in transitively.)"
    ) from exc


def _structure_to_vendored(structure: Structure) -> tuple:
    """Convert a pymatgen ``Structure`` to the ``(lattice_vectors,
    atomic_symbols, atom_positions)`` tuple the vendored code expects,
    fractional coordinates as it requires."""
    symbols = [site.specie.symbol for site in structure]
    return (structure.lattice.matrix, symbols, structure.frac_coords)


def _select_mode(
    index: int, freq_cm1: float, mode_filter: Callable[[int, float], bool] | None
) -> tuple[bool, str]:
    """Shared selection logic for generate_raman_displacements and the
    mode_selection table in generate_raman_calculation's manifest -- kept
    in one place so the two can't silently disagree on which modes were
    included."""
    if mode_filter is not None:
        return bool(mode_filter(index, freq_cm1)), "mode_filter(index, freq_cm1)"
    included = freq_cm1 > 0.0
    reason = "default filter: freq_cm1 > 0.0" if included else "default filter: freq_cm1 <= 0.0"
    return included, reason


def character_filter(
    eigendisplacements: np.ndarray,
    structure: Structure,
    atom_indices: Sequence[int],
    min_weight: float = 0.0,
    freq_range: tuple[float, float] | None = None,
    min_stretch: float | None = None,
    min_bend: float | None = None,
) -> Callable[[int, float], bool]:
    """Build a ``mode_filter`` (the ``callable(mode_index, frequency_cm1)
    -> bool`` that ``generate_raman_displacements``/``generate_raman_
    calculation`` expect) from ``doped_spectra.phonons.
    mode_character`` -- the natural filter for this module, and the answer
    to "frequency alone doesn't tell you which modes carry the defect" (see
    the module docstring): this targets a chosen atomic motif (typically a
    bonded pair, e.g. a dimer from ``geometry.find_shortest_pair``) directly.

    Also always drops non-positive (acoustic/imaginary) frequencies, same
    as the default filter used when ``mode_filter=None``.

    Parameters
    ----------
    eigendisplacements
        (nmodes, natoms, 3) -- same array ``generate_raman_displacements``
        is being called with (this function indexes into it by mode index,
        the same way the worked example in ``generate_raman_displacements``'s
        docstring closes over it directly).
    structure, atom_indices
        Forwarded to ``phonons.mode_character`` for every mode checked.
    min_weight
        Minimum ``mode_character(...)["weight"]`` to pass (default ``0.0``
        -- no cut). This *is* ``localization_ratio``, reused via
        ``mode_character``.
    freq_range
        Optional ``(min_cm1, max_cm1)`` inclusive window -- **cm^-1**, not
        Phonopy's native THz; ``None`` (default) applies no window beyond
        the acoustic/imaginary floor above. Getting this wrong silently
        rejects every mode rather than erroring (a real, observed
        failure mode) -- this function only ever sees one ``frequency_
        cm1`` value per call (from whatever calls the ``mode_filter`` it
        returns), not the whole frequency array, so it can't itself
        sanity-check the unit the way ``generate_raman_displacements``
        does (via ``phonons._warn_if_looks_like_thz`` on the full array
        it's given); get ``eigendisplacements`` (this function's first
        argument) and the frequencies fed to the returned filter from
        ``phonons.gamma_eigendisplacements(phonon)`` together, which
        already returns cm^-1, to avoid the mistake in the first place.
    min_stretch, min_bend
        Optional minimum ``mode_character(...)["stretch"]``/``["bend"]`` to
        pass. Require ``atom_indices`` to be a pair (``len == 2``) --
        raises immediately (not lazily, on first call) otherwise, since
        that's a caller error independent of which mode gets checked.

    Returns
    -------
    ``callable(mode_index, frequency_cm1) -> bool``, usable directly as
    ``mode_filter``.

    Examples
    --------
    Isolate the Te-Te dimer stretch mode of a relaxed v_Cd supercell,
    rather than picking the top few modes by frequency (which, for this
    real system, would pick the *wrong* ones -- see the module docstring)::

        from doped_spectra.geometry import find_shortest_pair

        dimer_i, dimer_j, _ = find_shortest_pair(structure, species="Te")

        mode_filter = character_filter(
            eigendisplacements, structure, [dimer_i, dimer_j],
            min_weight=0.5, min_stretch=0.7, freq_range=(50.0, 600.0),
        )
        displacement_sets = generate_raman_displacements(
            structure, freqs_cm1, eigendisplacements, mode_filter=mode_filter,
        )
    """
    indices = list(atom_indices)
    if (min_stretch is not None or min_bend is not None) and len(indices) != 2:
        raise ValueError(
            "min_stretch/min_bend require atom_indices to be a pair "
            f"(len == 2), got {len(indices)}"
        )

    def _filter(index: int, freq_cm1: float) -> bool:
        if freq_cm1 <= 0.0:
            return False
        if freq_range is not None and not (freq_range[0] <= freq_cm1 <= freq_range[1]):
            return False
        character = mode_character(eigendisplacements[index], structure, indices)
        if character["weight"] < min_weight:
            return False
        if min_stretch is not None and character["stretch"] < min_stretch:
            return False
        if min_bend is not None and character["bend"] < min_bend:
            return False
        return True

    return _filter


def generate_raman_displacements(
    structure: Structure,
    freqs_cm1: np.ndarray,
    eigendisplacements: np.ndarray,
    step: float = 0.01,
    mode_filter: Callable[[int, float], bool] | None = None,
    step_type: str = "delta_q",
) -> dict[int, dict]:
    """Generate the +/-step displaced structures needed for a two-point
    central-difference d(eps)/dQ for each selected mode.

    Parameters
    ----------
    structure
        The relaxed (defect) supercell the phonons were computed for.
    freqs_cm1
        (nmodes,) Gamma-point frequencies in **cm^-1**, not Phonopy's
        native THz (imaginary as negative) -- same convention as
        ``doped_spectra.ir``. Getting this wrong is a real, silent
        failure mode: ``mode_filter``'s default (and any frequency-window
        ``mode_filter``, e.g. ``character_filter``'s ``freq_range``) tests
        against ``freq_cm1``, so THz values (~33x smaller) silently retain
        far fewer modes than intended, sometimes exactly zero, with no
        error -- this is checked for (not just documented): a warning
        fires if ``max(freqs_cm1)`` looks too small to plausibly be cm^-1
        for a solid (see ``phonons._warn_if_looks_like_thz``). The
        easiest way to avoid the mistake in the first place: get both
        ``freqs_cm1`` and ``eigendisplacements`` from ``phonons.
        gamma_eigendisplacements(phonon)``, which already returns cm^-1
        and does the mass-weighting/reshaping below in one place, rather
        than assembling them by hand.
    eigendisplacements
        (nmodes, natoms, 3) *mass-weighted*, real eigendisplacements --
        see ``phonons.gamma_eigendisplacements`` (the recommended source,
        see ``freqs_cm1`` above) for the exact conversion from Phonopy's
        raw ``(3*natoms, nmodes)`` complex eigenvectors this expects (see
        the LO-TO caveat in the module docstring for how those must be
        obtained if LO components matter).
    step
        Normal-mode-coordinate step size dQ for the +/-step displacements
        -- see ``_NORMAL_COORDINATE_CONVENTION``/the module docstring for
        exactly what this means physically with the default
        ``step_type='delta_q'``.
    mode_filter
        Optional ``callable(mode_index, frequency_cm1) -> bool`` selecting
        which modes to generate displacements for. Default: every mode with
        a positive, non-acoustic frequency (``frequency_cm1 > 0``).
    step_type
        Forwarded to the vendored ``generate_displaced_structures``
        (``'delta_q'``, ``'max_r'`` or ``'norm_x'`` -- see there for what
        each means); default ``'delta_q'`` matches ``step`` being a
        normal-mode-coordinate step.

    Returns
    -------
    dict keyed by mode index, each value a dict with:
        ``frequency_cm1`` -- the mode's frequency.
        ``q_steps`` -- the two normal-mode-coordinate displacements
            actually used (``[-step, +step]`` after any ``step_type``
            rescaling), in the order matching ``structures``. Feed these as
            the keys of the ``dirs`` mapping ``collect_dielectric_tensors``
            /``raman_spectrum`` expect.
        ``structures`` -- the two displaced ``pymatgen.core.Structure``
            objects, same order as ``q_steps``.
        ``max_cartesian_displacement`` -- max. Cartesian displacement (A)
            for each step, for sanity-checking against LEPSILON's
            linear-response assumption of small displacements.

    Examples
    --------
    Combine a frequency window with a defect-localisation cut (the
    practical filter this is meant for -- doing every mode is normally
    intractable, see the module docstring)::

        from doped_spectra.geometry import sites_within
        from doped_spectra.phonons import localization_ratio

        defect_indices = sites_within(structure, defect_frac_coords, radius=5.0)

        def mode_filter(index, freq_cm1):
            if not (50.0 <= freq_cm1 <= 600.0):
                return False
            return localization_ratio(eigendisplacements[index], defect_indices) > 0.3

        displacement_sets = generate_raman_displacements(
            structure, freqs_cm1, eigendisplacements, mode_filter=mode_filter,
        )

    ``generate_raman_calculation`` takes the same ``mode_filter``, plus a
    ``mode_filter_description`` string to record *why* (e.g. the window and
    cutoff/radius used above) in ``raman_manifest.yaml`` -- this function
    itself has no way to know why an arbitrary callable returned what it
    did, only whether it did.
    """
    _warn_if_looks_like_thz(freqs_cm1, "generate_raman_displacements(freqs_cm1=...)")

    vendored_structure = _structure_to_vendored(structure)
    lattice = structure.lattice.matrix

    result: dict[int, dict] = {}

    for j, freq in enumerate(freqs_cm1):
        included, _ = _select_mode(j, float(freq), mode_filter)
        if not included:
            continue

        q_steps, disp_structures, max_disps = _raman.generate_displaced_structures(
            vendored_structure, eigendisplacements[j], step, 2, step_type=step_type
        )

        structures = [
            Structure(lattice, symbols, frac_coords, coords_are_cartesian=False)
            for _, symbols, frac_coords in disp_structures
        ]

        result[j] = {
            "frequency_cm1": float(freq),
            "q_steps": q_steps,
            "structures": structures,
            "max_cartesian_displacement": max_disps,
        }

    return result


def _read_epsilon(vasprun_path: str | Path) -> np.ndarray:
    """Parse the electronic dielectric tensor from a LEPSILON or LCALCEPS
    ``vasprun.xml``.

    Deliberately reuses the same parser as ``doped_spectra.ir.
    parse_born_charges`` (``phonopy.interface.vasp.VasprunxmlExpat``,
    reading the ``epsilon`` varray) rather than a vendored/pymatgen OUTCAR
    parser -- see ``_vendored/README.md`` ("Why not interfaces/
    vasp_interface.py") for why. As a consequence, only calculations that
    write the standard ``epsilon`` varray to ``vasprun.xml`` (LEPSILON) or
    ``epsilon_scf`` (LCALCEPS; Phonopy's parser reads either) are
    supported -- not the "REAL DIELECTRIC
    FUNCTION"/density-density (``LOPTICS``) fallback that upstream
    Phonopy-Spectroscopy's OUTCAR parser also handled.
    """
    _require_phonopy()
    from phonopy.interface.vasp import VasprunxmlExpat, get_io_module_to_decompress

    vasprun_path = Path(vasprun_path)
    if not vasprun_path.exists():
        raise FileNotFoundError(vasprun_path)

    myio = get_io_module_to_decompress(vasprun_path)
    with myio.open(vasprun_path, "rb") as f:
        vasprun = VasprunxmlExpat(f)
        vasprun.parse()

    epsilon = vasprun.epsilon
    if epsilon.size == 0:
        raise ValueError(
            f"No dielectric tensor found in {vasprun_path} -- was this a "
            "LEPSILON=.TRUE. or LCALCEPS=.TRUE. calculation?"
        )
    return epsilon


def collect_dielectric_tensors(
    dirs: dict[float, str | Path],
    cell_volume: float,
    vasprun_name: str = "vasprun.xml",
    allow_unconverged: bool = False,
) -> np.ndarray:
    """Parse the electronic dielectric tensor from each finished LEPSILON
    calculation in ``dirs`` and compute the Raman activity tensor of one
    mode, alpha'_j = V/(4*pi) * d(eps)/dQ_j, by central differences.

    Parameters
    ----------
    dirs
        Mapping of normal-mode-coordinate displacement step (a key of
        ``generate_raman_displacements(...)[mode]["q_steps"]``) to the VASP
        run directory for that displacement, containing a finished
        ``raman_dielectric_incar``/LEPSILON ``vasprun.xml``. Must have
        exactly two entries -- only the two-point central-difference
        stencil is supported (matches the vendored ``calculate_raman_
        activity_tensor``).
    cell_volume
        Volume (Ang^3) of the *undisplaced* cell, e.g. ``structure.volume``.
    vasprun_name
        Filename to look for inside each directory.
    allow_unconverged
        Read a run whose SCF stopped at NELM short of EDIFF anyway, with a
        warning. By default it is refused: VASP exits normally then, and
        its eps is that of an unfinished density (``_convergence.py``).

    Returns
    -------
    (3, 3) Raman activity tensor for this mode. Scalar-average with
    ``doped_spectra._vendored.spectroscopy.raman.
    scalar_average_raman_activity_tensor`` for a powder intensity (this is
    what ``raman_spectrum`` does), or keep the full tensor for
    polarised/oriented work.

    Notes
    -----
    Only the standard LEPSILON output is supported -- see ``_read_epsilon``
    and ``_vendored/README.md`` for the LOPTICS/density-density caveat.
    """
    with scf_gate(allow_unconverged):
        require_scf_converged([Path(d) / vasprun_name for d in dirs.values()], "dielectric runs")
    return _activity_tensor(dirs, cell_volume, vasprun_name)


def _activity_tensor(dirs: dict[float, str | Path], cell_volume: float, vasprun_name: str) -> np.ndarray:
    """``collect_dielectric_tensors`` after its SCF check."""
    q_disps = list(dirs.keys())
    eps_tensors = [
        _read_epsilon(Path(dirs[q]) / vasprun_name) for q in q_disps
    ]
    return _raman.calculate_raman_activity_tensor(
        eps_tensors, q_disps, cell_volume, "finite_difference"
    )


def raman_spectrum(
    cell_volume: float,
    displacement_sets: dict[int, dict],
    dirs: dict[int, dict[float, str | Path]],
    vasprun_name: str = "vasprun.xml",
    metadata: dict | None = None,
    allow_unconverged: bool = False,
) -> Spectrum:
    """End-to-end Raman post-processing: for each mode in
    ``displacement_sets``, collect its Raman activity tensor via
    ``collect_dielectric_tensors``, scalar-average it for a powder/
    unpolarised spectrum, and pack the result into a stick ``core.Spectrum``
    -- full per-mode tensors are kept in ``metadata`` for polarised/oriented
    work.

    Parameters
    ----------
    cell_volume
        Volume (Ang^3) of the undisplaced (defect) supercell, e.g.
        ``structure.volume`` -- or, when reloading a manifest,
        ``parse_raman_calculation`` supplies this from the value recorded
        at ``generate_raman_calculation`` time, so no live ``Structure`` is
        needed just to get its volume back.
    displacement_sets
        A mapping ``{mode_index: {"frequency_cm1": float, ...}}`` -- only
        ``"frequency_cm1"`` is read here, so both
        ``generate_raman_displacements``'s output and
        ``parse_raman_calculation``'s lighter-weight reconstruction of it
        work directly.
    dirs
        ``{mode_index: {q_step: run_dir}}``, one ``q_step -> run_dir``
        mapping per mode in ``displacement_sets`` (i.e. the same shape
        ``collect_dielectric_tensors`` expects for a single mode, one level
        up for "all the modes making up this spectrum").
    metadata
        Merged into the returned ``Spectrum.metadata`` (after
        ``technique``/``mode_indices``/``raman_tensors``, so caller keys
        win on collision).
    allow_unconverged
        Read runs whose SCF stopped at NELM short of EDIFF anyway, with a
        warning, and list them in ``metadata["scf_convergence"]``. By
        default every run is checked first and any such run refused
        (``_convergence.py``).

    Returns
    -------
    A ``core.Spectrum`` with ``kind="raman"``, ``units="cm-1"``,
    ``positions``/``intensities`` the scalar-averaged stick spectrum
    (one entry per mode, sorted by mode index), and
    ``metadata["raman_tensors"]`` the full ``{mode_index: [[...]]}`` 3x3
    tensors for anything needing more than the powder average.

    See the module docstring for the LO-TO/q_direction caveat that applies
    to the eigendisplacements ``displacement_sets`` was built from.
    """
    mode_indices = sorted(displacement_sets)
    with scf_gate(allow_unconverged) as gate:
        require_scf_converged(
            [Path(d) / vasprun_name for j in mode_indices for d in dirs[j].values()], "dielectric runs",
        )

    positions = np.empty(len(mode_indices))
    intensities = np.empty(len(mode_indices))
    tensors: dict[int, list] = {}

    for i, j in enumerate(mode_indices):
        tensor = _activity_tensor(dirs[j], cell_volume, vasprun_name)
        positions[i] = displacement_sets[j]["frequency_cm1"]
        intensities[i] = _raman.scalar_average_raman_activity_tensor(tensor)
        tensors[j] = tensor.tolist()

    md = {
        "technique": "Raman",
        "mode_indices": mode_indices,
        "raman_tensors": tensors,
        **gate.provenance(),
        **(metadata or {}),
    }
    return Spectrum(
        positions=positions,
        intensities=intensities,
        kind="raman",
        units="cm-1",
        is_stick=True,  # one entry per discrete mode, not a curve
        metadata=md,
    )


def tensor_raman_spectrum(
    structure: Structure,
    freqs_cm1: np.ndarray,
    eigendisplacements: np.ndarray,
    provider,
    step: float = 0.01,
    mode_filter: Callable[[int, float], bool] | None = None,
    mode_filter_description: str | None = None,
    step_type: str = "delta_q",
    metadata: dict | None = None,
) -> Spectrum:
    """The same Raman spectrum as ``raman_spectrum``, with eps at the +/-Q
    displacements from a tensor provider instead of from LEPSILON runs.

    This is where the Raman cost actually goes, and why a dielectric model
    is worth more here than a force model. Per mode the VASP route needs
    two supercell dielectric runs -- 5.2 core-h each on 64-atom CdTe, so
    ten hand-picked modes of a 208-atom NFPP defect is the better part of a
    thousand core-hours (``docs/techniques.md``) -- while a rank-2 TNEP
    model answers each displaced cell in milliseconds on a CPU. The maths
    downstream is untouched: the same vendored Phonopy-Spectroscopy
    ``calculate_raman_activity_tensor``, the same central difference over
    the same ``generate_raman_displacements`` structures, the same scalar
    average, the same ``Spectrum``. Only where eps comes from changes.

    ``provider`` is a ``backends._providers.TensorProvider``: it must offer
    ``susceptibility``, from which eps = I + chi. A rank-1 (dipole) model is
    refused rather than quietly misused -- it predicts the cell dipole, not
    the susceptibility, and has nothing to say about Raman.

    The frequency and localisation filters are ``mode_filter``, exactly as
    in ``generate_raman_displacements`` and ``generate_raman_calculation``:
    a model being cheap is a reason to afford more modes, not a reason to
    stop recording which ones were chosen and why
    (``mode_filter_description``).

    References
    ----------
    The rank-2 TNEP construction is Xu et al., J. Chem. Theory Comput. 20,
    3273 (2024); its use for a Raman spectrum is Rosander et al., Phys.
    Rev. B 111, 064107 (2025).
    """
    from pymatgen.io.ase import AseAtomsAdaptor

    provides = tuple(getattr(provider, "provides", ()))
    if "susceptibility" not in provides:
        raise ValueError(
            f"this provider offers {provides or '()'} and Raman needs 'susceptibility' "
            "(eps_inf - I of the cell). A rank-1 TNEP model predicts the cell dipole; the "
            "rank-2 one (nep.in's model_type 2) predicts the susceptibility."
        )

    displacement_sets = generate_raman_displacements(
        structure, freqs_cm1, eigendisplacements, step=step,
        mode_filter=mode_filter, step_type=step_type,
    )
    mode_indices = sorted(displacement_sets)
    positions = np.array([displacement_sets[j]["frequency_cm1"] for j in mode_indices], dtype=float)
    intensities = np.empty(len(mode_indices))
    tensors: dict[int, list] = {}
    identity = np.eye(3)

    for i, j in enumerate(mode_indices):
        entry = displacement_sets[j]
        eps_tensors = [
            identity + np.asarray(
                provider.susceptibility(AseAtomsAdaptor.get_atoms(displaced)), dtype=float
            )
            for displaced in entry["structures"]
        ]
        tensor = _raman.calculate_raman_activity_tensor(
            eps_tensors, list(entry["q_steps"]), structure.volume, "finite_difference"
        )
        intensities[i] = _raman.scalar_average_raman_activity_tensor(tensor)
        tensors[j] = tensor.tolist()

    md = {
        "technique": "Raman",
        "mode_indices": mode_indices,
        "raman_tensors": tensors,
        "epsilon_source": "tensor_provider",
        "tensor_provider": {
            "provides": list(provides),
            "model": getattr(provider, "record", None),
            # What the provider's number is, so a normalisation error is
            # traceable: a rank-2, dimensionless chi of this cell (intensive),
            # converted at the provider's edge from the model's own
            # convention (TNEP: extensive N chi unless extensive=False).
            "response": {
                "quantity": "chi = eps_inf - I", "rank": 2, "units": "dimensionless",
                "convention": "intensive: per cell, as returned by provider.susceptibility",
                "model_output_extensive": getattr(provider, "extensive", None),
                "normalisation": ("divided by the atom count (TNEPTensorProvider, extensive=True)"
                                  if getattr(provider, "extensive", None) else
                                  "as returned" if getattr(provider, "extensive", None) is False else
                                  "provider-defined (not a TNEPTensorProvider)"),
                "validated": False,
            },
            "note": "eps = I + chi from the model at each +/-Q displacement; "
                    "the activity tensor, the central difference and the average are "
                    "raman.py's own, unchanged",
        },
        "step": step,
        "step_type": step_type,
        "mode_filter_description": mode_filter_description,
        **(metadata or {}),
    }
    return Spectrum(
        positions=positions,
        intensities=intensities,
        kind="raman",
        units="cm-1",
        is_stick=True,
        metadata=md,
    )


# ---------------------------------------------------------------------------
# Setup/parse: write LEPSILON inputs + raman_manifest.yaml, reload it later
# ---------------------------------------------------------------------------


def generate_raman_calculation(
    structure: Structure,
    freqs_cm1: np.ndarray,
    eigendisplacements: np.ndarray,
    output_dir: str | Path,
    step: float = 0.01,
    mode_filter: Callable[[int, float], bool] | None = None,
    mode_filter_description: str | None = None,
    step_type: str = "delta_q",
    raman_incar_settings: dict | None = None,
    kpoints: Kpoints | None = None,
    potcar_path: str | Path | None = None,
    phonopy_disp_yaml: str | Path | None = None,
    epsilon_method: str = "lepsilon",
    mode_source: dict | None = None,
) -> dict:
    """Write the +/-step dielectric-tensor VASP inputs for every mode passing
    ``mode_filter``, plus ``raman_manifest.yaml`` -- a self-describing
    record of exactly which modes were included/excluded (and, via
    ``mode_filter_description``, why), the mode/step -> directory mapping,
    the normal-coordinate convention used, and a hash of the undisplaced
    structure -- so ``parse_raman_calculation`` can drive
    ``collect_dielectric_tensors``/``raman_spectrum`` in a later session
    without the caller reconstructing any of this by hand.

    Layout written under ``output_dir``::

        raman_manifest.yaml
        mode-001/
            disp-1/{POSCAR,INCAR,KPOINTS}   # q_steps[0], typically -step
            disp-2/{POSCAR,INCAR,KPOINTS}   # q_steps[1], typically +step
        mode-004/
            disp-1/...
            disp-2/...
        ...                                  # one directory pair per mode
                                               # that passed mode_filter

    Parameters
    ----------
    structure, freqs_cm1, eigendisplacements, step, mode_filter, step_type
        As ``generate_raman_displacements`` -- this function calls it
        internally to get the displaced structures.
    mode_filter_description
        Free-text description of *why* ``mode_filter`` selects what it
        does (e.g. ``"50-600 cm^-1 AND localization_ratio(defect radius="
        "5.0 Ang) > 0.3"``) -- recorded verbatim in the manifest.
        ``mode_filter`` itself is an opaque callable; this is the only way
        the manifest can explain the selection beyond a per-mode
        include/exclude flag. Strongly recommended whenever ``mode_filter``
        is not ``None``.
    raman_incar_settings
        Overrides forwarded to ``inputs.raman_dielectric_incar``.
    epsilon_method
        ``"lepsilon"`` (DFPT, default) or ``"lcalceps"`` (finite fields):
        how eps is computed at each displaced geometry -- see
        ``inputs.raman_dielectric_incar`` for the trade-off. Recorded in
        the manifest; every displaced geometry uses the same one.
    mode_source
        Where ``freqs_cm1``/``eigendisplacements`` came from, as
        ``ir.gamma_modes`` reports it -- recorded in the manifest and
        carried into the parsed spectrum's metadata, so a spectrum whose
        modes came from a partial Hessian says so.
    kpoints
        Shared across all directories; defaults to Gamma-only (as
        ``ir.generate_ir_calculation``).
    potcar_path
        If given, copied verbatim into every directory (as
        ``ir.generate_ir_calculation``).
    phonopy_disp_yaml
        Path to the ``phonopy_disp.yaml`` (if any) that the phonon
        calculation ``freqs_cm1``/``eigendisplacements`` came from --
        recorded in the manifest purely for provenance/traceability back to
        that calculation; not read or validated here.

    Returns
    -------
    dict with keys ``manifest_path``, ``displacement_sets`` (as returned by
    ``generate_raman_displacements``) and ``entries`` (the flat list also
    written to the manifest: one dict per mode/step directory).
    """
    _require_phonopy()
    import yaml

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    displacement_sets = generate_raman_displacements(
        structure, freqs_cm1, eigendisplacements, step, mode_filter, step_type
    )

    mode_selection = []
    for j, freq in enumerate(freqs_cm1):
        included, reason = _select_mode(j, float(freq), mode_filter)
        mode_selection.append(
            {"index": j, "freq_cm1": float(freq), "included": included, "reason": reason}
        )

    kpts = kpoints if kpoints is not None else Kpoints.gamma_automatic((1, 1, 1))
    incar = raman_dielectric_incar(raman_incar_settings, method=epsilon_method)

    nmodes = len(freqs_cm1)
    width = max(3, len(str(max(nmodes - 1, 0))))

    entries = []
    for j in sorted(displacement_sets):
        entry = displacement_sets[j]
        mode_dir = output_dir / f"mode-{j:0{width}d}"
        mode_dir.mkdir(exist_ok=True)

        for i, (q_step, disp_structure) in enumerate(
            zip(entry["q_steps"], entry["structures"]), start=1
        ):
            d = mode_dir / f"disp-{i}"
            d.mkdir(exist_ok=True)
            Poscar(disp_structure).write_file(d / "POSCAR")
            incar.write_file(d / "INCAR")
            kpts.write_file(d / "KPOINTS")
            if potcar_path is not None:
                copy_potcar_if_needed(potcar_path, d / "POTCAR")

            entries.append(
                {
                    "mode_index": j,
                    "freq_cm1": entry["frequency_cm1"],
                    "step": float(q_step),
                    "dir": str(d.relative_to(output_dir)),
                }
            )

    manifest = {
        "schema_version": _MANIFEST_SCHEMA_VERSION,
        "provenance": {
            "generated_by": "doped_spectra.raman.generate_raman_calculation",
            "phonopy_disp_yaml": str(phonopy_disp_yaml) if phonopy_disp_yaml else None,
            "cell_volume_ang3": float(structure.volume),
            "poscar_sha256": poscar_sha256(structure),
            "nominal_step": float(step),
            "step_type": step_type,
            "normal_coordinate_convention": _NORMAL_COORDINATE_CONVENTION,
            "mode_filter_description": mode_filter_description,
            "epsilon_method": str(epsilon_method).strip().lower(),
            "mode_source": mode_source,
            "vasp_binary": vasp_binary_for(kpts, incar),
        },
        "mode_selection": mode_selection,
        "entries": entries,
    }

    manifest_path = output_dir / "raman_manifest.yaml"
    with open(manifest_path, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)

    return {
        "manifest_path": manifest_path,
        "displacement_sets": displacement_sets,
        "entries": entries,
    }


def parse_raman_calculation(
    root: str | Path,
    structure: Structure | None = None,
    vasprun_name: str = "vasprun.xml",
    metadata: dict | None = None,
    allow_unconverged: bool = False,
) -> Spectrum:
    """Reload ``raman_manifest.yaml`` written by ``generate_raman_
    calculation`` and run the full parse -> Raman activity tensor ->
    scalar-averaged ``Spectrum`` pipeline, without reconstructing the
    mode/step -> directory mapping by hand (possibly in a different
    session/process than the one that ran ``generate_raman_calculation``).

    Parameters
    ----------
    root
        Directory containing ``raman_manifest.yaml`` (i.e. the
        ``output_dir`` originally passed to ``generate_raman_calculation``).
    structure
        Optional: the undisplaced (defect) supercell, for a best-effort
        integrity check against the POSCAR hash recorded in the manifest
        (warns, doesn't raise, on a mismatch -- see ``_files.poscar_sha256``).
        Not otherwise needed: the cell volume needed for the Raman
        activity-tensor normalisation is read from the manifest itself.
    vasprun_name
        Filename to look for inside each mode/step directory.
    metadata
        Merged into the returned ``Spectrum.metadata``, after the
        provenance keys this function adds (``raman_manifest_path``,
        ``phonopy_disp_yaml``, ``mode_filter_description``,
        ``mode_selection``) and everything ``raman_spectrum`` itself adds,
        so caller keys win on collision.
    allow_unconverged
        As ``raman_spectrum``'s: read runs whose SCF stopped at NELM anyway,
        recorded.

    Returns
    -------
    Same as ``raman_spectrum``.
    """
    _require_phonopy()

    root = Path(root)
    manifest_path = root / "raman_manifest.yaml"
    manifest = read_manifest(
        manifest_path, _MANIFEST_SCHEMA_VERSION,
        not_found_hint="run generate_raman_calculation first",
    )

    provenance = manifest["provenance"]

    if structure is not None:
        actual_hash = poscar_sha256(structure)
        expected_hash = provenance.get("poscar_sha256")
        if expected_hash is not None and actual_hash != expected_hash:
            warnings.warn(
                f"POSCAR hash of the supplied structure ({actual_hash[:12]}"
                f"...) does not match the one recorded in {manifest_path} "
                f"({expected_hash[:12]}...) -- make sure this is the same "
                "undisplaced structure generate_raman_calculation was "
                "given (this is a best-effort text-hash check, not a "
                "guarantee -- see _files.poscar_sha256).",
                stacklevel=2,
            )

    cell_volume = provenance["cell_volume_ang3"]

    displacement_sets: dict[int, dict] = {}
    dirs: dict[int, dict[float, Path]] = {}
    for entry in manifest["entries"]:
        j = entry["mode_index"]
        displacement_sets.setdefault(j, {"frequency_cm1": entry["freq_cm1"]})
        dirs.setdefault(j, {})[entry["step"]] = root / entry["dir"]

    md = {
        "raman_manifest_path": str(manifest_path),
        "phonopy_disp_yaml": provenance.get("phonopy_disp_yaml"),
        "mode_filter_description": provenance.get("mode_filter_description"),
        # Manifests written before the choice existed were all LEPSILON.
        "epsilon_method": provenance.get("epsilon_method", "lepsilon"),
        "mode_source": provenance.get("mode_source"),
        "mode_selection": manifest.get("mode_selection"),
        **(metadata or {}),
    }

    return raman_spectrum(cell_volume, displacement_sets, dirs, vasprun_name, md, allow_unconverged)
