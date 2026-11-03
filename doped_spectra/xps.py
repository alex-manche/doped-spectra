"""XPS via core-level eigenvalues, on the same setup/parse contract as
``ir.py``/``nmr.py``/``xas.py``.

**Not the same physics as ``photoemission.py``** -- this module computes
CORE levels (``ICORELEVEL``, one eigenvalue or a handful per atom/shell,
and the chemical *shift* of that eigenvalue near a defect). If the
question is instead "what does the defect's *valence-band* photoemission
spectrum (UPS/XPS/HAXPES) look like, weighted by photoionisation cross-
sections and broadened the way a real spectrometer would see it, and are
there defect states in the gap", that is ``photoemission.py`` (built on
Galore), not this module -- see that module's docstring part 0 for the
full comparison. Both can be run on the same supercell for complementary
information.

Target system: CdTe bulk + v_Cd, Cd 3d and Te 3d/4d core levels (the
levels an in-house/lab XPS source can actually reach). **Written and
tested against VASP 6.6.0** -- see "What's confirmed vs not" below.

0. What's confirmed vs not (VASP wiki, checked 2026 against 6.6.0)
--------------------------------------------------------------------
Confirmed directly against the wiki (``ICORELEVEL`` page, checked while
writing this, not assumed):

- **ICORELEVEL=1** (initial-state approximation): "This just involves
  recalculating the KS eigenvalues of the core states after a
  self-consistent calculation of the valence charge density" -- **one**
  calculation for the *whole cell*, no core hole, gives every atom's
  every core level at once. No ``CLNT``/``CLN``/``CLL``/``CLZ`` needed
  (those are ``ICORELEVEL=2``-specific; ``inputs.xps_initial_state_incar``
  sets only ``ICORELEVEL=1``).
- **ICORELEVEL=2** (final-state approximation): "Electrons are removed
  from the core and placed into the valence" -- one calculation *per site
  per level*, but includes screening/relaxation the initial-state
  approximation misses. Same machinery as ``xas.py``'s SCH method (same
  ``CLNT``/``CLN``/``CLL``/``CLZ`` tags, same split-absorber POSCAR/
  POTCAR requirement) -- reused directly here (see part 2 below), not
  reimplemented.
- **Output format**: both modes print a ``"the core state eigenenergies
  are"`` OUTCAR block, one line per atom, AO-label/eigenvalue pairs (e.g.
  ``"1s -3729.56 2s -724.93 2p -694.78"``) -- read via
  ``pymatgen.io.vasp.outputs.Outcar.read_core_state_eigen`` (checked
  directly against pymatgen's source: a plain per-atom
  ``{"1s": [...], "2s": [...], ...}`` parser, not gated behind any
  ICORELEVEL-specific flag, so it works unchanged for both modes here).
  This was confirmed against real user-reported OUTCAR excerpts (VASP
  forum threads, not the wiki proper, since the wiki's own ICORELEVEL
  page doesn't show a full worked OUTCAR example) -- **not** independently
  pinned against a real 6.6.0 OUTCAR yet, see the module TODO.

**Not confirmed / not applicable here**: whether ``ICORELEVEL=1``'s single
calculation needs any settings beyond the tag itself (e.g. tighter
``EDIFF``, denser k-mesh) beyond this package's shared ``_BASE`` -- left
at the shared defaults, no ICORELEVEL=1-specific literature/wiki guidance
was found either way.

1. Central physics: shifts, not absolute binding energies
-------------------------------------------------------------
A periodic-cell calculation has **no vacuum level**: the zero of energy is
whatever the plane-wave/PAW basis and cell happen to define, not "an
electron at rest infinitely far away" (the actual reference an
experimental binding energy is measured against). On top of that, PAW
core-level eigenvalues are not variational, physical observables the way
a valence-band eigenvalue arguably is close to being -- they depend on the
frozen-core reconstruction baked into the pseudopotential. Concretely:
this module's raw ``binding_energy_eV`` numbers should **not** be compared
to a measured XPS binding-energy table, ever, for any element.

What *is* physically meaningful, and directly comparable both between
sites and (with alignment, see part 4) between separate supercells, is the
**core-level shift (CLS)**: the difference between one site's core-level
energy and a reference. Every systematic error above -- the arbitrary
energy zero, the frozen-core approximation, the functional, the
pseudopotential -- is common to both sides of that subtraction and mostly
cancels. This module is built around that quantity end to end, the same
way ``nmr.py`` is built around ``nmr_shifts`` rather than raw ``sigma_iso``:
``core_level_shifts`` is the central analysis function, ``shifts_vs_
distance``/``plotting.plot_core_level_shifts`` are the deliverables, and
``xps_stick_spectrum`` (raw levels, for completeness) is explicitly the
secondary view.

2. Setup: two methods, one machinery reused for the expensive one
-----------------------------------------------------------------------
``generate_xps_calculation(structure, output_dir, method=...)``:

- ``"initial_state"`` (``ICORELEVEL=1``, default): cheap, one calculation,
  every symmetry-inequivalent site's every core level in one OUTCAR.
- ``"final_state"`` (``ICORELEVEL=2``): one core-hole calculation per
  (site, level) -- this is **exactly** ``xas.py``'s supercell core-hole
  (SCH) setup (site enumeration, distance truncation, split-absorber
  POSCAR/POTCAR, XCH/FCH electron treatment), just pointed at a specific
  core level instead of an absorption edge. Rather than duplicate that
  machinery, ``generate_xps_calculation(method="final_state", ...)``
  calls ``xas.generate_xas_calculation`` directly (see its source, not
  just its docstring, to see there's no reimplementation) and re-labels
  the result as ``xps_manifest.yaml`` with the level recorded per entry --
  ``write_manifest=False`` on that call, so the directory carries exactly
  one manifest rather than answering to two technique readers at once.

  One consequence of the reuse is easy to miss and expensive: the split
  gives the written POSCAR ``NTYP + 1`` species and reorders its atoms,
  so any per-species (``LDAUU``...) or per-atom (``MAGMOM``) INCAR
  setting the caller passed for the *input* cell no longer describes it.
  ``xas.remap_incar_for_absorber_split`` rewrites them, and raises
  naming the tag when it cannot -- an unrewritten ``LDAUU`` leaves the
  absorbing atom, the one the calculation is about, with no Hubbard U.
  ``xas.py``'s ``edge`` shorthand ("K", "L1", "L23", ...) is extended
  (``inputs.xas_sch_incar``) with the M/N-shell entries ("M45"=3d,
  "N45"=4d, ...) this module's target levels need -- one shared edge/
  level table rather than two.

3. Parsing and analysis
----------------------------
``parse_xps_calculation`` -> ``XPSResult`` (one ``XPSSiteResult`` per
(site, level), species/multiplicity/distance-to-defect carried over from
the manifest). ``core_level_shifts`` mirrors ``nmr.nmr_shifts``: internal
referencing by default (mean over a separate bulk ``XPSResult``, or
self-referencing over ``result``'s own far-from-defect sites via
``reference_radius``/``defect_frac_coords``), or an absolute float.
**Sign convention differs from ``nmr.nmr_shifts``** -- this module follows
the surface-core-level-shift literature's own convention, ``shift =
BE_site - BE_reference`` (positive shift = more tightly bound than the
reference), the opposite subtraction order to NMR's ``delta = sigma_ref -
sigma_iso``. Don't assume the sign matches between the two modules.

4. Comparing two supercells: reuse xas.py's alignment, don't reimplement it
--------------------------------------------------------------------------
Comparing sites *within one calculation* (e.g. near- vs far-from-defect in
the same defect supercell) needs no extra alignment -- they already share
an energy zero. Comparing **across supercells** (bulk vs defect) does:
exactly the problem ``xas.py``'s module docstring covers in detail for
XAS, and exactly the same fix applies here, because it's the same
underlying issue (an arbitrary per-calculation energy reference). Rather
than a second implementation, ``core_level_shifts``/``shifts_vs_distance``
take an ``alignment_shift`` (eV, default 0.0) that the caller obtains from
``xas.core_level_shift_from_outcar`` (mean electrostatic potential at a
reference site far from the defect, in *each* calculation being compared).
Because that default is 0.0 and nothing forced a caller to change it,
``core_level_shifts`` **warns** whenever ``reference`` is a different
``XPSResult`` and no alignment was given -- the one combination that
returns plausible, wrong numbers. Self-referencing does not warn; it needs
no alignment
and supplies here -- this module only *applies* that number, it does not
recompute it. ``xas.core_level_shift_from_outcar`` is re-exported from
here for convenience.

5. What this module deliberately does NOT do
--------------------------------------------------
This is a core-level-*shift* tool, not an XPS spectrum simulator, and
never claims otherwise:

- **No photoionisation cross-sections.** Relative intensities between
  different elements/levels in a real XPS spectrum depend on
  element/level/photon-energy-specific cross-sections (e.g. Scofield
  factors) this module does not compute; ``xps_stick_spectrum``'s
  intensities are site *multiplicities* only, meaningful for comparing
  sites of the *same* level, not across levels or elements.
- **No Shirley (or any other) inelastic background.** Real XPS spectra
  ride on a background from inelastically scattered electrons; nothing
  here models it.
- **No spin-orbit splitting.** VASP's ``CLL``/edge tags used here (e.g.
  "M45" for 3d) do not distinguish 3d3/2 from 3d5/2 -- a real Cd/Te 3d
  XPS doublet is not reproduced, only its (unsplit) average position via
  the core-level shift.
- **Any instrumental broadening applied for display (e.g. in a plotted
  ``xps_stick_spectrum``) is purely cosmetic** -- a Gaussian/Lorentzian
  width chosen to make sticks visible, not a modelled experimental
  resolution function, and must not be read as such.

TODO(first real OUTCARs): pin the ``"the core state eigenenergies are"``
block format above against a real VASP 6.6.0 OUTCAR for both ICORELEVEL=1
and ICORELEVEL=2 (add under ``tests/data/``, mirroring the vasprun.xml/
OUTCAR TODOs in ``ir.py``/``raman.py``/``nmr.py``/``xas.py``).
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Incar, Kpoints, Poscar

from ._convergence import require_scf_converged, scf_gate
from ._files import copy_potcar_if_needed, poscar_sha256
from ._manifest import read_manifest
from .core import Spectrum
from .geometry import distance_table, sites_within
from .inputs import _warn_total_energies_at_ispin1, xps_initial_state_incar
from .charge import Alignment
from ._density_check import (
    ELECTRON_COUNT_TOL_E,
    MAGNETISATION_TOL_MU_B,
    refuse_unconverged_densities,
)
from .vasp_binary import vasp_binary_for
from .xas import (
    core_level_shift_from_outcar,
    generate_xas_calculation,
    inequivalent_absorber_sites,
)

__all__ = [
    "XPSSiteResult",
    "XPSResult",
    "generate_xps_calculation",
    "parse_xps_calculation",
    "core_level_shifts",
    "shifts_vs_distance",
    "xps_stick_spectrum",
    "core_level_shift_from_outcar",
]

_MANIFEST_SCHEMA_VERSION = 1

# Standard X-ray (Siegbahn) edge <-> spdf-orbital-label mapping -- the same
# physical (n, l) values as inputs.xas_sch_incar's `edge` table, just in
# the notation VASP's own OUTCAR AO labels ("1s", "2s", ..., "3d", "4d")
# use rather than X-ray notation ("K", "L1", ..., "M45", "N45"). Kept here
# (not duplicated into inputs.py) since it's an XPS-facing convenience,
# not an INCAR concern.
_SPDF_TO_EDGE = {
    "1s": "K",
    "2s": "L1",
    "2p": "L23",
    "3s": "M1",
    "3p": "M23",
    "3d": "M45",
    "4s": "N1",
    "4p": "N23",
    "4d": "N45",
}

# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass
class XPSSiteResult:
    """One (site, core level) result -- ``binding_energy_eV`` is the
    negative of VASP's raw KS core eigenvalue (standard XPS-community sign:
    binding energy > 0, larger = more tightly bound), **not** an
    experimentally comparable number on its own, see the module docstring.
    """

    index: int
    species: str | None
    level: str  # AO label, e.g. "3d" (see _SPDF_TO_EDGE for the X-ray equivalent)
    binding_energy_eV: float
    multiplicity: int
    distance_to_defect: float | None = None


@dataclass
class XPSResult:
    """A parsed XPS calculation: one ``XPSSiteResult`` per (site, level)
    -- unlike ``NMRResult``, a given site index can appear more than once
    here (once per core level reported for it)."""

    method: str  # "initial_state" | "final_state"
    sites: list[XPSSiteResult]
    structure: Structure | None = None
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


def _distance(structure: Structure, defect_frac_coords, idx: int) -> float | None:
    if defect_frac_coords is None:
        return None
    d, _ = structure.lattice.get_distance_and_image(
        np.asarray(defect_frac_coords, dtype=float), structure[idx].frac_coords
    )
    return float(d)


def _generate_initial_state(
    structure: Structure,
    output_dir: Path,
    species: Sequence[str] | None,
    defect_frac_coords,
    max_radius,
    symprec: float,
    incar_settings: dict | None,
    kpoints: Kpoints | None,
    potcar_path,
) -> dict:
    species_list = list(species) if species else sorted(structure.symbol_set)

    entries = []
    for sp in species_list:
        for idx, mult in inequivalent_absorber_sites(structure, sp, symprec=symprec):
            entries.append(
                {
                    "site_index": int(idx),
                    "species": sp,
                    "multiplicity": int(mult),
                    "distance_to_defect": _distance(structure, defect_frac_coords, idx),
                    "dir": ".",
                }
            )

    incar = xps_initial_state_incar(incar_settings)
    kpts = kpoints if kpoints is not None else Kpoints.gamma_automatic((1, 1, 1))

    Poscar(structure).write_file(output_dir / "POSCAR")
    incar.write_file(output_dir / "INCAR")
    kpts.write_file(output_dir / "KPOINTS")
    if potcar_path is not None:
        copy_potcar_if_needed(potcar_path, output_dir / "POTCAR")

    manifest = {
        "schema_version": _MANIFEST_SCHEMA_VERSION,
        "provenance": {
            "generated_by": "doped_spectra.xps.generate_xps_calculation",
            "method": "initial_state",
            "species": species_list,
            "poscar_sha256": poscar_sha256(structure),
            "max_radius": max_radius,
            "defect_frac_coords": (
                [float(c) for c in defect_frac_coords] if defect_frac_coords is not None else None
            ),
            "vasp_binary": vasp_binary_for(kpts, incar),
        },
        "entries": entries,
    }
    manifest_path = output_dir / "xps_manifest.yaml"
    import yaml

    with open(manifest_path, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)

    return {"manifest_path": manifest_path, "entries": entries}


def _generate_final_state(
    structure: Structure,
    output_dir: Path,
    absorber_species: str | None,
    level: str | None,
    potcar_path,
    cl_z: float,
    core_hole_method: str,
    defect_frac_coords,
    max_radius,
    symprec: float,
    incar_settings: dict | None,
    kpoints: Kpoints | None,
) -> dict:
    if absorber_species is None or level is None or potcar_path is None:
        raise ValueError(
            "method='final_state' requires absorber_species, level and "
            "potcar_path (it reuses xas.generate_xas_calculation's "
            "supercell core-hole setup -- see the module docstring)"
        )
    if level not in _SPDF_TO_EDGE:
        raise ValueError(f"Unknown level {level!r}; choose from {sorted(_SPDF_TO_EDGE)}")
    edge = _SPDF_TO_EDGE[level]

    # The entire per-site core-hole setup -- site enumeration, distance
    # truncation, split-absorber POSCAR/POTCAR, INCAR -- is xas.py's job
    # already; called directly rather than reimplemented (see the module
    # docstring's part 2).
    xas_info = generate_xas_calculation(
        structure,
        potcar_path,
        absorber_species,
        output_dir,
        edge=edge,
        cl_z=cl_z,
        method=core_hole_method,
        defect_frac_coords=defect_frac_coords,
        max_radius=max_radius,
        symprec=symprec,
        incar_settings=incar_settings,
        kpoints=kpoints,
        # This directory is an *XPS* calculation that reuses XAS's core-hole
        # machinery, so it gets one manifest, xps_manifest.yaml, written
        # below. Leaving xas_manifest.yaml alongside it made the directory
        # answer to two technique readers at once, which read_manifest has
        # no way to arbitrate.
        write_manifest=False,
    )

    entries = [{**entry, "level": level} for entry in xas_info["entries"]]

    # Read back rather than rebuilt: xas.py built these INCARs (part 2 of
    # the module docstring), and what it wrote is what VASP will run.
    if entries:
        written = Incar.from_file(output_dir / entries[0]["dir"] / "INCAR")
        _warn_total_energies_at_ispin1(
            (written,),
            "generate_xps_calculation(method='final_state'): these "
            "ICORELEVEL=2 runs are where a delta-SCF binding energy, "
            "E(core hole) - E(ground state), comes from (parse_xps_calculation "
            "itself reads the absorber's core eigenvalue)",
            stacklevel=3,
        )

    # vasp_binary is computed once, inside generate_xas_calculation (from
    # the KPOINTS/INCAR it actually wrote) and returned -- this function
    # never sees the resolved Incar/Kpoints objects directly (xas.py builds
    # them internally, per the module docstring's part 2
    # reuse-not-reimplement policy), so it is taken from the return value
    # rather than re-derived.
    vasp_binary = xas_info.get("vasp_binary")

    manifest = {
        "schema_version": _MANIFEST_SCHEMA_VERSION,
        "provenance": {
            "generated_by": "doped_spectra.xps.generate_xps_calculation",
            "method": "final_state",
            "absorber_species": absorber_species,
            "level": level,
            "edge": edge,
            "cl_z": cl_z,
            "core_hole_method": core_hole_method,
            "poscar_sha256": poscar_sha256(structure),
            "max_radius": max_radius,
            "defect_frac_coords": (
                [float(c) for c in defect_frac_coords] if defect_frac_coords is not None else None
            ),
            "vasp_binary": vasp_binary,
        },
        "entries": entries,
    }
    manifest_path = output_dir / "xps_manifest.yaml"
    import yaml

    with open(manifest_path, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)

    return {
        "manifest_path": manifest_path,
        "entries": entries,
        "xas_manifest_path": xas_info["manifest_path"],
    }


def generate_xps_calculation(
    structure: Structure,
    output_dir: str | Path,
    method: str = "initial_state",
    species: Sequence[str] | None = None,
    absorber_species: str | None = None,
    level: str | None = None,
    potcar_path: str | Path | None = None,
    cl_z: float = 1.0,
    core_hole_method: str = "xch",
    defect_frac_coords: Sequence[float] | None = None,
    max_radius: float | None = None,
    symprec: float = 0.01,
    incar_settings: dict | None = None,
    kpoints: Kpoints | None = None,
) -> dict:
    """Write a core-level-eigenvalue VASP calculation (or set of
    calculations) for ``structure``, plus ``xps_manifest.yaml``.

    Parameters
    ----------
    structure
        The relaxed (bulk or defect) supercell.
    method
        ``"initial_state"`` (default, cheap: ``ICORELEVEL=1``, one
        calculation for the whole cell) or ``"final_state"`` (expensive:
        ``ICORELEVEL=2`` core-hole, one calculation per site -- reuses
        ``xas.generate_xas_calculation`` directly, see the module
        docstring's part 2).
    species
        ``initial_state`` only: which species to enumerate inequivalent
        sites for (default: every species present in ``structure``).
    absorber_species, level
        ``final_state`` only, both required: element symbol and core
        level (AO label, e.g. ``"3d"`` -- see ``_SPDF_TO_EDGE`` for the
        supported set) to put the core hole on.
    potcar_path
        Required for ``final_state`` (forwarded to ``xas.
        generate_xas_calculation``); optional for ``initial_state``
        (copied verbatim if given, no splitting needed -- ``ICORELEVEL=1``
        doesn't isolate any species).
    cl_z, core_hole_method
        ``final_state`` only, forwarded to ``xas.generate_xas_calculation``
        as ``cl_z``/``method`` (renamed here to avoid clashing with this
        function's own ``method`` -- initial_state vs final_state).
    defect_frac_coords, max_radius
        If both given: ``distance_to_defect`` is recorded per entry for
        ``initial_state``; for ``final_state`` this also truncates the
        number of calculations exactly as ``xas.generate_xas_calculation``
        does (see there).
    symprec
        Forwarded to ``xas.inequivalent_absorber_sites``.
    incar_settings, kpoints
        Forwarded verbatim to the underlying INCAR/KPOINTS writers.

    Returns
    -------
    dict with keys ``manifest_path``, ``entries`` (plus, for
    ``final_state``, ``xas_manifest_path`` pointing at the underlying
    ``xas_manifest.yaml`` written by the reused ``xas.
    generate_xas_calculation`` call).
    """
    if method not in ("initial_state", "final_state"):
        raise ValueError(f"method must be 'initial_state' or 'final_state', got {method!r}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if method == "initial_state":
        return _generate_initial_state(
            structure, output_dir, species, defect_frac_coords, max_radius,
            symprec, incar_settings, kpoints, potcar_path,
        )
    return _generate_final_state(
        structure, output_dir, absorber_species, level, potcar_path, cl_z,
        core_hole_method, defect_frac_coords, max_radius, symprec,
        incar_settings, kpoints,
    )


# ---------------------------------------------------------------------------
# Parse
# ---------------------------------------------------------------------------


def _no_core_levels(outcar_path: Path) -> str:
    """Why an OUTCAR with no core-level block gives no XPS, and the fix:
    a run that never printed core levels, not a reference that does not
    match (which is what an empty result became one step later)."""
    icorelevel = None
    with open(outcar_path, errors="replace") as handle:
        for i, line in enumerate(handle):
            match = re.match(r"\s*ICORELEVEL\s*=\s*(-?\d+)", line)
            if match:
                icorelevel = int(match.group(1))
                break
            if i > 20000:
                break
    ran_with = f"it ran with ICORELEVEL = {icorelevel}" if icorelevel is not None else "it does not say ICORELEVEL"
    return (
        f"{outcar_path} has no core-level eigenenergies (no 'the core state eigenenergies are' block): {ran_with}. "
        "Initial-state XPS reads them from a run with ICORELEVEL = 1 (final-state, = 2), which "
        "'spec xps setup' writes; this run cannot give them, so it has to be run again with it."
    )


def parse_xps_calculation(
    root: str | Path,
    levels: Sequence[str] | None = None,
    structure: Structure | None = None,
    outcar_name: str = "OUTCAR",
    metadata: dict | None = None,
    electron_count_tol_e: float = ELECTRON_COUNT_TOL_E,
    magnetisation_tol_mu_b: float = MAGNETISATION_TOL_MU_B,
    allow_unconverged: bool = False,
) -> XPSResult:
    """Parse a completed ``generate_xps_calculation`` directory into an
    ``XPSResult``.

    Parameters
    ----------
    root
        Directory containing ``xps_manifest.yaml``.
    levels
        ``method="initial_state"`` only: which AO labels to keep (default:
        every level VASP printed for each entry's atom -- can be a lot for
        a heavy element; ``final_state`` results only ever have the one
        level the manifest was generated for, so this is ignored there).
    structure
        For a best-effort POSCAR-hash integrity check and species labels
        if the manifest's own ``POSCAR``/entries don't already carry them.
        If omitted, read from ``root/POSCAR`` when present.
    outcar_name
        Filename to look for (in ``root`` for ``initial_state``, in each
        ``entry["dir"]`` for ``final_state``).
    metadata
        Merged into the returned ``XPSResult.metadata``.
    electron_count_tol_e, magnetisation_tol_mu_b
        How far a calculation's final density may drift from the NELECT
        its own OUTCAR header records, and -- across a multi-site
        ``final_state`` set -- how far its members may disagree with each
        other about that count and about the magnetisation they converged
        to, before the directory is **refused** (see
        ``_density_check.refuse_unconverged_densities``, and the defaults' own note for
        why the two numbers differ). The NELECT check has its reference in
        the file and needs no second calculation, so it applies to a
        one-site set and to ``method="initial_state"`` as well; only the
        cross-site half needs a set.
    allow_unconverged
        Read a run whose SCF stopped at NELM short of EDIFF anyway, with a
        warning, recorded in ``metadata["scf_convergence"]``. By default it
        is refused (``_convergence.py``): VASP exits normally at NELM, and
        the density check below does not see a run whose density still
        integrates to NELECT.

    **A directory is refused, not warned about, when its calculations did
    not converge to the electronic state they were set up for.** A final
    density that does not integrate to the NELECT the run was handed is a
    diverged SCF. Across a set -- the same cell with the core hole moved
    -- a difference in electron count or in total magnetisation means the
    sites landed on different solutions, so the "shift" between two of
    them is that difference, not chemistry. None of it is visible in the
    total energies, and none of it stops VASP writing a complete,
    finished-looking OUTCAR, so it is checked here rather than left to the
    reader.

    Core-level eigenvalues are read via ``pymatgen.io.vasp.outputs.Outcar.
    read_core_state_eigen``, through ``_outcar.load_outcar_for_reading``
    rather than a bare ``Outcar(outcar_path)`` -- see that module's
    docstring for why a plain construction is not safe here (pymatgen's
    own eager, unrelated ``__init__`` parse can crash on a block this
    function never asked about).
    """
    root = Path(root)
    manifest_path = root / "xps_manifest.yaml"
    manifest = read_manifest(
        manifest_path, _MANIFEST_SCHEMA_VERSION,
        not_found_hint="run generate_xps_calculation first",
    )

    if structure is None:
        poscar_path = root / "POSCAR"
        if poscar_path.exists():
            structure = Structure.from_file(poscar_path)

    if structure is not None:
        expected_hash = manifest["provenance"].get("poscar_sha256")
        if expected_hash is not None:
            actual_hash = poscar_sha256(structure)
            if actual_hash != expected_hash:
                warnings.warn(
                    f"POSCAR hash of the supplied structure "
                    f"({actual_hash[:12]}...) does not match the one "
                    f"recorded in {manifest_path} ({expected_hash[:12]}"
                    "...) -- make sure this is the same structure "
                    "generate_xps_calculation was given (best-effort "
                    "text-hash check, not a guarantee).",
                    stacklevel=2,
                )

    from ._outcar import load_outcar_for_reading

    method = manifest["provenance"]["method"]
    sites: list[XPSSiteResult] = []

    runs = [root / outcar_name] if method == "initial_state" else \
        [root / name / outcar_name for name in dict.fromkeys(entry["dir"] for entry in manifest["entries"])]
    with scf_gate(allow_unconverged) as gate:
        require_scf_converged(runs, "core-level runs")

    # Before any eigenvalue is read, in either mode: a density that is not
    # the one the run was set up for makes everything derived from it
    # meaningless, whether or not there is a second calculation to compare
    # it with.
    refuse_unconverged_densities(
        root, manifest_path, manifest["entries"], outcar_name,
        electron_count_tol_e, magnetisation_tol_mu_b,
        consequence=("their core levels are not on a common footing and no "
                     "shift between them would mean anything"),
        rationale=(
            "A core-level shift is a difference of two eigenvalues, and every "
            "systematic error it relies on cancelling -- the arbitrary energy "
            "zero of a periodic cell, the frozen-core reconstruction, the "
            "functional -- only cancels between two calculations describing "
            "the same electronic state of the same cell."
        ),
        caller="parse_xps_calculation", command="spec xps parse",
    )

    if method == "initial_state":
        outcar_path = root / outcar_name
        if not outcar_path.exists():
            raise FileNotFoundError(outcar_path)
        eigs = load_outcar_for_reading(outcar_path).read_core_state_eigen()
        if not any(eigs):
            raise ValueError(_no_core_levels(outcar_path))

        for entry in manifest["entries"]:
            idx = entry["site_index"]
            if idx >= len(eigs):
                raise ValueError(
                    f"{outcar_path} has core-level data for {len(eigs)} atoms, "
                    f"but the manifest references site {idx}"
                )
            atom_eigs = eigs[idx]
            for ao_label, values in atom_eigs.items():
                if levels is not None and ao_label not in levels:
                    continue
                sites.append(
                    XPSSiteResult(
                        index=idx,
                        species=entry["species"],
                        level=ao_label,
                        binding_energy_eV=-float(values[-1]),  # last ionic step; sign, see module docstring
                        multiplicity=entry["multiplicity"],
                        distance_to_defect=entry.get("distance_to_defect"),
                    )
                )
    else:  # final_state
        level = manifest["provenance"]["level"]
        dir_cache: dict[str, float] = {}

        def _absorber_binding_energy(dir_name: str) -> float:
            if dir_name not in dir_cache:
                outcar_path = root / dir_name / outcar_name
                if not outcar_path.exists():
                    raise FileNotFoundError(outcar_path)
                eigs = load_outcar_for_reading(outcar_path).read_core_state_eigen()
                # The absorber is always written as the *last* atom in a
                # split-absorber POSCAR (xas.write_absorber_poscar/
                # _species_blocks) regardless of species-block splitting,
                # so its core-level data is always the last entry here.
                absorber_eigs = eigs[-1]
                if level not in absorber_eigs:
                    raise ValueError(
                        f"{outcar_path}: no {level!r} level found for the "
                        f"absorber atom (levels present: "
                        f"{sorted(absorber_eigs)})"
                    )
                dir_cache[dir_name] = -float(absorber_eigs[level][-1])
            return dir_cache[dir_name]

        for entry in manifest["entries"]:
            sites.append(
                XPSSiteResult(
                    index=entry["site_index"],
                    species=entry["species"],
                    level=level,
                    binding_energy_eV=_absorber_binding_energy(entry["dir"]),
                    multiplicity=entry["multiplicity"],
                    distance_to_defect=entry.get("distance_to_defect"),
                )
            )

    md = {
        "technique": "XPS",
        "xps_manifest_path": str(manifest_path),
        # Surfaced from the manifest so callers that want the per-site
        # distance table (shifts_vs_distance) can recover the defect
        # position the calculation was set up around, instead of relying on
        # the per-entry `distance_to_defect` values -- which are only
        # populated when generate_xps_calculation itself was given
        # defect_frac_coords, and are the manifest's, not recomputed here.
        "defect_frac_coords": manifest["provenance"].get("defect_frac_coords"),
        **gate.provenance(),
        **(metadata or {}),
    }
    return XPSResult(method=method, sites=sites, structure=structure, metadata=md)


# ---------------------------------------------------------------------------
# Referencing and defect analysis
# ---------------------------------------------------------------------------


def core_level_shifts(
    result: XPSResult,
    reference: "XPSResult | float",
    level: str,
    reference_radius: float | None = None,
    defect_frac_coords: Sequence[float] | None = None,
    alignment_shift: "float | Alignment" = 0.0,
) -> dict[int, float]:
    """Per-site core-level shifts for one ``level``: ``{site_index:
    shift_eV}`` (only sites of ``result`` reporting that level -- a dict,
    not a full-length array like ``nmr.nmr_shifts``, since an ``XPSResult``
    can hold several levels per site and not every site necessarily
    reports every level).

    Sign convention: ``shift = binding_energy_site - binding_energy_
    reference`` (surface-core-level-shift literature convention: positive
    = more tightly bound than the reference) -- **the opposite subtraction
    order to ``nmr.nmr_shifts``**'s ``delta = sigma_ref - sigma_iso`` (the
    NMR community's own delta convention); don't assume the sign matches
    when using both modules together.

    **Referenced per species.** A core-level shift only means anything
    between atoms of the *same* species at the *same* level -- Cd's 3d and
    Te's 3d sit ~165 eV apart in raw binding energy (frozen-core, different
    element) for reasons that have nothing to do with any defect, so a Cd
    site must never be referenced against a Te mean or vice versa. ``level``
    alone does not disambiguate this (VASP's ICORELEVEL=1 block prints
    every level for every atom, so e.g. ``level="3d"`` matches both Cd and
    Te sites at once) -- every reference mean below is therefore computed
    **within each species separately**, and a site is only ever compared
    to reference sites of its own species. It is the mean over *atoms*:
    each reported site weighted by its multiplicity, so a bulk set up on
    its inequivalent sites (4 of one and 8 of another, say) and the same
    bulk set up on every atom give one reference.

    Two referencing modes, exactly mirroring ``nmr.nmr_shifts`` (see its
    docstring for why internal referencing is preferred for defect work):

    (a) **Internal** -- ``reference`` is an ``XPSResult``:

        - if ``reference is result`` (the ``shifts_vs_distance`` default,
          ``reference=None`` -> ``result``) and ``reference_radius``/
          ``defect_frac_coords`` are given: self-referencing -- each
          site's reference mean is taken over ``result``'s own sites of
          the same species and ``level`` beyond that radius from the
          defect.
        - otherwise: each site's reference mean is taken over
          ``reference``'s sites of the same species and ``level`` (the
          whole of ``reference``, e.g. a separate bulk calculation --
          ``reference_radius``/``defect_frac_coords`` are ignored in this
          case, since self-referencing only makes sense against ``result``
          itself).
    (b) **Absolute** -- ``reference`` is a scalar binding energy (eV),
        applied to every matching site regardless of species (the caller
        is asserting this one number is the right reference for all of
        them -- typically only sensible when ``result`` holds a single
        species at ``level``).

    Parameters
    ----------
    alignment_shift
        Added to ``result``'s raw binding energies before referencing --
        **only** needed when ``result`` and ``reference`` come from
        *different supercells* (e.g. bulk vs defect), which are not on a
        common energy scale any more than two ``xas.py`` ICORELEVEL=2
        calculations are (same underlying cause, see the module
        docstring's part 4). Obtain it from ``xas.
        core_level_shift_from_outcar`` on a reference site far from the
        defect in each calculation being compared -- computed there, not
        here, and not needed at all when comparing sites *within* one
        calculation (``reference=result``, the default self-referencing
        case), which already share an energy zero.

        Also accepts a ``charge.Alignment``, which is what
        ``charge.potential_alignment_from_outcars`` (neutral cells) and
        ``charge.potential_alignment_from_entry`` (charged ones) return --
        its ``delta_v_eV`` is used. Same number either way; the object
        just carries its own provenance.
    """
    if hasattr(alignment_shift, "delta_v_eV"):
        alignment_shift = alignment_shift.delta_v_eV
    # Cross-supercell referencing with no alignment at all is the one
    # combination that silently returns plausible, wrong numbers: the two
    # calculations do not share an energy zero, so every shift carries
    # their potential offset. It is the *default* of this signature, and
    # the CLI never passed anything else, so it has to say so rather than
    # rely on the docstring being read.
    if (
        isinstance(reference, XPSResult)
        and reference is not result
        and alignment_shift == 0.0
    ):
        warnings.warn(
            "core_level_shifts: referencing against a separate XPSResult "
            "(a different supercell) with alignment_shift=0. Two supercells "
            "do not share an energy zero -- each calculation's eigenvalues "
            "sit on its own arbitrary electrostatic reference -- so every "
            "shift returned here carries that offset on top of the chemical "
            "shift being measured. Pass alignment_shift= (see this "
            "function's docstring, and xas.core_level_shift_from_outcar). "
            "Self-referencing within one calculation (reference=result) "
            "needs no alignment and does not warn.",
            stacklevel=2,
        )

    site_entries = [s for s in result.sites if s.level == level]
    if not site_entries:
        raise ValueError(f"No sites with level {level!r} in result")
    site_values = {s.index: s.binding_energy_eV + alignment_shift for s in site_entries}
    site_species = {s.index: s.species for s in site_entries}
    site_multiplicity = {s.index: s.multiplicity for s in site_entries}

    if isinstance(reference, XPSResult):
        if reference is result:
            if reference_radius is None:
                raise ValueError(
                    "self-referencing (reference is result) requires "
                    "reference_radius"
                )
            if defect_frac_coords is None or result.structure is None:
                raise ValueError(
                    "defect_frac_coords and result.structure are required "
                    "when reference_radius is given (self-referencing mode)"
                )
            near = set(sites_within(result.structure, defect_frac_coords, reference_radius))
            # A radius that reaches every site leaves no reference at any
            # level. That is the radius, not a dopant, so it is refused.
            if {s.index for s in result.sites} <= near:
                raise ValueError(
                    f"reference_radius = {reference_radius} A reaches every site in "
                    "the cell, so no site is far enough from the defect to serve as "
                    "the reference. Use a smaller radius."
                )
            ref_candidates = [
                (site_species[idx], v, site_multiplicity[idx]) for idx, v in site_values.items() if idx not in near
            ]
        else:
            ref_candidates = [
                (s.species, s.binding_energy_eV, s.multiplicity) for s in reference.sites if s.level == level
            ]

        # Over atoms, not reported sites (docstring): each site weighted by
        # its multiplicity.
        be_ref_by_species: dict[str | None, float] = {}
        for sp in {sp for sp, _, _ in ref_candidates}:
            values = [(v, m) for s, v, m in ref_candidates if s == sp]
            be_ref_by_species[sp] = float(np.average([v for v, _ in values], weights=[m for _, m in values]))

        # A species with no reference at this level is skipped, not refused:
        # a dopant has no counterpart in a bulk reference, and in a
        # self-referenced cell its only site is the defect itself. Its
        # shift is undefined; every other species' shift is unaffected.
        # That includes a level no reference site has at all (Nb's or Mo's
        # 3d, in a host with no 3d): the whole level is dropped this way.
        missing = sorted(
            {str(site_species[idx]) for idx in site_values if site_species[idx] not in be_ref_by_species}
        )
        if missing:
            warnings.warn(
                f"core_level_shifts: no reference sites with level {level!r} for "
                f"{', '.join(missing)}, so {'its' if len(missing) == 1 else 'their'} "
                "shifts are not reported. A dopant has no counterpart in a bulk "
                "reference (and, self-referenced, no site far from the defect); "
                "the other species are referenced as usual. The absolute binding "
                "energies are still in the parsed result.",
                stacklevel=2,
            )
        return {
            idx: v - be_ref_by_species[site_species[idx]]
            for idx, v in site_values.items()
            if site_species[idx] in be_ref_by_species
        }

    be_ref = float(reference)
    return {idx: v - be_ref for idx, v in site_values.items()}


def shifts_vs_distance(
    result: XPSResult,
    structure: Structure,
    defect_frac_coords: Sequence[float],
    level: str,
    reference: "XPSResult | float | None" = None,
    reference_radius: float = 6.0,
    alignment_shift: float = 0.0,
) -> list[dict]:
    """Per-site (distance-to-defect, core-level shift) table for one
    ``level`` -- the defect-XPS deliverable (see
    ``plotting.plot_core_level_shifts``), built on ``phonons.
    distance_table`` (the same geometry/assembly core ``nmr.shifts_vs_
    distance`` uses -- generalised, not copied, see ``phonons.py``).

    Parameters
    ----------
    result, structure, defect_frac_coords, level
        As ``core_level_shifts``/``geometry.distance_table``: ``result``
        must have been parsed against ``structure`` (or a structure with
        the same site ordering).
    reference, reference_radius, alignment_shift
        Forwarded to ``core_level_shifts``. Default: internal/self-
        referencing (``reference=None`` -> ``result`` itself), each
        species referenced against its own far-from-defect mean. Passing
        an explicit external ``reference`` (e.g. a separate bulk
        ``XPSResult``) uses that calculation's per-species means instead
        and makes ``reference_radius`` a no-op for this call -- see
        ``core_level_shifts``'s docstring.

    Returns
    -------
    List of dicts, sorted by distance:
    ``{"site_index", "species", "distance_ang", "shift_eV", "level"}`` --
    ``level`` is stamped onto every row (constant, equal to the ``level``
    argument) so that results from several calls (one per level of
    interest) can be concatenated into one table and faceted by
    (species, level) -- see ``plotting.plot_core_level_shifts``.
    """
    if reference is None:
        reference = result
    shifts = core_level_shifts(
        result, reference, level, reference_radius, defect_frac_coords, alignment_shift
    )
    indices = sorted(shifts)
    species_by_index = {s.index: s.species for s in result.sites if s.level == level}
    species = [species_by_index.get(i) for i in indices]
    values = [shifts[i] for i in indices]
    rows = distance_table(structure, defect_frac_coords, indices, species, values, value_key="shift_eV")
    for row in rows:
        row["level"] = level
    return rows


def xps_stick_spectrum(
    result: XPSResult,
    level: str | None = None,
    metadata: dict | None = None,
) -> Spectrum:
    """Raw-binding-energy stick "spectrum": one stick per (site, level)
    matching ``level`` (or every level, if ``level=None``), intensity =
    site multiplicity.

    Secondary view, kept for completeness -- ``shifts_vs_distance``/
    ``plotting.plot_core_level_shifts`` are the actual scientific
    deliverable (see the module docstring's part 1). This is **not** a
    simulated XPS spectrum: no photoionisation cross-sections, no
    inelastic background, no spin-orbit splitting -- see the module
    docstring's part 5 before broadening/plotting this and reading
    anything quantitative into peak heights or any instrumental-looking
    width.
    """
    sites = [s for s in result.sites if level is None or s.level == level]
    if not sites:
        raise ValueError(f"No sites with level {level!r}" if level else "No sites in result")

    positions = np.array([s.binding_energy_eV for s in sites])
    intensities = np.array([s.multiplicity for s in sites], dtype=float)
    md = {
        "technique": "XPS",
        "method": result.method,
        "level": level,
        **(metadata or {}),
    }
    return Spectrum(
        positions=positions, intensities=intensities, kind="xps", units="eV",
        is_stick=True,  # one stick per (site, level), not a curve
        metadata=md,
    )
