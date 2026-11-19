"""XAS via VASP's supercell core-hole (SCH) method (``ICORELEVEL=2``),
FEFF's real-space multiple scattering or GPAW's transition potential, on the same setup/parse contract as
``ir.py``/``nmr.py``.

Target systems: CdTe bulk and v_Cd, Te and Cd K-edges. **Written and tested
against VASP 6.6.0** -- see "What's confirmed vs not" below before trusting
this against 6.6.1 or later.

Three backends
------------
``generate_xas_calculation`` takes ``backend="vasp"`` (default),
``backend="feff"`` or ``backend="gpaw"``; parsing reads the manifest.
Everything *technique*-level is shared: which sites are inequivalent
(``inequivalent_absorber_sites``), distance truncation, one directory per
site, the manifest, multiplicity weighting, and the returned ``Spectrum``
(``kind="xas"``, ``units="eV"``, ``is_stick=False``) -- so nothing
downstream (``windows.py``/``report.py``/``plotting.py``) knows or cares
which code produced a spectrum. Engine input writers and output readers
live in ``backends/vasp.py``, ``backends/feff.py`` and ``backends/gpaw.py``;
``backends`` also declares supported techniques and physical limitations.

Which to use, stated as the physics rather than a preference:

- **VASP (``ICORELEVEL=2``)**: the same plane-wave, periodic,
  self-consistent framework as every other technique in this package, so
  the absorber sees exactly the charge density the rest of the package
  computed. Its cost is that a core hole in a periodic cell also exists
  in every image of that cell, so the supercell must be big enough for
  those images not to interact -- and its energy grid/window depends on
  ``NBANDS``/``CH_NEDOS``, which for a deep edge is its own hazard
  (``docs/xas-diagnosis.md``).
- **FEFF**: cuts a *finite cluster* around the absorber, so there are no
  periodic images of the core hole at all, and no POTCAR/NBANDS/k-mesh
  in the picture -- the convergence parameter becomes the cluster radius.
  The trade-off is the method itself: muffin-tin potentials and a
  multiple-scattering expansion rather than a full plane-wave SCF.
- **GPAW**: periodic K-edge transition-potential XAS, using its legacy
  finite-difference calculator and explicit empty bands. The initial
  scope is neutral, non-magnetic, closed-shell host systems. Writes Python
  scripts and reads their NumPy exports without importing GPAW locally.
  PAW datasets, convergence and DKS references are described in
  ``docs/gpaw.md``. Relative site thresholds are not chemical shifts.

Because these are genuinely different approximations to the same
observable, agreement between them is real evidence and disagreement is a
real warning -- which is the point of having both rather than picking one
(see ``docs/backends.md``).

**Energy alignment depends on the backend.** VASP's
SCH output is referenced to each calculation's own core level, so two
spectra are *not* comparable until explicitly aligned (see "Energy
alignment" below -- ``align_spectra``, and ``require_aligned``'s warning).
FEFF's ``xmu.dat`` is on an absolute, internally-calibrated energy scale,
so two FEFF runs of the same edge already share one: ``parse_xas_
calculation`` stamps FEFF spectra ``metadata["aligned"] = True``
(``alignment_method="feff_absolute"``) so ``require_aligned`` -- itself
unchanged -- stops warning about a comparison that is already meaningful.
The caveat that stamp does not claim to fix: FEFF's absolute edge position
has its own few-eV systematic error against *experiment*; it is
FEFF-vs-FEFF (bulk vs defect, same edge, same settings) that needs no
shift. See ``backends/feff.py``'s module docstring.
GPAW needs a DKS reference for each calculated site; without one, its
first transition is assigned zero and chemical shifts are absent.

For a defective supercell, the measured spectrum is a weighted sum over the
inequivalent absorbing sites -- near-defect sites carry the chemical
information, far sites converge to the pristine signal (a built-in sanity
check on supercell size, see ``shifts_vs_distance``-style convergence view
in ``plotting.plot_xas_vs_distance``).

Workflow (mirrors ir.py/nmr.py's generate_*_calculation/parse_*_calculation
split)
--------------------------------------------------------------------------
1. ``inequivalent_absorber_sites`` enumerates symmetry-distinct sites of the
   absorbing element (multiplicities = weights).
2. ``generate_xas_calculation`` builds, per site (or per truncation bucket,
   see below), a POSCAR/POTCAR with that atom split out as its own species
   block (``write_absorber_poscar``/``write_absorber_potcar`` -- the hard
   part, see there), an INCAR (``inputs.xas_sch_incar``), and
   ``xas_manifest.yaml``.
3. ``parse_xas_calculation`` reloads the manifest, parses each site's
   spectrum, and multiplicity-weights them into a total.
4. ``align_spectra`` puts spectra from different supercells/sites onto a
   common energy scale -- **mandatory** before any comparison, see below.

Distance truncation
--------------------
A defect supercell can have dozens of inequivalent absorber sites, most of
them far enough from the defect to be indistinguishable from bulk. When
``defect_frac_coords``/``max_radius`` are given to ``generate_xas_
calculation``, sites beyond ``max_radius`` (``geometry.sites_within``,
inverted) are **not** each given their own calculation: they share one
representative "far/bulk-like" calculation (the highest-multiplicity site
beyond the radius, on the reasoning that it best represents "typical bulk"
statistics; ties broken by site index for determinism). This is an
approximation, not a physical fact -- it assumes every site beyond
``max_radius`` really has converged to bulk-like, which is exactly the
assumption ``plotting.plot_xas_vs_distance`` lets you check by eye (nearer
truncated-out sites should sit close to the representative's spectrum if
the radius was large enough). Every site still gets a manifest entry
(``is_representative``/``shares_dir_with`` say which directory its spectrum
actually comes from); the truncation only reduces the number of expensive
ICORELEVEL=2 calculations, not the reported site list. Where the host's
absorbers are several inequivalent sites, the representative is one of
them, so a far site of another kind reads the wrong kind's spectrum: the
cell total is then only as good as that substitution, and
``sample.xas_excess`` refuses a summation radius that takes in any site
without its own calculation.

NELECT / excited-electron treatment
--------------------------------------
Exposed as ``method="xch"|"fch"`` throughout (``inputs.xas_sch_incar``,
``generate_xas_calculation``) -- a physical choice, not an implementation
detail: XCH keeps the excited electron in the lowest conduction band
(VASP's own default for ICORELEVEL=2, self-interaction error, delocalises
the orbital) vs FCH removes it entirely and restores neutrality via a
uniform background charge (avoids that self-interaction error, better
reported for localised conduction states, at the cost of the background-
charge approximation itself). See ``inputs.xas_sch_incar``'s docstring for
the full sourced trade-off and citations.

Energy alignment -- read this before comparing any two spectra
------------------------------------------------------------------
Spectra from different supercells (bulk vs defect) or even different sites
of the *same* supercell are **not** on a common energy scale: VASP's
ICORELEVEL=2 output is referenced to that calculation's own core level (see
"What's confirmed vs not"), which shifts with the local electrostatic
potential -- itself different at every site and every defect/charge state.
Comparing raw, unaligned positions is not a smaller version of the right
answer, it is a different (wrong) question: a spurious few-eV shift from
misalignment can dwarf or masquerade as the actual chemical shift being
looked for. ``align_spectra`` implements the minimum standard fix -- aligning
on the average electrostatic potential (Van de Walle & Neugebauer's classic
defect-formation-energy trick, ``core_level_shift_from_outcar`` /
``Outcar.read_avg_core_poten``) at a site far from the defect/absorber --
and documents two more rigorous alternatives below. Every ``Spectrum``
``align_spectra`` returns is stamped ``metadata["aligned"] = True`` plus
``metadata["alignment_method"]``; ``plotting.plot_xas_comparison``/
``plot_xas_vs_distance`` check for that stamp and ``warnings.warn`` loudly
(not silently plot) if it's missing on anything being compared.

Alternatives to the mean-electrostatic-potential method (not implemented
here, noted for when the simple version isn't good enough):
- **Core-level eigenvalue of a reference atom far from the defect**
  (``Outcar.read_core_state_eigen``, same idea as the potential-based
  method but using the actual KS core eigenvalue rather than the
  electrostatic potential -- less sensitive to how "far" the reference
  atom really needs to be, at the cost of needing that eigenvalue printed,
  which is a separate INCAR flag).
- **Absorption-edge-onset alignment**: shift so that a fitted onset energy
  (e.g. half-max of the leading edge, or a fitted step function) matches
  between spectra/experiment, rather than relying on any calculated
  reference level at all -- standard in the experimental XAS community,
  and the only option once comparing against measured data, but throws
  away information the calculation actually has (the mean-potential/
  core-eigenvalue methods use the *calculation's* known alignment, this
  one re-derives an alignment from the spectral shape itself, which is
  noisier and can be biased by exactly the chemical effects being studied).

What's confirmed vs not (VASP wiki, checked 2026 against 6.6.0; the VASP
6.6.1 changelog was not separately checked)
------------------------------------------------------------------------
Confirmed directly against the wiki ("Supercell core-hole calculations"
tutorial, ``ICORELEVEL``, ``CH_SIGMA``, ``CH_NEDOS``, ``CH_AMPLIFICATION``
pages -- see ``inputs.xas_sch_incar`` for the INCAR-level citations):
CLNT is a **1-based species-block index**, not an element symbol or atom
index (a bug in an earlier version of this module, fixed here); CH_LSPEC/
CH_SIGMA/CH_NEDOS are real tags with the defaults now used;
POSCAR/POTCAR-splitting workflow (``write_absorber_poscar``/
``write_absorber_potcar``); XCH (default: VASP adds CLZ to its *default*
NELECT; a charged cell, whose NELECT is written, gets ``ground + CLZ``) vs
FCH (``NELECT = ground``, the count "as it was used without ICORELEVEL=2",
uniform background) semantics -- an explicit NELECT replaces VASP's
automatic increase rather than being increased, see
``inputs.xas_sch_incar`` (earlier versions wrote ``neutral - CLZ`` for
FCH, one CLZ too few); the
dielectric-function OUTCAR block used by ``parse_xas_calculation``
("frequency dependent IMAGINARY DIELECTRIC FUNCTION (independent particle,
no local field effects)", parsed via ``dielectric.
read_frequency_dependent_dielectric_function`` -- itself a thin wrapper
around ``pymatgen.io.vasp.outputs.Outcar.read_freq_dielectric`` rather than
a hand-rolled parser, and shared with ``optical.py`` rather than
duplicated, since this is the *general* LOPTICS dielectric-function block
and the wiki's own tutorial confirms ICORELEVEL=2 writes exactly this
block to OUTCAR).

**Not confirmed / TODO(first real 6.6.0 output)**: the exact absorption
lineshape convention beyond "sum the imaginary dielectric tensor" (this
module isotropically averages the diagonal, ``(xx+yy+zz)/3`` -- a standard
powder/polycrystalline choice, but the wiki's "usually ... all six
components ... are summed up" phrasing was not pinned down precisely
enough to be certain that's the intended combination rather than e.g. a
trace without the 1/3, or excluding off-diagonal components for a
specific crystallographic direction); whether real VASP 6.6.0 output
matches the exact table formatting assumed here (see
``tests/test_xas.py``'s synthetic OUTCAR blocks, checked against pymatgen's
*parser* regex, not against a real OUTCAR); ``CH_AMPLIFICATION``'s
"correct" value, if any, for a given supercell (left at VASP's default of
1.0, see ``inputs.xas_sch_incar``). Add a real OUTCAR under ``tests/data/``
to pin all of the above once available, mirroring the vasprun.xml/OUTCAR
TODOs in ir.py/raman.py/nmr.py.

The same distinction for the **FEFF backend** (see ``backends/feff.py`` for the
detail). Confirmed: ``pymatgen.io.feff``'s input/output classes were read
directly (not recalled) while writing it; ``COREHOLE``'s accepted values
and ``SCF``'s field order were checked against FEFF10's own
``src/RDINP/rdinp.f90``, which hard-``stop``s on an invalid ``COREHOLE``
-- worth catching in Python, and ``normalise_corehole`` does; the full
generate -> ``xmu.dat`` -> ``Spectrum`` round trip is tested
(``tests/test_xas_feff.py``) against a synthetic ``xmu.dat`` in the
six-column format ``Xmu``'s own ``np.loadtxt`` reader expects.
**Not confirmed**: no real FEFF binary has been run through this yet, so
nothing here is pinned against real FEFF output (no ``xmu.dat`` fixture
under ``tests/data/``) -- the same TODO the VASP side has, and the first
thing to close once ``examples/feff_bluebear_submit.sh`` has been run for
real.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from ._convergence import require_scf_converged, scf_gate
from ._files import poscar_sha256
from ._manifest import read_manifest
from ._density_check import (
    ELECTRON_COUNT_TOL_E,
    MAGNETISATION_TOL_MU_B,
    refuse_unconverged_densities,
)
from .backends import available_backends, get_xas_backend
from .backends._base import XASCurve, XASOptions
# Compatibility imports: VASP I/O lives entirely in the backend.
from .backends.vasp import (
    _isotropic_imaginary_spectrum,
    absorber_split_permutation,
    core_level_shift_from_outcar,
    make_absorber_structure,
    remap_incar_for_absorber_split,
    write_absorber_poscar,
    write_absorber_potcar,
)
from .core import Spectrum
from .geometry import sites_within
from .vasp_electrons import (
    NBANDS_MULTIPLIER,
    NBANDS_WARN_MULTIPLIER,
    neutral_nelect,
    resolve_nbands,
    split_potcar_blocks,
)

if TYPE_CHECKING:
    from pymatgen.io.vasp.inputs import Kpoints

__all__ = [
    "inequivalent_absorber_sites",
    "make_absorber_structure",
    "write_absorber_poscar",
    "write_absorber_potcar",
    # Re-exported from vasp_electrons.py (generic VASP electron-counting,
    # not XAS-specific -- see that module's docstring for why it moved out
    # of here) for backwards compatibility with existing `xas.neutral_
    # nelect`/`xas.resolve_nbands`/etc. callers; optical.py/photoemission.py
    # import these from vasp_electrons.py directly now, not from here.
    "neutral_nelect",
    "NBANDS_MULTIPLIER",
    "NBANDS_WARN_MULTIPLIER",
    "resolve_nbands",
    "generate_xas_calculation",
    "parse_xas_calculation",
    "core_level_shift_from_outcar",
    "align_spectra",
    "require_aligned",
]

_MANIFEST_SCHEMA_VERSION = 1


def inequivalent_absorber_sites(
    structure: Structure,
    species: str,
    symprec: float = 0.01,
) -> list[tuple[int, int]]:
    """Return [(site_index, multiplicity), ...] for symmetry-inequivalent
    sites of ``species`` in ``structure``.

    For a defect supercell the symmetry is low, so expect many inequivalent
    sites; ``generate_xas_calculation``'s ``defect_frac_coords``/
    ``max_radius`` truncates the number of *calculations* (not the reported
    site list) by sharing one representative far-site calculation -- see
    the module docstring.
    """
    sga = SpacegroupAnalyzer(structure, symprec=symprec)
    symm = sga.get_symmetrized_structure()

    out: list[tuple[int, int]] = []
    for group in symm.equivalent_indices:
        idx = group[0]
        if structure[idx].specie.symbol == species:
            out.append((idx, len(group)))
    if not out:
        raise ValueError(f"No {species} sites found in structure")
    return out


def generate_xas_calculation(
    structure: Structure,
    potcar_path: str | Path | None,
    absorber_species: str,
    output_dir: str | Path,
    edge: str = "K",
    cl_z: float = 1.0,
    method: str = "xch",
    defect_frac_coords: Sequence[float] | None = None,
    max_radius: float | None = None,
    symprec: float = 0.01,
    nbands: int | None = None,
    incar_settings: dict | None = None,
    kpoints: Kpoints | None = None,
    backend: str = "vasp",
    cluster_radius: float | None = None,
    corehole: str = "FSR",
    exchange: Sequence[float] | None = None,
    scf_radius: float | None = None,
    feff_spectrum: str = "XANES",
    feff_tags: dict | None = None,
    write_manifest: bool = True,
    gpaw_settings: dict | None = None,
    gpaw_core_hole: float = 0.5,
    gpaw_fwhm: float = 0.5,
    gpaw_dks_energies: dict[int, float] | None = None,
    source_magnetism: tuple[str, str] | None = None,
    feff_site_scf: dict[int, str] | None = None,
) -> dict:
    """Write one calculation per inequivalent ``absorber_species`` site (or
    per truncation bucket, see the module docstring), plus
    ``xas_manifest.yaml``.

    Layout written under ``output_dir`` (``backend="vasp"``)::

        xas_manifest.yaml
        site-000/{POSCAR,POTCAR,INCAR,KPOINTS}
        site-004/...
        ...                       # one directory per site that actually
                                   # gets its own calculation

    and, for ``backend="feff"`` (same directory naming, so every caller/
    manifest convention carries over unchanged)::

        xas_manifest.yaml
        site-000/{feff.inp,HEADER,PARAMETERS,POTENTIALS,ATOMS}
        site-004/...

    Parameters
    ----------
    structure
        The relaxed (bulk or defect) supercell. For ``backend="feff"``
        this is the structure the cluster is *cut from* -- still the
        relaxed defect supercell, not a pristine cell (see ``backends/feff.py``).
    potcar_path
        ``backend="vasp"``: **required** -- a normal POTCAR (one block per
        element of ``structure``, *not* pre-split) to build each site's
        split-absorber POTCAR from (see ``write_absorber_potcar``), also
        used to estimate ``nbands`` (below) via ``neutral_nelect``.
        ``backend="feff"``: must be ``None`` -- FEFF builds its own
        muffin-tin potentials from atomic numbers and never reads a
        POTCAR. It stays a positional parameter (rather than moving after
        ``output_dir``) purely to keep the existing call signature
        working; a FEFF call therefore passes ``None`` explicitly, which
        is deliberately more visible than an ignored argument.
    absorber_species
        Element symbol to enumerate absorber sites for (e.g. ``"Te"``).
    edge
        Absorption edge. Both backends take it, but their notation is not
        identical: VASP cannot split spin-orbit sublevels (``inputs.
        xas_sch_incar`` takes combined labels like ``"L23"``/``"M45"``),
        while FEFF distinguishes ``"L2"``/``"L3"``. ``"K"`` means the same
        thing to both.
    cl_z, method
        ``backend="vasp"`` only -- forwarded to ``inputs.xas_sch_incar``,
        see there for what each means, especially ``method`` (a physical
        choice, not a detail). FEFF's equivalent knob is ``corehole``.
    defect_frac_coords, max_radius
        If both given, sites beyond ``max_radius`` of ``defect_frac_coords``
        share one representative calculation instead of one each -- see
        the module docstring for exactly what this approximates and why.
        ``structure`` must not be a defect-free bulk cell for this to mean
        anything (pass neither for a bulk reference calculation).
    symprec
        Forwarded to ``inequivalent_absorber_sites``.
    backend
        ``"vasp"`` (default), ``"feff"`` or ``"gpaw"``. Recorded in the manifest, so
        ``parse_xas_calculation`` needs no ``backend`` argument of its own
        -- it reads back whatever wrote the directory.
    cluster_radius, corehole, exchange, scf_radius, feff_spectrum, feff_tags
        ``backend="feff"`` only -- forwarded to ``backends.feff.write_feff_input``,
        see there for each (and for why ``corehole``/``scf_radius``'s
        accepted values were verified against FEFF's own source rather
        than a tutorial). ``cluster_radius`` defaults to 10.0 Angstrom
        (``MPXANESSet``'s own default) and is this backend's main
        convergence parameter.
    feff_site_scf
        ``backend="feff"`` only. ``{site_index: card}``: an SCF card of
        its own for each site named, the rest keeping the folder's. A
        card is FEFF's ``rfms1 [lfms1 nscmt ca nmix]`` as one string
        (``"4.5 0 100 0.1 20"``), or ``"linear"`` for the folder's card
        with 20 iterations of linear mixing before Broyden, which
        converged the sites that stopped on "bad counts"
        (``backends.feff.LINEAR_MIXING_SCF``). For the sites the parse
        refuses or cannot read, not for a whole folder: each entry of
        the manifest records the card its ``feff.inp`` carries as
        ``scf``. A site must be one that gets a calculation here.
    nbands
        ``backend="vasp"`` only. Number of bands. If omitted, computed via ``resolve_nbands`` as
        ``ceil(NBANDS_MULTIPLIER * NELECT / 2)`` -- **not** VASP's own
        ground-state default, which is *not* generous enough for an XAS
        spectrum: a real ICORELEVEL=2 run left at VASP's default NBANDS
        (346 for NELECT=577, i.e. only ~57 unoccupied bands) produced a
        spectrum that was 998/1000 zero, the other 2 points pure numerical
        noise (~1e-9) -- an absorption spectrum literally *is* the matrix
        element into empty conduction-band states, so too few of them
        means too little spectrum, exactly as for ``optical.py``'s LOPTICS
        (see ``vasp_electrons.NBANDS_MULTIPLIER``'s comment). If given explicitly, is
        checked against the doubled-occupied floor and a warning (not an
        error) fires if it looks too low.
    incar_settings, kpoints
        ``backend="vasp"`` only.
        Forwarded to ``inputs.xas_sch_incar``/written verbatim -- except
        ``NELECT``, which is read as the cell's **ground-state** count (a
        charged cell's neutral(POTCAR) - q, as the doped route supplies it)
        and turned into the core-hole count: ``ground + cl_z`` for XCH,
        ``ground`` for FCH (see ``inputs.xas_sch_incar``). Default
        Gamma-only KPOINTS, as ``ir.generate_ir_calculation``. **A single
        Gamma k-point limits the number of available transitions the same
        way an under-converged NBANDS does** -- unlike ``optical.
        generate_optical_calculation`` (which *requires* an explicit
        k-mesh), the Gamma-only default is kept here for backwards
        compatibility with every other ``generate_*_calculation`` in this
        package, but a warning fires whenever the k-mesh actually used
        (default or explicitly given) resolves to a single Gamma point --
        converge it (denser ``kpoints``) the same way NBANDS needs
        converging, don't just silence the warning.
    gpaw_settings, gpaw_core_hole, gpaw_fwhm, gpaw_dks_energies
        ``backend="gpaw"`` only (``potcar_path=None``). JSON-compatible
        calculator settings (e.g. ``{"h": 0.18, "nbands": -80,
        "kpts": [2, 2, 2]}``), removed 1s occupation (0.5 or 1.0), Gaussian
        FWHM in eV, and an optional mapping of every *calculated* site index
        to its DKS transition energy in eV. Far sites share their
        representative's reference. Defaults: PBE, fd, h=0.2 Angstrom,
        40 extra bands, Gamma, half core hole, FWHM=0.5 eV. Only neutral,
        non-magnetic closed-shell hosts and the K edge are supported.
        Each site gets ``gpaw_input.json``, ``generate_setup.py`` and
        ``run_gpaw.py``. See ``docs/gpaw.md`` for execution and convergence.
    source_magnetism
        ``backend="feff"`` only. ``(state, reason)`` for the calculation the
        structure came from, as ``from_doped.magnetic_state`` returns it
        (``from_doped.for_calculation`` and the CLI's doped route pass it).
        FEFF is run without spin here, so the manifest records
        ``spin_treatment: none`` beside this, and a ``"magnetic"`` source is
        warned about. Left out, ``magmom`` site properties on the structure
        decide, else the source is recorded as unknown
        (``backends/feff.py``, "Spin").

    Returns
    -------
    dict with keys ``manifest_path``, ``entries`` (the flat list also
    written to the manifest, one dict per *site* -- including truncated-out
    ones, which point at their representative's directory), ``backend``,
    and -- ``backend="vasp"`` only -- ``nbands`` (the value actually
    used).
    """
    engine = get_xas_backend(backend)
    options = XASOptions(
        potcar_path=potcar_path, cl_z=cl_z, method=method, nbands=nbands,
        incar_settings=incar_settings, kpoints=kpoints, cluster_radius=cluster_radius,
        corehole=corehole, exchange=exchange, scf_radius=scf_radius,
        feff_spectrum=feff_spectrum, feff_tags=feff_tags, feff_site_scf=feff_site_scf,
        gpaw_settings=gpaw_settings,
        gpaw_core_hole=gpaw_core_hole, gpaw_fwhm=gpaw_fwhm,
        gpaw_dks_energies=gpaw_dks_energies,
        source_magnetism=tuple(source_magnetism) if source_magnetism is not None else None,
    )
    sites = inequivalent_absorber_sites(structure, absorber_species, symprec=symprec)
    far_indices: set[int] = set()
    if defect_frac_coords is not None and max_radius is not None:
        near = set(sites_within(structure, defect_frac_coords, max_radius))
        far_indices = {int(idx) for idx, _ in sites if idx not in near}
    elif (defect_frac_coords is None) != (max_radius is None) and (
        engine.REQUIRE_PAIRED_REGION or max_radius is not None
    ):
        missing = "max_radius" if max_radius is None else "defect_frac_coords"
        raise ValueError(
            "defect_frac_coords and max_radius must be given together: "
            f"backend={backend!r} uses the pair to decide which absorbers get a "
            f"calculation of their own. Add {missing} (CLI: --"
            f"{missing.replace('_', '-')}), or give neither."
        )

    # Calculate the far site with the highest multiplicity (then lowest index).
    representative_idx = (
        max(far_indices, key=lambda i: (dict(sites)[i], -i)) if far_indices else None
    )
    calculated = {int(i) for i, _ in sites if i not in far_indices}
    if representative_idx is not None:
        calculated.add(representative_idx)
    prepared = engine.prepare_xas(structure, edge, options, calculated)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    width = max(3, len(str(len(sites) - 1)))
    written_dirs: dict[int, str] = {}
    site_info: dict[int, dict] = {}

    def write_site(idx: int) -> None:
        name = f"site-{idx:0{width}d}"
        directory = output_dir / name
        directory.mkdir(exist_ok=True)
        site_info[idx] = prepared.write_site(idx, directory)
        written_dirs[idx] = name

    # A far site may precede its representative in manifest order.
    if representative_idx is not None:
        write_site(representative_idx)

    entries = []
    for idx, mult in sites:
        idx, mult = int(idx), int(mult)
        source_idx = representative_idx if idx in far_indices else idx
        if source_idx not in written_dirs:
            write_site(source_idx)
        is_representative = source_idx == idx
        distance = None
        if defect_frac_coords is not None:
            distance, _ = structure.lattice.get_distance_and_image(
                np.asarray(defect_frac_coords, dtype=float), structure[idx].frac_coords,
            )
            distance = float(distance)
        details = site_info[source_idx]
        if not is_representative:
            details = {key: details[key] for key in prepared.shared_site_fields}
        entries.append({
            "site_index": idx, "species": absorber_species, "multiplicity": mult,
            "distance_to_defect": distance, "dir": written_dirs[source_idx],
            "is_representative": is_representative,
            "shares_dir_with": None if is_representative else source_idx,
            **details,
        })

    provenance = {
        "generated_by": "doped_spectra.xas.generate_xas_calculation",
        "backend": backend, "absorber_species": absorber_species, "edge": edge,
        "poscar_sha256": poscar_sha256(structure), "max_radius": max_radius,
        "defect_frac_coords": (
            [float(c) for c in defect_frac_coords] if defect_frac_coords is not None else None
        ),
        **prepared.provenance,
    }
    manifest = {"schema_version": _MANIFEST_SCHEMA_VERSION, "provenance": provenance, "entries": entries}
    manifest_path = output_dir / "xas_manifest.yaml" if write_manifest else None
    if write_manifest:
        import yaml
        from pymatgen.io.vasp.inputs import Poscar

        with open(manifest_path, "w") as f:
            yaml.safe_dump(manifest, f, sort_keys=False)
        # The cell itself, beside the manifest and as its poscar_sha256 was
        # taken: the site directories hold split-absorber cells (VASP) or
        # clusters (FEFF, GPAW), none of them the cell, and the sample sum
        # reads the host's absorber density, the defect's volume and its
        # sites from it (sample.xas_excess). Without it a FEFF setup could
        # not be summed at all.
        (output_dir / "POSCAR").write_text(str(Poscar(structure)))
    return {"manifest_path": manifest_path, "entries": entries, "backend": backend,
            **prepared.result_metadata}


def parse_xas_calculation(
    root: str | Path,
    outcar_name: str = "OUTCAR",
    metadata: dict | None = None,
    electron_count_tol_e: float = ELECTRON_COUNT_TOL_E,
    magnetisation_tol_mu_b: float = MAGNETISATION_TOL_MU_B,
    allow_unconverged: bool = False,
) -> dict:
    """Parse a completed ``generate_xas_calculation`` directory into a
    per-site ``Spectrum`` dict plus the multiplicity-weighted total.

    Which backend wrote the directory is read back from the manifest
    (``provenance.backend``, defaulting to ``"vasp"`` for a manifest
    written before that field existed), so there is deliberately no
    ``backend`` parameter here to get out of sync with the directory's
    actual contents.

    Parameters
    ----------
    root
        Directory containing ``xas_manifest.yaml``.
    electron_count_tol_e, magnetisation_tol_mu_b
        ``backend="vasp"`` only: how far a site's final density may drift
        from the NELECT its own OUTCAR header records, and how far the
        sites may disagree with each other about that count and about the
        magnetisation they converged to, before the directory is
        **refused** (see ``_density_check``, whose module docstring covers
        both checks and the defaults' own note explains why the two
        numbers differ). FEFF and GPAW directories have no OUTCAR to check
        and are unaffected.
    outcar_name
        ``backend="vasp"`` only: filename to look for inside each
        ``site-*`` directory. Ignored for FEFF directories, which are read
        via ``xmu.dat``/``feff.inp`` (see ``backends.feff.read_xmu_spectrum``),
        their SCF outcome from ``feff.log`` (``allow_unconverged``).
    metadata
        Merged into every returned ``Spectrum.metadata``.
    allow_unconverged
        Read a site whose SCF did not converge anyway, with a warning,
        recorded in every ``Spectrum.metadata["scf_convergence"]``. By
        default it is refused. ``backend="vasp"``: a run stopped at NELM
        short of EDIFF (``_convergence.py``), which the density check does
        not see while its density still integrates to NELECT.
        ``backend="feff"``: a site whose log says FEFF's SCF ran out of
        iterations, after which FEFF writes ``xmu.dat`` anyway
        (``backends.feff.feff_scf_check``). A FEFF site with no log is
        read and marked ``feff_scf="not_checked"``.

    Returns
    -------
    dict with keys ``sites`` (``{site_index: Spectrum}``, one per entry in
    the manifest -- truncated-out sites get a *copy* of their
    representative's ``Spectrum`` with their own ``site_index``/
    ``distance_to_defect`` in ``metadata``, not a separate parse) and
    ``total`` (the multiplicity-weighted sum ``Spectrum``, on the shared
    energy grid of the first site parsed).

    ``metadata["aligned"]`` on every returned ``Spectrum`` depends on the
    backend, and this is a real physical difference rather than
    bookkeeping (see the module docstring's "Three backends"):
    ``False`` for VASP (``ICORELEVEL=2`` energies are referenced to each
    calculation's own core level -- use ``align_spectra`` before comparing
    anything), ``True`` with ``alignment_method="feff_absolute"`` for
    FEFF (``xmu.dat`` is already on an absolute, internally-calibrated
    scale, so two FEFF runs of the same edge share one).
    GPAW reads ``xas.npz`` without importing GPAW, and is aligned only
    when every calculated site has a DKS reference supplied at setup.
    Its total uses the union of the site energy grids with zero extension.
    """
    root = Path(root)
    manifest_path = root / "xas_manifest.yaml"
    manifest = read_manifest(
        manifest_path, _MANIFEST_SCHEMA_VERSION,
        not_found_hint="run generate_xas_calculation first",
    )
    # Schema 1 predates backend selection: those manifests are always VASP.
    backend = manifest["provenance"].get("backend", "vasp")
    try:
        engine = get_xas_backend(backend)
    except ValueError as exc:
        raise ValueError(
            f"{manifest_path} records backend={backend!r}, which this version "
            f"of doped-spectra doesn't know how to parse (expected {available_backends('xas')})"
        ) from exc
    null_dirs = [e["site_index"] for e in manifest["entries"] if e.get("dir") is None]
    if null_dirs:
        raise ValueError(
            f"{manifest_path} has no directory recorded for site(s) "
            f"{null_dirs} -- it was written by a version of "
            "generate_xas_calculation that could record a null 'dir' for a "
            "truncated-out site ordered before its representative. The "
            "calculations themselves are fine; re-run generate_xas_calculation "
            "(same arguments) to rewrite the manifest, or set those entries' "
            "'dir' to the representative's directory by hand."
        )
    if not manifest["entries"]:
        raise ValueError(f"{manifest_path} contains no absorber sites")

    # Before any spectrum is read. VASP only: FEFF and GPAW directories
    # carry no OUTCAR, and neither engine solves a periodic SCF whose
    # electron count could drift in the first place.
    gate = scf_gate(allow_unconverged)
    if backend == "vasp":
        with gate:
            require_scf_converged(
                [root / name / outcar_name for name in dict.fromkeys(e["dir"] for e in manifest["entries"])],
                "core-hole runs",
            )
        refuse_unconverged_densities(
            root, manifest_path, manifest["entries"], outcar_name,
            electron_count_tol_e, magnetisation_tol_mu_b,
            consequence=("their site spectra are not on a common footing and "
                         "neither the weighted total nor any comparison "
                         "between them would mean anything"),
            rationale=(
                "A site-resolved spectrum is an excitation of one particular "
                "cell, and the multiplicity-weighted total averages sites on "
                "the assumption that they are the same cell with the absorber "
                "moved. A site that converged to a different electronic state "
                "contributes a different system's spectrum to that average, "
                "and its edge sits where it does for that reason rather than "
                "a chemical one -- which is exactly the shift this technique "
                "exists to measure."
            ),
            caller="parse_xas_calculation", command="spec xas parse",
        )

    # Under the gate: the FEFF backend checks every site's log here, before
    # any spectrum is read, and records the sites it lets through on it.
    with gate:
        parser = engine.xas_parser(root, manifest, outcar_name)
    is_defect_calculation = (
        manifest["provenance"].get("defect_frac_coords") is not None
        or manifest["provenance"].get("max_radius") is not None
    )
    common_metadata = {
        "technique": parser.kind.upper(), "backend": backend,
        "is_defect_calculation": is_defect_calculation,
        **gate.provenance(),
    }
    curves: dict[str, XASCurve] = {}
    site_spectra: dict[int, Spectrum] = {}
    for entry in manifest["entries"]:
        directory = entry["dir"]
        if directory not in curves:
            with gate:
                curves[directory] = parser.read_site(entry)
        curve = curves[directory]
        md = {
            **common_metadata,
            "site_index": entry["site_index"], "species": entry["species"],
            "multiplicity": entry["multiplicity"],
            "distance_to_defect": entry.get("distance_to_defect"),
            "is_representative": entry.get("is_representative", True),
            "shares_dir_with": entry.get("shares_dir_with"),
            **parser.metadata, **(metadata or {}), **curve.metadata,
        }
        site_spectra[entry["site_index"]] = Spectrum(
            positions=curve.positions.copy(), intensities=curve.intensities.copy(),
            kind=parser.kind, units=parser.units, is_stick=False, metadata=md,
        )

    indices = sorted(site_spectra)
    grid = site_spectra[indices[0]].positions
    if parser.grid == "union":
        grid = np.unique(np.concatenate([s.positions for s in site_spectra.values()]))
    interp_kwargs = {"left": 0.0, "right": 0.0} if parser.extrapolation == "zero" else {}
    total_intensity = np.zeros_like(grid)
    total_multiplicity = 0
    for idx in indices:
        spectrum = site_spectra[idx]
        weight = spectrum.metadata["multiplicity"]
        total_intensity += weight * np.interp(
            grid, spectrum.positions, spectrum.intensities, **interp_kwargs,
        )
        total_multiplicity += weight

    total = Spectrum(
        positions=grid.copy(), intensities=total_intensity / total_multiplicity,
        kind=parser.kind, units=parser.units, is_stick=False,
        metadata={
            **common_metadata,
            "absorber_species": manifest["provenance"]["absorber_species"],
            "edge": manifest["provenance"]["edge"], "n_sites": len(indices),
            "total_multiplicity": total_multiplicity,
            **parser.metadata, **(metadata or {}),
            **parser.total_metadata(manifest["entries"], curves),
        },
    )
    return {"sites": site_spectra, "total": total}


def align_spectra(
    spectra: dict[str, Spectrum],
    shifts: dict[str, float],
    method: str = "mean_electrostatic_potential",
    note: str | None = None,
) -> dict[str, Spectrum]:
    """Return a copy of ``spectra`` with each shifted by ``shifts[label]``
    (via ``Spectrum.shifted``) and stamped ``metadata["aligned"] = True`` /
    ``metadata["alignment_method"] = method`` -- the only way
    ``plotting.plot_xas_comparison``/``plot_xas_vs_distance`` will compare
    spectra without warning (see the module docstring for why raw,
    unaligned positions must never be compared silently).

    Parameters
    ----------
    spectra
        ``{label: Spectrum}`` to align, e.g. from several ``parse_xas_
        calculation`` calls (usually each entry's ``"total"``, or an
        individual site's ``Spectrum``).
    shifts
        ``{label: delta_eV}`` -- **not computed here**: the caller
        determines these (e.g. via ``core_level_shift_from_outcar`` on a
        reference site far from the defect/absorber in each calculation,
        subtracted from a chosen common baseline -- see the module
        docstring's mean-electrostatic-potential method and its
        alternatives). Every key of ``spectra`` must appear here; this
        function only *applies* the shift and records that it happened, it
        does not decide what the right shift is. ``charge.py`` is where
        that decision lives now: ``potential_alignment_from_outcars`` for
        a neutral cell, ``potential_alignment_from_entry`` for a charged
        one (the far-field route is not valid there -- see that module's
        docstring). Applying a second alignment to an already-aligned
        Spectrum raises: the two are the same quantity by different
        routes, not two corrections to add up.
    method
        Recorded in ``metadata["alignment_method"]`` -- free text
        describing what ``shifts`` came from, e.g.
        ``"mean_electrostatic_potential"`` (the default label; not
        validated against an enum, since ``core_level_shift_from_outcar``
        is a helper, not the only legitimate way to produce ``shifts``,
        see the module docstring's alternatives).
    note
        Optional extra free text (e.g. which reference site/atom was used)
        recorded in ``metadata["alignment_note"]``.
    """
    missing = sorted(set(spectra) - set(shifts))
    if missing:
        raise ValueError(f"No alignment shift given for: {missing}")

    # Two alignments are never additive: both are the same physical
    # quantity -- the offset between this supercell's electrostatic zero
    # and the bulk one -- computed two different ways, so applying both
    # doubles it. Made impossible rather than documented.
    for label, spectrum in spectra.items():
        existing = spectrum.metadata.get("alignment_shift_eV")
        if spectrum.metadata.get("aligned") and existing is not None:
            raise ValueError(
                f"{label} already carries an energy alignment of "
                f"{existing:+.4f} eV (alignment_method="
                f"{spectrum.metadata.get('alignment_method')!r}), and a "
                f"second one of {shifts[label]:+.4f} eV was requested. "
                "These are not additive: both are the same quantity, the "
                "offset between this supercell's electrostatic zero and "
                "the bulk one, arrived at two different ways. Applying "
                "both would double it. Start from the unaligned Spectrum "
                "and pass exactly one."
            )

    aligned = {}
    for label, spectrum in spectra.items():
        shifted = spectrum.shifted(shifts[label])
        shifted.metadata["aligned"] = True
        shifted.metadata["alignment_shift_eV"] = float(shifts[label])
        shifted.metadata["alignment_method"] = method
        if note is not None:
            shifted.metadata["alignment_note"] = note
        aligned[label] = shifted
    return aligned


def _unaligned_description(
    spectra: dict[str, Spectrum],
    labels: list[str],
    charges: dict[str, object] | None = None,
) -> str:
    """``'defect', 'site 2' (reads site 7's calculation)``.

    Two things the bare list of labels did not say.

    Which of them are not separate calculations at all: a truncated-out
    far site borrows its representative's output (see
    ``generate_xas_calculation``), so several labels here can be one
    directory, and sending the reader off to align each of them
    separately sends them after a calculation that was never written.

    Said per label rather than by merging the sharers into one entry:
    two spectra parsed from different directories can carry the same site
    index, and merging those would be a different wrong answer.
    """
    parts = []
    for label in labels:
        piece = repr(label)
        if charges is not None:
            piece += f" (net charge {charges[label]})"
        shares = spectra[label].metadata.get("shares_dir_with")
        if shares is not None:
            piece += f" (reads site {shares}'s calculation)"
        parts.append(piece)
    return ", ".join(parts)


def require_aligned(
    spectra: dict[str, Spectrum], caller: str, charged: bool | None = None
) -> None:
    """Shared guard for plotting.py's XAS comparison functions -- warns
    (does not raise) rather than silently plotting an unaligned overlay,
    see the module docstring. Public (not ``_require_aligned``): called
    from across a module boundary by ``plotting.py``, so it's part of this
    module's real API surface, not an internal helper reached into from
    outside.

    ``charged`` promotes the warning to a refusal. ``None`` (the default)
    reads it off each Spectrum's own ``metadata["cell_charge"]``, which
    ``parse_xas_calculation`` records when it can deduce it (see
    ``charge.charge_from_outcar``) -- so no caller has to thread a flag
    through for the guard to fire. On a charged supercell the artefact is
    of order a volt while the chemical signal being compared is of order
    0.1 eV: an unaligned comparison there is not a noisy result, it is a
    wrong one, so a warning that can be scrolled past is not enough.
    """
    unaligned = [label for label, s in spectra.items() if not s.metadata.get("aligned")]
    if not unaligned:
        return

    if charged is None:
        charged_labels = [
            label
            for label in unaligned
            if spectra[label].metadata.get("cell_charge")
        ]
    else:
        charged_labels = list(unaligned) if charged else []

    if charged_labels:
        charges = {
            label: spectra[label].metadata.get("cell_charge")
            for label in charged_labels
        }
        raise ValueError(
            f"{caller}: refusing to compare spectra from a charged "
            "supercell without a recorded potential alignment -- "
            f"{_unaligned_description(spectra, charged_labels, charges)}"
            ". The energy zero of a charged cell is "
            "displaced from the bulk one by of order a volt, while the "
            "chemical shifts being compared here are of order 0.1 eV, so "
            "this overlay would not be noisy, it would be wrong. Align "
            "first -- charge.potential_alignment_from_entry on a "
            "charge-corrected doped DefectEntry, or charge."
            "manual_alignment / the CLI's --alignment with a value you "
            "worked out yourself. If these cells are not actually "
            "charged, the recorded cell_charge is wrong; pass "
            "charged=False to override."
        )

    if unaligned:
        described = _unaligned_description(spectra, unaligned)
        # Only worth saying when some of them are fine: "3 of the 3 being
        # compared" tells the reader nothing they cannot already see.
        counted = (
            "" if len(unaligned) == len(spectra)
            else f" ({len(unaligned)} of the {len(spectra)} being compared)"
        )
        if any(spectra[label].metadata.get("backend") == "gpaw" for label in unaligned):
            warnings.warn(
                f"{caller}: comparing spectra without a recorded energy alignment -- "
                f"{described}{counted}. "
                "GPAW relative thresholds omit site-dependent chemical shifts, and GPAW "
                "weights its oscillator strengths by that relative energy, so these line "
                "shapes are not physical either; supply gpaw_dks_energies when generating "
                "the calculations, before comparing or averaging sites.",
                stacklevel=3,
            )
            return
        warnings.warn(
            f"{caller}: comparing spectra without a recorded energy "
            f"alignment -- {described}{counted}. ICORELEVEL=2 spectra from "
            "different supercells/sites are not on a common energy scale "
            "by default (see xas.py's module docstring); run xas."
            "align_spectra first, or this comparison is not meaningful.",
            stacklevel=3,
        )
