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
which code produced a spectrum. Only "write this absorber's input files"
and "read this directory's spectrum back" differ, and those live in
``_feff.py`` for the FEFF side (see there for the FEFF specifics,
including tag values verified against FEFF's own ``rdinp.f90``).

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
shift. See ``_feff.py``'s module docstring.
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
ICORELEVEL=2 calculations, not the reported site list.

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
``write_absorber_potcar``); XCH (default, automatic NELECT) vs FCH
(manual ``NELECT = neutral - CLZ``, uniform background) semantics; the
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

The same distinction for the **FEFF backend** (see ``_feff.py`` for the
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
from typing import Sequence

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Kpoints
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from ._feff import chi_source, normalise_corehole, read_chi_spectrum, read_xmu_spectrum, write_feff_input
from ._files import poscar_sha256
from ._gpaw import prepare_gpaw_settings, read_gpaw_spectrum, write_gpaw_input
from ._manifest import read_manifest
from .core import Spectrum
from .dielectric import isotropic_average, read_frequency_dependent_dielectric_function
from .geometry import sites_within
from .inputs import xas_sch_incar
from .vasp_binary import is_single_gamma_kpoint, vasp_binary_for
from .vasp_electrons import (
    NBANDS_MULTIPLIER,
    NBANDS_WARN_MULTIPLIER,
    neutral_nelect,
    resolve_nbands,
    split_potcar_blocks,
)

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


def make_absorber_structure(
    structure: Structure, site_index: int
) -> tuple[Structure, int]:
    """Reorder ``structure`` so the absorbing atom at ``site_index`` becomes
    the *last* site -- the ordering ``write_absorber_poscar``/
    ``write_absorber_potcar`` need to isolate it into its own species block.

    Returns the reordered structure and the new index of the absorber
    (always ``len(structure) - 1``).

    NOTE: this alone does *not* produce a usable POSCAR -- pymatgen's own
    ``Poscar`` writer re-merges same-element sites into one block
    regardless of their order. Use ``write_absorber_poscar`` (which calls
    this internally) to actually write the split-block file.
    """
    if not 0 <= site_index < len(structure):
        raise IndexError(f"site_index {site_index} out of range")

    sites = [s for i, s in enumerate(structure) if i != site_index]
    sites.append(structure[site_index])
    reordered = Structure.from_sites(sites)
    return reordered, len(reordered) - 1


# ---------------------------------------------------------------------------
# The hard part: POSCAR/POTCAR with the absorber as an isolated species block
# ---------------------------------------------------------------------------


def _species_blocks(
    structure: Structure, absorber_index: int
) -> list[tuple[str, list[int]]]:
    """Group site indices into contiguous per-species blocks (first-
    appearance order), with the absorber's own species split into two
    blocks: its regular sites first, then the lone absorber site last --
    i.e. for CdTe with the Te at ``absorber_index``: ``[("Cd", [...4
    indices]), ("Te", [...3 regular indices]), ("Te", [absorber_index])]``.

    Order within "regular sites then absorber" (rather than the VASP
    tutorial's own example, which happens to put the absorber block
    first) is an arbitrary but harmless choice -- VASP only requires the
    POTCAR block order to match the POSCAR species-line order, not any
    particular position for the absorber's block; ``write_absorber_poscar``
    reports back exactly where it put it (``clnt``) so nothing downstream
    has to assume.
    """
    order: list[str] = []
    groups: dict[str, list[int]] = {}
    for i, site in enumerate(structure):
        sym = site.specie.symbol
        if sym not in groups:
            groups[sym] = []
            order.append(sym)
        groups[sym].append(i)

    absorber_symbol = structure[absorber_index].specie.symbol
    blocks: list[tuple[str, list[int]]] = []
    for sym in order:
        indices = groups[sym]
        if sym == absorber_symbol:
            regular = [i for i in indices if i != absorber_index]
            if regular:
                blocks.append((sym, regular))
            blocks.append((sym, [absorber_index]))
        else:
            blocks.append((sym, indices))
    return blocks


def write_absorber_poscar(
    structure: Structure,
    absorber_index: int,
    path: str | Path,
    comment: str | None = None,
) -> dict:
    """Write a POSCAR where the atom at ``absorber_index`` is split out as
    its own trailing species block (e.g. ``Cd4 Te3 Te1``, not pymatgen's
    usual merged ``Cd4 Te4``) -- **the** point this whole workflow hinges
    on, since a plain ``pymatgen.io.vasp.inputs.Poscar`` write always
    re-merges same-element sites regardless of their order in the
    ``Structure`` (see ``make_absorber_structure``'s docstring).

    Written directly as text (fixed Direct/fractional format, matching
    ``Poscar``'s own default) rather than coaxed out of ``Poscar`` via a
    species-relabelling trick, so this doesn't depend on the exact
    (undocumented, version-liable-to-change) internals of how ``Poscar``
    decides what counts as "the same species" for grouping.

    Returns
    -------
    dict with keys ``blocks`` (the ``[(symbol, natoms), ...]`` list, in
    file order -- what ``write_absorber_potcar`` needs) and ``clnt`` (the
    1-based index of the absorber's own block in that list -- what
    ``inputs.xas_sch_incar``'s ``clnt`` needs).
    """
    if not 0 <= absorber_index < len(structure):
        raise IndexError(f"absorber_index {absorber_index} out of range")

    blocks = _species_blocks(structure, absorber_index)
    order: list[int] = [i for _, indices in blocks for i in indices]

    lattice = structure.lattice.matrix
    symbols_line = " ".join(sym for sym, _ in blocks)
    counts_line = " ".join(str(len(indices)) for _, indices in blocks)

    lines = [
        comment if comment is not None else f"{structure.composition.reduced_formula} (absorber split)",
        "1.0",
    ]
    for row in lattice:
        lines.append("  " + "  ".join(f"{c:.16f}" for c in row))
    lines.append(symbols_line)
    lines.append(counts_line)
    lines.append("Direct")
    for i in order:
        frac = structure[i].frac_coords
        lines.append("  " + "  ".join(f"{c:.16f}" for c in frac) + f"  {structure[i].specie.symbol}")

    Path(path).write_text("\n".join(lines) + "\n")

    absorber_block_pos = next(
        n for n, (_, indices) in enumerate(blocks, start=1) if indices == [absorber_index]
    )
    return {
        "blocks": [(sym, len(indices)) for sym, indices in blocks],
        "clnt": absorber_block_pos,
        "site_order": order,
    }


# INCAR tags whose value is one entry per *species*, in POTCAR order --
# so splitting the absorber into its own block makes them one entry
# short. Length alone cannot always tell these apart from per-atom tags
# (a cell with one atom per species has NTYP == NIONS), so the known ones
# are named.
_PER_SPECIES_INCAR_TAGS = ("LDAUL", "LDAUU", "LDAUJ", "ROPT")
# ...and one entry per *atom*, in POSCAR order, so the split's reordering
# sends them to the wrong atoms. MAGMOM may also be 3*NIONS (noncollinear).
_PER_ATOM_INCAR_TAGS = ("MAGMOM", "M_CONSTR")


def absorber_split_permutation(
    n_sites: int, absorber_index: int, site_order: Sequence[int]
) -> list[int]:
    """File position -> index in the *original* structure.

    Composes the two reorderings the split performs:
    ``make_absorber_structure`` moves the absorber to the end, and
    ``write_absorber_poscar`` then groups by species block
    (``site_order``, in that reordered structure's index space). Anything
    written per atom for the original cell has to travel through both.
    """
    original_of_reordered = [i for i in range(n_sites) if i != absorber_index]
    original_of_reordered.append(absorber_index)
    return [original_of_reordered[r] for r in site_order]


def remap_incar_for_absorber_split(
    settings: dict,
    structure: Structure,
    absorber_index: int,
    blocks: list[tuple[str, int]],
    site_order: Sequence[int],
) -> dict:
    """Rewrite per-species and per-atom INCAR settings for the split cell.

    The absorber becomes its own species block, so the written POSCAR has
    ``NTYP + 1`` species and its atoms in a different order than the cell
    the caller's settings were written for. Left alone, ``LDAUU`` is one
    value short -- the absorber's own block silently gets no Hubbard U,
    which is the very atom the calculation is about -- and ``MAGMOM``
    points at the wrong atoms in every directory.

    Per-species tags have the absorbed species' entry duplicated (both
    blocks are the same element, so they take the same value); per-atom
    tags are permuted. Anything list-valued that is neither, or whose
    kind cannot be told from its length, **raises naming the tag**: this
    package would rather stop than write an INCAR whose numbers refer to
    a cell that no longer exists.
    """
    from pymatgen.io.vasp.inputs import Incar, Poscar

    if not settings:
        return dict(settings or {})

    original_symbols = Poscar(structure).site_symbols
    new_symbols = [symbol for symbol, _ in blocks]
    n_sites = len(structure)
    permutation = absorber_split_permutation(n_sites, absorber_index, site_order)

    by_symbol: dict[str, int] = {}
    for position, symbol in enumerate(original_symbols):
        if symbol in by_symbol:
            raise ValueError(
                f"The input structure lists {symbol} as more than one "
                "species block, so a per-species INCAR setting cannot be "
                "matched to it unambiguously. Merge the blocks, or pass "
                "the affected tags already expanded for the split cell."
            )
        by_symbol[symbol] = position

    def _per_species(tag: str, values: list) -> list:
        if len(values) != len(original_symbols):
            raise ValueError(
                f"{tag} has {len(values)} values but the input structure "
                f"has {len(original_symbols)} species "
                f"({', '.join(original_symbols)}). Splitting the absorber "
                "into its own block needs a per-species tag to have "
                "exactly one value per input species, so this one cannot "
                "be rewritten for the split cell."
            )
        return [values[by_symbol[symbol]] for symbol in new_symbols]

    def _per_atom(tag: str, values: list) -> list:
        if len(values) == n_sites:
            return [values[i] for i in permutation]
        if len(values) == 3 * n_sites:
            triples = [values[3 * i : 3 * i + 3] for i in range(n_sites)]
            return [v for i in permutation for v in triples[i]]
        raise ValueError(
            f"{tag} has {len(values)} values, which is neither one per "
            f"atom ({n_sites}) nor three per atom ({3 * n_sites}) for this "
            "structure, so it cannot be reordered for the split cell."
        )

    remapped: dict = {}
    for tag, value in settings.items():
        expanded = Incar.proc_val(tag, value) if isinstance(value, str) else value
        if not isinstance(expanded, (list, tuple)):
            remapped[tag] = value  # scalar: the split does not touch it
            continue
        expanded = list(expanded)

        if tag in _PER_SPECIES_INCAR_TAGS:
            remapped[tag] = _per_species(tag, expanded)
        elif tag in _PER_ATOM_INCAR_TAGS:
            remapped[tag] = _per_atom(tag, expanded)
        elif len(expanded) == len(original_symbols) and len(expanded) == n_sites:
            raise ValueError(
                f"{tag} has {len(expanded)} values, and this structure has "
                f"{n_sites} atoms in {len(original_symbols)} species -- the "
                "same number, so there is no way to tell whether it is a "
                "per-species or a per-atom setting. Splitting the absorber "
                "changes both, in different ways. Set it as a scalar, or "
                "pass it already expanded for the split cell."
            )
        elif len(expanded) == len(original_symbols):
            remapped[tag] = _per_species(tag, expanded)
        elif len(expanded) in (n_sites, 3 * n_sites):
            remapped[tag] = _per_atom(tag, expanded)
        else:
            raise ValueError(
                f"{tag} is a list of {len(expanded)} values, which matches "
                f"neither this structure's {len(original_symbols)} species "
                f"nor its {n_sites} atoms. Splitting the absorber into its "
                "own species block changes both counts, and this package "
                "will not write a tag it cannot rewrite correctly -- it "
                "would refer to a cell that no longer exists. Set it as a "
                "scalar, or pass it already expanded for the split cell."
            )
    return remapped


def write_absorber_potcar(
    potcar_path: str | Path,
    blocks: list[tuple[str, int]],
    out_path: str | Path,
) -> None:
    """Write the POTCAR matching a ``write_absorber_poscar``-written
    POSCAR: for each ``(symbol, natoms)`` in ``blocks`` (its ``blocks``
    return value, in file order), emit that element's block from
    ``potcar_path`` -- concatenated *twice* in a row for the element that
    got split (absorber + regular), exactly reproducing what the VASP
    tutorial's own ``cat POTCAR_Mg POTCAR_Mg POTCAR_O`` (Mg listed twice)
    does by hand.

    ``potcar_path`` is a normal, single POTCAR with one block per element
    of the *original* (unsplit) structure -- never regenerated from a
    pseudopotential library, only re-sliced; see
    ``vasp_electrons.split_potcar_blocks``.
    """
    source_blocks = split_potcar_blocks(Path(potcar_path).read_text())
    text_by_element: dict[str, str] = {}
    for element, text in source_blocks:
        text_by_element.setdefault(element, text)

    missing = sorted({sym for sym, _ in blocks} - set(text_by_element))
    if missing:
        raise ValueError(f"{potcar_path} has no POTCAR block for: {missing}")

    out_text = "".join(text_by_element[sym] for sym, _ in blocks)
    Path(out_path).write_text(out_text)


# ---------------------------------------------------------------------------
# Setup: relaxed (bulk/defect) supercell -> per-site SCH inputs + manifest
# ---------------------------------------------------------------------------



def _reject_cross_backend_args(backend: str, offending: dict) -> None:
    """Raise if any parameter that only means something for the *other*
    backend was actually given -- fail loudly rather than silently ignore
    it, the same contract ``inputs.xas_sch_incar`` already applies to
    ``nelect`` with ``method="xch"``. ``offending`` maps parameter name ->
    whether it was given."""
    given = sorted(name for name, was_given in offending.items() if was_given)
    if given:
        if all(name.startswith("gpaw_") for name in given):
            other = "gpaw"
        elif backend == "gpaw":
            other = "vasp/feff"
        else:
            other = "feff" if backend == "vasp" else "vasp"
        raise ValueError(
            f"backend={backend!r} does not use {', '.join(given)} "
            f"(those are backend={other!r} parameters) -- drop them rather "
            "than relying on them being ignored, since a silently unused "
            "physical setting is exactly the kind of thing that makes a "
            "spectrum wrong in a way nothing warns about"
        )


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
        relaxed defect supercell, not a pristine cell (see ``_feff.py``).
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
        ``backend="feff"`` only -- forwarded to ``_feff.write_feff_input``,
        see there for each (and for why ``corehole``/``scf_radius``'s
        accepted values were verified against FEFF's own source rather
        than a tutorial). ``cluster_radius`` defaults to 10.0 Angstrom
        (``MPXANESSet``'s own default) and is this backend's main
        convergence parameter.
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
        Forwarded to ``inputs.xas_sch_incar``/written verbatim -- default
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

    Returns
    -------
    dict with keys ``manifest_path``, ``entries`` (the flat list also
    written to the manifest, one dict per *site* -- including truncated-out
    ones, which point at their representative's directory), ``backend``,
    and -- ``backend="vasp"`` only -- ``nbands`` (the value actually
    used).
    """
    if backend not in ("vasp", "feff", "gpaw"):
        raise ValueError(f"backend must be 'vasp', 'feff' or 'gpaw', got {backend!r}")

    if backend != "gpaw":
        _reject_cross_backend_args(backend, {
            "gpaw_settings": gpaw_settings is not None,
            "gpaw_core_hole": gpaw_core_hole != 0.5,
            "gpaw_fwhm": gpaw_fwhm != 0.5,
            "gpaw_dks_energies": gpaw_dks_energies is not None,
        })

    if backend == "vasp":
        if potcar_path is None:
            raise ValueError(
                "backend='vasp' requires potcar_path (needed to split the "
                "absorber into its own POTCAR block and to estimate NBANDS)"
            )
        _reject_cross_backend_args(
            backend,
            {
                "cluster_radius": cluster_radius is not None,
                "corehole": corehole != "FSR",
                "exchange": exchange is not None,
                "scf_radius": scf_radius is not None,
                "feff_spectrum": feff_spectrum != "XANES",
                "feff_tags": feff_tags is not None,
            },
        )
    elif backend == "feff":
        if potcar_path is not None:
            raise ValueError(
                "backend='feff' does not take a potcar_path: FEFF builds its "
                "own muffin-tin potentials from atomic numbers and never "
                "reads a POTCAR -- pass None explicitly"
            )
        _reject_cross_backend_args(
            backend,
            {
                "cl_z": cl_z != 1.0,
                "method": method != "xch",
                "nbands": nbands is not None,
                "incar_settings": incar_settings is not None,
                "kpoints": kpoints is not None,
            },
        )
        # MPXANESSet/MPEXAFSSet's own default, resolved here (not left to
        # _feff.write_feff_input's own default) so the value actually used
        # is what lands in the manifest's provenance.
        cluster_radius = 10.0 if cluster_radius is None else float(cluster_radius)
    else:
        _reject_cross_backend_args(backend, {
            "potcar_path": potcar_path is not None,
            "cl_z": cl_z != 1.0, "method": method != "xch",
            "nbands": nbands is not None, "incar_settings": incar_settings is not None,
            "kpoints": kpoints is not None, "cluster_radius": cluster_radius is not None,
            "corehole": corehole != "FSR", "exchange": exchange is not None,
            "scf_radius": scf_radius is not None, "feff_spectrum": feff_spectrum != "XANES",
            "feff_tags": feff_tags is not None,
        })
        gpaw_settings = prepare_gpaw_settings(
            structure, edge, gpaw_settings, gpaw_core_hole, gpaw_fwhm,
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sites = inequivalent_absorber_sites(structure, absorber_species, symprec=symprec)

    far_indices: set[int] | None = None
    if defect_frac_coords is not None and max_radius is not None:
        near = set(sites_within(structure, defect_frac_coords, max_radius))
        far_indices = {idx for idx, _ in sites if idx not in near}
    elif (defect_frac_coords is None) != (max_radius is None) and not (
        backend == "gpaw" and max_radius is None
    ):
        raise ValueError("defect_frac_coords and max_radius must be given together")

    representative_idx: int | None = None
    if far_indices:
        # Highest multiplicity among the far sites "best represents typical
        # bulk statistics" (module docstring); ties broken by site index.
        representative_idx = max(far_indices, key=lambda i: (dict(sites)[i], -i))

    dks_energies = {}
    if backend == "gpaw" and gpaw_dks_energies is not None:
        calculated = {int(i) for i, _ in sites if i not in (far_indices or set())}
        if representative_idx is not None:
            calculated.add(int(representative_idx))
        if set(gpaw_dks_energies) != calculated:
            raise ValueError(
                "gpaw_dks_energies must map every calculated site index (including the "
                f"far-site representative) to its DKS transition energy; expected {sorted(calculated)}"
            )
        dks_energies = {i: float(e) for i, e in gpaw_dks_energies.items()}
        if any(not np.isfinite(e) or e <= 0 for e in dks_energies.values()):
            raise ValueError("GPAW DKS transition energies must be finite and positive (eV)")

    def _distance(idx: int) -> float | None:
        if defect_frac_coords is None:
            return None
        d, _ = structure.lattice.get_distance_and_image(
            np.asarray(defect_frac_coords, dtype=float), structure[idx].frac_coords
        )
        return float(d)

    nelect = None
    recommended_nbands_val = None
    kpts = None
    vasp_binary = None
    if backend == "vasp":
        if method == "fch":
            nelect = neutral_nelect(structure, potcar_path)

        nbands, recommended_nbands_val = resolve_nbands(
            structure, potcar_path, nbands,
            technique="an ICORELEVEL=2 XAS/XPS-final-state calculation",
        )

        kpts = kpoints if kpoints is not None else Kpoints.gamma_automatic((1, 1, 1))
        if is_single_gamma_kpoint(kpts):
            warnings.warn(
                "generate_xas_calculation: kpoints is a single Gamma point "
                f"({kpts.kpts[0]}) -- as with NBANDS (see the nbands parameter), "
                "the Brillouin-zone sampling directly limits how many "
                "transitions are available to build the spectrum from. This is "
                "the (backwards-compatible) default, not a requirement -- "
                "converge against a denser k-mesh, especially if the spectrum "
                "looks suspiciously sparse/near-zero the way NBANDS-starved "
                "spectra do (see the nbands parameter's docstring).",
                stacklevel=2,
            )
        vasp_binary = vasp_binary_for(kpts)

    width = max(3, len(str(len(sites) - 1)))

    entries = []
    written_dirs: dict[int, str] = {}  # site_index actually calculated -> dir name
    site_info: dict[int, dict] = {}  # site_index -> per-site backend detail

    def _write_site(idx: int) -> str:
        d_name = f"site-{idx:0{width}d}"
        d = output_dir / d_name
        d.mkdir(exist_ok=True)
        if backend == "gpaw":
            site_info[idx] = write_gpaw_input(
                structure, idx, d, settings=gpaw_settings,
                core_hole=gpaw_core_hole, fwhm=gpaw_fwhm,
                dks_energy=dks_energies.get(idx),
            )
            return d_name
        if backend == "feff":
            # No POSCAR/POTCAR splitting: pymatgen isolates the absorber
            # itself when it cuts the cluster, so `idx` goes in as a plain
            # site index (see _feff.write_feff_input's docstring).
            site_info[idx] = write_feff_input(
                structure, idx, d,
                edge=edge, cluster_radius=cluster_radius, corehole=corehole,
                exchange=exchange, scf_radius=scf_radius, spectrum=feff_spectrum,
                user_tags=feff_tags,
            )
            return d_name
        reordered, absorber_idx = make_absorber_structure(structure, idx)
        info = write_absorber_poscar(reordered, absorber_idx, d / "POSCAR")
        write_absorber_potcar(potcar_path, info["blocks"], d / "POTCAR")
        # The POSCAR just written has NTYP+1 species and its atoms in a
        # different order, so any per-species or per-atom setting the
        # caller gave for the *input* cell no longer describes it. See
        # remap_incar_for_absorber_split -- and note it raises rather than
        # writing a tag it cannot rewrite.
        incar = xas_sch_incar(
            clnt=info["clnt"], edge=edge, cl_z=cl_z, method=method, nelect=nelect,
            nbands=nbands,
            user_incar_settings=remap_incar_for_absorber_split(
                incar_settings, structure, idx, info["blocks"], info["site_order"]
            ),
        )
        incar.write_file(d / "INCAR")
        kpts.write_file(d / "KPOINTS")
        return d_name

    def _entry(idx: int, mult: int, dir_name: str | None, is_representative: bool) -> dict:
        entry = {
            "site_index": idx,
            "species": absorber_species,
            "multiplicity": mult,
            "distance_to_defect": _distance(idx),
            "dir": dir_name,
            "is_representative": is_representative,
            "shares_dir_with": None if is_representative else representative_idx,
        }
        if backend == "feff" and idx in site_info:
            # Per-site, not provenance: the same cluster_radius pulls in a
            # different number of atoms at different sites (a site next to
            # a vacancy has one fewer neighbour), and that count is what's
            # worth watching when sweeping the radius.
            entry["n_cluster_atoms"] = int(site_info[idx]["n_cluster_atoms"])
        if backend == "gpaw":
            entry.update(site_info[idx if is_representative else representative_idx])
        return entry

    # Written *before* the loop, not when the loop happens to reach it:
    # every truncated-out site's entry points at the representative's
    # directory, so that directory has to be known by the time the first
    # such entry is built. Writing it inside the loop meant any far site
    # ordered before the representative recorded `dir: null` (the
    # representative is the highest-*multiplicity* far site, which is not
    # necessarily the lowest-indexed one), and parse_xas_calculation then
    # died on `root / None` with "unsupported operand type(s) for /:
    # 'PosixPath' and 'NoneType'". Reproduced on a v_Cd 2x2x2 CdTe cell
    # with the vacancy at site 3 and max_radius=3.0: far sites [31, 32,
    # 34] with multiplicities 4/12/12, representative 32, so site 31's
    # entry was built first and got nothing to point at.
    if representative_idx is not None:
        written_dirs[representative_idx] = _write_site(representative_idx)

    for idx, mult in sites:
        idx, mult = int(idx), int(mult)  # defend the yaml.safe_dump below against numpy scalars
        if far_indices is not None and idx in far_indices:
            entries.append(
                _entry(
                    idx, mult, written_dirs[representative_idx],
                    is_representative=idx == representative_idx,
                )
            )
        else:
            written_dirs[idx] = _write_site(idx)
            entries.append(_entry(idx, mult, written_dirs[idx], is_representative=True))

    provenance = {
        "generated_by": "doped_spectra.xas.generate_xas_calculation",
        # Additive field, deliberately *without* a schema_version bump: a
        # reader that predates it treats a manifest as VASP-backed, which
        # is exactly right (FEFF support didn't exist when any
        # backend-less manifest was written), and bumping would make
        # read_manifest's strict equality check reject every existing
        # directory -- including this repo's own real
        # tests/data/CdTe_bulk_XAS_manifest.yaml fixture -- for a purely
        # additive change. parse_xas_calculation reads it back with
        # .get("backend", "vasp") for the same reason.
        "backend": backend,
        "absorber_species": absorber_species,
        "edge": edge,
        "poscar_sha256": poscar_sha256(structure),
        "max_radius": max_radius,
        "defect_frac_coords": (
            [float(c) for c in defect_frac_coords] if defect_frac_coords is not None else None
        ),
    }
    if backend == "vasp":
        provenance.update(
            {
                "cl_z": cl_z,
                "method": method,
                "nelect_neutral": nelect,
                "nbands": nbands,
                "nbands_recommended": recommended_nbands_val,
                "vasp_binary": vasp_binary,
            }
        )
    elif backend == "gpaw":
        provenance.update({"gpaw_settings": gpaw_settings, "gpaw_core_hole": gpaw_core_hole,
                           "gpaw_fwhm_eV": gpaw_fwhm})
    else:
        # Only what FEFF actually used -- VASP-only keys are omitted
        # rather than written as nulls, so a FEFF manifest can't be
        # misread as "a VASP run that happened to have no NBANDS".
        provenance.update(
            {
                "cluster_radius": float(cluster_radius),
                "corehole": normalise_corehole(corehole),
                "scf_radius": float(scf_radius) if scf_radius is not None else None,
                "exchange": list(exchange) if exchange is not None else None,
                "feff_spectrum": str(feff_spectrum).strip().upper(),
                "feff_tags": dict(feff_tags) if feff_tags else None,
            }
        )

    manifest = {
        "schema_version": _MANIFEST_SCHEMA_VERSION,
        "provenance": provenance,
        "entries": entries,
    }
    manifest_path = output_dir / "xas_manifest.yaml" if write_manifest else None
    if write_manifest:
        import yaml

        with open(manifest_path, "w") as f:
            yaml.safe_dump(manifest, f, sort_keys=False)

    result = {"manifest_path": manifest_path, "entries": entries, "backend": backend}
    if backend == "vasp":
        result["nbands"] = nbands
        # Returned as well as recorded, so a caller that re-labels this
        # directory as its own technique (xps.py's final_state route) can
        # have it without reading a manifest it is about to replace.
        result["vasp_binary"] = vasp_binary
    return result


# ---------------------------------------------------------------------------
# Parse: OUTCAR -> per-site Spectrum + multiplicity-weighted total
# ---------------------------------------------------------------------------


def _isotropic_imaginary_spectrum(outcar_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """(energies_eV, intensity) from an ICORELEVEL=2 OUTCAR's "frequency
    dependent IMAGINARY DIELECTRIC FUNCTION" block -- already a dense,
    pre-broadened (by CH_SIGMA) curve, *not* discrete transitions (see the
    module docstring's "what's confirmed" section), so this is not run
    through ``Spectrum.broadened`` downstream. Intensity is the isotropic
    average of the diagonal, ``(xx+yy+zz)/3`` -- see the module docstring
    for the one thing about this convention that isn't independently
    confirmed.

    The actual OUTCAR parsing (``Outcar.read_freq_dielectric``) lives in
    ``dielectric.py``, shared with ``optical.py`` -- not duplicated here,
    see ``tests/test_optical.py``'s non-duplication check.
    """
    data = read_frequency_dependent_dielectric_function(outcar_path)
    intensity = isotropic_average(data.eps).imag
    return data.energies_eV, intensity


def _best_effort_cell_charge(root: Path, manifest: dict, outcar_name: str) -> int | None:
    """The net charge of the first entry's calculation, or ``None`` if it
    cannot be had. Never raises: this only feeds ``require_aligned``'s
    charged refusal, and a directory whose charge cannot be determined
    must keep parsing exactly as it did before."""
    from .charge import charge_from_outcar

    try:
        for entry in manifest["entries"]:
            outcar = root / entry["dir"] / outcar_name
            if outcar.exists():
                return charge_from_outcar(outcar)
    except Exception:  # noqa: BLE001 -- advisory metadata, see docstring
        return None
    return None


def parse_xas_calculation(
    root: str | Path,
    outcar_name: str = "OUTCAR",
    metadata: dict | None = None,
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
    outcar_name
        ``backend="vasp"`` only: filename to look for inside each
        ``site-*`` directory. Ignored for FEFF directories, which are read
        via ``xmu.dat``/``feff.inp`` (see ``_feff.read_xmu_spectrum``).
    metadata
        Merged into every returned ``Spectrum.metadata``.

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
    # .get, not [...]: a manifest written before the backend field existed
    # is unambiguously VASP-backed (FEFF support did not exist then) -- see
    # generate_xas_calculation's own note on why this stayed additive
    # rather than a schema_version bump.
    backend = manifest["provenance"].get("backend", "vasp")
    if backend not in ("vasp", "feff", "gpaw"):
        raise ValueError(
            f"{manifest_path} records backend={backend!r}, which this version "
            "of doped-spectra doesn't know how to parse (expected 'vasp' or "
            "'feff' or 'gpaw')"
        )

    # A manifest written by a version that had the "far site ordered
    # before its representative" bug (see generate_xas_calculation) records
    # `dir: null` for those entries, which used to surface here as a bare
    # `unsupported operand type(s) for /: 'PosixPath' and 'NoneType'` from
    # `root / dir_name`. Say what actually happened and what fixes it,
    # rather than letting the TypeError out.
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

    # XANES (mu(E), eV) or EXAFS (chi(k), A^-1)? Recorded at setup, so a
    # directory says which it is rather than the caller having to
    # remember -- and the two produce genuinely different Spectrum kinds,
    # not the same one with a different x range (see exafs.py).
    feff_spectrum = str(manifest["provenance"].get("feff_spectrum", "XANES")).upper()
    is_exafs = backend == "feff" and feff_spectrum == "EXAFS"
    kind = "exafs" if is_exafs else "xas"
    units = "A^-1" if is_exafs else "eV"

    dir_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    gpaw_versions: dict[str, str] = {}
    gpaw_entries = {e["dir"]: e for e in manifest["entries"]} if backend == "gpaw" else {}

    def _spectrum_for_dir(dir_name: str) -> tuple[np.ndarray, np.ndarray]:
        if dir_name not in dir_cache:
            if is_exafs:
                dir_cache[dir_name] = read_chi_spectrum(root / dir_name)
            elif backend == "feff":
                dir_cache[dir_name] = read_xmu_spectrum(root / dir_name)
            elif backend == "gpaw":
                energy, intensity, version = read_gpaw_spectrum(
                    root / dir_name, gpaw_entries[dir_name]["gpaw_input_sha256"],
                )
                dir_cache[dir_name] = energy, intensity
                gpaw_versions[dir_name] = version
            else:
                outcar_path = root / dir_name / outcar_name
                if not outcar_path.exists():
                    raise FileNotFoundError(outcar_path)
                dir_cache[dir_name] = _isotropic_imaginary_spectrum(outcar_path)
        return dir_cache[dir_name]

    # Whether this directory is a defect calculation *as far as the
    # manifest actually knows* -- i.e. whether a defect position (or a
    # truncation radius around one) was recorded at setup. Deliberately
    # not a guess from the structure: a defect supercell set up without
    # defect_frac_coords is indistinguishable from a bulk one here, so
    # this says "the manifest recorded a defect", not "this is/isn't a
    # defect". Consumers that label a plot use it instead of assuming
    # every spectrum is a defect one (see cli.py's `spec xas plot`).
    is_defect_calculation = (
        manifest["provenance"].get("defect_frac_coords") is not None
        or manifest["provenance"].get("max_radius") is not None
    )

    # FEFF's absolute energy scale needs no cross-calculation alignment;
    # VASP's core-level-referenced one does. Stamped here (rather than
    # left to the caller) so require_aligned -- unchanged, and shared with
    # plotting.py -- warns about exactly the comparisons that are actually
    # unsafe. Note what this does *not* claim: FEFF's absolute edge
    # position still carries its own systematic error against *experiment*
    # (see _feff.py's module docstring); what's asserted is only that two
    # FEFF spectra of the same edge are mutually comparable.
    if is_exafs:
        # chi(k)'s abscissa is the photoelectron wavenumber, measured from
        # each calculation's own edge by construction -- there is no
        # absolute energy zero to align in the first place, so the
        # alignment question the VASP backend has simply does not arise.
        alignment_md: dict = {
            "aligned": True,
            "alignment_method": "not_applicable_k_space",
            "alignment_note": (
                "chi(k) is a function of photoelectron wavenumber measured from "
                "the absorption edge, so no cross-calculation energy alignment "
                "applies"
            ),
        }
    elif backend == "feff":
        alignment_md = {
            "aligned": True,
            "alignment_method": "feff_absolute",
            "alignment_note": (
                "FEFF xmu.dat energies are already absolute (no shift applied); "
                "FEFF-vs-FEFF comparisons need no alignment, FEFF-vs-experiment "
                "may still want a rigid shift"
            ),
        }
    elif backend == "gpaw":
        aligned = all(e.get("dks_energy_eV") is not None for e in manifest["entries"])
        alignment_md = {
            "aligned": aligned,
            "alignment_method": "gpaw_dks" if aligned else "gpaw_relative_threshold",
            "alignment_note": (
                "Site-specific DKS energies supplied to GPAW before averaging"
                if aligned else "Each site's first transition is at 0 eV; supply site-specific "
                "gpaw_dks_energies before comparing chemical shifts or averaging aligned spectra"
            ),
        }
        if not aligned and len(gpaw_entries) > 1:
            warnings.warn("GPAW site spectra have independent relative thresholds; the total "
                          "does not include chemical shifts. Supply gpaw_dks_energies for an "
                          "aligned site average.", stacklevel=2)
    else:
        alignment_md = {"aligned": False}
        # Best-effort: record the cell's net charge so require_aligned can
        # refuse an unaligned charged comparison without any caller having
        # to pass a flag. Deliberately best-effort here, unlike in
        # charge.py's own routing decisions -- a directory this package
        # did not write, or an OUTCAR without the header fields, must
        # still parse exactly as before.
        cell_charge = _best_effort_cell_charge(root, manifest, outcar_name)
        if cell_charge is not None:
            alignment_md["cell_charge"] = cell_charge

    site_spectra: dict[int, Spectrum] = {}
    for entry in manifest["entries"]:
        energies, intensity = _spectrum_for_dir(entry["dir"])
        md = {
            "technique": "EXAFS" if is_exafs else "XAS",
            "backend": backend,
            "is_defect_calculation": is_defect_calculation,
            "site_index": entry["site_index"],
            "species": entry["species"],
            "multiplicity": entry["multiplicity"],
            "distance_to_defect": entry.get("distance_to_defect"),
            "is_representative": entry.get("is_representative", True),
            "shares_dir_with": entry.get("shares_dir_with"),
            **alignment_md,
            **(metadata or {}),
        }
        if is_exafs:
            # Which of FEFF's two chi outputs was actually read -- the two
            # are close but not identical (see _feff.read_chi_spectrum), so
            # a comparison across directories that used different files
            # should be visible in the metadata rather than silent.
            md["chi_source"] = chi_source(root / entry["dir"])
        if backend == "gpaw":
            md.update({"gpaw_version": gpaw_versions[entry["dir"]],
                       "dks_energy_eV": entry.get("dks_energy_eV"),
                       "gpaw_core_hole": manifest["provenance"]["gpaw_core_hole"],
                       "gpaw_fwhm_eV": manifest["provenance"]["gpaw_fwhm_eV"]})
        site_spectra[entry["site_index"]] = Spectrum(
            positions=energies, intensities=intensity, kind=kind, units=units,
            # XANES: a dense CH_SIGMA-broadened curve. EXAFS: chi(k) on
            # FEFF's own k grid. Neither is a stick spectrum.
            is_stick=False,
            metadata=md,
        )

    # Multiplicity-weighted total on the first site's energy grid --
    # interpolating every other site onto it (grids should already match
    # since CH_NEDOS/energy range are shared across an INCAR set, but
    # interpolation is cheap insurance against a per-site override).
    indices = sorted(site_spectra)
    grid = site_spectra[indices[0]].positions
    if backend == "gpaw":
        # Per-site DKS references shift the grids. Preserve every site's
        # full energy range, with no artificial constant extrapolated tails.
        grid = np.unique(np.concatenate([s.positions for s in site_spectra.values()]))
    total_intensity = np.zeros_like(grid)
    total_multiplicity = 0
    for idx in indices:
        s = site_spectra[idx]
        interp_kwargs = {"left": 0.0, "right": 0.0} if backend == "gpaw" else {}
        total_intensity += s.metadata["multiplicity"] * np.interp(
            grid, s.positions, s.intensities, **interp_kwargs,
        )
        total_multiplicity += s.metadata["multiplicity"]

    total = Spectrum(
        positions=grid,
        intensities=total_intensity / total_multiplicity,
        kind=kind,
        units=units,
        is_stick=False,  # multiplicity-weighted sum of dense curves
        metadata={
            "technique": "EXAFS" if is_exafs else "XAS",
            "backend": backend,
            "is_defect_calculation": is_defect_calculation,
            "absorber_species": manifest["provenance"]["absorber_species"],
            "edge": manifest["provenance"]["edge"],
            "n_sites": len(indices),
            "total_multiplicity": total_multiplicity,
            # Carried onto the total as well as the per-site spectra: the
            # total is the object a caller actually plots or writes to
            # JSON, so the provenance of the numbers in it has to travel
            # with it. A list when the sites disagree, rather than a
            # single value that would hide the mix.
            **(
                {"chi_source": sorted({s.metadata["chi_source"] for s in site_spectra.values()})}
                if is_exafs and len({s.metadata.get("chi_source") for s in site_spectra.values()}) > 1
                else {"chi_source": next(iter(site_spectra.values())).metadata["chi_source"]}
                if is_exafs
                else {}
            ),
            **alignment_md,
            **(metadata or {}),
        },
    )

    if backend == "gpaw":
        total.metadata.update({
            "gpaw_versions": sorted(set(gpaw_versions.values())),
            "gpaw_core_hole": manifest["provenance"]["gpaw_core_hole"],
            "gpaw_fwhm_eV": manifest["provenance"]["gpaw_fwhm_eV"],
            "dks_energies_eV": {str(e["site_index"]): e.get("dks_energy_eV") for e in manifest["entries"]},
        })

    return {"sites": site_spectra, "total": total}


# ---------------------------------------------------------------------------
# Energy alignment -- mandatory before comparing spectra from different
# supercells/sites, see the module docstring
# ---------------------------------------------------------------------------


def core_level_shift_from_outcar(
    outcar_path: str | Path, reference_site_index: int
) -> float:
    """Average electrostatic potential (eV) at ``reference_site_index`` in
    ``outcar_path``, at the last ionic step -- the per-calculation
    reference value ``align_spectra``'s default method subtracts between
    a defect/absorber calculation and a bulk one (Van de Walle &
    Neugebauer's defect-formation-energy alignment trick, reused here
    verbatim; this OUTCAR block ("average (electrostatic) potential at
    core") is a standard VASP output, not XAS-specific -- present in any
    calculation, and read via ``pymatgen.io.vasp.outputs.Outcar.
    read_avg_core_poten`` rather than a hand-rolled parser -- via
    ``_outcar.load_outcar_for_reading``, not a bare ``Outcar(outcar_path)``,
    see that module's docstring for why).

    ``reference_site_index`` should be an atom of the *same species and as
    far from the defect/core hole as the supercell allows* in both the
    calculation being aligned and whatever it's being aligned against --
    picking a site close to either perturbation defeats the point.
    """
    from ._outcar import load_outcar_for_reading

    outcar = load_outcar_for_reading(outcar_path)
    core_potentials = outcar.read_avg_core_poten()
    if not core_potentials:
        raise ValueError(f"No core-potential data found in {outcar_path}")
    last_step = core_potentials[-1]
    if not 0 <= reference_site_index < len(last_step):
        raise IndexError(
            f"reference_site_index {reference_site_index} out of range for "
            f"{len(last_step)} atoms in {outcar_path}"
        )
    return float(last_step[reference_site_index])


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
            f"supercell without a recorded potential alignment: {charges} "
            "(label -> net charge). The energy zero of a charged cell is "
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
        if any(spectra[label].metadata.get("backend") == "gpaw" for label in unaligned):
            warnings.warn(
                f"{caller}: comparing spectra without a recorded energy alignment for {unaligned}. "
                "GPAW relative thresholds omit site-dependent chemical shifts; supply "
                "gpaw_dks_energies when generating the calculations before averaging sites.",
                stacklevel=3,
            )
            return
        warnings.warn(
            f"{caller}: comparing spectra without a recorded energy "
            f"alignment for {unaligned} -- ICORELEVEL=2 spectra from "
            "different supercells/sites are not on a common energy scale "
            "by default (see xas.py's module docstring); run xas."
            "align_spectra first, or this comparison is not meaningful.",
            stacklevel=3,
        )
