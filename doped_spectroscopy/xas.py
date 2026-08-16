"""XAS via the supercell core-hole (SCH) method (``ICORELEVEL=2``), on the
same setup/parse contract as ``ir.py``/``nmr.py``.

Target systems: CdTe bulk and v_Cd, Te and Cd K-edges. **Written and tested
against VASP 6.6.0** -- see "What's confirmed vs not" below before trusting
this against 6.6.1 or later.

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
calculation``, sites beyond ``max_radius`` (``phonons.sites_within``,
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
"""

from __future__ import annotations

import hashlib
import re
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Kpoints, Poscar
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from .core import Spectrum
from .dielectric import isotropic_average, read_frequency_dependent_dielectric_function
from .inputs import xas_sch_incar
from .phonons import sites_within
from .vasp_binary import is_single_gamma_kpoint, vasp_binary_for

__all__ = [
    "inequivalent_absorber_sites",
    "make_absorber_structure",
    "write_absorber_poscar",
    "write_absorber_potcar",
    "neutral_nelect",
    "NBANDS_MULTIPLIER",
    "NBANDS_WARN_MULTIPLIER",
    "resolve_nbands",
    "generate_xas_calculation",
    "parse_xas_calculation",
    "core_level_shift_from_outcar",
    "align_spectra",
]

_MANIFEST_SCHEMA_VERSION = 1
_POTCAR_BLOCK_END = "End of Dataset"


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


_ZVAL_PATTERN = re.compile(r"ZVAL\s*=\s*([\d.]+)")


def _split_potcar_blocks(potcar_text: str) -> list[tuple[str, str]]:
    """Split raw POTCAR text into ``(element_symbol, block_text)`` per
    block, preserving each block's exact original text (so re-
    concatenation is byte-identical to the source, not a re-serialisation)
    -- deliberately independent of ``pymatgen.io.vasp.inputs.PotcarSingle``,
    which insists on parsing the full numeric PAW dataset body and is
    unnecessary work (and a fragility risk) for what is pure text
    splitting/concatenation here; the POTCAR is never regenerated from a
    pseudopotential library, only cut and pasted, so nothing needs to
    understand its numeric content -- except ZVAL (``_potcar_zvals``), read
    by a plain regex on the header instead of full parsing.

    Split on the ``"End of Dataset"`` marker, which terminates every PAW
    POTCAR block in every VASP POTCAR (standard, checked against real
    POTCAR files, not assumed).
    """
    blocks: list[tuple[str, str]] = []
    remainder = potcar_text
    while remainder.strip():
        idx = remainder.find(_POTCAR_BLOCK_END)
        if idx == -1:
            raise ValueError(
                "Malformed POTCAR: no 'End of Dataset' marker found for "
                "trailing content -- is this really a POTCAR file?"
            )
        end = idx + len(_POTCAR_BLOCK_END)
        newline = remainder.find("\n", end)
        block_text = remainder[: newline + 1] if newline != -1 else remainder[:end] + "\n"

        first_line = block_text.strip().splitlines()[0]
        tokens = first_line.split()
        if len(tokens) < 2:
            raise ValueError(
                f"Could not parse an element symbol from POTCAR header "
                f"line {first_line!r}"
            )
        element = tokens[1].split("_")[0]  # e.g. "Cd_sv" (semicore) -> "Cd"
        blocks.append((element, block_text))
        remainder = remainder[newline + 1 :] if newline != -1 else ""
    return blocks


def _potcar_zvals(blocks: list[tuple[str, str]]) -> dict[str, float]:
    """{element: ZVAL} from each block's header (first PAW block found per
    element; VASP POTCARs list exactly one block per element in practice,
    so first-found is also only-found)."""
    zvals: dict[str, float] = {}
    for element, text in blocks:
        if element in zvals:
            continue
        m = _ZVAL_PATTERN.search(text)
        if not m:
            raise ValueError(f"No ZVAL found in the {element} POTCAR block")
        zvals[element] = float(m.group(1))
    return zvals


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
    pseudopotential library, only re-sliced; see ``_split_potcar_blocks``.
    """
    source_blocks = _split_potcar_blocks(Path(potcar_path).read_text())
    text_by_element: dict[str, str] = {}
    for element, text in source_blocks:
        text_by_element.setdefault(element, text)

    missing = sorted({sym for sym, _ in blocks} - set(text_by_element))
    if missing:
        raise ValueError(f"{potcar_path} has no POTCAR block for: {missing}")

    out_text = "".join(text_by_element[sym] for sym, _ in blocks)
    Path(out_path).write_text(out_text)


def neutral_nelect(structure: Structure, potcar_path: str | Path) -> float:
    """Neutral-cell valence electron count (sum of ZVAL * natoms per
    species), for ``inputs.xas_sch_incar(method="fch", nelect=...)``.

    Independent of any absorber-block splitting: splitting one species
    into two POTCAR blocks with identical ZVAL doesn't change the total.
    """
    source_blocks = _split_potcar_blocks(Path(potcar_path).read_text())
    zvals = _potcar_zvals(source_blocks)
    missing = sorted(set(structure.symbol_set) - set(zvals))
    if missing:
        raise ValueError(f"{potcar_path} has no POTCAR block for: {missing}")
    return sum(zvals[site.specie.symbol] for site in structure)


# "roughly doubled or tripled" (VASP wiki, LOPTICS) -- the top of that
# range, deliberately: an under-converged NBANDS truncates the high-energy
# part of the spectrum silently, so erring generous is the safer default.
# Shared with optical.py (imported from here, not duplicated): LOPTICS and
# ICORELEVEL=2 XAS/XPS-final-state both need "an appreciable number of
# empty conduction band states" for the same underlying reason -- an X-ray
# absorption spectrum literally *is* the matrix element into those same
# empty final states, so leaving NBANDS at VASP's ground-state default
# silently truncates it exactly the same way LOPTICS does (this is what
# was actually observed: a real ICORELEVEL=2 run at the ground-state
# default NBANDS=346 for NELECT=577 -- only ~57 unoccupied bands -- gives a
# spectrum that is 998/1000 zero, the other 2 points ~1e-9 numerical noise;
# see tests/data/CdTe_bulk_XAS_TeK_OUTCAR and tests/test_xas.py).
NBANDS_MULTIPLIER = 3.0
# The "doubled" floor from the same wiki sentence -- what an explicit,
# user-supplied nbands is checked against for the too-low warning.
NBANDS_WARN_MULTIPLIER = 2.0


def resolve_nbands(
    structure: Structure,
    potcar_path: str | Path | None,
    nbands: int | None,
    multiplier: float = NBANDS_MULTIPLIER,
    warn_multiplier: float = NBANDS_WARN_MULTIPLIER,
    technique: str = "this calculation",
) -> tuple[int, int | None]:
    """Shared NBANDS default/sanity-check logic for any technique whose
    spectrum comes from transitions into empty conduction-band states --
    ``optical.generate_optical_calculation`` (LOPTICS) and this module's
    own ``generate_xas_calculation`` (ICORELEVEL=2) both call this rather
    than each computing/duplicating the same "doubled or tripled NELECT/2"
    logic (VASP LOPTICS wiki) -- see ``NBANDS_MULTIPLIER``'s comment for
    why the same physics applies to both.

    Parameters
    ----------
    structure, potcar_path
        Used to estimate the occupied-band count via ``neutral_nelect``
        (``potcar_path`` may be ``None`` if the caller has no POTCAR
        available -- then no recommendation/check is possible, and
        ``nbands`` must be given explicitly).
    nbands
        Caller-supplied value, or ``None`` to use the computed
        recommendation. If given *and* ``potcar_path`` is available, it is
        checked against ``warn_multiplier * occupied_bands`` and a warning
        (not an error -- a deliberately narrow/cheap calculation is a
        legitimate if unusual choice) fires if it looks too low.
    technique
        Free-text label used in the warning/error messages (e.g. ``"a
        LOPTICS calculation"``, ``"an ICORELEVEL=2 XAS/XPS-final-state
        calculation"``) so the caller's message is specific about which
        technique is affected.

    Returns
    -------
    ``(nbands_to_use, recommended_nbands)`` -- ``recommended_nbands`` is
    ``None`` if ``potcar_path`` wasn't given.

    Raises
    ------
    ValueError
        If both ``nbands`` and ``potcar_path`` are ``None`` (nothing to
        return and no way to compute a default).
    """
    recommended: int | None = None
    if potcar_path is not None:
        nelect = neutral_nelect(structure, potcar_path)
        occupied_bands = nelect / 2.0  # spin-unpolarised, doubly occupied
        recommended = int(np.ceil(multiplier * occupied_bands))

        if nbands is not None and nbands < warn_multiplier * occupied_bands:
            warnings.warn(
                f"nbands={nbands} is less than {warn_multiplier:g}x the "
                f"estimated occupied-band count ({occupied_bands:.1f}) for "
                f"{technique} -- the VASP wiki's own LOPTICS guidance "
                "(which applies equally here, see xas.py's NBANDS_"
                "MULTIPLIER comment) is to roughly double or triple NBANDS "
                "relative to the ground-state default; an under-converged "
                "NBANDS truncates the high-energy part of the spectrum "
                f"silently, not with an error. Consider nbands={recommended} "
                "(the default this function would have used).",
                stacklevel=3,
            )

    if nbands is None:
        if recommended is None:
            raise ValueError(
                f"nbands must be given explicitly when potcar_path isn't "
                "(there's no way to estimate the occupied-band count "
                f"without the POTCAR's ZVAL) for {technique}."
            )
        nbands = recommended
    return nbands, recommended


# ---------------------------------------------------------------------------
# Setup: relaxed (bulk/defect) supercell -> per-site SCH inputs + manifest
# ---------------------------------------------------------------------------


def _poscar_sha256(structure: Structure) -> str:
    """SHA-256 of the structure's POSCAR text -- best-effort integrity
    check, mirroring ``raman.py``/``nmr.py``'s ``_poscar_sha256`` (kept
    independent per-module, see ``nmr.py``'s copy for why)."""
    return hashlib.sha256(str(Poscar(structure)).encode()).hexdigest()


def generate_xas_calculation(
    structure: Structure,
    potcar_path: str | Path,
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
) -> dict:
    """Write one ``ICORELEVEL=2`` VASP calculation per inequivalent
    ``absorber_species`` site (or per truncation bucket, see the module
    docstring), plus ``xas_manifest.yaml``.

    Layout written under ``output_dir``::

        xas_manifest.yaml
        site-000/{POSCAR,POTCAR,INCAR,KPOINTS}
        site-004/...
        ...                       # one directory per site that actually
                                   # gets its own calculation

    Parameters
    ----------
    structure
        The relaxed (bulk or defect) supercell.
    potcar_path
        A normal POTCAR (one block per element of ``structure``, *not*
        pre-split) to build each site's split-absorber POTCAR from -- see
        ``write_absorber_potcar``. Also used to estimate ``nbands`` (below)
        via ``neutral_nelect``.
    absorber_species
        Element symbol to enumerate absorber sites for (e.g. ``"Te"``).
    edge, cl_z, method
        Forwarded to ``inputs.xas_sch_incar`` -- see there for what each
        means, especially ``method`` (a physical choice, not a detail).
    defect_frac_coords, max_radius
        If both given, sites beyond ``max_radius`` of ``defect_frac_coords``
        share one representative calculation instead of one each -- see
        the module docstring for exactly what this approximates and why.
        ``structure`` must not be a defect-free bulk cell for this to mean
        anything (pass neither for a bulk reference calculation).
    symprec
        Forwarded to ``inequivalent_absorber_sites``.
    nbands
        Number of bands. If omitted, computed via ``resolve_nbands`` as
        ``ceil(NBANDS_MULTIPLIER * NELECT / 2)`` -- **not** VASP's own
        ground-state default, which is *not* generous enough for an XAS
        spectrum: a real ICORELEVEL=2 run left at VASP's default NBANDS
        (346 for NELECT=577, i.e. only ~57 unoccupied bands) produced a
        spectrum that was 998/1000 zero, the other 2 points pure numerical
        noise (~1e-9) -- an absorption spectrum literally *is* the matrix
        element into empty conduction-band states, so too few of them
        means too little spectrum, exactly as for ``optical.py``'s LOPTICS
        (see ``xas.NBANDS_MULTIPLIER``'s comment). If given explicitly, is
        checked against the doubled-occupied floor and a warning (not an
        error) fires if it looks too low.
    incar_settings, kpoints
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

    Returns
    -------
    dict with keys ``manifest_path``, ``entries`` (the flat list also
    written to the manifest, one dict per *site* -- including truncated-out
    ones, which point at their representative's directory), ``nbands``
    (the value actually used).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sites = inequivalent_absorber_sites(structure, absorber_species, symprec=symprec)

    far_indices: set[int] | None = None
    if defect_frac_coords is not None and max_radius is not None:
        near = set(sites_within(structure, defect_frac_coords, max_radius))
        far_indices = {idx for idx, _ in sites if idx not in near}
    elif (defect_frac_coords is None) != (max_radius is None):
        raise ValueError("defect_frac_coords and max_radius must be given together")

    representative_idx: int | None = None
    if far_indices:
        # Highest multiplicity among the far sites "best represents typical
        # bulk statistics" (module docstring); ties broken by site index.
        representative_idx = max(far_indices, key=lambda i: (dict(sites)[i], -i))

    def _distance(idx: int) -> float | None:
        if defect_frac_coords is None:
            return None
        d, _ = structure.lattice.get_distance_and_image(
            np.asarray(defect_frac_coords, dtype=float), structure[idx].frac_coords
        )
        return float(d)

    nelect = None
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

    def _write_site(idx: int) -> str:
        d_name = f"site-{idx:0{width}d}"
        d = output_dir / d_name
        d.mkdir(exist_ok=True)
        reordered, absorber_idx = make_absorber_structure(structure, idx)
        info = write_absorber_poscar(reordered, absorber_idx, d / "POSCAR")
        write_absorber_potcar(potcar_path, info["blocks"], d / "POTCAR")
        incar = xas_sch_incar(
            clnt=info["clnt"], edge=edge, cl_z=cl_z, method=method, nelect=nelect,
            nbands=nbands, user_incar_settings=incar_settings,
        )
        incar.write_file(d / "INCAR")
        kpts.write_file(d / "KPOINTS")
        return d_name

    for idx, mult in sites:
        idx, mult = int(idx), int(mult)  # defend the yaml.safe_dump below against numpy scalars
        if far_indices is not None and idx in far_indices:
            if idx == representative_idx:
                written_dirs[idx] = _write_site(idx)
            entries.append(
                {
                    "site_index": idx,
                    "species": absorber_species,
                    "multiplicity": mult,
                    "distance_to_defect": _distance(idx),
                    "dir": written_dirs.get(representative_idx),
                    "is_representative": idx == representative_idx,
                    "shares_dir_with": None if idx == representative_idx else representative_idx,
                }
            )
        else:
            written_dirs[idx] = _write_site(idx)
            entries.append(
                {
                    "site_index": idx,
                    "species": absorber_species,
                    "multiplicity": mult,
                    "distance_to_defect": _distance(idx),
                    "dir": written_dirs[idx],
                    "is_representative": True,
                    "shares_dir_with": None,
                }
            )

    manifest = {
        "schema_version": _MANIFEST_SCHEMA_VERSION,
        "provenance": {
            "generated_by": "doped_spectroscopy.xas.generate_xas_calculation",
            "absorber_species": absorber_species,
            "edge": edge,
            "cl_z": cl_z,
            "method": method,
            "nelect_neutral": nelect,
            "nbands": nbands,
            "nbands_recommended": recommended_nbands_val,
            "poscar_sha256": _poscar_sha256(structure),
            "max_radius": max_radius,
            "defect_frac_coords": (
                [float(c) for c in defect_frac_coords] if defect_frac_coords is not None else None
            ),
            "vasp_binary": vasp_binary,
        },
        "entries": entries,
    }
    manifest_path = output_dir / "xas_manifest.yaml"
    import yaml

    with open(manifest_path, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)

    return {"manifest_path": manifest_path, "entries": entries, "nbands": nbands}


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


def parse_xas_calculation(
    root: str | Path,
    outcar_name: str = "OUTCAR",
    metadata: dict | None = None,
) -> dict:
    """Parse a completed ``generate_xas_calculation`` directory into a
    per-site ``Spectrum`` dict plus the multiplicity-weighted total.

    Parameters
    ----------
    root
        Directory containing ``xas_manifest.yaml``.
    outcar_name
        Filename to look for inside each ``site-*`` directory.
    metadata
        Merged into every returned ``Spectrum.metadata``.

    Returns
    -------
    dict with keys ``sites`` (``{site_index: Spectrum}``, one per entry in
    the manifest -- truncated-out sites get a *copy* of their
    representative's ``Spectrum`` with their own ``site_index``/
    ``distance_to_defect`` in ``metadata``, not a separate parse) and
    ``total`` (the multiplicity-weighted sum ``Spectrum``, on the shared
    energy grid of the first site parsed -- **not yet aligned**, see
    ``align_spectra``; every returned ``Spectrum`` has
    ``metadata["aligned"] = False``).
    """
    root = Path(root)
    manifest_path = root / "xas_manifest.yaml"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{manifest_path} not found -- run generate_xas_calculation first"
        )

    import yaml

    manifest = yaml.safe_load(manifest_path.read_text())
    schema_version = manifest.get("schema_version")
    if schema_version != _MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported xas_manifest.yaml schema_version {schema_version!r} "
            f"in {manifest_path} (expected {_MANIFEST_SCHEMA_VERSION})"
        )

    dir_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _spectrum_for_dir(dir_name: str) -> tuple[np.ndarray, np.ndarray]:
        if dir_name not in dir_cache:
            outcar_path = root / dir_name / outcar_name
            if not outcar_path.exists():
                raise FileNotFoundError(outcar_path)
            dir_cache[dir_name] = _isotropic_imaginary_spectrum(outcar_path)
        return dir_cache[dir_name]

    site_spectra: dict[int, Spectrum] = {}
    for entry in manifest["entries"]:
        energies, intensity = _spectrum_for_dir(entry["dir"])
        md = {
            "technique": "XAS",
            "site_index": entry["site_index"],
            "species": entry["species"],
            "multiplicity": entry["multiplicity"],
            "distance_to_defect": entry.get("distance_to_defect"),
            "is_representative": entry.get("is_representative", True),
            "shares_dir_with": entry.get("shares_dir_with"),
            "aligned": False,
            **(metadata or {}),
        }
        site_spectra[entry["site_index"]] = Spectrum(
            positions=energies, intensities=intensity, kind="xas", units="eV",
            is_stick=False,  # already CH_SIGMA-broadened, dense OUTCAR curve
            metadata=md,
        )

    # Multiplicity-weighted total on the first site's energy grid --
    # interpolating every other site onto it (grids should already match
    # since CH_NEDOS/energy range are shared across an INCAR set, but
    # interpolation is cheap insurance against a per-site override).
    indices = sorted(site_spectra)
    grid = site_spectra[indices[0]].positions
    total_intensity = np.zeros_like(grid)
    total_multiplicity = 0
    for idx in indices:
        s = site_spectra[idx]
        total_intensity += s.metadata["multiplicity"] * np.interp(grid, s.positions, s.intensities)
        total_multiplicity += s.metadata["multiplicity"]

    total = Spectrum(
        positions=grid,
        intensities=total_intensity / total_multiplicity,
        kind="xas",
        units="eV",
        is_stick=False,  # multiplicity-weighted sum of dense curves
        metadata={
            "technique": "XAS",
            "absorber_species": manifest["provenance"]["absorber_species"],
            "edge": manifest["provenance"]["edge"],
            "n_sites": len(indices),
            "total_multiplicity": total_multiplicity,
            "aligned": False,
            **(metadata or {}),
        },
    )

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
    read_avg_core_poten`` rather than a hand-rolled parser).

    ``reference_site_index`` should be an atom of the *same species and as
    far from the defect/core hole as the supercell allows* in both the
    calculation being aligned and whatever it's being aligned against --
    picking a site close to either perturbation defeats the point.
    """
    from pymatgen.io.vasp.outputs import Outcar

    outcar = Outcar(outcar_path)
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
        does not decide what the right shift is.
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

    aligned = {}
    for label, spectrum in spectra.items():
        shifted = spectrum.shifted(shifts[label])
        shifted.metadata["aligned"] = True
        shifted.metadata["alignment_method"] = method
        if note is not None:
            shifted.metadata["alignment_note"] = note
        aligned[label] = shifted
    return aligned


def _require_aligned(spectra: dict[str, Spectrum], caller: str) -> None:
    """Shared guard for plotting.py's XAS comparison functions -- warns
    (does not raise) rather than silently plotting an unaligned overlay,
    see the module docstring."""
    unaligned = [label for label, s in spectra.items() if not s.metadata.get("aligned")]
    if unaligned:
        warnings.warn(
            f"{caller}: comparing spectra without a recorded energy "
            f"alignment for {unaligned} -- ICORELEVEL=2 spectra from "
            "different supercells/sites are not on a common energy scale "
            "by default (see xas.py's module docstring); run xas."
            "align_spectra first, or this comparison is not meaningful.",
            stacklevel=3,
        )
