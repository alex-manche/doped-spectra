"""Generic VASP electron-counting (POTCAR ZVAL -> neutral NELECT -> a
sane NBANDS default) -- used by any technique whose spectrum comes from
transitions into empty conduction-band states, not anything specific to
X-ray absorption.

This used to live in ``xas.py`` (where ``resolve_nbands``/``neutral_
nelect`` were first written, for the ICORELEVEL=2 supercell core-hole
workflow), but ``optical.py`` (LOPTICS) and ``photoemission.py`` (PDOS/
Galore) both need the exact same "roughly doubled or tripled NELECT/2"
logic for the same underlying physics reason (see ``NBANDS_MULTIPLIER``'s
comment below) and had to reach into an unrelated technique module
(``from .xas import resolve_nbands``) to get it -- ``xas.py`` owning
generic VASP electron-counting was an accident of write-order, not a
deliberate dependency. Moved here so every technique that needs it
imports from one shared, technique-agnostic module instead; ``xas.py``
itself now imports from here too (for its own ``generate_xas_calculation``
and ``write_absorber_potcar``, the latter needing only
``split_potcar_blocks``, not the electron-counting on top), and re-exports
the same names for backwards compatibility with existing callers of
``xas.neutral_nelect``/``xas.resolve_nbands``/``xas.NBANDS_MULTIPLIER``/
``xas.NBANDS_WARN_MULTIPLIER``.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
from pymatgen.core import Structure

__all__ = [
    "split_potcar_blocks",
    "potcar_zvals",
    "neutral_nelect",
    "NBANDS_MULTIPLIER",
    "NBANDS_WARN_MULTIPLIER",
    "resolve_nbands",
]

_POTCAR_BLOCK_END = "End of Dataset"
_ZVAL_PATTERN = re.compile(r"ZVAL\s*=\s*([\d.]+)")


def split_potcar_blocks(potcar_text: str) -> list[tuple[str, str]]:
    """Split raw POTCAR text into ``(element_symbol, block_text)`` per
    block, preserving each block's exact original text (so re-
    concatenation is byte-identical to the source, not a re-serialisation)
    -- deliberately independent of ``pymatgen.io.vasp.inputs.PotcarSingle``,
    which insists on parsing the full numeric PAW dataset body and is
    unnecessary work (and a fragility risk) for what is pure text
    splitting/concatenation here; a POTCAR built from this is never
    regenerated from a pseudopotential library, only cut and pasted, so
    nothing needs to understand its numeric content -- except ZVAL
    (``potcar_zvals``), read by a plain regex on the header instead of
    full parsing.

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


def potcar_zvals(blocks: list[tuple[str, str]]) -> dict[str, float]:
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


def neutral_nelect(structure: Structure, potcar_path: str | Path) -> float:
    """Neutral-cell valence electron count (sum of ZVAL * natoms per
    species) -- the ground-state count of a neutral cell, as
    ``inputs.xas_sch_incar(nelect=...)`` takes it, and the base that a
    charge state is subtracted from (``from_doped``'s NELECT resolution).

    Independent of any absorber-block splitting (``xas.write_absorber_
    potcar``): splitting one species into two POTCAR blocks with identical
    ZVAL doesn't change the total.
    """
    source_blocks = split_potcar_blocks(Path(potcar_path).read_text())
    zvals = potcar_zvals(source_blocks)
    missing = sorted(set(structure.symbol_set) - set(zvals))
    if missing:
        raise ValueError(f"{potcar_path} has no POTCAR block for: {missing}")
    return sum(zvals[site.specie.symbol] for site in structure)


# "roughly doubled or tripled" (VASP wiki, LOPTICS) -- the top of that
# range, deliberately: an under-converged NBANDS truncates the high-energy
# part of the spectrum silently, so erring generous is the safer default.
# Shared across every technique whose spectrum comes from transitions into
# empty conduction-band states -- ``optical.py`` (LOPTICS),
# ``photoemission.py`` (PDOS) and ``xas.py`` (ICORELEVEL=2) all import
# ``resolve_nbands`` from here rather than each computing/duplicating the
# same logic: an absorption/PDOS spectrum literally *is* the matrix
# element into those same empty final states, so leaving NBANDS at VASP's
# ground-state default silently truncates it (this is what was actually
# observed: a real ICORELEVEL=2 run at the ground-state default NBANDS=346
# for NELECT=577 -- only ~57 unoccupied bands -- gave a spectrum that was
# 998/1000 zero, the other 2 points ~1e-9 numerical noise; see
# tests/data/CdTe_bulk_XAS_TeK_OUTCAR and tests/test_xas.py).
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
    ``optical.generate_optical_calculation`` (LOPTICS),
    ``photoemission.generate_pdos_calculation`` (PDOS) and ``xas.
    generate_xas_calculation`` (ICORELEVEL=2) all call this rather than
    each computing/duplicating the same "doubled or tripled NELECT/2"
    logic (VASP LOPTICS wiki) -- see ``NBANDS_MULTIPLIER``'s comment for
    why the same physics applies to all three.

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
                "(which applies equally here, see vasp_electrons.py's "
                "NBANDS_MULTIPLIER comment) is to roughly double or triple "
                "NBANDS relative to the ground-state default; an "
                "under-converged NBANDS truncates the high-energy part of "
                f"the spectrum silently, not with an error. Consider "
                f"nbands={recommended} (the default this function would "
                "have used).",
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
