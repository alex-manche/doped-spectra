"""XAS via the supercell core-hole (SCH) method.

For a defective supercell, the measured spectrum is a weighted sum over the
inequivalent absorbing sites — near-defect sites carry the chemical
information, far sites converge to the pristine signal (a built-in sanity
check on supercell size).

Workflow per absorber site:
1. Enumerate symmetry-inequivalent sites of the absorbing element in the
   defect supercell (multiplicities = weights).
2. For each: build a POSCAR where that atom is split out as its own species
   block (so VASP applies the core hole to it alone), duplicate its POTCAR
   block, and run ``xas_sch_incar``.
3. Parse spectra, align on a common energy reference, weight-sum.
"""

from __future__ import annotations

from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

__all__ = ["inequivalent_absorber_sites", "make_absorber_structure"]


def inequivalent_absorber_sites(
    structure: Structure,
    species: str,
    symprec: float = 0.01,
) -> list[tuple[int, int]]:
    """Return [(site_index, multiplicity), ...] for symmetry-inequivalent
    sites of ``species`` in ``structure``.

    For a defect supercell the symmetry is low, so expect many inequivalent
    sites; consider grouping by distance to the defect to truncate the list
    (sites beyond some cutoff are near-pristine and can share one
    representative calculation).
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
    the *last* site, to be declared as a separate species block in the
    POSCAR/POTCAR (same element, own potential block, core hole applied).

    Returns the reordered structure and the new index of the absorber (always
    ``len(structure) - 1``).

    NOTE: pymatgen merges identical species when writing POSCARs, so when
    writing inputs you must emit the POSCAR with the absorber as an explicit
    separate block (e.g. via a custom writer or by relabelling with a dummy
    oxidation state) and build the POTCAR with the element's block repeated.
    This is the fiddly bit of SCH-XAS automation and a good target for a
    dedicated test.
    """
    if not 0 <= site_index < len(structure):
        raise IndexError(f"site_index {site_index} out of range")

    sites = [s for i, s in enumerate(structure) if i != site_index]
    sites.append(structure[site_index])
    reordered = Structure.from_sites(sites)
    return reordered, len(reordered) - 1
