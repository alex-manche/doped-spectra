"""Generic defect-supercell geometry helpers -- periodic-image-aware
distance/neighbourhood bookkeeping that has nothing to do with phonons or
Phonopy, used across techniques that are not phonon-based at all
(``nmr.py``/``xps.py``/``xas.py``).

These three functions (``find_shortest_pair``, ``sites_within``,
``distance_table``) used to live in ``phonons.py``, alongside the actual
phonon-mode-selection metrics (``localization_ratio``/``participation_
ratio``/``mode_character``/``rank_modes_by_character``, which genuinely do
need eigendisplacements from a phonon calculation and stay there). That
placement made ``nmr.py``/``xps.py``/``xas.py`` -- none of which touch
Phonopy or even know what a phonon mode is -- import from a module named
``phonons``, which reads as a phonon dependency neither module actually
has. Moved here instead: plain NumPy/pymatgen array/geometry maths, no
Phonopy import anywhere in this module (or the ones it's imported from).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from pymatgen.core import Structure

__all__ = ["find_shortest_pair", "sites_within", "distance_table", "neighbour_shells", "pair_sites"]

#: Two supercells are the same one only within this (Angstrom, each lattice
#: vector component): a defect supercell is relaxed in its bulk's fixed cell.
SAME_SUPERCELL_ANG = 1e-3


def pair_sites(
    structure: Structure,
    reference: Structure,
    species: str,
    tolerance: float | None = None,
) -> dict:
    """Each ``species`` atom of ``structure`` (a defect supercell) with its
    own site in ``reference`` (the bulk supercell it was made from), by
    position: one to one, the assignment with the least total displacement
    (minimum image, ``scipy.optimize.linear_sum_assignment``), in either
    cell's atom order.

    A pair further apart than ``tolerance`` is not one. By default that is
    half the shortest distance between two ``species`` atoms of
    ``reference``: an atom relaxed further than that is no longer closer
    to its own site than to its neighbour's, and which site it came from
    is a guess.

    Returns ``{"partners": {structure index: reference index},
    "removed": [reference indices with no partner], "added": [structure
    indices with no partner], "largest_displacement_ang", "tolerance_ang"}``.
    Removed is a vacancy of ``species``, or the site a substitution took;
    added, an interstitial of it, or a substitution by it. Refuses two
    cells that are not the same supercell.
    """
    from scipy.optimize import linear_sum_assignment

    if not np.allclose(structure.lattice.matrix, reference.lattice.matrix, atol=SAME_SUPERCELL_ANG):
        raise ValueError(
            "the defect cell and the bulk are not the same supercell (lattices differ by "
            f"{np.abs(structure.lattice.matrix - reference.lattice.matrix).max():.3g} A, more than "
            f"{SAME_SUPERCELL_ANG:g}): its atoms have no sites of their own in it to pair with"
        )
    mine = [i for i, site in enumerate(structure) if site.specie.symbol == species]
    theirs = [j for j, site in enumerate(reference) if site.specie.symbol == species]
    if not theirs:
        raise ValueError(f"the bulk has no {species}")
    if tolerance is None:
        if len(theirs) > 1:
            own = reference.lattice.get_all_distances(reference.frac_coords[theirs], reference.frac_coords[theirs])
            np.fill_diagonal(own, np.inf)
            tolerance = 0.5 * float(own.min())
        else:
            tolerance = float("inf")
    partners: dict[int, int] = {}
    largest = 0.0
    if mine:
        distances = reference.lattice.get_all_distances(structure.frac_coords[mine], reference.frac_coords[theirs])
        for r, c in zip(*linear_sum_assignment(distances)):
            if distances[r, c] <= tolerance:
                partners[mine[r]] = theirs[c]
                largest = max(largest, float(distances[r, c]))
    taken = set(partners.values())
    return {
        "partners": partners,
        "removed": [j for j in theirs if j not in taken],
        "added": [i for i in mine if i not in partners],
        "largest_displacement_ang": largest,
        "tolerance_ang": float(tolerance),
    }


def find_shortest_pair(
    structure: Structure, species: str | Sequence[str] | None = None
) -> tuple[int, int, float]:
    """Closest pair of sites in ``structure`` -- periodic images included
    (minimum-image distance, ``Lattice.get_distance_and_image``) -- e.g. to
    auto-detect a defect dimer (``find_shortest_pair(structure,
    species="Te")`` for a Te-Te dimer) instead of having to identify its
    site indices by hand/by eye first.

    Parameters
    ----------
    structure
        Typically the *relaxed* (defect) supercell -- the dimer bond only
        shows up as an anomalously short distance after relaxation, not in
        an unrelaxed/ideal-lattice structure.
    species
        - ``None`` (default): any two distinct sites, regardless of
          species.
        - A single element symbol (e.g. ``"Te"``): both sites must be that
          species -- the same-species-dimer case this was written for.
        - A 2-sequence of element symbols (e.g. ``("Cd", "Cl")``): one site
          of each species, order-independent.

    Returns
    -------
    ``(i, j, distance)`` -- ``i < j``, ``distance`` in Angstrom.

    Notes
    -----
    O(N^2) over ``structure``'s sites -- fine for the supercell sizes this
    package targets (tens to low hundreds of atoms), not intended for much
    larger structures.
    """
    n = len(structure)
    if n < 2:
        raise ValueError(f"structure has fewer than 2 sites ({n})")

    required: list[str] | None = None
    if isinstance(species, str):
        required = sorted([species, species])
    elif species is not None:
        species = list(species)
        if len(species) != 2:
            raise ValueError(
                f"species must be None, a single symbol, or a 2-sequence, got {species!r}"
            )
        required = sorted(species)

    best: tuple[int, int, float] | None = None
    for i in range(n):
        sym_i = structure[i].specie.symbol
        for j in range(i + 1, n):
            sym_j = structure[j].specie.symbol
            if required is not None and sorted([sym_i, sym_j]) != required:
                continue
            d, _ = structure.lattice.get_distance_and_image(
                structure[i].frac_coords, structure[j].frac_coords
            )
            if best is None or d < best[2]:
                best = (i, j, float(d))

    if best is None:
        raise ValueError(f"No pair of sites found matching species={species!r}")
    return best


def sites_within(
    structure: Structure, center_frac_coords: Sequence[float], radius: float
) -> list[int]:
    """Indices of every site within ``radius`` (Angstrom) of
    ``center_frac_coords`` (fractional), correctly accounting for periodic
    images -- e.g. a defect near a cell edge whose neighbourhood wraps
    around to the opposite face.

    A thin wrapper around ``Structure.get_sites_in_sphere``, which already
    does the periodic-image lattice search (rather than re-implementing
    it); this just converts the fractional centre to Cartesian and
    deduplicates by site index (a small enough cell/large enough radius can
    have more than one periodic image of the same atom inside the sphere,
    which should only count once for e.g. ``phonons.localization_ratio``'s
    ``atom_indices``).

    Typical use: ``sites_within(structure, defect_site.frac_coords, 5.0)``
    to get the "defect neighbourhood" atom_indices for
    ``phonons.localization_ratio``.
    """
    center_cart = structure.lattice.get_cartesian_coords(center_frac_coords)
    neighbors = structure.get_sites_in_sphere(center_cart, radius, include_index=True)
    return sorted({int(n.index) for n in neighbors})


def distance_table(
    structure: Structure,
    center_frac_coords: Sequence[float],
    site_indices: Sequence[int],
    species: Sequence[str | None],
    values: Sequence[float],
    value_key: str = "value",
) -> list[dict]:
    """Generic per-site (distance-to-a-point, value) table -- the shared
    geometry/assembly core of every technique's "value vs.
    distance-to-defect" view (``nmr.shifts_vs_distance``,
    ``xps.shifts_vs_distance``): each technique computes its own
    referenced values (``nmr.nmr_shifts``, ``xps.core_level_shifts``, ...,
    different physics, different units, different sign conventions) and
    hands them to this function just for the distance lookup, NaN-dropping
    and sorting, so that bookkeeping exists in exactly one place rather
    than once per technique.

    Distance is the minimum-image (periodic) distance from
    ``center_frac_coords`` to each site (``Lattice.get_distance_and_image``
    ), so a defect near a cell edge is handled correctly. Rows with a
    non-finite ``value`` (NaN -- a site the technique couldn't compute a
    value for) are dropped. Returned rows are sorted by distance.

    Parameters
    ----------
    structure
        Must be indexable consistently with ``site_indices`` (i.e.
        ``structure[idx]`` is the right atom for each ``idx``).
    center_frac_coords
        Fractional coordinates of the reference point (usually a defect
        site).
    site_indices, species, values
        Parallel sequences, one entry per site: ``structure`` index,
        species label (may be ``None``), and the per-site scalar to report
        (already referenced/shifted by the caller -- this function does no
        physics, only geometry and bookkeeping).
    value_key
        Key name used for ``values`` in each returned row dict (e.g.
        ``"shift_ppm"``, ``"shift_eV"``) -- lets each technique keep its
        own, unit-bearing key name rather than a generic "value" every
        caller has to remember to rename downstream.

    Returns
    -------
    List of dicts: ``{"site_index", "species", "distance_ang", value_key}``.
    """
    if not (len(site_indices) == len(species) == len(values)):
        raise ValueError(
            f"site_indices ({len(site_indices)}), species ({len(species)}) "
            f"and values ({len(values)}) must have the same length"
        )
    center = np.asarray(center_frac_coords, dtype=float)
    rows = []
    for idx, sp, val in zip(site_indices, species, values):
        if not np.isfinite(val):
            continue
        site = structure[idx]
        distance, _ = structure.lattice.get_distance_and_image(center, site.frac_coords)
        rows.append(
            {
                "site_index": int(idx),
                "species": sp,
                "distance_ang": float(distance),
                value_key: float(val),
            }
        )
    rows.sort(key=lambda r: r["distance_ang"])
    return rows


def neighbour_shells(
    structure: Structure,
    site_index: int,
    r_max: float = 6.0,
    tol: float = 0.05,
) -> list[dict]:
    """Coordination shells around ``site_index``: the distances an EXAFS
    R-space plot's peaks should be attributed to.

    Periodic images included (``Structure.get_neighbors``), neighbours
    grouped into shells by distance within ``tol`` and split by species,
    since two different scatterers at the same distance are two different
    EXAFS contributions (different backscattering amplitude and phase),
    not one shell of ``N`` atoms.

    Parameters
    ----------
    structure
        The relaxed structure the FEFF cluster was cut from -- the same
        one passed to ``xas.generate_xas_calculation``, so the shells
        reported here are the ones the calculation actually saw.
    site_index
        The absorbing site.
    r_max
        Farthest shell to report (Angstrom). Beyond ~6 A an EXAFS R-space
        peak is rarely assignable to a single shell anyway.
    tol
        Distances within this (Angstrom) are one shell.

    Returns
    -------
    ``[{"distance": float, "species": str, "count": int}, ...]``, sorted
    by distance. ``count`` is the coordination number of that shell --
    the quantity an EXAFS fit would return, listed here as what the
    *structure* says it should be.
    """
    if not 0 <= site_index < len(structure):
        raise IndexError(
            f"site_index {site_index} out of range for a {len(structure)}-site structure"
        )
    if r_max <= 0:
        raise ValueError(f"r_max must be positive, got {r_max}")

    neighbours = structure.get_neighbors(structure[site_index], r_max)
    by_species: dict[str, list[float]] = {}
    for neighbour in neighbours:
        by_species.setdefault(neighbour.specie.symbol, []).append(float(neighbour.nn_distance))

    shells: list[dict] = []
    for species, distances in by_species.items():
        for distance in sorted(distances):
            if shells and shells[-1]["species"] == species and distance - shells[-1]["distance"] <= tol:
                # Same shell: keep the first distance as the label and
                # count the atom (averaging would drift the label away
                # from any real interatomic distance).
                shells[-1]["count"] += 1
                continue
            shells.append({"distance": distance, "species": species, "count": 1})
    return sorted(shells, key=lambda shell: shell["distance"])
