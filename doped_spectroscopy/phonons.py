"""Generic pymatgen-flavoured glue shared across techniques -- originally
just the Phonopy <-> pymatgen conversion (hence the module name), now also
home to a couple of technique-agnostic defect-geometry helpers used well
beyond the phonon-based techniques (``sites_within`` is used by
``nmr.py``/``xas.py``/``xps.py``, none of which touch Phonopy at all).

This module deliberately holds *no* per-technique workflow logic
(displacement generation, force parsing, referencing, ...) -- what's here
are the couple of things that need to stay byte-identical across every
technique that needs them:

- ``pmg_to_phonopy`` / ``phonopy_to_pmg``: structure conversion. Thin
  wrappers around ``pymatgen.io.phonopy`` rather than a hand-rolled
  ``PhonopyAtoms(...)`` construction, so site properties/oxidation states
  etc. are handled the same way pymatgen handles them everywhere else in
  this package. Phonon-technique-specific (``ir.py``/``raman.py``).
- ``THZ_TO_CM1``: frequency unit conversion. Phonon-technique-specific.
- ``localization_ratio`` / ``participation_ratio`` / ``sites_within``: mode
  -selection metrics. A low-symmetry defect supercell can have hundreds of
  Gamma-point modes; ``raman.py``'s ``mode_filter`` hook is how callers cut
  that down to a tractable number of LEPSILON calculations, and these three
  are the building blocks for the standard "frequency window + defect
  localisation" cut (see ``raman.generate_raman_displacements``'s
  docstring for a worked example). ``sites_within`` alone is also the
  "which sites count as far-from-the-defect" building block for every
  technique's internal/self-referencing mode (``nmr.nmr_shifts``,
  ``xps.core_level_shifts``, ...), independently of phonons.
- ``distance_table``: the shared core of every technique's "value vs.
  distance-to-defect" table (``nmr.shifts_vs_distance``,
  ``xps.shifts_vs_distance``, ...) -- geometry and table assembly only,
  factored out so each technique supplies just its own referencing logic
  (``nmr.nmr_shifts``, ``xps.core_level_shifts``) on top rather than
  reimplementing the distance/sorting/NaN-dropping bookkeeping.

pymatgen is a hard dependency of this package but Phonopy is only pulled
in by the ``phonons`` extra, so (like ``ir.py``) the Phonopy side of the
conversion is imported lazily, inside the function bodies — importing this
module must not itself require Phonopy to be installed. Everything else
here (mode-selection metrics, ``sites_within``, ``distance_table``) needs
neither Phonopy nor any other optional dependency: plain NumPy/pymatgen
array/geometry maths.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np
from pymatgen.core import Structure

if TYPE_CHECKING:
    from phonopy.structure.atoms import PhonopyAtoms

__all__ = [
    "pmg_to_phonopy",
    "phonopy_to_pmg",
    "THZ_TO_CM1",
    "localization_ratio",
    "participation_ratio",
    "sites_within",
    "distance_table",
]

# 1 THz -> cm^-1, i.e. 1e10 / c with c in cm/s (CODATA-2018 speed of light).
# Matches phonopy.physical_units.get_physical_units().THzToCm; hardcoded
# (rather than resolved through Phonopy at import time) so this stays a
# plain numeric constant importable without the ``phonons`` extra -- see
# tests/test_phonons.py for a check that it hasn't drifted from Phonopy's
# own value.
THZ_TO_CM1 = 33.3564095198152


def pmg_to_phonopy(structure: Structure) -> "PhonopyAtoms":
    """Convert a pymatgen ``Structure`` to a Phonopy ``PhonopyAtoms``."""
    from pymatgen.io.phonopy import get_phonopy_structure

    return get_phonopy_structure(structure)


def phonopy_to_pmg(atoms: "PhonopyAtoms") -> Structure:
    """Convert a Phonopy ``PhonopyAtoms`` back to a pymatgen ``Structure``."""
    from pymatgen.io.phonopy import get_pmg_structure

    return get_pmg_structure(atoms)


def _per_atom_weights(eigendisplacement: np.ndarray) -> np.ndarray:
    """(natoms,) squared Cartesian norm of each atom's eigendisplacement
    vector -- the per-atom "weight" both metrics below are built from."""
    eigendisplacement = np.asarray(eigendisplacement, dtype=float)
    if eigendisplacement.ndim != 2 or eigendisplacement.shape[1] != 3:
        raise ValueError(
            f"eigendisplacement must be (natoms, 3), got shape "
            f"{eigendisplacement.shape}"
        )
    return np.sum(eigendisplacement**2, axis=-1)


def participation_ratio(eigendisplacement: np.ndarray) -> float:
    """Inverse participation ratio of a mode, a measure of how many atoms
    its eigendisplacement is spread over.

    PR = (sum_i w_i)^2 / (N * sum_i w_i^2), with w_i = |eigendisplacement_i|^2
    the per-atom squared displacement norm and N the number of atoms.

    Ranges from ``1/N`` (all the displacement on a single atom -- a
    maximally localised mode) to ``1`` (equal weight on every atom -- a
    maximally delocalised/uniform mode); see e.g. Bell & Dean's usage of
    the same quantity for vibrational modes in disordered solids.

    Does not require a ``structure`` or any notion of "defect site" --
    unlike ``localization_ratio``, it's a property of the eigendisplacement
    alone. Useful as a first, cheap filter (weed out extended, bulk-like
    modes) before a more targeted ``localization_ratio`` cut.
    """
    weights = _per_atom_weights(eigendisplacement)
    total = weights.sum()
    if total <= 0.0:
        raise ValueError("eigendisplacement has zero norm")
    n = len(weights)
    return float(total**2 / (n * np.sum(weights**2)))


def localization_ratio(
    eigendisplacement: np.ndarray, atom_indices: Sequence[int]
) -> float:
    """Fraction of a mode's total (squared) eigendisplacement norm carried
    by ``atom_indices`` -- e.g. the atoms within some radius of a defect
    (see ``sites_within``).

    ratio = sum_{i in atom_indices} w_i / sum_{all i} w_i, with
    w_i = |eigendisplacement_i|^2.

    Ranges from ``0`` (none of the mode's amplitude is on those atoms) to
    ``1`` (``atom_indices`` covers every atom the mode moves, trivially
    including the case where it's literally every atom in the structure).
    Combine with a frequency window to pick out defect-local vibrational
    modes without also having to identify them by eye.
    """
    weights = _per_atom_weights(eigendisplacement)
    total = weights.sum()
    if total <= 0.0:
        raise ValueError("eigendisplacement has zero norm")
    indices = np.asarray(list(atom_indices), dtype=int)
    if indices.size and (indices.min() < 0 or indices.max() >= len(weights)):
        raise ValueError(
            f"atom_indices out of range for {len(weights)} atoms: "
            f"{sorted(set(int(i) for i in indices if i < 0 or i >= len(weights)))}"
        )
    return float(weights[indices].sum() / total)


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
    which should only count once for e.g. ``localization_ratio``'s
    ``atom_indices``).

    Typical use: ``sites_within(structure, defect_site.frac_coords, 5.0)``
    to get the "defect neighbourhood" atom_indices for
    ``localization_ratio``.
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
