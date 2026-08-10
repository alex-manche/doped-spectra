"""Tests of doped_spectroscopy.phonons's mode-selection metrics
(participation_ratio, localization_ratio, sites_within) and the generic
distance_table helper (nmr.py/xps.py's shifts_vs_distance both delegate to
it) -- deliberately does not need Phonopy (only NumPy/pymatgen), unlike the
rest of tests/test_phonons.py.
"""

from __future__ import annotations

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from doped_spectroscopy.phonons import (
    distance_table,
    localization_ratio,
    participation_ratio,
    sites_within,
)


def test_participation_ratio_uniform_mode():
    natoms = 10
    rng = np.random.default_rng(0)
    # Same per-atom magnitude for every atom (direction can vary -- PR only
    # depends on the per-atom norm), so every atom carries equal weight.
    directions = rng.normal(size=(natoms, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    eigendisplacement = directions * 0.3  # arbitrary common magnitude

    assert participation_ratio(eigendisplacement) == pytest.approx(1.0, rel=1e-10)


def test_participation_ratio_single_atom_mode():
    natoms = 12
    eigendisplacement = np.zeros((natoms, 3))
    eigendisplacement[3] = [1.0, 0.0, 0.0]  # all the displacement on atom 3

    assert participation_ratio(eigendisplacement) == pytest.approx(1.0 / natoms)


def test_participation_ratio_two_atoms_between_bounds():
    # Sanity check that a partially-localised mode falls strictly between
    # the single-atom (1/N) and uniform (1) limits.
    natoms = 8
    eigendisplacement = np.zeros((natoms, 3))
    eigendisplacement[0] = [1.0, 0.0, 0.0]
    eigendisplacement[1] = [1.0, 0.0, 0.0]

    pr = participation_ratio(eigendisplacement)
    assert 1.0 / natoms < pr < 1.0


def test_participation_ratio_zero_norm_raises():
    with pytest.raises(ValueError):
        participation_ratio(np.zeros((4, 3)))


def test_localization_ratio_full_coverage_is_one():
    natoms = 6
    rng = np.random.default_rng(1)
    eigendisplacement = rng.normal(size=(natoms, 3))

    assert localization_ratio(
        eigendisplacement, list(range(natoms))
    ) == pytest.approx(1.0)


def test_localization_ratio_partial_coverage():
    eigendisplacement = np.zeros((4, 3))
    eigendisplacement[0] = [1.0, 0.0, 0.0]  # weight 1
    eigendisplacement[1] = [1.0, 0.0, 0.0]  # weight 1
    eigendisplacement[2] = [0.0, 0.0, 0.0]  # weight 0
    eigendisplacement[3] = [np.sqrt(2.0), 0.0, 0.0]  # weight 2

    # Total weight = 1 + 1 + 0 + 2 = 4; atoms {0, 1} carry weight 2.
    assert localization_ratio(eigendisplacement, [0, 1]) == pytest.approx(0.5)
    assert localization_ratio(eigendisplacement, [3]) == pytest.approx(0.5)
    assert localization_ratio(eigendisplacement, [2]) == pytest.approx(0.0)


def test_localization_ratio_out_of_range_index_raises():
    eigendisplacement = np.ones((3, 3))
    with pytest.raises(ValueError):
        localization_ratio(eigendisplacement, [0, 5])


@pytest.fixture
def cdte():
    return Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )


def test_sites_within_basic(cdte):
    # The site at the origin should always find itself for any radius > 0.
    origin_index = next(i for i, s in enumerate(cdte) if np.allclose(s.frac_coords, 0))
    indices = sites_within(cdte, [0.0, 0.0, 0.0], radius=0.1)
    assert origin_index in indices


def test_sites_within_handles_periodic_images():
    # Two atoms near opposite faces of a cubic cell: 0.96 apart directly
    # (fractional), but only 0.04 apart (= 0.2 Ang) through the periodic
    # boundary -- a non-periodic-aware search would miss this.
    lattice = Lattice.cubic(5.0)
    structure = Structure(lattice, ["H", "H"], [[0.02, 0.5, 0.5], [0.5, 0.5, 0.5]])

    direct_distance = 0.96 * 5.0
    periodic_distance = 0.04 * 5.0
    assert periodic_distance < 1.0 < direct_distance  # sanity-check the setup

    indices = sites_within(structure, [0.98, 0.5, 0.5], radius=1.0)
    assert 0 in indices  # only reachable via the periodic image
    assert 1 not in indices  # 4.5 Ang away either direction -- correctly excluded


def test_sites_within_deduplicates_multiple_images():
    # A radius larger than half the cell can see more than one periodic
    # image of the same atom -- must still report each index once.
    lattice = Lattice.cubic(3.0)
    structure = Structure(lattice, ["H"], [[0.0, 0.0, 0.0]])

    indices = sites_within(structure, [0.0, 0.0, 0.0], radius=4.0)
    assert indices == [0]


def test_distance_table_basic(cdte):
    indices = list(range(len(cdte)))
    species = [s.specie.symbol for s in cdte]
    values = [float(i) for i in indices]  # arbitrary distinguishable values

    rows = distance_table(cdte, [0.0, 0.0, 0.0], indices, species, values, value_key="shift_xyz")
    assert len(rows) == len(cdte)
    assert all("shift_xyz" in r for r in rows)
    distances = [r["distance_ang"] for r in rows]
    assert distances == sorted(distances)
    # Cross-check against the lattice's own minimum-image distance directly.
    for row in rows:
        site = cdte[row["site_index"]]
        expected, _ = cdte.lattice.get_distance_and_image(np.array([0.0, 0.0, 0.0]), site.frac_coords)
        assert row["distance_ang"] == pytest.approx(expected)


def test_distance_table_drops_non_finite_values(cdte):
    indices = list(range(len(cdte)))
    species = [s.specie.symbol for s in cdte]
    values = [float("nan")] + [1.0] * (len(cdte) - 1)

    rows = distance_table(cdte, [0.0, 0.0, 0.0], indices, species, values)
    assert len(rows) == len(cdte) - 1
    assert 0 not in [r["site_index"] for r in rows]


def test_distance_table_mismatched_lengths_raises(cdte):
    with pytest.raises(ValueError, match="length"):
        distance_table(cdte, [0.0, 0.0, 0.0], [0, 1], ["Cd"], [1.0, 2.0])


def test_distance_table_periodic_images():
    # Same setup as test_sites_within_handles_periodic_images: an atom near
    # the opposite face of the cell that's actually close through the
    # periodic boundary must report the short (wrapped) distance.
    lattice = Lattice.cubic(5.0)
    structure = Structure(lattice, ["H", "H"], [[0.02, 0.5, 0.5], [0.5, 0.5, 0.5]])

    rows = distance_table(structure, [0.98, 0.5, 0.5], [0, 1], ["H", "H"], [1.0, 1.0])
    by_index = {r["site_index"]: r["distance_ang"] for r in rows}
    assert by_index[0] == pytest.approx(0.04 * 5.0)
    assert by_index[1] == pytest.approx(min(0.48, 0.52) * 5.0)
