"""Tests of doped_spectroscopy.phonons's mode-selection metrics
(participation_ratio, localization_ratio, sites_within) -- the building
blocks for raman.py's mode_filter. Deliberately does not need Phonopy (only
NumPy/pymatgen), unlike the rest of tests/test_phonons.py.
"""

from __future__ import annotations

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from doped_spectroscopy.phonons import (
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
