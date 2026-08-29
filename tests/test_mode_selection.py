"""Tests of doped_spectroscopy.phonons's mode-selection metrics
(participation_ratio, localization_ratio, mode_character,
rank_modes_by_character) and doped_spectroscopy.geometry's generic
defect-geometry helpers (find_shortest_pair, sites_within, distance_table
-- nmr.py/xps.py's shifts_vs_distance both delegate to the latter) --
deliberately does not need Phonopy (only NumPy/pymatgen) *except* for the
one real-IR-fixture integration test at the end, which is individually
skipped if Phonopy/the fixture aren't available rather than gating the
whole file.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from doped_spectroscopy.geometry import distance_table, find_shortest_pair, sites_within
from doped_spectroscopy.phonons import (
    localization_ratio,
    mode_character,
    participation_ratio,
    rank_modes_by_character,
)

_REAL_IR_DIR = Path(__file__).parent / "data" / "CdTe_bulk_IR"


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


@pytest.fixture
def dimer_structure():
    # Two Te atoms 2.0 Ang apart along x, one Cd off to the side -- a
    # deliberately simple, hand-checkable geometry for stretch/bend tests,
    # not meant to be a physically relaxed CdTe defect cell.
    lattice = Lattice.cubic(10.0)
    return Structure(
        lattice, ["Te", "Te", "Cd"],
        [[0.4, 0.5, 0.5], [0.6, 0.5, 0.5], [0.0, 0.0, 0.0]],
    )


# ---------------------------------------------------------------------------
# mode_character
# ---------------------------------------------------------------------------


def test_mode_character_pure_stretch(dimer_structure):
    # The pair moves exactly opposite along the bond axis (x).
    eigendisplacement = np.zeros((3, 3))
    eigendisplacement[0] = [1.0, 0.0, 0.0]
    eigendisplacement[1] = [-1.0, 0.0, 0.0]

    character = mode_character(eigendisplacement, dimer_structure, [0, 1])
    assert character["stretch"] == pytest.approx(1.0)
    assert character["bend"] == pytest.approx(0.0)


def test_mode_character_pure_bend(dimer_structure):
    # The pair moves exactly opposite, but perpendicular to the bond axis.
    eigendisplacement = np.zeros((3, 3))
    eigendisplacement[0] = [0.0, 1.0, 0.0]
    eigendisplacement[1] = [0.0, -1.0, 0.0]

    character = mode_character(eigendisplacement, dimer_structure, [0, 1])
    assert character["stretch"] == pytest.approx(0.0)
    assert character["bend"] == pytest.approx(1.0)


def test_mode_character_rigid_translation_zero_stretch_and_bend(dimer_structure):
    # Every atom (including the pair) carries the *same* displacement --
    # no relative motion within the pair at all, so neither stretch nor
    # bend applies (not "all bend" -- see mode_character's docstring).
    eigendisplacement = np.full((3, 3), 0.3)

    character = mode_character(eigendisplacement, dimer_structure, [0, 1])
    assert character["stretch"] == 0.0
    assert character["bend"] == 0.0
    # But the pair still carries real weight: this is a translation of the
    # *whole* structure, so weight is just the pair's share of all atoms.
    assert character["weight"] == pytest.approx(2.0 / 3.0)


def test_mode_character_bounds_and_order_invariance(dimer_structure):
    rng = np.random.default_rng(0)
    for _ in range(20):
        eigendisplacement = rng.normal(size=(3, 3))
        c_ab = mode_character(eigendisplacement, dimer_structure, [0, 1])
        c_ba = mode_character(eigendisplacement, dimer_structure, [1, 0])

        assert 0.0 <= c_ab["weight"] <= 1.0
        assert 0.0 <= c_ab["stretch"] <= 1.0
        assert 0.0 <= c_ab["bend"] <= 1.0
        assert c_ab["stretch"] + c_ab["bend"] == pytest.approx(1.0)
        # Order of atom_indices must not matter (see docstring).
        assert c_ab["stretch"] == pytest.approx(c_ba["stretch"])
        assert c_ab["bend"] == pytest.approx(c_ba["bend"])
        assert c_ab["weight"] == pytest.approx(c_ba["weight"])


def test_mode_character_no_stretch_bend_for_non_pair(dimer_structure):
    eigendisplacement = np.random.default_rng(1).normal(size=(3, 3))
    character = mode_character(eigendisplacement, dimer_structure, [0])
    assert "weight" in character
    assert "stretch" not in character
    assert "bend" not in character


def test_mode_character_coincident_atoms_raises():
    lattice = Lattice.cubic(10.0)
    structure = Structure(lattice, ["Te", "Te"], [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]])
    eigendisplacement = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        mode_character(eigendisplacement, structure, [0, 1])


# ---------------------------------------------------------------------------
# rank_modes_by_character
# ---------------------------------------------------------------------------


def test_rank_modes_by_character_sorts_and_covers_every_mode(dimer_structure):
    stretch_eig = np.zeros((3, 3))
    stretch_eig[0] = [1.0, 0.0, 0.0]
    stretch_eig[1] = [-1.0, 0.0, 0.0]

    bend_eig = np.zeros((3, 3))
    bend_eig[0] = [0.0, 1.0, 0.0]
    bend_eig[1] = [0.0, -1.0, 0.0]

    translation_eig = np.full((3, 3), 0.3)

    freqs = np.array([50.0, 100.0, 150.0])
    # Deliberately NOT sorted by frequency in stretch order -- this is
    # exactly the "sorting by frequency picks the wrong modes" scenario
    # the module docstring is motivated by.
    eigs = np.stack([bend_eig, translation_eig, stretch_eig])

    table = rank_modes_by_character(freqs, eigs, dimer_structure, [0, 1], by="stretch")
    assert len(table) == 3  # every mode covered, not just a top-N by frequency
    assert [row["mode_index"] for row in table] == [2, 0, 1]  # stretch descending
    assert table[0]["stretch"] == pytest.approx(1.0)
    assert table[-1]["stretch"] == pytest.approx(0.0)
    assert all("participation_ratio" in row for row in table)


def test_rank_modes_by_character_by_weight_default(dimer_structure):
    eig_on_pair = np.zeros((3, 3))
    eig_on_pair[0] = [1.0, 0.0, 0.0]  # entirely on atom 0, which IS in the pair

    eig_off_pair = np.zeros((3, 3))
    eig_off_pair[2] = [1.0, 0.0, 0.0]  # entirely on atom 2, NOT in the pair

    freqs = np.array([10.0, 20.0])
    eigs = np.stack([eig_off_pair, eig_on_pair])

    table = rank_modes_by_character(freqs, eigs, dimer_structure, [0, 1])  # by="weight" default
    assert [row["mode_index"] for row in table] == [1, 0]
    assert table[0]["weight"] == pytest.approx(1.0)
    assert table[1]["weight"] == pytest.approx(0.0)


def test_rank_modes_by_character_invalid_by_raises(dimer_structure):
    freqs = np.array([10.0])
    eigs = np.zeros((1, 3, 3))
    with pytest.raises(ValueError, match="by"):
        rank_modes_by_character(freqs, eigs, dimer_structure, [0, 1], by="nonsense")


def test_rank_modes_by_character_stretch_requires_pair(dimer_structure):
    freqs = np.array([10.0])
    eigs = np.zeros((1, 3, 3))
    with pytest.raises(ValueError, match="pair"):
        rank_modes_by_character(freqs, eigs, dimer_structure, [0], by="stretch")


def test_rank_modes_by_character_mismatched_lengths_raises(dimer_structure):
    freqs = np.array([10.0, 20.0])
    eigs = np.zeros((1, 3, 3))
    with pytest.raises(ValueError, match="modes"):
        rank_modes_by_character(freqs, eigs, dimer_structure, [0, 1])


# ---------------------------------------------------------------------------
# find_shortest_pair
# ---------------------------------------------------------------------------


def test_find_shortest_pair_any_species(dimer_structure):
    i, j, d = find_shortest_pair(dimer_structure)
    assert {i, j} == {0, 1}  # the two Te atoms, 2.0 Ang apart, are closest
    assert d == pytest.approx(2.0)


def test_find_shortest_pair_same_species_filter(dimer_structure):
    i, j, d = find_shortest_pair(dimer_structure, species="Te")
    assert {i, j} == {0, 1}


def test_find_shortest_pair_species_pair_filter():
    lattice = Lattice.cubic(10.0)
    # Te-Te (2.0 Ang) is globally shorter than Cd-Cl (5.0 Ang) here -- the
    # species filter must still pick out Cd-Cl specifically, not just
    # happen to agree with the global minimum.
    structure = Structure(
        lattice, ["Cd", "Cl", "Te", "Te"],
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.4, 0.5, 0.5], [0.6, 0.5, 0.5]],
    )
    i, j, d = find_shortest_pair(structure, species=("Cd", "Cl"))
    assert {i, j} == {0, 1}
    assert d == pytest.approx(5.0)


def test_find_shortest_pair_no_match_raises(dimer_structure):
    with pytest.raises(ValueError):
        find_shortest_pair(dimer_structure, species="Cl")  # no Cl in this structure


def test_find_shortest_pair_invalid_species_sequence_raises(dimer_structure):
    with pytest.raises(ValueError):
        find_shortest_pair(dimer_structure, species=("Cd", "Cl", "Te"))


def test_find_shortest_pair_periodic_images():
    # Two atoms near opposite faces -- the shortest pair is only apparent
    # through the periodic boundary (mirrors test_sites_within_handles_
    # periodic_images's setup).
    lattice = Lattice.cubic(5.0)
    structure = Structure(
        lattice, ["H", "H", "H"], [[0.02, 0.5, 0.5], [0.5, 0.5, 0.5], [0.98, 0.5, 0.5]]
    )
    i, j, d = find_shortest_pair(structure)
    assert {i, j} == {0, 2}  # 0.04 * 5.0 = 0.2 Ang apart through the boundary
    assert d == pytest.approx(0.04 * 5.0)


def test_find_shortest_pair_too_few_sites_raises():
    structure = Structure(Lattice.cubic(5.0), ["H"], [[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        find_shortest_pair(structure)


# ---------------------------------------------------------------------------
# Real-data integration: tests/data/CdTe_bulk_IR/ (VASP 6.6.0, see
# tests/data/README.md). This is a *bulk* (defect-free) CdTe cell, so it
# cannot reproduce the v_Cd Te-Te dimer numbers that motivated this module
# (153.6/173.5/167.3 cm^-1) -- that dimer only exists in a *relaxed defect*
# supercell, which isn't among this project's current real-output fixtures
# (see the module docstring/README for what real data exists so far). What
# this test DOES check for free: the character-analysis pipeline runs
# end-to-end on real (not synthetic) frequencies/eigendisplacements and
# gives sane, correctly-bounded output for a real structure and a real
# (nearest-neighbour Cd-Te) atom pair.
# ---------------------------------------------------------------------------


def test_mode_character_real_ir_data_smoke(tmp_path):
    pytest.importorskip("phonopy")
    if not _REAL_IR_DIR.exists():
        pytest.skip(f"{_REAL_IR_DIR} not present")

    import shutil

    from doped_spectroscopy.ir import THZ_TO_CM1, parse_force_sets
    from doped_spectroscopy.phonons import phonopy_to_pmg

    # parse_force_sets writes a FORCE_SETS file into whatever directory
    # it's given -- work on a copy so the shared tests/data/ fixture is
    # never mutated by running this test (see tests/test_ir.py's own real-
    # data test for the same precaution).
    real_ir_copy = tmp_path / "CdTe_bulk_IR"
    shutil.copytree(_REAL_IR_DIR, real_ir_copy)

    phonon = parse_force_sets(real_ir_copy)
    phonon.run_qpoints([[0.0, 0.0, 0.0]], with_eigenvectors=True)
    freqs_cm1 = phonon.qpoints.frequencies[0] * THZ_TO_CM1
    evecs = phonon.qpoints.eigenvectors[0]  # (3*natoms, nmodes), mass-weighted

    masses = phonon.supercell.masses
    natoms = len(masses)
    nmodes = evecs.shape[1]
    eigendisplacements = np.empty((nmodes, natoms, 3))
    for j in range(nmodes):
        eigendisplacements[j] = (
            evecs[:, j].reshape(natoms, 3) / np.sqrt(masses)[:, None]
        ).real

    structure = phonopy_to_pmg(phonon.supercell)

    i, j, d = find_shortest_pair(structure)  # nearest-neighbour bond in bulk zinc-blende
    assert {structure[i].specie.symbol, structure[j].specie.symbol} == {"Cd", "Te"}
    assert 2.0 < d < 3.5  # sane zinc-blende Cd-Te bond length ballpark

    table = rank_modes_by_character(freqs_cm1, eigendisplacements, structure, [i, j], by="weight")
    assert len(table) == nmodes  # every mode covered, real data included
    for row in table:
        assert 0.0 <= row["weight"] <= 1.0
        assert 0.0 <= row["stretch"] <= 1.0
        assert 0.0 <= row["bend"] <= 1.0
        total = row["stretch"] + row["bend"]
        # Exactly 1 (real relative motion) or exactly 0 (the degenerate
        # no-relative-motion case) -- see mode_character's docstring.
        assert total == pytest.approx(0.0, abs=1e-6) or total == pytest.approx(1.0, abs=1e-6)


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
