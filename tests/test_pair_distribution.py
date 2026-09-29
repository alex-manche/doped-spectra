import json

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from doped_spectra.pair_distribution import radial_distribution, average_radial_distribution


def cubic():
    return Structure(Lattice.cubic(3), ["Si"], [[0, 0, 0]])


def test_primitive_periodic_shells_and_supercell_invariance():
    s = cubic()
    a = radial_distribution(s, r_max=5, bin_size=.13)
    b = radial_distribution(s * [2, 2, 2], r_max=5, bin_size=.13)
    np.testing.assert_allclose(a.g_r, b.g_r)
    np.testing.assert_allclose(a.coordination, b.coordination)
    assert a.coordination[-1] == 18  # 6 axial + 12 face-diagonal neighbours
    assert a.coordination[np.searchsorted(a.bin_edges[1:], 3.2)] == 6
    assert a.bin_edges[-1] == 5
    shells = 4 * np.pi / 3 * np.diff(a.bin_edges**3)
    assert np.sum(a.g_r * shells / s.volume) == pytest.approx(18)


def test_same_species_partial_is_total_and_translation_invariant():
    s = cubic()
    a = radial_distribution(s, r_max=5)
    s.translate_sites([0], [.2, .6, .9])
    b = radial_distribution(s, r_max=5, species_pair=("Si", "Si"))
    np.testing.assert_allclose(a.g_r, b.g_r)


def test_unlike_species_coordination_and_weighted_average():
    s = Structure(Lattice.cubic(4), ["Cs", "Cl"], [[0, 0, 0], [.5, .5, .5]])
    a = radial_distribution(s, r_max=3.9, species_pair=("Cs", "Cl"))
    assert a.coordination[-1] == 8
    stretched = s.copy()
    stretched.scale_lattice(8**3)
    b = average_radial_distribution([s, stretched], [1, 3], r_max=3.9, species_pair=("Cs", "Cl"))
    np.testing.assert_allclose(b.g_r, a.g_r / 4)
    assert b.coordination[-1] == 2


@pytest.mark.parametrize("kwargs", [{"r_max": 0}, {"bin_size": -1}, {"r_max": np.nan},
                                    {"species_pair": ("Si", "O")}, {"species_pair": "Si"}])
def test_invalid_rdf_input(kwargs):
    with pytest.raises(ValueError):
        radial_distribution(cubic(), **kwargs)


def test_nonperiodic_and_disordered_rejected():
    slab = Structure(Lattice(np.eye(3) * 3, pbc=(True, True, False)), ["Si"], [[0, 0, 0]])
    with pytest.raises(ValueError, match="3D-periodic"):
        radial_distribution(slab)
    disordered = Structure(Lattice.cubic(3), [{"Si": .5, "Ge": .5}], [[0, 0, 0]])
    with pytest.raises(ValueError, match="ordered"):
        radial_distribution(disordered)


def test_rdf_cli(tmp_path):
    from doped_spectra.cli import main
    structure = tmp_path / "POSCAR"
    cubic().to(filename=structure, fmt="poscar")
    output = tmp_path / "rdf.json"
    assert main(["rdf", "--structure", str(structure), "--r-max", "5", "--output", str(output)]) == 0
    assert json.loads(output.read_text())["coordination"][-1] == 18
