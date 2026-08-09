import pytest
from pymatgen.core import Lattice, Structure

from doped_spectroscopy.inputs import xas_sch_incar
from doped_spectroscopy.xas import (
    inequivalent_absorber_sites,
    make_absorber_structure,
)


@pytest.fixture
def cdte():
    # Zinc-blende CdTe conventional cell
    return Structure.from_spacegroup(
        "F-43m",
        Lattice.cubic(6.48),
        ["Cd", "Te"],
        [[0, 0, 0], [0.25, 0.25, 0.25]],
    )


def test_inequivalent_sites_pristine(cdte):
    sites = inequivalent_absorber_sites(cdte, "Te")
    # All Te equivalent in pristine zinc-blende
    assert len(sites) == 1
    assert sites[0][1] == 4


def test_make_absorber_structure(cdte):
    reordered, idx = make_absorber_structure(cdte, 0)
    assert idx == len(cdte) - 1
    assert reordered[idx].specie.symbol == "Cd"
    assert len(reordered) == len(cdte)


def test_xas_incar_edge_validation(cdte):
    with pytest.raises(ValueError):
        xas_sch_incar("Te", cdte, site_index=4, edge="M5")
