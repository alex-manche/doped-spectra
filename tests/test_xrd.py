"""X-ray and neutron powder diffraction (xrd.py): pymatgen's patterns
reproduced exactly, supercells, and the average crystal of a dilute
defect."""

from __future__ import annotations

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from doped_spectra import xrd

A = 6.5434  # the CdTe fixtures' lattice parameter, A


def _cdte(occupancy: float = 1.0) -> Structure:
    cd = {"Cd": occupancy} if occupancy < 1 else "Cd"
    return Structure.from_spacegroup("F-43m", Lattice.cubic(A), [cd, "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]])


def _primitive() -> Structure:
    return Structure(Lattice([[0, A / 2, A / 2], [A / 2, 0, A / 2], [A / 2, A / 2, 0]]),
                     ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]])


# ---------------------------------------------------------------------------
# Part 1: pymatgen reproduced
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("probe", ["xray", "neutron"])
@pytest.mark.parametrize("debye_waller", [None, {"Cd": 1.2, "Te": 0.8}])
@pytest.mark.parametrize("occupancy", [1.0, 0.97])
def test_bulk_cdte_is_pymatgens_pattern(probe, debye_waller, occupancy):
    from pymatgen.analysis.diffraction.neutron import NDCalculator
    from pymatgen.analysis.diffraction.xrd import XRDCalculator

    structure = _cdte(occupancy)
    calculator = (XRDCalculator if probe == "xray" else NDCalculator)(wavelength=1.54184,
                                                                        debye_waller_factors=debye_waller)
    reference = calculator.get_pattern(structure, scaled=False)
    pattern = xrd.powder_pattern(structure, wavelength="CuKa", probe=probe, debye_waller=debye_waller)
    assert pattern.positions == pytest.approx(np.asarray(reference.x), rel=1e-13)
    assert pattern.intensities == pytest.approx(np.asarray(reference.y), rel=1e-11)
    assert pattern.metadata["hkls"] == reference.hkls
    assert pattern.metadata["d_hkls_ang"] == pytest.approx(reference.d_hkls, rel=1e-13)
    assert pattern.kind == "xrd" and pattern.labels[0] == "(1 1 1)"


def test_a_hexagonal_cell_gets_four_indices_as_pymatgen_gives_them():
    from pymatgen.analysis.diffraction.xrd import XRDCalculator

    wurtzite = Structure.from_spacegroup("P6_3mc", Lattice.hexagonal(3.25, 5.21), ["Zn", "O"],
                                         [[1 / 3, 2 / 3, 0], [1 / 3, 2 / 3, 0.382]])
    reference = XRDCalculator().get_pattern(wurtzite, scaled=False)
    pattern = xrd.powder_pattern(wurtzite)
    assert pattern.intensities == pytest.approx(np.asarray(reference.y), rel=1e-11)
    assert pattern.metadata["hkls"] == reference.hkls


def test_a_pristine_supercell_is_its_primitive_cell_n_times_over():
    """F_super(M h) = n F_prim(h) at fundamental reflections and zero at the
    superlattice ones; the pattern is the primitive's, n^2 times stronger."""
    primitive = _primitive()
    matrix = np.array([[2, 0, 0], [0, 2, 0], [0, 0, 2]]) @ np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
    supercell = primitive.copy()
    supercell.make_supercell(matrix)
    n = len(supercell) // len(primitive)
    hkl_super, _ = xrd.reflections(supercell.lattice, xrd.wavelength_of("CuKa"))
    mask, hkl_bulk = xrd.fundamental_reflections(hkl_super, matrix)
    assert mask.any() and (~mask).any()
    f_super = xrd.structure_factors(supercell, hkl_super)
    assert f_super[mask] == pytest.approx(n * xrd.structure_factors(primitive, hkl_bulk[mask]), rel=1e-10)
    assert np.abs(f_super[~mask]).max() < 1e-9 * np.abs(f_super).max()
    a, b = xrd.powder_pattern(supercell), xrd.powder_pattern(primitive)
    assert a.positions == pytest.approx(b.positions, rel=1e-12)
    assert a.intensities == pytest.approx(n**2 * b.intensities, rel=1e-9)
