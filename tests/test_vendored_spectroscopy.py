"""Tests of the vendored Phonopy-Spectroscopy code itself (doped_spectroscopy.
_vendored.spectroscopy), independent of doped_spectroscopy.raman's wrappers.

These exist to (a) pin the numeric behaviour of the vendored maths against
known values, so a future re-vendor (see _vendored/README.md) that silently
changes behaviour gets caught, and (b) guard the relative-import adaptation
described there -- that vendored code resolves entirely within
doped_spectroscopy._vendored.spectroscopy and never accidentally binds to a
real, separately-installed "spectroscopy" (Phonopy-Spectroscopy) package.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from doped_spectroscopy._vendored.spectroscopy import (
    constants,
    ir,
    raman,
    units,
    utilities,
)


def test_no_absolute_spectroscopy_import():
    # If a relative import in the vendored code were ever reverted to an
    # absolute `from spectroscopy import ...`/`import spectroscopy`, and a
    # real Phonopy-Spectroscopy happened to be installed alongside (it is
    # *not* a dependency of doped-spectroscopy), that import would silently
    # bind to the wrong package instead of raising -- this would only be
    # caught by behavioural drift, not an ImportError. Since nothing here
    # is meant to ever import a top-level "spectroscopy" module, the
    # bare name must not appear in sys.modules after importing the
    # vendored subpackage.
    assert "spectroscopy" not in sys.modules


def test_utilities_eigenvectors_to_eigendisplacements():
    # Must be a (3N, N, 3) array (N=1 atom -> 3 modes here); eigenvector
    # (1, 0, 0) on the one atom (mass 4) -> dividing by sqrt(mass) gives 0.5.
    eigenvectors = np.array(
        [[[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]], [[0.0, 0.0, 1.0]]]
    )
    masses = [4.0]
    result = utilities.eigenvectors_to_eigendisplacements(eigenvectors, masses)
    np.testing.assert_allclose(result[0, 0], [0.5, 0.0, 0.0])
    np.testing.assert_allclose(result[1, 0], [0.0, 0.5, 0.0])
    np.testing.assert_allclose(result[2, 0], [0.0, 0.0, 0.5])


def test_raman_generate_displaced_structures_delta_q():
    lattice_vectors = np.eye(3) * 10.0
    symbols = ["A", "B"]
    positions = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]
    structure = (lattice_vectors, symbols, positions)

    eigendisplacement = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

    disp_steps, disp_structures, max_disps = raman.generate_displaced_structures(
        structure, eigendisplacement, 0.1, 2, step_type="delta_q"
    )

    assert disp_steps == [-0.1, 0.1]
    assert len(disp_structures) == 2
    # Atom 0 moves by disp_step along x (fractional, cell = 10 Ang cube ->
    # 0.1 Ang == 0.01 fractional); atom 1 (zero eigendisplacement) doesn't
    # move.
    _, _, frac_minus = disp_structures[0]
    _, _, frac_plus = disp_structures[1]
    np.testing.assert_allclose(frac_minus[0], [1.0 - 0.01, 0.0, 0.0])
    np.testing.assert_allclose(frac_plus[0], [0.01, 0.0, 0.0])
    np.testing.assert_allclose(frac_minus[1], [0.5, 0.5, 0.5])
    np.testing.assert_allclose(frac_plus[1], [0.5, 0.5, 0.5])
    assert max_disps == pytest.approx([-0.1, 0.1])


def test_raman_calculate_raman_activity_tensor_finite_difference():
    # d(eps)/dQ = D for a simple linear model eps(Q) = eps0 + Q * D.
    d = np.diag([1.0, 2.0, 3.0])
    q_disps = [-0.1, 0.1]
    eps_tensors = [np.eye(3) * 5.0 + q * d for q in q_disps]

    cell_volume = 100.0
    tensor = raman.calculate_raman_activity_tensor(
        eps_tensors, q_disps, cell_volume, "finite_difference"
    )
    expected = (cell_volume / (4.0 * np.pi)) * d
    np.testing.assert_allclose(tensor, expected)


def test_raman_scalar_average_raman_activity_tensor_isotropic():
    # A purely isotropic tensor has beta_squared = 0, so the scalar
    # intensity reduces to 45 * alpha^2.
    tensor = np.eye(3) * 2.0
    scalar = raman.scalar_average_raman_activity_tensor(tensor)
    assert scalar == pytest.approx(45.0 * 2.0**2)


def test_constants_and_units_smoke():
    assert constants.ZERO_TOLERANCE > 0
    assert units.get_frequency_unit_conversion_factor("thz", "inv_cm") == pytest.approx(
        units.THZ_TO_INV_CM
    )


def test_ir_calculate_ir_intensity_translation_is_silent():
    # Rigid translation with acoustic-sum-rule-obeying Born charges (same
    # physical case as doped_spectroscopy/tests/test_core.py's IR check)
    # must give zero intensity.
    disp = [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    bec = [np.eye(3), -np.eye(3)]
    assert ir.calculate_ir_intensity(disp, bec) == pytest.approx(0.0, abs=1e-12)
