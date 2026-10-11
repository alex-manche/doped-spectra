import warnings

import numpy as np
import pytest

from doped_spectra.core import Spectrum
from doped_spectra.ir import ir_spectrum_from_arrays


def test_spectrum_shape_mismatch():
    with pytest.raises(ValueError):
        Spectrum(np.zeros(3), np.zeros(2), kind="ir", units="cm-1", is_stick=True)


def test_broadening_conserves_area_roughly():
    s = Spectrum(np.array([100.0]), np.array([2.0]), kind="ir", units="cm-1", is_stick=True)
    x, y = s.broadened(fwhm=5.0, shape="gaussian", npts=8000)
    trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))
    assert trapezoid(y, x) == pytest.approx(2.0, rel=1e-3)


def test_ir_translation_gives_zero_intensity():
    # A rigid translation with acoustic-sum-rule-obeying Born charges must be
    # IR-silent: use two atoms with opposite Z*.
    natoms = 2
    disp = np.zeros((1, natoms, 3))
    disp[0, :, 0] = 1.0  # translation along x
    z = np.zeros((natoms, 3, 3))
    z[0] = np.eye(3)
    z[1] = -np.eye(3)
    spec = ir_spectrum_from_arrays(
        np.array([300.0]), disp, z, drop_below_cm1=0.0
    )
    assert spec.intensities[0] == pytest.approx(0.0, abs=1e-12)


def test_is_stick_is_required():
    with pytest.raises(TypeError):
        Spectrum(np.array([1.0]), np.array([1.0]), kind="ir", units="cm-1")  # type: ignore[call-arg]


def test_is_stick_survives_normalised_and_shifted():
    s = Spectrum(np.array([1.0, 2.0]), np.array([1.0, 2.0]), kind="xas", units="eV", is_stick=False)
    assert s.normalised().is_stick is False
    assert s.shifted(1.0).is_stick is False

    stick = Spectrum(np.array([1.0, 2.0]), np.array([1.0, 2.0]), kind="ir", units="cm-1", is_stick=True)
    assert stick.normalised().is_stick is True
    assert stick.shifted(1.0).is_stick is True


def test_normalised_scales_by_the_largest_magnitude_and_keeps_signs():
    """A bleach-only TAS spectrum has a maximum of 0. Dividing by the
    maximum used to hand it back unscaled, without a word."""
    bleach = Spectrum(np.array([1.0, 2.0, 3.0]), np.array([-4.0, -8.0, -2.0]), kind="tas", units="eV", is_stick=False)
    np.testing.assert_allclose(bleach.normalised().intensities, [-0.5, -1.0, -0.25])
    mixed = Spectrum(np.array([1.0, 2.0]), np.array([2.0, -4.0]), kind="tas", units="eV", is_stick=False)
    np.testing.assert_allclose(mixed.normalised().intensities, [0.5, -1.0])
    positive = Spectrum(np.array([1.0, 2.0]), np.array([1.0, 4.0]), kind="ir", units="cm-1", is_stick=True)
    np.testing.assert_allclose(positive.normalised().intensities, [0.25, 1.0])


def test_broadened_warns_on_non_stick_spectrum():
    s = Spectrum(np.linspace(-5, 5, 50), np.ones(50), kind="xas", units="eV", is_stick=False)
    with pytest.warns(UserWarning, match="non-stick"):
        s.broadened(fwhm=0.5)


def test_broadened_does_not_warn_on_stick_spectrum():
    s = Spectrum(np.array([100.0]), np.array([2.0]), kind="ir", units="cm-1", is_stick=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s.broadened(fwhm=5.0)
