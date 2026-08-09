import numpy as np
import pytest

from doped_spectroscopy.core import Spectrum
from doped_spectroscopy.ir import ir_spectrum_from_arrays


def test_spectrum_shape_mismatch():
    with pytest.raises(ValueError):
        Spectrum(np.zeros(3), np.zeros(2), kind="ir", units="cm-1")


def test_broadening_conserves_area_roughly():
    s = Spectrum(np.array([100.0]), np.array([2.0]), kind="ir", units="cm-1")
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
