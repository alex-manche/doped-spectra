import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from doped_spectra.diffraction import xrd_spectrum
from doped_spectra.ensemble import average_spectra


def cubic(a=3):
    return Structure(Lattice.cubic(a), ["Si"], [[0, 0, 0]])


def test_bragg_law_and_supercell_invariance():
    wavelength = 1.54
    a = xrd_spectrum(cubic(), wavelength=wavelength)
    assert a.positions[0] == pytest.approx(2 * np.degrees(np.arcsin(wavelength / 6)))
    b = xrd_spectrum(cubic() * [2, 2, 2], wavelength=wavelength)
    np.testing.assert_allclose(a.positions, b.positions)
    np.testing.assert_allclose(a.intensities, b.intensities, rtol=1e-10)
    assert a.kind == "xrd" and a.units == "degree" and a.is_stick


def test_xrd_ensemble_keeps_scale_and_checks_wavelength():
    a, b = xrd_spectrum(cubic()), xrd_spectrum(cubic(3.1))
    mixed = average_spectra([a, b], [1, 3])
    assert mixed.intensities.sum() == pytest.approx(.25 * a.intensities.sum() + .75 * b.intensities.sum())
    with pytest.raises(ValueError, match="wavelength"):
        average_spectra([a, xrd_spectrum(cubic(), wavelength="MoKa")], [1, 1])


def test_xrd_cli_and_plot(tmp_path):
    from doped_spectra.cli import main
    path = tmp_path / "POSCAR"
    cubic().to(filename=path, fmt="poscar")
    output, figure = tmp_path / "xrd.json", tmp_path / "xrd.png"
    assert main(["xrd", "calculate", "--structure", str(path), "--output", str(output)]) == 0
    assert main(["xrd", "plot", "--input", str(output), "--output", str(figure)]) == 0
    assert figure.stat().st_size > 1000
