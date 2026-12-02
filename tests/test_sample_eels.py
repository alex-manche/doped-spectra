"""EELS of a doped sample: sum eps, then take the loss (sample.py, part 2b).

The toy dielectric functions are Lorentz oscillators,
eps(E) = eps_inf + sum_j f_j E_j^2 / (E_j^2 - E^2 - i g_j E)
(e.g. M. Fox, Optical Properties of Solids, ch. 2), written as GPAW-format
optical directories so the whole route runs: parse, excess, sum, loss.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from doped_spectra import optical, sample
from doped_spectra.defects_file import DarkState

ENERGIES = np.linspace(0.5, 12.0, 400)


def _lorentz(energies, eps_inf, oscillators):
    eps = np.full(energies.shape, eps_inf, dtype=complex)
    for centre, strength, width in oscillators:
        eps += strength * centre**2 / (centre**2 - energies**2 - 1j * width * energies)
    return eps


BULK_EPS = _lorentz(ENERGIES, 3.0, [(6.0, 8.0, 0.8)])
# The defect cell: the bulk plus a strong in-gap oscillator at 1.5 eV.
DEFECT_EPS = BULK_EPS + _lorentz(ENERGIES, 0.0, [(1.5, 2.0, 0.2)])


def _cell():
    from pymatgen.core import Lattice, Structure

    a = 5.43 / 2
    return Structure(Lattice([[0, a, a], [a, 0, a], [a, a, 0]]), ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]])


def _write(directory, eps):
    from test_optical_gpaw import export, setup

    setup(_cell(), directory)
    tensor = np.array([eps, eps, eps])
    export(directory, energy_eV=ENERGIES, eps_lfe_xyz=tensor, eps_no_lfe_xyz=tensor)


@pytest.fixture
def dirs(tmp_path):
    bulk, defect = tmp_path / "bulk", tmp_path / "defect"
    _write(bulk, BULK_EPS)
    _write(defect, DEFECT_EPS)
    return bulk, defect


def _state(concentration):
    return DarkState(name="X", concentration_cm3=concentration, dark={0: 1.0}, source="given")


def _summed(dirs, concentration):
    bulk_dir, defect_dir = dirs
    excess, bulk = sample.eels_excess(defect_dir, bulk_dir)
    with _quiet():  # the overlap warning at these deliberately high concentrations
        return sample.transformed(bulk, {"X": {0: excess}}, {"X": _state(concentration)}, "energy_loss")


class _quiet:
    def __enter__(self):
        import warnings

        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.simplefilter("ignore")

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)


def _analytic_loss(concentration):
    volume_cm3 = _cell().volume * 1e-24
    eps = BULK_EPS + concentration * volume_cm3 * (DEFECT_EPS - BULK_EPS)
    return -(1.0 / eps).imag


def test_loss_of_the_summed_lorentz_eps_is_the_analytic_one(dirs):
    """At N = 0.3 / V_cell: L = -Im(1/(eps_b + N V (eps_d - eps_b))), by hand."""
    concentration = 0.3 / (_cell().volume * 1e-24)
    result = _summed(dirs, concentration)
    np.testing.assert_allclose(result.sample.positions, ENERGIES)
    np.testing.assert_allclose(result.sample.intensities, _analytic_loss(concentration), rtol=1e-9, atol=1e-12)
    # Not the sum of losses: a sum of L itself would be a different curve.
    linear_in_loss = result.bulk.intensities + result.contributions["X, q = 0"].intensities
    assert np.max(np.abs(linear_in_loss - result.sample.intensities)) > 1e-3


def test_non_additivity_is_large_for_a_strong_defect_and_vanishes_with_n(dirs):
    per_cell = 1.0 / (_cell().volume * 1e-24)
    strong = _summed(dirs, 0.3 * per_cell)
    expected = (strong.sample.intensities - strong.bulk.intensities
                - strong.contributions["X, q = 0"].intensities)
    np.testing.assert_allclose(strong.non_additivity.intensities, expected, atol=1e-14)
    assert strong.checks["non_additivity"]["max_abs"] > 1e-2
    assert strong.checks["non_additivity"]["relative_to_defect_signal"] > 0.1
    sizes = [_summed(dirs, x * per_cell).checks["non_additivity"]["max_abs"] for x in (1e-2, 1e-4, 1e-6)]
    assert sizes[0] > sizes[1] > sizes[2]
    assert sizes[2] < 1e-5 * strong.checks["non_additivity"]["max_abs"]
    # First order in N: a hundredth of the concentration, a hundredth of it.
    assert sizes[1] / sizes[2] == pytest.approx(100.0, rel=1e-2)


def test_scale_zero_gives_the_bulk_loss(dirs):
    bulk_dir, _ = dirs
    result = _summed(dirs, 0.0)
    reference = optical.energy_loss_function(optical.parse_optical_calculation(bulk_dir))
    np.testing.assert_allclose(result.sample.intensities, reference.intensities, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(result.sample.intensities, -(1.0 / BULK_EPS).imag, rtol=1e-12)
    assert result.checks["non_additivity"]["max_abs"] == 0.0


def test_no_real_part_is_refused(tmp_path):
    bulk, defect = tmp_path / "bulk", tmp_path / "defect"
    _write(bulk, 1j * BULK_EPS.imag)  # eps2 only: an IMAGINARY block and no REAL one
    _write(defect, DEFECT_EPS)
    with pytest.raises(ValueError, match="no real part"):
        sample.eels_excess(defect, bulk)


def test_spec_sample_eels(dirs, tmp_path):
    from doped_spectra import cli

    bulk_dir, defect_dir = dirs
    concentration = 0.2 / (_cell().volume * 1e-24)
    path = tmp_path / "defects.yaml"
    path.write_text(json.dumps({"defects": {"X": {"concentration": concentration, "dark_charge": 0,
                                                  "dirs": {0: str(defect_dir)}}}}))
    out = tmp_path / "out"
    run = ["sample", "--technique", "eels", "--bulk", str(bulk_dir), "--defects", str(path), "--output-dir", str(out)]
    with _quiet():
        assert cli.main(run) == 0
    data = json.loads((out / "sample_eels.json").read_text())
    np.testing.assert_allclose(data["intensities"], _analytic_loss(concentration), rtol=1e-9, atol=1e-12)
    assert data["metadata"]["transform"] == "energy_loss"
    assert data["metadata"]["checks"]["non_additivity"]["max_abs"] > 0
    assert cli.main([*run, "--linewidth", "5"]) == 2  # not an EELS flag
