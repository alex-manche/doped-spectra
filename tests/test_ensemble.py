import json

import numpy as np
import pytest

from doped_spectra.core import Spectrum
from doped_spectra.ensemble import average_spectra, boltzmann_weights, thermal_average_spectra


def sticks(x, y, **kwargs):
    return Spectrum(x, y, "ir", "cm-1", True, **kwargs)


def curve(x, y, **kwargs):
    return Spectrum(x, y, "tas", "eV", False, **kwargs)


def test_thermal_population_uses_total_energy_and_degeneracy():
    w = boltzmann_weights([0, .1], 300)
    assert w[1] == pytest.approx(.02046879, abs=1e-8)
    np.testing.assert_allclose(w, boltzmann_weights([-100, -99.9], 300))
    np.testing.assert_allclose(boltzmann_weights([0, 0], 300, degeneracies=[1, 3]), [.25, .75])
    np.testing.assert_allclose(boltzmann_weights([0, 1000], 1), [1, 0])


@pytest.mark.parametrize("energies,temperature,g", [
    ([], 300, None), ([np.nan], 300, None), ([[0]], 300, None),
    ([0], 0, None), ([0], -1, None), ([0], np.inf, None),
    ([0], np.nan, None), ([0, 1], 300, [1]), ([0], 300, [0]),
])
def test_bad_thermal_inputs(energies, temperature, g):
    with pytest.raises(ValueError):
        boltzmann_weights(energies, temperature, degeneracies=g)


def test_stick_average_preserves_line_strength_and_broadening_linearity():
    a = sticks([100, 200], [2, 4], labels=["a", "b"], metadata={"defect": "one", "nested": [1]})
    b = sticks([150], [10], labels=["c"])
    result = average_spectra([a, b], [1, 3])
    np.testing.assert_allclose(result.positions, [100, 150, 200])
    np.testing.assert_allclose(result.intensities, [.5, 7.5, 1])
    assert result.labels == ["a", "c", "b"]
    x = np.linspace(50, 250, 2000)
    expected = .25 * a.broadened(x=x, fwhm=3)[1] + .75 * b.broadened(x=x, fwhm=3)[1]
    np.testing.assert_allclose(result.broadened(x=x, fwhm=3)[1], expected)
    assert "defect" not in result.metadata
    result.metadata["ensemble"]["sources"][0]["nested"].append(2)
    assert a.metadata["nested"] == [1]
    np.testing.assert_allclose(a.intensities, [2, 4])


def test_continuous_average_preserves_signed_signal_without_peak_scaling():
    a = curve([0, 1, 2], [-10, 0, 10])
    b = curve([0, 2], [2, 6])
    with pytest.raises(ValueError, match="grids differ"):
        average_spectra([a, b], [1, 3])
    result = average_spectra([a, b], [1, 3], grid=[.5, 1, 1.5])
    np.testing.assert_allclose(result.intensities, [1, 3, 5])
    assert not result.is_stick
    with pytest.raises(ValueError, match="extrapolation"):
        average_spectra([a, b], [1, 1], grid=[-1, 1])


@pytest.mark.parametrize("weights", [[], [1], [0, 0], [-1, 2], [1, np.nan]])
def test_invalid_populations(weights):
    with pytest.raises(ValueError):
        average_spectra([sticks([1], [1]), sticks([2], [1])], weights)


def test_zero_weight_input_does_not_restrict_domain():
    result = average_spectra([curve([0, 2], [-1, 1]), curve([3, 4], [9, 9])], [1e300, 0])
    np.testing.assert_array_equal(result.intensities, [-1, 1])
    assert result.metadata["ensemble"]["weights"] == [1, 0]


def test_incompatible_quantities_and_units_and_alignment():
    a, b = curve([0, 1], [1, 2]), curve([0, 1], [1, 2])
    b.units = "nm"
    with pytest.raises(ValueError, match="units"):
        average_spectra([a, b], [1, 1])
    b.units = a.units
    b.metadata["quantity"] = "reflectivity"
    with pytest.raises(ValueError, match="quantity"):
        average_spectra([a, b], [1, 1])
    b.metadata.clear()
    a.kind = b.kind = "xas"
    with pytest.raises(ValueError, match="Align XAS"):
        average_spectra([a, b], [1, 1])
    a.metadata["aligned"] = b.metadata["aligned"] = True
    assert average_spectra([a, b], [1, 1]).metadata["aligned"]


@pytest.mark.parametrize("positions", [[0, 0], [1, 0], [0, np.inf]])
def test_bad_continuous_grid(positions):
    with pytest.raises(ValueError):
        average_spectra([curve(positions, [1, 2])], [1])


def test_thermal_average_records_physical_inputs():
    result = thermal_average_spectra([sticks([1], [4]), sticks([2], [8])],
                                     [0, 0], 500, degeneracies=[3, 1])
    np.testing.assert_allclose(result.intensities, [3, 2])
    md = result.metadata["ensemble"]
    assert md["energy_basis"] == "total_per_configuration"
    assert md["temperature_K"] == 500
    json.dumps(md)


def test_normalized_and_raw_spectra_cannot_be_mixed():
    raw = sticks([1], [10])
    with pytest.raises(ValueError, match="normalization"):
        average_spectra([raw, raw.normalised()], [1, 1])
    assert "normalization" not in raw.metadata


def test_exafs_must_be_averaged_before_magnitude_transform():
    transformed = Spectrum([0, 1], [1, 2], "exafs", "A", False, metadata={"space": "R"})
    with pytest.raises(ValueError, match="loses phase"):
        average_spectra([transformed], [1])


def test_nmr_validity_and_reference_are_preserved():
    nmr = Spectrum([0], [1], "nmr", "ppm", True,
                   metadata={"validity": "forced", "sigma_ref_ppm": 100})
    mean = average_spectra([nmr], [1])
    assert mean.metadata["validity"] == "forced"
    other = Spectrum([0], [1], "nmr", "ppm", True,
                     metadata={"validity": "forced", "sigma_ref_ppm": 200})
    with pytest.raises(ValueError, match="sigma_ref_ppm"):
        average_spectra([nmr, other], [1, 1])


def test_empty_and_mixed_representations_rejected():
    with pytest.raises(ValueError):
        average_spectra([], [])
    continuous = Spectrum([0, 1], [1, 2], "ir", "cm-1", False)
    with pytest.raises(ValueError, match="is_stick"):
        average_spectra([sticks([1], [1]), continuous], [1, 1])


def test_cli_requires_temperature_for_energies(tmp_path):
    from doped_spectra.cli import _write_spectrum_json, main
    path = tmp_path / "one.json"
    _write_spectrum_json(sticks([100], [1]), path)
    assert main(["ensemble", "--inputs", str(path), "--energies", "0", "--output", str(tmp_path / "out.json")]) == 2


def test_ensemble_cli_round_trip(tmp_path):
    from doped_spectra.cli import _write_spectrum_json, _read_spectrum_json, main
    paths = [tmp_path / "one.json", tmp_path / "two.json"]
    for path, strength in zip(paths, [2, 6]):
        _write_spectrum_json(sticks([100], [strength]), path)
    out = tmp_path / "mean.json"
    assert main(["ensemble", "--inputs", *map(str, paths), "--energies", "0", "0",
                 "--temperature", "300", "--output", str(out)]) == 0
    assert _read_spectrum_json(out).intensities.sum() == pytest.approx(4)
