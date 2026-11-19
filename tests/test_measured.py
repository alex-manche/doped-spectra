"""Tests for doped_spectra.measured: reading a measured spectrum from a CSV
and its YAML sidecar.

Every file here is synthetic and written in tmp_path: no digitised
literature data are kept in the repository.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from scipy.integrate import trapezoid
import yaml

from doped_spectra.core import Spectrum
from doped_spectra.measured import MeasuredDataError, convert_x, read_measured

HC_EV_NM = 1239.8419843320026  # h c / e in eV nm, exact in SI since 2019


def _sidecar(tmp_path, rows, *, name="data", header="energy,mu", **overrides):
    """Write ``name.csv`` and ``name.yaml``; ``overrides`` replace top-level
    sidecar keys (None removes one)."""
    csv = tmp_path / f"{name}.csv"
    lines = ([header] if header else []) + [",".join(str(v) for v in row) for row in rows]
    csv.write_text("\n".join(lines) + "\n")
    sidecar = {
        "file": csv.name,
        "technique": "xas",
        "x": {"column": "energy", "units": "eV"},
        "y": {"column": "mu", "units": "arb", "quantity": "normalised absorption"},
        "source": {"reference": "Synthetic, this test", "doi": None, "figure": None, "digitised": False},
        "conditions": {"temperature_K": 300},
    }
    for key, value in overrides.items():
        if value is None:
            sidecar.pop(key)
        else:
            sidecar[key] = value
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(sidecar))
    return path


ROWS = [(7110.0, 0.1), (7112.0, 0.5), (7114.0, 1.2), (7116.0, 1.0)]


def test_reads_a_spectrum_with_its_source_conditions_and_hash(tmp_path):
    path = _sidecar(tmp_path, ROWS)
    spectrum = read_measured(path)

    assert isinstance(spectrum, Spectrum)
    assert spectrum.kind == "xas" and spectrum.units == "eV" and spectrum.is_stick is False
    np.testing.assert_array_equal(spectrum.positions, [r[0] for r in ROWS])
    np.testing.assert_array_equal(spectrum.intensities, [r[1] for r in ROWS])
    md = spectrum.metadata
    assert md["measured"] is True and md["role"] == "sample"
    assert md["file_sha256"] == hashlib.sha256((tmp_path / "data.csv").read_bytes()).hexdigest()
    assert md["source"]["reference"] == "Synthetic, this test"
    assert md["conditions"] == {"temperature_K": 300}
    assert md["intensity_units"] == "arb" and md["quantity"] == "normalised absorption"
    assert md["x_conversion"] == "none"


def test_the_hash_changes_with_one_digit(tmp_path):
    first = read_measured(_sidecar(tmp_path, ROWS)).metadata["file_sha256"]
    changed = [*ROWS[:-1], (7116.0, 1.01)]
    assert read_measured(_sidecar(tmp_path, changed)).metadata["file_sha256"] != first


def test_rows_are_sorted_by_x_not_reordered_silently_wrong(tmp_path):
    path = _sidecar(tmp_path, [ROWS[2], ROWS[0], ROWS[3], ROWS[1]])
    spectrum = read_measured(path)
    np.testing.assert_array_equal(spectrum.positions, [r[0] for r in ROWS])
    np.testing.assert_array_equal(spectrum.intensities, [r[1] for r in ROWS])


def test_a_digitisers_headerless_file_by_column_index_with_comments(tmp_path):
    csv = tmp_path / "wpd.csv"
    csv.write_text("# WebPlotDigitizer export\n" + "\n".join(f"{x},{y}" for x, y in ROWS) + "\n")
    path = _sidecar(tmp_path, ROWS, x={"column": 0, "units": "eV"},
                    y={"column": 1, "units": "arb", "quantity": "absorption"},
                    source={"reference": "Synthetic", "doi": "10.0000/none", "figure": "Fig. 1", "digitised": True})
    data = yaml.safe_load(path.read_text())
    data["file"] = csv.name
    path.write_text(yaml.safe_dump(data))
    spectrum = read_measured(path)
    np.testing.assert_array_equal(spectrum.positions, [r[0] for r in ROWS])


def test_a_column_name_without_a_header_is_refused(tmp_path):
    path = _sidecar(tmp_path, ROWS, header=None)
    with pytest.raises(MeasuredDataError, match="no header"):
        read_measured(path)


def test_an_absent_column_is_refused_naming_those_there_are(tmp_path):
    path = _sidecar(tmp_path, ROWS, y={"column": "absorbance", "units": "arb", "quantity": "absorbance"})
    with pytest.raises(MeasuredDataError, match="'absorbance'.*energy.*mu"):
        read_measured(path)


@pytest.mark.parametrize("units", [None, "", "electronvolts", "furlong"])
def test_missing_or_unknown_x_units_are_refused(tmp_path, units):
    x = {"column": "energy"} if units is None else {"column": "energy", "units": units}
    with pytest.raises(MeasuredDataError, match="units"):
        read_measured(_sidecar(tmp_path, ROWS, x=x))


@pytest.mark.parametrize("units", [None, "", "smoots"])
def test_missing_or_unknown_y_units_are_refused(tmp_path, units):
    y = {"column": "mu", "quantity": "absorption"}
    if units is not None:
        y["units"] = units
    with pytest.raises(MeasuredDataError, match="units"):
        read_measured(_sidecar(tmp_path, ROWS, y=y))


def test_a_missing_quantity_is_refused(tmp_path):
    with pytest.raises(MeasuredDataError, match="quantity"):
        read_measured(_sidecar(tmp_path, ROWS, y={"column": "mu", "units": "arb"}))


def test_x_units_that_do_not_fit_the_technique_are_refused(tmp_path):
    with pytest.raises(MeasuredDataError, match="ppm.*xas"):
        read_measured(_sidecar(tmp_path, ROWS, x={"column": "energy", "units": "ppm"}))


@pytest.mark.parametrize("key", ["file", "technique", "x", "y", "source", "conditions"])
def test_every_required_key_is_required(tmp_path, key):
    with pytest.raises(MeasuredDataError, match=key):
        read_measured(_sidecar(tmp_path, ROWS, **{key: None}))


@pytest.mark.parametrize("key", ["reference", "doi", "figure", "digitised"])
def test_every_source_key_is_required(tmp_path, key):
    source = {"reference": "Synthetic", "doi": None, "figure": None, "digitised": False}
    source.pop(key)
    with pytest.raises(MeasuredDataError, match=key):
        read_measured(_sidecar(tmp_path, ROWS, source=source))


def test_digitised_data_must_name_the_figure(tmp_path):
    source = {"reference": "Synthetic", "doi": "10.0000/none", "figure": None, "digitised": True}
    with pytest.raises(MeasuredDataError, match="figure"):
        read_measured(_sidecar(tmp_path, ROWS, source=source))


def test_an_unknown_key_is_refused_not_ignored(tmp_path):
    with pytest.raises(MeasuredDataError, match="smoothing"):
        read_measured(_sidecar(tmp_path, ROWS, smoothing=3))


def test_a_technique_without_a_spectrum_kind_is_refused(tmp_path):
    with pytest.raises(MeasuredDataError, match="mossbauer.*xas"):
        read_measured(_sidecar(tmp_path, ROWS, technique="mossbauer"))


@pytest.mark.parametrize("bad, match", [("", "empty"), ("abc", "not a number"), ("nan", "not finite")])
def test_a_bad_cell_is_refused_with_its_line(tmp_path, bad, match):
    rows = [*ROWS[:2], (7113.0, bad), *ROWS[2:]]
    with pytest.raises(MeasuredDataError, match=f"line 4.*{match}"):
        read_measured(_sidecar(tmp_path, rows))


def test_a_repeated_x_is_refused_not_averaged(tmp_path):
    with pytest.raises(MeasuredDataError, match="repeated"):
        read_measured(_sidecar(tmp_path, [*ROWS, (7112.0, 0.6)]))


def test_fewer_than_two_points_are_refused(tmp_path):
    with pytest.raises(MeasuredDataError, match="two"):
        read_measured(_sidecar(tmp_path, ROWS[:1]))


def test_meV_to_eV_and_cm1_to_eV_are_exact(tmp_path):
    rows = [(100.0, 1.0), (200.0, 2.0)]
    mev = _sidecar(tmp_path, rows, name="mev", technique="optical", x={"column": "energy", "units": "meV"},
                   y={"column": "mu", "units": "cm-1", "quantity": "absorption coefficient", "per_x": False})
    spectrum = read_measured(mev, x_units="eV")
    np.testing.assert_allclose(spectrum.positions, [0.1, 0.2], rtol=1e-15)
    np.testing.assert_array_equal(spectrum.intensities, [1.0, 2.0])
    assert spectrum.metadata["x_conversion"] == "linear"

    wn = _sidecar(tmp_path, rows, name="wn", technique="ir", x={"column": "energy", "units": "cm-1"},
                  y={"column": "mu", "units": "arb", "quantity": "absorbance", "per_x": False})
    np.testing.assert_allclose(read_measured(wn, x_units="eV").positions, np.array([100.0, 200.0]) * HC_EV_NM * 1e-7,
                               rtol=1e-15)


def test_wavelength_to_energy_keeps_the_values_or_the_area_as_stated(tmp_path):
    wavelengths = np.linspace(400.0, 800.0, 2001)
    band = np.exp(-0.5 * ((wavelengths - 600.0) / 30.0) ** 2)
    rows = list(zip(wavelengths, band))
    y = {"column": "mu", "units": "counts", "quantity": "PL intensity"}

    pointwise = read_measured(_sidecar(tmp_path, rows, name="a", technique="pl", header="energy,mu",
                                       x={"column": "energy", "units": "nm"}, y={**y, "per_x": False}),
                              x_units="eV")
    np.testing.assert_allclose(pointwise.positions, np.sort(HC_EV_NM / wavelengths), rtol=1e-15)
    np.testing.assert_allclose(pointwise.intensities, band[::-1], rtol=1e-15)
    assert pointwise.metadata["x_conversion"] == "reciprocal"

    density = read_measured(_sidecar(tmp_path, rows, name="b", technique="pl",
                                     x={"column": "energy", "units": "nm"}, y={**y, "per_x": True}),
                            x_units="eV")
    # A density per nm keeps its area per eV, so the band moves and reshapes.
    area_nm = trapezoid(band, wavelengths)
    np.testing.assert_allclose(trapezoid(density.intensities, density.positions), area_nm, rtol=1e-5)
    assert density.metadata["y_jacobian_applied"] is True


def test_a_conversion_needs_per_x_stated(tmp_path):
    path = _sidecar(tmp_path, [(500.0, 1.0), (600.0, 2.0)], technique="optical",
                    x={"column": "energy", "units": "nm"}, y={"column": "mu", "units": "arb", "quantity": "absorbance"})
    assert read_measured(path).units == "nm"
    with pytest.raises(MeasuredDataError, match="per_x"):
        read_measured(path, x_units="eV")


def test_a_wavelength_is_not_an_energy_off_a_photon_axis(tmp_path):
    path = _sidecar(tmp_path, [(500.0, 1.0), (600.0, 2.0)], technique="raman",
                    x={"column": "energy", "units": "nm"},
                    y={"column": "mu", "units": "arb", "quantity": "intensity", "per_x": False})
    with pytest.raises(MeasuredDataError, match="nm"):
        read_measured(path)


def test_a_conversion_between_dimensions_without_an_exact_factor_is_refused(tmp_path):
    path = _sidecar(tmp_path, ROWS, y={"column": "mu", "units": "arb", "quantity": "absorption", "per_x": False})
    with pytest.raises(MeasuredDataError, match="eV.*ppm"):
        read_measured(path, x_units="ppm")


def test_the_undoped_reference_is_read_alongside(tmp_path):
    reference = tmp_path / "undoped.csv"
    reference.write_text("energy,mu\n7110,0.1\n7112,0.4\n7114,1.1\n")
    path = _sidecar(tmp_path, ROWS, reference_file="undoped.csv")
    sample = read_measured(path)
    undoped = read_measured(path, reference=True)
    assert undoped.metadata["role"] == "reference"
    np.testing.assert_array_equal(undoped.intensities, [0.1, 0.4, 1.1])
    digest = hashlib.sha256(reference.read_bytes()).hexdigest()
    assert undoped.metadata["file_sha256"] == digest == sample.metadata["reference_file_sha256"]
    assert sample.metadata["source"] == undoped.metadata["source"]


def test_asking_for_a_reference_the_sidecar_lacks_is_refused(tmp_path):
    with pytest.raises(MeasuredDataError, match="reference_file"):
        read_measured(_sidecar(tmp_path, ROWS), reference=True)


def test_a_first_row_of_numbers_and_text_is_neither_header_nor_data(tmp_path):
    path = _sidecar(tmp_path, [("7108.0", "x"), *ROWS], header=None,
                    x={"column": 0, "units": "eV"}, y={"column": 1, "units": "arb", "quantity": "absorption"})
    with pytest.raises(MeasuredDataError, match="line 1.*mixes"):
        read_measured(path)


def test_a_wavelength_of_zero_is_refused_not_made_infinite():
    with pytest.raises(MeasuredDataError, match="positive"):
        convert_x([0.0, 500.0], "nm", "eV", kind="optical")


def test_convert_x_gives_the_jacobian_of_each_conversion():
    x, jacobian, how = convert_x([1.0, 2.0], "eV", "meV", kind="xps")
    np.testing.assert_allclose(x, [1000.0, 2000.0], rtol=1e-15)
    np.testing.assert_allclose(jacobian, 1e-3, rtol=1e-15)
    assert how == "linear"
    x, jacobian, how = convert_x([500.0], "nm", "cm-1", kind="optical")
    np.testing.assert_allclose(x, [20000.0], rtol=1e-14)
    np.testing.assert_allclose(jacobian, 500.0 / 20000.0, rtol=1e-14)
    assert how == "reciprocal"
