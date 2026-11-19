"""Tests for doped_spectra.measured: reading a measured spectrum from a CSV
and its YAML sidecar, and comparing a computed spectrum with it by stated
rules.

Every file here is synthetic and written in tmp_path: no digitised
literature data are kept in the repository.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.special import erf
import yaml

from doped_spectra.core import Spectrum
from doped_spectra.measured import (
    EdgeWindows,
    MeasuredDataError,
    agreement,
    compare_parameters,
    convert_x,
    edge,
    read_measured,
    reference_peak,
)
from doped_spectra.sample import SampleSpectrum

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


# ---------------------------------------------------------------------------
# Alignment, normalisation and agreement: stated rules, nothing fitted
# ---------------------------------------------------------------------------

GRID = np.arange(50.0, 200.0 + 1e-9, 0.25)


def _bands(x, bands, kind="raman", units="cm-1", is_stick=False):
    """Gaussian bands (centre, height, sigma) on ``x``."""
    y = np.zeros_like(x, dtype=float)
    for centre, height, sigma in bands:
        y += height * np.exp(-0.5 * ((x - centre) / sigma) ** 2)
    return Spectrum(positions=x, intensities=y, kind=kind, units=units, is_stick=is_stick)


def _edge_spectrum(x, e0, height, offset):
    return Spectrum(positions=x, intensities=offset + height * 0.5 * (1 + erf((x - e0) / 2.0)), kind="xas",
                    units="eV", is_stick=False)


MEASURED = _bands(GRID, [(100.0, 1.0, 3.0), (150.0, 0.6, 3.0)])


def test_identical_spectra_agree_exactly():
    result = agreement(MEASURED, MEASURED, tolerance=1.0)
    for metrics in (result.aligned, result.zero_shift):
        assert metrics.pearson_r == pytest.approx(1.0) and metrics.nrms == pytest.approx(0.0, abs=1e-12)
        assert [p["measured"] for p in metrics.matched] == [100.0, 150.0]
        assert metrics.unmatched_computed == metrics.unmatched_measured == []
        assert metrics.coverage == 1.0


def test_the_stated_shift_is_used_as_given_and_zero_shift_is_reported_too():
    computed = _bands(GRID + 2.0, [(102.0, 1.0, 3.0), (152.0, 0.6, 3.0)])
    exact = agreement(computed, MEASURED, tolerance=0.5, alignment="shift", shift=-2.0)
    assert exact.alignment["shift"] == -2.0
    assert exact.aligned.nrms < 1e-9 and len(exact.aligned.matched) == 2
    # At zero shift the same computed spectrum misses both peaks by 2 cm-1.
    assert exact.zero_shift.shift == 0.0 and exact.zero_shift.matched == []
    assert len(exact.zero_shift.unmatched_computed) == len(exact.zero_shift.unmatched_measured) == 2
    assert exact.zero_shift.nrms > 0.05 and exact.zero_shift.pearson_r < exact.aligned.pearson_r

    # A worse stated shift is kept, not improved on.
    off = agreement(computed, MEASURED, tolerance=0.5, alignment="shift", shift=-1.5)
    assert off.alignment["shift"] == -1.5 and off.aligned.nrms > 0.01


def test_no_alignment_means_zero_shift_however_bad():
    computed = _bands(GRID, [(104.0, 1.0, 3.0), (154.0, 0.6, 3.0)])
    result = agreement(computed, MEASURED, tolerance=1.0)
    assert result.alignment == {"rule": "none", "shift": 0.0}
    assert result.aligned == result.zero_shift
    assert result.aligned.matched == []


def test_edge_half_step_aligns_edges_of_any_height_and_offset():
    measured = _edge_spectrum(np.arange(7050.0, 7200.0, 0.1), 7112.0, 1.0, 0.1)
    computed = _edge_spectrum(np.arange(7030.0, 7180.0, 0.05), 7100.3, 3.0, 0.5)
    windows = EdgeWindows(pre=(-40.0, -20.0), post=(20.0, 50.0))
    assert edge(measured, windows)["half_step"] == pytest.approx(7112.0, abs=1e-6)
    assert edge(computed, windows)["step"] == pytest.approx(3.0, rel=1e-9)

    result = agreement(computed, measured, tolerance=1.0, alignment="edge_half_step", edge_windows=windows,
                       normalisation="edge_step")
    assert result.alignment["shift"] == pytest.approx(11.7, abs=1e-6)
    assert result.normalisation["computed"]["scale"] == pytest.approx(3.0, rel=1e-9)
    assert result.normalisation["computed"]["offset"] == pytest.approx(0.5, abs=1e-9)
    assert result.aligned.nrms < 1e-4 and result.aligned.pearson_r > 0.99999
    assert result.zero_shift.nrms > 0.1


def test_an_edge_window_outside_the_spectrum_is_refused():
    measured = _edge_spectrum(np.arange(7100.0, 7130.0, 0.1), 7112.0, 1.0, 0.0)
    with pytest.raises(MeasuredDataError, match="pre-edge window"):
        edge(measured, EdgeWindows(pre=(-40.0, -20.0), post=(5.0, 10.0)))
    with pytest.raises(MeasuredDataError, match="below the edge"):
        EdgeWindows(pre=(-10.0, 5.0), post=(5.0, 10.0))


def test_reference_peak_aligns_a_host_line_found_on_each_axis():
    computed = _bands(GRID + 400.0, [(536.5, 1.0, 3.0), (586.5, 0.6, 3.0)])
    result = agreement(computed, MEASURED, tolerance=0.5, alignment="reference_peak", peak_window=(90.0, 110.0),
                       computed_peak_window=(526.0, 546.0))
    assert result.alignment["shift"] == pytest.approx(100.0 - 536.5)
    assert result.alignment["from"] == {"computed": "computed", "measured": "measured"}
    assert len(result.aligned.matched) == 2
    # At zero shift the two do not even overlap: no number is invented.
    assert result.zero_shift.points == 0 and result.zero_shift.pearson_r is None
    assert "overlap" in result.zero_shift.note


def test_a_highest_point_at_the_windows_edge_is_not_a_peak():
    with pytest.raises(MeasuredDataError, match="edge"):
        reference_peak(MEASURED, (60.0, 95.0))


@pytest.mark.parametrize("rule", ["max", "area"])
def test_max_and_area_take_out_an_overall_scale(rule):
    computed = _bands(GRID, [(100.0, 7.0, 3.0), (150.0, 4.2, 3.0)])
    assert agreement(computed, MEASURED, tolerance=1.0, normalisation=rule).aligned.nrms < 1e-12
    assert agreement(computed, MEASURED, tolerance=1.0, normalisation="none").aligned.nrms > 1.0


def test_host_peak_keeps_the_defect_to_host_ratio():
    measured = _bands(GRID, [(100.0, 10.0, 3.0), (150.0, 1.0, 3.0)])
    right = _bands(GRID, [(100.0, 5.0, 3.0), (150.0, 0.5, 3.0)])
    strong = _bands(GRID, [(100.0, 5.0, 3.0), (150.0, 1.5, 3.0)])
    kwargs = dict(tolerance=1.0, normalisation="host_peak", host_window=(90.0, 110.0))
    good = agreement(right, measured, **kwargs)
    assert good.normalisation["computed"]["scale"] == 5.0 and good.normalisation["measured"]["scale"] == 10.0
    assert good.aligned.nrms < 1e-12
    bad = agreement(strong, measured, **kwargs).aligned
    # A wide-range RMS dilutes a disagreement in one place; the largest
    # deviation and the matched heights do not.
    assert bad.nrms < 0.05
    assert bad.max_deviation == pytest.approx(0.2) and bad.max_deviation_at == 150.0
    defect = bad.matched[-1]
    assert defect["computed_height"] / defect["measured_height"] == pytest.approx(3.0)


def _difference_case(defect_height):
    host = [(100.0, 10.0, 3.0), (120.0, 2.0, 3.0)]
    undoped = _bands(GRID, host)
    doped = _bands(GRID, [*host, (150.0, 1.0, 3.0), (120.0, -0.5, 3.0)])
    bulk = _bands(GRID, [(100.0, 5.0, 3.0), (120.0, 1.0, 3.0)])
    sample = _bands(GRID, [(100.0, 5.0, 3.0), (120.0, 1.0, 3.0), (150.0, defect_height, 3.0),
                           (120.0, -0.25, 3.0)])
    return sample, bulk, doped, undoped


def test_difference_mode_compares_doped_minus_undoped_with_the_defect_signal():
    sample, bulk, doped, undoped = _difference_case(0.5)
    result = agreement(sample, doped, tolerance=1.0, mode="difference", computed_bulk=bulk,
                       measured_reference=undoped, normalisation="host_peak", host_window=(90.0, 110.0))
    assert result.normalisation["computed"]["from"] == "computed bulk"
    assert result.normalisation["measured"]["from"] == "undoped"
    assert result.aligned.pearson_r == pytest.approx(1.0) and result.aligned.nrms < 1e-12
    # The lost intensity at 120 is a trough, matched as one.
    assert [(p["measured"], p["sign"]) for p in result.aligned.matched] == [(120.0, -1), (150.0, 1)]


def test_a_defect_signal_three_times_too_strong_shows_though_r_stays_high():
    sample, bulk, doped, undoped = _difference_case(1.5)
    result = agreement(sample, doped, tolerance=1.0, mode="difference", computed_bulk=bulk,
                       measured_reference=undoped, normalisation="host_peak", host_window=(90.0, 110.0)).aligned
    assert result.pearson_r > 0.95
    # Measured difference: +0.1 at 150, -0.05 at 120 (range 0.15); computed +0.3 at 150.
    assert result.max_deviation == pytest.approx(0.2 / 0.15) and result.max_deviation_at == 150.0
    assert result.matched[-1]["computed_height"] == pytest.approx(3 * result.matched[-1]["measured_height"])


@pytest.mark.parametrize("rule", ["max", "area"])
def test_difference_mode_refuses_a_normalisation_that_erases_the_size(rule):
    sample, bulk, doped, undoped = _difference_case(0.5)
    with pytest.raises(MeasuredDataError, match="erase"):
        agreement(sample, doped, tolerance=1.0, mode="difference", computed_bulk=bulk, measured_reference=undoped,
                  normalisation=rule)


def test_difference_mode_needs_both_partners_and_direct_mode_takes_neither():
    sample, bulk, doped, undoped = _difference_case(0.5)
    with pytest.raises(MeasuredDataError, match="measured_reference"):
        agreement(sample, doped, tolerance=1.0, mode="difference", computed_bulk=bulk, normalisation="none")
    with pytest.raises(MeasuredDataError, match="difference"):
        agreement(sample, doped, tolerance=1.0, computed_bulk=bulk)


def test_a_sample_spectrum_supplies_its_own_bulk():
    sample, bulk, doped, undoped = _difference_case(0.5)
    combined = SampleSpectrum(sample=sample, bulk=bulk, contributions={}, excess={})
    kwargs = dict(tolerance=1.0, measured_reference=undoped, normalisation="host_peak", host_window=(90.0, 110.0))
    via_sample = agreement(combined, doped, mode="difference", **kwargs)
    explicit = agreement(sample, doped, mode="difference", computed_bulk=bulk, **kwargs)
    assert via_sample.as_dict() == explicit.as_dict()


def test_peaks_are_matched_one_to_one_closest_first():
    fine = np.arange(90.0, 110.0, 0.05)
    measured = _bands(fine, [(100.0, 1.0, 0.3)])
    computed = _bands(fine, [(99.0, 1.0, 0.3), (101.5, 1.0, 0.3)])
    result = agreement(computed, measured, tolerance=2.0).aligned
    assert [(p["computed"], p["measured"]) for p in result.matched] == [(pytest.approx(99.0), pytest.approx(100.0))]
    assert [p["x"] for p in result.unmatched_computed] == [pytest.approx(101.5)]


def test_the_prominence_is_stated_and_decides_what_counts_as_a_peak():
    measured = _bands(GRID, [(100.0, 1.0, 3.0), (150.0, 0.03, 3.0)])
    computed = _bands(GRID, [(100.0, 1.0, 3.0)])
    assert agreement(computed, measured, tolerance=1.0).aligned.unmatched_measured == []
    low = agreement(computed, measured, tolerance=1.0, prominence=0.01)
    assert low.peaks["prominence"] == 0.01
    assert [p["x"] for p in low.aligned.unmatched_measured] == [150.0]


def test_partial_coverage_is_recorded():
    computed = _bands(GRID[GRID <= 125.0], [(100.0, 1.0, 3.0)])
    result = agreement(computed, MEASURED, tolerance=1.0)
    assert result.aligned.coverage == pytest.approx(0.5, abs=0.01)
    assert result.aligned.compared_range == (50.0, 125.0)


def test_a_parameter_the_rules_do_not_use_is_refused():
    with pytest.raises(MeasuredDataError, match="shift.*refused"):
        agreement(MEASURED, MEASURED, tolerance=1.0, shift=1.0)
    with pytest.raises(MeasuredDataError, match="needs.*host_window"):
        agreement(MEASURED, MEASURED, tolerance=1.0, normalisation="host_peak")
    with pytest.raises(MeasuredDataError, match="alignment 'fit'"):
        agreement(MEASURED, MEASURED, tolerance=1.0, alignment="fit")


def test_different_units_kinds_and_sticks_are_refused():
    in_ev = _bands(GRID, [(100.0, 1.0, 3.0)], kind="raman", units="eV")
    with pytest.raises(MeasuredDataError, match="x_units='eV'"):
        agreement(in_ev, MEASURED, tolerance=1.0)
    with pytest.raises(MeasuredDataError, match="'ir'"):
        agreement(_bands(GRID, [(100.0, 1.0, 3.0)], kind="ir"), MEASURED, tolerance=1.0)
    sticks = Spectrum(positions=[100.0, 150.0], intensities=[1.0, 0.6], kind="raman", units="cm-1", is_stick=True)
    with pytest.raises(MeasuredDataError, match="broaden"):
        agreement(sticks, MEASURED, tolerance=1.0)


def test_the_record_is_json_and_grades_nothing(tmp_path):
    rows = list(zip(GRID, MEASURED.intensities))
    path = _sidecar(tmp_path, rows, technique="raman", header="shift,counts",
                    x={"column": "shift", "units": "cm-1"},
                    y={"column": "counts", "units": "counts", "quantity": "Raman intensity"})
    measured = read_measured(path)
    record = agreement(MEASURED, measured, tolerance=1.0).as_dict()
    json.dumps(record)
    assert record["measured_source"]["file_sha256"] == measured.metadata["file_sha256"]
    keys = set(record) | set(record["aligned"])
    assert not keys & {"pass", "passed", "fail", "verdict", "grade", "ok", "score"}


def test_parameters_are_paired_by_name_with_differences_and_uncertainties():
    computed = {"Fe1": 2.45, "Fe2": -0.83, "Fe3": 3.0}
    measured = {"Fe2+ (A)": (2.50, 0.02), "Fe2+ (B)": (0.85, 0.05), "Fe3+": 0.4}
    result = compare_parameters(computed, measured, computed_units="mm/s", measured_units="mm/s",
                                pairs={"Fe1": "Fe2+ (A)", "Fe2": "Fe2+ (B)"}, magnitude=True)
    assert result["compared"] == "magnitude"
    first, second = result["rows"]
    assert first["difference"] == pytest.approx(-0.05) and first["difference_over_uncertainty"] == pytest.approx(-2.5)
    assert second["computed"] == pytest.approx(0.83) and second["difference"] == pytest.approx(-0.02)
    assert result["unpaired_computed"] == ["Fe3"] and result["unpaired_measured"] == ["Fe3+"]


def test_parameters_are_never_paired_by_closeness():
    result = compare_parameters({"Fe1": 2.45}, {"site A": 2.45}, computed_units="mm/s", measured_units="mm/s")
    assert result["rows"] == [] and result["unpaired_computed"] == ["Fe1"]


def test_parameter_units_convert_exactly_or_are_refused():
    result = compare_parameters({"Na1": 1250.0}, {"Na1": 1.3}, computed_units="kHz", measured_units="MHz")
    assert result["rows"][0]["computed"] == pytest.approx(1.25, rel=1e-15)
    with pytest.raises(MeasuredDataError, match="no exact conversion"):
        compare_parameters({"Fe1": 2.45}, {"Fe1": 2.5}, computed_units="mm/s", measured_units="MHz")


def test_parameter_pairs_must_be_one_to_one_and_name_what_is_there():
    with pytest.raises(MeasuredDataError, match="one to one"):
        compare_parameters({"a": 1.0, "b": 2.0}, {"A": 1.0}, computed_units="ppm", measured_units="ppm",
                           pairs={"a": "A", "b": "A"})
    with pytest.raises(MeasuredDataError, match="not there"):
        compare_parameters({"a": 1.0}, {"A": 1.0}, computed_units="ppm", measured_units="ppm", pairs={"a": "B"})


def test_difference_mode_on_an_edge_takes_alignment_and_step_from_the_hosts():
    measured_x = np.arange(7050.0, 7200.0, 0.1)
    undoped = _edge_spectrum(measured_x[100:-100], 7112.0, 1.0, 0.1)  # 10 eV short at each end
    doped = _edge_spectrum(measured_x, 7112.0, 1.0, 0.1)
    doped.intensities = doped.intensities + 0.05 * np.exp(-0.5 * ((measured_x - 7108.0) / 1.0) ** 2)
    computed_x = np.arange(7030.0, 7180.0, 0.05)
    bulk = _edge_spectrum(computed_x, 7100.3, 3.0, 0.5)
    sample = _edge_spectrum(computed_x, 7100.3, 3.0, 0.5)
    sample.intensities = sample.intensities + 0.15 * np.exp(-0.5 * ((computed_x - 7096.3) / 1.0) ** 2)

    result = agreement(sample, doped, tolerance=0.5, mode="difference", computed_bulk=bulk,
                       measured_reference=undoped, alignment="edge_half_step", normalisation="edge_step",
                       edge_windows={"pre": (-40.0, -20.0), "post": (20.0, 50.0)})
    assert result.alignment["shift"] == pytest.approx(11.7, abs=1e-6)
    assert result.alignment["from"] == {"computed": "computed bulk", "measured": "undoped"}
    assert result.normalisation["computed"] == pytest.approx({"offset": 0.0, "scale": 3.0, "from": "computed bulk"})
    assert result.measured_source["points_outside_undoped_range"] == 200
    assert result.aligned.max_deviation < 1e-3
    assert [p["measured"] for p in result.aligned.matched] == [pytest.approx(7108.0)]
