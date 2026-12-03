"""A computed spectrum over a measured one: plotting.plot_measured_overlay,
measured.residual, 'spec compare' and 'spec sample --measured'.

Every measured file is synthetic and written in tmp_path. The expected
numbers are worked out here from the curves' formulas, not read back from
measured.agreement.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import yaml  # noqa: E402

from doped_spectra import cli, plotting  # noqa: E402
from doped_spectra.core import Spectrum, lorentzian  # noqa: E402
from doped_spectra.measured import (  # noqa: E402
    MeasuredDataError,
    absolute_axis,
    agreement,
    read_measured,
    residual,
)
from doped_spectra.plotting import figure_overrides, FigureOverrides  # noqa: E402

#: h c / e in eV m, exact in SI since 2019 (h, c and e are defined constants):
#: 1 eV is 1 / (100 hc/e) cm^-1 = 8065.543937... cm^-1.
HC_EV_M = 6.62607015e-34 * 299792458.0 / 1.602176634e-19

DOI = "10.1039/d4ta00000a"


def _gauss(x, centre, sigma, height=1.0):
    return height * np.exp(-0.5 * ((np.asarray(x, dtype=float) - centre) / sigma) ** 2)


def _sidecar(tmp_path, x, y, *, name="measured", technique="raman", units="cm-1", y_units="counts",
             quantity="Raman intensity", per_x=None, digitised=True):
    """``name.csv`` and ``name.yaml``, cited, with a DOI and a figure."""
    csv = tmp_path / f"{name}.csv"
    csv.write_text("x,y\n" + "".join(f"{float(a)!r},{float(b)!r}\n" for a, b in zip(x, y)))
    block = {"column": "y", "units": y_units, "quantity": quantity}
    if per_x is not None:
        block["per_x"] = per_x
    sidecar = {"file": csv.name, "technique": technique, "x": {"column": "x", "units": units}, "y": block,
               "source": {"reference": "A. Author et al., J. Mater. Chem. A 12, 345 (2024)", "doi": DOI,
                          "figure": "Fig. 3b" if digitised else None, "digitised": digitised},
               "conditions": {"temperature_K": 300}}
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(sidecar))
    return path


def _computed(x, y, *, kind="raman", units="cm-1", is_stick=False, **metadata):
    return Spectrum(positions=x, intensities=y, kind=kind, units=units, is_stick=is_stick, metadata=metadata)


def _write_json(spectrum, path):
    cli._write_spectrum_json(spectrum, path)
    return path


def _text(figure, gid):
    found = [t for t in figure.findobj(matplotlib.text.Text) if t.get_gid() == gid]
    assert len(found) == 1, f"one text with gid {gid!r}"
    return found[0].get_text()


def _line(ax, gid):
    found = [line for line in ax.get_lines() if line.get_gid() == gid]
    assert len(found) == 1, f"one line with gid {gid!r}"
    return found[0]


#: An irregular measured grid: digitised data are never evenly spaced.
MEASURED_X = 80.0 + 40.0 * np.linspace(0.0, 1.0, 61) ** 1.3
FINE_X = np.arange(40.0, 160.0, 0.01)
#: Linear interpolation on FINE_X of a Gaussian of sigma 2 is off by at most
#: h^2 |f''| / 8 = 0.01^2 / 4 / 8 = 3.1e-6.
INTERPOLATION = 1e-5


# ---------------------------------------------------------------------------
# The residual
# ---------------------------------------------------------------------------


def test_the_residual_is_measured_minus_computed_on_the_measured_grid(tmp_path):
    """Measured: a Gaussian at 100 (sigma 2) on an irregular grid; computed:
    0.8 of one at 101, on a fine grid. With no shift and no scaling, the
    residual at each measured x is g(x - 100) - 0.8 g(x - 101), to the
    fine grid's interpolation error: not computed - measured, not on the
    computed grid."""
    measured = read_measured(_sidecar(tmp_path, MEASURED_X, _gauss(MEASURED_X, 100.0, 2.0)))
    computed = _computed(FINE_X, _gauss(FINE_X, 101.0, 2.0, 0.8))
    result = agreement(computed, measured, tolerance=1.0, normalisation="none")

    x, y = residual(result)
    np.testing.assert_array_equal(x, MEASURED_X)
    expected = _gauss(MEASURED_X, 100.0, 2.0) - _gauss(MEASURED_X, 101.0, 2.0, 0.8)
    np.testing.assert_allclose(y, expected, atol=INTERPOLATION)
    # The sign: at 100 the measured curve (1) is above the computed one
    # (0.8 exp(-1/8) = 0.706), so the residual there is positive.
    near = int(np.argmin(np.abs(MEASURED_X - 100.0)))
    assert y[near] > 0.25

    axes = plotting.plot_measured_overlay(computed, measured, result=result)
    drawn = _line(axes[1], "residual-aligned")
    np.testing.assert_array_equal(drawn.get_xdata(), MEASURED_X)
    np.testing.assert_allclose(drawn.get_ydata(), expected, atol=INTERPOLATION)
    plt.close("all")


def test_the_residual_at_zero_shift_is_the_unshifted_one(tmp_path):
    """A shift of +3 moves the computed curve onto the measured one, so the
    residual there is ~0; at zero shift it is g(x - 100) - g(x - 97) on the
    measured points 97 + ... covers, and the figure draws both."""
    measured = read_measured(_sidecar(tmp_path, MEASURED_X, _gauss(MEASURED_X, 100.0, 2.0)))
    computed = _computed(FINE_X, _gauss(FINE_X, 97.0, 2.0))
    result = agreement(computed, measured, tolerance=1.0, normalisation="none", alignment="shift", shift=3.0)

    _, aligned = residual(result, "aligned")
    assert np.abs(aligned).max() < 1e-5
    x0, y0 = residual(result, "zero_shift")
    np.testing.assert_array_equal(x0, MEASURED_X)
    np.testing.assert_allclose(y0, _gauss(MEASURED_X, 100.0, 2.0) - _gauss(MEASURED_X, 97.0, 2.0), atol=INTERPOLATION)

    axes = plotting.plot_measured_overlay(computed, measured, result=result)
    np.testing.assert_allclose(_line(axes[1], "residual-zero-shift").get_ydata(), y0)
    with pytest.raises(MeasuredDataError, match="aligned"):
        residual(result, "best")
    plt.close("all")


# ---------------------------------------------------------------------------
# The metrics, at the shift and at zero shift
# ---------------------------------------------------------------------------


def _two_bands(x, first, second):
    return _gauss(x, first, 1.5) + _gauss(x, second, 1.5, 0.6)


def test_the_figure_shows_the_metrics_at_the_shift_and_at_zero_shift(tmp_path):
    """Both lines are always drawn, with the numbers of each Metrics: a
    shift that makes the curves agree cannot hide that, unshifted, they do
    not. Caption: the source, its DOI and the alignment rule."""
    grid = np.arange(80.0, 140.0, 0.25)
    measured = read_measured(_sidecar(tmp_path, grid, _two_bands(grid, 100.0, 125.0)))
    computed = _computed(FINE_X, _two_bands(FINE_X, 97.0, 122.0))
    axes = plotting.plot_measured_overlay(computed, measured, tolerance=1.0, alignment="shift", shift=3.0)
    result = agreement(computed, measured, tolerance=1.0, alignment="shift", shift=3.0)
    figure = axes[0].figure
    shifted, unshifted = _text(figure, "agreement-metrics").splitlines()

    assert shifted.startswith("shift +3 cm-1:")
    assert f"r = {result.aligned.pearson_r:.3f}" in shifted and f"nRMS = {result.aligned.nrms:.3f}" in shifted
    assert "peaks 2/2" in shifted
    assert unshifted.startswith("no shift:")
    assert f"r = {result.zero_shift.pearson_r:.3f}" in unshifted
    assert f"nRMS = {result.zero_shift.nrms:.3f}" in unshifted
    assert "peaks 0/2" in unshifted  # 3 cm-1 apart, beyond the 1 cm-1 tolerance
    assert shifted != unshifted.replace("no shift", "shift +3 cm-1")

    note = " ".join(_text(figure, "measured-caption").split())
    assert f"doi:{DOI}" in note and "Fig. 3b, digitised" in note and "J. Mater. Chem. A" in note
    assert "Alignment: a stated shift; computed moved by +3 cm-1" in note
    assert "Residual: measured - computed" in note
    # The measured spectrum in the ink, as markers (240 points: a thin line instead).
    measured_line = next(line for line in axes[0].get_lines() if line.get_label() == "measured")
    assert measured_line.get_linestyle() == "-" and len(measured_line.get_xdata()) == grid.size
    # Raman runs left to right; the x window is the measured range.
    assert axes[0].get_xlim() == pytest.approx((grid.min(), grid.max()))
    plt.close("all")


def test_the_overlay_draws_under_the_publication_preset(tmp_path):
    """The publication preset's column width is final; the overlay keeps it
    and saves a file."""
    grid = np.arange(80.0, 140.0, 0.5)
    measured = read_measured(_sidecar(tmp_path, grid, _two_bands(grid, 100.0, 125.0)))
    computed = _computed(FINE_X, _two_bands(FINE_X, 100.0, 125.0))
    out = tmp_path / "overlay.png"
    with figure_overrides(FigureOverrides(preset="publication")):
        axes = plotting.plot_measured_overlay(computed, measured, tolerance=1.0, filename=str(out))
    assert out.stat().st_size > 0
    assert axes[0].figure.get_figwidth() == pytest.approx(3.35)
    # No shift: the two lines carry the same numbers, both shown.
    first, second = _text(axes[0].figure, "agreement-metrics").splitlines()
    assert first.split(":", 1)[1] == second.split(":", 1)[1]
    # A residual of rounding noise is drawn flat, not blown up to fill the panel.
    assert axes[1].get_ylim() == pytest.approx((-0.05, 0.05))
    plt.close("all")


def test_a_stated_shift_gives_its_r_and_nrms_and_zero_shift_is_worse(tmp_path):
    """Measured: bands at 100 and 125; computed: the same at 97 and 122,
    'spec compare --align shift --shift 3'. At +3 the curves coincide: r =
    1 and nRMS = 0 to interpolation. At zero shift the JSON's r and nRMS
    are those of the two curves 3 apart on the measured grid, computed
    here from their formulas, and much worse."""
    grid = np.arange(80.0, 140.0, 0.25)
    sidecar = _sidecar(tmp_path, grid, _two_bands(grid, 100.0, 125.0))
    computed = _write_json(_computed(FINE_X, _two_bands(FINE_X, 97.0, 122.0)), tmp_path / "raman.json")
    out = tmp_path / "out"
    assert cli.main(["compare", "--computed", str(computed), "--measured", str(sidecar), "--align", "shift",
                     "--shift", "3", "--tolerance", "1", "--normalise", "none", "--output", str(out)]) == 0
    record = json.loads((out / "compare_raman_vs_measured.json").read_text())
    aligned, zero = record["agreement"]["aligned"], record["agreement"]["zero_shift"]

    assert record["agreement"]["alignment"] == {"rule": "shift", "shift": 3.0}
    assert aligned["pearson_r"] == pytest.approx(1.0, abs=1e-9)
    assert aligned["nrms"] == pytest.approx(0.0, abs=1e-6)
    m = _two_bands(grid, 100.0, 125.0)
    c = _two_bands(grid, 97.0, 122.0)
    assert zero["pearson_r"] == pytest.approx(np.corrcoef(c, m)[0, 1], abs=1e-6)
    assert zero["nrms"] == pytest.approx(np.sqrt(np.mean((c - m) ** 2)) / (m.max() - m.min()), abs=1e-6)
    assert zero["pearson_r"] < 0.5 and zero["nrms"] > 0.2
    assert len(aligned["matched"]) == 2 and zero["matched"] == []


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


def test_a_measured_axis_in_ev_is_read_in_the_computed_cm1_exactly(tmp_path):
    """An IR band at 100 cm^-1 measured on an eV axis (absorbance, a value
    at each x: per_x false) is read in cm^-1 by hc/e: 0.0123984 eV is 100
    cm^-1 exactly. The comparison then lines up with no shift."""
    centre_ev = 100.0 * 100 * HC_EV_M  # 100 cm^-1 in eV
    assert centre_ev == pytest.approx(0.0123984198433, rel=1e-11)
    grid_ev = np.linspace(80.0, 120.0, 161) * 100 * HC_EV_M
    sidecar = _sidecar(tmp_path, grid_ev, _gauss(grid_ev, centre_ev, 3.0 * 100 * HC_EV_M), technique="ir",
                       units="eV", y_units="arb", quantity="absorbance", per_x=False)
    computed = _write_json(_computed(FINE_X, _gauss(FINE_X, 100.0, 3.0), kind="ir"), tmp_path / "ir.json")
    out = tmp_path / "out"
    assert cli.main(["compare", "--computed", str(computed), "--measured", str(sidecar), "--tolerance", "0.5",
                     "--output", str(out)]) == 0
    record = json.loads((out / "compare_ir_vs_measured.json").read_text())
    assert record["units"] == "cm-1"
    assert record["measured"]["x_units_in_file"] == "eV" and record["measured"]["x_conversion"] == "linear"
    assert record["measured"]["y_jacobian_applied"] is False
    [match] = record["agreement"]["aligned"]["matched"]
    assert match["measured"] == pytest.approx(100.0, abs=1e-9)
    assert record["agreement"]["aligned"]["pearson_r"] == pytest.approx(1.0, abs=1e-9)


def test_mismatched_units_and_quantities_are_refused(tmp_path, capsys):
    """eV against cm^-1 without a stated per_x (no rule for y), a Raman
    shift in nm (no exact conversion: it needs the laser line), NMR ppm
    against eV, and another kind: each refused, and nothing written."""
    computed = _write_json(_computed(FINE_X, _gauss(FINE_X, 100.0, 3.0)), tmp_path / "raman.json")
    out = tmp_path / "out"

    def compare(sidecar):
        return cli.main(["compare", "--computed", str(computed), "--measured", str(sidecar), "--tolerance", "1",
                         "--output", str(out)])

    grid_ev = np.linspace(0.010, 0.015, 50)
    no_rule = _sidecar(tmp_path, grid_ev, np.ones(50), name="ev", units="eV")
    assert compare(no_rule) != 0
    assert "per_x" in capsys.readouterr().err
    in_nm = _sidecar(tmp_path, np.linspace(500, 520, 50), np.ones(50), name="nm", units="nm", per_x=True)
    assert compare(in_nm) != 0
    assert "does not fit 'raman'" in capsys.readouterr().err
    ppm = _sidecar(tmp_path, np.linspace(0, 10, 50), np.ones(50), name="ppm", technique="nmr", units="ppm")
    assert compare(ppm) != 0
    assert "no exact conversion from ppm to cm-1" in capsys.readouterr().err
    ir = _sidecar(tmp_path, np.linspace(80, 120, 50), np.ones(50), name="ir", technique="ir", y_units="arb",
                  quantity="absorbance")
    assert compare(ir) != 0
    assert "measured 'ir' spectrum" in capsys.readouterr().err
    assert not out.exists() or not list(out.iterdir())


# ---------------------------------------------------------------------------
# spec compare
# ---------------------------------------------------------------------------


def test_spec_compare_writes_the_figure_and_the_record(tmp_path, capsys):
    """compare_<name>.png and compare_<name>.json: the metrics at both
    shifts (those of measured.agreement with the same rules), the rules,
    the residual, the caption, and the provenance of both files."""
    grid = np.arange(80.0, 140.0, 0.25)
    sidecar = _sidecar(tmp_path, grid, _two_bands(grid, 100.0, 125.0))
    spectrum = _computed(FINE_X, _two_bands(FINE_X, 98.0, 123.0), quantity="sample_spectrum")
    computed = _write_json(spectrum, tmp_path / "sample_raman.json")
    out = tmp_path / "out"
    assert cli.main(["compare", "--computed", str(computed), "--measured", str(sidecar), "--align",
                     "reference_peak", "--peak-window", "95", "105", "--tolerance", "1", "--name", "talk",
                     "--output", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "compare_talk.png" in printed and "no shift: r = " in printed
    assert (out / "compare_talk.png").stat().st_size > 0
    record = json.loads((out / "compare_talk.json").read_text())

    expected = agreement(spectrum, read_measured(sidecar), tolerance=1.0, alignment="reference_peak",
                         peak_window=(95.0, 105.0)).as_dict()
    assert record["agreement"]["alignment"]["shift"] == pytest.approx(2.0)
    for at in ("aligned", "zero_shift"):
        for key in ("pearson_r", "nrms", "max_deviation", "coverage"):
            assert record["agreement"][at][key] == pytest.approx(expected[at][key])
    assert record["agreement"]["normalisation"]["rule"] == "max"
    assert record["figure"] == "compare_talk.png"
    assert record["computed"]["quantity"] == "sample_spectrum"
    assert len(record["computed"]["file_sha256"]) == 64
    assert record["measured"]["file_sha256"] == read_measured(sidecar).metadata["file_sha256"]
    assert record["measured"]["source"]["doi"] == DOI
    assert f"doi:{DOI}" in record["caption"] and "highest points in a stated window" in record["caption"]
    x, y = residual(agreement(spectrum, read_measured(sidecar), tolerance=1.0, alignment="reference_peak",
                              peak_window=(95.0, 105.0)))
    np.testing.assert_allclose(record["residual"]["aligned"]["x"], x)
    np.testing.assert_allclose(record["residual"]["aligned"]["measured_minus_computed"], y)
    assert "commit" in record["code"]


def test_spec_compare_broadens_a_stick_spectrum_only_by_a_stated_width(tmp_path, capsys):
    """A per-state parse is sticks: refused without --fwhm, and with it each
    stick is a Lorentzian of that FWHM and area its intensity. Measured: a
    Lorentzian of FWHM 4 at 100, so r = 1. A curve given --fwhm is refused."""
    grid = np.arange(70.0, 130.0, 0.2)
    sidecar = _sidecar(tmp_path, grid, lorentzian(grid, 100.0, 4.0))
    sticks = _write_json(_computed([100.0], [1.0], is_stick=True), tmp_path / "raman_q0.json")
    out = tmp_path / "out"
    base = ["compare", "--computed", str(sticks), "--measured", str(sidecar), "--tolerance", "0.5",
            "--output", str(out)]
    assert cli.main(base) == 2
    assert "--fwhm" in capsys.readouterr().err
    assert cli.main([*base, "--fwhm", "4"]) == 0
    record = json.loads((out / "compare_raman_q0_vs_measured.json").read_text())
    assert record["computed"]["broadening"]["fwhm"] == 4.0
    assert record["computed"]["broadening"]["shape"] == "lorentzian"
    # FWHM / 20 grid, interpolated onto the measured points: 0.25% at the peak at most.
    assert record["agreement"]["aligned"]["pearson_r"] == pytest.approx(1.0, abs=1e-5)
    assert record["agreement"]["aligned"]["max_deviation"] < 0.003
    assert record["agreement"]["aligned"]["coverage"] == 1.0
    # The grid is on multiples of FWHM / 20 = 0.2, so the stick at 100 is on it.
    assert record["agreement"]["aligned"]["matched"][0]["computed"] == pytest.approx(100.0, abs=1e-9)

    curve = _write_json(_computed(FINE_X, _gauss(FINE_X, 100.0, 2.0)), tmp_path / "curve.json")
    assert cli.main(["compare", "--computed", str(curve), "--measured", str(sidecar), "--tolerance", "1",
                     "--fwhm", "4", "--output", str(out)]) == 2
    assert "twice" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# The XPS dopant line on absolute binding energy, and spec sample --measured
# ---------------------------------------------------------------------------

import test_sample_dopant_xps as dx  # noqa: E402  (its 'spec xps setup' runs written by hand)


def _mo_sample(tmp_path, shift):
    cells = {"a": (dx._host_cell(["Mo"]), [dx._mo(shift)])}
    return dx._setup(tmp_path, {"A": dx._one(1e17, "a")}, cells)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_an_xps_dopant_line_is_compared_on_absolute_binding_energy(tmp_path):
    """Mo at Delta E = +1.0 eV from MoO2, whose measured Mo 3d is 229.0 eV:
    the line is at 230.0 eV binding energy, and a measured Mo 3d line there
    agrees with no shift at all (r = 1, the peaks 0 apart). The sample's own
    axis stays Delta E (PR #73's contract); only the comparison moves it,
    and records how. Without the reference's binding energy, comparing with
    no alignment rule is refused: a shift is not a binding energy."""
    bulk, file, _ = _mo_sample(tmp_path, 1.0)
    with_be = dx._line(bulk, file, tmp_path, reference_be=229.0)
    assert with_be.sample.positions[np.argmax(with_be.sample.intensities)] == pytest.approx(1.0, abs=0.05)
    grid = np.arange(226.0, 234.0, 0.02)
    measured = read_measured(_sidecar(tmp_path, grid, lorentzian(grid, 230.0, dx._LINEWIDTH), technique="xps",
                                      units="eV", quantity="Mo 3d photoemission"))

    result = agreement(with_be, measured, tolerance=0.1)
    assert result.alignment["shift"] == 0.0
    assert result.computed_axis["to"] == "absolute binding energy"
    assert result.computed_axis["added_eV"] == 229.0 and result.computed_axis["reference_formula"] == "MoO2"
    assert result.aligned.pearson_r == pytest.approx(1.0, abs=1e-6)
    [match] = result.zero_shift.matched
    assert match["computed"] == pytest.approx(230.0, abs=0.02) and match["delta"] == pytest.approx(0.0, abs=0.02)
    moved, record = absolute_axis(with_be.sample)
    np.testing.assert_allclose(moved.positions, with_be.sample.positions + 229.0)
    assert absolute_axis(moved)[0] is moved  # not moved twice

    axes = plotting.plot_measured_overlay(with_be, measured, result=result)
    assert axes[0].get_xlim() == pytest.approx((grid.max(), grid.min()))  # binding energy decreases to the right
    assert "229 eV (measured, MoO2) + Delta E" in " ".join(_text(axes[0].figure, "measured-caption").split())
    plt.close("all")

    without = dx._line(bulk, file, tmp_path)
    with pytest.raises(MeasuredDataError, match="--reference-be"):
        agreement(without, measured, tolerance=0.1)
    # With a stated rule it may still be aligned; zero shift then shows no overlap.
    aligned = agreement(without, measured, tolerance=0.1, alignment="reference_peak", peak_window=(229.0, 231.0),
                        computed_peak_window=(0.0, 2.0))
    assert aligned.alignment["shift"] == pytest.approx(229.0, abs=0.02)
    assert aligned.zero_shift.points == 0 and aligned.zero_shift.pearson_r is None


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_spec_sample_measured_writes_the_overlay_beside_the_sample(tmp_path, capsys):
    """'spec sample --technique xps --dopant-line Mo --reference-be 229.0
    --measured mo3d.yaml': compare_sample_xps_vs_mo3d.png and .json next to
    sample_xps.png, on absolute binding energy. The measured line sits 0.5
    eV above the computed one: with no alignment, the zero-shift metrics
    show it (r well below 1, no peak within 0.2 eV); sample_xps.json keeps
    its Delta E axis."""
    bulk, _, path = _mo_sample(tmp_path, 1.0)
    grid = np.arange(226.0, 234.0, 0.02)
    sidecar = _sidecar(tmp_path, grid, lorentzian(grid, 230.5, dx._LINEWIDTH), name="mo3d", technique="xps",
                       units="eV", quantity="Mo 3d photoemission")
    out = tmp_path / "out"
    flags = ["sample", "--technique", "xps", "--bulk", str(bulk), "--defects", str(path), "--linewidth",
             str(dx._LINEWIDTH), "--level", "3d", "--dopant-line", "Mo", "--reference-compound",
             str(tmp_path / "moo2"), "--reference-alignment", "0", "--output-dir", str(out)]
    assert cli.main([*flags, "--reference-be", "229.0", "--measured", str(sidecar), "--tolerance", "0.2"]) == 0
    assert (out / "sample_xps.png").exists() and (out / "compare_sample_xps_vs_mo3d.png").stat().st_size > 0
    record = json.loads((out / "compare_sample_xps_vs_mo3d.json").read_text())
    assert record["computed"]["file"] == str(out / "sample_xps.json")
    assert record["agreement"]["computed_axis"]["reference_binding_energy_eV"] == 229.0
    zero = record["agreement"]["zero_shift"]
    assert zero["matched"] == [] and zero["pearson_r"] < 0.6
    [computed_peak] = zero["unmatched_computed"]
    assert computed_peak["x"] == pytest.approx(230.0, abs=0.02)
    written = json.loads((out / "sample_xps.json").read_text())
    assert written["positions"][int(np.argmax(written["intensities"]))] == pytest.approx(1.0, abs=0.05)
    assert "no shift: r = " in capsys.readouterr().out

    # The rules need --measured; --measured needs --tolerance; a scan is compared point by point.
    assert cli.main([*flags, "--tolerance", "0.2"]) == 2
    assert "give --measured" in capsys.readouterr().err
    assert cli.main([*flags, "--measured", str(sidecar)]) == 2
    assert "--tolerance" in capsys.readouterr().err
    # Without the reference's measured binding energy, no alignment is refused.
    assert cli.main([*flags, "--measured", str(sidecar), "--tolerance", "0.2", "--output-dir",
                     str(tmp_path / "out2")]) == 1
    assert "--reference-be" in capsys.readouterr().err
