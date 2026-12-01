"""``plotting.plot_sample_series``: the sample spectrum at each point of a
scan, the bulk dashed, the colour along the parameter; refused points left
out and named; the excess panel; and the CLI writing the figure.

The toy route of ``test_sample_series`` (one Gaussian of 1e-18 per defect
on a bulk Gaussian of height 100, a 1000 A^3 cell) gives spectra whose
excess scales linearly with the
concentration in the plain (no doped block) file.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from doped_spectra import cli, plotting, sample

from test_sample_series import _file, _scan, toy  # noqa: F401  (the fixture)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _series(toy, values, concentration=2e20):
    file = _file(toy, {"A": {"concentration": concentration, "dark_charge": 0, "dirs": {0: "a"}}})
    return file, _scan(file, values)


def _colour_position(line, cmap="viridis"):
    """Where on the colormap a line's colour sits (0..1), by nearest entry."""
    table = plt.get_cmap(cmap)(np.linspace(0, 1, 1001))[:, :3]
    rgb = np.array(matplotlib.colors.to_rgb(line.get_color()))
    return float(np.linspace(0, 1, 1001)[np.argmin(((table - rgb) ** 2).sum(axis=1))])


def test_one_line_per_point_plus_dashed_bulk_ordered_by_parameter(toy):
    """Scan given out of order (4, 1, 2): the lines come out 1, 2, 4, each
    the sample at its point, colour rising along the colormap with the
    value (linear: 1 -> 0.1, 2 -> 0.1 + 0.8/3, 4 -> 0.9), bulk dashed."""
    _, points = _series(toy, [4.0, 1.0, 2.0])
    ax = plotting.plot_sample_series(points, "concentration_scale")
    lines = ax.get_lines()
    assert len(lines) == 1 + 3
    bulk = lines[0]
    assert bulk.get_label() == "bulk" and bulk.get_linestyle() == "--"
    np.testing.assert_allclose(bulk.get_ydata(), points[0][1].bulk.intensities)
    spectra = lines[1:]
    assert [line.get_label() for line in spectra] == ["1.0", "2.0", "4.0"]
    by_value = {v: r for v, r in points}
    for line, value in zip(spectra, (1.0, 2.0, 4.0)):
        np.testing.assert_allclose(line.get_ydata(), by_value[value].sample.intensities)
    # Sum linear in concentration: the excess at scale 4 is four times scale 1's.
    excess = [line.get_ydata() - bulk.get_ydata() for line in spectra]
    np.testing.assert_allclose(excess[2], 4 * excess[0], atol=1e-3 * np.max(excess[2]))
    positions = [_colour_position(line) for line in spectra]
    assert positions == pytest.approx([0.1, 0.1 + 0.8 / 3, 0.9], abs=5e-3)  # 256-entry map
    bar = [a for a in ax.figure.axes if a.get_label() == "<colorbar>"]
    assert len(bar) == 1
    assert [t.get_text() for t in bar[0].get_yticklabels()] == ["1.0", "2.0", "4.0"]


def test_refused_points_are_not_drawn_and_are_named(toy):
    """A at 2e20 cm^-3 in a 1000 A^3 cell: scale 6 is above the cell's own
    1e21 and refused; its line is absent, the note names it and A."""
    _, points = _series(toy, [1.0, 6.0, 4.0])
    assert isinstance(points[1][1], sample.RefusedPoint)
    ax = plotting.plot_sample_series(points, "concentration_scale", labels=["low", "too dense", "high"])
    assert [line.get_label() for line in ax.get_lines()] == ["bulk", "low", "high"]
    notes = [t.get_text() for t in ax.figure.texts]
    assert len(notes) == 1 and "too dense (A)" in notes[0] and "low" not in notes[0]
    with pytest.raises(ValueError, match="Every scan point was refused"):
        plotting.plot_sample_series([points[1]], "concentration_scale")


def test_excess_panel_is_sample_minus_bulk(toy):
    _, points = _series(toy, [1.0, 2.0])
    ax = plotting.plot_sample_series(points, "concentration_scale")
    below = [a for a in ax.figure.axes if a is not ax and a.get_label() != "<colorbar>"]
    assert len(below) == 1
    curves = [line for line in below[0].get_lines() if line.get_label() in ("1.0", "2.0")]
    assert len(curves) == 2
    for line, (_, result) in zip(curves, points):
        np.testing.assert_allclose(line.get_ydata(), result.sample.intensities - result.bulk.intensities)
    assert np.max(curves[1].get_ydata()) == pytest.approx(2 * np.max(curves[0].get_ydata()), rel=1e-6)
    # Without it, one panel and the colourbar only.
    plt.close("all")
    ax = plotting.plot_sample_series(points, "concentration_scale", excess=False)
    assert len([a for a in ax.figure.axes if a.get_label() != "<colorbar>"]) == 1


def test_publication_preset(toy, tmp_path):
    _, points = _series(toy, [1.0, 2.0])
    out = tmp_path / "pub.png"
    from doped_spectra import _doped_style

    previous = _doped_style._DEFAULT_PRESET
    try:
        _doped_style.set_default_preset("publication")
        plotting.plot_sample_series(points, "concentration_scale", filename=str(out))
    finally:
        _doped_style.set_default_preset(previous)
    assert out.stat().st_size > 0


def test_cli_writes_the_series_figure_next_to_the_scan(toy):
    file, _ = _series(toy, [1.0])
    out = toy / "out"
    assert cli.main(["sample", "--technique", "photoemission", "--bulk", str(toy / "bulk"), "--defects",
                     str(file.path), "--output-dir", str(out), "--scan", "concentration_scale", "1", "6", "4"]) == 0
    assert (out / "scan_photoemission_concentration_scale.json").exists()
    assert (out / "scan_photoemission_concentration_scale.png").exists()
    assert (out / "series_photoemission_concentration_scale.png").stat().st_size > 0
    json.loads((out / "scan_photoemission_concentration_scale.json").read_text())
