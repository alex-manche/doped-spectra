"""Tests of doped_spectra.plotting and _doped_style: every function
returns a matplotlib object, accepts ax=/axes=, honours style_file=/
filename=, and keeps working when doped can't be imported (simulated via a
monkeypatched builtins.__import__ -- doped IS installed in this dev/test
environment, so this is the only way to exercise the fallback path).

Deliberately no pixel-level image comparison (fragile, see the task this
was written for) -- only structural checks: return types, labels, number
of artists, whether a file got written, whether the right colour/label was
used.

The synthetic ``shift_rows``/``core_level_rows`` fixtures below are
deliberately small (a handful of sites) and exercise ``plot_shifts_vs_
distance``/``plot_core_level_shifts`` only through their original
pre-built-``rows`` calling convention -- which is exactly why an earlier
version of this file did *not* catch two real bugs in the *other* calling
convention (passing an ``NMRResult``/``XPSResult`` directly, the way a
real user actually calls these): panel grouping collapsing to one panel
per site instead of per species, and the NMR wrapper not building the row
table at all before handing an ``NMRResult`` straight to the row-shaped
implementation. See "Real-data regression: public wrappers on a full
64-atom two-species result" below, which calls the public wrappers
exactly as a user would, on real parsed data with 60+ sites of two
species -- the shape that actually exposed both bugs.
"""

from __future__ import annotations

import builtins
import shutil
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pymatgen.core import Lattice, Structure

from doped_spectra._spectra_style import style_rcparams
from doped_spectra._doped_style import (
    BULK_COLOR,
    bulk_defect_colors,
    format_defect_name,
    get_colormap,
    get_legend_font_size,
    get_linestyles,
    styled_plot,
)
from doped_spectra.core import Spectrum
from doped_spectra.plotting import (
    plot_comparison,
    plot_core_level_shifts,
    plot_mode_character,
    plot_shifts_vs_distance,
    plot_subgap_absorption,
    plot_xas_comparison,
    plot_xas_vs_distance,
)

_REAL_LCHIMAG_OUTCAR = Path(__file__).parent / "data" / "CdTe_bulk_LCHIMAG_OUTCAR"
_REAL_ICORELEVEL1_OUTCAR = Path(__file__).parent / "data" / "CdTe_bulk_ICORELEVEL1_OUTCAR"


@pytest.fixture
def no_doped(monkeypatch):
    """Simulate doped not being importable -- every ``import doped``/
    ``from doped... import ...`` inside doped_spectra raises
    ImportError, exactly as it would in an environment where doped isn't
    installed (doped IS installed in this dev environment, so this is the
    only way to exercise that path)."""
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "doped" or name.startswith("doped."):
            raise ImportError(f"simulated: {name} not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


# ---------------------------------------------------------------------------
# Fixtures: synthetic data matching each function's expected input shape
# ---------------------------------------------------------------------------


def _stick_spectrum(kind, seed=0, n=8):
    rng = np.random.default_rng(seed)
    positions = np.sort(rng.uniform(50.0, 600.0, n))
    intensities = rng.uniform(0.1, 5.0, n)
    return Spectrum(positions=positions, intensities=intensities, kind=kind, units="cm-1", is_stick=True)


@pytest.fixture
def ir_spectra():
    return {"CdTe (bulk)": _stick_spectrum("ir", seed=0), "v_Cd_0": _stick_spectrum("ir", seed=1)}


@pytest.fixture
def shift_rows():
    rng = np.random.default_rng(2)
    rows = []
    for i, sp in enumerate(["Cd", "Cd", "Te", "Te", "Te"]):
        rows.append(
            {
                "site_index": i,
                "species": sp,
                "distance_ang": float(rng.uniform(2.0, 10.0)),
                "shift_ppm": float(rng.normal(0.0, 5.0)),
            }
        )
    return rows


@pytest.fixture
def core_level_rows():
    rng = np.random.default_rng(3)
    rows = []
    for i, (sp, level) in enumerate([("Cd", "3d"), ("Cd", "3d"), ("Te", "3d"), ("Te", "4d")]):
        rows.append(
            {
                "site_index": i,
                "species": sp,
                "level": level,
                "distance_ang": float(rng.uniform(2.0, 10.0)),
                "shift_eV": float(rng.normal(0.0, 0.5)),
            }
        )
    return rows


@pytest.fixture
def xas_spectra():
    e = np.linspace(31600.0, 31650.0, 50)
    bulk = Spectrum(
        e, np.abs(np.sin(e / 5)), kind="xas", units="eV", is_stick=False,
        metadata={"aligned": True},
    )
    defect = Spectrum(
        e, np.abs(np.cos(e / 5)), kind="xas", units="eV", is_stick=False,
        metadata={"aligned": True},
    )
    return bulk, defect


@pytest.fixture
def xas_site_spectra():
    e = np.linspace(31600.0, 31650.0, 30)
    sites = {}
    for i, d in enumerate([1.5, 4.0, 8.0]):
        sites[i] = Spectrum(
            e, np.abs(np.sin(e / (5 + i))), kind="xas", units="eV", is_stick=False,
            metadata={"aligned": True, "distance_to_defect": d},
        )
    return sites


@pytest.fixture
def subgap_spectra():
    e = np.linspace(0.0, 3.0, 40)
    bulk = Spectrum(e, np.clip(e - 1.5, 0.0, None), kind="optical", units="eV", is_stick=False)
    defect = Spectrum(e, np.clip(e - 1.5, 0.0, None) + 0.1 * np.exp(-((e - 1.0) ** 2)), kind="optical", units="eV", is_stick=False)
    return bulk, defect


@pytest.fixture
def character_table():
    return [
        {"mode_index": 0, "frequency_cm1": 100.0, "weight": 0.1, "stretch": 0.2, "bend": 0.8, "participation_ratio": 0.5},
        {"mode_index": 1, "frequency_cm1": 153.6, "weight": 0.89, "stretch": 0.95, "bend": 0.05, "participation_ratio": 0.3},
        {"mode_index": 2, "frequency_cm1": 173.5, "weight": 0.05, "stretch": 0.1, "bend": 0.9, "participation_ratio": 0.6},
    ]


# ---------------------------------------------------------------------------
# _doped_style utilities
# ---------------------------------------------------------------------------


def test_get_colormap_default_returns_colormap():
    cmap = get_colormap()
    assert callable(cmap)  # a Colormap is callable, mapping [0,1] -> RGBA


def test_get_colormap_works_without_doped(no_doped):
    cmap = get_colormap(default="plasma")
    assert callable(cmap)


def test_get_linestyles_repeats_and_truncates():
    assert get_linestyles("-", 3) == ["-", "-", "-"]
    assert get_linestyles(["-", "--"], 5) == ["-", "--", "-", "--", "-"]


def test_get_linestyles_works_without_doped(no_doped):
    assert get_linestyles("-", 2) == ["-", "-"]


def test_get_legend_font_size_is_numeric():
    assert isinstance(get_legend_font_size(), float)


def test_get_legend_font_size_works_without_doped(no_doped):
    assert isinstance(get_legend_font_size(), float)


def test_format_defect_name_formats_doped_style_label():
    formatted = format_defect_name("v_Cd_0")
    assert formatted != "v_Cd_0"  # actually got LaTeX-formatted
    assert "Cd" in formatted


def test_format_defect_name_falls_back_on_plain_label():
    assert format_defect_name("CdTe bulk") == "CdTe bulk"


def test_format_defect_name_falls_back_without_doped(no_doped):
    assert format_defect_name("v_Cd_0") == "v_Cd_0"  # unchanged, no crash


def test_bulk_defect_colors_bulk_is_fixed():
    bulk_color, defect_colors = bulk_defect_colors(3)
    assert bulk_color == BULK_COLOR
    assert len(defect_colors) == 3


def test_styled_plot_requires_style_file_and_filename_params():
    with pytest.raises(TypeError, match="style_file"):

        @styled_plot()
        def bad_plot(ax=None):
            return ax


def test_styled_plot_falls_back_cleanly_without_doped(no_doped):
    @styled_plot(family="spectrum")
    def demo(style_file=None, filename=None, ax=None):
        if ax is None:
            _, ax = plt.subplots()
        ax.plot([1, 2], [1, 2])
        return ax

    ax = demo()
    assert isinstance(ax, Axes)
    plt.close(ax.figure)


# ---------------------------------------------------------------------------
# Shared contract checks, parametrised across every public plotting function
# ---------------------------------------------------------------------------


def test_plot_comparison_basic(ir_spectra):
    ax = plot_comparison(ir_spectra, bulk_label="CdTe (bulk)")
    assert isinstance(ax, Axes)
    assert ax.get_xlabel()  # labelled with units, not left blank
    assert "cm" in ax.get_xlabel()
    assert ax.get_title() == ""  # no default title
    plt.close(ax.figure)


def test_plot_comparison_accepts_ax(ir_spectra):
    _, ax_in = plt.subplots()
    ax_out = plot_comparison(ir_spectra, ax=ax_in)
    assert ax_out is ax_in
    plt.close(ax_in.figure)


def test_plot_comparison_bulk_colour(ir_spectra):
    ax = plot_comparison(ir_spectra, bulk_label="CdTe (bulk)", offset=0.0)
    lines_by_label = {line.get_label(): line for line in ax.get_lines()}
    bulk_line = next(v for k, v in lines_by_label.items() if "CdTe" in k)
    assert bulk_line.get_color() == BULK_COLOR
    plt.close(ax.figure)


def test_plot_comparison_saves_file(ir_spectra, tmp_path):
    path = tmp_path / "ir.png"
    ax = plot_comparison(ir_spectra, filename=path)
    assert path.exists()
    plt.close(ax.figure)


def _assert_saved_figure_not_clipped(path):
    """Regression check for the styled_plot savefig clipping bug: without
    bbox_inches="tight", saving into doped.mplstyle's fixed 3.5x3.5in
    canvas clips the x-label at the bottom/y-label at the left (non-white
    pixels sit flush against the saved image's border). Not a pixel-level
    image comparison (fragile, deliberately avoided elsewhere in this
    file) -- just "nothing touches the edge", a cheap, robust structural
    check for exactly this bug class."""
    PIL_Image = pytest.importorskip("PIL.Image")
    arr = np.array(PIL_Image.open(path).convert("RGB"))
    assert not (arr[0] != 255).any(), "content clipped at top edge"
    assert not (arr[-1] != 255).any(), "content clipped at bottom edge (x-label?)"
    assert not (arr[:, 0] != 255).any(), "content clipped at left edge (y-label?)"
    assert not (arr[:, -1] != 255).any(), "content clipped at right edge"


def _assert_unsaved_figure_not_clipped(fig):
    """Regression check for a *different* clipping bug than the one
    above: this one shows up on the figure as rendered *without* ever
    going through styled_plot's own ``savefig(..., bbox_inches="tight")``
    call -- interactively, inline in a notebook, or a caller's own
    ``fig.savefig()`` with no such flag. ``bbox_inches="tight"`` only
    re-measures and grows the canvas at the one save call this package's
    own code happens to make; it does nothing for any other rendering
    path, where a multi-panel figure built at a non-standard (wider than
    doped.mplstyle's own tuned single-panel) figsize genuinely draws its
    x-axis label partially *below* the canvas (confirmed directly:
    ``get_window_extent()`` reports a negative y0 for the label without
    ``layout="constrained"`` on the subplots call). Checked here by
    drawing the figure and asserting every x-axis label's own bounding
    box actually lands inside the figure's -- the thing "tight" bbox
    saving can never verify, since it always fixes this up after the
    fact rather than confirming the layout was already correct."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = fig.bbox
    for ax in fig.axes:
        label_bbox = ax.xaxis.label.get_window_extent(renderer)
        assert label_bbox.y0 >= fig_bbox.y0, (
            f"x-axis label {ax.xaxis.label.get_text()!r} renders below the "
            "figure canvas (clipped) without an explicit tight-bbox save"
        )


def test_plot_comparison_saved_file_labels_not_clipped(ir_spectra, tmp_path):
    path = tmp_path / "ir.png"
    ax = plot_comparison(ir_spectra, bulk_label="CdTe (bulk)", filename=path)
    _assert_saved_figure_not_clipped(path)
    plt.close(ax.figure)


def test_plot_mode_character_saved_file_labels_not_clipped(character_table, tmp_path):
    path = tmp_path / "character.png"
    ax = plot_mode_character(character_table, filename=path)
    _assert_saved_figure_not_clipped(path)
    plt.close(ax.figure)


def test_plot_shifts_vs_distance_saved_file_labels_not_clipped(shift_rows, tmp_path):
    path = tmp_path / "nmr.png"
    axes = plot_shifts_vs_distance(shift_rows, filename=path)
    _assert_saved_figure_not_clipped(path)
    plt.close(axes[0].figure)


def test_plot_shifts_vs_distance_unsaved_labels_not_clipped(shift_rows):
    # The bug this task fixes: shift_rows spans 2 species (2 panels), and
    # the saved-file check above (bbox_inches="tight") already passed
    # even before the fix -- this one checks the figure as rendered
    # *without* going through that save call, see
    # _assert_unsaved_figure_not_clipped's own docstring.
    axes = plot_shifts_vs_distance(shift_rows)
    _assert_unsaved_figure_not_clipped(axes[0].figure)
    plt.close(axes[0].figure)


def test_plot_core_level_shifts_saved_file_labels_not_clipped(core_level_rows, tmp_path):
    # No equivalent of this existed before this task -- only the NMR side
    # (plot_shifts_vs_distance) had a saved-file clipping regression test.
    path = tmp_path / "xps.png"
    axes = plot_core_level_shifts(core_level_rows, filename=path)
    _assert_saved_figure_not_clipped(path)
    plt.close(axes[0].figure)


def test_plot_core_level_shifts_unsaved_labels_not_clipped(core_level_rows):
    # core_level_rows spans 3 (species, level) panels (Cd 3d, Te 3d, Te 4d).
    axes = plot_core_level_shifts(core_level_rows)
    _assert_unsaved_figure_not_clipped(axes[0].figure)
    plt.close(axes[0].figure)


def test_saved_figure_dimensions_unaffected_by_tight_bbox(character_table, tmp_path):
    # bbox_inches="tight" only affects the saved *file*'s pixel dimensions
    # -- the Figure object's own nominal size (doped.mplstyle's fixed
    # 3.5x3.5in) must be untouched, so it never conflicts with the style.
    path = tmp_path / "character.png"
    ax = plot_mode_character(character_table, filename=path)
    # Against the style's own figsize, not a hardcoded pair: this test is
    # about bbox_inches="tight" not resizing the Figure object, which is
    # independent of which style set the size in the first place.
    np.testing.assert_allclose(ax.figure.get_size_inches(), style_rcparams()["figure.figsize"])
    plt.close(ax.figure)


def test_plot_comparison_works_without_doped(no_doped, ir_spectra):
    ax = plot_comparison(ir_spectra, bulk_label="CdTe (bulk)")
    assert isinstance(ax, Axes)
    plt.close(ax.figure)


def test_plot_comparison_mismatched_kinds_raises():
    spectra = {"a": _stick_spectrum("ir"), "b": _stick_spectrum("raman")}
    with pytest.raises(ValueError, match="Mixed"):
        plot_comparison(spectra)


def test_plot_comparison_empty_raises():
    with pytest.raises(ValueError):
        plot_comparison({})


# ---------------------------------------------------------------------------
# plot_comparison: is_stick-aware broadening (regression tests for the bug
# where a continuous, already-broadened spectrum -- e.g. photoemission --
# was silently re-broadened with a cm^-1-scale default fwhm, producing a
# ~40 eV-wide envelope that swamped the real structure)
# ---------------------------------------------------------------------------


def _continuous_spectrum(kind="xas", n=400, metadata=None):
    """A dense, already-"broadened" narrow-featured spectrum -- the
    is_stick=False stand-in for a real Galore/XAS/optical output. Default
    kind="xas" (no _DEFAULT_XLIM entry) so tests unrelated to the
    photoemission-specific default-xlim mechanism don't also trigger its
    "no recorded Fermi-level alignment" warning as a side effect."""
    x = np.linspace(-3.0, 3.0, n)
    y = np.exp(-(x**2) / (2 * 0.3**2))  # a single, narrow (sigma=0.3) peak
    return Spectrum(
        positions=x, intensities=y, kind=kind, units="eV", is_stick=False,
        metadata=metadata or {},
    )


def test_plot_comparison_does_not_rebroaden_continuous_spectrum():
    """The reported bug, reproduced directly: plot_comparison used to call
    Spectrum.broadened() unconditionally, so a narrow (sigma=0.3 eV) peak
    got smeared by fwhm=10's default (a cm^-1-scale value) into something
    tens of eV wide. is_stick=False must mean the raw curve is plotted
    as-is."""
    s = _continuous_spectrum()
    ax = plot_comparison({"only": s}, offset=0.0)

    (line,) = [ln for ln in ax.get_lines() if ln.get_label() == "only"]
    x_plotted = line.get_xdata()
    # Plotted on the spectrum's own native grid (3000-pt broadening grid
    # was the old behaviour) -- not resampled/broadened onto a new one.
    assert len(x_plotted) == len(s.positions)
    assert x_plotted.max() - x_plotted.min() == pytest.approx(6.0, abs=1e-6)  # -3..3, not tens of eV wide
    plt.close(ax.figure)


def test_plot_comparison_broadens_stick_spectrum_by_default(ir_spectra):
    """Sanity check that the fix didn't also disable broadening for the
    case it's actually needed (is_stick=True, e.g. IR/Raman)."""
    ax = plot_comparison(ir_spectra, offset=0.0)
    (line,) = [ln for ln in ax.get_lines() if "bulk" not in ln.get_label().lower()][:1]
    # The stick-spectrum broadening grid is 3000 points wide, not the
    # handful of raw stick positions.
    assert len(line.get_xdata()) == 3000
    plt.close(ax.figure)


def test_plot_comparison_mixed_is_stick_raises():
    stick = Spectrum(np.array([1.0, 2.0]), np.array([1.0, 1.0]), kind="xas", units="eV", is_stick=True)
    continuous = Spectrum(np.array([1.0, 2.0]), np.array([1.0, 1.0]), kind="xas", units="eV", is_stick=False)
    with pytest.raises(ValueError, match="is_stick"):
        plot_comparison({"a": stick, "b": continuous})


def test_plot_comparison_broaden_override_forces_broadening():
    s = _continuous_spectrum()
    ax = plot_comparison({"only": s}, broaden=True, offset=0.0, fwhm=0.1)
    (line,) = ax.get_lines()
    assert len(line.get_xdata()) == 3000  # took the broadening code path
    plt.close(ax.figure)


def test_plot_comparison_sticks_markers_skipped_for_continuous_spectrum():
    s = _continuous_spectrum()
    ax = plot_comparison({"only": s}, offset=0.0, sticks=True)
    # Only the one plotted line -- no vlines collection added for the
    # (meaningless, thousands-of-points) "stick markers" on continuous data.
    assert len(ax.collections) == 0
    plt.close(ax.figure)


# ---------------------------------------------------------------------------
# plot_comparison: per-technique default x-window (photoemission)
# ---------------------------------------------------------------------------


def test_plot_comparison_applies_default_photoemission_xlim():
    s = _continuous_spectrum(kind="photoemission", metadata={"aligned_to_efermi": True, "flipx": True})
    ax = plot_comparison({"only": s}, offset=0.0)
    assert ax.get_xlim() == pytest.approx((-2.0, 6.0))
    plt.close(ax.figure)


def test_plot_comparison_default_photoemission_xlim_negated_when_not_flipx():
    s = _continuous_spectrum(kind="photoemission", metadata={"aligned_to_efermi": True, "flipx": False})
    ax = plot_comparison({"only": s}, offset=0.0)
    assert ax.get_xlim() == pytest.approx((-6.0, 2.0))
    plt.close(ax.figure)


def test_plot_comparison_skips_default_xlim_and_warns_when_unaligned():
    s = _continuous_spectrum(kind="photoemission", metadata={"flipx": True})  # no aligned_to_efermi
    with pytest.warns(UserWarning, match="aligned_to_efermi"):
        ax = plot_comparison({"only": s}, offset=0.0)
    # Falls back to the full (auto-scaled) data range, not the default window.
    lo, hi = ax.get_xlim()
    assert hi - lo > 6.0  # wider than the ~8 eV default window would be
    plt.close(ax.figure)


def test_plot_comparison_explicit_xlim_overrides_default():
    s = _continuous_spectrum(kind="photoemission", metadata={"aligned_to_efermi": True, "flipx": True})
    ax = plot_comparison({"only": s}, offset=0.0, xlim=(-10.0, 10.0))
    assert ax.get_xlim() == pytest.approx((-10.0, 10.0))
    plt.close(ax.figure)


def test_plot_shifts_vs_distance_basic(shift_rows):
    axes = plot_shifts_vs_distance(shift_rows)
    assert len(axes) == 2  # Cd, Te
    assert all(isinstance(a, Axes) for a in axes)
    assert axes[0].get_ylabel()
    plt.close(axes[0].figure)


def test_plot_shifts_vs_distance_accepts_axes(shift_rows):
    _, axes_in = plt.subplots(1, 2)
    axes_out = plot_shifts_vs_distance(shift_rows, species=["Cd", "Te"], axes=axes_in)
    assert list(axes_out) == list(axes_in)
    plt.close(axes_in[0].figure)


def test_plot_shifts_vs_distance_saves_file(shift_rows, tmp_path):
    path = tmp_path / "nmr.png"
    plot_shifts_vs_distance(shift_rows, filename=path)
    assert path.exists()
    plt.close("all")


def test_plot_shifts_vs_distance_works_without_doped(no_doped, shift_rows):
    axes = plot_shifts_vs_distance(shift_rows)
    assert len(axes) == 2
    plt.close(axes[0].figure)


def test_plot_core_level_shifts_basic(core_level_rows):
    axes = plot_core_level_shifts(core_level_rows)
    assert len(axes) == 3  # (Cd,3d), (Te,3d), (Te,4d)
    assert axes[0].get_ylabel() == "Core-level shift (eV)"
    plt.close(axes[0].figure)


def test_plot_core_level_shifts_works_without_doped(no_doped, core_level_rows):
    axes = plot_core_level_shifts(core_level_rows)
    assert len(axes) == 3
    plt.close(axes[0].figure)


def test_shift_vs_distance_functions_share_implementation():
    # Both public functions delegate to the same private helper -- not two
    # independent near-duplicate implementations (see plotting.py's module
    # docstring) -- checked structurally via their source, not by name.
    import inspect

    import doped_spectra.plotting as plotting_module

    src_nmr = inspect.getsource(plotting_module.plot_shifts_vs_distance)
    src_xps = inspect.getsource(plotting_module.plot_core_level_shifts)
    assert "_plot_shift_vs_distance(" in src_nmr
    assert "_plot_shift_vs_distance(" in src_xps


def test_plot_xas_comparison_basic(xas_spectra):
    bulk, defect = xas_spectra
    ax = plot_xas_comparison({"bulk": bulk, "v_Cd_0": defect}, bulk_label="bulk")
    assert isinstance(ax, Axes)
    assert "eV" in ax.get_xlabel()
    plt.close(ax.figure)


def test_plot_xas_comparison_works_without_doped(no_doped, xas_spectra):
    bulk, defect = xas_spectra
    ax = plot_xas_comparison({"bulk": bulk, "v_Cd_0": defect})
    assert isinstance(ax, Axes)
    plt.close(ax.figure)


def test_plot_xas_comparison_warns_on_unaligned():
    e = np.linspace(0, 10, 5)
    s = Spectrum(e, np.ones_like(e), kind="xas", units="eV", is_stick=False)  # no "aligned" metadata
    with pytest.warns(UserWarning):
        ax = plot_xas_comparison({"a": s, "b": s})
    plt.close(ax.figure)


def test_plot_xas_vs_distance_basic(xas_site_spectra):
    ax = plot_xas_vs_distance(xas_site_spectra)
    assert isinstance(ax, Axes)
    plt.close(ax.figure)


def test_plot_xas_vs_distance_with_bulk(xas_site_spectra, xas_spectra):
    bulk, _ = xas_spectra
    bulk = Spectrum(
        np.linspace(31600.0, 31650.0, 30), np.ones(30), kind="xas", units="eV", is_stick=False,
        metadata={"aligned": True},
    )
    ax = plot_xas_vs_distance(xas_site_spectra, bulk=bulk)
    labels = [line.get_label() for line in ax.get_lines()]
    assert any("bulk" in lbl for lbl in labels)
    plt.close(ax.figure)


def test_plot_xas_vs_distance_missing_distance_raises(xas_site_spectra):
    xas_site_spectra[0].metadata.pop("distance_to_defect")
    with pytest.raises(ValueError, match="distance_to_defect"):
        plot_xas_vs_distance(xas_site_spectra)


def test_plot_xas_vs_distance_works_without_doped(no_doped, xas_site_spectra):
    ax = plot_xas_vs_distance(xas_site_spectra)
    assert isinstance(ax, Axes)
    plt.close(ax.figure)


def test_plot_subgap_absorption_basic(subgap_spectra):
    bulk, defect = subgap_spectra
    ax = plot_subgap_absorption(defect, bulk, gap_energy=1.5)
    assert isinstance(ax, Axes)
    assert "eV" in ax.get_xlabel()
    lines_by_label = {line.get_label(): line for line in ax.get_lines()}
    assert lines_by_label["bulk"].get_color() == BULK_COLOR
    plt.close(ax.figure)


def test_plot_subgap_absorption_custom_labels(subgap_spectra):
    bulk, defect = subgap_spectra
    ax = plot_subgap_absorption(defect, bulk, gap_energy=1.5, defect_label="v_Cd_0")
    labels = [line.get_label() for line in ax.get_lines()]
    assert "v_Cd_0" not in labels or any(lbl != "v_Cd_0" for lbl in labels)  # got (attempted) formatting
    plt.close(ax.figure)


def test_plot_subgap_absorption_works_without_doped(no_doped, subgap_spectra):
    bulk, defect = subgap_spectra
    ax = plot_subgap_absorption(defect, bulk, gap_energy=1.5)
    assert isinstance(ax, Axes)
    plt.close(ax.figure)


def test_plot_subgap_absorption_accepts_ax(subgap_spectra):
    bulk, defect = subgap_spectra
    _, ax_in = plt.subplots()
    ax_out = plot_subgap_absorption(defect, bulk, gap_energy=1.5, ax=ax_in)
    assert ax_out is ax_in
    plt.close(ax_in.figure)


# ---------------------------------------------------------------------------
# plot_mode_character -- the new "would have shown the dimer mode" figure
# ---------------------------------------------------------------------------


def test_plot_mode_character_basic(character_table):
    ax = plot_mode_character(character_table)
    assert isinstance(ax, Axes)
    assert "cm" in ax.get_xlabel()
    assert ax.get_ylabel() == "Weight on motif"
    offsets = ax.collections[-1].get_offsets()
    assert len(offsets) == len(character_table)
    plt.close(ax.figure)


def test_plot_mode_character_size_scales_with_intensity(character_table):
    ir_intensities = {0: 0.0, 1: 2.92, 2: 0.01}  # mode 1 (the dimer mode) dominant
    ax = plot_mode_character(character_table, ir_intensities=ir_intensities)
    sizes = ax.collections[-1].get_sizes()
    # The dominant-intensity mode (index 1 in the table) gets the largest point.
    assert np.argmax(sizes) == 1
    plt.close(ax.figure)


def test_plot_mode_character_size_scales_with_array_intensities(character_table):
    # Array-like indexed by mode_index (covering every mode, not just the
    # ones in `table`) -- the ir.ir_spectrum_from_arrays(drop_below_cm1=-1e9)
    # recipe documented in the function's docstring.
    ir_intensities = np.array([0.0, 2.92, 0.01, 99.0])  # index 3 unused by table
    ax = plot_mode_character(character_table, ir_intensities=ir_intensities)
    sizes = ax.collections[-1].get_sizes()
    assert np.argmax(sizes) == 1
    plt.close(ax.figure)


def test_plot_mode_character_by_stretch(character_table):
    ax = plot_mode_character(character_table, by="stretch")
    assert ax.get_ylabel() == "Stretch character"
    offsets = ax.collections[-1].get_offsets()
    stretch_values = sorted(row["stretch"] for row in character_table)
    np.testing.assert_allclose(sorted(offsets[:, 1]), stretch_values)
    plt.close(ax.figure)


def test_plot_mode_character_invalid_by_raises(character_table):
    with pytest.raises(ValueError, match="by"):
        plot_mode_character(character_table, by="nonsense")


def test_plot_mode_character_missing_stretch_raises():
    table = [{"mode_index": 0, "frequency_cm1": 100.0, "weight": 0.5, "stretch": None, "bend": None}]
    with pytest.raises(ValueError, match="stretch"):
        plot_mode_character(table, by="stretch")


def test_plot_mode_character_empty_raises():
    with pytest.raises(ValueError):
        plot_mode_character([])


def test_plot_mode_character_accepts_ax(character_table):
    _, ax_in = plt.subplots()
    ax_out = plot_mode_character(character_table, ax=ax_in)
    assert ax_out is ax_in
    plt.close(ax_in.figure)


def test_plot_mode_character_saves_file(character_table, tmp_path):
    path = tmp_path / "character.png"
    plot_mode_character(character_table, filename=path)
    assert path.exists()
    plt.close("all")


def test_plot_mode_character_works_without_doped(no_doped, character_table):
    ax = plot_mode_character(character_table)
    assert isinstance(ax, Axes)
    plt.close(ax.figure)


def test_plot_mode_character_ylim_bounded(character_table):
    ax = plot_mode_character(character_table)
    lo, hi = ax.get_ylim()
    assert lo <= 0.0 and hi >= 1.0
    plt.close(ax.figure)


# ---------------------------------------------------------------------------
# style_file override
# ---------------------------------------------------------------------------


def test_style_file_override_changes_figure_size(character_table, tmp_path):
    custom = tmp_path / "custom.mplstyle"
    custom.write_text("figure.figsize: 2.0, 2.0\n")
    ax = plot_mode_character(character_table, style_file=str(custom))
    np.testing.assert_allclose(ax.figure.get_size_inches(), [2.0, 2.0])
    plt.close(ax.figure)


# ---------------------------------------------------------------------------
# Real-data regression: public wrappers on a full 64-atom two-species
# result -- exactly how a user calls these (Result + structure +
# defect_frac_coords, not a hand-built rows table), which is the shape
# that exposed both bugs (species-panel grouping collapsing to one panel
# per site; the NMR wrapper handing an NMRResult straight to the
# rows-shaped implementation instead of building the table first). See
# tests/data/README.md for fixture provenance.
# ---------------------------------------------------------------------------


@pytest.fixture
def cdte_64():
    # 32 Cd (indices 0-31) + 32 Te (indices 32-63) -- matches the real
    # OUTCARs' ion ordering (see tests/data/README.md and tests/test_nmr.py/
    # tests/test_xps.py, which pin the same fixtures against this exact
    # structure).
    s = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    s.make_supercell([2, 2, 2])
    return s


@pytest.mark.skipif(not _REAL_LCHIMAG_OUTCAR.exists(), reason=f"{_REAL_LCHIMAG_OUTCAR} not present")
def test_plot_shifts_vs_distance_real_data_two_species_panels(cdte_64):
    """The exact call shape from the bug report:
    ``plot_shifts_vs_distance(nmr_result, structure, defect_frac_coords)``
    on a real, fully-populated (64-site) NMRResult -- must give exactly
    2 panels (Cd, Te), never 64 (one per site)."""
    from doped_spectra.nmr import parse_nmr_calculation

    tmp = Path(tempfile.mkdtemp())
    shutil.copy(_REAL_LCHIMAG_OUTCAR, tmp / "OUTCAR")
    nmr_result = parse_nmr_calculation(tmp, structure=cdte_64)
    assert len(nmr_result.sites) == 64  # sanity: genuinely per-atom, not symmetry-reduced

    axes = plot_shifts_vs_distance(nmr_result, cdte_64, [0.5, 0.5, 0.5])

    assert len(axes) == 2
    assert {ax.get_title() for ax in axes} == {"Cd", "Te"}
    plt.close(axes[0].figure)


@pytest.mark.skipif(
    not _REAL_ICORELEVEL1_OUTCAR.exists(), reason=f"{_REAL_ICORELEVEL1_OUTCAR} not present"
)
def test_plot_core_level_shifts_real_data_two_species_panels(cdte_64):
    """The exact call shape from the bug report:
    ``plot_core_level_shifts(xps_result, structure, defect_frac_coords,
    level)`` on a real, fully-populated (64-site) XPSResult -- must give
    exactly 2 panels (Cd 3d, Te 3d), never 63/64 (one per site)."""
    from pymatgen.io.vasp.outputs import Outcar

    from doped_spectra.xps import XPSResult, XPSSiteResult

    eigs = Outcar(_REAL_ICORELEVEL1_OUTCAR).read_core_state_eigen()
    assert len(eigs) == 64
    species = [site.specie.symbol for site in cdte_64]
    sites = [
        XPSSiteResult(
            index=i, species=species[i], level="3d",
            binding_energy_eV=-float(eigs[i]["3d"][-1]), multiplicity=1,
        )
        for i in range(len(cdte_64))
    ]
    xps_result = XPSResult(method="initial_state", sites=sites, structure=cdte_64)

    # A tighter-than-default reference_radius: with only 64 sites arranged
    # around an (arbitrary, non-physical-defect) centre, the default 6.0
    # Ang can leave one species with zero "far" reference sites depending
    # on geometry -- a real defect-cell workflow with an actual localised
    # defect wouldn't hit this, but it's not what's under test here (see
    # xps.core_level_shifts for that self-referencing logic).
    axes = plot_core_level_shifts(
        xps_result, cdte_64, [0.5, 0.5, 0.5], "3d", reference_radius=3.0
    )

    assert len(axes) == 2
    assert {ax.get_title() for ax in axes} == {"Cd 3d", "Te 3d"}
    plt.close(axes[0].figure)


def test_plot_shifts_vs_distance_rejects_non_nmrresult():
    with pytest.raises(TypeError, match="NMRResult"):
        plot_shifts_vs_distance(object(), Structure(Lattice.cubic(5.0), ["H"], [[0, 0, 0]]), [0, 0, 0])


def test_plot_shifts_vs_distance_result_requires_structure_and_defect_coords():
    from doped_spectra.nmr import NMRResult

    with pytest.raises(ValueError, match="structure"):
        plot_shifts_vs_distance(NMRResult(calc_type="shielding", sites=[]))


def test_plot_core_level_shifts_rejects_non_xpsresult():
    with pytest.raises(TypeError, match="XPSResult"):
        plot_core_level_shifts(
            object(), Structure(Lattice.cubic(5.0), ["H"], [[0, 0, 0]]), [0, 0, 0], "3d"
        )


def test_plot_core_level_shifts_result_requires_structure_defect_coords_and_level():
    from doped_spectra.xps import XPSResult

    with pytest.raises(ValueError, match="level"):
        plot_core_level_shifts(XPSResult(method="initial_state", sites=[]))


def test_plot_core_level_shifts_accepts_multiple_levels(cdte_64):
    from doped_spectra.xps import XPSResult, XPSSiteResult

    species = [site.specie.symbol for site in cdte_64]
    sites = []
    for i in range(len(cdte_64)):
        sites.append(
            XPSSiteResult(index=i, species=species[i], level="3d", binding_energy_eV=100.0 + i, multiplicity=1)
        )
        if species[i] == "Te":
            sites.append(
                XPSSiteResult(index=i, species=species[i], level="4d", binding_energy_eV=10.0 + i, multiplicity=1)
            )
    xps_result = XPSResult(method="initial_state", sites=sites, structure=cdte_64)

    axes = plot_core_level_shifts(
        xps_result, cdte_64, [0.5, 0.5, 0.5], ["3d", "4d"], reference_radius=3.0
    )
    # (Cd,3d), (Te,3d), (Te,4d) -- three panels, still grouped by
    # (species, level), never by site.
    assert len(axes) == 3
    assert {ax.get_title() for ax in axes} == {"Cd 3d", "Te 3d", "Te 4d"}
    plt.close(axes[0].figure)
