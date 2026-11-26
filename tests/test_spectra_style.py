"""Tests for the figure-style layer: the palette, the three presets, the
public entry points re-exported from ``plotting``, and the properties the
style is supposed to guarantee (no import-time or post-call global state,
user overrides winning, fonts that always resolve).

Deliberately asserts on *properties* rather than exact numbers wherever a
number is a taste decision -- "the presentation preset has larger text and
heavier lines than paper" is a real invariant worth locking down; "the
paper preset's font size is exactly 9.0" is just today's value.
"""

from __future__ import annotations

import subprocess
import sys

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from doped_spectra._spectra_style import (  # noqa: E402
    PALETTE,
    PRESETS,
    SERIES_COLORS,
    doped_spectra_style,
    montserrat_available,
    resolve_font_stack,
    set_doped_spectra_style,
    spectra_palette,
    style_rcparams,
)
from doped_spectra.plotting import plot_comparison  # noqa: E402

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------


def test_palette_contains_the_documented_colours():
    for name, value in (
        ("blue", "#0072B2"),
        ("vermilion", "#D55E00"),
        ("green", "#009E73"),
        ("purple", "#CC79A7"),
        ("charcoal", "#343A40"),
        ("grey", "#7A8288"),
        ("grid", "#D9DEE5"),
    ):
        assert PALETTE[name] == value


def test_spectra_palette_cycles_rather_than_inventing_colours():
    full = spectra_palette()
    assert full == list(SERIES_COLORS)
    assert spectra_palette(3) == full[:3]
    # Asking for more than the cycle repeats it, as matplotlib's own
    # prop_cycle does -- it does not fabricate new hues.
    longer = spectra_palette(len(full) + 2)
    assert longer[: len(full)] == full
    assert longer[len(full):] == full[:2]


def test_spectra_palette_rejects_a_negative_count():
    with pytest.raises(ValueError, match="non-negative"):
        spectra_palette(-1)


def test_series_colours_exclude_low_contrast_yellow():
    """Okabe & Ito's yellow is CVD-safe but unreadable as a thin line on
    white, so it is deliberately not in the series cycle."""
    assert "#F0E442" not in SERIES_COLORS


def test_first_four_series_colours_are_distinct_in_greyscale():
    """Greyscale separation is what makes a figure survive black-and-white
    printing. It holds for the first four colours -- the ones a typical
    bulk-vs-defect or few-defect figure actually reaches for -- and
    deliberately not for all six: orange and sky blue are far apart in hue
    but nearly identical in luminance (0.638 vs 0.643), which is recorded
    in _spectra_style's docstring rather than papered over here."""

    def luminance(hex_colour: str) -> float:
        r, g, b = (int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    lums = sorted(luminance(c) for c in SERIES_COLORS[:4])
    assert all(b - a > 0.03 for a, b in zip(lums, lums[1:]))


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", PRESETS)
def test_every_preset_produces_valid_rcparams(preset):
    params = style_rcparams(preset)
    # Applying them must not raise -- a typo'd rcParam key would.
    with matplotlib.rc_context(params):
        assert matplotlib.rcParams["axes.spines.top"] is False
        assert matplotlib.rcParams["axes.spines.right"] is False
        assert matplotlib.rcParams["lines.solid_capstyle"] == "round"
        assert matplotlib.rcParams["legend.frameon"] is False
        assert matplotlib.rcParams["xtick.direction"] == "out"
        assert matplotlib.rcParams["ytick.direction"] == "out"


def test_unknown_preset_is_rejected():
    with pytest.raises(ValueError, match="Unknown preset"):
        style_rcparams("neon")


def test_presentation_is_bigger_and_heavier_than_paper():
    paper, presentation = style_rcparams("paper"), style_rcparams("presentation")
    assert presentation["font.size"] > paper["font.size"]
    assert presentation["lines.linewidth"] > paper["lines.linewidth"]
    assert presentation["figure.figsize"][0] > paper["figure.figsize"][0]


def test_paper_preset_is_vector_friendly_and_300_to_400_dpi():
    params = style_rcparams("paper")
    assert params["pdf.fonttype"] == 42  # embedded glyphs, not outlines
    assert params["ps.fonttype"] == 42
    assert params["svg.fonttype"] == "none"  # SVG text stays text
    assert 300 <= params["figure.dpi"] <= 400
    assert 300 <= params["savefig.dpi"] <= 400


def test_dark_preset_inverts_ink_and_ground_but_keeps_series_colours():
    light, dark = style_rcparams("paper"), style_rcparams("dark")
    assert dark["figure.facecolor"] == PALETTE["dark_ground"]
    assert dark["text.color"] == PALETTE["dark_ink"]
    assert dark["axes.facecolor"] != light["axes.facecolor"]
    # Semantic colours survive the move to a dark slide: a blue curve is
    # still the same blue, so the figure keeps its meaning.
    assert dark["axes.prop_cycle"] == light["axes.prop_cycle"]


def test_publication_preset_is_the_single_column_journal_spec():
    """Exact numbers here, unlike the presets above: these are what a
    journal's figure guidelines ask for, not a taste decision."""
    params = style_rcparams("publication")
    assert params["figure.figsize"] == (3.35, 2.5)
    assert params["figure.dpi"] == params["savefig.dpi"] == 600
    assert params["font.size"] == params["axes.labelsize"] == 7.0
    assert params["xtick.labelsize"] == params["ytick.labelsize"] == 6.5
    assert params["legend.fontsize"] == 6.5
    assert params["lines.linewidth"] == 1.0
    assert params["axes.linewidth"] == 0.6
    assert params["font.sans-serif"][:2] == ["Arial", "Helvetica"]
    assert params["savefig.transparent"] is False
    assert params["savefig.facecolor"] == "white"
    # The same semantic colours as every other preset.
    assert params["axes.prop_cycle"] == style_rcparams("paper")["axes.prop_cycle"]


def test_an_explicit_font_goes_before_the_publication_fonts():
    stack = style_rcparams("publication", font="Fira Sans")["font.sans-serif"]
    assert stack[:3] == ["Fira Sans", "Arial", "Helvetica"]
    assert stack[-1] == "DejaVu Sans"


# ---------------------------------------------------------------------------
# Fonts
# ---------------------------------------------------------------------------


def test_montserrat_is_first_with_resolvable_fallbacks():
    stack = resolve_font_stack()
    assert stack[0] == "Montserrat"
    # DejaVu Sans ships with matplotlib, so the stack can never dead-end
    # in a missing font (which is what produces findfont warnings).
    assert stack[-1] == "DejaVu Sans"


def test_requested_font_goes_first_without_losing_the_fallbacks():
    stack = resolve_font_stack("Fira Sans")
    assert stack[0] == "Fira Sans"
    assert "DejaVu Sans" in stack
    assert stack.count("Fira Sans") == 1

    listed = resolve_font_stack(["Fira Sans", "Montserrat"])
    assert listed[:2] == ["Fira Sans", "Montserrat"]
    assert listed.count("Montserrat") == 1  # not duplicated by the fallbacks


def test_style_renders_without_font_warnings_even_if_montserrat_is_absent(tmp_path, recwarn):
    """The fallback stack must absorb a missing face silently -- asking
    for a font that certainly isn't installed stands in for a machine
    without Montserrat."""
    with doped_spectra_style("paper", font="Definitely Not An Installed Face"):
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        ax.set_xlabel("Energy (eV)")
        fig.savefig(tmp_path / "f.png")
        plt.close(fig)
    assert [w for w in recwarn.list if "findfont" in str(w.message)] == []


def test_montserrat_available_reports_without_changing_behaviour():
    assert isinstance(montserrat_available(), bool)


# ---------------------------------------------------------------------------
# Global-state hygiene -- the constraint that makes this safe to import
# ---------------------------------------------------------------------------


def test_importing_the_package_does_not_touch_global_rcparams():
    """Checked in a *subprocess*: the point is what a bare import does to
    a fresh interpreter, which can't be observed once this test session
    has already imported everything."""
    code = (
        "import matplotlib; matplotlib.use('Agg');\n"
        "import matplotlib.pyplot as plt;\n"
        "before = {k: plt.rcParams[k] for k in "
        "('axes.spines.top','font.size','lines.linewidth','axes.edgecolor','axes.prop_cycle')};\n"
        "import doped_spectra, doped_spectra.plotting;\n"
        "after = {k: plt.rcParams[k] for k in before};\n"
        "assert before == after, f'import changed rcParams: {before} -> {after}';\n"
        "print('clean')"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert "clean" in result.stdout


def test_plotting_a_figure_does_not_leak_style_into_global_rcparams(ir_like_spectra):
    """Regression for the old ``plt.style.use`` inside the decorator: a
    plot call used to permanently restyle the process, so a user's own
    unrelated figures changed appearance after importing this package."""
    watched = ("axes.spines.top", "font.size", "lines.linewidth", "axes.edgecolor")
    before = {k: plt.rcParams[k] for k in watched}

    ax = plot_comparison(ir_like_spectra)
    plt.close(ax.figure)

    assert {k: plt.rcParams[k] for k in watched} == before


def test_context_manager_restores_previous_rcparams():
    before = plt.rcParams["axes.edgecolor"]
    with doped_spectra_style("dark"):
        assert plt.rcParams["axes.facecolor"] == PALETTE["dark_ground"]
    assert plt.rcParams["axes.edgecolor"] == before


def test_set_doped_spectra_style_is_global_and_explicit(monkeypatch):
    """The one function that *does* mutate global state, because the
    caller asked it to."""
    with matplotlib.rc_context():  # scope the mutation to this test
        applied = set_doped_spectra_style("presentation")
        assert plt.rcParams["font.size"] == applied["font.size"]
        assert plt.rcParams["axes.spines.right"] is False


def test_user_overrides_win_over_the_preset():
    params = style_rcparams("paper")
    applied = None
    with matplotlib.rc_context():
        applied = set_doped_spectra_style("paper", **{"figure.figsize": (9.0, 2.0)})
        assert tuple(plt.rcParams["figure.figsize"]) == (9.0, 2.0)
    assert applied["figure.figsize"] == (9.0, 2.0)
    assert params["figure.figsize"] != (9.0, 2.0)  # ... and not by accident


def test_explicit_style_file_still_wins_over_the_house_style(tmp_path, ir_like_spectra):
    """A caller-supplied mplstyle must beat the house style. Asserted
    against the *house-style* result rather than the file's raw figsize:
    plot_comparison deliberately derives its figure size from whatever
    style is in force (wider, and taller per stacked spectrum), so the
    observable is "the custom style drove the geometry", not "the figure
    is exactly 2x2"."""
    custom = tmp_path / "custom.mplstyle"
    custom.write_text("figure.figsize: 2.0, 2.0\n")

    styled = plot_comparison(ir_like_spectra, style_file=str(custom))
    custom_size = tuple(styled.figure.get_size_inches())
    plt.close(styled.figure)

    default = plot_comparison(ir_like_spectra)
    default_size = tuple(default.figure.get_size_inches())
    plt.close(default.figure)

    assert custom_size != default_size
    # 2.0-wide base, doubled by plot_comparison's own scaling.
    assert custom_size[0] == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# The style as actually applied to a figure
# ---------------------------------------------------------------------------


@pytest.fixture
def ir_like_spectra():
    import numpy as np

    from doped_spectra.core import Spectrum

    rng = np.random.default_rng(0)
    return {
        name: Spectrum(
            positions=np.linspace(100.0, 200.0, 12),
            intensities=rng.random(12),
            kind="ir",
            units="cm-1",
            is_stick=True,
        )
        for name in ("bulk", "v_Cd_0")
    }


def test_plot_uses_the_house_style_by_default(ir_like_spectra):
    ax = plot_comparison(ir_like_spectra)
    assert ax.spines["top"].get_visible() is False
    assert ax.spines["right"].get_visible() is False
    assert ax.spines["left"].get_visible() is True
    plt.close(ax.figure)


def test_default_preset_is_honoured_by_plotting_calls(ir_like_spectra):
    from doped_spectra.plotting import set_default_preset

    try:
        set_default_preset("presentation")
        big = plot_comparison(ir_like_spectra)
        big_size = tuple(big.figure.get_size_inches())
        plt.close(big.figure)

        set_default_preset("paper")
        small = plot_comparison(ir_like_spectra)
        small_size = tuple(small.figure.get_size_inches())
        plt.close(small.figure)
    finally:
        set_default_preset("paper")

    assert big_size[0] > small_size[0]


def test_set_default_preset_rejects_an_unknown_preset():
    from doped_spectra.plotting import set_default_preset

    with pytest.raises(ValueError, match="Unknown preset"):
        set_default_preset("neon")


def test_bulk_trace_is_charcoal_not_pure_black(ir_like_spectra):
    ax = plot_comparison(ir_like_spectra, bulk_label="bulk", offset=0.0)
    bulk_line = next(line for line in ax.get_lines() if line.get_label() == "bulk")
    assert bulk_line.get_color() == PALETTE["charcoal"]
    assert bulk_line.get_color() not in ("k", "black", "#000000")
    plt.close(ax.figure)


def test_defect_traces_use_the_colour_blind_safe_palette(ir_like_spectra):
    ax = plot_comparison(ir_like_spectra, bulk_label="bulk", offset=0.0)
    defect_line = next(line for line in ax.get_lines() if line.get_label() != "bulk")
    assert defect_line.get_color() in SERIES_COLORS
    plt.close(ax.figure)


def test_an_explicit_colormap_still_overrides_the_palette(ir_like_spectra):
    """User-supplied colours must win -- the palette is a default, not a
    policy."""
    ax = plot_comparison(ir_like_spectra, bulk_label="bulk", offset=0.0, colormap="plasma")
    defect_line = next(line for line in ax.get_lines() if line.get_label() != "bulk")
    assert defect_line.get_color() not in SERIES_COLORS
    plt.close(ax.figure)


def test_legend_moves_outside_the_axes_when_there_are_many_traces():
    import numpy as np

    from doped_spectra.core import Spectrum

    rng = np.random.default_rng(1)
    many = {
        f"v_Cd_{i}": Spectrum(
            positions=np.linspace(100.0, 200.0, 12), intensities=rng.random(12),
            kind="ir", units="cm-1", is_stick=True,
        )
        for i in range(6)
    }
    ax = plot_comparison(many)
    # Anchored past the right-hand edge of the axes, i.e. off the data.
    assert ax.get_legend().get_bbox_to_anchor() is not None
    x_anchor = ax.get_legend().get_bbox_to_anchor().transformed(ax.transAxes.inverted()).x0
    assert x_anchor > 1.0
    plt.close(ax.figure)

    few = dict(list(many.items())[:2])
    ax2 = plot_comparison(few)
    assert ax2.get_legend() is not None
    plt.close(ax2.figure)


def test_direct_labels_replace_the_legend_for_offset_stacks():
    import numpy as np

    from doped_spectra.core import Spectrum

    rng = np.random.default_rng(2)
    spectra = {
        f"v_Cd_{i}": Spectrum(
            positions=np.linspace(100.0, 200.0, 12), intensities=rng.random(12),
            kind="ir", units="cm-1", is_stick=True,
        )
        for i in range(3)
    }
    ax = plot_comparison(spectra, offset=1.1, direct_labels=True)
    assert ax.get_legend() is None
    assert len(ax.texts) == 3
    plt.close(ax.figure)


def test_direct_labels_are_off_by_default():
    """Additive parameter: the default must be exactly the old behaviour."""
    import inspect

    sig = inspect.signature(plot_comparison)
    assert sig.parameters["direct_labels"].default is False
