"""Tests for the figure-style flags on `spec ... plot`, and for the
transparent-by-default save.

Deliberately **no pixel-by-pixel comparison**. What is asserted is what
can be stated exactly: the alpha channel of a corner pixel (a saved
figure either has a transparent background or it does not), the file's
format signature, and the rcParams actually in force inside the plotting
call -- captured through a stub plot function rather than inferred from
an image, since "did --colors reach the colour cycle" is a question
about rcParams, not about pixels.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from doped_spectra import cli  # noqa: E402
from doped_spectra._doped_style import DEFAULT_TRANSPARENT, styled_plot  # noqa: E402
from doped_spectra._spectra_style import PRESETS, doped_spectra_style  # noqa: E402
from doped_spectra.plotting import FigureOverrides, figure_overrides  # noqa: E402

Image = pytest.importorskip("PIL.Image", reason="pillow is in the 'tests' extra")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _close_figures():
    """Every test here draws; matplotlib's pyplot keeps figures alive
    until closed, and this module would otherwise trip its own
    "more than 20 figures" warning."""
    yield
    plt.close("all")


@pytest.fixture
def spectrum_json(tmp_path):
    """A minimal continuous Spectrum JSON, i.e. what `parse` writes."""
    path = tmp_path / "spectrum.json"
    path.write_text(
        json.dumps(
            {
                "positions": [1.0, 2.0, 3.0, 4.0],
                "intensities": [1.0, 2.0, 1.5, 0.5],
                "kind": "ir",
                "units": "cm-1",
                "is_stick": False,
                "labels": None,
                "metadata": {},
            }
        )
    )
    return path


def _corner_alpha(path) -> int:
    """Alpha of the top-left pixel: 0 for a transparent background, 255
    for an opaque one. One pixel, not a comparison."""
    with Image.open(path) as image:
        return image.convert("RGBA").getpixel((0, 0))[3]


def _plot(spectrum_json, output, *flags) -> int:
    return cli.main(
        ["ir", "plot", "--input", str(spectrum_json), "--output", str(output), *flags]
    )


@styled_plot(family="spectrum")
def _probe(style_file=None, filename=None):
    """A stub plot function that records the rcParams in force inside the
    decorator, which is the only place they can be observed."""
    figure, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    _probe.seen = {
        "figure.figsize": tuple(plt.rcParams["figure.figsize"]),
        "figure.dpi": plt.rcParams["figure.dpi"],
        "savefig.dpi": plt.rcParams["savefig.dpi"],
        "font.size": plt.rcParams["font.size"],
        "axes.labelsize": plt.rcParams["axes.labelsize"],
        "font.family": list(plt.rcParams["font.family"]),
        "axes.prop_cycle": plt.rcParams["axes.prop_cycle"].by_key().get("color"),
        "figure.facecolor": plt.rcParams["figure.facecolor"],
        "figure.edgecolor": plt.rcParams["figure.edgecolor"],
        "axes.grid": plt.rcParams["axes.grid"],
        "text.color": plt.rcParams["text.color"],
        "axes.labelcolor": plt.rcParams["axes.labelcolor"],
        "xtick.color": plt.rcParams["xtick.color"],
        "lines.linewidth": plt.rcParams["lines.linewidth"],
    }
    return figure


def _seen(overrides=None, **kwargs):
    with figure_overrides(overrides):
        _probe(**kwargs)
    return _probe.seen


# ---------------------------------------------------------------------------
# Transparent by default
# ---------------------------------------------------------------------------


def test_saved_figures_are_transparent_by_default(spectrum_json, tmp_path):
    """The headline behaviour: no white rectangle around a figure dropped
    into a slide."""
    output = tmp_path / "default.png"
    assert _plot(spectrum_json, output) == 0
    assert _corner_alpha(output) == 0


def test_no_transparent_restores_an_opaque_background(spectrum_json, tmp_path):
    output = tmp_path / "opaque.png"
    assert _plot(spectrum_json, output, "--no-transparent") == 0
    assert _corner_alpha(output) == 255


def test_transparent_can_be_asked_for_explicitly(spectrum_json, tmp_path):
    """Redundant with the default today, and worth having anyway: it must
    keep working if the default ever moves."""
    output = tmp_path / "explicit.png"
    assert _plot(spectrum_json, output, "--transparent") == 0
    assert _corner_alpha(output) == 0


def test_the_declared_default_and_the_saved_file_agree():
    """``DEFAULT_TRANSPARENT`` is what the decorator passes to savefig,
    and the house style's ``savefig.transparent`` says the same thing --
    so inspecting rcParams cannot contradict the files written."""
    from doped_spectra._spectra_style import style_rcparams

    assert DEFAULT_TRANSPARENT is True
    assert style_rcparams("paper")["savefig.transparent"] is DEFAULT_TRANSPARENT


def test_the_python_api_is_transparent_too(tmp_path):
    """Not a CLI-only behaviour: the decorator is where it lives, so a
    direct plotting call gets it as well."""
    output = tmp_path / "api.png"
    _probe(filename=output)
    assert _corner_alpha(output) == 0


def test_report_figures_are_transparent(tmp_path, monkeypatch):
    """`spec report` writes figures through the same decorator, so the
    default reaches them without report needing to know."""
    from doped_spectra.core import Spectrum
    from doped_spectra.plotting import plot_comparison

    output = tmp_path / "report_like.png"
    spectrum = Spectrum(
        positions=np.array([1.0, 2.0, 3.0]),
        intensities=np.array([1.0, 2.0, 1.0]),
        kind="ir",
        units="cm-1",
        is_stick=False,
    )
    plot_comparison({"defect": spectrum}, filename=str(output))
    assert _corner_alpha(output) == 0


# ---------------------------------------------------------------------------
# The dark preset, which is the point of transparency
# ---------------------------------------------------------------------------


def test_dark_preset_inverts_the_ink():
    """Transparent + charcoal ink is invisible on a dark slide, so the
    `dark` preset has to invert text, axes and ticks -- otherwise it
    would be useless with a transparent background, which is exactly
    when it is needed."""
    light = _seen(FigureOverrides(preset="paper"))
    dark = _seen(FigureOverrides(preset="dark"))

    for key in ("text.color", "axes.labelcolor", "xtick.color"):
        assert light[key] != dark[key]
        # Luminance up, not merely different.
        assert _luminance(dark[key]) > _luminance(light[key])


def _luminance(colour) -> float:
    from matplotlib.colors import to_rgb

    red, green, blue = to_rgb(colour)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


# ---------------------------------------------------------------------------
# The publication preset: its dpi and opaque background reach the file
# ---------------------------------------------------------------------------


def _saved_dpi(path) -> tuple[float, float]:
    """The resolution written into the PNG's pHYs chunk, in whole pixels
    per metre (so 600 dpi reads back as 599.9988 and 150 as 150.0124)."""
    with Image.open(path) as image:
        return image.info["dpi"]


def test_a_publication_figure_is_saved_at_600_dpi_and_opaque(tmp_path):
    """The preset's dpi and background must still be in force when the
    file is written, not only when the figure is made. Run inside the
    paper style applied globally (as ``set_doped_spectra_style("paper")``
    leaves a session: 400 dpi, transparent), so a save that fell back to
    the session's settings would show here."""
    output = tmp_path / "publication.png"
    with doped_spectra_style("paper"), figure_overrides(FigureOverrides(preset="publication")):
        figure = _probe(filename=output)
        pad = plt.rcParams["savefig.pad_inches"]

    assert tuple(figure.get_size_inches()) == pytest.approx((3.35, 2.5))
    assert _saved_dpi(output) == pytest.approx((600.0, 600.0), abs=0.05)

    # bbox_inches="tight" sizes the file to the drawn content plus the
    # pad, so that, at 600 dpi and in the preset's own fonts, is the pixel
    # size to expect.
    with doped_spectra_style("publication"):
        bbox = figure.get_tightbbox(figure.canvas.get_renderer()).padded(pad)
    with Image.open(output) as image:
        width, height = image.size
        rgba = image.convert("RGBA")
        alpha_range = rgba.getextrema()[3]
        corner = rgba.getpixel((0, 0))
    assert width == pytest.approx(bbox.width * 600, abs=2)
    assert height == pytest.approx(bbox.height * 600, abs=2)

    assert alpha_range == (255, 255)  # no transparent pixel anywhere
    assert corner == (255, 255, 255, 255)  # a white ground


@pytest.mark.parametrize("preset", PRESETS)
def test_a_saved_pdf_carries_the_preset_font_as_truetype(tmp_path, preset):
    """Fonts are looked up when the file is drawn, not when the figure
    is made, so they too must be in force at save time: the face the
    preset's stack resolves to on this machine (Montserrat for the house
    presets, Arial or Helvetica for ``publication``, where installed),
    embedded as Type 42 (``pdf.fonttype``) rather than as Type 3
    outlines. Asserted against what matplotlib resolves here, so it holds
    whichever fonts the machine has."""
    import re

    from matplotlib import font_manager
    from matplotlib.ft2font import FT2Font

    output = tmp_path / f"{preset}.pdf"
    with figure_overrides(FigureOverrides(preset=preset)):
        _probe(filename=output)
    with doped_spectra_style(preset):
        # A list: a bare string alone would be parsed as a fontconfig pattern.
        sans = font_manager.FontProperties(family=["sans-serif"])
        expected = FT2Font(font_manager.findfont(sans)).postscript_name

    pdf = output.read_bytes()
    embedded = set(re.findall(rb"/BaseFont /(?:[A-Z]{6}\+)?([A-Za-z0-9-]+)", pdf))
    assert expected.encode() in embedded
    assert b"/Subtype /Type3" not in pdf


def test_publication_is_opaque_from_the_cli_too(spectrum_json, tmp_path, capsys):
    output = tmp_path / "publication_cli.png"
    assert _plot(spectrum_json, output, "--style-preset", "publication", "--verbose") == 0
    assert _corner_alpha(output) == 255
    assert _saved_dpi(output) == pytest.approx((600.0, 600.0), abs=0.05)
    # --verbose names the preset, not the package default, as the source.
    assert "transparent = False" in capsys.readouterr().out


def _stick_spectra(n: int) -> dict:
    from doped_spectra.core import Spectrum

    rng = np.random.default_rng(4)
    return {
        f"trace {i}": Spectrum(
            positions=np.linspace(100.0, 200.0, 8), intensities=rng.random(8),
            kind="ir", units="cm-1", is_stick=True,
        )
        for i in range(n)
    }


def _panel_rows() -> list[dict]:
    """Three (species, level) panels, as plot_core_level_shifts draws."""
    return [
        {"site_index": i, "species": species, "level": level,
         "distance_ang": 2.0 + i, "shift_eV": 0.1 * (i - 2)}
        for i, (species, level) in enumerate(
            [("Cd", "3d"), ("Cd", "3d"), ("Te", "3d"), ("Te", "4d"), ("Te", "4d")]
        )
    ]


def _saved_width_in(path) -> float:
    with Image.open(path) as image:
        return image.size[0] / image.info["dpi"][0]


# The widest a one-column file may be: the column, plus the pad
# bbox_inches="tight" puts on either side.
_COLUMN_FILE_WIDTH = 3.35 + 2 * plt.rcParams["savefig.pad_inches"] + 0.01


@pytest.mark.parametrize("n_traces", [2, 6])
def test_a_publication_comparison_is_one_column_wide(tmp_path, n_traces):
    """plot_comparison draws a stacked comparison at twice the preset's
    width; under `publication` the same figure is fitted to the column,
    its height halved with its width. Six traces put the legend outside
    the axes, which must not widen the file past the column either."""
    from doped_spectra.plotting import plot_comparison

    output = tmp_path / f"comparison_{n_traces}.png"
    with figure_overrides(FigureOverrides(preset="publication")):
        ax = plot_comparison(_stick_spectra(n_traces), filename=str(output))

    width, height = ax.figure.get_size_inches()
    assert width == pytest.approx(3.35)
    assert height == pytest.approx(2.5 * (0.5 + 0.5 * n_traces) / 2)
    assert _saved_width_in(output) <= _COLUMN_FILE_WIDTH


def test_a_publication_panel_plot_shares_one_column(tmp_path):
    """One panel per (species, level) at one width each would make three
    panels three columns wide; under `publication` they share one."""
    from doped_spectra.plotting import plot_core_level_shifts

    output = tmp_path / "panels.png"
    with figure_overrides(FigureOverrides(preset="publication")):
        axes = plot_core_level_shifts(_panel_rows(), filename=str(output))

    assert len(axes) == 3
    assert tuple(axes[0].figure.get_size_inches()) == pytest.approx((3.35, 2.5))
    assert _saved_width_in(output) <= _COLUMN_FILE_WIDTH


def test_the_other_presets_still_widen_comparisons_and_panels():
    """Unchanged outside `publication`: twice the width for a stacked
    comparison, the displacement geometry once per panel."""
    from doped_spectra.plotting import plot_comparison, plot_core_level_shifts

    with figure_overrides(FigureOverrides(preset="paper")):
        ax = plot_comparison(_stick_spectra(2))
        axes = plot_core_level_shifts(_panel_rows())

    assert tuple(ax.figure.get_size_inches()) == pytest.approx((7.0, 3.1 * 1.5))
    assert tuple(axes[0].figure.get_size_inches()) == pytest.approx((3.5 * 1.35 * 3, 3.1 * 1.45))


def test_flags_still_beat_the_publication_preset(spectrum_json, tmp_path):
    """The preset's dpi and background are a layer like any other: an
    explicit --dpi or --transparent wins over them."""
    output = tmp_path / "publication_flags.png"
    assert (
        _plot(
            spectrum_json, output, "--style-preset", "publication",
            "--dpi", "150", "--transparent",
        )
        == 0
    )
    assert _corner_alpha(output) == 0
    assert _saved_dpi(output) == pytest.approx((150.0, 150.0), abs=0.05)


# ---------------------------------------------------------------------------
# Each flag reaches matplotlib
# ---------------------------------------------------------------------------


def test_dpi(spectrum_json, tmp_path):
    """Compared against the same figure at the preset's own dpi rather
    than against an absolute pixel count: bbox_inches="tight" trims to
    the drawn content, and some plots derive their geometry from
    figure.figsize (see --figsize's help), so only the *ratio* is
    predictable -- and it is, closely, since both files draw the same
    thing."""
    low = tmp_path / "low.png"
    high = tmp_path / "high.png"
    assert _plot(spectrum_json, low, "--figsize", "4", "2", "--dpi", "72") == 0
    assert _plot(spectrum_json, high, "--figsize", "4", "2", "--dpi", "288") == 0

    with Image.open(low) as image:
        low_width, low_height = image.size
    with Image.open(high) as image:
        high_width, high_height = image.size

    assert high_width / low_width == pytest.approx(4.0, rel=0.02)
    assert high_height / low_height == pytest.approx(4.0, rel=0.02)


def test_figsize_and_dpi_reach_rcparams():
    seen = _seen(FigureOverrides(rcparams={"figure.figsize": (6.0, 3.0), "figure.dpi": 123.0}))
    assert seen["figure.figsize"] == (6.0, 3.0)
    assert seen["figure.dpi"] == 123.0


def test_font_family():
    seen = _seen(FigureOverrides(rcparams={"font.family": "DejaVu Serif"}))
    assert "DejaVu Serif" in seen["font.family"]


def test_font_size_scales_the_whole_type_scale(spectrum_json, tmp_path):
    """`--font-size` keeps the preset's ratios instead of flattening
    every text size onto one number: the paper preset's labels are
    slightly larger than its base size, and they still are afterwards."""
    args = _parse_plot_args(spectrum_json, tmp_path, "--font-size", "18")
    overrides = cli._figure_overrides_from_args(args)
    seen = _seen(overrides)

    assert seen["font.size"] == pytest.approx(18.0)
    assert seen["axes.labelsize"] > seen["font.size"]  # the ratio survived
    ratio = seen["axes.labelsize"] / seen["font.size"]
    base = _seen(FigureOverrides(preset="paper"))
    assert ratio == pytest.approx(base["axes.labelsize"] / base["font.size"])


def test_colors_set_the_cycle():
    seen = _seen(
        FigureOverrides(rcparams={"axes.prop_cycle": _cycler(["#123456", "red"])})
    )
    assert seen["axes.prop_cycle"] == ["#123456", "red"]


def _cycler(colours):
    from cycler import cycler

    return cycler(color=list(colours))


def test_an_unrecognised_colour_is_refused_not_ignored(spectrum_json, tmp_path):
    """A silently dropped colour gives a figure whose colours are not the
    ones asked for -- worse than an error, because it looks fine."""
    rc = _plot(
        spectrum_json, tmp_path / "bad.png", "--colors", "#0072B2", "definitely-not-a-colour"
    )
    assert rc == 2  # CLIError


def test_facecolor_and_edgecolor(spectrum_json, tmp_path):
    output = tmp_path / "face.png"
    assert (
        _plot(
            spectrum_json, output, "--no-transparent",
            "--facecolor", "#ff0000", "--edgecolor", "#00ff00",
        )
        == 0
    )
    with Image.open(output) as image:
        red, green, blue, alpha = image.convert("RGBA").getpixel((0, 0))
    assert (red, green, blue, alpha) == (255, 0, 0, 255)


def test_facecolor_is_inert_while_transparent(spectrum_json, tmp_path):
    """Documented in the flag's help, and asserted: transparency wins, so
    a facecolor passed without --no-transparent does not appear."""
    output = tmp_path / "face_transparent.png"
    assert _plot(spectrum_json, output, "--facecolor", "#ff0000") == 0
    assert _corner_alpha(output) == 0


def test_grid_flags():
    assert _seen(FigureOverrides(rcparams={"axes.grid": True}))["axes.grid"] is True
    assert _seen(FigureOverrides(rcparams={"axes.grid": False}))["axes.grid"] is False


@pytest.mark.parametrize(
    ("fmt", "signature"),
    [("png", b"\x89PNG"), ("pdf", b"%PDF"), ("svg", b"<?xml")],
)
def test_format_flag(spectrum_json, tmp_path, fmt, signature):
    """Asserted on the file's own magic bytes rather than its extension,
    which is the thing --format is allowed to disagree with."""
    output = tmp_path / f"explicit.{fmt}"
    assert _plot(spectrum_json, output, "--format", fmt) == 0
    assert output.read_bytes().startswith(signature)


def test_format_is_inferred_from_the_output_extension(spectrum_json, tmp_path):
    output = tmp_path / "inferred.pdf"
    assert _plot(spectrum_json, output) == 0
    assert output.read_bytes().startswith(b"%PDF")


def test_format_disagreeing_with_the_extension_warns_but_obeys(spectrum_json, tmp_path):
    """An explicit flag always wins -- and says so, since a PDF called
    .png is a confusing thing to be handed silently."""
    output = tmp_path / "mismatch.png"
    with pytest.warns(UserWarning, match="writing PDF data to a .png file"):
        assert _plot(spectrum_json, output, "--format", "pdf") == 0
    assert output.read_bytes().startswith(b"%PDF")


def test_style_preset_flag(spectrum_json, tmp_path):
    args = _parse_plot_args(spectrum_json, tmp_path, "--style-preset", "presentation")
    seen = _seen(cli._figure_overrides_from_args(args))
    paper = _seen(FigureOverrides(preset="paper"))

    assert seen["font.size"] > paper["font.size"]  # 14 vs 9
    assert seen["lines.linewidth"] > paper["lines.linewidth"]


def test_an_unknown_preset_is_rejected_by_argparse(spectrum_json, tmp_path):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(
            ["ir", "plot", "--input", "a.json", "--output", "b.png",
             "--style-preset", "neon"]
        )


# ---------------------------------------------------------------------------
# Priority: style_file < style_preset < individual flags
# ---------------------------------------------------------------------------


@pytest.fixture
def mplstyle(tmp_path):
    """A style file that sets the three things the layers above also set,
    to distinctive values."""
    path = tmp_path / "custom.mplstyle"
    path.write_text(
        "figure.figsize: 9, 9\nfont.size: 33\naxes.grid: True\n"
    )
    return path


def test_a_style_file_alone_is_applied_whole(mplstyle):
    """Unchanged behaviour for existing Python callers: a style file with
    no preset and no flags wins entirely."""
    seen = _seen(None, style_file=str(mplstyle))
    assert seen["figure.figsize"] == (9.0, 9.0)
    assert seen["font.size"] == 33.0
    assert seen["axes.grid"] is True


def test_a_preset_beats_a_style_file(mplstyle):
    seen = _seen(FigureOverrides(preset="presentation"), style_file=str(mplstyle))
    assert seen["font.size"] == 14.0  # the preset's, not the file's 33
    assert seen["figure.figsize"] == (7.0, 4.4)


def test_a_flag_beats_a_preset(mplstyle):
    seen = _seen(
        FigureOverrides(preset="presentation", rcparams={"font.size": 21.0}),
        style_file=str(mplstyle),
    )
    assert seen["font.size"] == 21.0


def test_a_flag_beats_a_style_file_with_no_preset(mplstyle):
    seen = _seen(FigureOverrides(rcparams={"font.size": 21.0}), style_file=str(mplstyle))
    assert seen["font.size"] == 21.0
    # ... and the rest of the file still applies, i.e. the flag overrides
    # one key rather than replacing the layer.
    assert seen["figure.figsize"] == (9.0, 9.0)


def test_transparent_flag_beats_the_default(spectrum_json, tmp_path):
    """The same ordering, for the one setting that is not an rcParam at
    save time."""
    args = _parse_plot_args(spectrum_json, tmp_path, "--no-transparent")
    assert cli._figure_overrides_from_args(args).transparent is False

    args = _parse_plot_args(spectrum_json, tmp_path)
    assert cli._figure_overrides_from_args(args).transparent is None  # -> the default


# ---------------------------------------------------------------------------
# Reporting and plumbing
# ---------------------------------------------------------------------------


def _parse_plot_args(spectrum_json, tmp_path, *flags):
    return cli.build_parser().parse_args(
        [
            "ir", "plot", "--input", str(spectrum_json),
            "--output", str(tmp_path / "out.png"), *flags,
        ]
    )


def test_verbose_reports_every_setting_and_its_source(spectrum_json, tmp_path, capsys):
    """--verbose already explains the auto-derived fwhm and the detected
    windows; the figure style is the same kind of thing -- a value the
    user did not type but is entitled to know about."""
    assert (
        _plot(
            spectrum_json, tmp_path / "verbose.png",
            "--verbose", "--dpi", "150", "--style-preset", "dark", "--no-transparent",
        )
        == 0
    )
    out = capsys.readouterr().out

    assert "figure style, in the order applied" in out
    assert "--style-preset" in out and "dark" in out
    assert "--dpi" in out and "150" in out
    assert "--no-transparent" in out
    # The order printed is the order applied, so the preset comes first.
    assert out.index("--style-preset") < out.index("--dpi")


def test_verbose_reports_the_default_when_nothing_was_asked_for(
    spectrum_json, tmp_path, capsys
):
    assert _plot(spectrum_json, tmp_path / "v2.png", "--verbose") == 0
    out = capsys.readouterr().out
    assert "transparent = True" in out and "<- default" in out


def test_every_plot_subcommand_has_the_figure_flags():
    """One shared definition, so every technique gets it -- asserted
    rather than assumed, since the failure mode is a subcommand quietly
    missing a flag the others have."""
    parser = cli.build_parser()
    techniques = [
        "ir", "raman", "nmr", "xps", "xas", "xanes", "exafs",
        "optical", "photoemission", "tas", "pl",
    ]
    for technique in techniques:
        args = parser.parse_args(
            [technique, "plot", "--input", "a.json", "--output", "b.png"]
        )
        for flag in ("transparent", "dpi", "figsize", "colors", "grid", "figure_format",
                     "style_preset", "font_family", "font_size", "facecolor", "edgecolor"):
            assert hasattr(args, flag), (technique, flag)


def test_report_has_the_figure_flags_too():
    args = cli.build_parser().parse_args(
        ["report", "--defect", "xps=d", "--dpi", "111", "--no-transparent"]
    )
    assert args.dpi == 111.0
    assert args.transparent is False


def test_subcommands_without_figures_have_no_overrides():
    """`setup`/`parse`/`info` must not pay for importing the plotting
    stack, which is what returning None here avoids."""
    parser = cli.build_parser()
    for argv in (
        ["ir", "setup", "--structure", "S"],
        ["ir", "parse", "--dir", "d"],
        ["info"],
    ):
        assert cli._figure_overrides_from_args(parser.parse_args(argv)) is None


def test_overrides_do_not_leak_out_of_the_context():
    """A context manager, not a setter: a library user's later figures
    must be unaffected by what the CLI did."""
    from doped_spectra.plotting import current_figure_overrides

    assert current_figure_overrides() is None
    with figure_overrides(FigureOverrides(preset="dark")):
        assert current_figure_overrides().preset == "dark"
    assert current_figure_overrides() is None


def test_rcparams_are_restored_after_a_styled_call():
    """The pre-existing guarantee, re-checked now that another layer has
    been added inside the decorator."""
    before = dict(plt.rcParams)
    _seen(FigureOverrides(preset="dark", rcparams={"font.size": 42.0}))
    after = dict(plt.rcParams)
    assert before["font.size"] == after["font.size"]
    assert before["text.color"] == after["text.color"]
