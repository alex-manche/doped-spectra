"""This package's own figure style: palette, presets and the rcParams
behind them.

Deliberately separate from both the science modules (which never import
this) and from ``_doped_style.py`` (which is about interoperating with
``doped``'s own figures -- reusing its label/colour helpers and honouring
an explicit ``style_file=``). This module owns what a doped-spectra figure
*looks like*; that one owns how a style gets applied and how we stay
compatible with ``doped``.

Nothing here runs at import time. ``set_doped_spectra_style`` mutates
global rcParams only when a caller asks it to; everything else applies the
style through a context manager and restores what was there before, so
importing ``doped_spectra`` never changes anyone else's matplotlib state.

Design, and why each choice
---------------------------
- **White ground, charcoal ink.** Pure black on pure white is harsher than
  print needs; ``#343A40`` for text/axes/ticks keeps contrast well above
  accessibility thresholds while letting coloured data sit forward of the
  frame.
- **Top and right spines off, remaining spines thin, ticks outward.** The
  frame is scaffolding, not data -- the less of it there is, the more of
  the reader's attention the curve gets.
- **Colour-blind-safe series colours** (Okabe & Ito's palette, the
  standard reference for this): blue, vermilion, bluish green, reddish
  purple, orange, sky blue -- distinguishable under deuteranopia,
  protanopia and tritanopia, and still distinct in greyscale print.
  Okabe & Ito's yellow (``#F0E442``) is deliberately **not** in the series
  cycle: it has too little contrast against white to read as a thin line.
  One honest limit: the *first four* are also well separated in greyscale
  (relative luminance 0.37/0.44/0.48/0.56, so they survive black-and-white
  printing), but the fifth and sixth -- orange and sky blue -- are far
  apart in hue and nearly identical in luminance (0.638 vs 0.643). A
  figure that needs more than four traces *and* must print in greyscale
  wants vertical offsets and direct labels, not more colours.
- **Semantic, not decorative, colour.** ``PALETTE["charcoal"]``/
  ``PALETTE["grey"]`` are for reference/experimental/supporting data;
  the series colours are for calculated data. Keeping that split is what
  makes a multi-panel figure readable without a legend lookup.
- **Rounded caps/joins and a slightly heavier primary line.** A spectrum
  is a continuous physical quantity; rounded ends read as one smooth
  curve rather than a polyline of segments.
- **Montserrat first, with fallbacks that always resolve.** ``DejaVu
  Sans`` ships with matplotlib, so the last entry in the stack is always
  present -- the style degrades to a different face, never to a missing
  -font warning or a failed render.

The presets differ only in typography, line weight and figure size (and,
for ``dark``, in which end of the value scale the ink sits; for
``publication``, in its fonts and its opaque background) -- the
*semantic* colours are the same in all of them, so a figure keeps its
meaning when it moves from a paper to a slide.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Sequence

__all__ = [
    "PALETTE",
    "PRESETS",
    "spectra_palette",
    "KIND_COLORS",
    "KIND_ORDER",
    "kind_color",
    "kind_colors",
    "set_doped_spectra_style",
    "doped_spectra_style",
    "style_rcparams",
    "resolve_font_stack",
]

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------

PALETTE: dict[str, str] = {
    # Series colours (Okabe & Ito) -- calculated//"this is the data" curves.
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    # Semantic non-series colours.
    "charcoal": "#343A40",  # text, axes, and reference/experimental data
    "grey": "#7A8288",  # supporting data, annotations, de-emphasised curves
    "grid": "#D9DEE5",  # grid lines and other structural hairlines
    # Dark-preset ground/ink, kept here so every colour a figure can use
    # is defined in exactly one place.
    "dark_ground": "#16191C",
    "dark_ink": "#E8EAED",
    "dark_grid": "#3A4047",
}

# The cycle order matters: the first two (blue, vermilion) are the pair
# most often needed -- bulk-vs-defect, calculated-vs-calculated -- and are
# the furthest apart in both hue and greyscale value of any pair here.
_SERIES_KEYS = ("blue", "vermilion", "green", "purple", "orange", "sky")

SERIES_COLORS: tuple[str, ...] = tuple(PALETTE[k] for k in _SERIES_KEYS)


def spectra_palette(n: int | None = None) -> list[str]:
    """The colour-blind-safe series colours, as hex strings.

    ``n=None`` (default) returns the full cycle; an ``n`` longer than the
    cycle repeats it (matching how matplotlib's own prop_cycle behaves)
    rather than inventing extra colours -- six visually distinct,
    CVD-safe hues is already at the practical limit of what a reader can
    tell apart in one set of axes, and past that a figure wants vertical
    offsets and direct labels (``plot_comparison``'s ``offset``/
    ``direct_labels``) more than it wants a seventh colour.
    """
    if n is None:
        return list(SERIES_COLORS)
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    return [SERIES_COLORS[i % len(SERIES_COLORS)] for i in range(n)]


# ---------------------------------------------------------------------------
# Colour by defect kind
# ---------------------------------------------------------------------------
#
# One scheme for every figure with a line (or bar) per defect or defect
# state: intrinsic defects in blues, extrinsic in oranges, defects whose
# kind is unknown in neutral greys; the bulk is dashed in its own muted or
# charcoal colour and never takes a kind colour. A reader can then tell
# native from added defects across techniques without the legend.
#
# Each sequence starts at the Okabe & Ito colour of its family (blue
# #0072B2, vermilion #D55E00), then alternates dark and light so that
# neighbours in the sequence differ most. Every colour has a contrast
# ratio of at least 3:1 against white -- WCAG 2.1 success criterion 1.4.11
# (non-text contrast) asks 3:1 for graphical objects; contrast ratio and
# relative luminance as defined in WCAG 2.1 ("contrast ratio", "relative
# luminance" glossary entries) -- and any two colours of one kind are at
# least 10 apart in CIE 1976 L*a*b* (Delta E*ab), about where two thin
# lines stop being confusable side by side. Both are checked in
# tests/test_kind_colours.py. Six per kind; a seventh defect of one kind
# repeats the first colour (as spectra_palette repeats its cycle).

KIND_COLORS: dict[str | None, tuple[str, ...]] = {
    "intrinsic": ("#0072B2", "#08306B", "#4A5FD9", "#1F8FBF", "#2A4D80", "#6A7FB8"),
    "extrinsic": ("#D55E00", "#8C3800", "#D97700", "#B5651D", "#C4320A", "#7A4A1F"),
    None: ("#555555", "#1F1F1F", "#919191", "#393939", "#727272", "#000000"),  # L* 36, 12, 60, 24, 48, 0
}

# Legend order: intrinsic first, then extrinsic, then unknown.
KIND_ORDER: tuple[str | None, ...] = ("intrinsic", "extrinsic", None)


def kind_color(kind: str | None, index: int = 0) -> str:
    """The colour of the ``index``-th defect (from 0) of ``kind``
    (``"intrinsic"``, ``"extrinsic"`` or ``None`` for unknown)."""
    if kind not in KIND_COLORS:
        raise ValueError(f"kind must be intrinsic, extrinsic or None, got {kind!r}")
    if index < 0:
        raise ValueError(f"index must be non-negative, got {index}")
    sequence = KIND_COLORS[kind]
    return sequence[index % len(sequence)]


def kind_colors(kinds: Sequence[str | None]) -> list[str]:
    """One colour per entry of ``kinds``, each the next of its own kind's
    sequence: ``["intrinsic", "extrinsic", "intrinsic"]`` gives the first
    blue, the first orange, the second blue."""
    seen: dict[str | None, int] = {}
    colors = []
    for kind in kinds:
        colors.append(kind_color(kind, seen.get(kind, 0)))
        seen[kind] = seen.get(kind, 0) + 1
    return colors


# ---------------------------------------------------------------------------
# Fonts
# ---------------------------------------------------------------------------

# Montserrat first (this package's, and doped's, house face), then faces
# commonly present on macOS/Windows/Linux, ending in the one matplotlib
# bundles -- so the stack always resolves to *something* and matplotlib
# never has to emit a "findfont: Font family not found" warning.
_FONT_STACK: tuple[str, ...] = (
    "Montserrat",
    "Helvetica Neue",
    "Helvetica",
    "Arial",
    "Liberation Sans",
    "DejaVu Sans",
)


def resolve_font_stack(font: str | Sequence[str] | None = None) -> list[str]:
    """The ``font.sans-serif`` stack to use.

    ``font`` (a family name or a list of them) is placed first, keeping
    the standard fallbacks behind it -- so asking for a face that isn't
    installed degrades to the next one that is, rather than failing.
    """
    if font is None:
        return list(_FONT_STACK)
    requested = [font] if isinstance(font, str) else list(font)
    return requested + [f for f in _FONT_STACK if f not in requested]


def montserrat_available() -> bool:
    """Whether Montserrat is actually installed -- for reporting/tests,
    not used to change behaviour (the fallback stack handles absence on
    its own, and silently, which is the point)."""
    from matplotlib import font_manager

    return "Montserrat" in {f.name for f in font_manager.fontManager.ttflist}


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

PRESETS: tuple[str, ...] = ("paper", "presentation", "dark", "publication")

# Typography/weight/geometry per preset. Semantic colours are *not* here:
# they are shared by construction (see the module docstring), with only
# the ink/ground pair swapped for `dark`.
_PRESET_SCALE: dict[str, dict] = {
    "paper": {
        "figsize": (3.5, 3.1),  # single journal column, as doped.mplstyle
        "dpi": 400,  # raster output at the top of the 300-400 range
        "font_size": 9.0,
        "axes_labelsize": 9.5,
        "titlesize": 9.5,
        "ticklabelsize": 8.5,
        "legend_fontsize": 8.0,
        "linewidth": 1.6,  # primary curve
        "spine_width": 0.8,
        "tick_width": 0.8,
        "tick_len": 3.5,
        "markersize": 4.0,
    },
    "presentation": {
        "figsize": (7.0, 4.4),  # 16:10-ish, fills a slide without cropping
        "dpi": 200,
        "font_size": 14.0,
        "axes_labelsize": 15.0,
        "titlesize": 15.0,
        "ticklabelsize": 13.0,
        "legend_fontsize": 13.0,
        "linewidth": 2.6,  # readable from the back of a room
        "spine_width": 1.2,
        "tick_width": 1.2,
        "tick_len": 5.0,
        "markersize": 7.0,
    },
}
# `dark` is `presentation`'s geometry (it exists for slides) with the ink
# and ground exchanged -- defined by reference rather than copied, so the
# two can't drift apart.
_PRESET_SCALE["dark"] = dict(_PRESET_SCALE["presentation"])
# `publication` is the file a journal asks for, not a figure to look at
# on screen: single column at its final printed size, so the text needs
# no rescaling, 600 dpi for line art, and an opaque white ground, so the
# file does not depend on what a journal's production system puts behind
# it. Its three keys the other presets leave at their defaults:
# `fonts`, tried before the package's own stack (Arial or Helvetica is
# what most journals name; Liberation Sans has Arial's metrics and is the
# usual Linux stand-in), `transparent`, and `final_width`: the figsize
# width is the column's, so a plot that would widen itself (a stacked
# comparison, one panel per species) only grows in height
# (_doped_style.derived_figsize).
_PRESET_SCALE["publication"] = {
    "figsize": (3.35, 2.5),  # 85 mm single column
    "dpi": 600,
    "font_size": 7.0,
    "axes_labelsize": 7.0,
    "titlesize": 7.0,
    "ticklabelsize": 6.5,
    "legend_fontsize": 6.5,
    "linewidth": 1.0,
    "spine_width": 0.6,
    "tick_width": 0.6,
    "tick_len": 2.5,
    "markersize": 3.0,
    "fonts": ("Arial", "Helvetica", "Liberation Sans"),
    "transparent": False,
    "final_width": True,
}


def _ink_and_ground(preset: str) -> tuple[str, str, str]:
    """``(ink, ground, grid)`` for a preset -- the only colours that
    differ between light and dark. Series colours are unchanged, so a
    curve keeps its meaning across presets."""
    if preset == "dark":
        return PALETTE["dark_ink"], PALETTE["dark_ground"], PALETTE["dark_grid"]
    return PALETTE["charcoal"], "white", PALETTE["grid"]


def style_rcparams(preset: str = "paper", *, font: str | Sequence[str] | None = None) -> dict:
    """The rcParams dict for ``preset`` -- the single source of truth both
    ``set_doped_spectra_style`` and ``doped_spectra_style`` apply.

    Returned as a plain dict so a caller can inspect it, diff it, or merge
    their own overrides on top before applying (``{**style_rcparams(),
    "figure.figsize": (6, 3)}``) without this module needing an option for
    every possible tweak.
    """
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {list(PRESETS)}")

    scale = _PRESET_SCALE[preset]
    ink, ground, grid = _ink_and_ground(preset)
    # An explicit font first, then the preset's own preference, then the
    # standard stack.
    preferred = [] if font is None else [font] if isinstance(font, str) else list(font)
    preferred += [f for f in scale.get("fonts", ()) if f not in preferred]
    from cycler import cycler  # matplotlib's own dependency, not a new one

    return {
        # -- figure -------------------------------------------------------
        "figure.figsize": scale["figsize"],
        "figure.dpi": scale["dpi"],
        "figure.facecolor": ground,
        "figure.edgecolor": ground,
        "savefig.dpi": scale["dpi"],
        "savefig.facecolor": ground,
        "savefig.edgecolor": ground,
        # True (False for `publication`) to match what
        # _doped_style.styled_plot actually passes to savefig, so
        # inspecting rcParams does not contradict the files this package
        # writes -- and so that a user's own plt.savefig() after
        # set_doped_spectra_style() gets the same behaviour as spec's. See
        # styled_plot's docstring for the ink-vs-background trade-off this
        # carries, and the `dark` preset for the case it matters most.
        "savefig.transparent": scale.get("transparent", True),
        # -- vector output ------------------------------------------------
        # Type-42 embeds real glyphs (editable/selectable text in a PDF,
        # not outlines); svg.fonttype "none" keeps SVG text as text, so a
        # figure stays editable in Inkscape/Illustrator after the fact.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        # -- typography ---------------------------------------------------
        "font.family": "sans-serif",
        "font.sans-serif": resolve_font_stack(preferred or None),
        "font.size": scale["font_size"],
        "text.usetex": False,
        "text.color": ink,
        "mathtext.fontset": "stixsans",
        "mathtext.default": "regular",
        # -- axes ---------------------------------------------------------
        "axes.facecolor": ground,
        "axes.edgecolor": ink,
        "axes.labelcolor": ink,
        "axes.labelsize": scale["axes_labelsize"],
        "axes.labelpad": 4.0,
        "axes.titlesize": scale["titlesize"],
        # Deliberately NOT setting axes.titlelocation: "left" looks more
        # modern, but Axes.set_title() writes to whichever slot that
        # rcParam names while Axes.get_title() reads the *centre* one by
        # default -- so left-aligning silently makes ax.get_title() return
        # "" for every panel title this package sets. Not worth breaking
        # a documented matplotlib round trip for an aesthetic preference.
        "axes.titlepad": 6.0,
        "axes.linewidth": scale["spine_width"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,  # any grid sits under the data, never over it
        "axes.unicode_minus": False,
        "axes.prop_cycle": cycler("color", list(SERIES_COLORS)),
        # -- grid (configured here, enabled per-plot where it helps) ------
        "grid.color": grid,
        "grid.linewidth": 0.6,
        "grid.alpha": 1.0,  # the colour is already the subtlety
        "grid.linestyle": "-",
        "axes.grid": False,
        "axes.grid.axis": "y",  # horizontal guides only, when switched on
        # -- lines --------------------------------------------------------
        "lines.linewidth": scale["linewidth"],
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "lines.dash_capstyle": "round",
        "lines.markersize": scale["markersize"],
        "lines.markeredgewidth": 0.0,
        "patch.linewidth": 0.0,
        # -- ticks --------------------------------------------------------
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.labelcolor": ink,
        "ytick.labelcolor": ink,
        "xtick.labelsize": scale["ticklabelsize"],
        "ytick.labelsize": scale["ticklabelsize"],
        "xtick.major.size": scale["tick_len"],
        "ytick.major.size": scale["tick_len"],
        "xtick.minor.size": scale["tick_len"] * 0.55,
        "ytick.minor.size": scale["tick_len"] * 0.55,
        "xtick.major.width": scale["tick_width"],
        "ytick.major.width": scale["tick_width"],
        "xtick.minor.width": scale["tick_width"] * 0.75,
        "ytick.minor.width": scale["tick_width"] * 0.75,
        "xtick.major.pad": 3.5,
        "ytick.major.pad": 3.5,
        "xtick.top": False,
        "ytick.right": False,
        # -- legend -------------------------------------------------------
        "legend.frameon": False,
        "legend.fontsize": scale["legend_fontsize"],
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.6,
        "legend.labelspacing": 0.35,
        "legend.borderaxespad": 0.4,
        "legend.columnspacing": 1.2,
        "legend.labelcolor": ink,
    }


def set_doped_spectra_style(
    preset: str = "paper", *, font: str | Sequence[str] | None = None, **overrides
) -> dict:
    """Apply this package's figure style to matplotlib's **global**
    rcParams and return the dict that was applied.

    This is the only function here that changes global state, and it does
    so only when called -- importing ``doped_spectra`` never does
    (see the module docstring). For a scoped, self-restoring version, use
    ``doped_spectra_style`` instead::

        set_doped_spectra_style("presentation")          # for a session
        with doped_spectra_style("dark"):                # for one figure
            ...

    ``preset``: ``"paper"`` (default), ``"presentation"``, ``"dark"`` or
    ``"publication"`` (a journal's single column at 600 dpi, opaque).
    ``font``: family name(s) to try before the preset's and the standard
    fallbacks.
    ``**overrides``: any further rcParams, applied last, so a caller
    always wins over the preset (``set_doped_spectra_style("paper",
    **{"figure.figsize": (7, 3)})``).
    """
    import matplotlib as mpl

    params = {**style_rcparams(preset, font=font), **overrides}
    mpl.rcParams.update(params)
    return params


@contextmanager
def doped_spectra_style(
    preset: str = "paper", *, font: str | Sequence[str] | None = None, **overrides
) -> Iterator[dict]:
    """Context manager applying the style for the duration of the block
    and restoring the previous rcParams afterwards.

    This is how every plotting function in this package applies the style
    internally, so calling one never leaves matplotlib changed behind it
    -- a figure you draw afterwards with plain matplotlib looks exactly as
    it would have without this package imported.
    """
    import matplotlib as mpl

    params = {**style_rcparams(preset, font=font), **overrides}
    with mpl.rc_context(params):
        yield params
