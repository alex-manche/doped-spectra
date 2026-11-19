"""Matplotlib style/utility integration with ``doped``, so this package's
figures read as a natural extension of ``doped``'s own plots rather than a
third-party tool sitting next to them -- the mechanism and the colour/label
utilities are *reused*, not reimplemented, which is what actually gives
visual consistency when a user puts a ``doped`` transition-level diagram and
one of this package's spectra side by side in a publication.

What this module owns, and what it doesn't
------------------------------------------
This module owns *how* a style gets applied (``styled_plot``) and the
``doped`` label/colour helpers reused verbatim below. **What a figure
looks like** lives in ``_spectra_style.py`` -- the palette, the
presets, and the rcParams behind them.

Style-application pattern -- how this differs from ``doped``'s own
------------------------------------------------------------------
``doped`` applies its style like this (identical in its
``thermodynamics.py``, ``corrections.py``, ``utils/displacements.py`` and
``utils/eigenvalues.py``, read from the installed package)::

    style_file = style_file or f"{os.path.dirname(doped.__file__)}/utils/doped.mplstyle"
    plt.style.use(style_file)  # enforce style, as style.context currently doesn't work with jupyter
    with plt.style.context(style_file):
        ...

This module reproduced that verbatim, double call included, on the
reasoning that matching ``doped``'s real behaviour mattered more than
matching a cleaner-looking reimplementation. **That is no longer true of
the first half of it.** ``plt.style.use`` mutates global rcParams
permanently, so every plot call left the process restyled -- including a
user's own, unrelated matplotlib figures for the rest of the session.
``styled_plot`` now applies the house style through
``matplotlib.rc_context`` and restores rcParams afterwards; an explicit
``style_file=`` is still honoured whole, via ``plt.style.context``. The
Jupyter caveat ``doped``'s comment describes is about *style files*
specifically; an rcParams dict applied with ``rc_context`` has never had
it.

Two figure families, matching which of ``doped``'s own figure families a
given plot here is conceptually closest to:

- ``"spectrum"``: compact single-column figures -- IR/Raman/XAS
  comparisons, sub-gap absorption, mode character.
- ``"displacement"``: the wider, multi-panel shift-vs-distance-to-defect
  plots (NMR/XPS), conceptually the same as ``doped``'s own
  displacement-analysis figures.

Under the house style these differ only in figure size
(``_family_overrides``); with ``set_default_preset(use_house_style=
False)`` they map back to ``doped``'s two mplstyle files exactly as
before.

Graceful degradation
---------------------
``doped`` is a hard install dependency of this package (see
``pyproject.toml``), but every function here still degrades cleanly to
plain ``matplotlib`` defaults if ``doped``/its style files can't actually
be imported/found -- the style (and the label/colour utilities below) is a
visual nicety, not something any plot should ever fail to produce over.
"""

from __future__ import annotations

import functools
import inspect
import os
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterator

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ._spectra_style import PALETTE, doped_spectra_style

__all__ = [
    "styled_plot",
    "set_default_preset",
    "get_colormap",
    "get_linestyles",
    "get_legend_font_size",
    "format_defect_name",
    "bulk_defect_colors",
    "BULK_COLOR",
    "BULK_LINESTYLE",
    "MUTED_COLOR",
    "GRID_COLOR",
]

# doped's own bulk-vs-defect convention across its plotting functions: bulk
# as a black, dashed reference line/curve, defect(s) in colour -- reused
# here so the same visual grammar applies across every technique in this
# package too (IR/Raman comparisons, XAS vs-distance, sub-gap absorption).
# Charcoal rather than pure black (see _spectra_style): the reference
# trace should read as quieter than the coloured data it is being compared
# against, and pure black on white is the one thing on the page louder than
# every curve. Same semantic role as before -- referencing code compares
# against this constant, never a literal "k".
BULK_COLOR = PALETTE["charcoal"]
BULK_LINESTYLE = "--"

# Supporting/annotation ink: axis-adjacent hairlines, zero lines, text
# annotations -- everywhere the code previously used ad hoc greys
# ("0.3"/"0.4"/"0.7"/"0.85"), so those all move together now.
MUTED_COLOR = PALETTE["grey"]
GRID_COLOR = PALETTE["grid"]

# Saved figures are transparent by default -- see figure_overrides and
# styled_plot's docstring for the legibility trade-off this carries, and
# `spec <technique> plot --no-transparent` (or transparent=False in a
# FigureOverrides) to opt out.
DEFAULT_TRANSPARENT = True

_STYLE_FAMILY_FILES = {
    "spectrum": "doped.mplstyle",
    "displacement": "displacement.mplstyle",
}

# Which preset `styled_plot` applies when the caller gives no style_file.
# Module-level rather than a parameter on every plot function: the preset
# is a property of the *output medium* (paper/slide/dark slide), which a
# user picks once per session or notebook, not per figure.
_DEFAULT_PRESET = "paper"

# Escape hatch back to doped's own mplstyle files, for anyone who wants
# their figures to match doped's exactly rather than this package's own
# (see set_default_preset). Off by default: the house style is what makes
# these figures publication-ready out of the box, and it deliberately
# keeps Montserrat and the single-column geometry doped uses, so the two
# still sit together well.
_USE_HOUSE_STYLE = True


@dataclass(frozen=True)
class FigureOverrides:
    """Per-invocation figure settings, applied by ``styled_plot`` on top
    of whatever style it would otherwise use.

    Exists so the CLI can express ``--dpi``/``--figsize``/``--colors``/...
    without every ``plot_*`` function growing a dozen parameters it would
    only forward: the decorator is already the one place the style is
    applied and the file is written, so it is the one place these belong.

    ``provenance`` is ``(setting, where it came from)`` pairs, for
    ``--verbose`` to print. It is carried rather than derived because
    only the caller knows whether a value was typed on a command line or
    inherited from a preset -- which is exactly what the priority order
    makes worth reporting.
    """

    preset: str | None = None
    rcparams: dict = field(default_factory=dict)
    transparent: bool | None = None
    savefig_format: str | None = None
    provenance: tuple[tuple[str, str], ...] = ()


# The overrides in force, if any. Module-level for the same reason
# _DEFAULT_PRESET is: the plotting functions are called through a
# decorator, so there is no parameter to thread this through, and the CLI
# sets it once around its own call rather than at every call site.
_FIGURE_OVERRIDES: FigureOverrides | None = None


@contextmanager
def figure_overrides(overrides: FigureOverrides | None) -> Iterator[None]:
    """Apply ``overrides`` to every ``styled_plot``-decorated call inside
    the block, then restore whatever was in force.

    A context manager rather than a setter because the CLI wraps exactly
    one call and must not leak into a library user's later figures --
    the same reasoning that made the house style a ``rc_context`` instead
    of ``plt.style.use``.
    """
    global _FIGURE_OVERRIDES

    previous = _FIGURE_OVERRIDES
    _FIGURE_OVERRIDES = overrides
    try:
        yield
    finally:
        _FIGURE_OVERRIDES = previous


def current_figure_overrides() -> FigureOverrides | None:
    """The overrides ``styled_plot`` would apply right now (for tests and
    for reporting, never for mutation)."""
    return _FIGURE_OVERRIDES


# The preset styled_plot has in force for the plotting call running now,
# or None when a style file stands alone. Module-level for the reason
# _FIGURE_OVERRIDES is: the plotting functions sit behind the decorator,
# and the few that size their own figure (derived_figsize) need to know
# whether the width they were given is final.
_ACTIVE_PRESET: str | None = None


@contextmanager
def _preset_in_force(preset: str | None) -> Iterator[None]:
    global _ACTIVE_PRESET

    previous = _ACTIVE_PRESET
    _ACTIVE_PRESET = preset
    try:
        yield
    finally:
        _ACTIVE_PRESET = previous


def _width_is_final(preset: str | None) -> bool:
    from ._spectra_style import _PRESET_SCALE

    return preset is not None and bool(_PRESET_SCALE[preset].get("final_width", False))


def figure_width_is_final() -> bool:
    """Whether the preset in force fixes the figure's width -- true for
    ``publication``, whose width is one journal column."""
    return _width_is_final(_ACTIVE_PRESET)


def derived_figsize(
    width_factor: float = 1.0, height_factor: float = 1.0, *, keep_aspect: bool = False
) -> tuple[float, float]:
    """The size of a figure that grows from ``figure.figsize`` -- a stacked
    comparison twice as wide, a panel plot one width per panel -- for a
    plotting function that sizes its own figure.

    Under a preset whose width is final (``publication``) the width stays
    the preset's (or ``--figsize``'s), so the file still fits the column
    it was made for. ``keep_aspect=True`` scales the height down with it
    -- the figure the plot would have drawn, fitted to the column (a
    stacked comparison); otherwise the height is as asked (panels sharing
    the column, each at the preset's height).
    """
    base_w, base_h = plt.rcParams["figure.figsize"]
    if figure_width_is_final():
        if keep_aspect:
            height_factor /= width_factor
        width_factor = 1.0
    return base_w * width_factor, base_h * height_factor


def _family_overrides(family: str, preset: str) -> dict:
    """Per-family geometry on top of the preset. ``"displacement"``
    figures carry one panel per species/level, so they need more room than
    a single-column spectrum -- the same split doped makes with its two
    mplstyle files, expressed as a size override rather than a second
    style definition. None under a preset whose width is final: the
    panels share its column instead."""
    if family != "displacement" or _width_is_final(preset):
        return {}
    from ._spectra_style import _PRESET_SCALE

    base_w, base_h = _PRESET_SCALE[_DEFAULT_PRESET]["figsize"]
    return {"figure.figsize": (base_w * 1.35, base_h * 1.45)}


def set_default_preset(preset: str | None = "paper", *, use_house_style: bool = True) -> None:
    """Choose which style this package's plotting functions apply by
    default, for the rest of the session.

    ``preset``: ``"paper"`` (default), ``"presentation"``, ``"dark"`` or
    ``"publication"``.
    ``use_house_style=False``: fall back to ``doped``'s own mplstyle files
    instead, i.e. exactly the pre-house-style behaviour.

    Note this sets a *default*, it does not apply anything now -- each
    plotting call still applies the style inside its own context manager
    and restores rcParams afterwards. To change global rcParams for
    everything (including your own hand-written matplotlib code), call
    ``plotting.set_doped_spectra_style`` instead.
    """
    global _DEFAULT_PRESET, _USE_HOUSE_STYLE

    if preset is not None:
        from ._spectra_style import PRESETS

        if preset not in PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; choose from {list(PRESETS)}")
        _DEFAULT_PRESET = preset
    _USE_HOUSE_STYLE = use_house_style


def _resolve_style_file(style_file: str | os.PathLike | None, family: str) -> str | None:
    """``style_file`` if given; else ``doped``'s own ``<family>`` style
    file if ``doped`` is importable and the file exists; else ``None``
    (caller falls back to plain matplotlib rcParams -- no style forced).
    """
    if style_file is not None:
        return str(style_file)

    try:
        import doped
    except ImportError:
        return None

    filename = _STYLE_FAMILY_FILES.get(family)
    if filename is None:
        raise ValueError(f"Unknown style family {family!r}; choose from {sorted(_STYLE_FAMILY_FILES)}")

    candidate = os.path.join(os.path.dirname(doped.__file__), "utils", filename)
    return candidate if os.path.exists(candidate) else None


def _figure_of(result) -> Figure:
    """Get the ``Figure`` behind whatever a plotting function returned --
    a bare ``Figure``, a single ``Axes``, or an array/list of ``Axes``
    (every multi-panel function here returns the latter)."""
    if isinstance(result, Figure):
        return result
    if isinstance(result, Axes):
        return result.figure
    arr = np.asarray(result, dtype=object).ravel()
    if arr.size and isinstance(arr[0], Axes):
        return arr[0].figure
    raise TypeError(
        f"Don't know how to get a Figure from a {type(result).__name__} "
        "-- expected a Figure, an Axes, or an array/list of Axes"
    )


def styled_plot(family: str = "spectrum") -> Callable:
    """Decorator: apply this package's figure style around the wrapped
    plotting function's entire body, and save to ``filename`` afterwards
    if given -- the single place this logic lives, rather than duplicated
    into every ``plot_*`` function in ``plotting.py``.

    Which style, in precedence order:

    1. an explicit ``style_file=`` on the call -- always wins, applied via
       ``plt.style.context`` exactly as before;
    2. otherwise this package's own style (``_spectra_style``), at the
       preset ``set_default_preset`` selects (``"paper"`` unless changed).

    Saved figures are **transparent by default**
    (``DEFAULT_TRANSPARENT``), so a figure drops into a slide or a poster
    without a white rectangle around it. The exception is the
    ``publication`` preset, whose file goes to a journal and is opaque.

    The file is written while the style is still in force, so the
    preset's fonts, PDF font type, dpi and background all reach it.

    **The trade-off, stated because it is a real one:** a transparent
    background means the *ink* has to suit whatever the figure is placed
    on, and this package's default ink is charcoal (``#343A40``). That is
    correct on white or light paper and nearly invisible on a dark slide.
    There is no way to satisfy both at once from one file, so the choice
    is explicit rather than clever:

    - light backgrounds: the default (``paper``) preset, transparent;
    - dark backgrounds: the ``dark`` preset, which inverts the ink to
      ``#E8EAED`` for text, axes, ticks and labels -- and which is only
      *useful* with a transparent background, since its own dark ground
      would otherwise be baked in;
    - anything else: ``--no-transparent``, which restores the opaque
      background (``--facecolor`` to choose it).

    Individual settings arrive through ``figure_overrides``
    (``FigureOverrides``), applied last so an explicit setting always
    wins -- see the priority order in the wrapper.

    Both are applied through a **context manager**, so nothing leaks: an
    earlier version reproduced ``doped``'s own ``plt.style.use(...)``
    -then-``style.context(...)`` double call, whose first half permanently
    mutated global rcParams on every single plot call -- meaning importing
    and using this package silently restyled a user's unrelated figures
    for the rest of the session. The Jupyter workaround that pattern
    existed for applies to *style files*; the house style is applied as an
    rcParams dict via ``matplotlib.rc_context``, which has never had that
    problem.

    The wrapped function must declare ``style_file: ... = None`` and
    ``filename: ... = None`` among its parameters (this decorator reads
    them from the function's own bound signature -- positionally or by
    keyword, either works -- not by guessing kwarg names), and must return
    a ``Figure``, an ``Axes``, or an array/list of ``Axes``.

    Parameters
    ----------
    family
        ``"spectrum"`` (default) or ``"displacement"`` -- which figure
        family the wrapped function belongs to. With the house style this
        selects the figure geometry (``"displacement"`` panels are wider
        and taller, since they carry one subplot per species/level); with
        an explicit ``style_file=None`` *and* the house style disabled
        (``use_house_style=False``), it selects which of ``doped``'s own
        two mplstyle files to fall back to, as before.
    """

    def decorator(func: Callable) -> Callable:
        sig = inspect.signature(func)
        if "style_file" not in sig.parameters or "filename" not in sig.parameters:
            raise TypeError(
                f"{func.__name__} must declare both 'style_file' and 'filename' "
                "parameters to use @styled_plot"
            )

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            bound = sig.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            style_file = bound.arguments.get("style_file")
            filename = bound.arguments.get("filename")

            overrides = _FIGURE_OVERRIDES

            # Priority, weakest first, each layer a nested context so the
            # later one wins key by key:
            #
            #   1. style_file (an explicit mplstyle) or the house style
            #   2. an explicitly requested preset
            #   3. individual settings
            #
            # A style_file with no explicit preset still behaves exactly
            # as before -- whole and unmodified -- so no existing Python
            # caller changes behaviour; the preset only layers over it
            # when someone actually asked for one.
            #
            # The preset in force, if any: None only when a style file (the
            # caller's, or doped's own with the house style off) stands
            # alone.
            preset = overrides.preset if overrides is not None else None
            with ExitStack() as stack:
                if style_file is not None:
                    stack.enter_context(plt.style.context(str(style_file)))
                    if preset is not None:
                        stack.enter_context(
                            doped_spectra_style(preset, **_family_overrides(family, preset))
                        )
                elif _USE_HOUSE_STYLE:
                    if preset is None:
                        preset = _DEFAULT_PRESET
                    stack.enter_context(
                        doped_spectra_style(preset, **_family_overrides(family, preset))
                    )
                else:
                    resolved = _resolve_style_file(None, family)
                    if resolved is not None:
                        stack.enter_context(plt.style.context(resolved))
                    if preset is not None:
                        stack.enter_context(
                            doped_spectra_style(preset, **_family_overrides(family, preset))
                        )
                if overrides is not None and overrides.rcparams:
                    import matplotlib

                    stack.enter_context(matplotlib.rc_context(dict(overrides.rcparams)))
                stack.enter_context(_preset_in_force(preset))
                result = func(*args, **kwargs)

                if filename is not None:
                    # bbox_inches="tight": without it, savefig() clips
                    # exactly to the figure's nominal size (e.g.
                    # doped.mplstyle's fixed 3.5x3.5in) with no allowance
                    # for tick/axis labels that extend past the axes'
                    # allocated area -- verified this actually clips the
                    # x-label at the bottom and y-label at the left edge
                    # otherwise (non-white pixels flush against the saved
                    # image's border). "tight" instead re-measures the
                    # rendered bbox (including labels/ticks/legend) and pads
                    # the saved canvas to fit it -- this only affects the
                    # *saved file*'s pixel dimensions, not the Figure
                    # object's own .get_size_inches() (still exactly the
                    # style's figsize) or anything about the returned
                    # Axes/Figure, so it cannot conflict with
                    # doped.mplstyle's fixed 3.5x3.5in figure.figsize -- it
                    # just stops silently cropping into it.
                    #
                    # Saved INSIDE the layers above, after the function has
                    # finished drawing: matplotlib reads the font stack,
                    # pdf/ps/svg.fonttype and savefig.* when it draws the
                    # file, not when the figure was made. Saved after the
                    # `with`, every file came out in whatever the session
                    # had globally -- DejaVu Sans, Type 3 PDF fonts, the
                    # session's own savefig.dpi -- whatever the preset said.
                    #
                    # transparent= is still passed explicitly. With a
                    # preset in force it is that preset's
                    # savefig.transparent (False for `publication`), or an
                    # individual setting's; a style file on its own keeps
                    # DEFAULT_TRANSPARENT, as before.
                    transparent = (
                        DEFAULT_TRANSPARENT
                        if preset is None
                        else plt.rcParams["savefig.transparent"]
                    )
                    save_kwargs: dict = {}
                    if overrides is not None:
                        if overrides.transparent is not None:
                            transparent = overrides.transparent
                        if overrides.savefig_format is not None:
                            save_kwargs["format"] = overrides.savefig_format
                    _figure_of(result).savefig(
                        filename, bbox_inches="tight", transparent=transparent, **save_kwargs
                    )
            return result

        return wrapper

    return decorator


# ---------------------------------------------------------------------------
# doped.utils.plotting utilities, reused as-is when doped is importable --
# each with a plain-matplotlib fallback that activates only when it isn't.
# ---------------------------------------------------------------------------


def get_colormap(colormap=None, default: str = "viridis"):
    """``doped.utils.plotting.get_colormap``, reused as-is when ``doped``
    is importable (its own default is ``"batlow"``, a `cmcrameri
    <https://www.fabiocrameri.ch/colourmaps>`_ scientific colormap -- see
    there for the full string-parsing behaviour, e.g. ``"_alpha_0.5"``
    suffixes). Falls back to a plain ``matplotlib`` colormap lookup, using
    ``default`` (a name guaranteed available without extra dependencies)
    when ``doped`` isn't importable.
    """
    try:
        from doped.utils.plotting import get_colormap as _doped_get_colormap
    except ImportError:
        resolved = colormap if colormap is not None else default
        return plt.get_cmap(resolved) if isinstance(resolved, str) else resolved
    return _doped_get_colormap(colormap)


def get_linestyles(linestyles: str | list[str] = "-", num_lines: int = 1) -> list[str]:
    """``doped.utils.plotting.get_linestyles``: a list of ``num_lines``
    linestyles from a single linestyle or a list (repeated/truncated to
    match). This one has no ``doped``-specific dependency at all (pure
    list arithmetic), so the fallback below is the *identical* algorithm,
    not an approximation -- it just avoids the import when ``doped``
    isn't installed.
    """
    if isinstance(linestyles, str):
        return [linestyles] * num_lines
    return linestyles * (num_lines // len(linestyles)) + linestyles[: num_lines % len(linestyles)]


def get_legend_font_size() -> float:
    """``doped.utils.plotting.get_legend_font_size``: the current
    ``matplotlib`` legend font size in points, resolving named sizes
    (e.g. ``"medium"``) via ``FontProperties`` same as ``doped`` does --
    again no ``doped``-specific dependency, so the fallback is the
    identical algorithm.
    """
    font_size = plt.rcParams["legend.fontsize"]
    if isinstance(font_size, str):
        from matplotlib.font_manager import FontProperties

        return FontProperties(size=font_size).get_size_in_points()
    return font_size


def format_defect_name(label: str) -> str:
    """Best-effort ``doped``-style defect-name formatting
    (``doped.utils.plotting.format_defect_name``) for legend/axis labels,
    e.g. ``"v_Cd_0"`` -> ``"$V_{Cd}^{0}$"`` -- for **defect** labels
    specifically (``doped``'s formatter expects its own ``<name>_<charge>``
    naming convention and raises on anything else, e.g. plain text).

    Falls back to the raw ``label`` unchanged, rather than raising, when:
    ``doped`` isn't importable; ``label`` isn't in that ``<name>_<charge>``
    convention (a plain caller-chosen string like ``"CdTe bulk"`` or
    ``"pristine"`` -- the common case for this package's own bulk/defect
    labels, which aren't required to follow ``doped``'s naming scheme);
    or ``format_defect_name`` itself returns ``None``.

    For a plain chemical formula (not a defect+charge label), use
    ``pymatgen.util.string.latexify`` instead -- also what ``doped.utils.
    plotting`` re-exports for that case, and, being pure ``pymatgen`` (a
    hard dependency of this package regardless of ``doped``), needs no
    fallback of its own.
    """
    try:
        from doped.utils.plotting import format_defect_name as _doped_format_defect_name
    except ImportError:
        return label
    try:
        formatted = _doped_format_defect_name(label)
    except (ValueError, TypeError):
        return label
    return formatted if formatted is not None else label


def bulk_defect_colors(n_defects: int, colormap=None) -> tuple[str, list]:
    """The shared bulk/defect colour convention for every technique's
    comparison plots in ``plotting.py``: bulk always ``BULK_COLOR``
    (charcoal, dashed -- ``BULK_LINESTYLE``), defect(s) in colour -- so the
    same visual grammar applies whether it's IR, XAS, or sub-gap
    absorption being compared, not a different ad hoc colour choice per
    function.

    ``colormap=None`` (default) uses this package's colour-blind-safe
    series palette (``_spectra_style.spectra_palette``) rather than
    sampling a continuous map. That matters for the actual job here:
    sampling ``viridis`` at N points gives colours whose *lightness* is
    what distinguishes them, so two defect traces in the same figure can
    differ mainly in brightness -- fine for a heatmap, poor for
    overlaid line traces, and worse again in greyscale print. The
    palette's hues are chosen to stay distinguishable under the common
    colour-vision deficiencies *and* when printed grey.

    Passing an explicit ``colormap`` (name or ``Colormap``) keeps the old
    behaviour exactly -- evenly sampled positions, midpoint for a single
    defect -- so any caller that wants a continuous map still gets one.

    Returns
    -------
    ``(bulk_color, [defect_color, ...])`` -- ``n_defects`` colours.
    """
    if colormap is None:
        from ._spectra_style import spectra_palette

        return BULK_COLOR, spectra_palette(max(n_defects, 1))

    cmap = get_colormap(colormap)
    if n_defects <= 1:
        positions = [0.5]
    else:
        positions = np.linspace(0.0, 1.0, n_defects)
    defect_colors = [cmap(p) for p in positions]
    return BULK_COLOR, defect_colors
