"""Matplotlib style/utility integration with ``doped``, so this package's
figures read as a natural extension of ``doped``'s own plots rather than a
third-party tool sitting next to them -- the mechanism and the colour/label
utilities are *reused*, not reimplemented, which is what actually gives
visual consistency when a user puts a ``doped`` transition-level diagram and
one of this package's spectra side by side in a publication.

Style-application pattern -- reproduced verbatim from ``doped``
------------------------------------------------------------------
Identical in ``doped``'s own ``thermodynamics.py``, ``corrections.py``,
``utils/displacements.py`` and ``utils/eigenvalues.py`` (read from the
installed package while writing this, not just described)::

    style_file = style_file or f"{os.path.dirname(doped.__file__)}/utils/doped.mplstyle"
    plt.style.use(style_file)  # enforce style, as style.context currently doesn't work with jupyter
    with plt.style.context(style_file):
        ...

The double call (``style.use`` then ``style.context``) is deliberate on
``doped``'s side -- their own comment says it's a Jupyter workaround (as of
the ``doped`` version installed while writing this, ``style.context`` alone
doesn't reliably apply in a notebook kernel). Reproduced here exactly as-is
(``styled_plot`` below), not "fixed" -- the whole point is to match
``doped``'s actual behaviour, including its quirks, rather than a cleaner
-looking reimplementation that would silently stop matching it the moment
``doped`` changes (or doesn't).

Two style families, matching which of ``doped``'s own figure families a
given plot here is conceptually closest to (``doped`` uses exactly these
two mplstyle files itself, for exactly this kind of split):

- ``"spectrum"`` -> ``doped.mplstyle``: compact single-column figures
  (3.5x3.5in, 400 dpi, Montserrat/sans-serif size 9, ticks direction
  ``in``, ``lines.linewidth=1.25``) -- the family ``doped``'s own
  formation-energy/eigenvalue plots use, and the natural fit for this
  package's spectra (IR/Raman/XAS comparisons, sub-gap absorption, mode
  character).
- ``"displacement"`` -> ``displacement.mplstyle`` -- the larger, more
  detailed style ``doped`` uses for its own displacement-analysis figures;
  used here for shift-vs-distance-to-defect panels (NMR/XPS), which are
  conceptually the same kind of "how does a quantity change with distance
  from the defect" plot.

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
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

__all__ = [
    "styled_plot",
    "get_colormap",
    "get_linestyles",
    "get_legend_font_size",
    "format_defect_name",
    "bulk_defect_colors",
    "BULK_COLOR",
    "BULK_LINESTYLE",
]

# doped's own bulk-vs-defect convention across its plotting functions: bulk
# as a black, dashed reference line/curve, defect(s) in colour -- reused
# here so the same visual grammar applies across every technique in this
# package too (IR/Raman comparisons, XAS vs-distance, sub-gap absorption).
BULK_COLOR = "k"
BULK_LINESTYLE = "--"

_STYLE_FAMILY_FILES = {
    "spectrum": "doped.mplstyle",
    "displacement": "displacement.mplstyle",
}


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
    """Decorator: apply ``doped``'s own mplstyle around the wrapped
    plotting function's entire body (see the module docstring for the
    exact ``style.use``/``style.context`` pattern this reproduces), and
    save to ``filename`` afterwards if given -- the single place this
    logic lives, rather than duplicated into every ``plot_*`` function in
    ``plotting.py``.

    The wrapped function must declare ``style_file: ... = None`` and
    ``filename: ... = None`` among its parameters (this decorator reads
    them from the function's own bound signature -- positionally or by
    keyword, either works -- not by guessing kwarg names), and must return
    a ``Figure``, an ``Axes``, or an array/list of ``Axes``.

    Parameters
    ----------
    family
        Which of ``doped``'s two style files to use by default when
        ``style_file`` isn't given -- ``"spectrum"`` (default) or
        ``"displacement"``, see the module docstring.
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

            resolved = _resolve_style_file(style_file, family)
            if resolved is not None:
                plt.style.use(resolved)  # enforce style, as style.context currently doesn't work with jupyter
                with plt.style.context(resolved):
                    result = func(*args, **kwargs)
            else:
                result = func(*args, **kwargs)

            if filename is not None:
                # bbox_inches="tight": without it, savefig() clips exactly
                # to the figure's nominal size (e.g. doped.mplstyle's fixed
                # 3.5x3.5in) with no allowance for tick/axis labels that
                # extend past the axes' allocated area -- verified this
                # actually clips the x-label at the bottom and y-label at
                # the left edge otherwise (non-white pixels flush against
                # the saved image's border). "tight" instead re-measures
                # the rendered bbox (including labels/ticks/legend) and
                # pads the saved canvas to fit it -- this only affects the
                # *saved file*'s pixel dimensions, not the Figure object's
                # own .get_size_inches() (still exactly the style's
                # figsize) or anything about the returned Axes/Figure, so
                # it cannot conflict with doped.mplstyle's fixed 3.5x3.5in
                # figure.figsize -- it just stops silently cropping into it.
                _figure_of(result).savefig(filename, bbox_inches="tight")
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
    (black, dashed -- ``BULK_LINESTYLE``), defect(s) drawn from
    ``get_colormap`` -- so the same visual grammar applies whether it's
    IR, XAS, or sub-gap absorption being compared, not a different ad hoc
    colour choice per function.

    Returns
    -------
    ``(bulk_color, [defect_color, ...])`` -- ``n_defects`` colours sampled
    evenly across the resolved colormap (a single colour, the map's
    midpoint, when ``n_defects == 1``).
    """
    cmap = get_colormap(colormap)
    if n_defects <= 1:
        positions = [0.5]
    else:
        positions = np.linspace(0.0, 1.0, n_defects)
    defect_colors = [cmap(p) for p in positions]
    return BULK_COLOR, defect_colors
