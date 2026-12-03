"""Comparison plots: pristine vs doped, multi-defect overlays, and the
mode-character view.

Figures use this package's own house style (``_spectra_style.py``: a
colour-blind-safe palette, charcoal-on-white, top/right spines off,
outward ticks, Montserrat with fallbacks) applied per call through a
context manager by ``_doped_style.styled_plot`` -- importing this module
never changes anyone's global matplotlib state, and neither does calling
a plot function. The style keeps Montserrat and the single-column figure
geometry ``doped`` uses, so a ``doped`` transition-level diagram and one
of these spectra still sit together in one paper; ``doped``'s own
label/colour helpers are reused rather than reimplemented (see
``_doped_style.py``).

Four presets are available -- ``"paper"`` (default), ``"presentation"``,
``"dark"`` and ``"publication"`` (a journal's single column: 7 pt, 600 dpi,
opaque)::

    from doped_spectra.plotting import set_doped_spectra_style, spectra_palette

    set_doped_spectra_style("presentation")   # global, for a session
    with doped_spectra_style("dark"):         # scoped, self-restoring
        ...
    set_default_preset("dark")                # what this module's own
                                              # plot_* calls should use

Contract every function here follows
-------------------------------------
- ``ax=`` (single-panel) / ``axes=`` (multi-panel, one per species/level/...)
  to draw into an existing ``matplotlib`` layout -- e.g. composing several
  of these into one multi-panel figure by hand. A new ``Figure``/``Axes``
  is created only when not given.
- Returns the ``Axes`` (or array of ``Axes``, for the multi-panel
  functions) actually drawn into.
- ``style_file=None``: path to an ``mplstyle`` file to use for the plot.
  If ``None`` (default), uses the default ``doped`` style -- see
  ``_doped_style.styled_plot``.
- ``filename=None``: if given, the figure is saved there after plotting.
- No default title (the caller sets one if wanted) -- these functions only
  ever set axis labels (always with units) and, for multi-panel layouts, a
  per-panel title naming what's in that panel (species, species+level,
  ...), which is data identification, not a figure title.
- The same bulk-vs-defect visual grammar everywhere a plot compares the
  two: bulk/reference in charcoal + dashed (``_doped_style.BULK_COLOR``/
  ``BULK_LINESTYLE``), defect(s)/calculated in colour from
  ``bulk_defect_colors`` -- not a different ad hoc colour choice per
  technique. Supporting ink (zero lines, region fills, annotations) is
  ``MUTED_COLOR``; region fills are kept at ~0.10 opacity so they mark a
  region without competing with the curves.
"""

from __future__ import annotations

import warnings
from typing import Sequence, get_args

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from ._doped_style import (
    BULK_COLOR,
    BULK_LINESTYLE,
    DEFAULT_TRANSPARENT,
    MUTED_COLOR,
    FigureOverrides,
    bulk_defect_colors,
    current_figure_overrides,
    derived_figsize,
    figure_overrides,
    figure_width_is_final,
    format_defect_name,
    get_colormap,
    get_legend_font_size,
    set_default_preset,
    styled_plot,
)
from ._spectra_style import (
    PALETTE,
    doped_spectra_style,
    KIND_ORDER,
    kind_colors,
    set_doped_spectra_style,
    spectra_palette,
)
from .core import Spectrum, SpectrumKind

# .photoluminescence (evaluate_harmonic_pes) is imported lazily, inside
# plot_configuration_coordinate_diagram below -- the only function here
# that needs it -- mirroring the nmr.py/xps.py/xas.py deferred imports
# elsewhere in this module. It used to be a top-level import, which meant
# `import doped_spectra` (via __init__.py -> plotting.py ->
# photoluminescence.py -> pymatgen.io.vasp -> h5py) paid photoluminescence's
# whole import chain just for one function's one call, regardless of
# whether photoluminescence was ever used.

__all__ = [
    # Style API (see _spectra_style.py) -- re-exported here so the one
    # import a user needs for plotting covers styling too.
    "set_doped_spectra_style",
    "doped_spectra_style",
    "spectra_palette",
    "set_default_preset",
    # Per-figure overrides (transparency, dpi, figsize, colours, ...) --
    # what `spec <technique> plot`'s figure flags are built on.
    "FigureOverrides",
    "figure_overrides",
    "current_figure_overrides",
    "DEFAULT_TRANSPARENT",
    "PALETTE",
    "plot_comparison",
    "plot_shifts_vs_distance",
    "plot_core_level_shifts",
    "plot_xas_comparison",
    "plot_xas_vs_distance",
    "plot_subgap_absorption",
    "plot_differential_absorption",
    "plot_mode_character",
    "plot_photoemission_comparison",
    "plot_photoemission_regimes",
    "plot_configuration_coordinate_diagram",
    "plot_pl_spectrum",
    "four_point_diagram",
    "plot_pl_lineshapes",
    "plot_huang_rhys_spectral_function",
    "plot_relaxation_vs_distance",
    "plot_exafs_k",
    "plot_exafs_r",
    "plot_tas",
    "plot_tas_map",
    "plot_tas_kinetics",
    "plot_measured_overlay",
]

_XLABELS = {
    "ir": r"Wavenumber (cm$^{-1}$)",
    "raman": r"Raman shift (cm$^{-1}$)",
    "nmr": r"$\delta$ (ppm)",
    "xas": "Energy (eV)",
    "xps": "Binding energy (eV)",
    "optical": "Energy (eV)",
    # photoemission.py's Spectrum.metadata["flipx"] decides which of these
    # two actually applies -- see plot_photoemission_comparison/
    # plot_photoemission_regimes, which pick between them per-spectrum
    # rather than using this fixed default.
    "photoemission": r"Energy relative to $E_F$ (eV)",
    "pl": "Photon energy (eV)",
    # "exafs" covers *two* spaces sharing one kind: chi(k) in A^-1 and its
    # Fourier transform |chi(R)| in A (exafs.fourier_transform). This entry
    # is the k-space one, since that is what parse_xas_calculation returns;
    # plot_exafs_r sets the R-space label itself, the same way the
    # photoemission functions pick their own label per spectrum rather than
    # relying on a single fixed entry here.
    "exafs": r"$k$ ($\mathrm{\AA}^{-1}$)",
    # plot_tas switches this to wavelength itself when asked, the same
    # per-call choice the photoemission functions make.
    "tas": "Photon energy (eV)",
    "xrd": r"2$\theta$ (°)",
    # The Huang-Rhys spectral function of lineshape.py: sticks at the phonon
    # energies, in meV, not a photon-energy axis.
    "huang_rhys": "Phonon energy (meV)",
    # sample.quadrupole_excess: 57Fe doublets on a Doppler-velocity axis,
    # and the EFG site distribution (its default quantity, |C_Q|).
    "mossbauer": "Velocity (mm/s)",
    "efg": r"$|C_Q|$ (MHz)",
}
# This used to silently drift from core.SpectrumKind (it once had "pl" but
# was missing "optical", while SpectrumKind had "optical" but was missing
# "pl" -- each contract's gap invisible from the other's file, see
# core.SpectrumKind's comment): a Spectrum of a kind missing here just
# falls back to plot_comparison's `s.units` (e.g. plain "eV" instead of
# "Energy (eV)") rather than erroring, so the drift went unnoticed. Checked
# here, once, at import time, so a future new SpectrumKind value without a
# label fails loudly instead.
assert set(get_args(SpectrumKind)) <= set(_XLABELS), (
    f"_XLABELS is missing an entry for: {set(get_args(SpectrumKind)) - set(_XLABELS)} "
    "-- every core.SpectrumKind value needs a label here."
)


def _infer_kind(label: str, host_elements=None) -> str | None:
    """A defect label's kind (``"intrinsic"``/``"extrinsic"``), from its
    doped-style name with ``defects_file.defect_kind``; ``None`` when the
    name or the host cannot tell. A vacancy is intrinsic whatever the host;
    ``A_B``/``A_i`` needs ``host_elements`` -- without it, ``None``, never
    a guess. Only the part before a ``", q = "`` charge suffix counts."""
    from .defects_file import defect_kind

    name = str(label).split(", q = ")[0]
    try:
        kind, _ = defect_kind(name, host_elements)
    except Exception:  # an unparseable name: unknown, not an error in a figure
        return None
    return kind


def _defect_colors(labels, colormap=None, host_elements=None, kinds=None) -> dict:
    """``{label: colour}`` for the defect traces of one figure, by defect
    kind (``_spectra_style.KIND_COLORS``: intrinsic blues, extrinsic
    oranges, unknown greys). ``kinds`` gives them directly; otherwise each
    is inferred from its label (``_infer_kind``). An explicit ``colormap``
    keeps the old behaviour: evenly sampled from that map, kind ignored."""
    labels = list(labels)
    if colormap is not None:
        _, colors = bulk_defect_colors(max(len(labels), 1), colormap)
        return dict(zip(labels, colors))
    if kinds is None:
        kinds = [_infer_kind(label, host_elements) for label in labels]
    return dict(zip(labels, kind_colors(list(kinds))))


def _legend(ax: Axes, *, outside: bool | None = None, n_entries: int | None = None) -> None:
    """Frameless legend, placed outside the axes when it would otherwise
    sit on top of the data.

    ``outside=None`` (default) decides from the number of entries: up to
    four, matplotlib's own ``loc="best"`` reliably finds a gap; past that
    the legend is large enough that "best" usually means "on top of a
    curve", so it moves to the right of the axes instead. ``True``/
    ``False`` force it either way.

    This is a placement decision only -- the entries, their order and
    their labels are untouched, so anything reading ``ax.get_legend()``
    sees exactly what it did before.
    """
    _, labels = ax.get_legend_handles_labels()
    if not labels:
        return
    if outside is None:
        outside = (n_entries if n_entries is not None else len(labels)) > 4
    if outside:
        ax.legend(
            frameon=False, fontsize=get_legend_font_size(),
            loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0,
        )
    else:
        ax.legend(frameon=False, fontsize=get_legend_font_size())


def _annotate_applied_shifts(ax: Axes, spectra: dict[str, Spectrum]) -> None:
    """Note any energy shift that was applied to the spectra being shown,
    in the corner of the axes.

    A rigid shift is the one manipulation that changes where a peak
    *appears* without changing the data's shape, so a figure that hides it
    invites exactly the wrong reading ("these edges coincide") -- see
    ``xas.align_spectra``. ``Spectrum.shifted`` already records the
    cumulative shift in ``metadata["shift_applied"]``; this only reports
    what is there, and stays silent when nothing was shifted (it never
    infers a shift that isn't recorded).
    """
    shifted = {
        label: float(s.metadata["shift_applied"])
        for label, s in spectra.items()
        if s.metadata.get("shift_applied")
    }
    if not shifted:
        return
    if len(shifted) == 1:
        (label, delta), = shifted.items()
        text = f"{label} shifted {delta:+.2f} eV"
    else:
        text = "shifted: " + ", ".join(f"{lbl} {d:+.2f} eV" for lbl, d in shifted.items())
    ax.annotate(
        text, xy=(0.02, 0.02), xycoords="axes fraction",
        fontsize=get_legend_font_size() * 0.9, color=MUTED_COLOR, va="bottom", ha="left",
    )


def _annotate_direct(ax: Axes, label: str, x: float, y: float, color) -> None:
    """Label a trace at its own right-hand end, instead of in a legend --
    the readable option once several offset spectra are stacked, since it
    removes the legend-to-curve lookup entirely."""
    ax.annotate(
        label, xy=(x, y), xytext=(4, 0), textcoords="offset points",
        color=color, fontsize=get_legend_font_size(), va="center", ha="left",
        annotation_clip=False,
    )


def _label(raw: str | None) -> str | None:
    """Best-effort ``doped``-style formatting for a legend label -- see
    ``_doped_style.format_defect_name`` (falls back to ``raw`` unchanged
    for labels that aren't in ``doped``'s ``<name>_<charge>`` convention,
    which covers plain labels like ``"bulk"``/``"CdTe pristine"`` too)."""
    return raw if raw is None else format_defect_name(raw)


# Per-technique default x-view window, applied instead of the full
# computed-data range when the caller doesn't pass an explicit xlim= --
# only populated for a kind with a genuine, material-independent physical
# anchor to hang a default on. "photoemission" has one: 0 is always the
# Fermi level once align_to_efermi=True (the module's own default) has
# been applied, so "a few eV either side of E_F" is a sensible default
# regardless of which material/defect produced the spectrum -- unlike,
# say, XAS (absolute edge energies span keV-to-tens-of-keV depending on
# element/edge) or NMR (ppm ranges vary by orders of magnitude between
# nuclei), where no single default window would be sensible across
# different uses, so those kinds are deliberately left out rather than
# given an invented number. This was a real bug, not a hypothetical: a
# whole-cell PDOS calculation's raw vasprun.xml energy grid can span tens
# of eV of semicore states that are never of interest for VALENCE-band
# photoemission (observed: -80 to +65 eV), drowning out the few-eV window
# around E_F where the actual physics (valence-band edge, defect gap
# states) lives.
#
# Expressed in the flipx=True (binding-energy) convention --
# photoemission_spectrum's own default and the standard photoemission
# plotting convention (see _photoemission_xlabel_and_direction) --
# _apply_default_xlim negates it for any spectrum built with flipx=False.
_DEFAULT_XLIM: dict[str, tuple[float, float]] = {
    "photoemission": (-2.0, 6.0),
}


def _apply_default_xlim(
    ax: Axes, kind: str, xlim: tuple[float, float] | None, spectra: dict[str, Spectrum]
) -> None:
    """Apply ``xlim`` if given; else this package's own per-``kind``
    default (``_DEFAULT_XLIM``) if one exists *and* every spectrum being
    shown was actually Fermi-aligned (``metadata["aligned_to_efermi"]``
    -- the default's assumed zero only means something relative to that
    reference; skipped with a warning, not silently applied to the wrong
    axis, if that's missing); else leaves matplotlib's own auto-scaled
    full-data-range limits alone.

    Only handles the ``flipx`` sign convention for ``kind="photoemission"``
    specifically (the only kind with a default so far) -- see
    ``_DEFAULT_XLIM``'s comment.
    """
    if xlim is not None:
        ax.set_xlim(xlim)
        return

    default = _DEFAULT_XLIM.get(kind)
    if default is None:
        return

    unaligned = [lbl for lbl, s in spectra.items() if not s.metadata.get("aligned_to_efermi")]
    if unaligned:
        warnings.warn(
            f"Not applying the default {kind!r} x-window {default} -- "
            f"{unaligned} has no recorded Fermi-level alignment "
            "(metadata['aligned_to_efermi']) -- the default's assumed "
            "zero doesn't necessarily mean anything for it. Pass xlim= "
            "explicitly, or build the spectrum with align_to_efermi=True "
            "(the default) if that's not deliberate.",
            stacklevel=3,
        )
        return

    if kind == "photoemission":
        flips = {s.metadata.get("flipx", False) for s in spectra.values()}
        if len(flips) > 1:
            warnings.warn(
                "Not applying the default photoemission x-window -- "
                "spectra disagree on metadata['flipx'], so a single "
                "default direction can't be chosen; pass xlim= "
                "explicitly.",
                stacklevel=3,
            )
            return
        if not flips.pop():
            default = (-default[1], -default[0])

    ax.set_xlim(default)


# ---------------------------------------------------------------------------
# IR / Raman / NMR stick-spectrum comparison
# ---------------------------------------------------------------------------


@styled_plot(family="spectrum")
def plot_comparison(
    spectra: dict[str, Spectrum],
    fwhm: float = 10.0,
    shape: str = "lorentzian",
    normalise: bool = True,
    offset: float = 1.1,
    sticks: bool = True,
    broaden: bool | None = None,
    xlim: tuple[float, float] | None = None,
    bulk_label: str | None = None,
    colormap=None,
    host_elements=None,
    direct_labels: bool = False,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> Axes:
    """Stacked (or overlaid, ``offset=0``) comparison of labelled spectra,
    e.g. ``{"CdTe (pristine)": s0, "v_Cd^0": s1, "Te_Cd^0": s2}`` -- the
    main IR/Raman (and NMR stick-spectrum) comparison plot, but usable
    generically for any ``Spectrum`` kind (see ``broaden`` below).

    Stick spectra (``Spectrum.is_stick``, e.g. IR/Raman/NMR/XPS) are
    broadened onto a common x-grid before plotting -- meaningless as a
    line otherwise. Already-continuous spectra (``is_stick=False``, e.g.
    XAS/optical/photoemission) are plotted as-is, on their own native
    grid: broadening a spectrum that is already a dense, pre-broadened
    curve double-smears it, and applying ``fwhm``'s default (10, meant
    for a cm^-1-scale stick spectrum) to an eV-scale continuous one
    produces a broadening envelope tens of eV wide that swamps the real,
    few-eV-wide structure -- a real bug this ``broaden``/``is_stick``
    mechanism fixes, not a hypothetical one; see ``Spectrum.is_stick``'s
    docstring. ``offset`` vertically separates the traces (``0`` to
    overlay) either way.

    Parameters
    ----------
    spectra
        ``{label: Spectrum}``, all the same ``kind`` *and* the same
        ``is_stick`` (raises if either is mixed -- pass ``broaden=``
        explicitly to force a decision instead of mixing incompatible
        spectra in one call).
    broaden
        ``None`` (default): decide from ``spectra``'s own ``is_stick``
        (every producer in this package sets it correctly, see
        ``Spectrum.is_stick``'s docstring). Pass ``True``/``False`` to
        override -- e.g. extra visual smoothing on top of an already-
        continuous spectrum, deliberately chosen rather than accidental.
    xlim
        Explicit ``(lo, hi)`` x-axis limits. If not given, this
        package's own per-``kind`` default view window is used when one
        exists (``_DEFAULT_XLIM`` -- currently just ``"photoemission"``,
        anchored at the Fermi level rather than the full, often far
        wider, computed-data range -- see its comment), else matplotlib's
        own auto-scaled full-data-range limits are left alone.
    bulk_label
        If given and present in ``spectra``, that trace is drawn in the
        shared bulk colour/linestyle (``_doped_style.BULK_COLOR``/
        ``BULK_LINESTYLE``) and every other trace coloured by defect kind
        (below) -- the same bulk-vs-defect convention used across every
        technique's comparison plot here. ``None`` (default): every trace
        coloured by defect kind.
    colormap
        ``None`` (default): each defect trace coloured by its kind
        (``_spectra_style.KIND_COLORS``: intrinsic blues, extrinsic
        oranges, unknown greys), inferred from its label with
        ``defects_file.defect_kind``. Given: forwarded to
        ``_doped_style.get_colormap`` and sampled evenly, kind ignored.
    host_elements
        The host's elements (``["Cd", "Te"]``), so that ``Te_Cd`` reads
        as intrinsic and ``Cu_Cd`` as extrinsic. Without it only vacancies
        have a kind (intrinsic); every other label is unknown, grey.
    """
    if not spectra:
        raise ValueError("No spectra given")
    kinds = {s.kind for s in spectra.values()}
    if len(kinds) > 1:
        raise ValueError(f"Mixed spectrum kinds: {kinds}")
    kind = kinds.pop()

    if broaden is None:
        stick_flags = {s.is_stick for s in spectra.values()}
        if len(stick_flags) > 1:
            raise ValueError(
                f"Mixed Spectrum.is_stick values among {list(spectra)} -- "
                "can't decide whether to broaden a mix of stick and "
                "already-continuous spectra; pass broaden= explicitly, "
                "or don't mix them."
            )
        broaden = stick_flags.pop()

    x = None
    if broaden:
        lo = min(s.positions.min() for s in spectra.values())
        hi = max(s.positions.max() for s in spectra.values())
        pad = max((hi - lo) * 0.05, 5 * fwhm)
        x = np.linspace(lo - pad, hi + pad, 3000)

    if ax is None:
        # Twice the preset's width, and taller with every trace -- except
        # under `publication`, whose width is one column: there the same
        # figure is fitted to the column, height scaled with the width, and
        # a constrained layout keeps whatever is drawn beside the axes (the
        # legend past four entries, direct labels) inside that width rather
        # than widening the saved file.
        _, ax = plt.subplots(
            figsize=derived_figsize(2.0, 0.5 + 0.5 * len(spectra), keep_aspect=True),
            layout="constrained" if figure_width_is_final() else None,
        )

    defect_labels = [lbl for lbl in spectra if lbl != bulk_label]
    color_by_label = _defect_colors(defect_labels, colormap, host_elements)
    if bulk_label is not None and bulk_label in spectra:
        color_by_label[bulk_label] = BULK_COLOR

    trace_ends: list[tuple[str, float, float, object]] = []
    for i, (label, s) in enumerate(spectra.items()):
        s_ = s.normalised() if normalise else s
        if broaden:
            plot_x, y = s_.broadened(x=x, fwhm=fwhm, shape=shape)
        else:
            plot_x, y = s_.positions, s_.intensities
        if normalise and y.max() > 0:
            y = y / y.max()
        base = i * offset
        color = color_by_label[label]
        ls = BULK_LINESTYLE if label == bulk_label else "-"
        # The reference trace is deliberately a touch lighter than the
        # data it is a reference *for* -- same hierarchy the charcoal
        # BULK_COLOR gives it, carried into line weight.
        lw = plt.rcParams["lines.linewidth"] * (0.85 if label == bulk_label else 1.0)
        ax.plot(plot_x, y + base, label=_label(label), color=color, ls=ls, lw=lw, zorder=3)
        trace_ends.append((label, plot_x[-1] if len(plot_x) else 0.0, (y[-1] if len(y) else 0.0) + base, color))
        if sticks and broaden:
            # A vertical marker per discrete peak under the broadened
            # line -- meaningless for an already-continuous spectrum
            # (thousands of sample points, not a handful of peaks), so
            # only drawn when actually broadening a stick spectrum.
            ax.vlines(
                s_.positions,
                base,
                base + s_.intensities / (s_.intensities.max() or 1) * 0.9,
                color=color,
                alpha=0.25,
                lw=0.8,
            )

    ax.set_xlabel(_XLABELS.get(kind, s.units))
    ax.set_ylabel("Intensity (arb. units)")
    ax.set_yticks([])
    if kind == "nmr":
        ax.invert_xaxis()  # NMR convention: delta decreases to the right
    _apply_default_xlim(ax, kind, xlim, spectra)
    if direct_labels:
        # Label each trace at its own end; no legend at all, so there is
        # nothing to look up. Only sensible for stacked traces, hence the
        # explicit opt-in rather than a heuristic default.
        for label, x_end, y_end, color in trace_ends:
            _annotate_direct(ax, _label(label) or label, x_end, y_end, color)
    else:
        _legend(ax, n_entries=len(spectra))
    return ax


# ---------------------------------------------------------------------------
# Shift vs. distance-to-defect -- shared implementation for NMR and XPS
#
# Two calling conventions, identical between plot_shifts_vs_distance (NMR)
# and plot_core_level_shifts (XPS) -- resolved by _resolve_nmr_rows/
# _resolve_xps_rows below, one small technique-specific resolver each
# (they call different underlying shifts_vs_distance functions with
# different required arguments -- XPS needs a level, NMR doesn't), but
# both following the exact same shape and error-message wording:
#
# (a) Pre-built rows -- result_or_rows is already the list[dict] produced
#     by nmr.shifts_vs_distance/xps.shifts_vs_distance (the original
#     interface, and what _plot_shift_vs_distance itself still consumes).
# (b) Direct -- result_or_rows is an NMRResult/XPSResult, plus structure
#     and defect_frac_coords (and, for XPS, level): the row table is built
#     internally by calling the technique's own shifts_vs_distance, so the
#     caller doesn't have to do that by hand first -- the natural way to
#     call these, mirroring nmr.shifts_vs_distance/xps.shifts_vs_distance's
#     own signatures.
#
# Both resolvers are used *before* _plot_shift_vs_distance ever sees the
# data -- panel grouping (_key, keyed on species/(species, level)) always
# operates on the same list[dict] shape regardless of which calling
# convention was used, so "one panel per species" holds either way; it is
# never grouped per row/site.
# ---------------------------------------------------------------------------


def _resolve_nmr_rows(
    result_or_rows, structure, defect_frac_coords, reference, reference_radius
) -> list[dict]:
    if isinstance(result_or_rows, list):
        return result_or_rows

    from .nmr import NMRResult
    from .nmr import shifts_vs_distance as _nmr_shifts_vs_distance

    if not isinstance(result_or_rows, NMRResult):
        raise TypeError(
            "result_or_rows must be a list of rows (nmr.shifts_vs_distance's "
            f"output) or an NMRResult, got {type(result_or_rows).__name__}"
        )
    if structure is None or defect_frac_coords is None:
        raise ValueError(
            "structure and defect_frac_coords are required when result_or_rows "
            "is an NMRResult, not pre-built rows"
        )
    return _nmr_shifts_vs_distance(
        result_or_rows, structure, defect_frac_coords,
        reference=reference, reference_radius=reference_radius,
    )


def _resolve_xps_rows(
    result_or_rows, structure, defect_frac_coords, level, reference, reference_radius, alignment_shift
) -> list[dict]:
    if isinstance(result_or_rows, list):
        return result_or_rows

    from .xps import XPSResult
    from .xps import shifts_vs_distance as _xps_shifts_vs_distance

    if not isinstance(result_or_rows, XPSResult):
        raise TypeError(
            "result_or_rows must be a list of rows (xps.shifts_vs_distance's "
            f"output) or an XPSResult, got {type(result_or_rows).__name__}"
        )
    if structure is None or defect_frac_coords is None or level is None:
        raise ValueError(
            "structure, defect_frac_coords and level are required when "
            "result_or_rows is an XPSResult, not pre-built rows"
        )
    # xps.shifts_vs_distance reports one level at a time (module docstring:
    # "call it once per level of interest and concatenate the results") --
    # level may be a single AO label or a sequence of them, concatenated
    # here so the caller doesn't have to loop by hand either.
    levels = [level] if isinstance(level, str) else list(level)
    rows: list[dict] = []
    for lvl in levels:
        rows.extend(
            _xps_shifts_vs_distance(
                result_or_rows, structure, defect_frac_coords, lvl,
                reference=reference, reference_radius=reference_radius,
                alignment_shift=alignment_shift,
            )
        )
    return rows


@styled_plot(family="displacement")
def _plot_shift_vs_distance(
    rows: list[dict],
    value_key: str,
    ylabel: str,
    panel_fields: tuple[str, ...],
    panels: list | None = None,
    sharey: bool = False,
    axes: np.ndarray | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> np.ndarray:
    """Shared implementation behind ``plot_shifts_vs_distance`` (NMR) and
    ``plot_core_level_shifts`` (XPS) -- structurally identical plots (a
    scalar vs. distance-to-defect, one panel per grouping key), differing
    only in which field carries the value/its label and what the panels
    are keyed by (species alone for NMR; (species, level) for XPS, since
    one ``XPSResult`` can carry several core levels per site) -- unified
    here rather than kept as two near-duplicate implementations.
    """
    if not rows:
        raise ValueError("No rows given")

    def _key(row: dict):
        if len(panel_fields) == 1:
            return row[panel_fields[0]]
        return tuple(row[f] for f in panel_fields)

    def _title(key) -> str:
        return key if len(panel_fields) == 1 else " ".join(str(k) for k in key)

    if panels is None:
        panels = list(dict.fromkeys(_key(r) for r in rows))
    if not panels:
        raise ValueError("No panels to plot")

    # Under `publication` the panels share one column, and the axis label
    # is wider than a third of one: a single label under them all then,
    # instead of one each (on a figure made here; axes= passed in keep
    # theirs).
    shared_xlabel = axes is None and figure_width_is_final() and len(panels) > 1
    xlabel = r"Distance to defect ($\mathrm{\AA}$)"

    if axes is None:
        # One preset width per panel; under `publication` the panels share
        # its one column instead (derived_figsize).
        #
        # layout="constrained": without it, the x-axis label on a figure
        # this much wider than doped.mplstyle's own single-panel figsize
        # (its margins are tuned for that one size, not an arbitrary
        # per-panel multiple of it) renders partially *below* the canvas
        # -- confirmed directly (matplotlib's own get_window_extent()
        # reports a negative y0 for the label without this). bbox_inches=
        # "tight" on save (styled_plot, below) happens to paper over this
        # for the one path that goes through it (an explicit filename=),
        # by re-measuring and growing the *saved* canvas after the fact --
        # it does nothing for the figure as rendered anywhere else
        # (interactively, inline in a notebook, or a caller's own
        # fig.savefig() without that flag), where the label stays clipped.
        # constrained_layout fixes the actual internal margins instead, so
        # every rendering path is correct, not just the one this package's
        # own savefig call happens to touch.
        _, axes = plt.subplots(
            1, len(panels), figsize=derived_figsize(len(panels), 1.0), sharey=sharey,
            squeeze=False, layout="constrained",
        )
        axes = axes[0]
    elif len(axes) != len(panels):
        raise ValueError(f"Got {len(axes)} axes for {len(panels)} panels")

    for ax, key in zip(axes, panels):
        panel_rows = [r for r in rows if _key(r) == key]
        title = _title(key)
        if not panel_rows:
            ax.set_title(f"{title} (no sites)")
            continue
        x = [r["distance_ang"] for r in panel_rows]
        y = [r[value_key] for r in panel_rows]
        ax.axhline(0.0, color=MUTED_COLOR, lw=0.8, zorder=1)
        # Horizontal guides only: these panels are read by *value* (how
        # far is this site's shift from zero), which is exactly the case
        # a y-grid helps and an x-grid only adds ink to.
        ax.grid(axis="y", zorder=0)
        ax.scatter(x, y, s=18, zorder=3)
        ax.set_title(title)
        if not shared_xlabel:
            ax.set_xlabel(xlabel)

    if shared_xlabel:
        axes[0].figure.supxlabel(xlabel, fontsize=plt.rcParams["axes.labelsize"])
    axes[0].set_ylabel(ylabel)
    return axes


def plot_shifts_vs_distance(
    result_or_rows,
    structure=None,
    defect_frac_coords=None,
    species: list[str] | None = None,
    reference=None,
    reference_radius: float = 6.0,
    sharey: bool = False,
    axes: np.ndarray | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> np.ndarray:
    """Chemical shift vs. distance-to-defect, one panel per species -- the
    main defect-NMR plot: for a low-symmetry defect supercell this shows
    which coordination shells are perturbed and by how much, far more
    directly than a broadened stick spectrum does (``plot_comparison`` on
    ``nmr.nmr_stick_spectrum``'s output), which collapses the spatial
    information away entirely. Shares its implementation with
    ``plot_core_level_shifts`` (XPS) -- see ``_plot_shift_vs_distance``.

    Two calling conventions (see ``_resolve_nmr_rows``, and
    ``plot_core_level_shifts`` for the identical XPS-side pattern):

    (a) ``result_or_rows`` already the ``list[dict]`` table from
        ``nmr.shifts_vs_distance`` (``structure``/``defect_frac_coords``
        not needed then).
    (b) ``result_or_rows`` an ``nmr.NMRResult`` -- ``structure`` and
        ``defect_frac_coords`` are then required, and the table is built
        internally via ``nmr.shifts_vs_distance(result_or_rows, structure,
        defect_frac_coords, reference=reference, reference_radius=
        reference_radius)`` -- the natural way to call this directly on a
        parsed result, without building the table by hand first.

    Parameters
    ----------
    result_or_rows
        Either form above.
    structure, defect_frac_coords, reference, reference_radius
        Forwarded to ``nmr.shifts_vs_distance`` -- only used (and only
        required) for calling convention (b).
    species
        Which species get their own panel, and in what order. Default: all
        species present in the (resolved) rows, in first-appearance order.
        Always grouped by species -- never one panel per site/row.
    sharey
        Share the y-axis (shift) range across panels -- useful to compare
        perturbation magnitude between species at a glance, at the cost of
        detail for whichever species has the smaller shifts.
    axes
        Existing array of Axes to plot into (one per species, matching
        ``species``/its default). A new figure is created if not given.
    style_file, filename
        See the module docstring.

    Returns
    -------
    The array of Axes used (one per species).
    """
    rows = _resolve_nmr_rows(result_or_rows, structure, defect_frac_coords, reference, reference_radius)
    return _plot_shift_vs_distance(
        rows,
        value_key="shift_ppm",
        ylabel=r"$\delta$ (ppm)",
        panel_fields=("species",),
        panels=species,
        sharey=sharey,
        axes=axes,
        style_file=style_file,
        filename=filename,
    )


def plot_core_level_shifts(
    result_or_rows,
    structure=None,
    defect_frac_coords=None,
    level: str | Sequence[str] | None = None,
    panels: list[tuple[str, str]] | None = None,
    reference=None,
    reference_radius: float = 6.0,
    alignment_shift: float = 0.0,
    sharey: bool = False,
    axes: np.ndarray | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> np.ndarray:
    """Core-level shift vs. distance-to-defect, one panel per
    (species, level) -- the main defect-XPS plot. Structurally the same
    plot as ``plot_shifts_vs_distance`` (NMR's equivalent), just faceted
    by (species, level) instead of species alone -- both share
    ``_plot_shift_vs_distance``'s implementation, not two near-duplicate
    ones.

    Two calling conventions (see ``_resolve_xps_rows``, and
    ``plot_shifts_vs_distance`` for the identical NMR-side pattern):

    (a) ``result_or_rows`` already the ``list[dict]`` table -- one or more
        concatenated calls to ``xps.shifts_vs_distance`` (``structure``/
        ``defect_frac_coords``/``level`` not needed then).
    (b) ``result_or_rows`` an ``xps.XPSResult`` -- ``structure``,
        ``defect_frac_coords`` and ``level`` are then required (``level``
        may be a single AO label, e.g. ``"3d"``, or a sequence of them --
        each is a separate ``xps.shifts_vs_distance`` call, concatenated,
        mirroring "call it once per level of interest and concatenate the
        results" from that function's own docstring), and the table is
        built internally -- the natural way to call this directly on a
        parsed result, without building the table by hand first.

    Parameters
    ----------
    result_or_rows
        Either form above.
    structure, defect_frac_coords, level, reference, reference_radius,
    alignment_shift
        Forwarded to ``xps.shifts_vs_distance`` -- only used (and only
        required, for ``structure``/``defect_frac_coords``/``level``) for
        calling convention (b).
    panels
        Which ``(species, level)`` pairs get their own panel, and in what
        order. Default: every pair present in the (resolved) rows, in
        first-appearance order. Always grouped by (species, level) --
        never one panel per site/row.
    sharey
        Share the y-axis (shift) range across panels.
    axes
        Existing array of Axes to plot into (one per panel). A new figure
        is created if not given.
    style_file, filename
        See the module docstring.

    Returns
    -------
    The array of Axes used (one per panel).
    """
    rows = _resolve_xps_rows(
        result_or_rows, structure, defect_frac_coords, level,
        reference, reference_radius, alignment_shift,
    )
    return _plot_shift_vs_distance(
        rows,
        value_key="shift_eV",
        ylabel="Core-level shift (eV)",
        panel_fields=("species", "level"),
        panels=panels,
        sharey=sharey,
        axes=axes,
        style_file=style_file,
        filename=filename,
    )


# ---------------------------------------------------------------------------
# XAS
# ---------------------------------------------------------------------------


@styled_plot(family="spectrum")
def plot_xas_comparison(
    spectra: dict[str, Spectrum],
    normalise: bool = True,
    xlim: tuple[float, float] | None = None,
    bulk_label: str | None = None,
    colormap=None,
    host_elements=None,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> Axes:
    """Overlay of XAS spectra (e.g. bulk vs defect, one per absorber/edge),
    e.g. ``{"CdTe bulk (Te K)": total_bulk, "v_Cd (Te K)": total_defect}``
    from ``xas.parse_xas_calculation``'s ``"total"`` (or an individual
    site's ``Spectrum``).

    Unlike ``plot_comparison``, this does **not** call ``Spectrum.
    broadened`` -- an ICORELEVEL=2 spectrum from ``xas.py`` is already a
    dense, CH_SIGMA-broadened curve (see ``xas.py``'s module docstring),
    not a stick spectrum; broadening it again would double-smear it and,
    with ``CH_NEDOS`` ~1000 points treated as that many individual sticks,
    be needlessly slow.

    Refuses to plot silently if any input spectrum has no recorded energy
    alignment (``xas.align_spectra`` sets ``metadata["aligned"]`` -- see
    ``xas.py``'s module docstring for why comparing raw positions is not a
    smaller version of the right answer, it's a different question):
    ``warnings.warn``s rather than raising, so the plot can still be made
    for a quick look, but the warning is impossible to miss.

    ``xlim``: explicit x-axis window, as ``plot_comparison``'s. There is no
    per-kind default for XAS (absolute edge energies span keV to tens of
    keV depending on element/edge, so no single window is sensible across
    uses -- see ``_DEFAULT_XLIM``'s comment), so omitting it leaves
    matplotlib's full-data-range limits alone.

    ``bulk_label``/``colormap``/``host_elements``: same bulk-vs-defect colour convention as
    ``plot_comparison`` -- see there.
    """
    if not spectra:
        raise ValueError("No spectra given")

    from .xas import require_aligned

    require_aligned(spectra, "plot_xas_comparison")

    if ax is None:
        _, ax = plt.subplots()

    defect_labels = [lbl for lbl in spectra if lbl != bulk_label]
    color_by_label = _defect_colors(defect_labels, colormap, host_elements)
    if bulk_label is not None and bulk_label in spectra:
        color_by_label[bulk_label] = BULK_COLOR

    for label, s in spectra.items():
        y = s.intensities / s.intensities.max() if normalise and s.intensities.max() > 0 else s.intensities
        ls = BULK_LINESTYLE if label == bulk_label else "-"
        ax.plot(s.positions, y, label=_label(label), color=color_by_label[label], ls=ls)

    ax.set_xlabel(_XLABELS.get("xas", "Energy (eV)"))
    ax.set_ylabel("Absorption (arb. units)" if normalise else r"Im($\varepsilon$), isotropic")
    _apply_default_xlim(ax, "xas", xlim, spectra)
    _annotate_applied_shifts(ax, spectra)
    _legend(ax)
    return ax


@styled_plot(family="spectrum")
def plot_xas_vs_distance(
    site_spectra: dict[int, Spectrum],
    bulk: Spectrum | None = None,
    normalise: bool = True,
    colormap=None,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> Axes:
    """Per-absorber-site XAS spectra, coloured by distance-to-defect, with
    an optional bulk reference overlaid -- **the** supercell-size
    convergence check for this method, front and centre rather than a
    footnote: far-from-defect sites' curves should visibly collapse onto
    the bulk curve (or onto each other) if the supercell is large enough
    to isolate the defect from its own periodic images; if they don't,
    that's a sign the supercell needs to be bigger before the near-defect
    sites' spectra can be trusted either.

    Parameters
    ----------
    site_spectra
        ``{site_index: Spectrum}``, e.g. ``xas.parse_xas_calculation``'s
        ``"sites"`` after ``xas.align_spectra`` -- each ``Spectrum.
        metadata`` must have ``"distance_to_defect"`` (set by
        ``parse_xas_calculation`` when the manifest was written with
        ``defect_frac_coords``) and ``"aligned"`` (see ``xas.py``'s module
        docstring; enforced the same way as ``plot_xas_comparison``).
    bulk
        Optional bulk-reference ``Spectrum`` (also alignment-checked),
        drawn in the shared bulk colour/linestyle (``_doped_style.
        BULK_COLOR``/``BULK_LINESTYLE``) for the near/far sites to be
        compared against directly.
    colormap
        Forwarded to ``_doped_style.get_colormap``; sites are coloured by
        ``distance_to_defect`` (one end of the map = nearest).
    """
    if not site_spectra:
        raise ValueError("No site spectra given")

    missing_distance = [
        idx for idx, s in site_spectra.items() if s.metadata.get("distance_to_defect") is None
    ]
    if missing_distance:
        raise ValueError(
            f"No distance_to_defect in metadata for site(s) {missing_distance} -- "
            "was this parsed from a manifest written with defect_frac_coords?"
        )

    from .xas import require_aligned

    to_check = dict(site_spectra)
    if bulk is not None:
        to_check["__bulk__"] = bulk
    require_aligned(to_check, "plot_xas_vs_distance")

    if ax is None:
        _, ax = plt.subplots()

    distances = [s.metadata["distance_to_defect"] for s in site_spectra.values()]
    dmin, dmax = min(distances), max(distances)
    span = (dmax - dmin) or 1.0
    colormap = get_colormap(colormap, default="viridis")

    for idx in sorted(site_spectra, key=lambda i: site_spectra[i].metadata["distance_to_defect"]):
        s = site_spectra[idx]
        d = s.metadata["distance_to_defect"]
        y = s.intensities / s.intensities.max() if normalise and s.intensities.max() > 0 else s.intensities
        color = colormap((d - dmin) / span)
        ax.plot(s.positions, y, color=color, lw=1.0, alpha=0.85, zorder=2)

    if bulk is not None:
        y = bulk.intensities / bulk.intensities.max() if normalise and bulk.intensities.max() > 0 else bulk.intensities
        ax.plot(
            bulk.positions, y, color=BULK_COLOR, lw=2.0, ls=BULK_LINESTYLE, label=_label("bulk"), zorder=3
        )
        _legend(ax)

    sm = plt.cm.ScalarMappable(cmap=colormap, norm=plt.Normalize(dmin, dmax))
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label(r"Distance to defect ($\mathrm{\AA}$)")

    ax.set_xlabel(_XLABELS.get("xas", "Energy (eV)"))
    ax.set_ylabel("Absorption (arb. units)" if normalise else r"Im($\varepsilon$), isotropic")
    return ax


# ---------------------------------------------------------------------------
# Optical (sub-gap absorption)
# ---------------------------------------------------------------------------


@styled_plot(family="spectrum")
def plot_subgap_absorption(
    defect_spectrum: Spectrum,
    bulk_spectrum: Spectrum,
    gap_energy: float,
    bulk_label: str = "bulk",
    defect_label: str = "defect",
    host_elements=None,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> Axes:
    """Bulk vs. defect absorption coefficient, with the sub-gap window
    (E < ``gap_energy``) highlighted -- the main defect-optical plot (see
    ``optical.subgap_absorption``, which computes the excess absorption
    this just visualises).

    Parameters
    ----------
    defect_spectrum, bulk_spectrum
        ``optical.absorption_coefficient(...)``-style ``Spectrum``s
        (positions = energy in eV, intensities = alpha in cm^-1).
    gap_energy
        The bulk gap (eV) -- shown as a vertical line, with the region
        below it shaded to mark the sub-gap window.
    bulk_label, defect_label
        Legend labels -- formatted through ``doped``'s ``format_defect_
        name`` when they match its ``<name>_<charge>`` convention (e.g.
        pass ``defect_label="v_Cd_0"``), left as-is otherwise (the
        default plain ``"bulk"``/``"defect"`` text).
    host_elements
        As ``plot_comparison``: the defect curve takes the first colour of
        ``defect_label``'s kind (grey when the label does not tell).
    """
    if ax is None:
        _, ax = plt.subplots()

    defect_color = _defect_colors([defect_label], host_elements=host_elements)[defect_label]

    # Fill at 0.10 opacity, not an opaque grey block: the band marks a
    # *region of interest*, and at full opacity it competes with the two
    # curves it exists to draw attention to. The dashed edge line is what
    # actually carries the gap energy; the wash only says "this side".
    ax.axvspan(
        defect_spectrum.positions.min(), gap_energy,
        color=MUTED_COLOR, alpha=0.10, lw=0, zorder=0, label="sub-gap",
    )
    ax.axvline(gap_energy, color=MUTED_COLOR, lw=1.0, ls="--", zorder=1)
    ax.plot(
        bulk_spectrum.positions, bulk_spectrum.intensities,
        label=_label(bulk_label), color=BULK_COLOR, ls=BULK_LINESTYLE, lw=1.5, zorder=3,
    )
    ax.plot(
        defect_spectrum.positions, defect_spectrum.intensities,
        label=_label(defect_label), color=defect_color, lw=1.5, zorder=3,
    )

    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel(r"$\alpha$ (cm$^{-1}$)")
    _legend(ax)
    return ax


# The three optical.py difference quantities (its module docstring, part
# 4b), with the y label each one's units call for.
_DIFFERENTIAL_ABSORPTION_YLABELS = {
    "absorption_cross_section": r"$\sigma$ (cm$^{2}$)",
    "defect_absorption": r"$\Delta\alpha$ (cm$^{-1}$)",
    "differential_absorption": r"$\Delta\alpha$ (cm$^{-1}$)",
}


@styled_plot(family="spectrum")
def plot_differential_absorption(
    spectra: dict[str, Spectrum],
    gap_energy: float | None = None,
    xlim: tuple[float, float] | None = None,
    colormap=None,
    host_elements=None,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> Axes:
    """Per-defect absorption cross-sections, or differential absorption
    spectra, overlaid without normalising: ``{label: Spectrum}``, for
    example one charge state per entry.

    Their size and sign are the result. That is why this is not
    ``plot_comparison``, which normalises and stacks: a cross-section in
    cm^2 compared across charge states is only meaningful at its absolute
    size, and a negative lobe (the defect removing host absorption) has to
    stay negative. The spectra must share a quantity family: all
    cross-sections (cm^2), or all differential absorption (cm^-1).

    Parameters
    ----------
    spectra
        ``optical.absorption_cross_section``, ``optical.defect_absorption``
        or ``optical.differential_absorption`` results, by label.
    gap_energy
        The bulk gap (eV), marked with a dashed line, as in
        ``plot_subgap_absorption``.
    xlim, colormap, host_elements, ax, style_file, filename
        As ``plot_comparison``.
    """
    if not spectra:
        raise ValueError("No spectra given")
    ylabels = set()
    for label, spectrum in spectra.items():
        quantity = (spectrum.metadata or {}).get("quantity")
        if quantity not in _DIFFERENTIAL_ABSORPTION_YLABELS:
            raise ValueError(
                f"{label!r} has quantity={quantity!r}; plot_differential_absorption takes "
                f"{sorted(_DIFFERENTIAL_ABSORPTION_YLABELS)}"
            )
        ylabels.add(_DIFFERENTIAL_ABSORPTION_YLABELS[quantity])
    if len(ylabels) > 1:
        raise ValueError(
            "These spectra mix cross-sections (cm^2) with differential absorption (cm^-1); "
            "plot one family per axes, or scale the cross-sections with "
            "optical.defect_absorption first"
        )
    if ax is None:
        _, ax = plt.subplots()

    colors = _defect_colors(spectra, colormap, host_elements)
    ax.axhline(0.0, color=MUTED_COLOR, lw=0.8, zorder=1)
    if gap_energy is not None:
        ax.axvline(gap_energy, color=MUTED_COLOR, lw=1.0, ls="--", zorder=1)
    for label, spectrum in spectra.items():
        color = colors[label]
        ax.plot(spectrum.positions, spectrum.intensities, color=color, lw=1.5, zorder=3,
                label=_label(label))

    ax.set_xlabel(_XLABELS["optical"])
    ax.set_ylabel(ylabels.pop())
    if xlim is not None:
        ax.set_xlim(*xlim)
    _legend(ax, n_entries=len(spectra))
    return ax


# ---------------------------------------------------------------------------
# Mode character -- the view that would have shown the Te-Te dimer stretch
# mode directly (see phonons.mode_character/rank_modes_by_character)
# ---------------------------------------------------------------------------


@styled_plot(family="spectrum")
def plot_mode_character(
    table: list[dict],
    ir_intensities: Sequence[float] | dict[int, float] | None = None,
    by: str = "weight",
    size_scale: float = 300.0,
    min_size: float = 8.0,
    color=None,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> Axes:
    """Frequency (x) vs. character on the chosen atomic motif (y), point
    size proportional to IR intensity -- the figure that would have
    immediately shown the Te-Te dimer stretch mode of neutral v_Cd in
    CdTe at 153.6 cm^-1 (89% weight on the dimer) among its ~186 other
    Gamma-point modes, rather than requiring a console table scan
    (``phonons.rank_modes_by_character``, which builds ``table``).

    Parameters
    ----------
    table
        ``phonons.rank_modes_by_character``'s return value: one dict per
        mode with at least ``mode_index``, ``frequency_cm1`` and ``by``.
    ir_intensities
        Per-mode IR intensity, either an array-like indexed by
        ``mode_index`` (i.e. covering *every* mode, not just the ones
        ``ir.gamma_point_ir_spectrum`` keeps after its ``drop_below_cm1``
        cut -- get this via ``ir.ir_spectrum_from_arrays(freqs_cm1,
        eigendisplacements, born_charges, drop_below_cm1=-1e9).
        intensities``, which retains every mode in order) or a ``{mode_
        index: intensity}`` dict. ``None`` (default): every point drawn
        at a fixed, modest size (no size encoding).
    by
        Which character component is on the y-axis: ``"weight"``
        (default), ``"stretch"`` or ``"bend"`` -- the latter two require
        every row in ``table`` to have that key set (i.e. ``table`` was
        built with a pair ``atom_indices``, see ``rank_modes_by_
        character``).
    size_scale, min_size
        Point area (``s=`` in ``Axes.scatter`` units) is
        ``min_size + size_scale * (intensity / max(intensities))``.
    color
        A single colour for every point (default: the shared "defect"
        colour from ``_doped_style.bulk_defect_colors``) -- this plot has
        no bulk/defect split of its own, one mode set at a time.

    Returns
    -------
    The ``Axes`` used, with the scatter's ``PathCollection`` accessible
    via ``ax.collections[-1]`` for further customisation (e.g. adding a
    colorbar keyed to a different quantity).
    """
    if not table:
        raise ValueError("No rows given")
    if by not in ("weight", "stretch", "bend"):
        raise ValueError(f"by must be 'weight', 'stretch' or 'bend', got {by!r}")
    missing = [row["mode_index"] for row in table if row.get(by) is None]
    if missing:
        raise ValueError(
            f"table has no {by!r} value for mode(s) {missing} -- was it built with a "
            "pair atom_indices (rank_modes_by_character(..., atom_indices=[i, j]))?"
        )

    freqs = np.array([row["frequency_cm1"] for row in table], dtype=float)
    y = np.array([row[by] for row in table], dtype=float)
    mode_indices = [row["mode_index"] for row in table]

    if ir_intensities is None:
        sizes = np.full(len(table), min_size + 0.1 * size_scale)
    else:
        if isinstance(ir_intensities, dict):
            intens = np.array([ir_intensities.get(idx, 0.0) for idx in mode_indices], dtype=float)
        else:
            intens = np.asarray(ir_intensities, dtype=float)[mode_indices]
        intens = np.clip(intens, 0.0, None)
        norm = intens.max() or 1.0
        sizes = min_size + size_scale * (intens / norm)

    if ax is None:
        _, ax = plt.subplots()

    if color is None:
        _, (color,) = bulk_defect_colors(1)

    ax.scatter(
        freqs, y, s=sizes, color=color, alpha=0.85,
        edgecolors=BULK_COLOR, linewidths=0.4, zorder=3,
    )
    # A weight/character axis is read by value against 0 and 1, so
    # horizontal guides earn their ink here too.
    ax.grid(axis="y", zorder=0)

    ax.set_xlabel(r"Frequency (cm$^{-1}$)")
    ylabels = {
        "weight": "Weight on motif",
        "stretch": "Stretch character",
        "bend": "Bend character",
    }
    ax.set_ylabel(ylabels[by])
    ax.set_ylim(-0.05, 1.05)
    return ax


# ---------------------------------------------------------------------------
# Photoemission (valence-band PDOS via Galore -- see photoemission.py's
# module docstring; NOT the same physics as plot_core_level_shifts above)
# ---------------------------------------------------------------------------


def _photoemission_xlabel_and_direction(spectra: dict[str, Spectrum]) -> tuple[str, bool]:
    """Shared x-axis label/direction logic for both photoemission plots
    below: ``photoemission.py``'s ``flipx`` (binding-energy convention,
    default True) means positions are already positive-into-occupied-
    states, but the *conventional* photoemission plot direction (binding
    energy increasing to the *left*, E$_F$ at the right) still needs an
    explicit ``ax.invert_xaxis()`` on top of that sign flip -- matplotlib
    has no way to know this is a binding-energy axis on its own. Every
    ``Spectrum`` is expected to agree on ``metadata["flipx"]`` (they will,
    if all built by the same ``photoemission.py`` call with one ``flipx``
    setting, as ``compare_bulk_defect_pdos``/``three_regime_spectra`` do);
    a mix triggers a warning rather than silently picking one.
    """
    flags = {s.metadata.get("flipx", False) for s in spectra.values()}
    if len(flags) > 1:
        warnings.warn(
            "Plotting photoemission spectra with inconsistent "
            "metadata['flipx'] (some binding-energy, some not) on the "
            "same axes -- their x-axes are not on the same convention, "
            "so this overlay is not meaningful as drawn.",
            stacklevel=3,
        )
    flipped = True in flags
    xlabel = "Binding energy (eV)" if flipped else _XLABELS["photoemission"]
    return xlabel, flipped


@styled_plot(family="spectrum")
def plot_photoemission_comparison(
    spectra: dict[str, Spectrum],
    normalise: bool = True,
    bulk_label: str | None = None,
    gap_window: tuple[float, float] | None = None,
    xlim: tuple[float, float] | None = None,
    colormap=None,
    host_elements=None,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> Axes:
    """Overlay of valence-band photoemission spectra (e.g. bulk vs
    defect), e.g. ``photoemission.compare_bulk_defect_pdos``'s
    ``"bulk"``/``"defect"`` output -- the main defect-photoemission plot
    (see that function's docstring, which computes the ``gap_excess``
    this can optionally shade).

    Unlike ``plot_comparison``, this does **not** call ``Spectrum.
    broadened`` -- a Galore-processed spectrum from ``photoemission.py``
    is already a dense, broadened curve (see that module's docstring),
    not a stick spectrum; broadening it again would double-smear it.

    Parameters
    ----------
    spectra
        ``{label: Spectrum}``, e.g. ``{"CdTe bulk": bulk, "v_Cd_0":
        defect}`` from ``photoemission.compare_bulk_defect_pdos``.
    normalise
        Scale each spectrum to its own max intensity before plotting --
        photoionisation-cross-section-weighted PDOS has no natural
        common absolute scale between a bulk and a (different-sized, if
        charged/relaxed differently) defect supercell, so this defaults
        to ``True``, same reasoning as ``plot_xas_comparison``.
    bulk_label, colormap, host_elements
        Same bulk-vs-defect colour convention as ``plot_xas_comparison``/
        ``plot_comparison`` -- see there.
    gap_window
        If given, shades ``(e_min, e_max)`` (same convention as
        ``spectra``'s own positions) -- the visual counterpart of
        ``photoemission.compare_bulk_defect_pdos``'s ``gap_excess``
        quantification, mirroring ``plot_subgap_absorption``'s sub-gap
        shading.
    xlim
        Explicit ``(lo, hi)`` x-axis limits, in ascending physical order
        (the standard photoemission left-right *display* direction, if
        applicable, is still applied on top -- see ``_photoemission_
        xlabel_and_direction``). If not given, defaults to
        ``_DEFAULT_XLIM["photoemission"]`` (a few eV either side of
        E$_F$, not the full computed-data range -- see its comment for
        why a whole-cell PDOS's raw energy grid is usually far wider
        than the physically relevant window).
    """
    if not spectra:
        raise ValueError("No spectra given")

    if ax is None:
        _, ax = plt.subplots()

    defect_labels = [lbl for lbl in spectra if lbl != bulk_label]
    color_by_label = _defect_colors(defect_labels, colormap, host_elements)
    if bulk_label is not None and bulk_label in spectra:
        color_by_label[bulk_label] = BULK_COLOR

    xlabel, flipped = _photoemission_xlabel_and_direction(spectra)

    if gap_window is not None:
        ax.axvspan(
            gap_window[0], gap_window[1],
            color=MUTED_COLOR, alpha=0.10, lw=0, zorder=0, label="gap window",
        )

    for label, s in spectra.items():
        y = s.intensities / s.intensities.max() if normalise and s.intensities.max() > 0 else s.intensities
        ls = BULK_LINESTYLE if label == bulk_label else "-"
        ax.plot(s.positions, y, label=_label(label), color=color_by_label[label], ls=ls)

    ax.set_xlabel(xlabel)
    # xlim (explicit or the per-kind default) must be applied *before*
    # invert_xaxis(), which just reverses whatever the current limits
    # are -- reversing the order here.
    _apply_default_xlim(ax, "photoemission", xlim, spectra)
    if flipped:
        ax.invert_xaxis()
    ax.set_ylabel("Weighted PDOS (arb. units)" if normalise else "Weighted PDOS")
    _legend(ax)
    return ax


@styled_plot(family="spectrum")
def plot_photoemission_regimes(
    spectra: dict[str, Spectrum],
    xlim: tuple[float, float] | None = None,
    colormap=None,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> Axes:
    """UPS/XPS/HAXPES spectra overlaid, each normalised to its own max --
    e.g. ``photoemission.three_regime_spectra``'s output, computed "for
    free" from a single PDOS calculation (see that function's docstring).

    Normalisation here is **not** optional the way ``plot_photoemission_
    comparison``'s is: photoionisation cross-sections vary by orders of
    magnitude in absolute scale between a 40.8 eV and an 8 keV source, so
    an un-normalised overlay would just show one enormous curve and two
    flat lines -- the point of this view is comparing which orbitals
    dominate the *shape* of the spectrum under each source, not absolute
    intensity (which isn't even a meaningful comparison across different
    photon energies without photon-flux/detector-efficiency information
    this package has no way to model).

    Parameters
    ----------
    spectra
        ``{label: Spectrum}``, e.g. ``photoemission.three_regime_
        spectra``'s ``{"UPS": ..., "XPS": ..., "HAXPES": ...}``.
    xlim
        Same meaning/default as ``plot_photoemission_comparison``'s.
    colormap
        Forwarded to ``_doped_style.get_colormap``.
    """
    if not spectra:
        raise ValueError("No spectra given")

    if ax is None:
        _, ax = plt.subplots()

    cmap = get_colormap(colormap)
    n = len(spectra)
    colors = [cmap(i / max(n - 1, 1)) for i in range(n)]

    xlabel, flipped = _photoemission_xlabel_and_direction(spectra)

    for (label, s), color in zip(spectra.items(), colors):
        y = s.intensities / s.intensities.max() if s.intensities.max() > 0 else s.intensities
        ax.plot(s.positions, y, label=_label(label), color=color)

    ax.set_xlabel(xlabel)
    _apply_default_xlim(ax, "photoemission", xlim, spectra)
    if flipped:
        ax.invert_xaxis()
    ax.set_ylabel("Normalised weighted PDOS")
    _legend(ax)
    return ax


# ---------------------------------------------------------------------------
# Photoluminescence (1D configuration-coordinate model -- see
# photoluminescence.py's module docstring)
# ---------------------------------------------------------------------------


@styled_plot(family="spectrum")
def plot_configuration_coordinate_diagram(
    cc_result: dict,
    E_ZPL: float | None = None,
    npoints: int = 200,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> Axes:
    """The canonical configuration-coordinate diagram: two parabolas
    (ground/excited-state PES branches), the raw computed points each
    was fitted to, and :math:`\\Delta Q`/:math:`E_\\mathrm{ZPL}`/
    :math:`E_\\mathrm{rel}` annotated directly on the figure -- *the*
    reference figure of this whole technique (Alkauskas et al.,
    *Phys. Rev. B* 90, 075202 (2014), Fig. 1 and equivalent in essentially
    every configuration-coordinate paper since).

    Parameters
    ----------
    cc_result
        ``photoluminescence.parse_cc_calculation``'s return value
        (or anything shaped the same way: ``{"ground": {...}, "excited":
        {...}, "delta_Q_amu_sqrt_angstrom": ..., "E_ZPL_from_PES_eV":
        ...}``, each branch dict having ``Q``, ``energies_eV``, ``Q0``,
        ``E0``, ``effective_frequency_eV``, ``anharmonic``).
    E_ZPL
        Override for the zero-phonon-line energy (eV) used to vertically
        offset the excited-state parabola -- if ``None`` (default),
        ``cc_result["E_ZPL_from_PES_eV"]`` is used (see ``parse_cc_
        calculation``'s docstring for why that may not be the most
        accurate value available).
    npoints
        Number of points used to draw each smooth parabola
        (``photoluminescence.evaluate_harmonic_pes``).

    Returns
    -------
    The ``Axes`` used. Both branches are drawn in the shared bulk/defect
    colours (ground: ``_doped_style.BULK_COLOR``/``BULK_LINESTYLE``;
    excited: the first ``_doped_style.bulk_defect_colors`` colour) for
    visual consistency with every other bulk-vs-defect(-state) comparison
    in this package, even though "ground vs. excited state" isn't quite
    the same bulk/defect axis those other plots compare along.
    """
    from .photoluminescence import evaluate_harmonic_pes

    ground, excited = cc_result["ground"], cc_result["excited"]
    zpl = E_ZPL if E_ZPL is not None else cc_result["E_ZPL_from_PES_eV"]

    if ax is None:
        _, ax = plt.subplots()

    # Reference everything to the ground branch's own fitted minimum --
    # energies_eV/E0 in cc_result are raw absolute DFT total energies
    # (see parse_cc_calculation's docstring), not meaningful as an
    # absolute y-axis on their own.
    zero = ground["E0"]
    _, (excited_color,) = bulk_defect_colors(1)

    q_ground = np.linspace(ground["Q"].min(), ground["Q"].max(), npoints)
    q_excited = np.linspace(excited["Q"].min(), excited["Q"].max(), npoints)

    ax.plot(
        ground["Q"], ground["energies_eV"] - zero, "o", color=BULK_COLOR, ms=4, zorder=3,
        label="ground (computed)",
    )
    ax.plot(
        q_ground,
        evaluate_harmonic_pes(q_ground, ground["effective_frequency_eV"], ground["Q0"], ground["E0"]) - zero,
        color=BULK_COLOR, ls=BULK_LINESTYLE, zorder=2, label="ground (fit)",
    )
    ax.plot(
        excited["Q"], excited["energies_eV"] - zero, "o", color=excited_color, ms=4, zorder=3,
        label="excited (computed)",
    )
    ax.plot(
        q_excited,
        evaluate_harmonic_pes(q_excited, excited["effective_frequency_eV"], excited["Q0"], excited["E0"])
        - zero,
        color=excited_color, zorder=2, label="excited (fit)",
    )

    e_rel_ground = evaluate_harmonic_pes(
        np.array([excited["Q0"]]), ground["effective_frequency_eV"], ground["Q0"], ground["E0"]
    )[0] - ground["E0"]

    ax.annotate(
        "", xy=(excited["Q0"], zpl), xytext=(excited["Q0"], 0),
        arrowprops={"arrowstyle": "<->", "color": "0.4", "lw": 0.8},
    )
    ax.annotate(
        r"$E_\mathrm{ZPL}$" + f" = {zpl:.3f} eV", xy=(excited["Q0"], zpl / 2),
        xytext=(5, 0), textcoords="offset points", fontsize=get_legend_font_size(), color=MUTED_COLOR,
    )
    ax.annotate(
        "", xy=(ground["Q0"], zpl), xytext=(excited["Q0"], zpl),
        arrowprops={"arrowstyle": "-", "color": "0.4", "lw": 0.6, "ls": "dotted"},
    )
    ax.annotate(
        r"$\Delta Q$" + f" = {cc_result['delta_Q_amu_sqrt_angstrom']:.2f} amu"
        r"$^{1/2}$Å",
        xy=((ground["Q0"] + excited["Q0"]) / 2, zpl + 0.02 * (e_rel_ground or 1)),
        ha="center", fontsize=get_legend_font_size(), color=MUTED_COLOR,
    )
    ax.annotate(
        r"$E_\mathrm{rel}$" + f" = {e_rel_ground:.3f} eV", xy=(ground["Q0"], e_rel_ground / 2),
        xytext=(5, 0), textcoords="offset points", fontsize=get_legend_font_size(), color=BULK_COLOR,
    )

    ax.set_xlabel(r"$Q$ (amu$^{1/2}$Å)")
    ax.set_ylabel("Energy (eV)")
    _legend(ax)
    return ax


@styled_plot(family="spectrum")
def plot_pl_spectrum(
    spectrum: Spectrum,
    show_vibronic_lines: bool = True,
    normalise: bool = True,
    color=None,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> Axes:
    """Photoluminescence emission spectrum (``photoluminescence.
    pl_spectrum``'s output), with its vibronic (Franck-Condon)
    progression optionally marked as stick-style ticks under the curve.

    ``spectrum`` is already a dense, broadened curve
    (``is_stick=False``), plotted directly, never through
    ``Spectrum.broadened()`` (see that method's docstring for why doing
    so to an already-continuous spectrum is a real bug class, not a
    hypothetical one).

    Parameters
    ----------
    spectrum
        A ``Spectrum`` from ``photoluminescence.pl_spectrum`` --
        ``metadata["vibronic_lines_eV"]``/``metadata["vibronic_weights"]``
        (populated by that function) drive the vibronic-line markers,
        so a hand-built ``Spectrum`` without them will just skip the
        markers, not error.
    show_vibronic_lines
        Draw a vertical tick at each vibronic line's energy (weighted by
        its population, module docstring part 2), with the 0-phonon
        (zero-phonon line, ZPL) line picked out. Skipped automatically
        if ``metadata["vibronic_lines_eV"]`` is absent.
    normalise
        Scale to the curve's own max intensity -- PL intensity here is
        not on an absolute/calibrated scale in the first place (see
        ``pl_spectrum``'s docstring), so this is on by default.
    color
        A single colour for the curve/markers (default: the shared
        "defect" colour from ``_doped_style.bulk_defect_colors`` -- this
        plot has no bulk/defect split of its own, one spectrum at a
        time; overlay two calls on the same ``ax=`` to compare).
    """
    if ax is None:
        _, ax = plt.subplots()

    if color is None:
        _, (color,) = bulk_defect_colors(1)

    y = spectrum.intensities / spectrum.intensities.max() if normalise and spectrum.intensities.max() > 0 else spectrum.intensities
    ax.plot(spectrum.positions, y, color=color, zorder=3)

    lines = spectrum.metadata.get("vibronic_lines_eV")
    weights = spectrum.metadata.get("vibronic_weights")
    if show_vibronic_lines and lines is not None and weights is not None:
        weights = np.asarray(weights)
        norm = weights.max() if weights.max() > 0 else 1.0
        for line_energy, weight in zip(lines, weights):
            if weight <= 0 or not (spectrum.positions.min() <= line_energy <= spectrum.positions.max()):
                continue
            ax.vlines(line_energy, 0, 0.9 * (weight / norm), color=color, alpha=0.3, lw=0.8, zorder=1)

    ax.set_xlabel(_XLABELS.get("pl", "Photon energy (eV)"))
    ax.set_ylabel("PL intensity (arb. units)" if normalise else "PL intensity")
    return ax


@styled_plot(family="spectrum")
def plot_exafs_k(
    spectra: dict[str, Spectrum],
    k_weight: int = 2,
    k_range: tuple[float, float] | None = None,
    xlim: tuple[float, float] | None = None,
    bulk_label: str | None = None,
    colormap=None,
    host_elements=None,
    show_window: bool = False,
    window: str = "hanning",
    dk: float = 1.0,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> Axes:
    r"""k-weighted EXAFS: :math:`k^n \chi(k)` against :math:`k`.

    The working view for EXAFS -- the one where you judge data quality,
    pick the transform range, and see directly whether two structures
    differ in their oscillation frequency (i.e. in a bond length).

    ``k_weight`` (default 2) multiplies each spectrum by :math:`k^n`
    before plotting. This is presentation, not manipulation: the EXAFS
    amplitude falls steeply with k, so without weighting the high-k half
    of the range is invisible next to the first few inverse angstroms.
    The weight used is written into the y-axis label, so a figure always
    says which one it is.

    Parameters
    ----------
    spectra
        ``{label: Spectrum}`` of chi(k) (``kind="exafs"``,
        ``units="A^-1"``), e.g. ``xas.parse_xas_calculation``'s
        ``"total"`` for a FEFF EXAFS run.
    k_weight
        The :math:`n` in :math:`k^n \chi(k)`.
    k_range, window, dk
        The transform range, drawn as a shaded band when
        ``show_window=True`` -- so a k-space figure can show the window
        the companion R-space figure was made with, rather than leaving
        the reader to guess.
    show_window
        Draw that band. ``False`` by default: it is context for a paired
        figure, not something every k-space plot needs.
    xlim, bulk_label, colormap, host_elements, ax, style_file, filename
        As ``plot_comparison``.
    """
    if not spectra:
        raise ValueError("No spectra given")
    for label, spectrum in spectra.items():
        if spectrum.kind != "exafs":
            raise ValueError(
                f"plot_exafs_k expects chi(k) spectra (kind='exafs'), but "
                f"{label!r} has kind={spectrum.kind!r}"
            )
        if spectrum.units == "A":
            raise ValueError(
                f"{label!r} is already in R space (units='A') -- use "
                "plot_exafs_r for that, or pass the chi(k) spectrum here"
            )

    if ax is None:
        _, ax = plt.subplots()

    defect_labels = [lbl for lbl in spectra if lbl != bulk_label]
    color_by_label = _defect_colors(defect_labels, colormap, host_elements)
    if bulk_label is not None and bulk_label in spectra:
        color_by_label[bulk_label] = BULK_COLOR

    if show_window and k_range is not None:
        from .exafs import k_window

        # The window itself, scaled to the axes rather than the data: it
        # marks *which k range was transformed*, and giving it a y scale
        # of its own would invite reading it as another spectrum.
        k_dense = np.linspace(min(k_range) - 2 * dk, max(k_range) + 2 * dk, 400)
        ax.fill_between(
            k_dense, 0, k_window(k_dense, k_range, window, dk),
            transform=ax.get_xaxis_transform(),
            color=MUTED_COLOR, alpha=0.10, lw=0, zorder=0,
            label=f"{window} window",
        )

    for label, spectrum in spectra.items():
        k = np.asarray(spectrum.positions, dtype=float)
        y = np.asarray(spectrum.intensities, dtype=float) * k ** int(k_weight)
        ls = BULK_LINESTYLE if label == bulk_label else "-"
        ax.plot(k, y, label=_label(label), color=color_by_label[label], ls=ls, zorder=3)

    ax.set_xlabel(_XLABELS["exafs"])
    weight = "" if int(k_weight) == 0 else rf"$k^{{{int(k_weight)}}}$"
    ax.set_ylabel(rf"{weight}$\chi(k)$ ($\mathrm{{\AA}}^{{-{int(k_weight)}}}$)"
                  if int(k_weight) else r"$\chi(k)$")
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.axhline(0.0, color=MUTED_COLOR, lw=0.8, zorder=1)
    _legend(ax, n_entries=len(spectra))
    return ax


@styled_plot(family="spectrum")
def plot_exafs_r(
    spectra: dict[str, Spectrum],
    k_weight: int = 2,
    k_range: tuple[float, float] = (3.0, 15.0),
    window: str = "hanning",
    dk: float = 1.0,
    shells: Sequence[dict] | None = None,
    xlim: tuple[float, float] | None = (0.0, 6.0),
    bulk_label: str | None = None,
    colormap=None,
    host_elements=None,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> Axes:
    r"""EXAFS in R space: :math:`|\chi(R)|` against :math:`R`.

    The actual EXAFS deliverable -- each coordination shell appears as its
    own peak, so this is the view in which a first-neighbour contribution
    present in a defect and absent in the bulk is *visible* rather than
    inferred.

    Accepts either chi(k) spectra (``units="A^-1"``), which are
    transformed here with the given ``k_weight``/``k_range``/``window``/
    ``dk`` via ``exafs.fourier_transform``, or spectra already in R space
    (``units="A"``), which are plotted as they are. Mixing the two in one
    call raises rather than silently transforming half of them.

    **Peaks are not bond lengths.** They sit ~0.2-0.5 A below the true
    distances because the scattering phase shift is not corrected --
    see ``exafs.fourier_transform``. ``shells`` therefore annotates
    *crystallographic* distances, and the figure says so.

    Parameters
    ----------
    spectra
        ``{label: Spectrum}``, all in the same space.
    k_weight, k_range, window, dk
        Transform parameters, forwarded to ``exafs.fourier_transform``
        for any chi(k) input. Ignored for input already in R space (the
        parameters that produced it are in its own metadata).
    shells
        Optional ``[{"distance", "species", "count"}, ...]`` from
        ``geometry.neighbour_shells`` -- drawn as restrained dashed
        verticals labelled with species and coordination number, for
        assigning peaks. The phase-shift offset above is annotated
        alongside them so the two are never read as coincident.
    xlim
        Default ``(0, 6)`` A: below ~1 A |chi(R)| is dominated by the
        background-removal residual rather than by any shell, and beyond
        ~6 A single peaks stop being assignable. Pass ``None`` for the
        full transform range.
    bulk_label, colormap, host_elements, ax, style_file, filename
        As ``plot_comparison``.
    """
    if not spectra:
        raise ValueError("No spectra given")

    from .exafs import fourier_transform

    unit_set = {s.units for s in spectra.values()}
    if len(unit_set) > 1:
        raise ValueError(
            f"All spectra must be in the same space, got units {sorted(unit_set)} "
            "-- transform them all to R first, or pass them all as chi(k)"
        )
    for label, spectrum in spectra.items():
        if spectrum.kind != "exafs":
            raise ValueError(
                f"plot_exafs_r expects EXAFS spectra (kind='exafs'), but "
                f"{label!r} has kind={spectrum.kind!r}"
            )

    in_r_space = unit_set == {"A"}
    r_spectra = (
        spectra
        if in_r_space
        else {
            label: fourier_transform(
                spectrum, k_weight=k_weight, k_range=k_range, window=window, dk=dk
            )
            for label, spectrum in spectra.items()
        }
    )

    if ax is None:
        _, ax = plt.subplots()

    defect_labels = [lbl for lbl in r_spectra if lbl != bulk_label]
    color_by_label = _defect_colors(defect_labels, colormap, host_elements)
    if bulk_label is not None and bulk_label in r_spectra:
        color_by_label[bulk_label] = BULK_COLOR

    for label, spectrum in r_spectra.items():
        ls = BULK_LINESTYLE if label == bulk_label else "-"
        ax.plot(
            spectrum.positions, spectrum.intensities,
            label=_label(label), color=color_by_label[label], ls=ls, zorder=3,
        )

    if shells:
        # Labels alternate between two heights near the axis: shells only
        # ~0.02 A apart (two species at nearly the same distance is
        # common, and is exactly the case worth marking) would otherwise
        # overprint each other into an unreadable blob.
        for i, shell in enumerate(sorted(shells, key=lambda s: s["distance"])):
            ax.axvline(shell["distance"], color=MUTED_COLOR, lw=0.8, ls="--", zorder=1)
            ax.annotate(
                f"{shell['count']}x{shell['species']}",
                xy=(shell["distance"], 0.04 + 0.14 * (i % 2)),
                xycoords=ax.get_xaxis_transform(),
                xytext=(2, 0), textcoords="offset points",
                fontsize=get_legend_font_size() * 0.85, color=MUTED_COLOR,
                va="bottom", ha="left", rotation=90,
            )
        ax.annotate(
            "dashed: crystallographic distances\n"
            r"(peaks sit $\sim$0.2–0.5 $\mathrm{\AA}$ lower: phase shift not corrected)",
            xy=(0.5, 1.01), xycoords="axes fraction",
            fontsize=get_legend_font_size() * 0.8, color=MUTED_COLOR,
            va="bottom", ha="center",
        )

    example = next(iter(r_spectra.values()))
    used_weight = int(example.metadata.get("k_weight", k_weight))
    ax.set_xlabel(r"$R$ ($\mathrm{\AA}$)")
    ax.set_ylabel(
        rf"$|\chi(R)|$ ($\mathrm{{\AA}}^{{-{used_weight + 1}}}$)"
        if used_weight
        else r"$|\chi(R)|$ ($\mathrm{\AA}^{-1}$)"
    )
    if xlim is not None:
        ax.set_xlim(*xlim)
    _legend(ax, n_entries=len(r_spectra))
    return ax


# ---------------------------------------------------------------------------
# Transient absorption (tas.transient_absorption)
# ---------------------------------------------------------------------------

# One colour per channel, so a channel is the same colour in every TAS
# figure. The total takes the first series colour, as the calculated curve
# does everywhere else.
_TAS_CHANNEL_STYLE = {
    "bleach": ("bleach", PALETTE["vermilion"]),
    "stimulated_emission": ("stimulated emission", PALETTE["orange"]),
    "hole_absorption": ("hole absorption", PALETTE["green"]),
    "electron_absorption": ("electron absorption", PALETTE["purple"]),
}

# hc in eV nm: optical.py's _HC_EV_CM (eV cm) times 1e7. Written out, not
# imported: importing optical.py here would pull its pymatgen imports into
# every `import doped_spectra`. tests/test_tas.py pins the two equal.
_HC_EV_NM = 1.239841984e3


@styled_plot(family="spectrum")
def plot_tas(
    spectrum: Spectrum,
    components: bool | None = None,
    band_pairs: int = 0,
    xaxis: str = "energy",
    xlim: tuple[float, float] | None = None,
    label: str | None = None,
    show_gap: bool = True,
    defect_parts: bool = True,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> Axes:
    r"""A transient absorption spectrum: :math:`\Delta\alpha` against photon
    energy or wavelength, with the channels it is made of underneath.

    Parameters
    ----------
    spectrum
        ``tas.transient_absorption``'s or ``tas.defect_transient_absorption``'s
        ``Spectrum`` (``kind="tas"``). For a defect TAS the channels and band
        pairs are the host term's.
    components
        Draw the four channels (bleach, stimulated emission, hole and
        electron absorption) as thin lines under the total. They sum to
        it exactly (``tas.py``'s module docstring, part 3). A channel that
        never reaches 1% of the total's largest :math:`|\Delta\alpha|` is
        left out, rather than drawn as a flat line along zero. Default:
        drawn, unless ``band_pairs`` asks for the other decomposition. Two
        decompositions of the same curve on one axes is one too many.
    band_pairs
        Draw the ``band_pairs`` largest band-to-band contributions
        (dotted): PyTASER's decomposition. Default 0, none. Their colours
        never repeat a channel's, even when both are drawn. Pairs with
        identical curves (degenerate bands) are drawn as one line, their
        sum, labelled e.g. "VB-2 + VB-1 + VB -> CB".
    xaxis
        ``"energy"`` (eV, default) or ``"wavelength"`` (nm, PyTASER's
        default and what most TAS measurements report). On the wavelength
        axis, points below twice the Gaussian width are dropped: they map
        towards infinite wavelength, and the model does not describe them
        anyway (``tas.py`` part 5).
    xlim
        In the units of ``xaxis``.
    label
        Legend label for the total (default ":math:`\Delta\alpha`").
    show_gap
        Mark the band gap the spectrum was computed with, after any
        scissor.
    defect_parts
        For a defect TAS, draw each charge state's part (dashed), e.g.
        "defect, q = +1": the dark state's absorption bleached, the new
        state's added. With the host channels they sum to the total. Parts
        under 1% of the total's largest magnitude are left out, as channels
        are.
    ax, style_file, filename
        As every other plot here.
    """
    if spectrum.kind != "tas":
        raise ValueError(f"plot_tas expects a kind='tas' spectrum, got kind={spectrum.kind!r}")
    if xaxis not in ("energy", "wavelength"):
        raise ValueError(f"xaxis must be 'energy' or 'wavelength', got {xaxis!r}")
    if ax is None:
        _, ax = plt.subplots()

    md = spectrum.metadata or {}
    energies = np.asarray(spectrum.positions, dtype=float)
    shown = np.ones(energies.shape, dtype=bool)
    if xaxis == "wavelength":
        shown = energies > max(2.0 * float(md.get("sigma_eV", 0.0)), 0.0)

    def _x(e):
        e = np.asarray(e, dtype=float)
        return _HC_EV_NM / e if xaxis == "wavelength" else e

    total = np.asarray(spectrum.intensities, dtype=float)
    scale = float(np.max(np.abs(total[shown]))) if shown.any() else 0.0
    ax.axhline(0.0, color=MUTED_COLOR, lw=0.8, zorder=1)
    if components is None:
        components = not band_pairs

    used = set()
    if components:
        for key, values in (md.get("components_cm-1") or {}).items():
            values = np.asarray(values, dtype=float)
            if scale == 0.0 or np.max(np.abs(values[shown])) < 0.01 * scale:
                continue
            name, color = _TAS_CHANNEL_STYLE.get(key, (key, MUTED_COLOR))
            used.add(color)
            ax.plot(_x(energies[shown]), values[shown], color=color, lw=1.0, zorder=2, label=name)

    if defect_parts:
        # A defect TAS's charge states (tas.py part 6), in series colours no
        # channel has taken.
        free = [c for c in spectra_palette()[1:] if c not in used] + [BULK_COLOR, MUTED_COLOR]
        drawn = 0
        for key, values in (md.get("defect_components_cm-1") or {}).items():
            values = np.asarray(values, dtype=float)
            if scale == 0.0 or np.max(np.abs(values[shown])) < 0.01 * scale:
                continue
            color = free[drawn % len(free)]
            used.add(color)
            drawn += 1
            ax.plot(_x(energies[shown]), values[shown], color=color, lw=1.0, ls="--", zorder=2,
                    label=f"defect, {key}")

    if band_pairs:
        # Series colours after the total's, minus any a channel took, so a
        # pair is never mistaken for a channel; charcoal and grey after that.
        free = [c for c in spectra_palette()[1:] if c not in used] + [BULK_COLOR, MUTED_COLOR]
        # Pairs with the same curve are degenerate partners, e.g. the three
        # top valence bands at Gamma on a coarse mesh. They are drawn once,
        # as their sum: for degenerate bands only the sum means anything
        # (tas.py part 3), and three legend colours over one visible line
        # reads as two missing curves. "Same" is 1e-5 of the plot's scale:
        # on the CdTe fixture, degenerate pairs agree to 4e-7 (the WAVEDER
        # is single precision), and the next pair differs by 0.3.
        groups: list[tuple[np.ndarray, list[tuple[int, str, str]], np.ndarray]] = []
        for pair in (md.get("band_pairs") or [])[: int(band_pairs)]:
            values = np.asarray(pair["delta_alpha_cm-1"], dtype=float)
            initial, _, final = pair["label"].partition("->")
            member = (int(pair["bands"][0]), initial, final)
            for curve, members, summed in groups:
                if np.max(np.abs(curve - values)) <= 1e-5 * max(scale, 1e-300):
                    members.append(member)
                    summed += values
                    break
            else:
                groups.append((values, [member], values.copy()))
        for n, (_, members, summed) in enumerate(groups):
            members.sort()  # deepest band first: "VB-2 + VB-1 + VB"
            finals = {final for _, _, final in members}
            if len(finals) == 1:
                name = " + ".join(initial for _, initial, _ in members) + " -> " + finals.pop()
            else:
                name = " + ".join(f"{i}->{f}" for _, i, f in members)
            ax.plot(_x(energies[shown]), summed[shown], color=free[n % len(free)], lw=1.0,
                    ls=(":", "-.", "--")[(n // len(free)) % 3], zorder=2,
                    label=name.replace("->", r"$\rightarrow$"))

    ax.plot(_x(energies[shown]), total[shown], color=spectra_palette(1)[0], lw=1.8, zorder=3,
            label=label or r"$\Delta\alpha$")

    gap = md.get("band_gap_eV")
    if show_gap and gap:
        ax.axvline(float(_x(gap)), color=MUTED_COLOR, lw=1.0, ls="--", zorder=1)

    ax.set_xlabel("Wavelength (nm)" if xaxis == "wavelength" else _XLABELS["tas"])
    ax.set_ylabel(r"$\Delta\alpha$ (cm$^{-1}$)")
    if xlim is not None:
        ax.set_xlim(*xlim)
    _legend(ax)
    return ax


# ---------------------------------------------------------------------------
# Transient absorption across pump-probe delays
# ---------------------------------------------------------------------------


def _tas_map_delays(tas_map) -> np.ndarray:
    """The delays a log axis can show: all but a t = 0."""
    return np.asarray(tas_map.delays_s, dtype=float) > 0


@styled_plot(family="spectrum")
def plot_tas_map(
    tas_map,
    xaxis: str = "energy",
    xlim: tuple[float, float] | None = None,
    colormap: str = "RdBu_r",
    show_gap: bool = True,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> Axes:
    r"""A TAS map: :math:`\Delta\alpha` against photon energy (or
    wavelength) and pump-probe delay, from ``tas.transient_absorption_kinetics``.

    The delay axis is logarithmic, so a delay of 0 is left out. The colour
    scale is symmetric about zero: with the default ``"RdBu_r"``, bleach
    and stimulated emission are blue and photoinduced absorption red.
    """
    if xaxis not in ("energy", "wavelength"):
        raise ValueError(f"xaxis must be 'energy' or 'wavelength', got {xaxis!r}")
    if ax is None:
        _, ax = plt.subplots()
    shown = _tas_map_delays(tas_map)
    if not shown.any():
        raise ValueError("A TAS map needs at least one delay after t = 0 to draw on a log axis")
    energies = np.asarray(tas_map.energies_eV, dtype=float)
    keep = np.ones(energies.shape, dtype=bool)
    if xaxis == "wavelength":
        keep = energies > max(2.0 * float(tas_map.metadata.get("sigma_eV", 0.0)), 0.0)
    x = _HC_EV_NM / energies[keep] if xaxis == "wavelength" else energies[keep]
    values = np.asarray(tas_map.delta_alpha_cm1, dtype=float)[shown][:, keep]
    limit = float(np.max(np.abs(values))) or 1.0
    # A registered name directly: doped's get_colormap only takes listed
    # (discrete) maps, and a diverging map here wants to stay continuous.
    cmap = plt.get_cmap(colormap) if colormap in plt.colormaps() else get_colormap(colormap)
    mesh = ax.pcolormesh(x, np.asarray(tas_map.delays_s)[shown], values, shading="nearest",
                         cmap=cmap, vmin=-limit, vmax=limit)
    cbar = plt.colorbar(mesh, ax=ax)
    cbar.set_label(r"$\Delta\alpha$ (cm$^{-1}$)")
    gap = tas_map.metadata.get("band_gap_eV")
    if show_gap and gap:
        ax.axvline(_HC_EV_NM / gap if xaxis == "wavelength" else gap, color=MUTED_COLOR, lw=1.0, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("Wavelength (nm)" if xaxis == "wavelength" else _XLABELS["tas"])
    ax.set_ylabel("Pump-probe delay (s)")
    if xlim is not None:
        ax.set_xlim(*xlim)
    return ax


@styled_plot(family="spectrum")
def plot_tas_kinetics(
    tas_map,
    energies: Sequence[float],
    normalise: bool = False,
    colormap: str | None = None,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> Axes:
    r"""Kinetic traces: :math:`\Delta\alpha` against delay at each of
    ``energies`` (eV), each at the map's nearest grid energy. With
    ``normalise``, each trace is divided by its largest magnitude, so
    decays of different size can be compared."""
    if not len(energies):
        raise ValueError("Give at least one probe energy")
    if ax is None:
        _, ax = plt.subplots()
    shown = _tas_map_delays(tas_map)
    delays = np.asarray(tas_map.delays_s, dtype=float)[shown]
    _, colors = bulk_defect_colors(len(energies), colormap)
    ax.axhline(0.0, color=MUTED_COLOR, lw=0.8, zorder=1)
    grid = np.asarray(tas_map.energies_eV, dtype=float)
    for energy, color in zip(energies, colors):
        trace = tas_map.trace(energy)[shown]
        if normalise:
            trace = trace / (float(np.max(np.abs(trace))) or 1.0)
        nearest = grid[int(np.argmin(np.abs(grid - energy)))]
        ax.plot(delays, trace, color=color, lw=1.5, zorder=3, label=f"{nearest:.2f} eV")
    ax.set_xscale("log")
    ax.set_xlabel("Pump-probe delay (s)")
    ax.set_ylabel(r"$\Delta\alpha$ (normalised)" if normalise else r"$\Delta\alpha$ (cm$^{-1}$)")
    _legend(ax, n_entries=len(energies))
    return ax


@styled_plot(family="spectrum")
def plot_sample_spectrum(
    result,
    xlim: tuple[float, float] | None = None,
    colormap=None,
    host_elements=None,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> Axes:
    """A spectrum at real defect concentrations (``sample.SampleSpectrum``):
    above, the sample against the bulk at their absolute size; below, each
    defect and charge state's contribution, which at real concentrations
    is too small to see on the first scale. Nothing is normalised.

    Parameters
    ----------
    result
        ``sample.sample_spectrum`` or ``sample.sample_from_file``.
    xlim, colormap, host_elements, ax, style_file, filename
        As ``plot_comparison``; with ``ax`` given, only the upper panel is
        drawn, on it. Each contribution is coloured by its defect's kind
        as the sample recorded it (``checks["defects"][name]["kind"]``),
        else inferred from the name with ``host_elements``; the legend
        lists intrinsic, then extrinsic, then unknown. The bulk is dashed.
    """
    bulk, sample = result.bulk, result.sample
    units = (bulk.metadata or {}).get("intensity_units")
    if units:
        for plain, tex in (("^-1", "$^{-1}$"), ("^-3", "$^{-3}$"), ("^3", "$^{3}$"), ("^2", "$^{2}$")):
            units = units.replace(plain, tex)
    ylabel = "Intensity" + (f" ({units})" if units else "")
    if ax is None:
        figure, (ax, below) = plt.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": (2, 1)})
    else:
        below = None
    # Bulk dashed and muted, the sample in charcoal ink: neither takes a
    # kind colour, which the panel below keeps for the defects.
    ax.plot(bulk.positions, bulk.intensities, color=MUTED_COLOR, lw=1.2, ls=BULK_LINESTYLE, zorder=2, label="bulk")
    ax.plot(sample.positions, sample.intensities, color=BULK_COLOR, lw=1.5, zorder=3, label="sample")
    ax.set_ylabel(ylabel)
    _legend(ax, n_entries=2)
    if below is not None:
        below.axhline(0.0, color=MUTED_COLOR, lw=0.8, zorder=1)
        defects = (result.checks or {}).get("defects", {})

        def kind_of(label):
            name = str(label).split(", q = ")[0]
            given = (defects.get(name) or {}).get("kind")
            return given if given is not None else _infer_kind(name, host_elements)

        # Intrinsic first, then extrinsic, then unknown, in the order given
        # within each: the legend groups by kind.
        labels = sorted(result.contributions, key=lambda lbl: KIND_ORDER.index(kind_of(lbl)))
        colors = _defect_colors(labels, colormap, kinds=[kind_of(lbl) for lbl in labels])
        for label in labels:
            part = result.contributions[label]
            below.plot(part.positions, part.intensities, color=colors[label], lw=1.2, zorder=3,
                       label=_label(label))
        below.set_ylabel("Defects" + (f" ({units})" if units else ""))
        below.set_xlabel(_XLABELS[sample.kind])
        _legend(below, n_entries=len(result.contributions))
    else:
        ax.set_xlabel(_XLABELS[sample.kind])
    if xlim is not None:
        ax.set_xlim(*xlim)
    return ax


@styled_plot(family="spectrum")
def plot_sample_scan(
    points,
    parameter: str,
    colormap=None,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
    labels: Sequence[str] | None = None,
) -> Axes:
    """The defect signal against a condition (``sample.scan``): for each
    point, the largest change the defects make anywhere in the spectrum,
    relative to the bulk's largest value, on a log scale. Chemical-
    potential limits are categories, in the order given. A refused point
    (``sample.RefusedPoint``, a concentration above a supercell's own) has
    no signal: it is marked at the bottom of the axis, not left out.

    Parameters
    ----------
    points
        ``[(value, SampleSpectrum or RefusedPoint), ...]`` from ``sample.scan``.
    parameter
        ``annealing_temperature``, ``chempot_limit``, ``dark_fermi_level``
        or ``concentration_scale``.
    labels
        One tick label per point (``x = 0.05``), in place of the values.
    """
    from .sample import RefusedPoint

    names = _SCAN_NAMES
    if not points:
        raise ValueError("No scan points given")
    if labels is not None and len(labels) != len(points):
        raise ValueError(f"{len(labels)} labels for {len(points)} scan points")
    drawn = [i for i, (_, r) in enumerate(points) if not isinstance(r, RefusedPoint)]
    if not drawn:
        raise ValueError("Every scan point was refused (above a supercell's own concentration): nothing to draw")
    if ax is None:
        _, ax = plt.subplots()
    categorical = parameter == "chempot_limit"
    x = np.arange(len(points)) if categorical else np.array([float(v) for v, _ in points])
    signal = [float(np.abs(points[i][1].defect_signal).max() / max(np.abs(points[i][1].bulk.intensities).max(), 1e-300))
              for i in drawn]
    _, colors = bulk_defect_colors(1, colormap)
    ax.plot(x[drawn], signal, marker="o", color=colors[0], lw=1.5, zorder=3)
    ax.set_yscale("log")
    refused = [i for i in range(len(points)) if i not in drawn]
    if refused:
        ax.scatter(x[refused], np.full(len(refused), 0.04), transform=ax.get_xaxis_transform(), marker="x",
                   color=colors[0], clip_on=False, zorder=3, label="refused: above a supercell's own concentration")
        ax.legend()
    if labels is not None:
        ax.set_xticks(x, [str(label) for label in labels])
    elif categorical:
        ax.set_xticks(x, [str(v) for v, _ in points])
    ax.set_xlabel(names.get(parameter, parameter))
    ax.set_ylabel("Defect signal / bulk maximum")
    return ax


@styled_plot(family="spectrum")
def plot_sample_series(
    points,
    parameter: str,
    excess: bool = True,
    xlim: tuple[float, float] | None = None,
    colormap="viridis",
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
    labels: Sequence[str] | None = None,
) -> Axes:
    """The sample spectrum at each point of a scan (``sample.scan``), with
    the bulk dashed: the spectra ``plot_sample_spectrum`` draws one at a
    time, overlaid. The colour runs along the parameter on a sequential
    colormap, read off the colourbar (ticks at the values, or ``labels``);
    the lines are drawn in the parameter's order, whatever the scan's.
    Chemical-potential limits are categories, coloured in the order given.

    A refused point (``sample.RefusedPoint``) has no spectrum: it is not
    drawn, and is named in a note under the figure.

    Parameters
    ----------
    points
        ``[(value, SampleSpectrum or RefusedPoint), ...]`` from ``sample.scan``.
    parameter
        The scanned condition, as ``plot_sample_scan``.
    excess
        A second panel below with the excess, sample minus bulk, at each
        point. Ignored when ``ax`` is given (only the upper panel is drawn).
    labels
        One label per point (``x = 0.05``), for the colourbar's ticks and
        the note.
    xlim, colormap, ax, style_file, filename
        As ``plot_sample_spectrum``; ``colormap`` is a sequential
        matplotlib colormap, by name or object.
    """
    import matplotlib as mpl

    from .sample import RefusedPoint

    if not points:
        raise ValueError("No scan points given")
    if labels is not None and len(labels) != len(points):
        raise ValueError(f"{len(labels)} labels for {len(points)} scan points")
    names = [str(labels[i]) if labels is not None else str(v) for i, (v, _) in enumerate(points)]
    categorical = parameter == "chempot_limit"

    def key(i: int) -> float:
        return float(i) if categorical else float(points[i][0])

    drawn = sorted((i for i, (_, r) in enumerate(points) if not isinstance(r, RefusedPoint)), key=key)
    refused = [i for i, (_, r) in enumerate(points) if isinstance(r, RefusedPoint)]
    if not drawn:
        raise ValueError("Every scan point was refused (above a supercell's own concentration): nothing to draw")

    if ax is None:
        if excess:
            figure, (ax, below) = plt.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": (2, 1)})
        else:
            figure, ax = plt.subplots()
            below = None
    else:
        figure, below = ax.figure, None
    cmap = plt.get_cmap(colormap) if colormap is None or isinstance(colormap, str) else colormap
    keys = np.array([key(i) for i in drawn])
    low, high = float(keys.min()), float(keys.max())
    norm = mpl.colors.Normalize(vmin=low, vmax=high if high > low else low + 1.0)
    # 0.1-0.9 of the map: its ends (viridis' pale yellow) vanish on a white background.
    position = {i: 0.1 + 0.8 * float(norm(key(i))) for i in drawn}

    first = points[drawn[0]][1]
    bulk = first.bulk
    units = (bulk.metadata or {}).get("intensity_units")
    if units:
        for plain, tex in (("^-1", "$^{-1}$"), ("^-3", "$^{-3}$"), ("^3", "$^{3}$"), ("^2", "$^{2}$")):
            units = units.replace(plain, tex)
    bulk_line, = ax.plot(bulk.positions, bulk.intensities, color=MUTED_COLOR, lw=1.2, ls="--", zorder=4,
                         label="bulk")
    for i in drawn:
        spectrum = points[i][1].sample
        ax.plot(spectrum.positions, spectrum.intensities, color=cmap(position[i]), lw=1.3, zorder=3, label=names[i])
    ax.set_ylabel("Intensity" + (f" ({units})" if units else ""))
    if below is not None:
        below.axhline(0.0, color=MUTED_COLOR, lw=0.8, zorder=1)
        for i in drawn:
            result = points[i][1]
            below.plot(result.sample.positions, result.defect_signal, color=cmap(position[i]), lw=1.2, zorder=3,
                       label=names[i])
        below.set_ylabel("Sample $-$ bulk" + (f" ({units})" if units else ""))
        below.set_xlabel(_XLABELS[first.sample.kind])
    else:
        ax.set_xlabel(_XLABELS[first.sample.kind])
    if xlim is not None:
        ax.set_xlim(*xlim)

    mappable = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin=0.0, vmax=1.0), cmap=cmap)
    bar = figure.colorbar(mappable, ax=[a for a in (ax, below) if a is not None], pad=0.02)
    bar.set_ticks([position[i] for i in drawn], labels=[names[i] for i in drawn])
    bar.set_label(_SCAN_NAMES.get(parameter, parameter))
    ax.legend(handles=[bulk_line])
    if refused:
        note = ("Not drawn, above a supercell's own concentration: "
                + "; ".join(f"{names[i]} ({points[i][1].defect})" for i in refused))
        figure.text(0.01, 0.0, note, ha="left", va="top", fontsize="x-small", gid="refused-note")
    return ax


#: Axis names of the scan conditions.
_SCAN_NAMES = {"annealing_temperature": "Annealing temperature (K)", "chempot_limit": "Chemical-potential limit",
               "dark_fermi_level": "Fermi level (eV above the VBM)",
               "concentration_scale": "Concentration scale (times the file's totals)"}


# ---------------------------------------------------------------------------
# A computed spectrum over a measured one (measured.agreement)
# ---------------------------------------------------------------------------

#: The x unit each kind's _XLABELS entry names (measured.X_UNITS spelling);
#: an axis in another unit gets a plain label with its own.
_XLABEL_UNITS = {"ir": "cm-1", "raman": "cm-1", "nmr": "ppm", "xas": "eV", "xps": "eV", "optical": "eV",
                 "photoemission": "eV", "pl": "eV", "exafs": "A^-1", "tas": "eV", "xrd": "deg", "huang_rhys": "meV",
                 "mossbauer": "mm/s", "efg": "MHz"}
assert set(_XLABEL_UNITS) == set(get_args(SpectrumKind)), "every SpectrumKind needs its label's unit here"
#: Drawn with x decreasing to the right, as they are measured and published:
#: chemical shift (as plot_comparison draws NMR) and binding energy.
_REVERSED_X = {"nmr", "xps"}
_NORMALISED_YLABELS = {"none": "Intensity (as given)", "max": "Intensity (largest = 1)",
                       "area": "Intensity (area = 1)", "edge_step": "Intensity (edge step = 1)",
                       "host_peak": "Intensity (host peak = 1)"}


def _overlay_metrics_line(label: str, metrics) -> str:
    """One line of the overlay's metrics (``measured.Metrics``)."""
    if metrics.points < 3:
        return f"{label}: no overlap ({metrics.points} measured points covered)"

    def number(value) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    found = len(metrics.matched) + len(metrics.unmatched_measured)
    return (f"{label}: r = {number(metrics.pearson_r)}, nRMS = {number(metrics.nrms)}, "
            f"max dev. = {number(metrics.max_deviation)}, peaks {len(metrics.matched)}/{found}")


def _computed_color(computed) -> str:
    """The computed curve's colour: its defects' kind colour when they are
    all of one kind (a dopant line or edge is extrinsic), else the first
    series colour. The experiment keeps the ink."""
    from ._spectra_style import kind_color
    from .sample import SampleSpectrum

    spectrum = computed.sample if isinstance(computed, SampleSpectrum) else computed
    md = spectrum.metadata or {}
    if md.get("dopant_line") or md.get("dopant_edge"):
        return kind_color("extrinsic")
    kinds = {(d or {}).get("kind") for d in ((md.get("checks") or {}).get("defects") or {}).values()}
    if len(kinds) == 1 and None not in kinds:
        return kind_color(kinds.pop())
    return PALETTE["blue"]


@styled_plot(family="spectrum")
def plot_measured_overlay(
    computed,
    measured: Spectrum,
    *,
    result=None,
    tolerance: float | None = None,
    computed_label: str = "computed",
    measured_label: str = "measured",
    markers: bool | None = None,
    show_unshifted: bool = True,
    xlim: tuple[float, float] | None = None,
    axes=None,
    style_file: str | None = None,
    filename: str | None = None,
    **rules,
) -> np.ndarray:
    """A computed spectrum over a measured one (``measured.agreement``),
    with the residual below.

    Above: the measured spectrum in the ink colour (open markers, or a thin
    line for more than 200 points) and the computed one after the stated
    alignment and normalisation; with a non-zero shift, the computed curve
    at zero shift as well, dotted. Below: measured - computed on the
    measured points (``measured.residual``), at the shift and, dashed, at
    zero shift. Above the axes, the metrics at the stated alignment and at
    zero shift, always both, so a shift cannot hide a disagreement
    (``gid="agreement-metrics"``). Under the figure, the source, DOI and
    rules (``measured.caption``, ``gid="measured-caption"``). XPS and NMR
    run with x decreasing to the right. The x range is the measured one
    (or ``x_range``) unless ``xlim`` is given.

    Parameters
    ----------
    computed
        A continuous ``Spectrum`` or ``sample.SampleSpectrum``. An XPS
        dopant line with the reference's measured binding energy goes on
        absolute binding energy (``measured.absolute_axis``).
    measured
        ``measured.read_measured``'s spectrum, in the computed one's units.
    result
        An ``Agreement`` already made from these two; otherwise
        ``tolerance`` and ``**rules`` (``alignment``, ``shift``,
        ``normalisation``, ... as ``measured.agreement``) make one. Not
        both.
    computed_label, measured_label
        Legend labels.
    markers
        Measured points as markers (default: 200 points or fewer).
    show_unshifted
        Draw the computed curve and residual at zero shift when the shift is
        not zero.
    xlim, axes, style_file, filename
        As ``plot_sample_spectrum``; ``axes`` is ``(upper, lower)``.

    Returns the two axes, upper first.
    """
    from .measured import agreement, caption, residual

    if result is None:
        if tolerance is None:
            raise ValueError("give tolerance= (the largest |x_computed - x_measured| of a matched peak pair) and "
                             "the rules, or result=")
        result = agreement(computed, measured, tolerance=tolerance, **rules)
    elif rules or tolerance is not None:
        raise ValueError("give result= or the rules (tolerance=, alignment=, ...), not both")
    elif result.measured_source.get("file_sha256") != (measured.metadata or {}).get("file_sha256"):
        raise ValueError("result= was not made from this measured spectrum (its file's SHA-256 differs)")

    if axes is None:
        figure, (upper, lower) = plt.subplots(2, 1, sharex=True, figsize=derived_figsize(1.0, 1.4),
                                              gridspec_kw={"height_ratios": (2.5, 1)})
    else:
        upper, lower = axes
        figure = upper.figure
    ink = plt.rcParams["text.color"]
    color = _computed_color(computed)
    width = float(plt.rcParams["lines.linewidth"])
    curves = result.curves
    xm, ym = curves["measured_x"], curves["measured_y"]
    xc, xu, yc = curves["computed_x"], curves["computed_x_unshifted"], curves["computed_y"]
    shift = float(result.alignment["shift"])

    if xlim is not None:
        lo, hi = sorted(float(v) for v in xlim)
    elif result.x_range is not None:
        lo, hi = result.x_range
    else:
        lo, hi = float(xm.min()), float(xm.max())
    margin = 0.02 * (hi - lo)

    def shown(x):
        return (x >= lo - margin) & (x <= hi + margin)

    if markers is None:
        markers = xm.size <= 200
    if markers:
        upper.plot(xm, ym, ls="none", marker="o", ms=0.7 * float(plt.rcParams["lines.markersize"]), mfc="none",
                   mec=ink, mew=0.6 * width, zorder=2, label=measured_label)
    else:
        upper.plot(xm, ym, color=ink, lw=0.6 * width, zorder=2, label=measured_label)
    upper.plot(xc[shown(xc)], yc[shown(xc)], color=color, zorder=3, label=computed_label)
    moved = show_unshifted and shift != 0.0
    if moved and shown(xu).any():
        upper.plot(xu[shown(xu)], yc[shown(xu)], color=color, ls=":", lw=0.8 * width, zorder=2,
                   label=f"{computed_label}, no shift")
    rule = result.normalisation["rule"]
    upper.set_ylabel(("Doped $-$ undoped" if result.mode == "difference" else "Intensity")
                     + _NORMALISED_YLABELS[rule].removeprefix("Intensity"))
    _legend(upper, n_entries=3 if moved else 2)
    upper.text(0.0, 1.03, "\n".join([_overlay_metrics_line(f"shift {shift:+.4g} {result.units}", result.aligned),
                                     _overlay_metrics_line("no shift", result.zero_shift)]),
               transform=upper.transAxes, ha="left", va="bottom", fontsize=get_legend_font_size(),
               gid="agreement-metrics")

    lower.axhline(0.0, color=MUTED_COLOR, lw=0.6 * width, zorder=1)
    x, y = residual(result, "aligned")
    lower.plot(x, y, color=color, lw=0.8 * width, zorder=3, label=f"shift {shift:+.4g}", gid="residual-aligned")
    if moved:
        x0, y0 = residual(result, "zero_shift")
        if x0.size:
            lower.plot(x0, y0, color=MUTED_COLOR, ls="--", lw=0.8 * width, zorder=2, label="no shift",
                       gid="residual-zero-shift")
        _legend(lower, outside=False)
    # Symmetric about zero and never narrower than 5% of the measured
    # spread: autoscaled, a residual of rounding noise (1e-14) would fill
    # the panel and look like structure.
    drawn = [np.abs(line.get_ydata()).max() for line in lower.get_lines()[1:] if len(line.get_ydata())]
    floor = 0.05 * float(ym.max() - ym.min()) if ym.size else 0.0
    half = max([1.1 * v for v in drawn] + [floor])
    if half > 0:
        lower.set_ylim(-half, half)
    lower.set_ylabel("Meas. $-$ calc.")
    kind = measured.kind
    lower.set_xlabel(_XLABELS[kind] if _XLABEL_UNITS[kind] == result.units else f"x ({result.units})")
    upper.set_xlim((hi, lo) if kind in _REVERSED_X else (lo, hi))

    import textwrap

    size = get_legend_font_size() * 0.85
    columns = max(40, int(figure.get_figwidth() * 72 / (0.5 * size)))
    figure.text(0.01, 0.0, textwrap.fill(caption(result), columns), ha="left", va="top", fontsize=size,
                color=MUTED_COLOR, gid="measured-caption")
    return np.array([upper, lower])


@styled_plot(family="spectrum")
def plot_xrd(
    pattern: Spectrum,
    bulk: Spectrum | None = None,
    colormap=None,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> Axes:
    """A powder pattern (``xrd.powder_pattern`` or ``xrd.sample_pattern``)
    as sticks, relative to the strongest line. With ``bulk``, the bulk
    beside it and a second panel zoomed on the bulk's strongest reflection,
    wide enough that a relative lattice change of 1e-4 shows: four times
    2 tan(theta) 1e-4 either side, or four times the shift if larger. The
    shift is printed in that panel, not left to the eye. A defect
    supercell's pattern carries its warning as the title."""
    reference = bulk if bulk is not None else pattern
    scale = float(np.max(reference.intensities)) or 1.0
    _, colors = bulk_defect_colors(2, colormap)
    if ax is None:
        if bulk is not None:
            _, (ax, zoom) = plt.subplots(1, 2, gridspec_kw={"width_ratios": (3, 1)})
        else:
            _, ax = plt.subplots()
            zoom = None
    else:
        zoom = None
    if bulk is not None:
        ax.vlines(bulk.positions, 0, bulk.intensities / scale, color=MUTED_COLOR, lw=2.0, zorder=2, label="bulk")
    ax.vlines(pattern.positions, 0, pattern.intensities / scale, color=colors[0], lw=1.0, zorder=3,
              label="sample" if bulk is not None else None)
    ax.set_xlabel(_XLABELS["xrd"])
    ax.set_ylabel("Intensity (strongest bulk line = 1)" if bulk is not None else "Intensity (strongest = 1)")
    warning = (pattern.metadata or {}).get("warning")
    if warning:
        ax.set_title(warning.split(":")[0], color="#C0392B", fontsize="small")
    if bulk is not None:
        _legend(ax, n_entries=2)
    if zoom is not None:
        k = int(np.argmax(bulk.intensities))
        centre = float(bulk.positions[k])
        near = int(np.argmin(np.abs(pattern.positions - centre)))
        shift = float(pattern.positions[near] - centre)
        theta = np.radians(centre / 2.0)
        minimum = float(np.degrees(2.0 * np.tan(theta) * 1e-4))
        half = 4.0 * max(abs(shift), minimum)
        zoom.vlines([centre], 0, [1.0], color=MUTED_COLOR, lw=2.0, zorder=2)
        zoom.vlines([pattern.positions[near]], 0, [pattern.intensities[near] / scale], color=colors[0], lw=1.0,
                    zorder=3)
        zoom.set_xlim(centre - half, centre + half)
        zoom.set_xlabel(_XLABELS["xrd"])
        label = (bulk.labels or [""] * len(bulk.positions))[k]
        zoom.set_title(f"{label}: {shift:+.2e}°", fontsize="small")
        zoom.ticklabel_format(axis="x", useOffset=False)
        zoom.tick_params(axis="x", labelrotation=45)
    return ax


# ---------------------------------------------------------------------------
# Photoluminescence from four points and many modes (lineshape.py)
# ---------------------------------------------------------------------------


def four_point_diagram(model: dict) -> dict:
    """The four-point model (``photoluminescence.four_point_model``, or
    its scalars as ``spec pl parse`` saves them) in the shape
    ``plot_configuration_coordinate_diagram`` draws: two parabolas through
    two computed points each, energies from the ground-state minimum."""
    dq, zpl = model["delta_Q_amu_sqrt_angstrom"], model["E_ZPL_eV"]
    q = np.array([0.0, dq])
    return {
        "delta_Q_amu_sqrt_angstrom": dq,
        "E_ZPL_from_PES_eV": zpl,
        "ground": {"Q": q, "energies_eV": np.array([0.0, model["E_FC_g_eV"]]), "Q0": 0.0, "E0": 0.0,
                   "effective_frequency_eV": model["hbar_Omega_g_eV"]},
        "excited": {"Q": q, "energies_eV": np.array([zpl + model["E_FC_e_eV"], zpl]), "Q0": dq, "E0": zpl,
                    "effective_frequency_eV": model["hbar_Omega_e_eV"]},
    }


@styled_plot(family="spectrum")
def plot_pl_lineshapes(
    spectra: dict[str, Spectrum],
    normalise: bool = True,
    xlim: tuple[float, float] | None = None,
    colormap=None,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> Axes:
    """Several luminescence (or absorption) bands on one axis, one per
    label: the same transition at several temperatures, usually.
    ``normalise`` scales each to its own maximum; unit-area bands are
    drawn as they are otherwise. Without ``xlim`` the axis covers where
    any band is above 0.1% of its maximum."""
    if ax is None:
        _, ax = plt.subplots()
    cmap = plt.get_cmap(colormap or "plasma")
    lo, hi = np.inf, -np.inf
    for i, (label, spectrum) in enumerate(spectra.items()):
        peak = spectrum.intensities.max()
        y = spectrum.intensities / peak if normalise and peak > 0 else spectrum.intensities
        ax.plot(spectrum.positions, y, color=cmap(0.85 * i / max(len(spectra) - 1, 1)), label=label)
        seen = spectrum.positions[spectrum.intensities > 1e-3 * peak]
        if seen.size:
            lo, hi = min(lo, seen.min()), max(hi, seen.max())
    if xlim is not None:
        ax.set_xlim(*xlim)
    elif np.isfinite(lo):
        pad = 0.05 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
    ax.set_xlabel(_XLABELS["pl"])
    ax.set_ylabel("Intensity (arb. units)" if normalise else "Intensity (1/eV)")
    if len(spectra) > 1:
        _legend(ax, n_entries=len(spectra))
    return ax


@styled_plot(family="spectrum")
def plot_huang_rhys_spectral_function(
    spectrum: Spectrum,
    fwhm_meV: float | None = None,
    xlim: tuple[float, float] | None = None,
    colormap=None,
    ax: Axes | None = None,
    style_file: str | None = None,
    filename: str | None = None,
) -> Axes:
    """The Huang-Rhys spectral function: a stick per mode at its energy,
    as tall as its partial Huang-Rhys factor and coloured by its
    localisation ratio beta (1 for a bulk-like mode, large for a local
    one; ``spectrum.metadata["localisation_ratio"]``). With ``fwhm_meV``
    the Gaussian-broadened S(hbar omega) is drawn on a second axis; no
    width is chosen for you."""
    from matplotlib.colors import LogNorm, Normalize

    if ax is None:
        _, ax = plt.subplots()
    energies, factors = spectrum.positions, spectrum.intensities
    beta = np.asarray(spectrum.metadata.get("localisation_ratio", np.ones_like(energies)), dtype=float)
    cmap = plt.get_cmap(colormap or "viridis")
    low, high = max(float(beta.min()), 1.0), max(float(beta.max()), 1.0)
    if high <= low:
        high = low + 1.0
    # A log scale only when the ratios span more than a decade; on a narrow range its ticks are unreadable.
    norm = LogNorm(vmin=low, vmax=high) if high / low > 20 else Normalize(vmin=low, vmax=high)
    order = np.argsort(beta)
    ax.vlines(energies[order], 0, factors[order], colors=cmap(norm(beta[order])), lw=1.2)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(_XLABELS["huang_rhys"])
    ax.set_ylabel(r"Partial Huang-Rhys factor $S_\nu$")
    panels = [ax]
    if fwhm_meV:
        x = np.linspace(0.0, energies.max() + 4 * fwhm_meV, 2000)
        _, y = spectrum.broadened(x=x, fwhm=fwhm_meV, shape="gaussian")
        twin = ax.twinx()
        twin.plot(x, y, color="0.3", lw=1.0)
        twin.set_ylim(bottom=0)
        twin.set_ylabel(r"$S(\hbar\omega)$ (1/meV)")
        twin.spines["right"].set_visible(True)
        panels.append(twin)
    # After the second axis exists, and with room for its labels.
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    ax.figure.colorbar(mappable, ax=panels, pad=0.13 if fwhm_meV else 0.04,
                       label=r"Localisation ratio $\beta_\nu$")
    if xlim is not None:
        ax.set_xlim(*xlim)
    else:
        ax.set_xlim(0, energies.max() * 1.05 + (4 * fwhm_meV if fwhm_meV else 0))
    return ax


@styled_plot(family="displacement")
def plot_relaxation_vs_distance(
    per_atom: dict,
    axes=None,
    style_file: str | None = None,
    filename: str | None = None,
):
    """What the transition does to each atom, against its distance from
    the defect: the displacement between the two geometries, and under it
    the force at the unrelaxed point when there is one (``forces_Ae``: the
    ground-state force at the excited geometry, the one an emission
    lineshape is built from). ``per_atom`` is the block of that name in
    ``pl_summary.json``. One colour per species. Forces die out faster
    than displacements, which is why a larger cell takes the forces."""
    distance = np.asarray(per_atom["distance_from_defect"], dtype=float)
    species = list(per_atom["species"])
    rows = [("delta_R_angstrom", r"$|\Delta R|$ ($\mathrm{\AA}$)")]
    for key, label in (("forces_Ae_per_atom", r"$|F|$ at $A_e$ (eV/$\mathrm{\AA}$)"),
                       ("forces_Ag_star_per_atom", r"$|F|$ at $A_g^*$ (eV/$\mathrm{\AA}$)")):
        if key in per_atom:
            rows.append((key, label))
    if axes is None:
        _, axes = plt.subplots(len(rows), 1, sharex=True, figsize=(plt.rcParams["figure.figsize"][0],
                                                                  0.6 * plt.rcParams["figure.figsize"][1] * len(rows)))
    axes = np.atleast_1d(axes)
    unique = sorted(set(species))
    cmap = plt.get_cmap("tab10")
    for ax, (key, label) in zip(axes, rows):
        values = np.asarray(per_atom[key], dtype=float)
        for i, symbol in enumerate(unique):
            mask = np.array([s == symbol for s in species])
            ax.vlines(distance[mask], 0, values[mask], color=cmap(i), lw=1.0, alpha=0.6)
            ax.plot(distance[mask], values[mask], "o", ms=3, color=cmap(i), label=symbol)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(label)
    axes[0].legend(frameon=False)
    axes[-1].set_xlabel(r"Distance from the defect ($\mathrm{\AA}$)")
    return axes
