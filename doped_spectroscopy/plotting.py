"""Comparison plots: pristine vs doped, and multi-defect overlays."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .core import Spectrum

__all__ = [
    "plot_comparison",
    "plot_shifts_vs_distance",
    "plot_xas_comparison",
    "plot_xas_vs_distance",
    "plot_core_level_shifts",
    "plot_subgap_absorption",
]

_XLABELS = {
    "ir": r"Wavenumber (cm$^{-1}$)",
    "raman": r"Raman shift (cm$^{-1}$)",
    "nmr": r"$\delta$ (ppm)",
    "xas": "Energy (eV)",
    "xps": "Binding energy (eV)",
}


def plot_comparison(
    spectra: dict[str, Spectrum],
    fwhm: float = 10.0,
    shape: str = "lorentzian",
    normalise: bool = True,
    offset: float = 1.1,
    sticks: bool = True,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Stacked comparison of labelled spectra, e.g.
    ``{"CdTe (pristine)": s0, "v_Cd^0": s1, "Te_Cd^0": s2}``.

    All spectra are broadened on a common x-grid; ``offset`` vertically
    separates the traces (0 to overlay).
    """
    if not spectra:
        raise ValueError("No spectra given")
    kinds = {s.kind for s in spectra.values()}
    if len(kinds) > 1:
        raise ValueError(f"Mixed spectrum kinds: {kinds}")
    kind = kinds.pop()

    lo = min(s.positions.min() for s in spectra.values())
    hi = max(s.positions.max() for s in spectra.values())
    pad = max((hi - lo) * 0.05, 5 * fwhm)
    x = np.linspace(lo - pad, hi + pad, 3000)

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 1.5 + 1.5 * len(spectra)))

    for i, (label, s) in enumerate(spectra.items()):
        s_ = s.normalised() if normalise else s
        _, y = s_.broadened(x=x, fwhm=fwhm, shape=shape)
        if normalise and y.max() > 0:
            y = y / y.max()
        base = i * offset
        ax.plot(x, y + base, label=label, lw=1.2, zorder=3)
        if sticks:
            ax.vlines(
                s_.positions,
                base,
                base + s_.intensities / (s_.intensities.max() or 1) * 0.9,
                alpha=0.25,
                lw=0.8,
            )

    ax.set_xlabel(_XLABELS.get(kind, s.units))
    ax.set_ylabel("Intensity (arb. units)")
    ax.set_yticks([])
    if kind == "nmr":
        ax.invert_xaxis()  # NMR convention: delta decreases to the right
    ax.legend(frameon=False, fontsize=9)
    return ax


def plot_shifts_vs_distance(
    rows: list[dict],
    species: list[str] | None = None,
    sharey: bool = False,
    axes: np.ndarray | None = None,
) -> np.ndarray:
    """Shift vs. distance-to-defect, one panel per species -- the main
    defect-NMR plot (see ``nmr.shifts_vs_distance``, which produces
    ``rows``): for a low-symmetry defect supercell this shows which
    coordination shells are perturbed and by how much far more directly
    than a broadened stick spectrum does (``plot_comparison`` on
    ``nmr.nmr_stick_spectrum``'s output), which collapses the spatial
    information away entirely.

    Parameters
    ----------
    rows
        As returned by ``nmr.shifts_vs_distance``: dicts with at least
        ``species``, ``distance_ang``, ``shift_ppm``.
    species
        Which species get their own panel, and in what order. Default: all
        species present in ``rows``, in first-appearance order.
    sharey
        Share the y-axis (shift) range across panels -- useful to compare
        perturbation magnitude between species at a glance, at the cost of
        detail for whichever species has the smaller shifts.
    axes
        Existing array of Axes to plot into (one per species, matching
        ``species``/its default). A new figure is created if not given.

    Returns
    -------
    The array of Axes used (one per species).
    """
    if not rows:
        raise ValueError("No rows given")

    if species is None:
        species = list(dict.fromkeys(r["species"] for r in rows))
    if not species:
        raise ValueError("No species to plot")

    if axes is None:
        _, axes = plt.subplots(
            1, len(species), figsize=(3.2 * len(species), 3.2), sharey=sharey, squeeze=False
        )
        axes = axes[0]
    elif len(axes) != len(species):
        raise ValueError(f"Got {len(axes)} axes for {len(species)} species")

    for ax, sp in zip(axes, species):
        sp_rows = [r for r in rows if r["species"] == sp]
        if not sp_rows:
            ax.set_title(f"{sp} (no sites)")
            continue
        x = [r["distance_ang"] for r in sp_rows]
        y = [r["shift_ppm"] for r in sp_rows]
        ax.axhline(0.0, color="0.7", lw=0.8, zorder=1)
        ax.scatter(x, y, s=18, zorder=3)
        ax.set_title(sp)
        ax.set_xlabel(r"Distance to defect ($\mathrm{\AA}$)")

    axes[0].set_ylabel(r"$\delta$ (ppm)")
    return axes


def plot_xas_comparison(
    spectra: dict[str, Spectrum],
    normalise: bool = True,
    ax: plt.Axes | None = None,
) -> plt.Axes:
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
    """
    if not spectra:
        raise ValueError("No spectra given")

    from .xas import _require_aligned

    _require_aligned(spectra, "plot_xas_comparison")

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    for label, s in spectra.items():
        y = s.intensities / s.intensities.max() if normalise and s.intensities.max() > 0 else s.intensities
        ax.plot(s.positions, y, label=label, lw=1.3)

    ax.set_xlabel(_XLABELS.get("xas", "Energy (eV)"))
    ax.set_ylabel("Absorption (arb. units)" if normalise else "Im($\\varepsilon$), isotropic")
    ax.legend(frameon=False, fontsize=9)
    return ax


def plot_xas_vs_distance(
    site_spectra: dict[int, Spectrum],
    bulk: Spectrum | None = None,
    normalise: bool = True,
    cmap: str = "viridis",
    ax: plt.Axes | None = None,
) -> plt.Axes:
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
        drawn as a thick dashed black line for the near/far sites to be
        compared against directly.
    cmap
        Matplotlib colormap name; sites are coloured by
        ``distance_to_defect`` (darkest = nearest).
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

    from .xas import _require_aligned

    to_check = dict(site_spectra)
    if bulk is not None:
        to_check["__bulk__"] = bulk
    _require_aligned(to_check, "plot_xas_vs_distance")

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    distances = [s.metadata["distance_to_defect"] for s in site_spectra.values()]
    dmin, dmax = min(distances), max(distances)
    span = (dmax - dmin) or 1.0
    colormap = plt.get_cmap(cmap)

    for idx in sorted(site_spectra, key=lambda i: site_spectra[i].metadata["distance_to_defect"]):
        s = site_spectra[idx]
        d = s.metadata["distance_to_defect"]
        y = s.intensities / s.intensities.max() if normalise and s.intensities.max() > 0 else s.intensities
        color = colormap((d - dmin) / span)
        ax.plot(s.positions, y, color=color, lw=1.0, alpha=0.85, zorder=2)

    if bulk is not None:
        y = bulk.intensities / bulk.intensities.max() if normalise and bulk.intensities.max() > 0 else bulk.intensities
        ax.plot(bulk.positions, y, color="k", lw=2.0, ls="--", label="bulk", zorder=3)
        ax.legend(frameon=False, fontsize=9)

    sm = plt.cm.ScalarMappable(cmap=colormap, norm=plt.Normalize(dmin, dmax))
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label(r"Distance to defect ($\mathrm{\AA}$)")

    ax.set_xlabel(_XLABELS.get("xas", "Energy (eV)"))
    ax.set_ylabel("Absorption (arb. units)" if normalise else "Im($\\varepsilon$), isotropic")
    return ax


def plot_core_level_shifts(
    rows: list[dict],
    panels: list[tuple[str, str]] | None = None,
    sharey: bool = False,
    axes: np.ndarray | None = None,
) -> np.ndarray:
    """Core-level shift vs. distance-to-defect, one panel per
    (species, level) -- the main defect-XPS plot (see
    ``xps.shifts_vs_distance``, which produces ``rows``; call it once per
    level of interest and concatenate the results to get more than one
    panel here). Structurally the same idea as ``plot_shifts_vs_distance``
    (NMR's equivalent), just faceted by (species, level) instead of
    species alone, since a single ``XPSResult`` can carry several core
    levels per site.

    Parameters
    ----------
    rows
        As returned by (one or more concatenated calls to)
        ``xps.shifts_vs_distance``: dicts with at least ``species``,
        ``level``, ``distance_ang``, ``shift_eV``.
    panels
        Which ``(species, level)`` pairs get their own panel, and in what
        order. Default: every pair present in ``rows``, in
        first-appearance order.
    sharey
        Share the y-axis (shift) range across panels.
    axes
        Existing array of Axes to plot into (one per panel). A new figure
        is created if not given.

    Returns
    -------
    The array of Axes used (one per panel).
    """
    if not rows:
        raise ValueError("No rows given")

    if panels is None:
        panels = list(dict.fromkeys((r["species"], r["level"]) for r in rows))
    if not panels:
        raise ValueError("No (species, level) panels to plot")

    if axes is None:
        _, axes = plt.subplots(
            1, len(panels), figsize=(3.2 * len(panels), 3.2), sharey=sharey, squeeze=False
        )
        axes = axes[0]
    elif len(axes) != len(panels):
        raise ValueError(f"Got {len(axes)} axes for {len(panels)} panels")

    for ax, (sp, level) in zip(axes, panels):
        panel_rows = [r for r in rows if r["species"] == sp and r["level"] == level]
        if not panel_rows:
            ax.set_title(f"{sp} {level} (no sites)")
            continue
        x = [r["distance_ang"] for r in panel_rows]
        y = [r["shift_eV"] for r in panel_rows]
        ax.axhline(0.0, color="0.7", lw=0.8, zorder=1)
        ax.scatter(x, y, s=18, zorder=3)
        ax.set_title(f"{sp} {level}")
        ax.set_xlabel(r"Distance to defect ($\mathrm{\AA}$)")

    axes[0].set_ylabel("Core-level shift (eV)")
    return axes


def plot_subgap_absorption(
    defect_spectrum: Spectrum,
    bulk_spectrum: Spectrum,
    gap_energy: float,
    ax: plt.Axes | None = None,
) -> plt.Axes:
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
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    ax.axvspan(defect_spectrum.positions.min(), gap_energy, color="0.85", zorder=0, label="sub-gap")
    ax.axvline(gap_energy, color="0.4", lw=1.0, ls="--", zorder=1)
    ax.plot(bulk_spectrum.positions, bulk_spectrum.intensities, label="bulk", color="k", lw=1.5, zorder=3)
    ax.plot(defect_spectrum.positions, defect_spectrum.intensities, label="defect", lw=1.5, zorder=3)

    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel(r"$\alpha$ (cm$^{-1}$)")
    ax.legend(frameon=False, fontsize=9)
    return ax
