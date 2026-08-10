"""Comparison plots: pristine vs doped, and multi-defect overlays."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .core import Spectrum

__all__ = ["plot_comparison", "plot_shifts_vs_distance"]

_XLABELS = {
    "ir": r"Wavenumber (cm$^{-1}$)",
    "raman": r"Raman shift (cm$^{-1}$)",
    "nmr": r"$\delta$ (ppm)",
    "xas": "Energy (eV)",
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
