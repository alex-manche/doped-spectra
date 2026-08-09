"""Comparison plots: pristine vs doped, and multi-defect overlays."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .core import Spectrum

__all__ = ["plot_comparison"]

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
