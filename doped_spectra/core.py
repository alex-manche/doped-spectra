"""Core objects shared by all spectroscopy techniques.

The central idea: every technique (IR, Raman, NMR, XAS) produces a
``Spectrum`` — a set of (position, intensity) sticks plus metadata — which can
be broadened, normalised, aligned and compared (pristine vs doped) in a
uniform way.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

__all__ = ["Spectrum", "SpectrumKind", "gaussian", "lorentzian"]

# The single authoritative list of Spectrum.kind values -- every technique
# that builds a Spectrum uses one of these, and everything downstream that
# switches on `kind` (plotting.py's per-kind x-axis labels/defaults chief
# among them) should be checked against this list, not maintain its own
# separate copy. This used to drift silently: this Literal itself once
# listed "optical" but not "pl" (photoluminescence.py's own kind) while
# plotting.py's _XLABELS had the exact opposite gap ("pl" but not
# "optical") -- each half of the contract independently out of date with
# what the other techniques actually produce, and no single place either
# one could be checked against. plotting.py's own module-level assertion
# (see there) fails loudly on import if a new kind is added to this list
# without also giving it a label, rather than silently falling back to a
# plain Spectrum.units string.
SpectrumKind = Literal[
    "ir", "raman", "nmr", "xas", "xps", "optical", "photoemission", "pl", "exafs", "tas", "xrd",
    "huang_rhys", "mossbauer", "efg",
]


def gaussian(x: np.ndarray, x0: float, fwhm: float) -> np.ndarray:
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return np.exp(-((x - x0) ** 2) / (2.0 * sigma**2)) / (
        sigma * np.sqrt(2.0 * np.pi)
    )


def lorentzian(x: np.ndarray, x0: float, fwhm: float) -> np.ndarray:
    gamma = fwhm / 2.0
    return (gamma / np.pi) / ((x - x0) ** 2 + gamma**2)


@dataclass
class Spectrum:
    """A stick spectrum with metadata.

    Parameters
    ----------
    positions
        Peak positions (cm^-1 for IR/Raman, ppm for NMR, eV for XAS).
    intensities
        Peak intensities (same length as ``positions``).
    kind
        One of ``SpectrumKind``'s values: ``"ir"``, ``"raman"``, ``"nmr"``,
        ``"xas"``, ``"xps"``, ``"optical"``, ``"photoemission"``, ``"pl"``,
        ``"exafs"``, ``"tas"``, ``"xrd"``, ``"huang_rhys"`` (the Huang-Rhys
        spectral function S(hbar omega) of ``lineshape.py``, in meV).
    units
        Unit of ``positions`` (e.g. ``"cm-1"``, ``"ppm"``, ``"eV"``).
    is_stick
        **Required, no default -- every producer must decide.** ``True``
        for a discrete "stick" spectrum: a handful of delta-function-like
        peaks (vibrational mode intensities from ``ir.py``/``raman.py``,
        per-site shifts from ``nmr.nmr_stick_spectrum``/``xps.
        xps_stick_spectrum``) that are meaningless as a plotted line
        until broadened (``broadened()`` below) onto a continuous grid.
        ``False`` for a spectrum that is *already* a dense, continuous
        curve, pre-broadened/sampled by the calculation or the parsing
        library itself (``xas.py``'s CH_SIGMA-broadened OUTCAR curve,
        ``optical.py``'s dielectric-function-derived quantities,
        ``photoemission.py``'s Galore-broadened PDOS) -- broadening one
        of these *again* double-smears it and, since it can have
        thousands of sample points, is also needlessly slow if treated
        as that many individual sticks. ``plotting.py``'s comparison
        functions (``plot_comparison`` in particular, which historically
        broadened unconditionally) read this to decide whether to
        broaden before plotting -- see its ``broaden`` parameter. This
        was a real bug (not hypothetical): a Galore-broadened
        photoemission spectrum (~4000 points, ``gaussian=0.2`` eV) run
        through ``plot_comparison`` picked up a *second*, cm^-1-scaled
        default ``fwhm=10`` broadening on top, producing a ~40 eV-wide
        envelope that swamped the real, few-eV-wide structure.
    labels
        Optional per-peak labels (e.g. irreducible representations for
        vibrational modes, or site labels for NMR/XAS).
    metadata
        Free-form provenance: defect name, charge state, supercell, functional,
        VASP version, etc.
    """

    positions: np.ndarray
    intensities: np.ndarray
    kind: SpectrumKind
    units: str
    is_stick: bool
    labels: list[str] | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=float)
        self.intensities = np.asarray(self.intensities, dtype=float)
        if self.positions.shape != self.intensities.shape:
            raise ValueError(
                "positions and intensities must have the same shape, got "
                f"{self.positions.shape} vs {self.intensities.shape}"
            )

    def broadened(
        self,
        x: np.ndarray | None = None,
        fwhm: float = 10.0,
        shape: str = "lorentzian",
        npts: int = 2000,
        pad_frac: float = 0.05,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (x, y) of the broadened spectrum.

        ``fwhm`` is in the same units as ``positions``. If ``x`` is not given,
        a grid spanning the peaks (with padding) is generated.

        Warns (does not raise -- deliberately re-broadening an already-
        continuous spectrum, e.g. extra instrumental smoothing, is a
        legitimate if unusual thing to want) if ``is_stick`` is
        ``False``: see its docstring for why broadening a spectrum that
        is already a dense, continuous curve double-smears it. Plotting
        code should generally check ``is_stick`` itself and skip this
        call entirely for continuous spectra (``plotting.plot_comparison``
        does) rather than rely on this warning.
        """
        if not self.is_stick:
            warnings.warn(
                f"Spectrum.broadened() called on a non-stick {self.kind!r} "
                "spectrum (is_stick=False) -- this is already a dense, "
                "continuous curve (see Spectrum.is_stick's docstring); "
                "broadening it again will double-smear it, and a bare "
                "cm^-1-scale fwhm default applied to an eV-scale spectrum "
                "(or vice versa) can swamp the real structure entirely.",
                stacklevel=2,
            )
        if shape not in ("lorentzian", "gaussian"):
            raise ValueError(f"Unknown line shape: {shape!r}")
        func = lorentzian if shape == "lorentzian" else gaussian

        if x is None:
            lo, hi = self.positions.min(), self.positions.max()
            pad = max((hi - lo) * pad_frac, 5 * fwhm)
            x = np.linspace(lo - pad, hi + pad, npts)

        y = np.zeros_like(x)
        for x0, inten in zip(self.positions, self.intensities):
            y += inten * func(x, x0, fwhm)
        return x, y

    def normalised(self) -> "Spectrum":
        """Return a copy scaled so its largest-magnitude intensity is +/-1,
        with signs kept.

        This is the largest *magnitude*, not the maximum. The two agree for
        every non-negative spectrum. A signed one (a TAS Delta alpha, EXAFS
        chi(k)) can be mostly negative: a bleach-only TAS has a maximum of
        0, and dividing by the maximum used to return it unscaled without a
        word.
        """
        maxi = float(np.max(np.abs(self.intensities))) if self.intensities.size else 0.0
        return Spectrum(
            positions=self.positions.copy(),
            intensities=self.intensities / maxi if maxi > 0 else self.intensities,
            kind=self.kind,
            units=self.units,
            is_stick=self.is_stick,
            labels=list(self.labels) if self.labels else None,
            metadata=dict(self.metadata),
        )

    def shifted(self, delta: float) -> "Spectrum":
        """Return a copy with all positions shifted by ``delta`` (useful for
        XAS core-level alignment between pristine and defective cells)."""
        out = Spectrum(
            positions=self.positions + delta,
            intensities=self.intensities.copy(),
            kind=self.kind,
            units=self.units,
            is_stick=self.is_stick,
            labels=list(self.labels) if self.labels else None,
            metadata=dict(self.metadata),
        )
        out.metadata["shift_applied"] = out.metadata.get("shift_applied", 0.0) + delta
        return out
