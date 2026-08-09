"""Core objects shared by all spectroscopy techniques.

The central idea: every technique (IR, Raman, NMR, XAS) produces a
``Spectrum`` — a set of (position, intensity) sticks plus metadata — which can
be broadened, normalised, aligned and compared (pristine vs doped) in a
uniform way.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["Spectrum", "gaussian", "lorentzian"]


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
        One of ``"ir"``, ``"raman"``, ``"nmr"``, ``"xas"``.
    units
        Unit of ``positions`` (e.g. ``"cm-1"``, ``"ppm"``, ``"eV"``).
    labels
        Optional per-peak labels (e.g. irreducible representations for
        vibrational modes, or site labels for NMR/XAS).
    metadata
        Free-form provenance: defect name, charge state, supercell, functional,
        VASP version, etc.
    """

    positions: np.ndarray
    intensities: np.ndarray
    kind: str
    units: str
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
        """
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
        """Return a copy with max intensity scaled to 1."""
        maxi = self.intensities.max()
        return Spectrum(
            positions=self.positions.copy(),
            intensities=self.intensities / maxi if maxi > 0 else self.intensities,
            kind=self.kind,
            units=self.units,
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
            labels=list(self.labels) if self.labels else None,
            metadata=dict(self.metadata),
        )
        out.metadata["shift_applied"] = out.metadata.get("shift_applied", 0.0) + delta
        return out
