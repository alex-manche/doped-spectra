"""Population-weighted spectra without implicit alignment or peak scaling.

Weights describe fractions of the entities to which the input intensities
refer (e.g. configurations or absorbing sites), not automatically volume
fractions or defect concentrations. Set that intensity basis before mixing.
"""

from __future__ import annotations

from copy import deepcopy
from collections.abc import Sequence

import numpy as np
from scipy.constants import physical_constants

from .core import Spectrum

__all__ = ["boltzmann_weights", "average_spectra", "thermal_average_spectra"]


def _vector(values, name: str) -> np.ndarray:
    out = np.asarray(values, dtype=float)
    if out.ndim != 1 or not out.size or not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be a non-empty, finite 1D array.")
    return out


def _population_weights(weights, size: int) -> np.ndarray:
    w = _vector(weights, "weights")
    if len(w) != size or np.any(w < 0) or not np.any(w > 0):
        raise ValueError("weights must match the inputs, be nonnegative, and have a positive sum.")
    w = w / w.max()  # avoid overflow when concentrations are supplied
    return w / w.sum()


def boltzmann_weights(
    energies_eV: Sequence[float], temperature: float, *,
    degeneracies: Sequence[float] | None = None,
) -> np.ndarray:
    """Return normalized ``g_i exp(-E_i / kT)`` populations.

    Energies are TOTAL energies (or free energies) of comparable states in
    eV, never energies per atom. Relative energies are sufficient. For
    relaxed configurations use the same composition, cell size, charge and
    calculation settings. Comparing defect species/charges instead requires
    formation energies and reservoir conditions, e.g. populations from
    ``doped`` passed directly to :func:`average_spectra`.

    ``temperature`` is finite and strictly positive in K; degeneracies are
    finite, strictly positive statistical multiplicities, defaulting to one.
    Equilibrium populations do not describe kinetically trapped structures.
    """
    energies = _vector(energies_eV, "energies_eV")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and greater than zero K.")
    g = np.ones_like(energies) if degeneracies is None else _vector(degeneracies, "degeneracies")
    if g.shape != energies.shape or np.any(g <= 0):
        raise ValueError("degeneracies must match energies and be strictly positive.")
    kT = physical_constants["Boltzmann constant in eV/K"][0] * temperature
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        logits = np.log(g) - (energies - energies.min()) / kT
        weights = np.exp(logits - logits.max())
    if not np.all(np.isfinite(weights)):
        raise ValueError("temperature is too small to represent kT.")
    return weights / weights.sum()


def average_spectra(
    spectra: Sequence[Spectrum], weights: Sequence[float], *,
    grid: Sequence[float] | None = None,
) -> Spectrum:
    """Mix spectra using normalized nonnegative populations.

    Stick spectra retain every weighted line and label; broaden the result
    once afterwards. Continuous spectra must share an identical increasing
    grid, or the caller must supply ``grid`` to request linear interpolation
    within EVERY contributing spectrum's domain. No extrapolation, automatic
    clipping, energy alignment, or intensity normalization is performed.
    Mixing sticks with continuous curves is rejected.

    Kinds, position units, and recorded physical quantity/intensity conventions
    must agree. Missing metadata cannot establish physical compatibility:
    callers must ensure a common intensity basis and energy reference. XAS
    explicitly requires ``metadata['aligned'] = True`` on each contributor.
    Zero-weight inputs are recorded but do not constrain the mixture.
    Source metadata and populations are deep-copied into ``metadata['ensemble']``.
    """
    spectra = list(spectra)
    w = _population_weights(weights, len(spectra))
    active = [(s, weight) for s, weight in zip(spectra, w) if weight > 0]
    first = active[0][0]
    conventions = (
        "quantity", "intensity_units", "intensity_basis", "normalization",
        "normalisation", "energy_reference", "edge", "absorber_species",
        "flipx", "aligned_to_efermi", "wavelength", "wavelength_angstrom",
        "two_theta_range",
        "space", "k_weight", "convention", "phase_corrected",
        "species", "level", "method", "calc_type", "sigma_ref_ppm",
        "shift_kind", "validity", "system_class", "weighting",
    )
    for s, _ in active:
        if (s.kind, s.units, s.is_stick) != (first.kind, first.units, first.is_stick):
            raise ValueError("Spectra must have matching kind, units and is_stick.")
        x = _vector(s.positions, "positions")
        y = _vector(s.intensities, "intensities")
        if x.shape != y.shape:
            raise ValueError("positions and intensities must have matching shapes.")
        if s.labels is not None and len(s.labels) != len(x):
            raise ValueError("labels must match the number of positions.")
        for key in conventions:
            if s.metadata.get(key) != first.metadata.get(key):
                raise ValueError(f"Incompatible spectrum metadata: {key}.")
        if s.kind == "xas" and not s.metadata.get("aligned", False):
            raise ValueError("Align XAS spectra to a common reference before averaging (aligned=True).")
        if s.kind == "exafs" and (s.metadata.get("space") == "R" or s.units == "A"):
            raise ValueError("Average EXAFS chi(k) before Fourier transformation; averaging |chi(R)| loses phase.")
        if not s.is_stick and (len(x) < 2 or np.any(np.diff(x) <= 0)):
            raise ValueError("Continuous positions must be strictly increasing with at least two points.")

    labels = None
    if first.is_stick:
        if grid is not None:
            raise ValueError("grid applies to continuous spectra; broaden the averaged sticks afterwards.")
        positions = np.concatenate([s.positions for s, _ in active])
        intensities = np.concatenate([s.intensities * weight for s, weight in active])
        order = np.argsort(positions, kind="stable")
        positions, intensities = positions[order], intensities[order]
        if any(s.labels is not None for s, _ in active):
            raw_labels = [label for s, _ in active for label in (
                s.labels if s.labels is not None else [""] * len(s.positions)
            )]
            labels = [raw_labels[i] for i in order]
    else:
        if grid is None:
            if any(not np.array_equal(s.positions, first.positions) for s, _ in active):
                raise ValueError("Continuous grids differ; provide an explicit common grid.")
            positions = first.positions.copy()
        else:
            positions = _vector(grid, "grid").copy()
            if len(positions) < 2 or np.any(np.diff(positions) <= 0):
                raise ValueError("grid must be strictly increasing with at least two points.")
        intensities = np.zeros_like(positions)
        for s, weight in active:
            if positions[0] < s.positions[0] or positions[-1] > s.positions[-1]:
                raise ValueError("grid extends outside a contributing spectrum; extrapolation is not allowed.")
            intensities += weight * np.interp(positions, s.positions, s.intensities)

    # Do not label an ensemble with the first member's defect, charge or engine.
    metadata = {key: deepcopy(first.metadata[key]) for key in conventions if key in first.metadata}
    if all(s.metadata.get("aligned") for s, _ in active):
        metadata["aligned"] = True
    metadata["ensemble"] = {
        "weights": w.tolist(), "weighting": "explicit_populations",
        "interpolation": "linear" if grid is not None else None,
        "sources": [deepcopy(s.metadata) for s in spectra],
    }
    return Spectrum(positions, intensities, kind=first.kind, units=first.units,
                    is_stick=first.is_stick, labels=labels, metadata=metadata)


def thermal_average_spectra(
    spectra: Sequence[Spectrum], energies_eV: Sequence[float], temperature: float, *,
    degeneracies: Sequence[float] | None = None, grid: Sequence[float] | None = None,
) -> Spectrum:
    """Average comparable configurations using total-energy Boltzmann weights.

    See :func:`boltzmann_weights` for the physical restrictions and
    :func:`average_spectra` for intensity and grid conventions.
    """
    weights = boltzmann_weights(energies_eV, temperature, degeneracies=degeneracies)
    result = average_spectra(spectra, weights, grid=grid)
    result.metadata["ensemble"].update(
        weighting="boltzmann", energies_eV=np.asarray(energies_eV, dtype=float).tolist(),
        temperature_K=float(temperature),
        degeneracies=(np.ones(len(weights)) if degeneracies is None else
                      np.asarray(degeneracies, dtype=float)).tolist(),
        energy_basis="total_per_configuration",
    )
    return result
