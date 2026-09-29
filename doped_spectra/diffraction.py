"""Opt-in powder XRD from structures, using pymatgen's scattering model."""

from __future__ import annotations

import numpy as np
from pymatgen.core import Structure

from .core import Spectrum

__all__ = ["xrd_spectrum"]


def xrd_spectrum(
    structure: Structure, *, wavelength: str | float = "CuKa",
    two_theta_range: tuple[float, float] = (5.0, 90.0),
    debye_waller_factors: dict[str, float] | None = None,
) -> Spectrum:
    """Return powder Bragg sticks on a 2-theta axis in degrees.

    Uses pymatgen with ``scaled=False`` and no symmetry refinement, then
    divides intensities by cell volume squared so equivalent supercell
    representations have the same scale. This is a relative scattering
    intensity per crystal volume, not an absolute cross section or a phase
    fraction calibration. No per-pattern peak normalization is performed;
    average comparable configurations first and normalize for display last.

    Thermal factors may be supplied as pymatgen's element -> B (angstrom^2)
    mapping. This static Bragg model does not describe diffuse scattering,
    experimental PDF, crystallite sizes, texture, or instrument broadening.
    Import/calculation is opt-in; no PEARS, dynasor or SOAP dependency is used.
    """
    from pymatgen.analysis.diffraction.xrd import XRDCalculator

    bounds = np.asarray(two_theta_range, dtype=float)
    if bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or not 0 < bounds[0] < bounds[1] < 180:
        raise ValueError("two_theta_range must satisfy 0 < lower < upper < 180 degrees.")
    if not len(structure) or not structure.is_ordered or not all(structure.lattice.pbc):
        raise ValueError("An ordered, non-empty, 3D-periodic structure is required.")
    if not np.isfinite(structure.volume) or structure.volume <= 0:
        raise ValueError("Structure volume must be finite and positive.")
    if not isinstance(wavelength, str) and (not np.isfinite(wavelength) or wavelength <= 0):
        raise ValueError("wavelength must be positive in angstroms or a pymatgen radiation name.")
    if debye_waller_factors is not None and any(
        not np.isfinite(v) or v < 0 for v in debye_waller_factors.values()
    ):
        raise ValueError("Debye-Waller factors must be finite and nonnegative.")
    calc = XRDCalculator(wavelength=wavelength, symprec=0,
                         debye_waller_factors=debye_waller_factors)
    pattern = calc.get_pattern(structure, scaled=False, two_theta_range=tuple(bounds))
    return Spectrum(
        pattern.x, pattern.y / structure.volume**2,
        kind="xrd", units="degree", is_stick=True,
        metadata={"quantity": "powder_xrd", "intensity_units": "relative",
                  "intensity_basis": "structure_factor_squared_per_volume_squared",
                  "wavelength_angstrom": float(calc.wavelength),
                  "two_theta_range": bounds.tolist(),
                  "debye_waller_factors": dict(debye_waller_factors or {}),
                  "cell_volume_A3": float(structure.volume),
                  "formula": structure.composition.formula,
                  "engine": "pymatgen.XRDCalculator", "normalization": "none"},
    )
