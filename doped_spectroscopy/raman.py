"""Raman spectra via the finite-difference workflow (Phonopy-Spectroscopy).

VASP has no direct Raman-tensor output; the standard route is:

1. Gamma-point phonons of the (defect) supercell -> eigendisplacements.
2. For each Raman-candidate mode, displace the structure by ±ΔQ along the
   eigendisplacement and compute the dielectric tensor at each displaced
   geometry (``raman_dielectric_incar``, LEPSILON — or LCALCEPS for hybrids).
3. Raman activity tensor of mode j:  α'_j = V/(4π) · d(eps)/dQ_j by central
   differences; scalar-average for powder spectra, or keep the full tensor
   for polarised/oriented spectra.

Phonopy-Spectroscopy implements steps 2-3 (``phonopy-raman`` with run modes
``raman_disp`` / ``raman_read`` / ``raman_postproc``). To keep this package
MIT-licensed, we *call* it rather than vendor it: install your fork
separately and this module shells out / imports it if available.

Defect-specific design decisions to make together
-------------------------------------------------
- Mode selection: a low-symmetry defect cell can have hundreds of modes; a
  practical filter is by frequency window and/or projection onto the defect
  neighbourhood (localisation ratio), rather than doing every mode.
- Cost control: each mode costs 2 dielectric-tensor calculations in the full
  supercell. Budget accordingly (this is the expensive spectroscopy here).
"""

from __future__ import annotations

import importlib.util
import shutil

__all__ = ["phonopy_spectroscopy_available", "require_phonopy_spectroscopy"]


def phonopy_spectroscopy_available() -> bool:
    """True if the Phonopy-Spectroscopy module or its CLI scripts are found."""
    if importlib.util.find_spec("spectroscopy") is not None:
        return True
    return shutil.which("phonopy-raman") is not None


def require_phonopy_spectroscopy() -> None:
    if not phonopy_spectroscopy_available():
        raise ImportError(
            "Phonopy-Spectroscopy is required for Raman workflows but was "
            "not found. Install your fork, e.g.:\n"
            "  git clone https://github.com/alex-manche/Phonopy-Spectroscopy\n"
            "  pip install -e Phonopy-Spectroscopy\n"
            "(kept as an external dependency for licence separation — see "
            "pyproject.toml)"
        )


# TODO(next session): thin wrappers around the 'spectroscopy' library:
#   - generate_raman_displacements(structure, phonon_modes, step, mode_filter)
#   - collect_dielectric_tensors(dirs) -> d(eps)/dQ
#   - raman_spectrum(...) -> core.Spectrum (scalar-averaged + full tensors in
#     metadata for polarised spectra)
