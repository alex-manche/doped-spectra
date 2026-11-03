"""Frequency-dependent dielectric function parsing, shared by every
technique that needs one -- factored out here so there is exactly **one**
implementation, not several that could quietly drift apart.

Two techniques currently need this:

- ``xas.py``'s supercell core-hole (SCH) method: the ICORELEVEL=2 OUTCAR
  writes the same ``"frequency dependent {IMAGINARY,REAL} DIELECTRIC
  FUNCTION"`` block as a plain LOPTICS run (VASP wiki, "Supercell
  core-hole calculations" tutorial), used there for the isotropic
  imaginary-part intensity of each absorber site's spectrum.
- ``optical.py``'s UV-Vis absorption/reflectivity/EELS: the same block
  from a dedicated LOPTICS run, used for the full real+imaginary tensor
  the alpha/EELS/R formulas are derived from.

Both call ``read_frequency_dependent_dielectric_function`` below; neither
re-implements the OUTCAR parsing itself (see
``tests/test_optical.py``'s non-duplication check, which monkeypatches
this module's function and asserts both callers actually go through it).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "DielectricTensorData",
    "read_frequency_dependent_dielectric_function",
    "isotropic_average",
]


@dataclass
class DielectricTensorData:
    """Raw parsed output: the complex dielectric tensor on an energy grid.

    ``eps`` is complex, shape ``(nE, 3, 3)`` -- ``eps.real``/``eps.imag``
    give the usual eps1/eps2 tensors. No isotropic averaging or downstream
    physics (alpha/EELS/R/...) happens here; see ``isotropic_average``
    below for the one bit of postprocessing common to every caller, and
    ``optical.py`` for everything technique-specific.
    """

    energies_eV: np.ndarray
    eps: np.ndarray


def read_frequency_dependent_dielectric_function(
    outcar_path: str | Path, allow_unconverged: bool = False,
) -> DielectricTensorData:
    """Parse the OUTCAR ``"frequency dependent IMAGINARY/REAL DIELECTRIC
    FUNCTION (independent particle, no local field effects)"`` blocks
    (LOPTICS output; also written -- same physics, same format -- by an
    ICORELEVEL=2 supercell core-hole calculation, see ``xas.py``) via
    ``pymatgen.io.vasp.outputs.Outcar.read_freq_dielectric``, rather than
    a hand-rolled parser: this is the *general* LOPTICS dielectric-
    function block, and pymatgen's own parser handles it already (see
    ``optical.py``'s module docstring for the synthetic-OUTCAR checks run
    against it during development).

    Uses ``_outcar.load_outcar_for_reading`` rather than a bare
    ``Outcar(outcar_path)`` -- see that module's docstring for why a plain
    construction is not safe here (pymatgen's own eager, unrelated
    ``__init__`` parse can crash on a block this function never asked
    about).

    A run whose SCF stopped at NELM short of EDIFF is refused: VASP exits
    normally then, and its dielectric function is that of an unfinished
    density. ``allow_unconverged=True`` reads it anyway, with a warning
    (``_convergence.py``). The second stage of a two-stage optical run
    (ALGO = Exact, NELM = 1) is one step by design and passes; its stage-1
    ground state, kept beside it as ``*.stage1``, is checked instead.
    """
    from ._convergence import require_scf_converged, scf_gate
    from ._outcar import load_outcar_for_reading

    with scf_gate(allow_unconverged):
        require_scf_converged([outcar_path], "dielectric-function runs")
    outcar = load_outcar_for_reading(outcar_path)
    outcar.read_freq_dielectric()
    energies = np.asarray(outcar.dielectric_energies, dtype=float)
    eps = np.asarray(outcar.dielectric_tensor_function, dtype=complex)
    if energies.size == 0:
        raise ValueError(
            f"No dielectric-function block found in {outcar_path} -- was "
            "this a LOPTICS=.TRUE. (or ICORELEVEL=2/CH_LSPEC=.TRUE.) "
            "calculation?"
        )
    return DielectricTensorData(energies_eV=energies, eps=eps)


def isotropic_average(eps: np.ndarray) -> np.ndarray:
    """Trace average ``(xx + yy + zz) / 3`` of a ``(..., 3, 3)`` tensor
    array -- the standard powder/polycrystalline isotropic approximation
    used throughout this package (``xas.py``, ``optical.py``) in place of
    the full orientation-dependent tensor."""
    return np.trace(eps, axis1=-2, axis2=-1) / 3.0
