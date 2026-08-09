"""NMR: chemical shieldings (LCHIMAG) and EFG/quadrupolar parameters (LEFG).

Defect angle: the dopant perturbs the shieldings of its neighbours shell by
shell — plotting isotropic shift vs distance-to-defect is often more telling
than a simulated lineshape at first. Shifts require a reference compound
computed at identical settings (sigma_ref - sigma_iso).

Parsing note: pymatgen has partial support for LCHIMAG output; a robust
OUTCAR regex parser is kept here so we control exactly which table is read
(VASP prints both 'UNSYMMETRIZED' and symmetrized tensors).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .core import Spectrum

__all__ = ["parse_isotropic_shieldings", "nmr_stick_spectrum"]

_SHIELDING_HEADER = re.compile(
    r"CSA tensor|SYMMETRIZED TENSORS|Absolute Chemical Shift tensors"
)


def parse_isotropic_shieldings(outcar_path: str | Path) -> np.ndarray:
    """Parse per-atom isotropic chemical shieldings (ppm) from an OUTCAR of a
    LCHIMAG=.TRUE. calculation.

    Returns an array (natoms,) in POSCAR order.

    Implementation is deliberately conservative: it looks for the final
    'Absolute Chemical Shift tensors' block; adjust the regexes to your VASP
    6.6.x output format on first use (add the OUTCAR to tests/data!).
    """
    text = Path(outcar_path).read_text(errors="ignore")
    if not _SHIELDING_HEADER.search(text):
        raise ValueError(
            f"No chemical-shift block found in {outcar_path} — was this a "
            "LCHIMAG=.TRUE. calculation?"
        )
    # TODO(first real OUTCAR): finalise block parsing. Placeholder pattern for
    # lines like: '  1  <sigma_iso>  ...' inside the shift-tensor table.
    raise NotImplementedError(
        "Finalise against a real VASP 6.6.1 LCHIMAG OUTCAR (add it to "
        "tests/data/ so this stays pinned to the actual format)."
    )


def nmr_stick_spectrum(
    shieldings_ppm: np.ndarray,
    site_indices: list[int],
    sigma_ref: float,
    metadata: dict | None = None,
) -> Spectrum:
    """Turn isotropic shieldings into a stick spectrum of shifts
    (delta = sigma_ref - sigma_iso) for the selected sites, unit intensity
    per site (multiplicity weighting can be applied via repetition)."""
    sh = np.asarray(shieldings_ppm, dtype=float)[site_indices]
    return Spectrum(
        positions=sigma_ref - sh,
        intensities=np.ones_like(sh),
        kind="nmr",
        units="ppm",
        metadata={"technique": "NMR", "sigma_ref": sigma_ref, **(metadata or {})},
    )
