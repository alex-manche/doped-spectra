"""Compatibility imports; engine I/O now lives in :mod:`doped_spectra.backends.feff`."""

from .backends.feff import (
    COREHOLE_CHOICES,
    SPECTRUM_CHOICES,
    normalise_corehole,
    write_feff_input,
    read_xmu_spectrum,
    read_chi_spectrum,
    chi_source,
)

__all__ = ['COREHOLE_CHOICES', 'SPECTRUM_CHOICES', 'normalise_corehole', 'write_feff_input', 'read_xmu_spectrum', 'read_chi_spectrum', 'chi_source']
