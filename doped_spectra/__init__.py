"""doped-spectra: simulated IR/Raman/NMR/XAS/XPS/UV-Vis-EELS/valence-
band photoemission (UPS/XPS/HAXPES via Galore) of doped solids, plus
transient absorption (PyTASER's method, with defects in the dilute limit),
from VASP 6.6+, built to interoperate with doped
(https://github.com/SMTG-Bham/doped)."""

from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("doped-spectra")
except PackageNotFoundError:  # a source tree that was never installed
    __version__ = "0.0.0+unknown"

from .core import Spectrum
from .ensemble import average_spectra, boltzmann_weights, thermal_average_spectra
from .plotting import plot_comparison
from .report import analyse_defect
from .windows import default_broadening_fwhm, interesting_windows
