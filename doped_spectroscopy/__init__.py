"""doped-spectroscopy: simulated IR/Raman/NMR/XAS/XPS/UV-Vis-EELS/valence-
band photoemission (UPS/XPS/HAXPES via Galore) of doped solids (VASP
6.6+), built to interoperate with doped
(https://github.com/SMTG-Bham/doped)."""

__version__ = "0.0.1"

from .core import Spectrum
from .plotting import plot_comparison
from .report import analyse_defect
from .windows import default_broadening_fwhm, interesting_windows
