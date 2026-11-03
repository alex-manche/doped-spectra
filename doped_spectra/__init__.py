"""doped-spectra: simulated IR/Raman/NMR/XAS/XPS/UV-Vis-EELS/valence-
band photoemission (UPS/XPS/HAXPES via Galore) of doped solids, plus
transient absorption (PyTASER's method, with defects in the dilute limit),
from VASP 6.6+, built to interoperate with doped
(https://github.com/SMTG-Bham/doped)."""

from ._code_identity import package_version as _package_version

# The installed distribution's version only when the import resolved to it:
# a tree imported ahead of it (PYTHONPATH, a git archive) is not that version,
# and nor is a source tree that was never installed (_code_identity.py).
__version__ = _package_version()

from .core import Spectrum
from .plotting import plot_comparison
from .report import analyse_defect
from .windows import default_broadening_fwhm, interesting_windows
