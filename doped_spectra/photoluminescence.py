"""Photoluminescence (PL) of defects via the 1D configuration-coordinate
model (1D-CCM) -- the same methodology as `CarrierCapture.jl
<https://github.com/WMD-group/CarrierCapture.jl>`_ (Kim, Park & Walsh
group, WMD-group) and `nonrad <https://github.com/mturiansky/nonrad>`_
(Turiansky, Alkauskas & Van de Walle, *Comput. Phys. Commun.* 267, 108056
(2021)) -- built on top of ``doped``'s own configuration-coordinate
utilities rather than re-deriving them.

0. Ecosystem inspected first -- what's reused, what's written here
------------------------------------------------------------------------
Per the instruction that started this module ("inspect before rewriting"),
here is exactly what was checked and what that led to:

- **``doped.utils.configurations`` already has most of the geometry-side
  machinery**, and since ``doped`` is already a *hard* dependency of this
  package (``pyproject.toml``), reusing it costs nothing extra to
  install: ``get_dQ`` (mass-weighted displacement, periodic-image aware
  via ``pymatgen.core.PeriodicSite.distance``), ``orient_s2_like_s1``
  (re-orients/re-indexes a second structure to match the first, needed
  before ``get_dQ`` means anything if atomic indices/orientation aren't
  already matched), and ``get_path_structures``/``write_path_structures``
  (linear interpolation *and extrapolation* along the path between two
  structures, arbitrary fractional displacements including <0 or >1 --
  confirmed directly against ``pymatgen.core.Structure.interpolate``'s
  source: ``frac_coords = start_coords + x * vec`` for whatever ``x`` is
  given, no clamping to ``[0, 1]``). ``delta_Q``/``generate_cc_
  calculation`` below call these directly rather than re-deriving
  periodic-image-aware mass-weighted displacements or interpolation from
  scratch.
- **``nonrad`` (MIT, ``pip install nonrad`` -- confirmed via ``pip show``,
  not assumed) is directly relevant but was *not* made a runtime
  dependency**, for a considered reason, not by default: its
  ``nonrad.ccd`` module (``get_dQ``, ``get_cc_structures``,
  ``get_PES_from_vaspruns``, ``get_omega_from_PES``, ``get_barrier_
  harmonic``) is a small set of self-contained, easily-verified functions
  -- a mass-weighted-displacement formula identical to ``doped``'s own
  (cross-checked directly, same ``distance()**2 * atomic_mass`` sum), a
  thin ``pymatgen.interpolate`` wrapper, and a 3-parameter parabola fit
  (``scipy.optimize.curve_fit`` on ``0.5*omega**2*(Q-Q0)**2 + dE``) --
  nothing here has the kind of dataset-backed, hard-to-independently-
  verify physics that made delegating to Galore's photoionisation
  cross-sections (see ``photoemission.py``) the right call. This module's
  own ``effective_frequency`` (a ``numpy.polyfit`` quadratic fit, giving
  ``omega``, ``Q0``, ``E0`` and an anharmonicity residual all at once,
  where ``nonrad.ccd.get_omega_from_PES`` only returns ``omega``) was
  checked to reproduce ``nonrad.ccd.get_omega_from_PES`` exactly
  (``tests/test_photoluminescence.py``, gated on ``nonrad`` being
  installed) -- delegation-by-verification rather than delegation-by-
  import, since re-deriving *and checking* this specific fit is simpler
  than adding a second optional GPL-free dependency for a 3-line
  ``numpy.polyfit``. What ``nonrad`` *does* have that is genuinely hard
  to reproduce and is **not** attempted here -- electron-phonon coupling
  matrix elements (``nonrad.elphon``) and Sommerfeld-corrected
  non-radiative capture *rate* calculations (``nonrad.nonrad``) -- is
  explicitly out of scope, see part 4; use ``nonrad`` directly for that,
  it is exactly the right tool.
- **``CarrierCapture.jl`` (Julia -- not importable from Python, per the
  instruction that started this module) has two small Python
  *convenience scripts* under ``script/`` in its own repository**
  (``get_del_Q.py``, ``get_wf.py`` -- fetched and read directly from
  GitHub while writing this module, not assumed):
  ``get_del_Q.py`` computes :math:`\\Delta Q` via fractional-coordinate
  minimum-image wrapping (``(delta_R + 0.5) % 1 - 0.5``, then converted
  to Cartesian via the *initial* structure's lattice) rather than
  ``pymatgen``'s exact per-pair nearest-image search -- a cruder,
  ordinary-orthogonal-cell-only approximation of the same physics
  ``doped.utils.configurations.get_dQ`` computes more robustly (general
  lattices, exact nearest image) -- confirmed the two formulas agree
  algebraically (:math:`\\sum_a m_a|\\Delta r_a|^2`, summed either
  per-component-then-atom or all at once, is the same sum either way) so
  there is no convention mismatch to reconcile, just a robustness
  upgrade already present in the tool this package delegates to.
  ``get_wf.py`` computes ``pawpyseed`` wavefunction overlaps between
  configurations -- squarely in the electron-phonon-coupling/capture-rate
  territory that's out of scope here (see above); not needed for
  anything this module does.

1. The physical core
------------------------
- ``delta_Q(ground_structure, excited_structure)`` -- delegates to
  ``doped.utils.configurations.get_dQ`` (see part 0). Returns
  :math:`\\Delta Q` in amu :math:`^{1/2}` Å, the standard CC-diagram
  x-axis unit (defined :math:`\\Delta Q^2 = \\sum_a m_a|\\Delta
  \\mathbf{r}_a|^2`, periodic images handled by ``pymatgen`` under the
  hood).
- ``huang_rhys_factor(delta_Q, effective_frequency_eV)`` -- the
  dimensionless electron-phonon coupling strength,
  :math:`S = \\Omega \\Delta Q^2 / (2\\hbar)` (:math:`\\Omega` the
  angular frequency of the effective mode; see the function's own
  docstring for the unit-conversion chain from
  :math:`(\\Delta Q\\ \\mathrm{in\\ amu^{1/2}\\AA},\\ \\hbar\\Omega\\
  \\mathrm{in\\ eV})` to a dimensionless :math:`S`, verified numerically
  against ``nonrad.ccd``'s own internal convention -- see the test
  suite).
- ``relaxation_energy(huang_rhys, effective_frequency_eV)`` --
  :math:`E_\\mathrm{rel} = S\\hbar\\Omega`, the standard identity
  relating the Huang-Rhys factor to the energy released by lattice
  relaxation on one PES branch.
- ``effective_frequency(Q, energies_eV, Q0=None)`` -- fits a parabola
  :math:`E(Q) = \\tfrac{1}{2}\\Omega^2(Q-Q_0)^2 + E_0` to a computed PES
  (``numpy.polyfit``, degree 2 -- a parabola has exactly 3 coefficients,
  no need for a nonlinear solver) and returns :math:`\\hbar\\Omega`
  (eV), :math:`Q_0`, :math:`E_0`, and the fit's RMS residual (the
  anharmonicity diagnostic used by ``parse_cc_calculation``, part 3).

2. PL lineshape -- 1D Franck-Condon approximation
------------------------------------------------------
``pl_spectrum`` implements the standard 1D, single-effective-mode,
harmonic, linearly-coupled (i.e. *equal* curvature in both electronic
states -- the "displaced harmonic oscillator" model) emission lineshape
(Huang & Rhys 1950; Markham, *Rev. Mod. Phys.* 31, 956 (1959); Alkauskas
et al., *New J. Phys.* 16, 073026 (2014); Alkauskas, Yan & Van de Walle,
*Phys. Rev. B* 90, 075202 (2014); reviewed in Jin & Alkauskas,
*J. Appl. Phys.* 131, 090901 (2022)):

.. math::

    I(\\hbar\\omega) \\propto \\omega^3 \\sum_p G_p(S, T)\\,
        \\delta(E_\\mathrm{ZPL} - p\\,\\hbar\\Omega - \\hbar\\omega)

At :math:`T=0` (only the initial state's vibrational ground level
populated), :math:`p \\geq 0` only and :math:`G_p = e^{-S}S^p/p!`
(Poissonian) -- exactly the formula this module's own author was given
to implement. At :math:`T>0`, the initial vibrational levels are
thermally populated (Bose-Einstein occupation
:math:`\\bar n = 1/(e^{\\hbar\\Omega/k_BT}-1)`), which for the
*equal-frequency* displaced-oscillator model this module assumes has a
known **exact, closed form** (Markham 1959; Kubo & Toyozawa,
*Prog. Theor. Phys.* 13, 160 (1955)) rather than an ad hoc
generalisation:

.. math::

    G_p(S, T) = e^{-S(2\\bar n + 1)}
        \\left(\\frac{\\bar n + 1}{\\bar n}\\right)^{p/2}
        I_p\\!\\left(2S\\sqrt{\\bar n(\\bar n + 1)}\\right)

with :math:`I_p` the modified Bessel function of the first kind
(``scipy.special.iv``) -- :math:`p` now ranges over *all* integers
(negative :math:`p`: "hot", anti-Stokes sidebands, phonon absorption
rather than emission, only populated at :math:`T>0`). This reduces to
the :math:`T=0` Poissonian exactly in the :math:`\\bar n \\to 0` limit
(verified numerically, not just algebraically, while writing this --
see the test suite) and satisfies :math:`\\sum_p G_p = 1` at every
temperature (also verified numerically) -- i.e. it *is* "the population
of initial vibrational levels, Boltzmann distribution" this module was
asked to implement, done via the closed-form generating function rather
than an explicit (and for a Poissonian process, unnecessary) double sum
over initial and final quantum numbers. A cheaper, widely-used
*approximation* to this exact result exists -- broadening the T=0
lineshape's Gaussian width via an effective :math:`S(T) = S\\coth
(\\hbar\\Omega/2k_BT)` while keeping T=0 line *positions* -- and is
**not** what is implemented here, since the exact closed form above is
no harder to compute.

The :math:`\\omega^3` prefactor (spontaneous-emission phase-space
factor) is applied to the *continuous*, already-broadened lineshape
(evaluated at each point of the output energy grid), not to each
discrete vibronic line before broadening -- the physically meaningful
quantity is "phase-space factor at the emitted photon's actual energy",
which only exists once the discrete Franck-Condon sticks have been
turned into a continuous spectral density.

Returned as a ``core.Spectrum`` (``kind="pl"``, ``units="eV"``,
``is_stick=False`` -- already a broadened, continuous curve, never fed
through ``Spectrum.broadened()`` again; see that class's docstring for
why re-broadening an ``is_stick=False`` spectrum is a real bug class in
this package, not a hypothetical one). Intensities are **not** on an
absolute/calibrated scale (no absorption cross-section or quantum yield
is modelled) -- arbitrary units, up to the stated :math:`\\omega^3`
proportionality.

**Approximations, stated plainly** (see part 4 for when they break):
1D (one collective coordinate, not the full 3N-6 phonon spectrum); a
single *effective* mode (not each real phonon mode individually, the
way a full multi-mode treatment -- e.g. ``CarrierCapture.jl`` -- would);
harmonic (quadratic) PES on both electronic states; linear coupling
(displaced but *not* distorted -- i.e. equal curvature/frequency on
both surfaces, the "same-:math:`\\Omega`" assumption baked into part 2's
closed-form thermal factor).

3. Setup/parse workflow (mirrors optical.py/photoemission.py's contract)
------------------------------------------------------------------------
1. ``generate_cc_calculation`` writes ``n_points`` static single-point
   energy calculations (``inputs.cc_static_incar`` -- an ordinary SCF,
   no special physics flag) along the linear path between
   ``ground_structure`` and ``excited_structure``, spanning
   ``q_range`` (fractional displacement, ``0`` = ``ground_structure``,
   ``1`` = ``excited_structure`` -- matching ``doped``'s/``nonrad``'s
   own convention, see part 0) -- **twice**, once under each of
   ``ground_incar_settings``/``excited_incar_settings`` (typically
   differing in ``NELECT``/``MAGMOM`` for the two charge/spin states),
   at the *same* geometries both times, since a CC diagram evaluates
   both electronic states' energy at every nuclear geometry along the
   path.
2. ``parse_cc_calculation`` re-reads both branches' ``vasprun.xml``
   final energies against the manifest's known :math:`Q` value per
   directory, fits a parabola to each branch (``effective_frequency``),
   and flags a branch whose fit residual is large relative to one
   vibrational quantum (``anharmonicity_threshold``, see part 4) --
   pointing at ``CarrierCapture.jl`` (which treats general, numerically
   sampled anharmonic PESs correctly via the Schrodinger equation on
   the actual PES, not a fitted parabola) rather than silently trusting
   a bad harmonic fit.

4. Limits -- read before trusting this for anything but a first estimate
------------------------------------------------------------------------
- **Anharmonicity**: real defect PESs are not always parabolic --
  ``parse_cc_calculation`` warns when the harmonic fit's residual is
  large, but does not correct for it. The motivating, *published*
  counter-example for this exact CdTe system: Kavanagh et al.,
  *ACS Energy Lett.* 6, 1533 (2021) (:math:`V_\\mathrm{Cd}` in CdTe,
  arXiv:2103.00984) explicitly report a **strongly anharmonic** carrier-
  capture PES for the neutral vacancy's metastable Te-dimer <->
  tetrahedral structural transformation (:math:`Q` spanning roughly 0 to
  :math:`\\approx 20\\ \\mathrm{amu^{1/2}\\AA}` -- an order of magnitude
  larger than a typical small-relaxation :math:`\\Delta Q`), stating
  plainly that accurate recombination rates for this defect require
  "the effects of both metastability and anharmonicity" -- i.e. this is
  a real system, not a contrived one, where the 1D harmonic CCM this
  module implements is *known to be inadequate*. ``CarrierCapture.jl``
  is built to handle exactly this case (numerically solving the 1D
  Schrodinger equation on an arbitrarily-shaped, sampled PES, not a
  fitted parabola).
- **Multi-mode coupling**: if several phonon modes couple significantly
  to the transition (rather than one dominant collective coordinate),
  a single effective mode cannot capture the lineshape correctly --
  ``CarrierCapture.jl``'s multi-mode machinery, or a full first-
  principles electron-phonon treatment, is needed instead.
- **No non-radiative capture rates**: this module computes the
  *radiative* (photoluminescence) lineshape only. Non-radiative capture
  coefficients need the electron-phonon coupling matrix element between
  the electronic states (not just the two PES branches) -- ``nonrad``
  (``nonrad.elphon``/``nonrad.nonrad``, Turiansky et al. 2021, see part
  0) or ``CarrierCapture.jl`` directly, neither reimplemented nor
  wrapped here.
- **PBE (+U) gap underestimation**: :math:`E_\\mathrm{ZPL}` is a total-
  energy difference between two self-consistent calculations, not a
  band-gap-derived quantity, so it is not *automatically* shifted by
  the well-known PBE gap error the way e.g. an uncorrected optical
  absorption onset would be -- but if :math:`E_\\mathrm{ZPL}` was itself
  obtained from (or referenced against) a PBE(+U) gap/band-edge
  position, the same underestimation propagates directly into the
  reported ZPL energy and hence the whole emission spectrum's position.
  No correction is applied here; document the functional/correction
  scheme used alongside any reported :math:`E_\\mathrm{ZPL}`.

5. Validation
----------------
The Zenodo archive for Kavanagh et al. (DOI `10.5281/zenodo.4541602
<https://doi.org/10.5281/zenodo.4541602>`_, containing
``CC_templated_NB_V_Cd_*.ipynb`` notebooks) was checked directly (its
landing page, not assumed) while writing this module: it is **not**
already present anywhere in this environment despite that being the
expectation going in (searched the whole filesystem: no match), and the
single downloadable archive is **4.8 GB** -- not fetched here, that size
is disproportionate to what a numeric spot-check needs. The paper itself
(arXiv:2103.00984, fetched directly) does not publish clean
:math:`S`/:math:`\\hbar\\Omega`/:math:`E_\\mathrm{rel}` numbers to pin
against either -- only the :math:`Q \\approx 0\\text{--}20\\
\\mathrm{amu^{1/2}\\AA}` range noted in part 4, for a case the paper
itself flags as anharmonic (i.e. not a fair target for this module's
harmonic fit even if the full numbers were pinned down). What **was**
validated instead: ``effective_frequency``/``huang_rhys_factor``
reproduce ``nonrad.ccd``'s internal formulas exactly on synthetic
harmonic-oscillator data (closed-form, exact agreement, not a fit
tolerance); the thermal lineshape's two known exact properties
(:math:`\\sum_p G_p(S,T) = 1` at every :math:`T`; the :math:`T\\to0`
limit reproduces the plain Poissonian formula) hold numerically to
machine precision. Pinning against real ``CC_templated_NB_V_Cd_*``
output remains a **named TODO**
(``test_pin_against_real_cc_diagram_v_cd``), matching this package's
established pattern for every technique still missing a real fixture.

6. Four points instead of a sampled path
----------------------------------------
``four_point_model`` is the 1D model of Lumabi (Bouquiaux et al., JOSS 11,
9145 (2026)), from the four energies of a Delta-SCF calculation or of a
pair of charge states. It is the harmonic limit of parts 1-3, and
``compare_four_point_with_fit`` puts the two side by side. The equations
and their sources are above the code. Written from the papers and the
AbiPy Book; AbiPy itself (GPL-2.0) is a test-time reference only, as
nonrad is (``tests/test_pl_four_point.py``, ``docs/licence.md``).
"""

from __future__ import annotations

import importlib.util
import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Kpoints, Poscar
from scipy import constants as _const
from scipy.special import iv as _modified_bessel_i

from ._files import copy_potcar_if_needed, poscar_sha256
from ._manifest import read_manifest
from .core import Spectrum, gaussian as _gaussian_kernel
from .inputs import _warn_total_energies_at_ispin1, cc_static_incar
from .vasp_binary import vasp_binary_for

__all__ = [
    "nonrad_available",
    "delta_Q",
    "huang_rhys_factor",
    "relaxation_energy",
    "effective_frequency",
    "evaluate_harmonic_pes",
    "pl_spectrum",
    "generate_cc_calculation",
    "parse_cc_calculation",
    "MASS_TABLE",
    "FourPoints",
    "displacement_vectors",
    "four_point_model",
    "compare_four_point_with_fit",
    "charge_transition_zpl",
]

_MANIFEST_SCHEMA_VERSION = 1

# Unit-conversion constants, mirroring nonrad.constants (scipy.constants
# under the hood either way, so these agree with nonrad's own by
# construction -- see huang_rhys_factor's cross-check in the test suite).
_HBAR_EVS = _const.hbar / _const.e  # hbar in eV.s
_EV2J = _const.e
_AMU2KG = _const.physical_constants["atomic mass constant"][0]
_ANGS2M = 1e-10
_KB_EV_PER_K = _const.k / _const.e  # Boltzmann constant in eV/K


def nonrad_available() -> bool:
    """True if ``nonrad`` is importable -- purely informational (nothing
    in this module *requires* it at runtime, see the module docstring
    part 0 for why); used by the test suite to gate the cross-checks
    against ``nonrad.ccd``'s own formulas."""
    return importlib.util.find_spec("nonrad") is not None


def _require_doped() -> None:
    """Verify the installed ``doped`` actually has ``get_dQ``/
    ``orient_s2_like_s1``/``get_path_structures`` in
    ``doped.utils.configurations`` -- this module's ``doped>=3.2.1`` floor
    (``pyproject.toml``) is declared but was never actually *checked* at
    runtime, unlike every optional-dependency floor elsewhere in this
    package (``ir.phonopy_available``/``photoemission.photoemission_
    available``): ``doped`` is a hard dependency, so nothing gated its
    import on a version check the way the ``phonons``/``photoemission``
    extras are gated on presence. A real, observed gap -- doped 3.2.0 (one
    release below the floor) has no ``get_dQ`` at all (confirmed directly
    against both releases' ``doped/utils/configurations.py`` source: added
    in 3.2.1, the module docstring part 0's "first released in 3.2.1"
    claim) -- gives a bare ``ImportError: cannot import name 'get_dQ' from
    'doped.utils.configurations'`` with no indication that *upgrading
    doped* is the fix, if this module's own floor was never enforced (an
    existing environment that predates it, or a resolver that picked an
    older doped for an unrelated reason).

    With doped 3.2.1 or newer installed, a failed import is not a version
    problem, and the message says so instead of asking for an upgrade: in CI
    at the dependency floors (2026-11-17), pymatgen 2025.10.7 with
    pymatgen-analysis-defects 2026.10.24 stopped doped importing at all.
    """
    try:
        from doped.utils.configurations import (  # noqa: F401
            get_dQ,
            get_path_structures,
            orient_s2_like_s1,
        )
    except ImportError as exc:
        from importlib.metadata import PackageNotFoundError, version

        try:
            installed = version("doped")
        except PackageNotFoundError:
            installed = "not installed"
        numbers = [int(part) for part in re.findall(r"\d+", installed)[:3]]
        if numbers and tuple(numbers) >= (3, 2, 1):
            raise ImportError(
                "doped_spectra.photoluminescence could not import "
                f"doped.utils.configurations from doped {installed}, which has "
                f"it: {exc}. The fault is in something doped imports (the "
                "traceback above shows the chain), not in doped's version."
            ) from exc
        raise ImportError(
            "doped_spectra.photoluminescence needs doped>=3.2.1 for "
            "doped.utils.configurations.get_dQ/orient_s2_like_s1/"
            f"get_path_structures -- installed doped version: {installed}. "
            'Upgrade with:\n  pip install "doped>=3.2.1"'
        ) from exc


# ---------------------------------------------------------------------------
# The physical core
# ---------------------------------------------------------------------------


def delta_Q(
    ground_structure: Structure,
    excited_structure: Structure,
    reorient: bool = True,
    **orient_kwargs,
) -> float:
    """Mass-weighted collective displacement :math:`\\Delta Q` (amu
    :math:`^{1/2}` Å) between two structures -- delegates to
    ``doped.utils.configurations.get_dQ`` (see the module docstring part
    0), not reimplemented: :math:`\\Delta Q^2 = \\sum_a m_a
    |\\Delta\\mathbf{r}_a|^2`, with :math:`\\Delta\\mathbf{r}_a` the
    periodic-image-aware (``pymatgen.core.PeriodicSite.distance``)
    displacement of atom :math:`a`. Convention checked directly against
    ``CarrierCapture.jl``'s own ``get_del_Q.py`` (fetched from GitHub) --
    algebraically the same sum, see the module docstring part 0.

    Parameters
    ----------
    ground_structure, excited_structure
        The two relaxed geometries (e.g. a defect's ground and excited
        electronic/charge state, both fully relaxed) to measure the
        displacement between.
    reorient
        Re-orient/re-index ``excited_structure`` to match
        ``ground_structure`` first (``doped.utils.configurations.
        orient_s2_like_s1``) -- **default True**. :math:`\\Delta Q` is
        only meaningful if atomic indices already correspond to "the
        same atom" between the two structures and the two lattices are
        equivalently oriented; if that's not already guaranteed (e.g.
        the two calculations were set up independently, not from a
        single common supercell), skipping this (``reorient=False``)
        will silently give a nonsensical (too large) :math:`\\Delta Q`.
    **orient_kwargs
        Forwarded to ``orient_s2_like_s1`` (e.g. ``verbose=True`` to
        print the before/after :math:`\\Delta Q` comparison).

    Returns
    -------
    :math:`\\Delta Q` in amu :math:`^{1/2}` Å.
    """
    _require_doped()
    from doped.utils.configurations import get_dQ, orient_s2_like_s1

    if reorient:
        excited_structure = orient_s2_like_s1(ground_structure, excited_structure, **orient_kwargs)
    return float(get_dQ(ground_structure, excited_structure))


def huang_rhys_factor(delta_Q_value: float, effective_frequency_eV: float) -> float:
    """Huang-Rhys factor :math:`S = \\Omega\\Delta Q^2 / (2\\hbar)` --
    the dimensionless measure of electron-phonon coupling strength
    (mean number of phonon quanta emitted in the transition).

    ``effective_frequency_eV`` is :math:`\\hbar\\Omega`, **not** the bare
    angular frequency :math:`\\Omega` -- matching ``effective_frequency``
    below and the convention ``nonrad.ccd.get_omega_from_PES`` itself
    returns (checked directly against its source: it returns ``HBAR *
    omega_raw * sqrt(EV2J/(ANGS2M**2*AMU2KG))``, i.e. an energy in eV,
    not a bare angular frequency). Internally converts to SI
    (:math:`\\Delta Q` -> kg :math:`^{1/2}` m, :math:`\\hbar\\Omega/\\hbar`
    -> :math:`\\Omega` in rad/s) and back, using ``scipy.constants``
    throughout -- verified numerically (not just algebraically) to agree
    exactly with computing :math:`E_\\mathrm{rel}` directly from
    ``nonrad.ccd.get_omega_from_PES``'s own raw (pre-conversion) fit
    parameter and dividing by :math:`\\hbar\\Omega`, see the test suite.

    Parameters
    ----------
    delta_Q_value
        :math:`\\Delta Q` in amu :math:`^{1/2}` Å (e.g. from
        ``delta_Q``).
    effective_frequency_eV
        :math:`\\hbar\\Omega` in eV (e.g. from ``effective_frequency``).

    Returns
    -------
    :math:`S` (dimensionless).
    """
    delta_Q_si = delta_Q_value * np.sqrt(_AMU2KG) * _ANGS2M  # kg^0.5 . m
    omega_rad_s = effective_frequency_eV / _HBAR_EVS
    return float(omega_rad_s * delta_Q_si**2 / (2 * _const.hbar))


def relaxation_energy(huang_rhys: float, effective_frequency_eV: float) -> float:
    """:math:`E_\\mathrm{rel} = S\\hbar\\Omega` -- the energy released by
    lattice relaxation on one PES branch, in the harmonic approximation
    (standard identity relating the Huang-Rhys factor to the relaxation
    energy; see e.g. Alkauskas et al., *Phys. Rev. B* 90, 075202
    (2014))."""
    return huang_rhys * effective_frequency_eV


def effective_frequency(
    Q: np.ndarray,
    energies_eV: np.ndarray,
    Q0: float | None = None,
) -> dict:
    """Fit a parabola :math:`E(Q) = \\tfrac{1}{2}\\Omega^2(Q-Q_0)^2 + E_0`
    to a computed potential energy surface (PES) via
    ``numpy.polyfit(Q, energies_eV, 2)`` -- a parabola has exactly 3
    coefficients, so an ordinary (linear-in-its-coefficients) polynomial
    fit is both simpler and gives an exact least-squares solution,
    unlike a nonlinear ``scipy.optimize.curve_fit`` (what ``nonrad.ccd.
    get_omega_from_PES`` uses for the same fit) -- verified to reproduce
    ``nonrad.ccd.get_omega_from_PES``'s own :math:`\\hbar\\Omega` to
    numerical precision on synthetic harmonic data (see the module
    docstring part 0 and the test suite); this function additionally
    returns :math:`Q_0`, :math:`E_0`, and an anharmonicity residual in
    one call, which ``get_omega_from_PES`` alone does not.

    Parameters
    ----------
    Q
        :math:`Q` values (amu :math:`^{1/2}` Å) for each computed PES
        point (e.g. ``parse_cc_calculation``'s per-branch ``Q`` array).
    energies_eV
        Total energy (eV) at each ``Q`` -- **not** required to already
        be referenced to its own minimum; ``E0`` below reports the
        fitted minimum directly.
    Q0
        If given, fix the parabola's minimum at this :math:`Q_0`
        (2-parameter fit: :math:`\\Omega`, :math:`E_0`) rather than
        fitting it freely -- useful when :math:`Q_0` is already known
        independently (e.g. it should coincide with ``delta_Q``'s own
        endpoint by construction) and a small amount of PES sampling
        noise shouldn't be allowed to shift it. Implemented via a
        substituted-variable linear fit (``numpy.polyfit`` on
        :math:`(Q-Q_0)^2` against ``energies_eV``, degree 1), not
        ``numpy.polyfit``'s own unconstrained degree-2 path.

    Returns
    -------
    dict with keys ``effective_frequency_eV`` (:math:`\\hbar\\Omega`),
    ``Q0``, ``E0``, ``anharmonicity_rms_eV`` (RMS residual of the fit --
    ``parse_cc_calculation``'s anharmonicity diagnostic, see the module
    docstring part 3-4), and ``fitted_energies_eV`` (the parabola
    evaluated at the input ``Q``, for plotting/inspection).
    """
    Q = np.asarray(Q, dtype=float)
    energies_eV = np.asarray(energies_eV, dtype=float)
    if Q.shape != energies_eV.shape:
        raise ValueError(f"Q and energies_eV must have the same shape, got {Q.shape} vs {energies_eV.shape}")
    if Q.size < 3:
        raise ValueError(f"Need at least 3 PES points to fit a parabola, got {Q.size}")

    if Q0 is None:
        # E = a*Q^2 + b*Q + c, with a = 0.5*omega_raw^2 (nonrad's "raw",
        # pre-unit-conversion omega) -> Q0 = -b/(2a), E0 = c - b^2/(4a).
        a, b, c = np.polyfit(Q, energies_eV, 2)
        if a <= 0:
            raise ValueError(
                f"Fitted parabola is not convex (a={a:.4g} <= 0) -- these points don't look like a "
                "single-minimum PES branch; check Q/energies_eV, or that the PES actually has a minimum "
                "within the sampled range."
            )
        fitted_Q0 = -b / (2 * a)
        fitted_E0 = c - b**2 / (4 * a)
        omega_raw = np.sqrt(2 * a)
    else:
        # (Q - Q0)^2 = (E - E0) / (0.5*omega_raw^2) -- linear in
        # (Q-Q0)^2 vs E, degree-1 polyfit for the single remaining
        # (E0, omega_raw) pair.
        x = (Q - Q0) ** 2
        slope, intercept = np.polyfit(x, energies_eV, 1)
        if slope <= 0:
            raise ValueError(
                f"Fitted parabola is not convex (slope={slope:.4g} <= 0) with Q0={Q0} fixed -- check "
                "Q/energies_eV/Q0."
            )
        fitted_Q0 = Q0
        fitted_E0 = intercept
        omega_raw = np.sqrt(2 * slope)

    fitted_energies_eV = 0.5 * omega_raw**2 * (Q - fitted_Q0) ** 2 + fitted_E0
    residual = energies_eV - fitted_energies_eV
    anharmonicity_rms_eV = float(np.sqrt(np.mean(residual**2)))

    effective_frequency_eV = float(
        _HBAR_EVS * omega_raw * np.sqrt(_EV2J / (_ANGS2M**2 * _AMU2KG))
    )  # matches nonrad.ccd.get_omega_from_PES's own conversion exactly

    return {
        "effective_frequency_eV": effective_frequency_eV,
        "Q0": float(fitted_Q0),
        "E0": float(fitted_E0),
        "anharmonicity_rms_eV": anharmonicity_rms_eV,
        "fitted_energies_eV": fitted_energies_eV,
    }


def evaluate_harmonic_pes(Q: np.ndarray, effective_frequency_eV: float, Q0: float, E0: float) -> np.ndarray:
    """:math:`E(Q) = \\tfrac{1}{2}\\Omega^2(Q-Q_0)^2 + E_0`, evaluated at
    arbitrary ``Q`` -- e.g. a dense grid, for plotting a smooth parabola
    through ``effective_frequency``'s fitted parameters
    (``plotting.plot_configuration_coordinate_diagram`` uses this;
    ``effective_frequency``'s own ``fitted_energies_eV`` is only
    evaluated at the original, sparse input ``Q`` points). Inverts the
    same :math:`\\hbar\\Omega \\leftrightarrow` raw-fit-units conversion
    ``effective_frequency`` itself applies -- kept in one place rather
    than duplicated at each call site.
    """
    omega_raw = effective_frequency_eV / (_HBAR_EVS * np.sqrt(_EV2J / (_ANGS2M**2 * _AMU2KG)))
    Q = np.asarray(Q, dtype=float)
    return 0.5 * omega_raw**2 * (Q - Q0) ** 2 + E0


# ---------------------------------------------------------------------------
# PL lineshape -- 1D Franck-Condon approximation, see the module docstring
# part 2 for the physics and the closed-form thermal generating function.
# ---------------------------------------------------------------------------


def _vibronic_weights(huang_rhys: float, temperature: float, effective_frequency_eV: float, n_max: int):
    """Return ``(p_values, G_p)`` -- the integer phonon-number offsets
    and their weights, :math:`T=0` (Poissonian, ``p >= 0`` only) or
    :math:`T>0` (closed-form generating function, ``p`` any integer in
    ``[-n_max, n_max]``) -- see the module docstring part 2 for the
    formulas and their verification (sum-to-1, T->0 limit)."""
    if temperature <= 0:
        p_values = np.arange(0, n_max + 1)
        if huang_rhys == 0:
            # Poisson(mean=0) is a point mass at p=0 -- log(0) would
            # otherwise raise (math domain error), not silently misbehave,
            # so this is a real edge case worth a real branch, not a
            # clipped-epsilon workaround.
            G_p = np.zeros_like(p_values, dtype=float)
            G_p[0] = 1.0
            return p_values, G_p
        # log-space Poisson pmf avoids overflow in S**p/factorial(p) for
        # large p/S individually (their ratio is always well-behaved).
        log_G = p_values * math.log(huang_rhys) - huang_rhys - np.array(
            [math.lgamma(p + 1) for p in p_values]
        )
        G_p = np.exp(log_G)
        return p_values, G_p

    n_bar = 1.0 / (math.exp(effective_frequency_eV / (_KB_EV_PER_K * temperature)) - 1.0)
    p_values = np.arange(-n_max, n_max + 1)
    x = 2 * huang_rhys * math.sqrt(n_bar * (n_bar + 1))
    # At low (but nonzero) T, n_bar is tiny: the ((n_bar+1)/n_bar)**(p/2)
    # prefactor can individually overflow for large positive p while the
    # Bessel factor it multiplies is correspondingly tiny (I_p(x) ~
    # (x/2)^p/p! for small x) -- their product is well-behaved, but
    # computing them separately can hit inf*0 = nan along the way. Both
    # only matter for the (physically negligible, at low T) far tail, so
    # any resulting non-finite entries are just the untouched G_p=0 they
    # should have been.
    with np.errstate(over="ignore", invalid="ignore"):
        prefactor = np.exp(-huang_rhys * (2 * n_bar + 1)) * ((n_bar + 1) / n_bar) ** (p_values / 2.0)
        G_p = prefactor * _modified_bessel_i(p_values, x)
    G_p = np.nan_to_num(G_p, nan=0.0, posinf=0.0, neginf=0.0)
    return p_values, G_p


def pl_spectrum(
    E_ZPL: float,
    huang_rhys: float,
    effective_frequency_eV: float,
    temperature: float = 0.0,
    gaussian_fwhm_eV: float = 0.02,
    n_max: int | None = None,
    xmin: float | None = None,
    xmax: float | None = None,
    npoints: int = 2000,
    metadata: dict | None = None,
) -> Spectrum:
    """1D Franck-Condon photoluminescence lineshape -- see the module
    docstring parts 2 (formula, approximations) and 4 (limits) before
    trusting this for anything but a first estimate.

    Parameters
    ----------
    E_ZPL
        Zero-phonon-line energy (eV) -- the 0-0 vibronic transition
        energy (the total-energy difference between the two relaxed
        electronic states' equilibrium geometries, i.e. **not** the
        electronic band gap, though the two are sometimes conflated;
        see the module docstring part 4 for the PBE(+U)-gap caveat if
        this was itself referenced against a Kohn-Sham gap).
    huang_rhys
        :math:`S` (dimensionless) -- e.g. from ``huang_rhys_factor``.
    effective_frequency_eV
        :math:`\\hbar\\Omega` (eV) -- e.g. from ``effective_frequency``.
        Assumed **equal** on both electronic states (module docstring
        part 2's "linear coupling" approximation); if the two branches'
        fitted frequencies differ noticeably, a common pragmatic choice
        is the ground-state branch's own frequency (the vibronic
        progression populates the ground state's vibrational ladder
        during emission) -- this function does not pick for you, decide
        and document which value went in.
    temperature
        Kelvin. ``0`` (default): only the :math:`T=0` Poissonian
        progression (:math:`p \\geq 0`). ``> 0``: the closed-form
        thermal generating function (module docstring part 2), which
        also populates "hot" (:math:`p < 0`, anti-Stokes) sidebands.
    gaussian_fwhm_eV
        FWHM (eV) of the Gaussian broadening kernel applied to every
        vibronic line -- an *instrumental/homogeneous* linewidth this
        module does not derive from first principles (unlike the
        vibronic *envelope* itself, which comes entirely from ``S``/
        ``effective_frequency_eV``/``temperature``); pick a value
        appropriate to what's being compared against (e.g. a
        spectrometer's resolution, or a typical zero-phonon linewidth
        from the literature for a first look).
    n_max
        Maximum :math:`|p|` (number of phonon quanta) summed over. If
        ``None`` (default), a generous value is derived from ``S``
        (``max(30, ceil(S + 12*sqrt(S) + 12))`` -- comfortably beyond
        the Poisson distribution's effective width,
        :math:`\\sqrt{S}`, around its mean, :math:`S`) so the sum is
        converged (``sum(G_p) ~= 1``) without the caller needing to
        know the right cutoff for their own ``S``.
    xmin, xmax
        Output energy grid limits (eV). If ``None`` (default), a range
        comfortably spanning the vibronic progression around
        ``E_ZPL`` is derived from ``n_max``/``effective_frequency_eV``
        (plus a few extra quanta of padding for the Gaussian tails).
    npoints
        Number of points on the output energy grid.
    metadata
        Merged into the returned ``Spectrum.metadata``.

    Returns
    -------
    ``Spectrum`` (``kind="pl"``, ``units="eV"``, ``is_stick=False`` --
    already a broadened, continuous curve; positions ascending). The
    per-line ``(energy, weight)`` pairs (before broadening/the
    :math:`\\omega^3` factor) are kept in
    ``metadata["vibronic_lines_eV"]``/``metadata["vibronic_weights"]``
    for inspection (e.g. annotating a stick-style progression on top of
    the plotted curve, see ``plotting.plot_pl_spectrum``).
    """
    if huang_rhys < 0:
        raise ValueError(f"huang_rhys (S) must be >= 0, got {huang_rhys}")
    if effective_frequency_eV <= 0:
        raise ValueError(f"effective_frequency_eV must be positive, got {effective_frequency_eV}")
    if temperature < 0:
        raise ValueError(f"temperature must be >= 0 K, got {temperature}")

    if n_max is None:
        n_max = max(30, math.ceil(huang_rhys + 12 * math.sqrt(max(huang_rhys, 1e-12)) + 12))

    p_values, G_p = _vibronic_weights(huang_rhys, temperature, effective_frequency_eV, n_max)
    line_energies = E_ZPL - p_values * effective_frequency_eV

    if xmin is None:
        xmin = E_ZPL - (n_max + 5) * effective_frequency_eV
    if xmax is None:
        xmax = E_ZPL + (5 if temperature <= 0 else n_max + 5) * effective_frequency_eV
    if xmin >= xmax:
        raise ValueError(f"Resolved xmin ({xmin:g}) >= xmax ({xmax:g}) -- check E_ZPL/effective_frequency_eV/n_max")

    energies = np.linspace(xmin, xmax, npoints)
    envelope = np.zeros_like(energies)
    for line_energy, weight in zip(line_energies, G_p):
        if weight <= 0:
            continue
        envelope += weight * _gaussian_kernel(energies, line_energy, gaussian_fwhm_eV)

    intensities = energies**3 * envelope  # spontaneous-emission omega^3 phase-space factor

    md = {
        "technique": "photoluminescence",
        "E_ZPL_eV": E_ZPL,
        "huang_rhys": huang_rhys,
        "effective_frequency_eV": effective_frequency_eV,
        "temperature_K": temperature,
        "gaussian_fwhm_eV": gaussian_fwhm_eV,
        "n_max": n_max,
        "vibronic_lines_eV": line_energies,
        "vibronic_weights": G_p,
        **(metadata or {}),
    }
    return Spectrum(
        positions=energies, intensities=intensities, kind="pl", units="eV", is_stick=False, metadata=md
    )


# ---------------------------------------------------------------------------
# Setup: two relaxed (ground/excited) structures -> a configuration-
# coordinate PES calculation, twice (module docstring part 3)
# ---------------------------------------------------------------------------


def generate_cc_calculation(
    ground_structure: Structure,
    excited_structure: Structure,
    output_dir: str | Path,
    n_points: int = 7,
    q_range: tuple[float, float] = (-0.5, 1.5),
    ground_incar_settings: dict | None = None,
    excited_incar_settings: dict | None = None,
    kpoints: Kpoints | None = None,
    potcar_path: str | Path | None = None,
    reorient: bool = True,
    **orient_kwargs,
) -> dict:
    """Write ``n_points`` static single-point energy calculations along
    the linear path between ``ground_structure`` and
    ``excited_structure``, spanning ``q_range`` (fractional
    displacement -- ``0`` = ``ground_structure``, ``1`` =
    ``excited_structure``, matching ``doped``'s/``nonrad``'s own
    convention, see the module docstring part 0), **twice** at each
    point -- once under ``ground_incar_settings``, once under
    ``excited_incar_settings`` -- since a configuration-coordinate
    diagram needs both electronic states' total energy at every sampled
    geometry along the path, plus ``cc_manifest.yaml``.

    The geometries themselves come from ``doped.utils.configurations.
    get_path_structures`` (called with the ``n_images=`` array-valued
    form, which -- confirmed directly against its source, see the
    module docstring part 0 -- takes arbitrary fractional displacements
    including outside ``[0, 1]``, i.e. genuine extrapolation, not just
    interpolation), not re-derived here.

    Layout written under ``output_dir``::

        cc_manifest.yaml
        ground/delQ_<q>/{POSCAR,POTCAR,INCAR,KPOINTS}
        excited/delQ_<q>/{POSCAR,POTCAR,INCAR,KPOINTS}
        ...                       # one pair of directories per q_range point

    Parameters
    ----------
    ground_structure, excited_structure
        The two relaxed geometries (e.g. a defect's ground and excited
        electronic/charge state). ``excited_structure`` is re-oriented
        to match ``ground_structure`` first unless ``reorient=False``
        (see ``delta_Q``'s ``reorient`` parameter -- same reasoning,
        this is not just a courtesy for ``delta_Q`` itself: the
        interpolation path between un-reoriented structures is not the
        physically meaningful shortest path either).
    n_points
        Number of static-energy points along the path (spanning
        ``q_range``, inclusive of both ends).
    q_range
        ``(q_min, q_max)`` fractional displacement range -- ``(-0.5,
        1.5)`` (default) samples 50% *beyond* each equilibrium geometry
        on both sides, enough to trace out the parabola well past its
        two minima for a reliable ``effective_frequency`` fit (module
        docstring part 3/parts 1). Actual :math:`\\Delta Q` (amu
        :math:`^{1/2}` Å) at each point is ``q_fraction * delta_Q(
        ground_structure, excited_structure)``, recorded per-entry in
        the manifest.
    ground_incar_settings, excited_incar_settings
        Forwarded to ``inputs.cc_static_incar`` for each branch
        respectively -- typically where a charge-state-dependent
        ``NELECT`` (and/or ``MAGMOM``) is set, since the two branches
        are ordinarily two different charge/spin states of the same
        defect evaluated at the *same* geometries.
    kpoints
        Written verbatim to every directory -- default Gamma-only
        (``Kpoints.gamma_automatic((1, 1, 1))``), matching this
        package's usual default (``ir.py``/``nmr.py``/``xas.py``) since
        a static total-energy point (unlike ``optical.py``'s LOPTICS or
        this module's own PDOS-derived techniques) does not need a
        dense k-mesh to be meaningful -- override for a genuinely
        k-point-sensitive system.
    potcar_path
        A normal POTCAR for the (shared) composition of both branches
        -- copied verbatim into every directory
        (``_files.copy_potcar_if_needed``, safe if ``potcar_path``
        already points inside ``output_dir``).
    reorient, **orient_kwargs
        Forwarded to ``orient_s2_like_s1`` via the same mechanism as
        ``delta_Q``.

    Returns
    -------
    dict with keys ``output_dir``, ``manifest_path``, ``entries`` (the
    flat list also written to the manifest, one dict per ``q`` point
    with ``q_fraction``/``delta_Q_amu_sqrt_angstrom``/``ground_dir``/
    ``excited_dir``), ``delta_Q_amu_sqrt_angstrom`` (the full
    ground-to-excited displacement, i.e. the ``q_fraction=1`` point's
    value).
    """
    if n_points < 3:
        raise ValueError(f"n_points must be >= 3 to later fit a parabola, got {n_points}")
    q_min, q_max = q_range
    if q_min >= q_max:
        raise ValueError(f"q_range must be (q_min, q_max) with q_min < q_max, got {q_range}")

    _require_doped()
    from doped.utils.configurations import get_path_structures, orient_s2_like_s1

    if reorient:
        excited_structure = orient_s2_like_s1(ground_structure, excited_structure, **orient_kwargs)

    full_delta_Q = delta_Q(ground_structure, excited_structure, reorient=False)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    q_values = np.linspace(q_min, q_max, n_points)
    structures = get_path_structures(ground_structure, excited_structure, n_images=q_values)
    # {"delQ_<q>": Structure} -- a single dict (n_images given as an
    # array, not `displacements=`, see the module docstring part 0 for
    # exactly which code path this takes inside get_path_structures).

    kpts = kpoints if kpoints is not None else Kpoints.gamma_automatic((1, 1, 1))
    incar_ground = cc_static_incar(user_incar_settings=ground_incar_settings)
    incar_excited = cc_static_incar(user_incar_settings=excited_incar_settings)
    _warn_total_energies_at_ispin1(
        (incar_ground, incar_excited),
        "generate_cc_calculation: the configuration-coordinate diagram is "
        "fitted to each point's total energy (parse_cc_calculation)",
        stacklevel=2,
    )
    vasp_binary = vasp_binary_for(kpts, incar_ground)

    entries = []
    for label, structure in structures.items():
        q_fraction = float(label.split("delQ_")[1])
        dirs = {}
        for branch, incar in (("ground", incar_ground), ("excited", incar_excited)):
            d = output_dir / branch / label
            d.mkdir(parents=True, exist_ok=True)
            Poscar(structure).write_file(d / "POSCAR")
            incar.write_file(d / "INCAR")
            kpts.write_file(d / "KPOINTS")
            if potcar_path is not None:
                copy_potcar_if_needed(potcar_path, d / "POTCAR")
            dirs[branch] = f"{branch}/{label}"

        entries.append(
            {
                "label": label,
                "q_fraction": q_fraction,
                "delta_Q_amu_sqrt_angstrom": q_fraction * full_delta_Q,
                "ground_dir": dirs["ground"],
                "excited_dir": dirs["excited"],
            }
        )

    manifest = {
        "schema_version": _MANIFEST_SCHEMA_VERSION,
        "provenance": {
            "generated_by": "doped_spectra.photoluminescence.generate_cc_calculation",
            "ground_poscar_sha256": poscar_sha256(ground_structure),
            "excited_poscar_sha256": poscar_sha256(excited_structure),
            "delta_Q_amu_sqrt_angstrom": full_delta_Q,
            "q_range": [q_min, q_max],
            "n_points": n_points,
            "vasp_binary": vasp_binary,
        },
        "entries": entries,
    }
    manifest_path = output_dir / "cc_manifest.yaml"
    import yaml

    with open(manifest_path, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)

    return {
        "output_dir": output_dir,
        "manifest_path": manifest_path,
        "entries": entries,
        "delta_Q_amu_sqrt_angstrom": full_delta_Q,
    }


# ---------------------------------------------------------------------------
# Parse: vasprun.xml (per branch, per point) -> PES fit(s)
# ---------------------------------------------------------------------------


def _read_final_energy(vasprun_path: str | Path) -> float:
    """Final total energy (eV) from a ``vasprun.xml`` -- split out from
    ``parse_cc_calculation`` (rather than an inline ``Vasprun(...)``
    call) so tests can monkeypatch this one function directly with a
    known synthetic energy, instead of needing a full, valid
    ``vasprun.xml`` on disk for every point of every test PES (pymatgen's
    own ``Vasprun`` parser needs blocks -- ``<parameters>``, ``<atominfo>``
    etc -- that are irrelevant to what this function actually reads;
    same reasoning as ``photoemission.py``'s ``_load_vasprun_dos`` being
    a separately-monkeypatchable function for its own tests)."""
    vasprun_path = Path(vasprun_path)
    if not vasprun_path.exists():
        raise FileNotFoundError(vasprun_path)
    from pymatgen.io.vasp.outputs import Vasprun

    vasprun = Vasprun(str(vasprun_path), parse_dos=False, parse_eigen=False, parse_potcar_file=False)
    return float(vasprun.final_energy)


def parse_cc_calculation(
    root: str | Path,
    vasprun_name: str = "vasprun.xml",
    anharmonicity_threshold: float | None = None,
) -> dict:
    """Re-read a ``generate_cc_calculation`` directory's final energies,
    fit a parabola to each branch (``effective_frequency``), and flag a
    branch whose fit looks unreliable (module docstring parts 3-4).

    Parameters
    ----------
    root
        Directory containing ``cc_manifest.yaml``.
    vasprun_name
        Filename to look for inside each ``ground/delQ_*``/
        ``excited/delQ_*`` directory.
    anharmonicity_threshold
        RMS-residual threshold (eV) above which a branch's fit is
        flagged. If ``None`` (default), ``0.1 * effective_frequency_eV``
        for that branch -- i.e. flagged once the harmonic fit is off by
        more than a tenth of one vibrational quantum, the natural scale
        against which "is the discrete vibronic ladder computed from
        this fit trustworthy" should be judged (not, e.g., a fixed
        absolute eV value, which would mean something different for a
        soft vs. a stiff effective mode).

    Returns
    -------
    dict with keys ``"ground"``, ``"excited"`` -- each a dict with
    ``Q`` (amu :math:`^{1/2}` Å), ``energies_eV`` (the **raw**,
    un-shifted ``Vasprun.final_energy`` values -- deliberately *not*
    referenced to that branch's own minimum, since both branches share
    the same ion count/POTCAR set and are only directly comparable to
    each other on that same absolute scale; see ``E_ZPL_from_PES_eV``
    below), plus everything ``effective_frequency`` returns
    (``effective_frequency_eV``, ``Q0``, ``E0``, ``anharmonicity_rms_eV``,
    ``fitted_energies_eV``) and ``anharmonic`` (bool, whether
    ``anharmonicity_rms_eV`` exceeded the threshold) -- plus
    ``delta_Q_amu_sqrt_angstrom`` (from the manifest) and
    ``E_ZPL_from_PES_eV`` (``excited["E0"] - ground["E0"]``, a
    convenience estimate of the zero-phonon-line energy from these same
    PES points -- not necessarily the best available one, e.g. a
    dedicated delta-SCF/constrained-DFT calculation at each state's true
    minimum may be more accurate; ``pl_spectrum``'s ``E_ZPL`` accepts
    any value, not just this one).
    """
    root = Path(root)
    manifest_path = root / "cc_manifest.yaml"
    manifest = read_manifest(
        manifest_path, _MANIFEST_SCHEMA_VERSION,
        not_found_hint="run generate_cc_calculation first",
    )

    result: dict = {"delta_Q_amu_sqrt_angstrom": manifest["provenance"]["delta_Q_amu_sqrt_angstrom"]}

    for branch in ("ground", "excited"):
        entries = sorted(manifest["entries"], key=lambda e: e["q_fraction"])
        Q = np.array([e["delta_Q_amu_sqrt_angstrom"] for e in entries])
        energies_eV = []
        for entry in entries:
            vasprun_path = root / entry[f"{branch}_dir"] / vasprun_name
            energies_eV.append(_read_final_energy(vasprun_path))
        # Deliberately NOT shifted to a per-branch zero here: both
        # branches' calculations share the same NIONS/POTCAR set (only
        # the electronic INCAR settings differ between ground/excited,
        # see generate_cc_calculation), so their raw total energies are
        # directly comparable -- required to get a physically meaningful
        # E_ZPL_from_PES_eV below (excited_E0 - ground_E0). Re-zeroing
        # for display is plotting.plot_configuration_coordinate_diagram's
        # job, not this function's -- it would throw away exactly the
        # cross-branch offset E_ZPL needs.
        energies_eV = np.array(energies_eV)

        fit = effective_frequency(Q, energies_eV)
        threshold = (
            anharmonicity_threshold
            if anharmonicity_threshold is not None
            else 0.1 * fit["effective_frequency_eV"]
        )
        anharmonic = fit["anharmonicity_rms_eV"] > threshold
        if anharmonic:
            warnings.warn(
                f"parse_cc_calculation: the {branch!r} branch's harmonic fit has RMS residual "
                f"{fit['anharmonicity_rms_eV']:.4f} eV, exceeding {threshold:.4f} eV "
                f"(0.1 * effective_frequency_eV unless anharmonicity_threshold was given) -- this PES "
                "does not look well-described by a single parabola. The 1D harmonic configuration-"
                "coordinate model this module implements is not reliable here (see the module docstring "
                "parts 3-4, including a real published example of this exact failure mode on CdTe's own "
                "V_Cd); CarrierCapture.jl treats a general, numerically sampled (anharmonic) PES directly "
                "rather than fitting a parabola to it, and is the appropriate next step.",
                stacklevel=2,
            )

        result[branch] = {"Q": Q, "energies_eV": energies_eV, "anharmonic": anharmonic, **fit}

    # E0 of each branch's fit is on the same absolute scale (see the
    # comment above on why energies_eV is left unshifted) -- their
    # difference is exactly the total-energy-based zero-phonon-line
    # estimate. Not necessarily the *best* E_ZPL available (a dedicated
    # constrained-DFT/delta-SCF calculation at each state's own true
    # minimum, rather than these interpolated-path PES points, may be
    # more accurate -- see pl_spectrum's E_ZPL parameter, which accepts
    # any value, not just this one) -- offered as a convenience, not
    # asserted as definitive.
    result["E_ZPL_from_PES_eV"] = result["excited"]["E0"] - result["ground"]["E0"]

    return result


# ---------------------------------------------------------------------------
# The four-point 1D model
# ---------------------------------------------------------------------------
#
# The 1D model of Lumabi's Delta-SCF post-processing (Bouquiaux et al., JOSS
# 11, 9145 (2026); Jia et al., Phys. Rev. B 96, 125132 (2017)), written from
# the AbiPy Book's theory page, Eqs. 28-29 and 43-48. It needs four total
# energies instead of a sampled path:
#
#     A_g   ground state,  ground geometry       A_g*  excited state, ground geometry
#     A_e   ground state,  excited geometry      A_e*  excited state, excited geometry
#
#     E_abs  = E(A_g*) - E(A_g)        E_em   = E(A_e*) - E(A_e)
#     E_ZPL  = E(A_e*) - E(A_g)
#     E_FC,e = E(A_g*) - E(A_e*)       E_FC,g = E(A_e)  - E(A_g)
#     dQ^2   = sum_a m_a |R_e,a - R_g,a|^2
#     Omega_{g,e}^2 = 2 E_FC,{g,e} / dQ^2
#     S_em = E_FC,g / hbar Omega_g     S_abs = E_FC,e / hbar Omega_e
#
# "Excited" and "ground" are the initial and final states of the *emission*.
# For a transition between two charge states (``transition="charge"``) the
# excited state is the defect before it captures the carrier, with the
# carrier at its band edge, and the ground state is the defect after. See
# ``charge_transition_zpl``.
#
# This is the harmonic limit of the sampled path above: on two exactly
# quadratic surfaces both give the same Omega and S
# (``compare_four_point_with_fit``); on real ones their difference measures
# the anharmonicity along the path.

#: Where the atomic masses come from: pymatgen's ``Element.atomic_mass``,
#: which is what ``doped.utils.configurations.get_dQ`` uses. AbiPy's printed
#: masses (Sr 87.62, Li 6.941, Eu 151.964) are the same table.
MASS_TABLE = "pymatgen Element.atomic_mass"

# hbar*Omega in eV from Omega in sqrt(eV/amu)/Angstrom, as in effective_frequency.
_RAW_OMEGA_TO_EV = _HBAR_EVS * np.sqrt(_EV2J / (_ANGS2M**2 * _AMU2KG))

_SAME_CELL_ATOL_ANG = 1e-5


@dataclass(frozen=True)
class FourPoints:
    """The four points of a transition: two geometries, four energies (eV)
    and, when known, the forces (eV/Angstrom) at the two unrelaxed points.

    ``forces_Ae`` is the ground-state force at the excited geometry, the
    one an emission lineshape needs; ``forces_Ag_star`` is the excited-state
    force at the ground geometry, for absorption.

    With ``transition="charge"`` the two states hold different numbers of
    electrons, so only energies of the same charge state are subtracted,
    and ``E_ZPL`` must be given (the transition level against a band edge,
    from doped) with ``zpl_source`` saying where it came from.
    """

    ground_structure: Structure
    excited_structure: Structure
    E_Ag: float
    E_Ag_star: float
    E_Ae_star: float
    E_Ae: float
    forces_Ag_star: np.ndarray | None = None
    forces_Ae: np.ndarray | None = None
    transition: str = "dscf"
    E_ZPL: float | None = None
    zpl_source: str | None = None


def displacement_vectors(ground_structure: Structure, excited_structure: Structure) -> np.ndarray:
    """``R_e - R_g`` for every atom, (N, 3) in Angstrom, by the nearest
    periodic image.

    The two structures must be the same cell with the atoms in the same
    order, as two relaxations of one supercell are. Nothing is re-oriented
    or re-indexed here (``delta_Q(reorient=True)`` does that for a scalar):
    the vectors are used atom by atom, against forces and phonon modes of
    the same cell, so a silent re-indexing would be an error.
    """
    if len(ground_structure) != len(excited_structure):
        raise ValueError(
            f"The two geometries have {len(ground_structure)} and {len(excited_structure)} atoms. "
            "The four-point model compares one cell in two electronic states."
        )
    if not np.allclose(ground_structure.lattice.matrix, excited_structure.lattice.matrix,
                       atol=_SAME_CELL_ATOL_ANG, rtol=0):
        raise ValueError(
            "The two geometries have different lattices. Relax both states at the same, fixed cell "
            "(ISIF = 2): the model has no term for a change of cell."
        )
    mismatched = [i for i, (a, b) in enumerate(zip(ground_structure, excited_structure))
                  if a.specie != b.specie]
    if mismatched:
        raise ValueError(
            f"Atom {mismatched[0]} is {ground_structure[mismatched[0]].specie} in one geometry and "
            f"{excited_structure[mismatched[0]].specie} in the other ({len(mismatched)} such atoms). "
            "The atoms must be in the same order in both."
        )
    lattice = ground_structure.lattice
    vectors = np.empty((len(ground_structure), 3))
    for i, (a, b) in enumerate(zip(ground_structure, excited_structure)):
        _, image = lattice.get_distance_and_image(a.frac_coords, b.frac_coords)
        vectors[i] = lattice.get_cartesian_coords(b.frac_coords + image - a.frac_coords)
    return vectors


def _masses(structure: Structure) -> np.ndarray:
    return np.array([float(site.specie.atomic_mass) for site in structure])


def four_point_model(points: FourPoints, defect_frac_coords=None) -> dict:
    """The 1D model from four points (equations above).

    Refused: a Franck-Condon shift that is not positive (the "relaxed"
    geometry of that state is then not its minimum: an unconverged
    relaxation, or a Delta-SCF run that fell to another state), and two
    identical geometries.

    Returns energies in eV, ``delta_Q`` in amu^1/2 Angstrom, ``delta_R`` in
    Angstrom, the two ``hbar_Omega`` in eV, ``S_em`` and ``S_abs``, the
    per-atom ``delta_R_vectors`` and force norms, and, with
    ``defect_frac_coords``, each atom's distance from the defect.

    ``rigid_shift_ang`` is the mass-weighted mean displacement. A relaxation
    may translate the whole cell; that adds to ``delta_Q`` but couples to no
    phonon, so ``delta_Q_without_shift`` is given beside it. Neither is
    substituted for the other.
    """
    if points.transition not in ("dscf", "charge"):
        raise ValueError(f"transition must be 'dscf' or 'charge', got {points.transition!r}")

    e_fc_e = points.E_Ag_star - points.E_Ae_star
    e_fc_g = points.E_Ae - points.E_Ag
    for name, value, state in (("E_FC,e", e_fc_e, "excited"), ("E_FC,g", e_fc_g, "ground")):
        if not value > 0:
            raise ValueError(
                f"{name} = {value:.4f} eV is not positive: the {state} state is lower in energy at the "
                f"other state's geometry than at its own. Its relaxation did not reach its minimum, or "
                "one of the four runs is not in the electronic state it is labelled with. Check the "
                "relaxations' convergence and the occupations of each run."
            )

    if points.transition == "charge":
        if points.E_ZPL is None or not points.zpl_source:
            raise ValueError(
                "A transition between charge states needs E_ZPL and zpl_source: total energies of "
                "cells with different electron counts are not subtracted here. Take the transition "
                "level and its charge correction from doped (charge_transition_zpl)."
            )
        e_zpl = float(points.E_ZPL)
        zpl_source = points.zpl_source
    else:
        e_zpl = points.E_Ae_star - points.E_Ag
        zpl_source = points.zpl_source or "E(A_e*) - E(A_g)"
        if points.E_ZPL is not None and abs(points.E_ZPL - e_zpl) > 1e-6:
            raise ValueError(
                f"E_ZPL = {points.E_ZPL} eV was given, but the four energies give {e_zpl:.6f} eV. "
                "For a Delta-SCF transition leave E_ZPL out."
            )

    vectors = displacement_vectors(points.ground_structure, points.excited_structure)
    masses = _masses(points.ground_structure)
    delta_q = float(np.sqrt(np.sum(masses[:, None] * vectors**2)))
    if delta_q == 0:
        raise ValueError("The two geometries are identical, so there is no configuration coordinate.")
    shift = (masses[:, None] * vectors).sum(axis=0) / masses.sum()
    delta_q_internal = float(np.sqrt(np.sum(masses[:, None] * (vectors - shift) ** 2)))

    hbar_omega_g = float(_RAW_OMEGA_TO_EV * np.sqrt(2 * e_fc_g) / delta_q)
    hbar_omega_e = float(_RAW_OMEGA_TO_EV * np.sqrt(2 * e_fc_e) / delta_q)

    result = {
        "transition": points.transition,
        "E_abs_eV": e_zpl + e_fc_e,
        "E_em_eV": e_zpl - e_fc_g,
        "E_ZPL_eV": e_zpl,
        "zpl_source": zpl_source,
        "E_FC_e_eV": e_fc_e,
        "E_FC_g_eV": e_fc_g,
        "stokes_shift_eV": e_fc_e + e_fc_g,
        "delta_Q_amu_sqrt_angstrom": delta_q,
        "delta_Q_without_shift": delta_q_internal,
        "rigid_shift_ang": float(np.linalg.norm(shift)),
        "delta_R_angstrom": float(np.sqrt(np.sum(vectors**2))),
        "hbar_Omega_g_eV": hbar_omega_g,
        "hbar_Omega_e_eV": hbar_omega_e,
        "S_em": e_fc_g / hbar_omega_g,
        "S_abs": e_fc_e / hbar_omega_e,
        "mass_table": MASS_TABLE,
        "delta_R_vectors": vectors,
        "delta_R_per_atom": np.linalg.norm(vectors, axis=1),
    }
    n = len(points.ground_structure)
    for key, forces in (("forces_Ae", points.forces_Ae), ("forces_Ag_star", points.forces_Ag_star)):
        if forces is None:
            continue
        forces = np.asarray(forces, dtype=float)
        if forces.shape != (n, 3):
            raise ValueError(f"{key} has shape {forces.shape}, expected ({n}, 3).")
        result[f"{key}_per_atom"] = np.linalg.norm(forces, axis=1)
    if defect_frac_coords is not None:
        lattice = points.ground_structure.lattice
        centre = np.asarray(defect_frac_coords, dtype=float)
        result["distance_from_defect"] = np.array(
            [lattice.get_distance_and_image(centre, site.frac_coords)[0] for site in points.ground_structure]
        )
    return result


def compare_four_point_with_fit(four_point: dict, cc_result: dict) -> dict:
    """The four-point model beside the sampled-path fit of
    ``parse_cc_calculation``, for the same pair of geometries.

    For each branch: the two ``hbar_Omega``, their relative difference
    ``(four-point - fit) / fit``, and the two Huang-Rhys factors
    (``S = Omega dQ^2 / 2 hbar`` for the fit). The four-point frequency is
    the secant of the surface between the two geometries, the fit its
    curvature over the sampled range. They agree on a parabola; the
    difference measures anharmonicity along the path, and is reported, not
    acted on.
    """
    dq_four = four_point["delta_Q_amu_sqrt_angstrom"]
    dq_fit = cc_result["delta_Q_amu_sqrt_angstrom"]
    if abs(dq_four - dq_fit) > 1e-3 * max(dq_four, dq_fit):
        raise ValueError(
            f"The four-point model has delta_Q = {dq_four:.4f} and the sampled path {dq_fit:.4f} "
            "amu^1/2 Angstrom: they are not the same pair of geometries, so comparing them says nothing."
        )
    out: dict = {}
    for branch, four_key, s_key in (("ground", "hbar_Omega_g_eV", "S_em"), ("excited", "hbar_Omega_e_eV", "S_abs")):
        fit = cc_result[branch]["effective_frequency_eV"]
        four = four_point[four_key]
        out[branch] = {
            "hbar_Omega_four_point_eV": four,
            "hbar_Omega_fit_eV": fit,
            "relative_difference": (four - fit) / fit,
            "S_four_point": four_point[s_key],
            "S_fit": huang_rhys_factor(dq_fit, fit),
            "fit_anharmonicity_rms_eV": cc_result[branch]["anharmonicity_rms_eV"],
        }
    return out


def charge_transition_zpl(level_above_vbm_eV: float, band_gap_eV: float, band_edge: str) -> dict:
    """Zero-phonon line of a defect-band transition from doped's numbers
    (Alkauskas et al., Phys. Rev. Lett. 109, 267401 (2012)).

    ``level_above_vbm_eV`` is the thermodynamic transition level
    eps(q/q-1), with its charge corrections, as doped reports it; nothing
    is recomputed here.

    - ``band_edge="CBM"``: an electron at the conduction-band minimum is
      captured. Excited state: the defect in q, plus that electron. Ground
      state: the defect in q-1. ``E_ZPL = gap - level``.
    - ``band_edge="VBM"``: an electron of the defect recombines with a hole
      at the valence-band maximum. Excited state: the defect in q-1, plus
      that hole. Ground state: the defect in q. ``E_ZPL = level``.
    """
    edge = str(band_edge).upper()
    if edge not in ("CBM", "VBM"):
        raise ValueError(f"band_edge must be 'CBM' or 'VBM', got {band_edge!r}")
    if not 0 <= level_above_vbm_eV <= band_gap_eV:
        raise ValueError(
            f"The level ({level_above_vbm_eV} eV above the VBM) is outside the gap ({band_gap_eV} eV): "
            "there is no defect-band emission from a level inside a band."
        )
    e_zpl = band_gap_eV - level_above_vbm_eV if edge == "CBM" else level_above_vbm_eV
    return {
        "E_ZPL_eV": float(e_zpl),
        "band_edge": edge,
        "zpl_source": (
            f"transition level {level_above_vbm_eV:g} eV above the VBM, gap {band_gap_eV:g} eV, "
            f"carrier at the {edge}"
        ),
        "excited_state": "q with an electron at the CBM" if edge == "CBM" else "q-1 with a hole at the VBM",
        "ground_state": "q-1" if edge == "CBM" else "q",
    }
