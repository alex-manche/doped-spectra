"""Named conventions for second-rank NMR tensors, and the conversions
between them -- so that no structure in this package ever holds two
conventions at once, and no axis label is ever trusted.

Why this is its own module
---------------------------
There are at least three live conventions for describing the same
shielding tensor, they disagree, and two of them use the same symbols.
The failure mode is not a crash: it is a plausible number with the wrong
sign or the wrong axis, which survives every test that only checks the
isotropic average. This package already had one such bug -- the
Haeberlen asymmetry came out **negative for every anisotropic tensor**,
because the xx/yy labels were assigned in the wrong order, and the one
real fixture available (bulk CdTe, cubic, span = skew = 0) could not
possibly reveal it. The invariant that catches it is trivial to state
and is now asserted: **0 <= eta <= 1**.

Hence the rule this module enforces: **derive everything from the
principal values, sorted numerically, and never from an axis label.**
Labels come out of a convention at the very end; they never go into a
calculation.

The three conventions
----------------------
All start from the eigenvalues of the symmetric part of the tensor,
sorted ascending -- ``sigma_11 <= sigma_22 <= sigma_33``.

**Mehring** (``PrincipalValues``): the ordered principal components
themselves, nothing derived. The canonical intermediate here, because
every other convention is a relabelling of it.

**Herzfeld-Berger / Mason** (``HerzfeldBerger``) -- what VASP prints,
and the convention its CSA block header cites (J. Mason, *Solid State
Nucl. Magn. Reson.* **2**, 285 (1993)). Quoted verbatim from the VASP
LCHIMAG wiki page:

    sigma_iso = (sigma_11 + sigma_22 + sigma_33)/3
    Omega     = sigma_33 - sigma_11                    ("span")
    kappa     = 3(sigma_iso - sigma_22)/Omega          ("skew")

**On the sign of kappa, and a correction.** VASP's definition above has
``sigma_iso - sigma_22``, while the skew as usually quoted in the NMR
literature is ``3(delta_22 - delta_iso)/Omega``. An earlier version of
this module called those "the opposite sign" and flagged it as
unresolvable without an anisotropic fixture. **That was wrong, and in
exactly the way this module warns about everywhere else: it compared two
spellings without also flipping the ordering they come with.**

The literature form is written on the **shift** scale, where the
principal values are ordered *descending* (``delta_11 >= delta_22 >=
delta_33``, ``Omega = delta_11 - delta_33``); VASP's is on the
**shielding** scale, ordered ascending. Since ``delta = -sigma + const``,
moving between the scales reverses the eigenvalue order *and* the sign
of the numerator, and the two reversals cancel:

    Omega_delta = delta_11 - delta_33 = sigma_33 - sigma_11 = Omega
    kappa_delta = 3(delta_22 - delta_iso)/Omega
                = 3((c - sigma_22) - (c - sigma_iso))/Omega
                = 3(sigma_iso - sigma_22)/Omega = kappa_sigma

So there is one skew, not two, and no anisotropic OUTCAR is needed to
establish it -- a synthetic tensor evaluated on both scales settles it,
which ``tests/test_nmr_tensors.py`` does.

**The parsing question that went with it is now settled too** (it was
always a narrower, separate question: which column of VASP's per-ion
summary line is the span and which the skew -- the cubic fixture has
both at exactly 0.0 and cannot distinguish them). Settled against
``tests/data/CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR``, a neutral Cd vacancy
whose 63 sites all have open eigenvalue gaps: recomputing
``herzfeld_berger(principal_values(tensor))`` from the raw 3x3
induced-field tensor reproduces VASP's printed ``(iso_shield, span,
skew)`` on every site, to the digits it prints. So the column order is
as labelled, and the definitions above are VASP's own -- neither is an
assumption any more. See ``tests/test_nmr.py``'s "Shielding: which
column is span and which is skew -- SETTLED" section, which also pins
the one real trap in that block (the ``( iso_shield span skew )``
caption sits closest to the *BDIR=1 row*, whose three numbers are
plausible and wrong).

One relation worth stating, since it ties the two conventions on this
page together and is asserted on all 63 real sites:

    Omega = |Delta| (3 + eta) / 2
    kappa = sign(Delta) * 3 (1 - eta) / (3 + eta)

The second makes ``|kappa| <= 1`` a consequence of ``0 <= eta <= 1``, so
the Haeberlen invariant below and the skew's bound are one statement,
not two.

**Haeberlen** (``Haeberlen``): relabels the same three values so that
the largest deviation from isotropic is ``zz`` and the smallest is
``yy``:

    |sigma_zz - sigma_iso| >= |sigma_xx - sigma_iso| >= |sigma_yy - sigma_iso|
    Delta = sigma_zz - sigma_iso                       (reduced anisotropy)
    eta   = (sigma_yy - sigma_xx)/Delta                (asymmetry)

That ordering -- **xx is the middle deviation, yy the smallest** -- is
the whole content of the convention, and getting it backwards is the bug
described above: it negates ``eta``. With the correct ordering
``eta`` lies in ``[0, 1]`` for any real symmetric tensor, which is what
``tests/test_nmr_tensors.py`` asserts over random tensors.

EFG
----
The same rule, applied to a traceless tensor: sort by **|eigenvalue|**
ascending into ``(V_xx, V_yy, V_zz)`` so that
``|V_zz| >= |V_yy| >= |V_xx|``, then

    eta_Q = (V_xx - V_yy)/V_zz
    C_Q   = e Q V_zz / h

The VASP LEFG page states the same thing with its axes labelled
differently -- ``|V_zz| > |V_xx| > |V_yy|`` and
``eta = (V_yy - V_xx)/V_zz`` -- which is *algebraically identical*
(both are (smallest - middle)/largest, by magnitude) and differs only in
which label is painted on which axis. That equivalence is exactly why
the labels are not trusted: re-sorting makes the two spellings the same
computation, and ``0 <= eta_Q <= 1`` catches it if either is wrong.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "PrincipalValues",
    "HerzfeldBerger",
    "Haeberlen",
    "EFGParameters",
    "principal_values",
    "herzfeld_berger",
    "haeberlen",
    "principal_from_herzfeld_berger",
    "efg_parameters",
    "cq_from_vzz",
]

# CODATA 2018 (SI-exact), as used for C_Q -- see cq_from_vzz.
_ELEMENTARY_CHARGE_C = 1.602176634e-19
_PLANCK_J_S = 6.62607015e-34


@dataclass(frozen=True)
class PrincipalValues:
    """The three principal components, **ascending** (Mehring): the
    convention-free intermediate every other one is derived from.

    Units are whatever the tensor was in (ppm for a shielding,
    V/Angstrom^2 for an EFG) -- this module never converts units.
    """

    sigma_11: float
    sigma_22: float
    sigma_33: float

    def __post_init__(self) -> None:
        if not (self.sigma_11 <= self.sigma_22 <= self.sigma_33):
            raise ValueError(
                "PrincipalValues must be ascending (sigma_11 <= sigma_22 <= "
                f"sigma_33), got {(self.sigma_11, self.sigma_22, self.sigma_33)}"
                " -- construct via principal_values(), which sorts."
            )

    @property
    def isotropic(self) -> float:
        return (self.sigma_11 + self.sigma_22 + self.sigma_33) / 3.0

    def as_array(self) -> np.ndarray:
        return np.array([self.sigma_11, self.sigma_22, self.sigma_33], dtype=float)


@dataclass(frozen=True)
class HerzfeldBerger:
    """``(isotropic, span, skew)`` -- VASP's own convention, and the one
    its CSA block prints.

    ``skew`` follows **VASP's** definition, ``3(sigma_iso -
    sigma_22)/Omega`` (LCHIMAG wiki), on the shielding scale with
    ascending principal values. That is the *same number* as the
    literature's ``3(delta_22 - delta_iso)/Omega`` on the descending
    shift scale -- the ordering and the numerator invert together, so
    they cancel. See the module docstring; the apparent sign conflict is
    an artefact of comparing the two formulas without their orderings.

    ``skew`` is ``0.0`` when ``span`` is zero, where VASP itself prints
    "IF SPAN.EQ.0, THEN SKEW IS ILL-DEFINED" -- the value is a
    placeholder for an undefined quantity, not a measurement.
    """

    isotropic: float
    span: float
    skew: float


@dataclass(frozen=True)
class Haeberlen:
    """``(isotropic, anisotropy, asymmetry)`` in the Haeberlen labelling
    (module docstring).

    ``anisotropy`` is the **reduced** anisotropy ``sigma_zz -
    sigma_iso``; the "full" anisotropy some authors use is 3/2 of it
    (``sigma_zz - (sigma_xx + sigma_yy)/2``), available as
    ``full_anisotropy`` rather than silently substituted, since the two
    differ by exactly the factor that makes an unexplained 1.5x.

    ``asymmetry`` is in ``[0, 1]`` by construction, and that is asserted
    -- it is the invariant that catches a mislabelled axis.
    """

    isotropic: float
    anisotropy: float
    asymmetry: float

    @property
    def full_anisotropy(self) -> float:
        return 1.5 * self.anisotropy


@dataclass(frozen=True)
class EFGParameters:
    """EFG principal components sorted by **magnitude** (``|V_zz| >=
    |V_yy| >= |V_xx|``), the quadrupolar asymmetry, and -- only if a
    quadrupole moment was supplied -- ``C_Q``.

    ``v_*`` are in the tensor's own units (V/Angstrom^2 from VASP's
    OUTCAR; note a Magres file's ``efg`` is in atomic units instead).
    ``c_q_mhz`` is MHz.
    """

    v_xx: float
    v_yy: float
    v_zz: float
    eta_q: float
    c_q_mhz: float | None = None


def _symmetric_eigenvalues(tensor) -> np.ndarray:
    """Eigenvalues of the tensor's symmetric part, ascending.

    Symmetrised first, deliberately: VASP prints both an unsymmetrised
    and a symmetrised tensor, an antisymmetric part does not contribute
    to any of the parameters below, and ``np.linalg.eigvalsh`` would
    silently use only the lower triangle of a non-symmetric input.
    """
    array = np.asarray(tensor, dtype=float)
    if array.shape != (3, 3):
        raise ValueError(f"expected a 3x3 tensor, got shape {array.shape}")
    return np.linalg.eigvalsh((array + array.T) / 2.0)


def principal_values(tensor) -> PrincipalValues:
    """Ascending principal components of ``tensor`` (Mehring)."""
    eigenvalues = _symmetric_eigenvalues(tensor)
    return PrincipalValues(*(float(value) for value in eigenvalues))


def herzfeld_berger(source) -> HerzfeldBerger:
    """``HerzfeldBerger`` from a 3x3 tensor or a ``PrincipalValues``."""
    values = source if isinstance(source, PrincipalValues) else principal_values(source)
    isotropic = values.isotropic
    span = values.sigma_33 - values.sigma_11
    skew = 0.0 if span == 0.0 else 3.0 * (isotropic - values.sigma_22) / span
    return HerzfeldBerger(isotropic=isotropic, span=span, skew=skew)


def principal_from_herzfeld_berger(hb: HerzfeldBerger) -> PrincipalValues:
    """Invert ``HerzfeldBerger`` back to principal values.

    Always solvable, which is why this is the route to a Haeberlen
    description of VASP's output: VASP's per-ion summary line
    (``iso_shield span skew``) is always printed, while the raw tensor
    block is not, and the same three numbers determine everything.

    Inverting VASP's own definitions (module docstring):
    ``sigma_22 = sigma_iso - kappa*Omega/3``, then ``sigma_33`` and
    ``sigma_11`` from ``Omega`` and the trace.
    """
    if hb.span == 0.0:
        return PrincipalValues(hb.isotropic, hb.isotropic, hb.isotropic)
    sigma_22 = hb.isotropic - hb.skew * hb.span / 3.0
    sigma_33 = hb.isotropic + hb.skew * hb.span / 6.0 + hb.span / 2.0
    sigma_11 = sigma_33 - hb.span
    # Sorted rather than trusted: for |kappa| > 1 (which VASP should
    # never print, but a hand-edited or corrupted OUTCAR could) the
    # closed form above can come out unordered, and PrincipalValues
    # refuses a non-ascending triple.
    return PrincipalValues(*sorted((float(sigma_11), float(sigma_22), float(sigma_33))))


def haeberlen(source) -> Haeberlen:
    """``Haeberlen`` from a 3x3 tensor, ``PrincipalValues`` or a
    ``HerzfeldBerger``.

    The labelling is done here and nowhere else: sort the three values
    by ``|value - isotropic|``, then ``zz`` is the largest deviation,
    ``xx`` the middle one and ``yy`` the smallest. Getting ``xx``/``yy``
    the wrong way round negates ``asymmetry`` -- see the module
    docstring.
    """
    if isinstance(source, HerzfeldBerger):
        values = principal_from_herzfeld_berger(source)
    elif isinstance(source, PrincipalValues):
        values = source
    else:
        values = principal_values(source)

    isotropic = values.isotropic
    array = values.as_array()
    order = np.argsort(np.abs(array - isotropic))  # ascending deviation
    sigma_yy, sigma_xx, sigma_zz = array[order]

    anisotropy = float(sigma_zz - isotropic)
    asymmetry = 0.0 if anisotropy == 0.0 else float((sigma_yy - sigma_xx) / anisotropy)
    return Haeberlen(isotropic=isotropic, anisotropy=anisotropy, asymmetry=asymmetry)


def efg_parameters(tensor, quadrupole_moment_mb: float | None = None) -> EFGParameters:
    """EFG parameters from a 3x3 tensor, by magnitude-sorted eigenvalues.

    ``quadrupole_moment_mb``: Q in millibarn. Given, ``c_q_mhz`` is
    computed; omitted, it stays ``None`` -- a nucleus with no quadrupole
    moment (I <= 1/2) has no C_Q at all, and inventing one would be
    worse than leaving the field empty.
    """
    eigenvalues = _symmetric_eigenvalues(tensor)
    ordered = eigenvalues[np.argsort(np.abs(eigenvalues))]  # ascending |V|
    v_xx, v_yy, v_zz = (float(value) for value in ordered)
    eta_q = 0.0 if v_zz == 0.0 else (v_xx - v_yy) / v_zz
    c_q = None if quadrupole_moment_mb is None else cq_from_vzz(v_zz, quadrupole_moment_mb)
    return EFGParameters(v_xx=v_xx, v_yy=v_yy, v_zz=v_zz, eta_q=eta_q, c_q_mhz=c_q)


def cq_from_vzz(v_zz_v_per_a2: float, q_mb: float) -> float:
    """``C_Q`` (MHz) ``= e Q V_zz / h`` (VASP wiki, LEFG: "Cq=e*Q*V_zz/h"),
    from CODATA-2018 (SI-exact) constants rather than a borrowed
    unit-conversion literal.

    Q in mb (1 mb = 1e-31 m^2), ``V_zz`` in V/Angstrom^2 (1/Angstrom^2 =
    1e20 /m^2). Cross-checks to 5 significant figures against the
    independent, commonly-cited atomic-units form ``C_Q[MHz] = 234.9647
    * Q[barn] * V_zz[a.u.]`` (1 a.u. of EFG = 97.174 V/Angstrom^2), which
    takes a wholly different unit path.

    VASP's own warning applies to the result: "Several definitions of Cq
    are used in the NMR community, ensure that you are comparing between
    the same definitions in calculation and experiment."
    """
    q_m2 = q_mb * 1e-31
    v_zz_v_per_m2 = v_zz_v_per_a2 * 1e20
    return _ELEMENTARY_CHARGE_C * q_m2 * v_zz_v_per_m2 / _PLANCK_J_S / 1e6
