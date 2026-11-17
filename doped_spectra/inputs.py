"""Generation of VASP input sets for each spectroscopy, starting from a
relaxed (defect) supercell — typically the CONTCAR of a doped defect
relaxation, or a ``doped`` ``DefectEntry``.

Philosophy: mirror doped's approach — sensible, documented defaults that the
user can override with ``user_incar_settings``. All settings below target
VASP 6.6.0 (what these inputs were written and tested against; later
versions not re-checked) and PBE(+U) semiconductors; hybrid caveats are
flagged inline.

Everything here produces plain pymatgen ``Incar`` objects (plus displaced
structures where relevant) so it stays HPC-agnostic; job submission is up to
the user (or a later atomate2/jobflow layer).
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from typing import Sequence

import numpy as np
from pymatgen.io.vasp.inputs import Incar

__all__ = [
    "force_ispin2",
    "plain_incar_value",
    "phonon_incar",
    "born_charges_incar",
    "raman_dielectric_incar",
    "DIELECTRIC_METHODS",
    "nmr_shielding_incar",
    "nmr_efg_incar",
    "nmr_hyperfine_incar",
    "HEAVY_ELEMENT_Z_THRESHOLD",
    "xas_sch_incar",
    "xps_initial_state_incar",
    "optical_incar",
    "tas_incar",
    "pdos_incar",
    "cc_static_incar",
]

# Atomic number at and above which this package turns on VASP's
# scalar-relativistic NMR shieldings (LZORA) by default.
#
# **A pragmatic cut-off, not a physical boundary. Nobody should read it
# as an established threshold: there isn't one.** 37 is simply the start
# of period 5 (Rb), picked so that "period 5 and heavier" gets the
# scalar-relativistic treatment, which covers this package's own CdTe
# target (Cd = 48, Te = 52) where relativistic effects on a heavy
# nucleus's shielding are not a small correction. The VASP LZORA page
# says only that the tag "yields ZORA scalar-relativistic chemical
# shieldings"; it names no element range, and no source consulted here
# does either. It is a named, overridable parameter everywhere it is
# used (nmr_shielding_incar's heavy_element_z_threshold) precisely
# because it is a judgement call rather than a fact.
HEAVY_ELEMENT_Z_THRESHOLD = 37

# Tight electronic convergence common to all finite-difference/response calcs.
_BASE = {
    "PREC": "Accurate",
    "EDIFF": 1e-8,
    "LREAL": False,
    "ADDGRID": True,
    "ISMEAR": 0,
    "SIGMA": 0.01,
    "LWAVE": False,
    "LCHARG": False,
    "NELM": 200,
    "LASPH": True,  # consistent with doped defaults
}


# Known issue (docs/pitfalls.md, "Known issues"): on one VASP 6.6.0 build,
# every ISPIN=1 run returns a wrong total energy and stress, while forces,
# Born charges, eigenvalues and NMR shieldings agree with ISPIN=2. The
# cure is ISPIN=2 with an all-zero MAGMOM, and force_ispin2 applies it to
# every INCAR built inside it -- in _merge, because every builder in this
# module goes through _merge and nothing else assembles an INCAR.


@dataclass
class _ForcedISPIN2:
    natoms: int
    structure_has_moments: bool
    source: str
    applied: int = 0  # INCARs built with the change, so a caller can say so


_FORCED_ISPIN2: ContextVar[_ForcedISPIN2 | None] = ContextVar("forced_ispin2", default=None)


@contextmanager
def force_ispin2(structure, *, source: str = "inputs.force_ispin2"):
    """Write ``ISPIN = 2`` with ``MAGMOM = <natoms>*0.0`` into every
    INCAR built inside this block that would otherwise run at ISPIN=1.

    The workaround for the VASP 6.6.0 build in ``docs/pitfalls.md``
    ("Known issues"), whose ISPIN=1 total energies are wrong. ``spec ...
    setup --force-ispin2`` and ``DOPED_SPECTRA_FORCE_ISPIN2=1`` wrap the
    setup in this; from Python, wrap the ``generate_*_calculation`` call.
    ``structure`` supplies the atom count (every structure a setup writes
    has the same one) and says whether moments are already present.

    Left alone, each for its own reason:

    - an INCAR already at ``ISPIN=2`` (hyperfine, or asked for): its
      MAGMOM, or VASP's default, is someone's deliberate choice;
    - a non-collinear one (``LNONCOLLINEAR``/``LSORBIT``): not an ISPIN=1
      run, and its MAGMOM would need three values per atom;
    - an ``LCHIMAG`` one, with a warning: ``nmr_shielding_incar`` refuses
      ISPIN=2, and the shielding is unaffected by the defect anyway.

    ``MAGMOM`` is not zeroed when the settings already carry one, or when
    the structure has non-zero site moments -- this module never
    transcribes those into MAGMOM, so that case warns instead.

    Yields the state, whose ``applied`` counts the INCARs it changed.
    """
    magmoms = structure.site_properties.get("magmom")
    has_moments = magmoms is not None and any(
        np.any(np.asarray(m, dtype=float)) for m in magmoms
    )
    state = _ForcedISPIN2(len(structure), bool(has_moments), source)
    token = _FORCED_ISPIN2.set(state)
    try:
        yield state
    finally:
        _FORCED_ISPIN2.reset(token)


def _is_ispin1(settings) -> bool:
    """Would VASP run these settings collinear and spin-unpolarised?"""
    if settings.get("LNONCOLLINEAR") or settings.get("LSORBIT"):
        return False
    return settings.get("ISPIN", 1) != 2


def _apply_forced_ispin2(d: dict, user: dict, forced: _ForcedISPIN2) -> None:
    if not _is_ispin1(d):
        return
    if d.get("LCHIMAG"):
        warnings.warn(
            f"{forced.source}: leaving this LCHIMAG INCAR at ISPIN=1. "
            "nmr_shielding_incar refuses ISPIN=2 (LCHIMAG is the orbital "
            "response only, see docs/nmr_validity.md), and a shielding does "
            "not need the workaround: on the affected build ISPIN=1 and "
            "ISPIN=2 shieldings agree to within 0.01 ppm (docs/pitfalls.md, "
            "'Known issues').",
            stacklevel=4,
        )
        return
    if "ISPIN" in user:
        warnings.warn(
            f"{forced.source}: overriding ISPIN={user['ISPIN']!r} from the "
            "INCAR settings with ISPIN=2.",
            stacklevel=4,
        )
    d["ISPIN"] = 2
    forced.applied += 1
    if "MAGMOM" in d:
        return
    if forced.structure_has_moments:
        warnings.warn(
            f"{forced.source}: the structure carries magnetic moments, so "
            "MAGMOM is not zeroed -- but they are not copied into MAGMOM "
            "either, so VASP will start every atom from its own default. "
            "Set MAGMOM explicitly (--incar MAGMOM=...).",
            stacklevel=4,
        )
        return
    d["MAGMOM"] = [0.0] * forced.natoms


def _warn_total_energies_at_ispin1(incars, what: str, *, stacklevel: int) -> None:
    """Warn when a setup whose result is built from total energies is
    about to write ISPIN=1 -- the quantity the known issue corrupts.

    ``what`` names the setup and the energies it depends on.
    """
    if not any(_is_ispin1(incar) for incar in incars):
        return
    warnings.warn(
        f"{what} -- and these INCARs run at ISPIN=1. On the VASP 6.6.0 "
        "build in docs/pitfalls.md ('Known issues'), every ISPIN=1 run "
        "returns a wrong total energy (+8.76 eV/atom on a 64-atom CdTe PBE "
        "cell) while forces and eigenvalues are unaffected. If you run on "
        "that build, set up again with --force-ispin2 (or "
        "DOPED_SPECTRA_FORCE_ISPIN2=1; from Python, inside "
        "inputs.force_ispin2(structure)) to write ISPIN=2 with "
        "MAGMOM = <natoms>*0.0.",
        stacklevel=stacklevel + 1,
    )


def plain_incar_value(value):
    """A setting as pymatgen's INCAR writer needs it: a list for anything
    list-like, Python scalars inside.

    The writer formats a ``list`` the way VASP reads it (``MAGMOM = 2*5.0
    2*0.6``) and passes everything else through ``str``. A tuple came out
    as ``MAGMOM = (5.0, 5.0, 0.6, 0.6)``, an integer array as ``LDAUL =
    [ 2 -1]``, and a float-array MAGMOM raised from inside pymatgen. VASP
    does not read the bracketed forms as the numbers meant.
    """
    if isinstance(value, np.ndarray):
        value = value.tolist()
    elif isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [plain_incar_value(item) for item in value]
    return value


def _merge(base: dict, extra: dict, user: dict | None) -> Incar:
    d = {**base, **extra}
    if user:
        d.update(user)
    d = {tag: plain_incar_value(value) for tag, value in d.items()}
    forced = _FORCED_ISPIN2.get()
    if forced is not None:
        _apply_forced_ispin2(d, user or {}, forced)
    return Incar(d)


def phonon_incar(user_incar_settings: dict | None = None) -> Incar:
    """Static-force calculation for Phonopy finite displacements.

    Use with displaced supercells from ``phonopy -d``. Symmetry is kept ON
    (Phonopy handles the reduction); forces need tight EDIFF.
    """
    extra = {"IBRION": -1, "NSW": 0}
    return _merge(_BASE, extra, user_incar_settings)


def born_charges_incar(user_incar_settings: dict | None = None) -> Incar:
    """Born effective charges + high-frequency dielectric tensor via DFPT
    (LEPSILON), needed for IR intensities and LO-TO splitting (BORN file).

    Caveats:
    - LEPSILON is *not* compatible with hybrid functionals: use
      LCALCEPS=.TRUE. (finite electric field) instead. ``LHFCALC=.TRUE.``
      in ``user_incar_settings`` is therefore **rejected** here, the same
      way ``nmr_shielding_incar`` rejects it for LCHIMAG -- both are
      linear-response tags VASP does not implement for exact exchange.
      (The counterpart guard, a hybrid *structure* probed semilocally,
      is ``from_doped.MIXED_THEORY_UNSUPPORTED``.)
    - For *charged* defect supercells DFPT with a jellium background is
      delicate — the Born charges it returns are not the physical ones, and
      no post-hoc correction repairs that. Compute them on a neutral cell
      and combine them with the charged cell's own modes via
      ``ir.gamma_point_ir_spectrum``'s ``born_from=`` (CLI:
      ``spec ir parse --born-from``), which states the approximation,
      records the donor, and refuses a donor that is not the same cell.
    - **NCORE**: this calculation sets ``LPEAD=True`` (needed for
      ``LEPSILON``), and VASP's own runtime message is explicit that "The
      PEAD routines do not work for NCORE /= 1" -- so ``NCORE`` is forced
      to 1 here unconditionally, with a warning only when the user's
      ``user_incar_settings`` explicitly requested something else (an
      unset ``NCORE`` is silently set to 1, same as any other default).
      Also applies to ``raman_dielectric_incar``, which delegates here.
    """
    user = dict(user_incar_settings or {})
    if user.get("LHFCALC"):
        raise ValueError(
            "LEPSILON does not support hybrid functionals (LHFCALC=.TRUE.): "
            "VASP's own documentation states DFPT does not support HF or "
            "hybrid functionals, the same restriction that makes "
            "nmr_shielding_incar reject LCHIMAG+LHFCALC. LCALCEPS=.TRUE. "
            "(finite field) is the hybrid-compatible route to the Born "
            "charges -- several times the cost of one DFPT run, which is "
            "affordable for IR's single born_charges/ calculation and "
            "usually prohibitive for Raman's 6N displaced cells. Otherwise "
            "use a semi-local (PBE(+U)) functional for the dielectric "
            "response."
        )
    user = _pead_ncore(user, "LPEAD=True (needed for LEPSILON)", stacklevel=2)

    extra = {"IBRION": -1, "NSW": 0, "LEPSILON": True, "LPEAD": True}
    return _merge(_BASE, extra, user)


def _pead_ncore(user: dict, uses: str, stacklevel: int = 2) -> dict:
    """``user`` with NCORE = 1, warning if it asked for something else:
    VASP's own runtime message is that "The PEAD routines do not work for
    NCORE /= 1", and both LEPSILON (LPEAD) and LCALCEPS (finite fields,
    EFIELD_PEAD) go through them."""
    ncore = user.get("NCORE")
    if ncore is not None and ncore != 1:
        warnings.warn(
            f"Forcing NCORE=1 (was {ncore!r}): this calculation uses "
            f"{uses}, and VASP's own runtime message states 'The PEAD "
            "routines do not work for NCORE /= 1' -- drop NCORE from "
            "user_incar_settings or set it to 1 explicitly to silence this "
            "warning.",
            stacklevel=stacklevel + 1,
        )
    return {**user, "NCORE": 1}


#: How a dielectric tensor is computed at each Raman-displaced geometry.
DIELECTRIC_METHODS = ("lepsilon", "lcalceps")


def raman_dielectric_incar(
    user_incar_settings: dict | None = None, method: str = "lepsilon"
) -> Incar:
    """Dielectric-tensor calculation at a mode-displaced geometry, for the
    finite-difference Raman workflow (d(eps)/dQ along each eigendisplacement).

    Displaced POSCARs should be generated with the Phonopy-Spectroscopy
    ``raman_disp`` machinery (see ``doped_spectra.raman``).

    ``method``:

    - ``"lepsilon"`` (default): density-functional perturbation theory,
      exactly ``born_charges_incar`` (and its NCORE=1 PEAD constraint).
      One linear-response calculation per geometry, with no finite-
      difference error in eps; not available for hybrid functionals. On a
      large magnetic DFT+U cell it can be very slow: several days per
      structure on 104-atom NFPP.
    - ``"lcalceps"``: LCALCEPS, eps as the derivative of the polarisation
      in small finite electric fields (Berry phase). Several self-
      consistent calculations in a field per geometry instead of one
      linear-response step, which is often the cheaper trade on a large
      cell; it also works with hybrid functionals, so ``LHFCALC`` is
      accepted here. eps then carries a finite-difference error from the
      field size (VASP's EFIELD_PEAD, left at VASP's default unless set in
      ``user_incar_settings``), and the field must not be strong enough to
      close the gap. It still goes through the PEAD routines, so NCORE=1
      is forced as for LEPSILON.

    Every displaced geometry of one Raman calculation must use the same
    method: d(eps)/dQ is a difference between them.
    """
    method = str(method).strip().lower()
    if method not in DIELECTRIC_METHODS:
        raise ValueError(f"method must be one of {list(DIELECTRIC_METHODS)}, got {method!r}")
    if method == "lepsilon":
        return born_charges_incar(user_incar_settings)

    user = dict(user_incar_settings or {})
    if user.get("LEPSILON"):
        raise ValueError(
            "method='lcalceps' computes eps from finite fields, but LEPSILON is "
            "also set in the INCAR overrides, which asks VASP for DFPT as well. "
            "Drop LEPSILON, or use method='lepsilon'."
        )
    user = _pead_ncore(user, "LCALCEPS (finite fields, EFIELD_PEAD)", stacklevel=2)
    extra = {"IBRION": -1, "NSW": 0, "LCALCEPS": True}
    return _merge(_BASE, extra, user)


def nmr_shielding_incar(
    user_incar_settings: dict | None = None,
    *,
    structure=None,
    relativistic: str = "auto",
    heavy_element_z_threshold: int = HEAVY_ELEMENT_Z_THRESHOLD,
    spin_orbit_shift: bool = False,
) -> Incar:
    """Chemical shielding tensors via linear response (LCHIMAG).

    Non-magnetic insulators only, and that is now enforced rather than
    implied: ``ISPIN=2`` is **rejected** here, because LCHIMAG computes
    only the orbital response and VASP will run it on a spin-polarised
    cell quite happily, returning a shielding with the dominant
    (Fermi-contact) term of a paramagnetic shift simply missing. See
    ``nmr_validity.py`` for the full argument and ``inputs.
    nmr_hyperfine_incar`` for what to run instead.

    Relativistic treatment (VASP 6.6.0+)
    -------------------------------------
    ``relativistic``:

    - ``"auto"`` (default): set ``LZORA=.TRUE.`` if ``structure`` is
      given and any species has ``Z >= heavy_element_z_threshold``
      (see that constant -- a chosen convention, not a sourced one).
      Without a ``structure`` there is nothing to decide from, so
      nothing is set.
    - ``"zora"`` / ``"none"``: force it on or off. **``"none"`` is the
      pre-6.6.0-equivalent path**: LZORA does not exist before VASP
      6.6.0, so a calculation already launched (or a published one) that
      predates it is reproduced with ``relativistic="none"``, which
      writes exactly the INCAR this function wrote before the tag was
      added -- and, with it, the ``vasp_gam`` dispatch a Gamma-only cell
      used to get.

    ``LZORA`` "yields ZORA scalar-relativistic chemical shieldings in
    NMR" (its wiki page), defaults to ``.FALSE.`` in VASP, and needs
    ``vasp_std`` -- not ``vasp_gam``, even at a single Gamma point, which
    ``vasp_binary.vasp_binary_for`` knows about.

    ``spin_orbit_shift`` (``LSOSHIFT``) adds the spin-orbit contribution
    to the shielding. **Never enabled automatically**, for two reasons
    from its own wiki page: it "requires the ``vasp_ncl`` executable",
    i.e. a materially different (non-collinear) calculation than a plain
    LCHIMAG run, and VASP states "We do **not** recommend using LZORA = T
    and LSOSHIFT = T together, since it gives worse results, although
    being formally correct" -- so asking for both warns. Its VASP default
    is ``LSOSHIFT = LSORBIT``, i.e. already off in a collinear run.

    Caveats: insulators only, no hybrids, needs a well-converged k-mesh
    (increase 1x1x1 -> 2x2x2 -> ... until shifts are converged to
    0.1 ppm, per the VASP tutorial below); any standard POTCAR works (GIPAW
    reconstructs the response from the PAW projectors already there, no
    special potentials needed). Convert isotropic shielding to shifts with
    a reference compound computed at identical settings (see
    ``nmr.nmr_shifts``).

    Hard constraints below are sourced directly from the VASP wiki (LCHIMAG,
    NLSPLINE, LNMR_SYM_RED, and the "Calculating the chemical shieldings"
    tutorial), checked against VASP 6.6.x rather than assumed by analogy
    with other linear-response tags (LEPSILON etc.) -- see each comment/
    ``raise``/``warn`` below for what's actually enforced and why, and what
    was checked but found to have no documented hard constraint:

    - **Metals**: LCHIMAG "only works for non-metallic systems... Smearing
      schemes intended for metals can generate nonsense" -- an ``ISMEAR``
      of 1 or higher (Methfessel-Paxton, a metallic smearing scheme) is
      rejected outright (not just warned about): the failure mode is
      silently wrong numbers, not a crash, so there's nothing a warning
      would let the user safely proceed past.
    - **Hybrids**: ``LHFCALC=.TRUE.`` is rejected. Not stated on the
      LCHIMAG page itself, but stated for the sibling linear-response tag
      LEPSILON ("does not support HF or hybrid functionals") and
      consistent with GIPAW linear-response theory generally not covering
      exact exchange -- flagged as a caveat rather than a certainty, since
      the LCHIMAG-specific statement isn't in the docs.
    - **NLSPLINE vs LREAL**: the NLSPLINE wiki page states projectors
      should use spline interpolation "if and only if ... LREAL=.FALSE.
      and LCHIMAG=.TRUE." -- so this is derived automatically from the
      effective ``LREAL`` (default ``False``, see ``_BASE``) rather than
      left to the user: ``NLSPLINE`` is forced to ``True`` when
      ``LREAL=False`` and to ``False`` otherwise, warning if the user's
      explicit request disagreed.
    - **LNMR_SYM_RED**: wiki default is ``.FALSE.``, but "In case of any
      doubt, set LNMR_SYM_RED=.TRUE." -- and it only matters "if the use
      of symmetry is switched on, i.e. ISYM > 0" (the VASP default, since
      nothing here sets ISYM). An explicit ``LNMR_SYM_RED=False`` is forced
      back to ``True`` with a warning *unless* the user has also passed
      ``ISYM<=0``, where the wiki says the flag is a no-op anyway.
    - **NPAR**: not documented as broken for LCHIMAG specifically, but a
      VASP-forum-reported DFPT bug on the closely related LOPTICS
      band-parallelisation path only reproduces when ``NPAR`` is set, and
      modern VASP recommends ``NCORE`` over ``NPAR`` generally -- an
      explicit ``NPAR`` is dropped with a warning suggesting ``NCORE``
      instead, rather than risking the same class of bug here.
    - **NCORE / KPAR**: checked the LCHIMAG, ICHIBARE and LNMR_SYM_RED wiki
      pages -- no documented hard incompatibility found, so both are left
      untouched (normal HPC tuning, same as everywhere else in this file).
    """
    user = dict(user_incar_settings or {})

    if user.get("ISPIN") == 2 or user.get("LNONCOLLINEAR") or user.get("LSORBIT"):
        raise ValueError(
            "LCHIMAG computes only the *orbital* contribution to the "
            "chemical shielding, so a spin-polarised (ISPIN=2 / "
            "non-collinear / spin-orbit) shielding calculation silently "
            "omits the Fermi contact term that dominates a paramagnetic "
            "shift -- and VASP does not refuse it (its LCHIMAG page never "
            "mentions ISPIN, and the 6.4.3 changelog fixed rather than "
            "removed the ISPIN=2 path). Run inputs.nmr_hyperfine_incar "
            "(LHYPERFINE, which requires ISPIN=2) plus inputs.nmr_efg_incar "
            "for a magnetic system, and see docs/nmr_validity.md."
        )

    if user.get("LHFCALC"):
        raise ValueError(
            "LCHIMAG does not support hybrid functionals (LHFCALC=.TRUE.): "
            "not supported for the sibling linear-response tag LEPSILON "
            "either (VASP wiki: 'does not support HF or hybrid "
            "functionals'), and GIPAW linear-response theory generally "
            "doesn't cover exact exchange. Use a semi-local (PBE(+U)) "
            "functional for the shielding calculation."
        )

    ismear = user.get("ISMEAR")
    if ismear is not None and ismear >= 1:
        raise ValueError(
            f"ISMEAR={ismear} is a metallic smearing scheme; LCHIMAG "
            "'only works for non-metallic systems ... Smearing schemes "
            "intended for metals can generate nonsense' (VASP wiki, "
            "LCHIMAG). Use ISMEAR=0 (Gaussian, the default here) or a "
            "negative (tetrahedron) scheme instead."
        )

    if "NPAR" in user:
        warnings.warn(
            "Dropping NPAR for a LCHIMAG calculation: not documented as "
            "broken for LCHIMAG specifically, but a VASP-forum-reported "
            "DFPT bug on the related LOPTICS band-parallelisation path "
            "only reproduces when NPAR is set, and modern VASP recommends "
            "NCORE over NPAR generally -- set NCORE instead if you need to "
            "control parallelisation.",
            stacklevel=2,
        )
        user = {k: v for k, v in user.items() if k != "NPAR"}

    isym = user.get("ISYM")
    symmetry_on = isym is None or isym > 0
    if user.get("LNMR_SYM_RED") is False and symmetry_on:
        warnings.warn(
            "Forcing LNMR_SYM_RED=True: the VASP wiki recommends 'in case "
            "of any doubt, set LNMR_SYM_RED=.TRUE.' whenever symmetry is "
            "on (ISYM > 0, the default here since ISYM isn't set) -- pass "
            "ISYM<=0 explicitly if you really want LNMR_SYM_RED=False "
            "(where the wiki says it becomes a no-op anyway).",
            stacklevel=2,
        )
        user.pop("LNMR_SYM_RED", None)

    lreal = user.get("LREAL", _BASE["LREAL"])
    reciprocal_space_projectors = lreal is False
    requested_nlspline = user.pop("NLSPLINE", None)
    if reciprocal_space_projectors:
        if requested_nlspline is False:
            warnings.warn(
                "Forcing NLSPLINE=True: the VASP wiki advises it "
                "'if and only if PAW projectors are applied in reciprocal "
                "space and chemical shifts are calculated, i.e. if and "
                "only if LREAL=.FALSE. and LCHIMAG=.TRUE.' (NLSPLINE "
                "wiki), which is the case here.",
                stacklevel=2,
            )
        nlspline = True
    else:
        if requested_nlspline:
            warnings.warn(
                "Forcing NLSPLINE=False: only advised when LREAL=.FALSE. "
                "(NLSPLINE wiki, 'if and only if ... LREAL=.FALSE.'), but "
                f"LREAL={lreal!r} here.",
                stacklevel=2,
            )
        nlspline = False

    if relativistic not in ("auto", "zora", "none"):
        raise ValueError(
            f'relativistic must be "auto", "zora" or "none", got {relativistic!r}'
        )
    if relativistic == "auto":
        heavy = (
            structure is not None
            and any(
                specie.Z >= heavy_element_z_threshold
                for specie in structure.composition.elements
            )
        )
        zora = bool(heavy)
    else:
        zora = relativistic == "zora"

    if zora and spin_orbit_shift:
        warnings.warn(
            "Both LZORA and LSOSHIFT requested: VASP's own LZORA/LSOSHIFT "
            "pages say 'We do not recommend using LZORA = T and LSOSHIFT = "
            "T together, since it gives worse results, although being "
            "formally correct'. Pass relativistic='none' to use the "
            "spin-orbit shift alone.",
            stacklevel=2,
        )

    extra = {
        "IBRION": -1,
        "NSW": 0,
        "LCHIMAG": True,
        "DQ": 0.001,
        "ICHIBARE": 1,
        "LNMR_SYM_RED": True,
        "NLSPLINE": nlspline,
    }
    if zora:
        extra["LZORA"] = True
    if spin_orbit_shift:
        extra["LSOSHIFT"] = True
    return _merge(_BASE, extra, user)


def nmr_efg_incar(
    quad_efg: list[float] | None = None,
    user_incar_settings: dict | None = None,
) -> Incar:
    """Electric-field-gradient tensors (quadrupolar NMR) via LEFG.

    ``quad_efg``: nuclear quadrupole moments in mb (millibarn), **one value
    per atomic species** (not per atom) in POTCAR order -- i.e. the same
    order as ``pymatgen.io.vasp.inputs.Poscar(structure).site_symbols``, not
    ``natoms`` values (VASP wiki, QUAD_EFG: "specifies the nuclear
    quadrupole moment ... for each atomic species, in the same order as in
    the POTCAR file"). Species with no quadrupolar isotope of interest
    (spin <= 1/2) get 0.0 -- see ``nmr.QUAD_EFG_MOMENTS``/``nmr.
    quad_efg_for`` for a lookup table and ordering helper covering CdTe's
    own species plus common dopants (Cl, Ga, As, ...).

    Unlike ``nmr_shielding_incar``/LCHIMAG, LEFG is a single ground-state
    calculation (no k-derivative linear response), and the LEFG wiki page
    documents no ISYM/LREAL/hybrid/NPAR constraints -- checked directly,
    nothing enforced here beyond the shared ``_BASE`` defaults.

    **``ISPIN=2`` is fine here, deliberately unlike the shielding set.**
    The EFG is a property of the ground-state charge density at the
    nucleus, not a magnetic response, and the LEFG page documents no
    spin-polarisation restriction -- which is what makes this the one
    NMR observable available for a paramagnet without any extra
    machinery (``docs/nmr_validity.md``). Pass ``ISPIN=2`` (and
    ``MAGMOM``) through ``user_incar_settings`` as usual; the density
    convergence that matters is already ``_BASE``'s ``EDIFF=1e-8`` with
    ``PREC=Accurate``.
    """
    extra: dict = {"IBRION": -1, "NSW": 0, "LEFG": True}
    if quad_efg is not None:
        extra["QUAD_EFG"] = quad_efg
    return _merge(_BASE, extra, user_incar_settings)


def nmr_hyperfine_incar(
    ngyromag: Sequence[float],
    user_incar_settings: dict | None = None,
    *,
    post_scf: bool = False,
) -> Incar:
    """Hyperfine tensors (LHYPERFINE): the Fermi contact coupling A_iso
    plus its dipolar part, in MHz.

    This is the observable that makes a paramagnetic system tractable
    here -- the contact term dominates a paramagnetic shift, and the
    orbital response ``LCHIMAG`` computes does not contain it at all.

    Settings follow VASP's own "Calculating the hyperfine-coupling
    constant" tutorial page, whose example INCAR is ``PREC = Accurate``,
    ``ENCUT = 400``, ``EDIFF = 1E-6``, ``ISMEAR = 0; SIGMA = 0.01``,
    ``LHYPERFINE = .TRUE.``, ``NGYROMAG = ...``, ``LASPH = .TRUE.``,
    ``ISPIN = 2``. Everything except ``NGYROMAG``/``LHYPERFINE``/
    ``ISPIN`` is already this file's ``_BASE`` (with a *tighter*
    ``EDIFF``, 1e-8 against that page's stated "minimum of 1E-6 eV").
    ``ENCUT`` is deliberately **not** set here, as everywhere else in
    this module: it belongs to the user's own convergence, and the page
    itself only gives 400 as an example.

    Parameters
    ----------
    ngyromag
        Nuclear gyromagnetic ratios in MHz/T, **one per atomic species,
        in POTCAR order** -- build it with ``nmr.ngyromag_for``, which
        also refuses to invent a value it has no source for. Required,
        with no default, because VASP's own default (``NTYP*1.0``)
        silently scales every reported coupling by a placeholder and
        produces a normal-looking table of meaningless MHz values -- the
        single worst failure mode of this calculation (see
        ``nmr._require_ngyromag``, which refuses such an OUTCAR at parse
        time).
    post_scf
        ``True`` writes ``ISTART=1, NELM=1``, i.e. read a converged
        ``WAVECAR`` and evaluate the hyperfine tensors without a fresh
        SCF -- the pattern that page describes ("with ISTART = 1 and
        NELM = 1"). The WAVECAR has to come from a calculation of the
        *same* cell at the *same* ``ENCUT``/``ISPIN``/functional; nothing
        here can check that, so it is opt-in.

    Notes
    -----
    **Sensitivity.** The contact coupling samples the spin density at
    the nucleus, so it is more sensitive than a total energy to
    ``ENCUT``, ``EDIFF``, the k-mesh *and* the functional -- and the
    functional choice is left to the caller on purpose. GGA+U typically
    underestimates the spin transfer onto the ligand, and hybrid
    functionals are the common choice in the paramagnetic-NMR
    literature; this package does not pick one for you, because that
    choice changes the answer and belongs in the write-up, not in a
    default. ``LHFCALC`` is therefore *not* rejected here, unlike in
    ``nmr_shielding_incar`` (where GIPAW linear response does not
    support it).

    **Core polarisation.** VASP excludes the core term A_1c from its
    A_tot column, and its own tutorial page states "It is important to
    include core contributions, as these can account for a significant
    portion of the Fermi contact term". Both are parsed and reported
    separately (``nmr.NMRSiteResult.a_tot_mhz`` /
    ``a_tot_plus_1c_mhz``); which to use is an explicit argument of the
    conversion step, not a default here.
    """
    values = [float(value) for value in ngyromag]
    if not values:
        raise ValueError(
            "ngyromag must have one gyromagnetic ratio (MHz/T) per atomic "
            "species, in POTCAR order -- see nmr.ngyromag_for. It has no "
            "default: VASP's own is NTYP*1.0, which makes every reported "
            "hyperfine coupling meaningless."
        )

    extra: dict = {
        "IBRION": -1,
        "NSW": 0,
        "LHYPERFINE": True,
        # Not a default that could be overridden into nonsense: the
        # LHYPERFINE page states "Spin-polarized calculations [ISPIN] = 2
        # must be used".
        "ISPIN": 2,
        "NGYROMAG": values,
    }
    if post_scf:
        extra["ISTART"] = 1
        extra["NELM"] = 1

    user = dict(user_incar_settings or {})
    if user.get("ISPIN") not in (None, 2):
        raise ValueError(
            f"LHYPERFINE requires ISPIN=2 ('Spin-polarized calculations "
            f"[ISPIN] = 2 must be used', VASP wiki), got ISPIN="
            f"{user['ISPIN']!r}."
        )
    return _merge(_BASE, extra, user)


def xas_sch_incar(
    clnt: int,
    edge: str = "K",
    cl_z: float = 1.0,
    method: str = "xch",
    nelect: float | None = None,
    nbands: int | None = None,
    user_incar_settings: dict | None = None,
) -> Incar:
    """Supercell core-hole (SCH) XAS calculation for one absorbing site
    (``ICORELEVEL=2``, final-state approximation).

    Checked directly against the VASP wiki's "Supercell core-hole
    calculations" tutorial and the ``ICORELEVEL``/``CH_SIGMA``/
    ``CH_NEDOS``/``CH_AMPLIFICATION`` pages while writing this (not assumed
    -- see ``xas.py``'s module docstring for exactly what is and isn't
    confirmed, and against which VASP version: **written and tested
    against 6.6.0**; the CLNT/CH_* tag names were not re-verified against a
    6.6.1 changelog).

    Parameters
    ----------
    clnt
        1-based index of the absorber's species block among the POSCAR/
        POTCAR species blocks -- **not** the element symbol and **not**
        the atom's site index. Earlier versions of this function took the
        element symbol here, which is wrong: the VASP wiki tutorial's own
        example is unambiguous (``POSCAR`` "Mg Mg O" with ``CLNT=1``
        selecting the *first* block, an isolated single Mg). Get this from
        ``xas.write_absorber_poscar``'s return value, not by hand.
    edge
        Absorption edge/core level, standard X-ray (Siegbahn) notation --
        (n, l): "K"=1s (1,0), "L1"=2s (2,0), "L23"=2p (2,1), "M1"=3s (3,0),
        "M23"=3p (3,1), "M45"=3d (3,2), "N1"=4s (4,0), "N23"=4p (4,1),
        "N45"=4d (4,2). VASP doesn't split spin-orbit sublevels (L2/L3,
        M4/M5, ...) for this tag, hence the combined labels. The M45/N45
        (3d/4d) entries are here for ``xps.py``'s final-state route (Cd
        3d, Te 3d/4d), which calls this function directly rather than
        duplicating an edge/level table -- this mapping is standard atomic
        /X-ray physics notation, not VASP-specific, so it wasn't
        separately re-verified against the wiki the way the K/L1/L23
        entries originally used by ``xas.py`` were.
    cl_z
        Core-hole charge (1.0 = full core hole; 0.5 = Slater transition
        state).
    method
        Final-state treatment of the excited electron -- a physical
        choice, not a detail, see ``xas.py``'s module docstring for the
        full trade-off (self-interaction error vs background-charge
        approximation):

        - ``"xch"`` (default, and VASP's own default for ICORELEVEL=2):
          excited-electron-and-core-hole -- the electron goes into the
          lowest conduction band, so the valence count is the ground
          count + CLZ. Without ``nelect``, ``NELECT`` is left unset and
          VASP adds the CLZ itself; with ``nelect`` (a charged cell, whose
          count has to be written anyway), ``NELECT = nelect + cl_z`` is
          written, because an explicit NELECT switches VASP's automatic
          increase off.
        - ``"fch"``: full core-hole -- the electron leaves the cell and
          its charge goes to a uniform (jellium) background instead,
          avoiding XCH's self-interaction error at the cost of that
          approximation. The valence count is the ground count, and it
          has to be written (``NELECT = nelect``), since leaving NELECT
          unset gets VASP's XCH default.

        The electron counts, and their sources. VASP wiki, "Supercell
        core-hole calculations": "By default, the XCH method is selected,
        since VASP automatically increases the number of electrons NELECT
        by CLZ if ICORELEVEL=2 is selected [...] To run an FCH
        calculation the setup is completely analogous to an XCH
        calculation except the number of electrons NELECT needs to be
        decreased by CLZ (or set to the value as it was used without
        ICORELEVEL=2)." -- i.e. FCH runs at the *ground* count, CLZ below
        XCH's. How the automatic increase is made is visible in
        ``tests/data/CdTe_bulk_XAS_TeK_OUTCAR`` (VASP 6.6.0, no NELECT in
        its INCAR): the absorber's ZVAL is reported as 7.00 instead of
        Te's 6.00, and NELECT = 577 = 32*12 + 31*6 + 1*7 is the default
        count from those raised ZVALs. A NELECT written in the INCAR
        therefore replaces it, CLZ included -- stated by VASP staff on
        the VASP forum ("Core-level calculation in charged supercell",
        2026-06-18: "NELECT in the INCAR takes precedence over this
        automatic adjustment [...] VASP will not add the +1 on top of
        your manual value"). Earlier versions wrote ``nelect - cl_z`` for
        FCH, one CLZ too few: a core hole *and* a valence hole.
    nelect
        The **ground-state** electron count of this cell -- neutral(POTCAR)
        minus the charge state, e.g. ``vasp_electrons.neutral_nelect`` for
        a neutral cell. Required for ``method="fch"``; for ``"xch"``, give
        it for a charged cell (leaving it out means VASP's neutral
        default).
    nbands
        Number of bands. **Should be set generously, not left at VASP's
        ground-state default**: an ICORELEVEL=2 spectrum is the matrix
        element into empty conduction-band states, exactly the same
        underlying need ``optical_incar``'s LOPTICS has ("requires an
        appreciable number of empty conduction band states ... roughly
        doubled or tripled", VASP wiki) -- a real run left at VASP's
        default (NBANDS=346 for NELECT=577, ~57 unoccupied bands) produced
        a spectrum that was 998/1000 zero, the rest pure numerical noise
        (see ``tests/data/CdTe_bulk_XAS_TeK_OUTCAR``). Left optional here
        (unlike ``optical_incar``'s *required* ``nbands``) only because
        this function has no access to ``structure``/``potcar_path`` to
        compute a default from -- ``xas.generate_xas_calculation`` always
        computes and passes one explicitly via ``vasp_electrons.resolve_nbands``
        (shared with ``optical.generate_optical_calculation``, not
        duplicated); if omitted here and not set via
        ``user_incar_settings`` either, ``NBANDS`` is simply left unset
        (VASP's own ground-state default -- the bug this parameter exists
        to let callers avoid).

    Notes
    -----
    - The POSCAR/POTCAR must list the absorber species as an isolated
      block -- see ``xas.write_absorber_poscar``/``write_absorber_potcar``,
      not a hand-reordered structure (pymatgen merges same-element sites
      back together when writing a plain POSCAR).
    - Spectra from different supercells/sites are **not** on a common
      energy scale and must be explicitly aligned before comparison -- see
      ``xas.align_spectra`` (a normal-looking but unaligned overlay is not
      a safe default to fall back on: ``plotting``'s XAS comparison
      functions warn loudly rather than plot silently).
    - **Not independently confirmed** (VASP wiki text was ambiguous/not
      found on this): the exact numeric value of ``CH_AMPLIFICATION``
      appropriate for a given supercell size -- left at VASP's own default
      (1.0, "used to scale (amplify) the calculated dielectric function")
      rather than guessing a formula; the tutorial's own example used
      32.0 for a 32-atom-equivalent supercell but nothing in the wiki
      states this is a required or even recommended scaling, so it is not
      reproduced here as a default.
    """
    edges = {
        "K": (1, 0),
        "L1": (2, 0),
        "L23": (2, 1),
        "M1": (3, 0),
        "M23": (3, 1),
        "M45": (3, 2),
        "N1": (4, 0),
        "N23": (4, 1),
        "N45": (4, 2),
    }
    if edge not in edges:
        raise ValueError(f"Unknown edge {edge!r}; choose from {list(edges)}")
    n, ell = edges[edge]

    if clnt < 1:
        raise ValueError(f"clnt must be a 1-based species-block index, got {clnt}")

    if method not in ("xch", "fch"):
        raise ValueError(f"method must be 'xch' or 'fch', got {method!r}")

    extra: dict = {
        "IBRION": -1,
        "NSW": 0,
        "ICORELEVEL": 2,
        "CLNT": clnt,
        "CLN": n,
        "CLL": ell,
        "CLZ": cl_z,
        # Spectrum output (VASP wiki, "Supercell core-hole calculations" --
        # values here are VASP's own stated defaults, not just plausible
        # guesses: CH_SIGMA default 0.3 eV, CH_NEDOS default 1000).
        "CH_LSPEC": True,
        "CH_SIGMA": 0.3,
        "CH_NEDOS": 1000,
    }
    if nbands is not None:
        extra["NBANDS"] = nbands

    # See the `method` parameter above for the sources of both counts.
    if any(str(key).upper() == "NELECT" for key in (user_incar_settings or {})):
        raise ValueError(
            "NELECT in user_incar_settings would replace the core-hole electron "
            "count, and whether it meant the ground or the excited count cannot be "
            "told. Pass the cell's ground-state count as nelect= instead: FCH "
            "writes it as is, XCH writes it + CLZ."
        )
    if method == "fch":
        if nelect is None:
            raise ValueError(
                "method='fch' requires nelect (the ground-state electron count "
                "of this cell, e.g. vasp_electrons.neutral_nelect for a neutral "
                "one) -- left unset, VASP adds CLZ electrons itself, which is XCH."
            )
        extra["NELECT"] = float(nelect)
    elif nelect is not None:
        # An explicit NELECT switches off VASP's automatic +CLZ, so the
        # excited electron has to be written in.
        extra["NELECT"] = float(nelect) + float(cl_z)

    return _merge(_BASE, extra, user_incar_settings)


def xps_initial_state_incar(user_incar_settings: dict | None = None) -> Incar:
    """Core-level eigenvalues for every atom/level in one calculation
    (``ICORELEVEL=1``, initial-state approximation).

    VASP wiki, ICORELEVEL: "The initial-state approximation is used. This
    just involves recalculating the KS eigenvalues of the core states
    after a self-consistent calculation of the valence charge density" --
    i.e. a normal ground-state SCF plus one extra step, no core hole, no
    per-site/per-level setup: unlike ``xas_sch_incar``'s ``ICORELEVEL=2``,
    there is no ``CLNT``/``CLN``/``CLL``/``CLZ`` here (those are
    specific to the final-state route) and no absorber-isolated POSCAR/
    POTCAR is needed -- every atom's core levels come out of the same
    single OUTCAR (``Outcar.read_core_state_eigen``, see ``xps.py``).
    This is the cheap, default route in ``xps.generate_xps_calculation``.
    """
    extra = {"IBRION": -1, "NSW": 0, "ICORELEVEL": 1}
    return _merge(_BASE, extra, user_incar_settings)


def optical_incar(
    nbands: int,
    nedos: int = 3000,
    cshift: float = 0.1,
    user_incar_settings: dict | None = None,
) -> Incar:
    """Frequency-dependent dielectric function (``LOPTICS``), the basis
    for every derived quantity in ``optical.py`` (UV-Vis absorption,
    normal-incidence reflectivity, EELS loss function).

    Two convergence parameters matter far more here than almost anywhere
    else in this package -- treated as physics, not cosmetic defaults, per
    the VASP wiki (LOPTICS page, checked directly while writing this):

    - **NBANDS** (required here, no silent default -- see
      ``optical.generate_optical_calculation``, which computes and
      sanity-checks it against the structure/POTCAR this function itself
      has no access to). VASP wiki, LOPTICS: "The method ... requires an
      appreciable number of empty conduction band states. Reasonable
      results are usually only obtained[,] if the parameter NBANDS is
      roughly doubled or tripled in the INCAR file with respect to the
      VASP default" -- the classic mistake this package's other INCAR
      builders don't have to warn about (a plain SCF/relaxation only needs
      occupied bands) but this one must.
    - **k-mesh** -- not an INCAR tag (see ``KPOINTS``, written separately
      by ``generate_optical_calculation``), flagged here anyway because it
      matters just as much: optical absorption converges far more slowly
      with k-point density than a total-energy calculation does, so this
      package's Gamma-only default everywhere else (``ir.py``/``nmr.py``/
      ``xas.py``) is **not** appropriate here --
      ``generate_optical_calculation`` requires an explicit ``KPOINTS``
      mesh instead of silently defaulting to Gamma-only.

    ``nedos``: VASP wiki, LOPTICS: "Values around NEDOS=2000 are strongly
    recommended" -- default here is 3000, denser than that floor.
    ``cshift``: Lorentzian broadening (eV) of the Kramers-Kronig transform;
    VASP wiki, CSHIFT: default 0.1, "perfectly acceptable for most
    calculations", though "reducing it may improve accuracy when the band
    gap is very small, provided the frequency grid is simultaneously
    increased via NEDOS" -- both are exposed here for exactly that
    trade-off, not fixed.
    """
    if nbands < 1:
        raise ValueError(f"nbands must be positive, got {nbands}")

    extra = {
        "IBRION": -1,
        "NSW": 0,
        "LOPTICS": True,
        "NBANDS": nbands,
        "NEDOS": nedos,
        "CSHIFT": cshift,
    }
    return _merge(_BASE, extra, user_incar_settings)


def tas_incar(
    nbands: int,
    nedos: int = 3000,
    cshift: float = 0.1,
    user_incar_settings: dict | None = None,
) -> Incar:
    """Ground-state ``LOPTICS`` calculation whose ``WAVEDER`` feeds
    ``tas.py``'s transient absorption: ``optical_incar`` (the same NBANDS/
    NEDOS/CSHIFT physics, see there) plus ``LVEL=.TRUE.``.

    ``LVEL`` has no VASP wiki page (pymatgen's ``Waveder`` docstring calls
    it a "hidden" flag). With it the ``WAVEDER`` holds the derivative
    between every pair of bands, NBANDS x NBANDS. Without it VASP 6.3.0
    writes an NBANDS x NELECT block (checked directly against PyTASER's
    CdTe fixtures). ``tas.py`` can work from that smaller block when the
    pump only changes occupations inside it (its module docstring, part
    0), but the tag costs little, so it is on here. That way the limit
    doesn't turn up only after the run.

    Symmetry is left **on**: no ``ISYM`` is written. PyTASER sets
    ``ISYM=0`` because pymatgen's ``DielectricFunctionCalculator`` refuses
    anything else. The isotropic response ``tas.py`` computes does not
    need it (part 0 again), and switching symmetry off multiplies the
    k-point count: 36 k-points against 8 irreducible ones for a Γ-centred
    4x4x4 CdTe mesh. Pass ``{"ISYM": 0}`` to reproduce PyTASER's own
    setting.

    ``LWAVE`` stays ``.FALSE.`` (``_BASE``): ``LOPTICS`` writes the
    ``WAVEDER`` itself. PyTASER's TiO2 fixture (VASP 6.4.1, ``LWAVE=F``)
    has one.
    """
    return optical_incar(
        nbands=nbands,
        nedos=nedos,
        cshift=cshift,
        user_incar_settings={"LVEL": True, **(user_incar_settings or {})},
    )


def pdos_incar(
    nbands: int,
    ismear: int = -5,
    nedos: int = 3000,
    user_incar_settings: dict | None = None,
) -> Incar:
    """Projected density-of-states calculation (``LORBIT=11``) -- the
    basis for ``photoemission.py``'s PDOS-weighted valence-band spectra
    (UPS/XPS/HAXPES via Galore; see that module's docstring for why this
    is a *different* calculation from ``xps_initial_state_incar``'s core
    -level route).

    The same two convergence parameters matter here as for
    ``optical_incar``'s ``LOPTICS``, and for a related reason -- both need
    an accurate picture of states beyond the strictly-occupied ones a
    normal SCF/relaxation converges (LOPTICS: unoccupied conduction
    states for transitions into; here: enough bands and a fine enough
    k-mesh for a smooth DOS/PDOS near and above E$_F$, not just a
    converged total energy):

    - **NBANDS** (required, no silent default -- see ``photoemission.
      generate_pdos_calculation``, which computes it via
      ``vasp_electrons.resolve_nbands``, shared with ``optical.generate_optical_
      calculation``, not duplicated).
    - **k-mesh** -- not an INCAR tag, flagged here anyway: DOS convergence
      is notoriously slow with k-point density (the same class of problem
      as ``LOPTICS``, worse than a total-energy calculation) -- see
      ``generate_pdos_calculation``, which warns if the resolved k-mesh
      is Gamma-only (``vasp_binary.is_single_gamma_kpoint``).

    ``ismear``: VASP wiki, ISMEAR -- the tetrahedron method with Bloechl
    corrections (``ISMEAR=-5``, the default here) is the standard
    recommendation for an accurate DOS/PDOS on an insulator/semiconductor,
    but needs a real k-point mesh to build tetrahedra from; a Gamma-only
    (single k-point) run cannot use it. ``generate_pdos_calculation``
    checks the k-mesh and falls back to ``ISMEAR=0`` (Gaussian, ``_BASE``'s
    own default elsewhere in this package) with a warning rather than
    handing VASP an ``ISMEAR=-5`` it can't honour on a single k-point --
    pass ``ismear`` explicitly to override either choice.

    ``LORBIT=11``: lm-decomposed PDOS -- more detail than Galore's own
    s/p/d/f orbital weighting actually uses, but the tag that makes VASP
    write *any* meaningful per-species/per-orbital PDOS to ``vasprun.xml``
    at all (checked against the VASP wiki ``LORBIT`` page).

    ``nedos``: same reasoning and default as ``optical_incar``'s (VASP
    wiki, LOPTICS: "Values around NEDOS=2000 are strongly recommended") --
    a PDOS that's about to be broadened and weighted by Galore needs a
    dense energy grid to start from just as much as an optical spectrum
    does.
    """
    if nbands < 1:
        raise ValueError(f"nbands must be positive, got {nbands}")

    extra = {
        "IBRION": -1,
        "NSW": 0,
        "LORBIT": 11,
        "NBANDS": nbands,
        "ISMEAR": ismear,
        "NEDOS": nedos,
    }
    return _merge(_BASE, extra, user_incar_settings)


def cc_static_incar(user_incar_settings: dict | None = None) -> Incar:
    """A single static-energy (``IBRION=-1``, ``NSW=0``) point -- the
    basis for ``photoluminescence.py``'s configuration-coordinate PES
    points. Unlike every other ``*_incar`` builder here, this adds
    **nothing** beyond ``_BASE`` itself: a PES point is an ordinary
    total-energy evaluation at a fixed (interpolated/extrapolated)
    geometry, with no special physics flag of its own (no ``LOPTICS``,
    ``LORBIT``, ``LEPSILON``, ``ICORELEVEL``, ...) -- only the geometry
    fed in via the ``POSCAR`` (``photoluminescence.generate_cc_
    calculation``) changes between points. Kept as its own named
    function anyway (rather than callers using ``_BASE`` directly)
    purely for interface consistency with every other technique in this
    package, and as the one obvious place to add PES-specific overrides
    later if a real need arises (e.g. a defect-charge-state-dependent
    ``NELECT``, which is the caller's job to set via
    ``user_incar_settings`` for now, not this function's).
    """
    return _merge(_BASE, {"IBRION": -1, "NSW": 0}, user_incar_settings)
