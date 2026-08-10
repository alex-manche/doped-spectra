"""Generation of VASP input sets for each spectroscopy, starting from a
relaxed (defect) supercell — typically the CONTCAR of a doped defect
relaxation, or a ``doped`` ``DefectEntry``.

Philosophy: mirror doped's approach — sensible, documented defaults that the
user can override with ``user_incar_settings``. All settings below target
VASP >= 6.6.1 and PBE(+U) semiconductors; hybrid caveats are flagged inline.

Everything here produces plain pymatgen ``Incar`` objects (plus displaced
structures where relevant) so it stays HPC-agnostic; job submission is up to
the user (or a later atomate2/jobflow layer).
"""

from __future__ import annotations

import warnings

from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Incar

__all__ = [
    "phonon_incar",
    "born_charges_incar",
    "raman_dielectric_incar",
    "nmr_shielding_incar",
    "nmr_efg_incar",
    "xas_sch_incar",
]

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


def _merge(base: dict, extra: dict, user: dict | None) -> Incar:
    d = {**base, **extra}
    if user:
        d.update(user)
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
      LCALCEPS=.TRUE. (finite electric field) instead.
    - For *charged* defect supercells DFPT with a jellium background is
      delicate — a pragmatic first approach is to compute Born charges on the
      pristine cell and/or neutral defect, and document the approximation.
    """
    extra = {"IBRION": -1, "NSW": 0, "LEPSILON": True, "LPEAD": True}
    return _merge(_BASE, extra, user_incar_settings)


def raman_dielectric_incar(user_incar_settings: dict | None = None) -> Incar:
    """Dielectric-tensor calculation at a mode-displaced geometry, for the
    finite-difference Raman workflow (d(eps)/dQ along each eigendisplacement).

    Displaced POSCARs should be generated with the Phonopy-Spectroscopy
    ``raman_disp`` machinery (see ``doped_spectroscopy.raman``).
    """
    # Same physics as born_charges_incar; kept separate so defaults can
    # diverge later (e.g. LCALCEPS for hybrids only here).
    return born_charges_incar(user_incar_settings)


def nmr_shielding_incar(user_incar_settings: dict | None = None) -> Incar:
    """Chemical shielding tensors via linear response (LCHIMAG).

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

    extra = {
        "IBRION": -1,
        "NSW": 0,
        "LCHIMAG": True,
        "DQ": 0.001,
        "ICHIBARE": 1,
        "LNMR_SYM_RED": True,
        "NLSPLINE": nlspline,
    }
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
    """
    extra: dict = {"IBRION": -1, "NSW": 0, "LEFG": True}
    if quad_efg is not None:
        extra["QUAD_EFG"] = quad_efg
    return _merge(_BASE, extra, user_incar_settings)


def xas_sch_incar(
    core_species: str,
    structure: Structure,
    site_index: int,
    edge: str = "K",
    cl_z: float = 1.0,
    user_incar_settings: dict | None = None,
) -> Incar:
    """Supercell core-hole (SCH) XAS calculation for one absorbing site.

    Parameters
    ----------
    core_species
        Element symbol of the absorbing atom (e.g. ``"Te"``).
    structure
        The supercell. The absorbing atom must be an *isolated species* in
        the POSCAR for VASP to apply the core hole to it alone — see
        ``doped_spectroscopy.xas.make_absorber_structure``.
    site_index
        Index (0-based) of the absorbing site in ``structure``; used only for
        bookkeeping/validation here.
    edge
        Absorption edge: "K" -> (n=1, l=0); "L1" -> (2, 0); "L23" -> (2, 1).
    cl_z
        Core-hole charge (1.0 = full core hole; 0.5 = transition state).

    Notes
    -----
    - The POTCAR must list the absorber species separately (same element,
      its own potential block).
    - Charged-cell bookkeeping: the excited electron is kept in the
      conduction band by default; check NELECT handling and the VASP wiki
      XAS tutorial for the tags of your exact 6.6.x build before running.
    - Spectra from different supercells must be aligned (core-level /
      average electrostatic potential) before comparison — see
      ``Spectrum.shifted``.
    """
    edges = {"K": (1, 0), "L1": (2, 0), "L23": (2, 1)}
    if edge not in edges:
        raise ValueError(f"Unknown edge {edge!r}; choose from {list(edges)}")
    n, ell = edges[edge]

    if structure[site_index].specie.symbol != core_species:
        raise ValueError(
            f"Site {site_index} is {structure[site_index].specie.symbol}, "
            f"not {core_species}"
        )

    extra = {
        "IBRION": -1,
        "NSW": 0,
        "ICORELEVEL": 2,
        "CLNT": core_species,  # species the core hole is applied to
        "CLN": n,
        "CLL": ell,
        "CLZ": cl_z,
        # Spectrum output tags (check names against your 6.6.x wiki page):
        "CH_LSPEC": True,
        "CH_SIGMA": 0.5,
    }
    return _merge(_BASE, extra, user_incar_settings)
