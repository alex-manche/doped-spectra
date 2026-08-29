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

from pymatgen.io.vasp.inputs import Incar

__all__ = [
    "phonon_incar",
    "born_charges_incar",
    "raman_dielectric_incar",
    "nmr_shielding_incar",
    "nmr_efg_incar",
    "xas_sch_incar",
    "xps_initial_state_incar",
    "optical_incar",
    "pdos_incar",
    "cc_static_incar",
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
    - **NCORE**: this calculation sets ``LPEAD=True`` (needed for
      ``LEPSILON``), and VASP's own runtime message is explicit that "The
      PEAD routines do not work for NCORE /= 1" -- so ``NCORE`` is forced
      to 1 here unconditionally, with a warning only when the user's
      ``user_incar_settings`` explicitly requested something else (an
      unset ``NCORE`` is silently set to 1, same as any other default).
      Also applies to ``raman_dielectric_incar``, which delegates here.
    """
    user = dict(user_incar_settings or {})
    ncore = user.get("NCORE")
    if ncore is not None and ncore != 1:
        warnings.warn(
            f"Forcing NCORE=1 (was {ncore!r}): this calculation uses "
            "LPEAD=True (needed for LEPSILON), and VASP's own runtime "
            "message states 'The PEAD routines do not work for NCORE "
            "/= 1' -- drop NCORE from user_incar_settings or set it to 1 "
            "explicitly to silence this warning.",
            stacklevel=2,
        )
    user["NCORE"] = 1

    extra = {"IBRION": -1, "NSW": 0, "LEPSILON": True, "LPEAD": True}
    return _merge(_BASE, extra, user)


def raman_dielectric_incar(user_incar_settings: dict | None = None) -> Incar:
    """Dielectric-tensor calculation at a mode-displaced geometry, for the
    finite-difference Raman workflow (d(eps)/dQ along each eigendisplacement).

    Displaced POSCARs should be generated with the Phonopy-Spectroscopy
    ``raman_disp`` machinery (see ``doped_spectroscopy.raman``).

    Inherits ``born_charges_incar``'s ``NCORE=1`` PEAD constraint (see its
    docstring) since this just calls that function.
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
          lowest conduction band. VASP "automatically increases NELECT by
          CLZ" itself, so ``NELECT`` is left unset here; passing ``nelect``
          with ``method="xch"`` raises.
        - ``"fch"``: full core-hole -- the electron is removed entirely
          and charge neutrality is restored via a uniform (jellium)
          background instead, avoiding XCH's self-interaction error at
          the cost of that approximation. Requires ``nelect`` (the
          *neutral* electron count for this POSCAR/POTCAR, e.g. from
          ``vasp_electrons.neutral_nelect``) since VASP does not adjust it
          automatically for this method; ``NELECT = nelect - cl_z`` is
          set explicitly.
    nelect
        Neutral-cell electron count, required for (and only for)
        ``method="fch"``.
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

    if method == "fch":
        if nelect is None:
            raise ValueError(
                "method='fch' requires nelect (the neutral-cell electron "
                "count, e.g. from vasp_electrons.neutral_nelect) -- VASP does not "
                "adjust NELECT automatically for FCH the way it does for "
                "XCH."
            )
        extra["NELECT"] = nelect - cl_z
    elif nelect is not None:
        raise ValueError(
            "nelect is only meaningful for method='fch' -- VASP handles "
            "NELECT automatically for method='xch' (default), so leave it "
            "unset."
        )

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
