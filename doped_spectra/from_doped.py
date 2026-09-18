"""Adapter from ``doped``'s ``DefectEntry`` to this package's setup/parse
arguments -- a convenience layer, never a required one.

Why a separate module
---------------------
Every ``generate_*_calculation`` in this package takes a ``Structure``
and, where it needs one, plain ``defect_frac_coords``. That is
deliberate: someone with a CONTCAR and no ``doped`` install must keep
working exactly as before. So nothing here changes those signatures.
This module only *produces* those arguments from a ``DefectEntry``,
which already knows every one of them.

``doped`` is imported lazily, inside the functions that need it, so that
importing ``doped_spectra`` never requires it.

What a DefectEntry replaces, concretely
---------------------------------------
The command this exists to shorten::

    spec nmr setup --structure CONTCAR --defect-frac-coords 0.5 0.5 0.5

``sc_defect_frac_coords`` is *exactly* the triple typed there, so the
substitution is direct rather than approximate. ``defect_supercell`` is
the structure, ``bulk_supercell`` the reference, ``charge_state`` the
charge nothing in this package could previously know, and ``name`` the
label ``_doped_style.format_defect_name`` formats.

Site indexing: checked, not assumed
------------------------------------
The brief for this module flagged that ``doped``'s site ordering and
``Structure.from_file(CONTCAR)``'s might differ, and that a mismatch
needs a remapping rather than a hopeful assumption. Checked against
``doped`` 3.2.1, generating v_Cd, Te_Cd, v_Te and two interstitials in
CdTe, writing each ``defect_supercell`` to a POSCAR and reading it back:

* **Site order round-trips intact** -- species sequence and fractional
  coordinates identical -- for vacancies, substitutions *and*
  interstitials (the case most likely to append a site out of order).
* ``defect_supercell`` is **grouped by species**, so it is already in a
  shape a POSCAR/POTCAR pairing can use.

So no index remapping is needed, and this module does not invent one.
Two caveats that *are* real and are handled:

1. **Oxidation states.** ``bulk_supercell`` comes back decorated
   (``Cd2+``, a pymatgen ``Species``) while ``defect_supercell`` and
   ``sc_entry.structure`` carry plain ``Element``. A structure read from
   a CONTCAR is never decorated, so a bulk reference taken straight from
   ``doped`` would compare unequal to the same structure loaded from
   disk, species by species. ``defect_context`` strips them
   (``remove_oxidation_states``) so both routes produce the same thing.
   This is why ``bulk_structure`` here is not simply
   ``entry.bulk_supercell``.
2. **Relaxed vs unrelaxed.** ``defect_supercell`` is the *generated*
   supercell. If the user has since relaxed it (with
   ``ShakeNBreak``/VASP), their CONTCAR carries the relaxed coordinates
   and this does not. Site *order* is preserved by VASP, so indices
   still line up, but distances do not. Pass ``structure=`` to
   ``defect_context`` to substitute the relaxed structure while keeping
   everything else from the entry -- and see ``for_calculation``'s
   ``structure`` argument, which does the same thing in one step.

Where doped already does something, and this package should not
----------------------------------------------------------------
Three overlaps were checked so they are documented rather than
duplicated:

* ``DefectEntry.get_eigenvalue_analysis`` (needs a bulk ``vasprun``/
  ``PROCAR``) reports band-edge and in-gap **single-particle
  eigenvalues**, their orbital character and localisation, via
  ``pydefect``. This package's ``photoemission`` module computes a
  **spectrum**: a projected DOS weighted by photoionisation
  cross-sections for a given photon source. They answer different
  questions -- "which states exist and how localised are they" versus
  "what would an instrument measure" -- so they are complementary.
  Use ``doped``'s for the level diagram; use this package's for the
  spectrum. Neither is reimplemented here.
* ``DefectEntry.is_shallow`` (same ``pydefect`` analysis) is a useful
  *warning* source: a perturbed-host state is delocalised, so the
  strongly local signatures this package looks for -- a dimer stretch,
  a core-level shift on one atom -- are not expected. ``defect_context``
  surfaces it as ``is_shallow`` when it can be read without extra files,
  and leaves it ``None`` rather than guessing when it cannot.
* ``DefectEntry.plot_site_displacements`` plots displacement against
  distance-to-defect, which resembles this package's
  ``shifts_vs_distance`` views. **Their distance conventions differ by
  default**: doped's takes ``relaxed_distances=False``, i.e. distances
  in the *unrelaxed* structure, while ``geometry.distance_table`` uses
  whatever structure it is handed, which in this package's workflows is
  the relaxed one. Comparing the two plots x-axis to x-axis without
  setting ``relaxed_distances=True`` compares different quantities.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

__all__ = [
    "DefectContext",
    "defect_context",
    "load_defect_entries",
    "for_calculation",
    "summarise_entries",
    "source_incar",
    "inherited_incar_settings",
    "magnetic_state",
    "CHARGED_CELL_UNSUPPORTED",
    "PROPAGATED_INCAR_TAGS",
    "NOT_PROPAGATED",
]


# ---------------------------------------------------------------------------
# INCAR propagation
# ---------------------------------------------------------------------------
#
# The same principle already applied to the POTCAR: do not regenerate what
# the source calculation has already decided. This package's own INCARs
# carry only what a *technique* needs (LCHIMAG, DQ, ICHIBARE...) plus a
# numerics base; they say nothing about the system's electronic structure,
# because until a DefectEntry was available nothing here could know it.
#
# That gap is not cosmetic. inputs._BASE sets no ISPIN, no MAGMOM, no
# LDAU* and no ENCUT, so `spec nmr setup` on a 24-Fe(III) cell wrote an
# INCAR with no ISPIN at all -- VASP defaults to ISPIN=1, the run
# completes without error, and the shieldings it returns are for a
# non-magnetic electronic structure that does not exist. A silent wrong
# answer, not a refusal.

PROPAGATED_INCAR_TAGS: dict[str, str] = {
    "ISPIN": (
        "whether the calculation is spin-polarised at all. Absent, VASP "
        "silently uses ISPIN=1, which for a magnetic system is a "
        "different electronic structure, not a coarser one"
    ),
    "MAGMOM": (
        "the initial moments that select which magnetic state the SCF "
        "converges to; ISPIN=2 without them starts from VASP's uniform "
        "1.0 and can land in a different (often ferromagnetic or "
        "collapsed) solution"
    ),
    "NUPDOWN": (
        "a fixed total spin moment is a constraint on the state, not a "
        "convergence aid -- dropping it silently changes which state is "
        "being described"
    ),
    "ENCUT": (
        "the basis-set size. Left unset VASP takes the POTCAR's ENMAX, "
        "which is usually lower than a converged choice and differs from "
        "whatever the source calculation was converged against"
    ),
    "LDAU": "+U is on or off -- it changes the electronic structure outright",
    "LDAUTYPE": "which +U formulation; changing it changes the answer",
    "LDAUL": "which angular-momentum channel U is applied to",
    "LDAUU": "the U values themselves",
    "LDAUJ": "the J values themselves",
    "LDAUPRINT": "harmless, but carried with the rest of the LDAU block",
    "LMAXMIX": (
        "density-mixing cutoff, which VASP's own +U documentation ties to "
        "the LDAU block (4 for d, 6 for f); leaving it at the default "
        "with LDAU on is a known convergence trap"
    ),
}

# Tags deliberately NOT propagated, grouped by why. Recorded rather than
# silently dropped, because "the source INCAR had it and the generated one
# does not" is exactly the kind of difference that needs a reason.
NOT_PROPAGATED: dict[str, tuple[str, ...]] = {
    "relaxation control -- meaningless in a static property calculation, "
    "and each technique sets its own": (
        "IBRION", "NSW", "ISIF", "EDIFFG", "POTIM", "NFREE",
    ),
    "numerics this package chooses deliberately per technique (e.g. NMR "
    "uses EDIFF=1e-8, tighter than a relaxation's)": (
        "EDIFF", "NELM", "NELMIN", "PREC", "ALGO", "LREAL", "ADDGRID", "AMIX",
        "BMIX", "AMIX_MAG", "BMIX_MAG",
    ),
    "smearing, which the technique picks (a relaxation's ISMEAR=-5 is "
    "wrong for several of these)": ("ISMEAR", "SIGMA"),
    "output control, orthogonal to the physics": (
        "LWAVE", "LCHARG", "LORBIT", "NEDOS", "LVHAR", "LVTOT", "LELF",
    ),
    "machine-specific parallelisation, not a property of the system (and "
    "NCORE is forced to 1 for the PEAD/LEPSILON routes)": (
        "NCORE", "NPAR", "KPAR", "LPLANE", "LSCALAPACK", "LSCALU",
    ),
    "electron count, which follows from the charge state and the cell -- "
    "carrying a number computed for another cell would be wrong": (
        "NELECT",
    ),
}

# Hybrid-functional tags: propagating them would be physically right and
# practically wrong, so they are neither carried nor ignored -- they warn.
# LEPSILON is not compatible with hybrids at all (use LCALCEPS), and
# LCHIMAG's GIPAW linear response is a semilocal-functional implementation.
_HYBRID_TAGS = ("LHFCALC", "HFSCREEN", "AEXX", "AGGAC", "AEXX_", "PRECFOCK")

# Techniques whose VASP route has no hybrid-functional implementation, so
# that a structure relaxed with a hybrid can only be probed semilocally.
# That is not a mismatched label on the same number: for a polaron, the
# distortion that localises it is precisely what the functional decides,
# so a hybrid geometry read by a semilocal probe describes a state neither
# functional predicts -- and it comes back looking entirely normal.
#
# Deliberately NOT here, each checked against the code rather than assumed:
# NMR hyperfine (``inputs.nmr_hyperfine_incar`` *allows* LHFCALC on
# purpose -- hybrids are the usual choice in the paramagnetic-NMR
# literature and the functional changes the answer, so it is the caller's
# call); NMR EFG (a ground-state charge-density property, no linear
# response involved); and XPS/XAS/optical/photoemission/PL, none of which
# has a hybrid restriction. See _MIXED_THEORY_NMR_CALC_TYPES.
MIXED_THEORY_UNSUPPORTED: dict[str, str] = {
    "nmr": (
        "NMR shielding is computed with LCHIMAG, whose GIPAW linear "
        "response is a semilocal implementation -- VASP rejects it "
        "together with a hybrid, and inputs.nmr_shielding_incar raises on "
        "LHFCALC for the same reason"
    ),
    "ir": (
        "IR needs Born effective charges from LEPSILON, and VASP's own "
        "documentation states DFPT does not support HF or hybrid "
        "functionals -- so the inputs written here are necessarily "
        "semilocal"
    ),
    "raman": (
        "Raman needs the same LEPSILON dielectric response as IR, on 6N "
        "displacements rather than one cell"
    ),
}

# Only the shielding route is semilocal-only; EFG and hyperfine are not.
# Same per-calc_type split the magnetic guard already makes in
# check_nmr_setup, for the same reason: "nmr" is three different
# calculations wearing one name.
_MIXED_THEORY_NMR_CALC_TYPES = ("shielding",)

# What to do instead, per technique -- the counterpart of
# _CHARGED_CELL_ADVICE. A refusal that only forbids leaves the user with
# a hybrid structure and no route at all.
_MIXED_THEORY_ADVICE: dict[str, str] = {
    "nmr": (
        "Either re-relax this defect with the semilocal functional you "
        "intend to probe with, and report both, or keep the hybrid "
        "geometry and say plainly that the shieldings are PBE@hybrid. "
        "calc_type='efg' and the hyperfine route are unaffected -- "
        "neither uses GIPAW linear response, and nmr_hyperfine_incar "
        "accepts LHFCALC deliberately."
    ),
    "ir": (
        "LCALCEPS (finite field) is the hybrid-compatible alternative to "
        "LEPSILON for the Born charges, at several times the cost of one "
        "DFPT run -- affordable for the single born_charges/ calculation, "
        "and the displacements themselves need no dielectric response at "
        "all, so a hybrid IR run is expensive but not impossible. The "
        "cheaper honest route is to re-relax semilocally."
    ),
    "raman": (
        "LCALCEPS would have to run on all 6N displaced cells rather than "
        "one, which is usually prohibitive. Re-relax semilocally, or "
        "report the Raman spectrum as a semilocal calculation on a hybrid "
        "geometry and treat the mode frequencies with corresponding "
        "caution."
    ),
}

# Techniques whose VASP route is not valid on a charged supercell.
# Previously documented as a caveat in inputs.born_charges_incar and
# never checkable, because nothing in this package knew the charge.
# A DefectEntry does, so this is the first guard that can actually fire.
CHARGED_CELL_UNSUPPORTED: dict[str, str] = {
    "ir": (
        "IR intensities need Born effective charges from DFPT (LEPSILON), "
        "and DFPT on a charged supercell relies on a compensating jellium "
        "background whose interaction with the lattice response is not "
        "well defined -- the Born charges it returns are not the "
        "physical ones"
    ),
    "raman": (
        "Raman intensities come from the same LEPSILON/LPEAD dielectric "
        "response as IR, so a charged supercell has the same jellium "
        "problem"
    ),
}

# What to actually do about it, per technique. Separate from the reason
# above because the two techniques no longer have the same answer: IR can
# take its modes and its Born charges from different calculations, Raman
# cannot. Kept to a few lines -- this is a terminal error, and the full
# recipe with its caveats lives in docs/pitfalls.md.
_CHARGED_CELL_ADVICE: dict[str, str] = {
    "ir": (
        "Its *modes* still are, though -- force constants are perfectly "
        "well defined in a charged cell. So: set this up with "
        "allow_charged=True (CLI: --allow-charged) and run only its "
        "phonon_displacements/; get the Born charges from a donor "
        "calculation -- this cell's own POSCAR, NELECT at the neutral "
        "electron count, single-point LEPSILON, no relaxation; then parse "
        "with ir.gamma_point_ir_spectrum(..., born_from=<donor>) (CLI: "
        "spec ir parse --born-from <donor>). Recipe and caveats: "
        "docs/pitfalls.md, 'Charged-cell IR: what you can still do'."
    ),
    "raman": (
        "Compute it on the neutral defect (or the pristine cell) and state "
        "the approximation -- see inputs.born_charges_incar. IR's way out "
        "(born_from=, modes from one calculation and Born charges from "
        "another) does not transfer: Raman intensities come from deps/dQ, "
        "so which cell gets displaced is decided here, at setup, not at "
        "parse. Pass allow_charged=True to override if you have a reason "
        "to."
    ),
}


@dataclass(frozen=True)
class TechniqueViolation:
    """One reason a technique's VASP route is invalid for this defect,
    and the single flag that waives *that* reason.

    Guards are collected rather than raised one at a time, because
    raising on the first made the order of the checks an invisible
    dependency between them: an entry that was both charged and hybrid
    was refused for its charge, so ``allow_charged`` waved through a
    second objection the user had never been shown. A flag that names one
    reason must never disable a guard that names another.
    """

    kind: str  # "charged" | "mixed_theory" | "magnetic"
    override: str  # the keyword argument that waives it
    cli_flag: str  # and its command-line spelling
    message: str  # the full, self-contained explanation


@dataclass(frozen=True)
class DefectContext:
    """Everything this package's setup/parse functions need, extracted
    from one ``DefectEntry``.

    Deliberately plain types -- ``Structure``, a coordinate triple, an
    int, a str -- so that a caller can pass these straight into the
    existing functions, and so that nothing downstream has to know
    ``doped`` exists.
    """

    structure: Any  # pymatgen Structure: the defect supercell
    bulk_structure: Any | None  # pymatgen Structure, oxidation states stripped
    defect_frac_coords: tuple[float, float, float] | None
    charge_state: int
    label: str  # doped's own name, e.g. "v_Cd_0"
    formatted_label: str  # format_defect_name output, for figures
    equivalent_sites: tuple[tuple[float, float, float], ...] = ()
    wyckoff: str | None = None
    is_shallow: bool | None = None
    entry_name: str | None = None
    source_incar: dict = field(default_factory=dict)
    inherited_incar: dict = field(default_factory=dict)
    incar_provenance: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    @property
    def magnetism(self) -> tuple[str, str]:
        """``(state, reason)`` -- see :func:`magnetic_state`."""
        return magnetic_state(self.source_incar)

    @property
    def is_charged(self) -> bool:
        return self.charge_state != 0

    @property
    def hybrid_tags(self) -> tuple[str, ...]:
        """Hybrid tags the *source* calculation set, in ``_HYBRID_TAGS``
        order. Empty when the entry carries no INCAR at all, which is the
        case for every generated (unparsed) entry -- see
        ``check_technique`` for what that means for the guard."""
        return tuple(tag for tag in _HYBRID_TAGS if self.source_incar.get(tag))

    @property
    def is_hybrid_source(self) -> bool:
        return bool(self.hybrid_tags)

    def technique_violations(
        self, technique: str, *, calc_type: str | None = None
    ) -> tuple[TechniqueViolation, ...]:
        """**Every** reason ``technique``'s VASP route is invalid here, not
        just the first.

        Each carries its own waiver, so waiving one never waives another.
        The magnetic "unknown" case stays a warning and is emitted by
        ``check_nmr_setup``; only the determinations appear here.
        """
        violations: list[TechniqueViolation] = []

        if self.is_charged:
            reason = CHARGED_CELL_UNSUPPORTED.get(technique)
            if reason is not None:
                advice = _CHARGED_CELL_ADVICE.get(
                    technique,
                    "Compute it on the neutral defect (or the pristine cell) "
                    "and state the approximation -- see "
                    "inputs.born_charges_incar. Pass allow_charged=True to "
                    "override if you have a reason to.",
                )
                violations.append(
                    TechniqueViolation(
                        kind="charged",
                        override="allow_charged",
                        cli_flag="--allow-charged",
                        message=(
                            f"{self.label} has charge state "
                            f"{self.charge_state:+d}, and {technique} is not "
                            f"valid on a charged supercell: {reason}. {advice}"
                        ),
                    )
                )

        if self.is_hybrid_source:
            reason = MIXED_THEORY_UNSUPPORTED.get(technique)
            if technique == "nmr" and calc_type not in _MIXED_THEORY_NMR_CALC_TYPES:
                reason = None  # EFG and hyperfine are fine with hybrids
            if reason is not None:
                tags = ", ".join(self.hybrid_tags)
                violations.append(
                    TechniqueViolation(
                        kind="mixed_theory",
                        override="allow_mixed_theory",
                        cli_flag="--allow-mixed-theory",
                        message=(
                            f"{self.label} was relaxed with a hybrid "
                            f"functional ({tags}), and {technique} has no "
                            f"hybrid route: {reason}. The inputs written here "
                            "would be semilocal, so they would probe a "
                            "structure the semilocal functional does not "
                            "itself predict -- for a polaron, the distortion "
                            "that localises it is exactly what the functional "
                            "decides, so the result comes back looking normal "
                            "and is not. "
                            + _MIXED_THEORY_ADVICE.get(technique, "")
                            + " Pass allow_mixed_theory=True (CLI: "
                            "--allow-mixed-theory) to override."
                        ),
                    )
                )

        if technique == "nmr":
            magnetic = self._magnetic_violation(calc_type)
            if magnetic is not None:
                violations.append(magnetic)

        return tuple(violations)

    def check_technique(
        self,
        technique: str,
        *,
        calc_type: str | None = None,
        allow_charged: bool = False,
        allow_magnetic: bool = False,
        allow_mixed_theory: bool = False,
    ) -> None:
        """Raise if this defect makes ``technique``'s VASP route invalid,
        for every reason the caller has not explicitly waived.

        Fails loudly rather than warning wherever the invalid route still
        returns plausible numbers -- Born charges from DFPT on a charged
        cell, shieldings from an orbital-only response on a magnet, a
        semilocal probe of a hybrid geometry. A warning attached to a
        result that looks fine gets scrolled past.

        The waivers are taken here rather than applied by the caller
        afterwards: with three guards firing from one method, "which flag
        answers which refusal" is the part that goes wrong, and it is not
        something two call sites should each work out.
        """
        waived = {
            "allow_charged": allow_charged,
            "allow_magnetic": allow_magnetic,
            "allow_mixed_theory": allow_mixed_theory,
        }
        # Emitted even when nothing is refused: it says what could *not*
        # be determined, which is not a violation.
        if technique == "nmr":
            self._warn_if_magnetism_unknown(calc_type)

        remaining = [
            violation
            for violation in self.technique_violations(technique, calc_type=calc_type)
            if not waived[violation.override]
        ]
        if not remaining:
            return
        if len(remaining) == 1:
            raise ValueError(remaining[0].message)

        numbered = "\n\n".join(
            f"({i}) {violation.message}" for i, violation in enumerate(remaining, 1)
        )
        flags = " ".join(violation.cli_flag for violation in remaining)
        raise ValueError(
            f"{self.label}: {technique} cannot be set up here for "
            f"{len(remaining)} independent reasons.\n\n{numbered}\n\n"
            "Each reason needs its own override -- waiving one does not "
            f"waive the others. All of them: {flags}."
        )

    def check_nmr_setup(self, calc_type: str | None) -> None:
        """The setup-time counterpart of ``nmr_validity``'s parse-time
        guard.

        ``nmr_validity`` reads occupations and moments out of a finished
        OUTCAR, so it can say nothing before the calculation has run --
        which is exactly when it would be most useful, because the wrong
        run still costs the hours. A ``DefectEntry`` parsed from output
        closes that gap: the source calculation's own INCAR says whether
        the system was treated as magnetic.

        Only ``shielding`` (LCHIMAG) is refused. ``efg`` is a
        ground-state charge-density property and is fine on a magnet;
        ``hyperfine`` *requires* one. Guarding all three would be as
        wrong as guarding none.
        """
        violation = self._magnetic_violation(calc_type)
        if violation is not None:
            raise ValueError(violation.message)
        self._warn_if_magnetism_unknown(calc_type)

    def _magnetic_violation(self, calc_type: str | None):
        """The magnetic determination, as a violation rather than a raise
        -- so it can be collected alongside the others and waived by its
        own flag and no other."""
        if calc_type not in (None, "shielding"):
            return None
        state, reason = self.magnetism
        if state != "magnetic":
            return None
        return TechniqueViolation(
            kind="magnetic",
            override="allow_magnetic",
            cli_flag="--allow-magnetic",
            message=(
                f"{self.label}: {reason}, so LCHIMAG is the wrong quantity "
                "here. It computes the ORBITAL shielding only; on a magnetic "
                "system the shift is dominated by the Fermi contact "
                "interaction with the unpaired spin, which it does not "
                "contain at all -- the result is not less accurate, it is "
                "missing the dominant term. Use calc_type='hyperfine' "
                "(+ 'efg' for quadrupolar nuclei), or pass "
                "allow_magnetic=True if you specifically want the orbital "
                "part. See docs/nmr_validity.md."
            ),
        )

    def _warn_if_magnetism_unknown(self, calc_type: str | None) -> None:
        """Not a violation: it says what could not be determined. Emitted
        whether or not anything else refuses, since an unknown magnetic
        state is worth knowing about either way."""
        if calc_type not in (None, "shielding"):
            return
        state, reason = self.magnetism
        if state == "unknown":
            elements = sorted(
                {
                    site.specie.symbol
                    for site in self.structure
                    if getattr(site.specie, "block", None) in ("d", "f")
                }
            )
            hint = (
                f" The structure contains {', '.join(elements)}, which *can* "
                "carry a local moment -- but that is not a determination: "
                "low-spin Fe(II) and plenty of other d-block chemistry is "
                "diamagnetic, and only the calculation can say."
                if elements
                else ""
            )
            warnings.warn(
                f"{self.label}: {reason}, so whether LCHIMAG is the right "
                f"quantity here could not be checked.{hint} If the system is "
                "magnetic, an LCHIMAG run will complete without error and "
                "return orbital-only shieldings that look entirely normal "
                "(see docs/nmr_validity.md). Set ISPIN/MAGMOM deliberately, "
                "or parse this entry from finished output so the setting is "
                "carried over.",
                stacklevel=3,
            )


def source_incar(entry) -> dict:
    """The INCAR of the calculation this entry was parsed from, or ``{}``.

    ``doped`` stores it at
    ``calculation_metadata["run_metadata"]["defect_incar"]`` (with the
    bulk reference alongside as ``"bulk_incar"``), populated only when
    the entry came from parsed VASP output -- a freshly generated entry
    has an empty ``calculation_metadata``.

    ``"INCAR"`` is also accepted as a key because ``doped`` 3.2.1 reads
    ``run_metadata["INCAR"]`` in one place (``analysis.py``'s NUPDOWN
    check) while writing ``"defect_incar"``, so the name is not entirely
    settled upstream. Reading both costs nothing and means this does not
    break if that is reconciled either way.
    """
    metadata = getattr(entry, "calculation_metadata", None) or {}
    run = metadata.get("run_metadata") or {}
    for key in ("defect_incar", "INCAR", "incar"):
        incar = run.get(key)
        if incar:
            return {str(k).upper(): v for k, v in dict(incar).items()}
    return {}


def magnetic_state(incar: dict) -> tuple[str, str]:
    """``(state, reason)`` from a source INCAR, where ``state`` is
    ``"magnetic"``, ``"non_magnetic"`` or ``"unknown"``.

    **Read off the source calculation's own settings, never guessed from
    the composition.** "Contains Fe, therefore magnetic" is wrong often
    enough to be dangerous -- low-spin Fe(II) is diamagnetic, and so is
    plenty of 3d chemistry in a strong ligand field. What is decidable
    here is narrower and firmer: what the calculation that produced this
    structure was actually told to do.

    ``ISPIN=2`` with any non-zero ``MAGMOM`` entry is taken as magnetic
    on the source calculation's own authority. ``ISPIN=2`` with an
    all-zero ``MAGMOM`` is *not*: that is how a deliberately
    non-magnetic check is run.
    """
    if not incar:
        return "unknown", "the entry carries no source INCAR (not parsed from output)"

    ispin = incar.get("ISPIN")
    try:
        ispin = int(ispin) if ispin is not None else None
    except (TypeError, ValueError):
        ispin = None

    if ispin is None:
        return "unknown", "the source INCAR does not set ISPIN"
    if ispin == 1:
        return "non_magnetic", "the source calculation set ISPIN=1"

    magmom = incar.get("MAGMOM")
    if magmom is None:
        return (
            "unknown",
            "the source calculation set ISPIN=2 but no MAGMOM, so whether it "
            "converged to a magnetic state cannot be read off the INCAR",
        )
    try:
        values = [float(v) for v in (magmom if isinstance(magmom, (list, tuple)) else [magmom])]
    except (TypeError, ValueError):
        return "unknown", f"the source MAGMOM could not be interpreted ({magmom!r})"

    if any(abs(v) > 1e-8 for v in values):
        non_zero = sum(1 for v in values if abs(v) > 1e-8)
        return (
            "magnetic",
            f"the source calculation set ISPIN=2 with {non_zero} non-zero "
            f"MAGMOM entries (max {max(abs(v) for v in values):g} mu_B)",
        )
    return (
        "non_magnetic",
        "the source calculation set ISPIN=2 but every MAGMOM entry is zero",
    )


def inherited_incar_settings(entry, structure=None) -> tuple[dict, dict]:
    """``(settings, provenance)`` -- the physical INCAR tags to carry over
    from the source calculation, and a record of what happened to the rest.

    ``settings`` slots in **below** any user ``--incar``/
    ``incar_settings`` override and **above** this package's technique
    defaults: the source calculation decided the physics, the technique
    decides its own machinery, and the user overrides both.

    ``MAGMOM`` is only carried when its length matches the target
    structure. A moment list written for a different cell is not a
    coarser input, it is a different magnetic state -- so a mismatch
    drops it, keeps ``ISPIN``, and warns, rather than quietly handing
    VASP the wrong initial state or losing the spin polarisation too.
    """
    incar = source_incar(entry)
    provenance: dict = {
        "source": "doped DefectEntry calculation_metadata",
        "inherited": {},
        "skipped": {},
    }
    if not incar:
        provenance["source"] = None
        provenance["skipped"]["*"] = (
            "the entry carries no source INCAR (generated, not parsed from "
            "output), so every setting comes from this package's defaults"
        )
        return {}, provenance

    settings: dict = {}
    for tag in PROPAGATED_INCAR_TAGS:
        if tag not in incar:
            continue
        value = incar[tag]

        if tag == "MAGMOM" and structure is not None:
            values = value if isinstance(value, (list, tuple)) else [value]
            if len(values) != len(structure):
                provenance["skipped"][tag] = (
                    f"the source MAGMOM has {len(values)} entries but the "
                    f"structure has {len(structure)} sites -- a moment list "
                    "for a different cell describes a different magnetic "
                    "state, so it is dropped rather than reshaped"
                )
                warnings.warn(
                    f"Not carrying MAGMOM over: the source calculation's has "
                    f"{len(values)} entries and this structure has "
                    f"{len(structure)} sites. ISPIN is still inherited, so "
                    "the run will be spin-polarised but will start from "
                    "VASP's default moments -- set MAGMOM explicitly unless "
                    "you are certain that is what you want.",
                    stacklevel=3,
                )
                continue

        settings[tag] = value
        provenance["inherited"][tag] = PROPAGATED_INCAR_TAGS[tag]

    present_hybrid = [tag for tag in _HYBRID_TAGS if incar.get(tag)]
    if present_hybrid:
        provenance["skipped"]["hybrid"] = (
            f"the source calculation used a hybrid functional ({', '.join(present_hybrid)}), "
            "which is not carried over -- see the warning"
        )
        warnings.warn(
            f"The source calculation used a hybrid functional "
            f"({', '.join(present_hybrid)}), and these tags are NOT carried "
            "over. LCHIMAG's GIPAW linear response is a semilocal "
            "implementation and LEPSILON is not compatible with hybrids at "
            "all (LCALCEPS is the finite-field alternative). The inputs "
            "written here are semilocal, so they are not at the same level "
            "of theory as the structure they were built from -- decide "
            "deliberately rather than inheriting.",
            stacklevel=3,
        )

    for reason, tags in NOT_PROPAGATED.items():
        present = [tag for tag in tags if tag in incar]
        if present:
            provenance["skipped"][", ".join(present)] = reason
    return settings, provenance


def _require_doped(what: str):
    try:
        import doped  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised by hand
        raise ImportError(
            f"{what} needs `doped` installed (pip install doped). This is "
            "the convenience route only -- every generate_*_calculation in "
            "this package still takes a plain Structure and coordinates, "
            "so the file-based route works without it."
        ) from exc


def _strip_oxidation_states(structure):
    """A copy with oxidation states removed, or the original if it has
    none -- see the module docstring, "Oxidation states"."""
    if structure is None:
        return None
    copy = structure.copy()
    try:
        copy.remove_oxidation_states()
    except Exception:  # pragma: no cover - pymatgen raises nothing here today
        return structure
    return copy


def _safe_is_shallow(entry) -> bool | None:
    """``entry.is_shallow`` if it can be read for free, else ``None``.

    It is a ``pydefect`` eigenvalue analysis behind a property, and it
    needs calculation outputs that a freshly generated entry does not
    have. ``None`` means "not determined", which is honest; guessing
    ``False`` would read as "not shallow".
    """
    try:
        return bool(entry.is_shallow)
    except Exception:
        return None


def defect_context(entry, *, structure=None) -> DefectContext:
    """Extract a :class:`DefectContext` from a ``doped`` ``DefectEntry``.

    ``structure``: substitute a relaxed supercell (e.g.
    ``Structure.from_file("CONTCAR")``) while taking everything else --
    coordinates, charge, bulk reference, name -- from the entry. Site
    order is preserved by VASP relaxation (see the module docstring), so
    indices still correspond; use this whenever the entry's own
    ``defect_supercell`` is the unrelaxed generated cell, which it is
    unless the entry was parsed from finished calculations.
    """
    _require_doped("defect_context")
    from ._doped_style import format_defect_name

    supercell = structure if structure is not None else entry.defect_supercell
    if supercell is None:
        raise ValueError(
            f"{getattr(entry, 'name', entry)!r} carries no defect_supercell "
            "and no structure= was given -- nothing to set a calculation up "
            "from. Pass structure=Structure.from_file('CONTCAR')."
        )

    coords = getattr(entry, "sc_defect_frac_coords", None)
    if coords is None and getattr(entry, "defect_supercell_site", None) is not None:
        coords = entry.defect_supercell_site.frac_coords
    frac = tuple(float(x) for x in coords) if coords is not None else None

    equivalent = tuple(
        tuple(float(x) for x in site.frac_coords)
        for site in getattr(entry, "equivalent_supercell_sites", []) or []
    )

    name = getattr(entry, "name", None) or "defect"
    structure_for_magmom = _strip_oxidation_states(supercell)
    inherited, provenance = inherited_incar_settings(entry, structure_for_magmom)
    return DefectContext(
        structure=_strip_oxidation_states(supercell),
        bulk_structure=_strip_oxidation_states(getattr(entry, "bulk_supercell", None)),
        defect_frac_coords=frac,
        charge_state=int(getattr(entry, "charge_state", 0)),
        label=name,
        formatted_label=format_defect_name(name),
        equivalent_sites=equivalent,
        wyckoff=getattr(entry, "wyckoff", None),
        is_shallow=_safe_is_shallow(entry),
        entry_name=getattr(entry, "entry_id", None) or name,
        source_incar=source_incar(entry),
        inherited_incar=inherited,
        incar_provenance=provenance,
        metadata={
            "doped_name": name,
            "charge_state": int(getattr(entry, "charge_state", 0)),
            "wyckoff": getattr(entry, "wyckoff", None),
            "degeneracy_factors": dict(getattr(entry, "degeneracy_factors", {}) or {}),
        },
    )


def load_defect_entries(path: str | Path) -> dict[str, Any]:
    """``{name: DefectEntry}`` from a ``doped`` JSON file.

    Tolerant about what is in the file, because ``doped`` writes several
    shapes and a user should not have to know which they have:

    * a ``DefectThermodynamics`` -> its ``defect_entries``;
    * a ``DefectsGenerator`` -> its ``defect_entries``;
    * a plain ``dict`` of entries -> itself;
    * a ``list`` of entries -> keyed by each entry's ``name``;
    * a single ``DefectEntry`` -> a one-item dict.

    Loaded through ``monty.serialization.loadfn``, which is what
    ``doped`` serialises with.
    """
    _require_doped("load_defect_entries")
    from monty.serialization import loadfn

    obj = loadfn(str(path))

    for attribute in ("defect_entries",):
        if hasattr(obj, attribute):
            obj = getattr(obj, attribute)
            break

    if isinstance(obj, dict):
        entries = obj
    elif isinstance(obj, (list, tuple)):
        entries = {getattr(e, "name", str(i)): e for i, e in enumerate(obj)}
    elif hasattr(obj, "charge_state"):  # a single DefectEntry
        entries = {getattr(obj, "name", "defect"): obj}
    else:
        raise ValueError(
            f"{path} did not contain anything recognisable as doped defect "
            f"entries (got {type(obj).__name__}). Expected a "
            "DefectThermodynamics, a DefectsGenerator, a dict/list of "
            "DefectEntry, or one DefectEntry."
        )

    bad = [k for k, v in entries.items() if not hasattr(v, "charge_state")]
    if bad:
        raise ValueError(
            f"{path}: {len(bad)} item(s) are not DefectEntry objects "
            f"(e.g. {bad[0]!r} is {type(entries[bad[0]]).__name__}). "
            "Was this file written by doped?"
        )
    return dict(entries)


def summarise_entries(entries: dict[str, Any]) -> list[dict]:
    """One row per entry for ``spec list``: name, charge, and whether it
    carries finished calculation output.

    Whether output is attached is reported as what is actually knowable
    from the file, and **not** as "converged", which a JSON cannot say.

    The test is ``bulk_entry is not None`` or a non-empty
    ``calculation_metadata``. Checked against doped 3.2.1 rather than
    assumed, because the obvious test is wrong: a freshly generated
    entry's ``sc_entry_energy`` is ``0.0``, not ``None``, so
    "has an energy" marks every generated entry as parsed. A generated
    entry has ``bulk_entry = None``, ``calculation_metadata = {}`` and
    ``corrections = {}``; a parsed one has all three.
    """
    rows = []
    for name, entry in entries.items():
        parsed = (
            getattr(entry, "bulk_entry", None) is not None
            or bool(getattr(entry, "calculation_metadata", None))
        )
        energy = None
        if parsed:
            try:
                energy = entry.sc_entry_energy
            except Exception:
                energy = None
        supercell = getattr(entry, "defect_supercell", None)
        rows.append(
            {
                "name": name,
                "charge_state": int(getattr(entry, "charge_state", 0)),
                "wyckoff": getattr(entry, "wyckoff", None),
                "n_sites": len(supercell) if supercell is not None else None,
                "has_calculation": parsed,
                "energy_eV": energy,
                "is_shallow": _safe_is_shallow(entry),
            }
        )
    return sorted(rows, key=lambda r: (r["name"].rsplit("_", 1)[0], r["charge_state"]))


def _override_for(
    context,
    technique: str | None,
    calc_type: str | None,
    allow_charged: bool,
    allow_magnetic: bool,
    allow_mixed_theory: bool,
) -> bool:
    """Which ``allow_*`` flag answers the refusal ``check_technique``
    just raised.

    Shared by ``for_calculation`` and the CLI so the two cannot drift:
    three guards now fire from one method, and matching the wrong flag to
    a refusal would either wave through something the user did not
    authorise or refuse something they did.

    Order matters. ``check_technique`` tests charge first, so a charged
    *and* hybrid entry is refused for its charge and must be answerable
    by ``allow_charged`` -- the same order is reproduced here rather than
    inferred.
    """
    if context.is_charged and technique in CHARGED_CELL_UNSUPPORTED:
        return allow_charged
    if context.is_hybrid_source and technique in MIXED_THEORY_UNSUPPORTED:
        if technique != "nmr" or calc_type in _MIXED_THEORY_NMR_CALC_TYPES:
            return allow_mixed_theory
    return allow_magnetic


def for_calculation(
    entry,
    generate: Callable,
    *,
    technique: str | None = None,
    structure=None,
    allow_charged: bool = False,
    allow_magnetic: bool = False,
    allow_mixed_theory: bool = False,
    inherit_incar: bool = True,
    calc_type: str | None = None,
    **kwargs,
):
    """Call any ``generate_*_calculation`` with the arguments a
    ``DefectEntry`` already carries.

    Only fills in what the target function actually accepts, by
    inspecting its signature -- ``defect_frac_coords`` goes to
    ``generate_xas_calculation``/``generate_xps_calculation`` and is
    silently not passed to ``generate_nmr_calculation``, which does not
    take it (NMR uses the coordinates at *parse* time instead). Anything
    passed explicitly in ``kwargs`` wins, so this never overrides a
    deliberate choice.

    ``technique`` (e.g. ``"ir"``) enables the charge-state guard; it is
    inferred from the function's module when not given.
    """
    import inspect

    context = defect_context(entry, structure=structure)

    if technique is None:
        module = getattr(generate, "__module__", "") or ""
        technique = module.rsplit(".", 1)[-1]
    if technique == "nmr" and calc_type is None:
        calc_type = kwargs.get("calc_type")
    if not (allow_charged and allow_magnetic):
        try:
            context.check_technique(technique, calc_type=calc_type)
        except ValueError:
            if not _override_for(context, technique, calc_type, allow_charged,
                                 allow_magnetic, allow_mixed_theory):
                raise

    parameters = inspect.signature(generate).parameters

    # `calc_type` is a named parameter of THIS function (the guard needs
    # it before the call), so it does not reach **kwargs on its own --
    # forward it explicitly where the target accepts it. Without this,
    # for_calculation(..., calc_type="efg") silently set up a *shielding*
    # calculation, which is both wrong and hard to notice.
    if calc_type is not None and "calc_type" in parameters:
        kwargs.setdefault("calc_type", calc_type)

    supplied = {"structure": context.structure}
    if "defect_frac_coords" in parameters and context.defect_frac_coords is not None:
        supplied["defect_frac_coords"] = context.defect_frac_coords

    for key, value in supplied.items():
        kwargs.setdefault(key, value)

    # Physics from the source calculation, below anything the caller
    # passed explicitly: the source decided ISPIN/MAGMOM/LDAU/ENCUT, the
    # technique decides its own machinery, the caller overrides both.
    #
    # Matched by suffix rather than by name: most techniques take one
    # `incar_settings`, but IR takes `phonon_incar_settings` AND
    # `born_incar_settings`, and a magnetic system needs ISPIN on both.
    # Checking for the exact name silently skipped IR entirely.
    if inherit_incar and context.inherited_incar:
        for name in parameters:
            if not name.endswith("incar_settings"):
                continue
            merged = dict(context.inherited_incar)
            merged.update(kwargs.get(name) or {})
            kwargs[name] = merged

    if context.is_shallow:
        warnings.warn(
            f"{context.label} is flagged shallow (perturbed host state) by "
            "doped's eigenvalue analysis. Its wavefunction is delocalised, "
            "so the strongly local signatures this package looks for -- a "
            "localised vibrational mode, a core-level shift on one atom -- "
            "are not expected to be large. The calculation is still set up; "
            "this is about what to expect from it.",
            stacklevel=2,
        )
    return generate(**kwargs)
