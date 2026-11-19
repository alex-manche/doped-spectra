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

The dark state of a defect (transient absorption)
-------------------------------------------------
``dark_defect_state`` reads from a ``DefectThermodynamics`` what
``srh.steady_state_trapping`` and ``tas.defect_transient_absorption``
take as a defect with the pump off:

* **The Fermi level**, given, or solved by doped from charge neutrality
  with its bulk DOS. That is either the equilibrium one at the
  measurement temperature, or the quenched one, with the defect
  concentrations frozen in at an annealing temperature, which doped
  recommends for a real sample.
* **The charge-state fractions** at that level. They include the
  entries' degeneracy factors, which ``srh.equilibrium_populations``
  takes as 1. For v_Cd in CdTe those are 6, 8 and 1: at its quenched
  Fermi level they put 3% of it in the -2 state rather than 16%, and
  where it is mostly -2 they make the metastable -1 state 8 times more
  likely. They are computed from the formation energies in log space,
  not taken from doped's concentrations (``_charge_states`` says why).
* **The single-electron levels** (q/q-1) between adjacent charge states,
  metastable ones included. A capture moves one electron, so a
  negative-U defect such as v_Cd needs its (0/-1) and (-1/-2) levels,
  not doped's stable (0/-2).
* **The concentration**, all charge states together: the frozen-in one
  when quenched, otherwise the equilibrium one at the Fermi level. It
  needs chemical potentials.
* **A dopant at its measured concentration** (``fixed_concentrations``,
  ``anneal_with_fixed_totals``): the totals named are held at the anneal
  and after the quench, and the Fermi level is solved with them there at
  both. doped 3.2.1 fixes a concentration through its py-sc-fermi backend,
  after the anneal only, so the free defects freeze in as if the dopant
  had been absent; holding it during the anneal took two private
  ``FermiSolver`` methods (the NFPP concentrations were made that way).
  This is the same calculation on doped's public concentrations and
  carrier densities, with no second backend.

Only the Fermi level crosses over to the TAS host. The emission rates
come from detailed balance with the dark fractions (srh.py, part 3), so
the levels never need placing on the host's energy scale, and the
fractions stay on doped's, where they are right. The Fermi level crosses
as "eV above the VBM", which means the same thing only when the host and
doped share a functional, as defect TAS requires anyway (tas.py, part 6).
``DarkDefectState.check_host_gap`` therefore refuses a host whose gap
differs from doped's by more than 0.05 eV, about 2 kT at 300 K. doped's
own carrier densities are kept for comparison. On the PBE fixture host,
at doped's quenched Fermi level for v_Cd, the host would hold 3.9e15
holes per cm^3 against doped's 3.0e13, which is what the check is for.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Collection, Sequence

__all__ = [
    "DefectContext",
    "defect_context",
    "load_defect_entries",
    "for_calculation",
    "summarise_entries",
    "source_incar",
    "source_kpoints",
    "source_potcar",
    "potcar_titels",
    "kpoints_object",
    "drop_nupdown_without_spin",
    "KPOINTS_INHERITED_TECHNIQUES",
    "inherited_incar_settings",
    "defect_incar_settings",
    "magnetic_state",
    "check_spin_constraint",
    "DarkDefectState",
    "dark_defect_state",
    "anneal_with_fixed_totals",
    "charge_transition",
    "CONFIGURATION_WINDOW_EV",
    "HOST_GAP_TOLERANCE_EV",
    "CHARGED_CELL_UNSUPPORTED",
    "PROPAGATED_INCAR_TAGS",
    "NOT_PROPAGATED",
    "FORCED_INCAR_TAGS",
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
# LDAU* and no ENCUT, so `spec nmr setup` on a 24-Fe(II) cell wrote an
# INCAR with no ISPIN at all -- VASP defaults to ISPIN=1, the run
# completes without error, and the shieldings it returns are for a
# non-magnetic electronic structure that does not exist. A silent wrong
# answer, not a refusal.

PROPAGATED_INCAR_TAGS: dict[str, str] = {
    "GGA": (
        "the exchange-correlation functional. Absent, VASP takes the "
        "POTCAR's own (PBE, for the PBE library), so a PBEsol source would "
        "be probed with a functional its structure was not relaxed at"
    ),
    "METAGGA": (
        "the meta-GGA, for the same reason: absent, an r2SCAN source gets "
        "a PBE calculation with nothing to say so. Carried, but untested: "
        "no route in this package has been run at a meta-GGA"
    ),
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
    "output control, orthogonal to the physics (LDAUPRINT is set to 0 "
    "instead -- see FORCED_INCAR_TAGS)": (
        "LWAVE", "LCHARG", "LORBIT", "NEDOS", "LVHAR", "LVTOT", "LELF", "LDAUPRINT",
    ),
    "machine-specific parallelisation, not a property of the system (and "
    "NCORE is forced to 1 for the PEAD/LEPSILON routes)": (
        "NCORE", "NPAR", "KPAR", "LPLANE", "LSCALAPACK", "LSCALU",
    ),
}

# NELECT is in neither table on purpose: it is not a setting to carry or
# to drop, it is the charge state written in the only form VASP reads.
# Listing it as "not propagated" used to mean that nothing wrote it at all,
# so every calculation set up from a charged entry ran at the NEUTRAL
# electron count -- a different defect, with nothing to say so. It is now
# resolved per calculation by DefectContext.resolve_electron_count: taken
# from the source INCAR when the cell is the same one, checked against
# neutral(POTCAR) - q whenever a POTCAR is supplied, computed from the
# POTCAR when there is no source value, and refused for a charged cell
# when neither is available.

# The *_incar_settings parameters that describe the entry's own cell at its
# own charge state, and so get its NELECT (see for_calculation).
_SAME_CELL_INCAR_PARAMETERS = (
    "incar_settings", "phonon_incar_settings", "born_incar_settings",
    "raman_incar_settings",
)

# How far a NELECT may sit from neutral(POTCAR) - q before it is called a
# different charge state. VASP electron counts are integers, or exact
# fractions for a deliberate fractional charge; anything beyond rounding
# noise is a real disagreement.
_NELECT_TOL = 1e-6

# Set on every VASP setup built from a DefectEntry, whatever the source
# calculation had, unless the caller sets the tag explicitly. Neither
# inherited nor a technique default: one value, for one stated reason.
FORCED_INCAR_TAGS: dict[str, tuple[Any, str]] = {
    "LDAUPRINT": (
        0,
        "LDAUPRINT = 2 prints the occupation matrix of every +U atom at every "
        "electronic step: a 208-atom DFT+U supercell wrote 15 million lines "
        "(2.2 GB) of OUTCAR in 66 ionic steps. It is diagnostic output, not "
        "physics, so it is off unless asked for (--incar LDAUPRINT=...)",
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
        "one, which is usually prohibitive -- though `spec raman setup "
        "--epsilon-method lcalceps` does it for a filtered set of modes. "
        "Re-relax semilocally, or "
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
    # {element: count} of the cell the source calculation ran on (the
    # entry's own defect_supercell), or None when the entry carries none.
    # Lets the source NELECT be reused only for the same cell.
    source_composition: dict | None = None
    # The source calculation's automatic k-mesh (``source_kpoints``) and
    # its POTCARs' TITELs (``source_potcar``), when the entry was parsed
    # from output; None otherwise.
    source_kpoints: dict | None = None
    source_potcar: tuple[str, ...] | None = None

    def check_potcar(self, potcar_path, *, allow_mismatch: bool = False) -> dict:
        """Compare the POTCAR given for a calculation of this entry with
        the one its source calculation ran with, element by element, by
        TITEL (variant and date): ``(record)``, and **refuse** a difference
        unless ``allow_mismatch``.

        Another POTCAR of the same element is another energy surface: the
        relaxed structure is not its minimum, and forces, core levels and
        the valence it counts can all differ. Two variants with the same
        ZVAL (Ni 06Sep2000 and Ni 02Aug2007) pass the NELECT check, so
        without this nothing would notice. Nothing is checked without a
        POTCAR, or when the entry records none."""
        if potcar_path is None:
            return {"status": "not checked: no POTCAR given"}
        if not self.source_potcar:
            return {"status": "not checked: the entry records no POTCAR (generated, not parsed from output)"}
        given = potcar_titels(potcar_path)
        source = {_potcar_element(t): " ".join(t.split()) for t in self.source_potcar}
        ours = {_potcar_element(t): " ".join(t.split()) for t in given}
        differ = {el: {"given": ours[el], "source": source[el]} for el in ours
                  if el in source and ours[el] != source[el]}
        record = {"source": list(self.source_potcar), "given": list(given), "differ": differ}
        if not differ:
            return {"status": "same as the source calculation's", **record}
        shown = "; ".join(f"{el}: {d['given']} given, {d['source']} in the source" for el, d in differ.items())
        message = (
            f"{self.label}: the POTCAR given is not the one its source calculation ran with ({shown}). "
            "Another POTCAR of an element is another energy surface: the entry's relaxed structure is not "
            "its minimum, and forces, core levels and the electron count it implies can differ -- with the "
            "same ZVAL, the NELECT check cannot notice. Use the source's POTCAR, or pass "
            "--allow-potcar-mismatch (allow_potcar_mismatch=True) to go ahead, which is recorded."
        )
        if not allow_mismatch:
            raise ValueError(message)
        warnings.warn(message, stacklevel=3)
        return {"status": "differs: allowed (--allow-potcar-mismatch)", **record}

    def resolve_electron_count(
        self, *, potcar_path=None, user_settings: dict | None = None
    ) -> tuple[dict, dict]:
        """``(settings, provenance)``: the ``NELECT`` this cell must run
        with, and where that number came from.

        ``NELECT`` is how VASP is told the charge state, so leaving it out
        of a charged cell's INCAR does not make the calculation "default",
        it makes it the neutral defect. In order:

        1. An explicit ``NELECT`` from the caller wins (it is how the IR
           Born-charge donor is run at the neutral count on purpose). It
           is compared with neutral(POTCAR) - q when a POTCAR is given,
           and a disagreement warns rather than refuses.
        2. The source calculation's own ``NELECT``, when the cell is the
           same one (same composition as the entry's ``defect_supercell``).
           With a POTCAR it is checked against neutral(POTCAR) - q, and a
           mismatch **refuses**: it means the source ran at another charge
           state than its entry claims (e.g. a charged state run with the
           neutral count), and reproducing it would carry the error into
           every spectrum built on it.
        3. neutral(POTCAR) - q, when a POTCAR is given.
        4. Otherwise a neutral cell keeps VASP's default count, and a
           charged one is **refused** -- there is no honest default.

        ``settings`` is ``{}`` or ``{"NELECT": value}``, to be merged
        between the inherited tags and the caller's own overrides.
        """
        user = {str(key).upper(): value for key, value in (user_settings or {}).items()}
        q = int(self.charge_state)

        neutral = None
        if potcar_path is not None:
            from .vasp_electrons import neutral_nelect

            neutral = float(neutral_nelect(self.structure, potcar_path))
        expected = None if neutral is None else neutral - q

        if "NELECT" in user:
            value = float(user["NELECT"])
            if expected is not None and abs(value - expected) > _NELECT_TOL:
                warnings.warn(
                    f"{self.label}: NELECT={value:g} was given explicitly, while charge "
                    f"state {q:+d} with this POTCAR implies {expected:g} (neutral "
                    f"{neutral:g}). Using the explicit value -- right for a deliberate "
                    "neutral-count donor (e.g. IR Born charges), wrong otherwise.",
                    stacklevel=3,
                )
            return {}, {"value": value, "source": "explicit NELECT from the caller"}

        source_value = self.source_incar.get("NELECT")
        same_cell = (
            self.source_composition is not None
            and _composition_counts(self.structure) == self.source_composition
        )
        if source_value is not None and same_cell:
            value = float(source_value)
            if expected is not None and abs(value - expected) > _NELECT_TOL:
                raise ValueError(
                    f"{self.label}: the source calculation ran with NELECT={value:g}, but "
                    f"charge state {q:+d} with this POTCAR needs {expected:g} (neutral "
                    f"{neutral:g} - ({q:+d})). The source was not run at the charge state "
                    "its entry claims -- e.g. a charged state run with the neutral "
                    "electron count -- so its structure and energy describe another "
                    "defect. Re-run the source calculation, or pass --incar NELECT=... "
                    "if you really mean a different count."
                )
            checked = (
                "checked against neutral(POTCAR) - q"
                if expected is not None
                else "NOT checked against a POTCAR (pass --potcar to check it)"
            )
            return {"NELECT": value}, {
                "value": value,
                "source": f"source calculation's NELECT, same cell; {checked}",
            }

        if expected is not None:
            if q == 0:
                return {}, {
                    "value": expected,
                    "source": "neutral cell: VASP's default count, equal to neutral(POTCAR)",
                }
            return {"NELECT": expected}, {
                "value": expected,
                "source": f"neutral(POTCAR) = {neutral:g} minus charge state {q:+d}",
            }

        if q != 0:
            why = (
                "the source INCAR has no NELECT"
                if source_value is None
                else "the structure is not the cell the source calculation ran on"
            )
            raise ValueError(
                f"{self.label} has charge state {q:+d}, and the electron count for this "
                f"cell cannot be established: {why}, and no POTCAR was given. Without "
                "NELECT, VASP runs the NEUTRAL cell -- a different defect, with nothing "
                "to say so. Pass --potcar (the POTCAR you will run with; NELECT is then "
                "neutral - q) or --incar NELECT=<value>."
            )
        return {}, {
            "value": None,
            "source": "neutral cell: VASP's default count (no POTCAR and no source NELECT to check it)",
        }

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
            # Group 12 (Zn, Cd, Hg) excluded: a closed d10 shell, and naming
            # Cd on every CdTe entry would teach users to skip the warning.
            elements = sorted(
                {
                    site.specie.symbol
                    for site in self.structure
                    if getattr(site.specie, "block", None) in ("d", "f")
                    and getattr(site.specie, "group", None) != 12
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


def source_kpoints(entry) -> dict | None:
    """The automatic k-mesh of the calculation this entry was parsed from:
    ``{"style": "Gamma" | "Monkhorst", "mesh": (a, b, c)}``, or ``None``.

    ``doped`` keeps the source's ``Kpoints`` (read from vasprun.xml) as
    ``calculation_metadata["run_metadata"]["defect_kpoints"]``. ``None``
    when the entry carries none (generated, not parsed), and for anything
    but an unshifted automatic mesh (an explicit list, a shifted mesh),
    which a setup cannot reproduce from three integers."""
    metadata = getattr(entry, "calculation_metadata", None) or {}
    kpoints = (metadata.get("run_metadata") or {}).get("defect_kpoints")
    if kpoints is not None and not isinstance(kpoints, dict):
        kpoints = kpoints.as_dict() if hasattr(kpoints, "as_dict") else None
    if not kpoints:
        return None
    style = str(kpoints.get("generation_style", "")).strip().lower()
    style = "Gamma" if style.startswith("g") else "Monkhorst" if style.startswith("m") else None
    mesh = kpoints.get("kpoints") or []
    shift = kpoints.get("usershift") or (0, 0, 0)
    try:
        divisions = tuple(int(round(float(n))) for n in mesh[0]) if len(mesh) == 1 else ()
        shifted = any(abs(float(s)) > 1e-8 for s in shift)
    except (TypeError, ValueError, IndexError):
        return None
    if style is None or len(divisions) != 3 or min(divisions) < 1 or shifted:
        return None
    return {"style": style, "mesh": divisions}


#: Techniques whose setup takes the source calculation's k-mesh when none is
#: given: their quantities are of the same cell's ground state (forces, core
#: levels, EFG, shieldings), at the mesh it was converged at. Not optical,
#: photoemission or TAS, whose spectra converge far more slowly with k and
#: whose mesh is asked for on purpose; not FEFF or GPAW, which take none.
KPOINTS_INHERITED_TECHNIQUES = ("ir", "raman", "nmr", "xps", "xas", "pl")


def kpoints_object(record: dict):
    """A pymatgen ``Kpoints`` for ``source_kpoints``' record."""
    from pymatgen.io.vasp.inputs import Kpoints

    make = Kpoints.gamma_automatic if record["style"] == "Gamma" else Kpoints.monkhorst_automatic
    return make(tuple(record["mesh"]))


def drop_nupdown_without_spin(settings: dict, user: dict | None = None) -> str | None:
    """Remove an inherited ``NUPDOWN`` from ``settings`` when ``ISPIN`` is 1
    there: with no spin channels a fixed moment means nothing, and keeping
    it writes an INCAR that says otherwise. One the user typed is kept.
    Returns why it was removed, or ``None``."""
    try:
        non_polarised = settings.get("ISPIN") is not None and int(settings["ISPIN"]) == 1
    except (TypeError, ValueError):
        return None
    if not non_polarised or "NUPDOWN" not in settings or "NUPDOWN" in (user or {}):
        return None
    value = settings.pop("NUPDOWN")
    return f"NUPDOWN={value} (inherited) removed: ISPIN=1 has no spin channels for a fixed moment"


def source_potcar(entry) -> tuple[str, ...] | None:
    """The TITELs of the source calculation's POTCARs, in its order, from
    ``calculation_metadata["run_metadata"]["defect_potcar_symbols"]``
    (pymatgen's ``potcar_spec``: ``{"titel", "hash", ...}`` per species,
    or plain symbols in older files), or ``None``."""
    metadata = getattr(entry, "calculation_metadata", None) or {}
    spec = (metadata.get("run_metadata") or {}).get("defect_potcar_symbols")
    if not spec:
        return None
    titels = [item.get("titel") if isinstance(item, dict) else item for item in spec]
    return tuple(" ".join(str(t).split()) for t in titels) if all(titels) else None


def potcar_titels(path) -> tuple[str, ...]:
    """Each dataset's TITEL in a POTCAR file, in order: its ``TITEL =``
    lines, or, in a file without them, each dataset's first line."""
    text = Path(path).read_text(errors="replace")
    titels = re.findall(r"^\s*TITEL\s*=\s*(.+?)\s*$", text, flags=re.M)
    if not titels:
        blocks = re.split(r"^\s*End of Dataset\s*$", text, flags=re.M)
        titels = [next((line for line in block.splitlines() if line.strip()), "") for block in blocks]
    return tuple(" ".join(t.split()) for t in titels if t.strip())


def _potcar_element(titel: str) -> str:
    """``"PAW_PBE Ni_pv 02Aug2007"`` -> ``"Ni"``."""
    parts = titel.split()
    return (parts[1] if len(parts) > 1 else parts[0]).split("_")[0]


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
        # Without moments, the electron count can still decide it: a fixed
        # net moment, or an odd count, is at least one unpaired electron.
        # NUPDOWN = 0 decides nothing (an antiferromagnet has it too).
        try:
            nupdown = float(incar["NUPDOWN"]) if incar.get("NUPDOWN") is not None else None
            nelect = float(incar["NELECT"]) if incar.get("NELECT") is not None else None
        except (TypeError, ValueError):
            nupdown = nelect = None
        if nupdown is not None and abs(nupdown) > 1e-8:
            return "magnetic", f"the source calculation set ISPIN=2 with a fixed net moment, NUPDOWN={nupdown:g}"
        if nelect is not None and abs(nelect - round(nelect)) < _NELECT_TOL and round(nelect) % 2:
            return ("magnetic", f"the source calculation set ISPIN=2 with an odd electron count, NELECT={nelect:g}: "
                                "at least one electron is unpaired")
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


def _composition_counts(structure) -> dict | None:
    """``{element symbol: count}``, or ``None`` without a structure."""
    if structure is None:
        return None
    counts: dict[str, int] = {}
    for site in structure:
        symbol = getattr(site.specie, "symbol", str(site.specie))
        counts[symbol] = counts.get(symbol, 0) + 1
    return counts


def check_spin_constraint(nelect, nupdown, *, label: str = "this calculation", ispin=None) -> None:
    """Refuse an INCAR whose fixed moment cannot be met with whole electrons.

    With ``NUPDOWN`` fixed, VASP fills ``(NELECT + NUPDOWN)/2`` majority
    and ``(NELECT - NUPDOWN)/2`` minority electrons. When the two numbers
    have different parities those are half-integers: the run completes,
    with a half-occupied band in each channel, describing a state nobody
    asked for. Nothing is checked when either value is unknown or
    fractional (a fractional NELECT is a deliberate choice).

    With ``ispin`` 1 there are no spin channels: an odd ``NELECT`` puts the
    odd electron in a half-filled band, which is refused for the same
    reason, and ``nupdown`` is not checked (the caller drops it).
    """
    try:
        non_polarised = ispin is not None and int(ispin) == 1
    except (TypeError, ValueError):
        non_polarised = False
    if non_polarised:
        try:
            n = float(nelect)
        except (TypeError, ValueError):
            return
        if abs(n - round(n)) <= _NELECT_TOL and round(n) % 2:
            raise ValueError(
                f"{label}: NELECT={n:g} is odd and ISPIN=1, so the odd electron would sit in a "
                "half-filled band -- a non-spin-polarised calculation of this cell describes no state "
                "of it. The defect has an unpaired electron: run it spin-polarised (ISPIN=2, with the "
                "source's NUPDOWN), or, for NMR, take the paramagnetic route (--calc-type hyperfine) "
                "rather than LCHIMAG shielding."
            )
        return
    if nelect is None or nupdown is None:
        return
    try:
        n = float(nelect)
        m = float(nupdown)
    except (TypeError, ValueError):
        return
    if abs(n - round(n)) > _NELECT_TOL or abs(m - round(m)) > _NELECT_TOL:
        return
    if abs(m) > n:
        raise ValueError(f"{label}: NUPDOWN={m:g} exceeds NELECT={n:g}.")
    if (round(n) - round(m)) % 2:
        raise ValueError(
            f"{label}: NELECT={n:g} and NUPDOWN={m:g} have different parities, so "
            f"VASP would put {(n + m) / 2:g} electrons in one spin channel and "
            f"{(n - m) / 2:g} in the other -- half-occupied bands, a state nobody "
            "chose. The usual cause is a NUPDOWN carried over from a calculation "
            "with another electron count (another charge state, or a core hole "
            "that adds an electron). Set NUPDOWN for this NELECT explicitly with "
            "--incar NUPDOWN=..."
        )


def _magmom_total(magmom) -> float | None:
    """Signed sum of a collinear MAGMOM list, ``None`` otherwise."""
    values = magmom if isinstance(magmom, (list, tuple)) else [magmom]
    try:
        return float(sum(float(value) for value in values))
    except (TypeError, ValueError):
        return None  # non-collinear (3-vectors) or unparseable: not checked


def _warn_if_nupdown_contradicts_magmom(incar: dict, label: str) -> None:
    """Warn when an inherited NUPDOWN pins a total moment far from the one
    the inherited MAGMOM describes.

    The case this exists for: ``doped``'s INCARs set ``NUPDOWN`` to 0 or 1
    from the electron-count parity, which is right for a non-magnetic host
    and, on a ferromagnet, forces the total moment to ~0 and quenches
    local moments. That calculation's structure and energy -- and any
    spectrum set up from it -- describe a collapsed magnetic state. A
    warning, not a refusal: an imposed low-spin or ferrimagnetic state
    can be deliberate.
    """
    if int(incar.get("ISPIN", 1) or 1) != 2:
        return
    nupdown = incar.get("NUPDOWN")
    total = _magmom_total(incar.get("MAGMOM")) if incar.get("MAGMOM") is not None else None
    if nupdown is None or total is None:
        return
    try:
        nupdown = float(nupdown)
    except (TypeError, ValueError):
        return
    if abs(total - nupdown) > max(2.0, 0.25 * abs(total)):
        warnings.warn(
            f"{label}: the source calculation fixed NUPDOWN={nupdown:g}, while its "
            f"initial MAGMOM adds up to {total:g} mu_B. A NUPDOWN of 0 or 1 is what "
            "doped writes from the electron-count parity, for non-magnetic hosts; on "
            "a magnetic host it forces the total moment down and can quench local "
            "moments. That NUPDOWN is inherited here, so this calculation would "
            "describe the same state -- check the source's converged moments, and "
            "pass --incar NUPDOWN=... if the source state is not the one intended.",
            stacklevel=3,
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

    if "NUPDOWN" in settings:
        _warn_if_nupdown_contradicts_magmom(incar, getattr(entry, "name", None) or "defect")

    if _is_set(settings.get("METAGGA")):
        warnings.warn(
            f"The source calculation used a meta-GGA (METAGGA = {settings['METAGGA']}), "
            "and the tag is carried over, so the INCARs written from this entry "
            "are at its functional. No route in this package has been run at a "
            "meta-GGA. VASP's LCALCEPS page says density-functional perturbation "
            "theory is not implemented for functionals that depend explicitly on "
            "the orbitals, so a run that sets LEPSILON (the Born charges for IR, "
            "the dielectric tensors for Raman) may stop: the finite-field route "
            "(--epsilon-method lcalceps) is the one to try. The POTCARs must also "
            "carry the core's kinetic-energy density (VASP's METAGGA page). Check "
            "the first run of each kind before trusting the rest.",
            stacklevel=3,
        )

    present_hybrid = [tag for tag in _HYBRID_TAGS if incar.get(tag)]
    if present_hybrid:
        provenance["skipped"]["hybrid"] = (
            f"the source calculation used a hybrid functional ({', '.join(present_hybrid)}), "
            "which is not carried over -- see the warning"
        )
        warnings.warn(
            f"The source calculation used a hybrid functional "
            f"({', '.join(present_hybrid)}), and these tags are NOT carried "
            "over: a VASP INCAR written from this entry is semilocal, so not "
            "at the level of theory of the structure it was built from. For a "
            "defect whose distortion the functional decides (a polaron) that "
            "is not a detail -- decide deliberately rather than inheriting. "
            "(IR, Raman and NMR shielding refuse it outright and say why; "
            "FEFF takes only the structure.)",
            stacklevel=3,
        )

    for reason, tags in NOT_PROPAGATED.items():
        present = [tag for tag in tags if tag in incar]
        if present:
            provenance["skipped"][", ".join(present)] = reason
    return settings, provenance


def _is_set(value) -> bool:
    """Whether an INCAR string tag names something: not absent, and not
    VASP's own way of writing "none" (``METAGGA = None``, ``--``)."""
    return value is not None and str(value).strip().upper() not in ("", "NONE", "--")


def _is_true(value) -> bool:
    """An INCAR logical as VASP reads it: ``True``, ``"T"``, ``".TRUE."``."""
    if isinstance(value, str):
        return value.strip().lstrip(".").upper().startswith("T")
    return bool(value)


def defect_incar_settings(
    context: DefectContext,
    settings: dict | None,
    explicit: Collection[str] = (),
) -> tuple[dict, dict]:
    """``(settings, record)``: what a VASP setup built from ``context``
    writes on top of ``settings``, and what was changed and why, for the
    provenance file.

    ``settings`` is already merged (technique < source calculation <
    caller). ``explicit`` names the tags the caller set themselves, which
    are never changed. ``LDAUPRINT`` is 0 wherever +U is on or the tag
    would otherwise be written -- see ``FORCED_INCAR_TAGS``. With no +U
    and no LDAUPRINT nothing is written, VASP's default being 0 already.
    """
    settings = dict(settings or {})
    explicit = {str(tag).upper() for tag in explicit}
    record: dict = {}

    value, reason = FORCED_INCAR_TAGS["LDAUPRINT"]
    if "LDAUPRINT" in explicit:
        record["LDAUPRINT"] = {
            "value": settings.get("LDAUPRINT"),
            "set_explicitly": True,
            "why": f"set explicitly, so the default of {value} was not applied",
        }
    elif "LDAUPRINT" in settings or _is_true(settings.get("LDAU", False)):
        replaced = settings.get("LDAUPRINT", context.source_incar.get("LDAUPRINT"))
        settings["LDAUPRINT"] = value
        record["LDAUPRINT"] = {"value": value, "why": reason}
        if replaced is not None and replaced != value:
            record["LDAUPRINT"]["replaced"] = replaced
    return settings, record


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
        source_composition=_composition_counts(_source_cell(entry)),
        source_kpoints=source_kpoints(entry),
        source_potcar=source_potcar(entry),
    )


def _source_cell(entry):
    """The cell the source calculation ran on: the entry's own supercell,
    whatever ``structure=`` substitutes for the calculation being set up."""
    cell = getattr(entry, "defect_supercell", None)
    if cell is None:
        sc_entry = getattr(entry, "sc_entry", None)
        cell = getattr(sc_entry, "structure", None)
    return cell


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
    obj = _loadfn_with_versions(path)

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


def for_calculation(
    entry,
    generate: Callable,
    *,
    technique: str | None = None,
    structure=None,
    allow_charged: bool = False,
    allow_magnetic: bool = False,
    allow_mixed_theory: bool = False,
    allow_potcar_mismatch: bool = False,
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

    ``inherit_incar=False`` stops the source calculation's tags being
    carried over; ``defect_incar_settings`` still applies (LDAUPRINT = 0
    under +U, unless set in the caller's own settings).

    On the VASP route the entry's source calculation also supplies what
    it can check or fill: a ``potcar_path`` of another variant or date
    than the source's is refused (``DefectContext.check_potcar``;
    ``allow_potcar_mismatch=True`` proceeds, warned), and for the
    techniques in ``KPOINTS_INHERITED_TECHNIQUES`` a missing ``kpoints``
    is the source's own mesh. ``ISPIN=1`` drops an inherited ``NUPDOWN``,
    and refuses an odd electron count (``check_spin_constraint``).
    """
    import inspect

    context = defect_context(entry, structure=structure)

    if technique is None:
        module = getattr(generate, "__module__", "") or ""
        technique = module.rsplit(".", 1)[-1]
    if technique == "nmr" and calc_type is None:
        calc_type = kwargs.get("calc_type")
    # Every waiver goes in with the check, so each refusal is answered only
    # by its own flag. Catching the refusal and then asking which single
    # flag "answers" it let allow_charged wave through a hybrid refusal on
    # a charged hybrid entry, and allow_charged + allow_magnetic skipped
    # the checks altogether.
    context.check_technique(
        technique, calc_type=calc_type, allow_charged=allow_charged,
        allow_magnetic=allow_magnetic, allow_mixed_theory=allow_mixed_theory,
    )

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

    # FEFF takes no INCAR, so what the source did about spin reaches it as
    # a fact to record, and to warn on, rather than as ISPIN and MAGMOM.
    if "source_magnetism" in parameters and kwargs.get("backend", "vasp") == "feff":
        supplied["source_magnetism"] = context.magnetism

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
    #
    # Only for the VASP route: FEFF and GPAW take no INCAR, and refuse one.
    #
    # NELECT is resolved here too, even with inherit_incar=False: it is the
    # charge state, not an inherited preference, and a charged cell set up
    # without it runs neutral.
    #
    # Not for PL's ground_/excited_incar_settings: the two branches are
    # usually two charge states, and only the caller knows which.
    core_hole = technique == "xas" or (
        technique == "xps" and kwargs.get("method") == "final_state"
    )
    if kwargs.get("backend", "vasp") == "vasp":
        context.check_potcar(kwargs.get("potcar_path"), allow_mismatch=allow_potcar_mismatch)
        if (technique in KPOINTS_INHERITED_TECHNIQUES and "kpoints" in parameters
                and kwargs.get("kpoints") is None and context.source_kpoints is not None):
            kwargs["kpoints"] = kpoints_object(context.source_kpoints)
        for name in parameters:
            if not name.endswith("incar_settings"):
                continue
            user = kwargs.get(name) or {}
            merged = dict(context.inherited_incar) if inherit_incar else {}
            if name in _SAME_CELL_INCAR_PARAMETERS:
                electrons, _ = context.resolve_electron_count(
                    potcar_path=kwargs.get("potcar_path"), user_settings=user
                )
                merged.update(electrons)
            merged.update(user)
            merged, _ = defect_incar_settings(context, merged, user)
            drop_nupdown_without_spin(merged, user)
            # A core-hole run changes the valence count itself; its NUPDOWN is
            # checked against ground NELECT +/- CLZ in backends/vasp.py.
            if not core_hole:
                check_spin_constraint(
                    merged.get("NELECT"), merged.get("NUPDOWN"), label=context.label, ispin=merged.get("ISPIN")
                )
            if merged:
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


# ---------------------------------------------------------------------------
# A defect's dark state, from doped's thermodynamics (transient absorption)
# ---------------------------------------------------------------------------

#: How far (eV) the TAS host's band gap may differ from doped's before
#: ``DarkDefectState.check_host_gap`` refuses to carry the Fermi level from
#: one to the other: about 2 kT at 300 K, beyond which a density at the far
#: band edge is off by e^2.
HOST_GAP_TOLERANCE_EV = 0.05


def _charge_label(charge: int) -> str:
    return "0" if charge == 0 else f"{charge:+d}"


@dataclass
class DarkDefectState:
    """One defect with the pump off, as ``doped``'s thermodynamics has it:
    what ``tas.defect_transient_absorption`` and ``srh.steady_state_trapping``
    take as the dark state. Made by :func:`dark_defect_state`.

    Energies are in eV above the VBM, on doped's energy scale.
    """

    defect: str
    fermi_level_eV: float
    temperature_K: float
    populations: dict[int, float]  # fraction in each charge state, degeneracy factors included
    transition_levels: dict[int, float]  # single-electron (q/q-1) levels, metastable ones included
    defect_concentration_cm3: float | None  # all charge states; None without chemical potentials
    band_gap_eV: float  # doped's
    electron_density_cm3: float | None = None  # doped's own, from its bulk DOS, when it solved E_F
    hole_density_cm3: float | None = None
    metadata: dict = field(default_factory=dict)

    def restricted_to(self, charges: Sequence[int], *, max_dropped: float = 1e-3) -> DarkDefectState:
        """The same state over ``charges`` only, renormalised: the charge
        states a capture chain links, say, or the ones with cross-sections.
        Refuses to drop more than ``max_dropped`` of the defects."""
        from dataclasses import replace
        from math import fsum

        charges = {int(q) for q in charges}
        absent = sorted(charges - set(self.populations), reverse=True)
        if absent:
            raise ValueError(
                f"doped has no {self.defect} entry in charge state(s) "
                + ", ".join(_charge_label(q) for q in absent)
                + "; its charge states are "
                + ", ".join(_charge_label(q) for q in sorted(self.populations, reverse=True))
            )
        dropped = {q: f for q, f in self.populations.items() if q not in charges}
        lost = fsum(dropped.values())
        if lost > max_dropped:
            raise ValueError(
                f"In the dark, {lost:.3g} of the {self.defect} defects sit in charge state(s) "
                + ", ".join(_charge_label(q) for q in sorted(dropped, reverse=True))
                + f", outside the ones kept, more than max_dropped={max_dropped:g}. Include "
                "those states (their capture coefficients and cross-sections), or raise "
                "max_dropped knowingly."
            )
        kept = {q: f for q, f in self.populations.items() if q in charges}
        total = fsum(kept.values())
        return replace(
            self,
            populations={q: f / total for q, f in kept.items()},
            metadata={**self.metadata, "dropped_fraction": lost,
                      "dropped_charge_states": {_charge_label(q): f for q, f in sorted(dropped.items())}},
        )

    def check_host_gap(self, host_band_gap_eV: float, *, tolerance: float = HOST_GAP_TOLERANCE_EV) -> float:
        """The TAS host's gap minus doped's, after refusing a host the Fermi
        level cannot be carried to. It moves between the two as "eV above
        the VBM", which means the same thing only on one functional's energy
        scale; defect TAS needs host and defects on one scale anyway (tas.py's
        module docstring, part 6). ``tolerance`` allows for a k-point mesh
        that misses an indirect band edge, not for two functionals."""
        mismatch = float(host_band_gap_eV) - self.band_gap_eV
        if abs(mismatch) > tolerance:
            raise ValueError(
                f"doped's band gap ({self.band_gap_eV:.3f} eV) and the TAS host's "
                f"({host_band_gap_eV:.3f} eV) differ by {mismatch:+.3f} eV, more than "
                f"{tolerance:g} eV. The Fermi level only carries over between calculations on "
                "one functional's energy scale: run the host's LOPTICS with doped's "
                "functional, or raise the tolerance if the difference is the k-point mesh."
            )
        if not 0.0 < self.fermi_level_eV < host_band_gap_eV:
            raise ValueError(
                f"The dark Fermi level, {self.fermi_level_eV:.3f} eV above the VBM, is not inside "
                f"the TAS host's gap (0 to {host_band_gap_eV:.3f} eV)"
            )
        return mismatch

    def summary(self) -> dict:
        """JSON-ready record, for a spectrum's metadata."""
        return {
            "defect": self.defect,
            "fermi_level_eV": self.fermi_level_eV,
            "temperature_K": self.temperature_K,
            "populations": {_charge_label(q): f for q, f in sorted(self.populations.items(), reverse=True)},
            "transition_levels_eV": {f"({_charge_label(q)}/{_charge_label(q - 1)})": e
                                     for q, e in sorted(self.transition_levels.items(), reverse=True)},
            "defect_concentration_cm-3": self.defect_concentration_cm3,
            "band_gap_eV": self.band_gap_eV,
            "electron_density_cm-3": self.electron_density_cm3,
            "hole_density_cm-3": self.hole_density_cm3,
            **self.metadata,
        }


#: The packages whose serialised objects doped's JSON holds, and the floor
#: each must meet (pyproject.toml). A JSON written by newer versions can
#: carry fields an older constructor rejects.
SERIALISATION_FLOORS = {"doped": "3.2.1", "pydefect": "0.10.1", "pymatgen": "2025.10.7"}


def _loadfn_with_versions(path):
    """``monty.serialization.loadfn(path)``, with a diagnosis when an
    object's constructor rejects a field: the file's own ``@version``
    stamps against the installed versions. Nothing is dropped or patched:
    the fix is the installed package, not the data."""
    import re
    from importlib.metadata import PackageNotFoundError, version

    from monty.serialization import loadfn

    try:
        return loadfn(str(path))
    except TypeError as exc:
        if "unexpected keyword argument" not in str(exc):
            raise
        text = Path(path).read_text(errors="replace")
        stamps = sorted(set(re.findall(r'"@module": "([A-Za-z_]+)[^"]*", "@class": "[^"]*", "@version": "([^"]+)"',
                                       text)))
        installed = {}
        for package in SERIALISATION_FLOORS:
            try:
                installed[package] = version(package)
            except PackageNotFoundError:
                installed[package] = "not installed"
        raise TypeError(
            f"{path} could not be deserialised: {exc}. The file was written by "
            + (", ".join(f"{m} {v}" for m, v in stamps) or "unrecorded versions")
            + "; installed: " + ", ".join(f"{k} {v}" for k, v in installed.items())
            + ". doped-spectra declares " + ", ".join(f"{k}>={v}" for k, v in SERIALISATION_FLOORS.items())
            + ": an older package's constructor does not know fields a newer one wrote (pydefect < 0.10 has "
            "no ExtendedFnvCorrection.defect_region). Upgrade the installed package; the data is not edited."
        ) from exc


def _load_thermodynamics(thermodynamics):
    """A ``DefectThermodynamics``, or one loaded from its JSON file."""
    if isinstance(thermodynamics, (str, Path)):
        loaded = _loadfn_with_versions(thermodynamics)
        if not hasattr(loaded, "get_equilibrium_fermi_level"):
            raise ValueError(
                f"{thermodynamics} holds a {type(loaded).__name__}, not a doped "
                "DefectThermodynamics (DefectThermodynamics.to_json writes one)"
            )
        return loaded
    return thermodynamics


def _charge_states(thermo, defect: str, fermi_level: float, temperature: float):
    """``(populations, levels, degeneracies)`` for ``defect`` at
    ``fermi_level``: each charge state's fraction, the single-electron
    levels between adjacent ones, and each state's degeneracy factor.

    Taken from the entries' formation energies and degeneracy factors in
    log space, with every configuration of a charge state summed, rather
    than from doped's concentrations. Those are floored per site (at
    1e-150 in doped 3.2.1), which would put a floor under a rare charge
    state's fraction too, and its tables round energies to 1 meV. doped's
    site-competition factor is left out: it only matters near saturation.
    """
    import numpy as np
    from scipy.constants import physical_constants

    kT = physical_constants["Boltzmann constant in eV/K"][0] * temperature
    log_weights: dict[int, float] = {}
    lowest: dict[int, float] = {}
    degeneracies: dict[int, float] = {}
    with warnings.catch_warnings():
        # Every charge state of one defect has the same atoms, so the
        # chemical potentials shift all their formation energies alike and
        # cancel from fractions and levels: doped's warning about leaving
        # them out does not apply.
        warnings.filterwarnings("ignore", message="No chemical potentials supplied")
        for entry in thermo.all_entries[defect]:
            charge = int(entry.charge_state)
            energy = float(entry.formation_energy(vbm=thermo.vbm, fermi_level=0.0))
            g = float(entry.defect.multiplicity) * float(np.prod(list((entry.degeneracy_factors or {}).values())))
            log_weights[charge] = float(np.logaddexp(log_weights.get(charge, -np.inf),
                                                     np.log(g) - (energy + charge * fermi_level) / kT))
            if energy < lowest.get(charge, np.inf):
                lowest[charge], degeneracies[charge] = energy, g
    charges = sorted(log_weights, reverse=True)
    logs = np.array([log_weights[q] for q in charges])
    weights = np.exp(logs - logs.max())
    weights /= weights.sum()
    levels = {q: lowest[q - 1] - lowest[q] for q in charges if q - 1 in lowest}
    return {q: float(w) for q, w in zip(charges, weights)}, levels, degeneracies


def anneal_with_fixed_totals(
    thermodynamics,
    fixed: dict,
    *,
    annealing_temperature: float,
    temperature: float = 300.0,
    limit: str | None = None,
    chempots: dict | None = None,
    el_refs: dict | None = None,
    bulk_dos=None,
) -> dict:
    """doped's anneal-then-quench with the totals of some defects fixed at
    both temperatures: a dopant at its measured concentration, say.

    ``fixed`` maps a defect's name (one of ``defect_names``, no charge) to
    its concentration in cm^-3, all charge states together. At
    ``annealing_temperature`` the Fermi level is solved by charge
    neutrality with those totals held and every other defect in
    equilibrium with the chemical potentials; every total is then frozen,
    and at ``temperature`` the charge states and the carriers
    re-equilibrate. That is
    ``DefectThermodynamics.get_fermi_level_and_concentrations`` with one
    change, the fixed totals, and with none fixed away from doped's own
    values it returns doped's result (``tests/test_doped_dark_state.py``).

    Everything comes from doped's public interface: the concentrations from
    ``get_equilibrium_concentrations``, a fixed defect's rescaled to its
    total as doped rescales a frozen one, and the carriers from
    ``doped.thermodynamics.get_doping``. doped's site competition is the
    one of the unscaled concentrations, so a fixed defect does not crowd
    the free ones off its site: an error of the order of its site fraction.

    Returns a JSON-ready record: the Fermi level (eV above the VBM), the
    carrier densities and the net charge left at each temperature, every
    defect's total and its concentration per charge state after the quench,
    and what was fixed.
    """
    _require_doped("anneal_with_fixed_totals")
    import doped
    import numpy as np
    from doped.thermodynamics import get_doping, get_e_h_concs, get_fermi_dos
    from scipy.optimize import brentq

    thermo = _load_thermodynamics(thermodynamics)
    names = list(thermo.defect_names)
    if not fixed:
        raise ValueError("no defect to fix: give {name: concentration in cm^-3}, or use dark_defect_state without")
    for name, concentration in fixed.items():
        if name not in names:
            raise ValueError(f"{name!r} is not a defect in this DefectThermodynamics; it has {', '.join(names)}")
        if not (np.isfinite(concentration) and concentration > 0):
            raise ValueError(f"{name} needs a positive concentration (cm^-3) to be fixed at, got {concentration!r}")
    fixed = {str(name): float(concentration) for name, concentration in fixed.items()}
    if annealing_temperature <= 0 or temperature <= 0:
        raise ValueError(f"the annealing temperature and the temperature must be positive (K), got "
                         f"{annealing_temperature} and {temperature}")
    if bulk_dos is None and thermo.bulk_dos is None:
        raise ValueError(
            "doped needs the bulk DOS to solve for the Fermi level, and this "
            "DefectThermodynamics carries none: give bulk_dos (a vasprun.xml)"
        )
    if chempots is None and thermo.chempots is None:
        raise ValueError(
            "doped needs chemical potentials for the concentrations of the defects left free, and this "
            "DefectThermodynamics carries none: give chempots (and limit)"
        )
    fermi_dos = thermo.bulk_dos if bulk_dos is None else bulk_dos
    if not hasattr(fermi_dos, "get_doping"):  # a vasprun.xml, or its path
        fermi_dos = get_fermi_dos(fermi_dos)
    vbm = float(thermo.vbm)

    def concentrations(fermi_level, at, totals):
        """(defects, charges, cm^-3) at ``fermi_level``, with the totals named rescaled to their values."""
        frame = thermo.get_equilibrium_concentrations(
            temperature=at, fermi_level=fermi_level, per_charge=True, skip_formatting=True,
            chempots=chempots, limit=limit, el_refs=el_refs).reset_index()
        defects = frame["Defect"].to_numpy().astype(str)
        charges = frame["Charge"].to_numpy(dtype=float)
        values = frame["Concentration (cm^-3)"].to_numpy(dtype=float).copy()
        for name, total in totals.items():
            rows = defects == name
            values[rows] *= total / values[rows].sum()
        return defects, charges, values

    def net_charge(fermi_level, at, totals):
        # nansum, as doped's own sum (pandas) skips them: far outside the gap, where the brackets start, every
        # charge state of a defect can underflow, and its rescaled concentrations are then 0/0.
        _, charges, values = concentrations(fermi_level, at, totals)
        return float(np.nansum(charges * values) + get_doping(fermi_dos=fermi_dos, fermi_level=fermi_level + vbm,
                                                              temperature=at))

    concentrations(0.5 * float(thermo.band_gap), annealing_temperature, fixed)  # doped's warnings, once
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # The brackets are doped's own for the two solves.
        hot = float(brentq(net_charge, -4.0, float(thermo.band_gap) + 4.0, args=(annealing_temperature, fixed)))
        defects, _, values = concentrations(hot, annealing_temperature, fixed)
        totals = {name: float(values[defects == name].sum()) for name in names}
        totals.update(fixed)
        cold = float(brentq(net_charge, -10.0, float(thermo.band_gap) + 10.0, args=(temperature, totals)))
        defects, charges, values = concentrations(cold, temperature, totals)
        residuals = (net_charge(hot, annealing_temperature, fixed), net_charge(cold, temperature, totals))
    if not (np.isfinite(values).all() and all(np.isfinite(total) for total in totals.values())):
        raise ValueError(
            f"the concentrations at the solved Fermi levels ({hot:.3f} eV at {annealing_temperature} K, "
            f"{cold:.3f} eV at {temperature} K) are not all finite, so neutrality was not solved with every defect"
        )
    electrons, holes = get_e_h_concs(fermi_dos, cold + vbm, temperature)
    per_charge: dict[str, dict[str, float]] = {name: {} for name in names}
    for name, charge, value in zip(defects, charges, values):
        label = _charge_label(int(round(charge)))
        per_charge[name][label] = per_charge[name].get(label, 0.0) + float(value)
    return {
        "fermi_level_eV": cold,
        "temperature_K": float(temperature),
        "annealing_fermi_level_eV": hot,
        "annealing_temperature_K": float(annealing_temperature),
        "electron_density_cm-3": float(electrons),
        "hole_density_cm-3": float(holes),
        "fixed_cm-3": fixed,
        "totals_cm-3": totals,
        "concentrations_cm-3": per_charge,
        "net_charge_cm-3": residuals[1],
        "annealing_net_charge_cm-3": residuals[0],
        "limit": limit,
        "doped_version": getattr(doped, "__version__", None),
    }


def dark_defect_state(
    thermodynamics,
    defect: str,
    *,
    temperature: float = 300.0,
    fermi_level: float | None = None,
    annealing_temperature: float | None = None,
    limit: str | None = None,
    chempots: dict | None = None,
    el_refs: dict | None = None,
    bulk_dos=None,
    fixed_concentrations: dict | None = None,
) -> DarkDefectState:
    """``defect``'s dark state from a ``doped`` ``DefectThermodynamics`` (or
    the path of its JSON): its Fermi level, its charge states' fractions and
    their single-electron levels, and its concentration. The module
    docstring's "The dark state of a defect" says how each is taken.

    Parameters
    ----------
    thermodynamics
        A ``DefectThermodynamics``, or its JSON file.
    defect
        One of its ``defect_names``, without a charge: ``"v_Cd"``.
    temperature
        Where the TAS is measured (K). The charge states are spread over at
        this temperature, and a quenched Fermi level is solved for it.
    fermi_level
        eV above the VBM. Default: doped solves for it, by charge neutrality
        with its bulk DOS. That is the equilibrium one at ``temperature``,
        or with ``annealing_temperature`` the quenched one: defect
        concentrations frozen in at the annealing temperature, their charge
        states and the carriers re-equilibrated at ``temperature``.
    annealing_temperature
        K. See ``fermi_level``; not with it.
    limit, chempots, el_refs
        Passed to doped: the chemical potential limit (``"CdTe-Te"``) or
        explicit chemical potentials. They set the defect's concentration,
        and doped needs them to solve for the Fermi level. Without them,
        and with a given ``fermi_level``, the concentration is ``None``.
    bulk_dos
        doped's ``bulk_dos`` (a vasprun.xml), if the thermodynamics does not
        carry one and the Fermi level is to be solved.
    fixed_concentrations
        ``{defect name: cm^-3}``: totals held at ``annealing_temperature``
        and after the quench, the Fermi level solved with them there
        (``anneal_with_fixed_totals``). Not with ``fermi_level``.
    """
    _require_doped("dark_defect_state")
    import doped

    thermo = _load_thermodynamics(thermodynamics)
    names = list(thermo.defect_names)
    if defect not in names:
        raise ValueError(f"{defect!r} is not a defect in this DefectThermodynamics; it has {', '.join(names)}")
    if temperature <= 0:
        raise ValueError(f"temperature must be positive (K), got {temperature}")
    if fermi_level is not None and annealing_temperature is not None:
        raise ValueError(
            "fermi_level fixes the Fermi level, and annealing_temperature asks doped to solve for "
            "the quenched one: give one or the other"
        )
    have_chempots = chempots is not None or thermo.chempots is not None
    doped_kwargs = {"chempots": chempots, "limit": limit, "el_refs": el_refs}
    electrons = holes = concentration = None
    fixed_record = {}
    if fixed_concentrations is not None:
        if fermi_level is not None:
            raise ValueError(
                "fixed_concentrations asks for the Fermi level those totals give, and fermi_level fixes it: "
                "give one or the other"
            )
        if annealing_temperature is None:
            raise ValueError(
                "fixed_concentrations are held through an anneal and a quench: give annealing_temperature "
                "(the measurement temperature itself, for totals in equilibrium with nothing frozen before)"
            )
        solved = anneal_with_fixed_totals(
            thermo, fixed_concentrations, annealing_temperature=annealing_temperature, temperature=temperature,
            bulk_dos=bulk_dos, **doped_kwargs)
        fermi_level, electrons, holes = (solved["fermi_level_eV"], solved["electron_density_cm-3"],
                                         solved["hole_density_cm-3"])
        concentration = solved["totals_cm-3"][defect]
        fermi_level_from = "quenched"
        fixed_record = {"fixed_concentrations_cm-3": solved["fixed_cm-3"],
                        "annealing_fermi_level_eV": solved["annealing_fermi_level_eV"]}
    elif fermi_level is None:
        if bulk_dos is None and thermo.bulk_dos is None:
            raise ValueError(
                "doped needs the bulk DOS to solve for the Fermi level, and this "
                "DefectThermodynamics carries none: give bulk_dos (a vasprun.xml), or fermi_level"
            )
        if not have_chempots:
            raise ValueError(
                "doped needs chemical potentials to solve for the Fermi level, and this "
                "DefectThermodynamics carries none: give chempots (and limit), or fermi_level"
            )
        if annealing_temperature is None:
            fermi_level, electrons, holes = thermo.get_equilibrium_fermi_level(
                bulk_dos=bulk_dos, temperature=temperature, return_concs=True, **doped_kwargs)
            fermi_level_from = "equilibrium"
        else:
            fermi_level, electrons, holes, frame = thermo.get_fermi_level_and_concentrations(
                bulk_dos=bulk_dos, annealing_temperature=annealing_temperature,
                quenched_temperature=temperature, per_charge=True, skip_formatting=True, **doped_kwargs)
            concentration = float(frame.loc[defect]["Concentration (cm^-3)"].sum())
            fermi_level_from = "quenched"
    else:
        fermi_level_from = "given"
    if concentration is None and have_chempots:
        frame = thermo.get_equilibrium_concentrations(
            temperature=temperature, fermi_level=fermi_level, per_charge=True, skip_formatting=True, **doped_kwargs)
        concentration = float(frame.loc[defect]["Concentration (cm^-3)"].sum())

    populations, levels, degeneracies = _charge_states(thermo, defect, float(fermi_level), temperature)
    return DarkDefectState(
        defect=defect,
        fermi_level_eV=float(fermi_level),
        temperature_K=float(temperature),
        populations=populations,
        transition_levels=levels,
        defect_concentration_cm3=concentration,
        band_gap_eV=float(thermo.band_gap),
        electron_density_cm3=None if electrons is None else float(electrons),
        hole_density_cm3=None if holes is None else float(holes),
        metadata={
            "source": "doped",
            "doped_version": getattr(doped, "__version__", None),
            "fermi_level_from": fermi_level_from,
            "annealing_temperature_K": annealing_temperature,
            "limit": limit,
            "degeneracy_factors": {_charge_label(q): g for q, g in sorted(degeneracies.items(), reverse=True)},
            **fixed_record,
        },
    )


# ---------------------------------------------------------------------------
# A transition between two charge states, for photoluminescence
# ---------------------------------------------------------------------------

#: Other configurations of a charge state within this of the one named
#: (eV, about 4 kT at room temperature) are listed in the record: which
#: one emits is then a question, and it is not answered silently.
CONFIGURATION_WINDOW_EV = 0.1


def charge_transition(thermodynamics, ground_name: str, excited_name: str) -> dict:
    """The thermodynamic transition level between two named entries of a
    doped ``DefectThermodynamics`` (or its JSON), as a zero-phonon line.

    ``ground_name`` is the defect after the emission, ``excited_name``
    before it; their charges must differ by one. The level is the
    difference of the two entries' formation energies at E_F = 0, which
    are doped's, with doped's charge corrections; nothing is recomputed.
    The band edge follows from the direction: one more electron in the
    ground state means an electron was captured from the conduction band;
    one fewer, a hole from the valence band
    (``photoluminescence.charge_transition_zpl``).

    The entries used are the ones named. Other configurations of either
    charge state within ``CONFIGURATION_WINDOW_EV`` of them are listed
    under ``competing_configurations``, and ``is_lowest`` says whether a
    named entry is the lowest of its charge state.
    """
    from .photoluminescence import charge_transition_zpl

    thermo = _load_thermodynamics(thermodynamics)
    if not hasattr(thermo, "all_entries") or not hasattr(thermo, "band_gap"):
        raise ValueError(
            "The transition level needs a doped DefectThermodynamics (formation energies, VBM and gap); "
            "this object is not one. Give the zero-phonon line explicitly instead (--e-zpl)."
        )
    found: dict[str, tuple] = {}
    for defect, entries in thermo.all_entries.items():
        for entry in entries:
            if entry.name in (ground_name, excited_name):
                found[entry.name] = (defect, entry)
    missing = [name for name in (ground_name, excited_name) if name not in found]
    if missing:
        raise ValueError(f"{', '.join(missing)} not in the DefectThermodynamics.")
    (defect_g, ground), (defect_e, excited) = found[ground_name], found[excited_name]
    if defect_g != defect_e:
        raise ValueError(f"{ground_name} and {excited_name} are entries of different defects ({defect_g}, {defect_e}).")
    q_ground, q_excited = int(ground.charge_state), int(excited.charge_state)
    if abs(q_ground - q_excited) != 1:
        raise ValueError(
            f"{ground_name} (charge {_charge_label(q_ground)}) and {excited_name} ({_charge_label(q_excited)}) differ by "
            f"{abs(q_ground - q_excited)} electrons. A band-edge transition moves one."
        )

    def formation(entry) -> float:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="No chemical potentials supplied")
            return float(entry.formation_energy(vbm=thermo.vbm, fermi_level=0.0))

    energies = {name: formation(entry) for name, (_, entry) in found.items()}
    higher, lower = (excited_name, ground_name) if q_excited > q_ground else (ground_name, excited_name)
    level = energies[lower] - energies[higher]  # eps(q/q-1) above the VBM
    band_edge = "CBM" if q_ground < q_excited else "VBM"
    gap = float(thermo.band_gap)
    try:
        zpl = charge_transition_zpl(level, gap, band_edge)
    except ValueError as exc:
        raise ValueError(f"{higher} / {lower}: {exc}") from exc

    competing, is_lowest = {}, {}
    for name, (defect, entry) in found.items():
        same = [(other.name, formation(other)) for other in thermo.all_entries[defect]
                if int(other.charge_state) == int(entry.charge_state) and other.name != name]
        is_lowest[name] = all(energy >= energies[name] - 1e-6 for _, energy in same)
        competing[name] = [{"name": other, "formation_energy_minus_named_eV": energy - energies[name]}
                           for other, energy in same if abs(energy - energies[name]) <= CONFIGURATION_WINDOW_EV]
    return {
        **zpl,
        "level_above_vbm_eV": level,
        "level": f"eps({_charge_label(int(found[higher][1].charge_state))}/"
                 f"{_charge_label(int(found[lower][1].charge_state))})",
        "band_gap_eV": gap,
        "ground_entry": ground_name,
        "excited_entry": excited_name,
        "ground_charge": q_ground,
        "excited_charge": q_excited,
        "charge_corrections_eV": {name: {key: float(value) for key, value in (entry.corrections or {}).items()}
                                  for name, (_, entry) in found.items()},
        "zpl_source": (
            f"doped: formation energies of {higher} and {lower} at E_F = 0 (charge corrections included), "
            f"level {level:.4f} eV above the VBM, gap {gap:.4f} eV, carrier at the {band_edge}"
        ),
        "is_lowest": is_lowest,
        "competing_configurations": competing,
        "configuration_window_eV": CONFIGURATION_WINDOW_EV,
    }
