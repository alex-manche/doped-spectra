"""Which NMR observable is physically meaningful for which system -- the
explicit replacement for ``nmr.py``'s previously *implicit* assumption
that every calculation it parses is a non-magnetic insulator.

The problem this module exists for
----------------------------------
VASP's ``LCHIMAG`` computes the **orbital** (GIPAW linear-response)
contribution to the chemical shielding, and nothing else. For a
paramagnet, the observed shift is dominated by the **Fermi contact**
interaction with unpaired electrons, which that response does not
contain at all. So a shielding calculation on a magnetic system is not
"less accurate" -- it is *the wrong quantity*, and it is missing the
dominant term.

Neither DFT code involved refuses to do it:

- ``LCHIMAG`` does not reject ``ISPIN=2``. The VASP wiki's LCHIMAG page
  does not mention spin polarisation at all, and the 6.4.3 changelog
  entry "Calculations of NMR shielding tensors was broken for ISPIN=2
  and LNONCOLLINEAR=.TRUE." confirms the spin-polarised path *runs* (it
  was fixed, not removed). The result is an OUTCAR that looks entirely
  normal and contains an orbital-only shielding.
- QE-GIPAW behaves the same way, checked directly in its source rather
  than inferred from its docs: ``gipaw_main.f90``'s ``job='nmr'`` branch
  calls ``suscept_crystal`` with **no** ``nspin`` test, while the
  ``g_tensor`` and ``hyperfine`` branches both carry an explicit
  ``if (nspin /= 2) call errore(...)``; ``compute_sigma_bare`` then sums
  the induced field over ``do ispin = 1, nspin``. Same trap, different
  code.

That is why this guard lives here and not in either DFT code, and why
the compatibility table below is keyed by ``(backend, observable,
system_class)`` from the start: the danger is a property of the physics,
not of one engine, so a future ``backend="qe-gipaw"`` must be a *data*
addition to ``_COMPATIBILITY``, not a new code path that could forget to
check.

What VASP does give a paramagnet
---------------------------------
- ``LEFG`` -- the electric field gradient, a ground-state charge-density
  property, so ``ISPIN=2`` is no obstacle (the LEFG wiki page documents
  no spin-polarisation restriction).
- ``LHYPERFINE`` -- the hyperfine tensor, i.e. the isotropic Fermi
  contact coupling A_iso plus its dipolar part, in MHz, with ZORA for
  the relativistic terms. Its wiki page is explicit that "Spin-polarized
  calculations [ISPIN] = 2 **must** be used". This is the quantity that
  dominates the paramagnetic shift.

Two orthogonal axes, one four-valued class
-------------------------------------------
``SystemClass`` is the required four-valued summary, but detection
happens on two independent axes (``SystemClassification.magnetic`` and
``.metallic``), because "unknown" means different things on each and the
right response differs:

- **Magnetism undetermined is dangerous** -- it is exactly the regime
  this module exists to catch -- so it maps to ``UNKNOWN`` and refuses
  ``SHIELDING``/``HYPERFINE``. In practice it means ``ISPIN=2`` with no
  per-site moment table (no ``LORBIT``), where the shielding cannot be
  trusted and there is no evidence either way. Two minutes of
  ``LORBIT=11`` beats an unverifiable sigma_iso.
- **Metallicity undetermined is not** -- a truncated OUTCAR with no
  eigenvalue/occupation block should not block a calculation that is
  otherwise perfectly well defined -- so it downgrades the result to
  ``validity="unverified"`` and warns, rather than raising.

The one-way detector
---------------------
**Total cell magnetisation is a one-way detector and is used as such.**
Non-zero proves the system is magnetic. Zero proves *nothing*: a
collinear antiferromagnet cancels exactly, and VASP prints an empty
magnetisation field for ``ISPIN=1`` runs (confirmed against
``tests/data/CdTe_bulk_LCHIMAG_OUTCAR``: the line reads "number of
electron 576.0000000 magnetization" with nothing after it). That line
is read by ``_outcar.read_final_density``, which keeps every component
VASP printed -- three of them for a non-collinear run, whose *magnitude*
is what the detector below uses. Only
**per-site moments** are ever accepted as evidence of *absence* of
magnetism, and ``ISPIN=1`` (with neither ``LNONCOLLINEAR`` nor
``LSORBIT``) is accepted as evidence that the calculation was
non-polarised *by construction* -- which is a statement about the
computed ground state, the only thing the orbital response can be
correct for.

Escape hatch
-------------
``force=True`` never silently succeeds: it warns, and returns
``VALIDITY_FORCED``, which callers must record (``NMRResult.validity``,
and from there into the ``Spectrum`` metadata and the spectrum file). A
forced result is refused outright by ``report.py``'s automated path,
where a figure could otherwise be mistaken later for a validated one.

Out of scope, deliberately: Knight shift (metals -- refused, not
approximated), J-coupling, zero-field splitting, g-tensor. See
``docs/nmr_validity.md``.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np

__all__ = [
    "NMRObservable",
    "SystemClass",
    "NMRValidityError",
    "SystemClassification",
    "DEFAULT_LOCAL_MOMENT_THRESHOLD_MU_B",
    "VALIDITY_VALIDATED",
    "VALIDITY_UNVERIFIED",
    "VALIDITY_FORCED",
    "SUPPORTED_BACKENDS",
    "classify_calculation",
    "check_observable",
    "compatibility_table",
    "worst_validity",
]


class NMRObservable(Enum):
    """What an NMR calculation actually computed."""

    SHIELDING = "shielding"  # LCHIMAG -- orbital response only
    EFG = "efg"  # LEFG -- ground-state charge density
    HYPERFINE = "hyperfine"  # LHYPERFINE -- A_iso (Fermi contact), A_dip


class SystemClass(Enum):
    """The electronic character of the calculated ground state, as far as
    the calculation's own output can establish it (see the module
    docstring's "Two orthogonal axes")."""

    DIAMAGNETIC_INSULATOR = "diamagnetic_insulator"
    MAGNETIC_INSULATOR = "magnetic_insulator"
    METALLIC = "metallic"
    UNKNOWN = "unknown"  # specifically: magnetism could not be established


class NMRValidityError(Exception):
    """An NMR observable was requested for a system where it is not the
    right physical quantity (not merely imprecise) -- see the message for
    which alternative applies. Bypass with ``force=True``, which marks
    the result ``VALIDITY_FORCED`` instead."""


# Validity tokens, propagated into NMRResult.validity, the Spectrum's
# metadata and the written spectrum file. Deliberately three plain
# strings rather than a fourth enum: they are serialised into YAML/JSON
# manifests and figures' metadata, read by humans, and compared in tests.
VALIDITY_VALIDATED = "validated"
VALIDITY_UNVERIFIED = "unverified"
VALIDITY_FORCED = "forced"

# Per-site magnetic moment (in Bohr magnetons) above which a site counts
# as carrying a real moment. Named, documented and overridable
# everywhere it is used rather than a magic constant: 0.1 muB is well
# below any real transition-metal moment (high-spin Fe(II) in NFPP's bulk
# PBE+U run projects 3.76 muB per Fe, tests/data/NFPP_bulk_LEFG_OUTCAR)
# and comfortably above the residual few-hundredths a converged
# non-magnetic ISPIN=2 calculation leaves behind, but the right value is
# system-dependent -- a weakly spin-polarised defect state is exactly the
# case where it should be lowered deliberately.
DEFAULT_LOCAL_MOMENT_THRESHOLD_MU_B = 0.1

# Occupation more than this away from both 0 and its maximum (2 for
# ISPIN=1, 1 for ISPIN=2) counts as fractional, i.e. a partially filled
# band at the Fermi level. Loose enough not to trip on the last digits
# of VASP's own printed occupations, tight enough that a real metal's
# smeared Fermi-level bands are caught.
_FRACTIONAL_OCCUPATION_TOL = 1e-3

SUPPORTED_BACKENDS = ("vasp",)


# Worst-first, so combining validities is a min() over this order: a
# result derived from a forced one is forced, however clean the other
# input was. Used wherever two NMRResults meet (nmr_shifts's referencing,
# nmr_stick_spectrum) -- the alternative, taking the *caller's* validity,
# is how a forced reference quietly launders itself into a clean-looking
# spectrum.
_VALIDITY_ORDER = (VALIDITY_FORCED, VALIDITY_UNVERIFIED, VALIDITY_VALIDATED)


def worst_validity(*validities: str) -> str:
    """The least trustworthy of ``validities`` (see ``_VALIDITY_ORDER``).

    An unrecognised token is treated as the worst of all rather than
    ignored: a validity this module does not know about is not evidence
    of anything.
    """
    if not validities:
        raise ValueError("worst_validity needs at least one validity token")
    unknown = [v for v in validities if v not in _VALIDITY_ORDER]
    if unknown:
        warnings.warn(
            f"Unrecognised validity token(s) {unknown} -- treating the "
            f"combination as {VALIDITY_FORCED!r} (i.e. unvalidated) rather "
            "than assuming they are safe.",
            stacklevel=2,
        )
        return VALIDITY_FORCED
    return min(validities, key=_VALIDITY_ORDER.index)


class _Verdict(Enum):
    ALLOW = "allow"
    REFUSE = "refuse"


@dataclass(frozen=True)
class _Rule:
    """One cell of the compatibility table: the verdict, plus the physics
    that justifies it and the alternative to point at. Both strings are
    part of the user-facing error message, so they are written as
    explanations, not labels."""

    verdict: _Verdict
    why: str
    alternative: str = ""


# The compatibility table, keyed by (backend, observable, system_class).
#
# Keyed by backend from the first commit even though only "vasp" exists:
# the module docstring's finding is that *neither* VASP nor QE-GIPAW
# refuses an orbital shielding on a spin-polarised ground state, so the
# guard cannot be delegated to whichever engine is plugged in later --
# adding one must be an entry here, where the refusal is enforced.
_COMPATIBILITY: dict[tuple[str, NMRObservable, SystemClass], _Rule] = {
    # -- SHIELDING (LCHIMAG): orbital response only -------------------
    ("vasp", NMRObservable.SHIELDING, SystemClass.DIAMAGNETIC_INSULATOR): _Rule(
        _Verdict.ALLOW,
        "a closed-shell insulator has no unpaired spin density, so the "
        "orbital (GIPAW) response is the whole shift",
    ),
    ("vasp", NMRObservable.SHIELDING, SystemClass.MAGNETIC_INSULATOR): _Rule(
        _Verdict.REFUSE,
        "LCHIMAG computes only the orbital response; for a paramagnet the "
        "shift is dominated by the Fermi contact interaction with the "
        "unpaired electrons, which that response does not contain",
        "use HYPERFINE (LHYPERFINE) + EFG (LEFG), then "
        "paramagnetic.contact_shift(...)",
    ),
    ("vasp", NMRObservable.SHIELDING, SystemClass.METALLIC): _Rule(
        _Verdict.REFUSE,
        "LCHIMAG 'only works for non-metallic systems, i.e., that have a "
        "finite bandgap' (VASP wiki, LCHIMAG), and the Knight shift from "
        "conduction electrons is not modelled anywhere in this package",
        "no supported route -- the Knight shift is explicitly out of scope "
        "(docs/nmr_validity.md)",
    ),
    ("vasp", NMRObservable.SHIELDING, SystemClass.UNKNOWN): _Rule(
        _Verdict.REFUSE,
        "whether this ground state carries unpaired spin could not be "
        "established from the calculation's own output, and that is the "
        "one thing the orbital response's validity hinges on",
        "re-run with LORBIT=11 so VASP prints the per-site moment table, "
        "or pass force=True to accept an unvalidated result",
    ),
    # -- EFG (LEFG): a ground-state charge-density property -----------
    # Allowed for every class, including metals: the EFG is a property of
    # the charge density at the nucleus, not a magnetic response, and the
    # LEFG wiki page documents no spin-polarisation restriction. This row
    # is what makes the paramagnetic (NFPP) case useful on its own.
    **{
        ("vasp", NMRObservable.EFG, system_class): _Rule(
            _Verdict.ALLOW,
            "the EFG is a ground-state charge-density property at the "
            "nucleus, independent of the spin polarisation of the state",
        )
        for system_class in SystemClass
    },
    # -- HYPERFINE (LHYPERFINE): A_iso, the Fermi contact term --------
    ("vasp", NMRObservable.HYPERFINE, SystemClass.MAGNETIC_INSULATOR): _Rule(
        _Verdict.ALLOW,
        "unpaired spin density is present, which is exactly what the "
        "Fermi contact coupling measures",
    ),
    ("vasp", NMRObservable.HYPERFINE, SystemClass.DIAMAGNETIC_INSULATOR): _Rule(
        _Verdict.REFUSE,
        "no local moment above the threshold was found, so A_iso is a "
        "coupling to a spin density that is zero -- and the dangerous "
        "reading is not the small number itself but the conclusion drawn "
        "from it: a magnetic calculation whose moments collapsed to a "
        "non-magnetic solution gives exactly this output, and a "
        "contact shift of ~0 computed from it looks like a real result",
        "check the SCF converged to the intended magnetic state (MAGMOM, "
        "NUPDOWN), lower local_moment_threshold_mu_b if the moment is "
        "genuinely small, or pass force=True",
    ),
    ("vasp", NMRObservable.HYPERFINE, SystemClass.METALLIC): _Rule(
        _Verdict.REFUSE,
        "the localised-moment Curie picture that turns A_iso into a shift "
        "does not apply to itinerant conduction-electron spin (that is a "
        "Knight shift), so the hyperfine coupling would be converted with "
        "the wrong model",
        "no supported route -- out of scope (docs/nmr_validity.md)",
    ),
    ("vasp", NMRObservable.HYPERFINE, SystemClass.UNKNOWN): _Rule(
        _Verdict.REFUSE,
        "the spin state S that a contact shift is computed from cannot be "
        "established without the per-site moments",
        "re-run with LORBIT=11 so VASP prints the per-site moment table, "
        "or pass force=True to accept an unvalidated result",
    ),
}


def compatibility_table(backend: str = "vasp") -> dict[tuple[NMRObservable, SystemClass], str]:
    """``{(observable, system_class): "allow"|"refuse"}`` for ``backend``
    -- the table as data, for ``docs/nmr_validity.md`` and for tests that
    assert on its shape rather than on one cell at a time."""
    _check_backend(backend)
    return {
        (observable, system_class): rule.verdict.value
        for (b, observable, system_class), rule in _COMPATIBILITY.items()
        if b == backend
    }


def _check_backend(backend: str) -> None:
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unknown NMR backend {backend!r}; supported: "
            f"{list(SUPPORTED_BACKENDS)}. A new backend needs its own rows "
            "in nmr_validity._COMPATIBILITY -- neither VASP nor QE-GIPAW "
            "refuses an orbital shielding on a spin-polarised ground "
            "state, so the guard cannot be inherited from the engine (see "
            "this module's docstring)."
        )


@dataclass(frozen=True)
class SystemClassification:
    """What the calculation's own output says about its ground state.

    ``magnetic``/``metallic`` are the two independent axes, each
    ``True``/``False``/``None`` (undetermined); ``system_class`` is the
    four-valued summary derived from them by ``_derive_class``.
    ``evidence`` records what was actually read, so a refusal can quote
    it and a later reader can tell *why* the class came out as it did.
    """

    system_class: SystemClass
    magnetic: bool | None
    metallic: bool | None
    local_moment_threshold_mu_b: float
    max_local_moment_mu_b: float | None = None
    magnetic_sites: tuple[tuple[int, str | None, float], ...] = ()
    ispin: int | None = None
    noncollinear: bool | None = None
    spin_orbit: bool | None = None
    vasp_version: str | None = None
    evidence: dict = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    @property
    def fully_determined(self) -> bool:
        """Both axes established. ``False`` downgrades an otherwise
        allowed observable to ``VALIDITY_UNVERIFIED``."""
        return self.magnetic is not None and self.metallic is not None

    def describe_moments(self) -> str:
        """The magnetic sites as they appear in a refusal message, e.g.
        ``"Fe: 4.2 muB on 3 sites"`` -- grouped by species where the
        structure was available, falling back to a bare site count."""
        if not self.magnetic_sites:
            return "no per-site moments available"
        by_species: dict[str | None, list[float]] = {}
        for _index, species, moment in self.magnetic_sites:
            by_species.setdefault(species, []).append(moment)
        parts = []
        for species, moments in by_species.items():
            label = species if species is not None else "site"
            biggest = max(moments, key=abs)
            parts.append(f"{label}: {biggest:.1f} muB on {len(moments)} site(s)")
        return ", ".join(parts)

    def as_metadata(self) -> dict:
        """JSON/YAML-safe dict for ``NMRResult.metadata`` and the written
        spectrum file -- so a paramagnetic spectrum can never later be
        mistaken for an orbital-shielding one."""
        return {
            "system_class": self.system_class.value,
            "magnetic": self.magnetic,
            "metallic": self.metallic,
            "local_moment_threshold_mu_b": self.local_moment_threshold_mu_b,
            "max_local_moment_mu_b": self.max_local_moment_mu_b,
            "magnetic_sites": [
                {"index": i, "species": s, "moment_mu_b": m} for i, s, m in self.magnetic_sites
            ],
            "ispin": self.ispin,
            "noncollinear": self.noncollinear,
            "spin_orbit": self.spin_orbit,
            "vasp_version": self.vasp_version,
            "evidence": self.evidence,
            "notes": list(self.notes),
        }


def _derive_class(magnetic: bool | None, metallic: bool | None) -> SystemClass:
    """The four-valued summary from the two axes.

    Order matters: ``METALLIC`` wins over ``MAGNETIC_INSULATOR`` when
    both are true, because a partially filled band at the Fermi level
    brings the Knight shift with it, which is out of scope here whatever
    the local moments do. ``magnetic is None`` is the only route to
    ``UNKNOWN`` -- an unknown *gap* leaves the class alone and shows up
    as ``fully_determined == False`` instead (see the module docstring).
    """
    if metallic:
        return SystemClass.METALLIC
    if magnetic:
        return SystemClass.MAGNETIC_INSULATOR
    if magnetic is False:
        return SystemClass.DIAMAGNETIC_INSULATOR
    return SystemClass.UNKNOWN


# ---------------------------------------------------------------------------
# Detection, off the calculation's own output
# ---------------------------------------------------------------------------


def classify_calculation(
    outcar_path: str | Path,
    structure=None,
    *,
    local_moment_threshold_mu_b: float = DEFAULT_LOCAL_MOMENT_THRESHOLD_MU_B,
    vasprun_path: str | Path | None = None,
) -> SystemClassification:
    """Classify the ground state a finished VASP calculation actually
    converged to, from its OUTCAR (plus ``vasprun.xml`` if given).

    Everything is read through pymatgen's own ``Outcar.read_pattern``/
    ``read_table_pattern`` on a non-eagerly constructed ``Outcar``
    (``_outcar.load_outcar_for_reading`` -- see that module for why
    ``Outcar(path)`` itself is unsafe here), not a new parser.

    Parameters
    ----------
    outcar_path
        The OUTCAR to classify. This is the primary source because it is
        the one file this package's own fixtures and every real run have:
        it carries a verbatim ``INCAR:`` echo at the top, VASP's own
        effective-parameter dump (``ISPIN``, ``LNONCOLLINEAR``,
        ``LSORBIT``, ``NUPDOWN``), the per-site ``magnetization (x)``
        table when ``LORBIT`` was set, and the eigenvalue/occupation
        table.
    structure
        Optional ``pymatgen`` ``Structure``, only to label moments with
        their species in messages (``"Fe: 4.2 muB on 3 sites"`` rather
        than ``"site: 4.2 muB on 3 sites"``).
    local_moment_threshold_mu_b
        Per-site |moment| above which a site counts as magnetic. See
        ``DEFAULT_LOCAL_MOMENT_THRESHOLD_MU_B``.
    vasprun_path
        Optional ``vasprun.xml``. Used *only* to settle the metallicity
        axis from ``Vasprun.eigenvalue_band_properties``' band gap, which
        is more direct than reading occupations; it never overrides the
        magnetism axis, which is decided by moments and ``ISPIN``.

    Returns
    -------
    SystemClassification
    """
    from ._outcar import load_outcar_for_reading, read_final_density

    outcar_path = Path(outcar_path)
    outcar = load_outcar_for_reading(outcar_path)

    notes: list[str] = []
    evidence: dict = {}

    scalars = _read_scalars(outcar)
    evidence.update(scalars)
    ispin = scalars.get("ispin")
    noncollinear = scalars.get("noncollinear")
    spin_orbit = scalars.get("spin_orbit")

    moments = _read_local_moments(outcar)
    magnetic_sites: tuple[tuple[int, str | None, float], ...] = ()
    max_moment: float | None = None
    if moments is not None:
        max_moment = float(np.max(np.abs(moments))) if len(moments) else 0.0
        magnetic_sites = tuple(
            (
                index,
                (structure[index].specie.symbol if structure is not None and index < len(structure) else None),
                float(moment),
            )
            for index, moment in enumerate(moments)
            if abs(moment) > local_moment_threshold_mu_b
        )
        evidence["n_sites_with_moments"] = len(moments)
        evidence["max_local_moment_mu_b"] = max_moment

    # The density summary, through the package's one reader of that line.
    # It keeps every magnetisation component VASP printed: one is a
    # collinear moment, three are a non-collinear vector, and the two are
    # not interchangeable below.
    components = read_final_density(outcar_path).magnetisation
    evidence["total_magnetisation_components_mu_b"] = (
        [float(value) for value in components] if components is not None else None
    )
    # <S_z> only means something along a quantisation axis, so only a
    # collinear run offers a number the contact-shift conversion can use
    # (nmr._resolve_s_z_cell). A non-collinear vector is recorded above
    # and deliberately not flattened into one here.
    evidence["total_magnetisation_mu_b"] = (
        float(components[0]) if components is not None and len(components) == 1 else None
    )
    # The detector wants a magnitude, and |m| is the right one either way.
    total_mag = (
        float(np.linalg.norm(np.asarray(components, dtype=float)))
        if components is not None else None
    )

    # -- the magnetism axis -------------------------------------------
    #
    # Ordered by strength of evidence, and deliberately never using a
    # *zero* total magnetisation as evidence of anything (module
    # docstring, "The one-way detector").
    magnetic: bool | None
    if magnetic_sites:
        magnetic = True
    elif total_mag is not None and abs(total_mag) > local_moment_threshold_mu_b:
        # One-way: non-zero total magnetisation is proof of magnetism even
        # with no per-site table to attribute it to.
        magnetic = True
        notes.append(
            f"total cell magnetisation {total_mag:.3f} muB is non-zero but "
            "no per-site moment table was found (LORBIT unset?) -- magnetic, "
            "but the moments could not be attributed to sites"
        )
    elif moments is not None:
        # A per-site table exists and nothing in it clears the threshold.
        magnetic = False
    elif ispin == 1 and not noncollinear and not spin_orbit:
        # Non-polarised by construction: there is no spin degree of
        # freedom in this ground state at all, so the orbital response is
        # the complete answer *for this state*. This is the CdTe case.
        magnetic = False
        notes.append(
            "ISPIN=1 with neither LNONCOLLINEAR nor LSORBIT: the "
            "calculation was non-polarised by construction, so there is no "
            "unpaired spin density in the state whose orbital response was "
            "computed"
        )
    else:
        magnetic = None
        notes.append(
            f"ISPIN={ispin} with no per-site magnetization table: magnetism "
            "undetermined (a zero or absent *total* magnetisation proves "
            "nothing -- a collinear antiferromagnet cancels exactly)"
        )

    # MAGMOM with ISPIN=1 is a contradictory statement of intent: the
    # moments were specified and then thrown away by a non-polarised run.
    if scalars.get("magmom_in_incar") and ispin == 1:
        message = (
            f"{outcar_path}: MAGMOM is set in the INCAR but ISPIN=1, so the "
            "requested moments were ignored and the calculation ran "
            "non-polarised -- if this system is meant to be magnetic, this "
            "is not the calculation you wanted"
        )
        notes.append(message)
        warnings.warn(message, stacklevel=2)

    # -- the metallicity axis -----------------------------------------
    metallic, metal_note = _detect_metallicity(outcar, ispin, vasprun_path)
    if metal_note:
        notes.append(metal_note)
    if metallic is None:
        notes.append(
            "band gap / occupations could not be established, so whether "
            "this is an insulator is unverified (this downgrades validity, "
            "it does not block an otherwise valid observable)"
        )

    return SystemClassification(
        system_class=_derive_class(magnetic, metallic),
        magnetic=magnetic,
        metallic=metallic,
        local_moment_threshold_mu_b=float(local_moment_threshold_mu_b),
        max_local_moment_mu_b=max_moment,
        magnetic_sites=magnetic_sites,
        ispin=ispin,
        noncollinear=noncollinear,
        spin_orbit=spin_orbit,
        vasp_version=scalars.get("vasp_version"),
        evidence=evidence,
        notes=tuple(notes),
    )


def _read_scalars(outcar) -> dict:
    """The scalar flags, via pymatgen's ``read_pattern``.

    ``MAGMOM`` is looked for in the verbatim ``INCAR:`` echo VASP writes
    at the top of every OUTCAR (not in its effective-parameter dump,
    which does not repeat it) -- that echo is the only place the user's
    own *intent* survives into the output file.
    """
    patterns = {
        "vasp_version": r"vasp\.(\S+)\s",
        "ispin": r"ISPIN\s*=\s*(\d+)",
        "noncollinear": r"LNONCOLLINEAR\s*=\s*([TF])",
        "spin_orbit": r"LSORBIT\s*=\s*([TF])",
        "nupdown": r"NUPDOWN\s*=\s*(\S+)",
        # The "number of electron ... magnetization ..." density summary
        # is deliberately NOT here: it is read by _outcar.read_final_
        # density, the one reader of that line in this package. A second
        # regex for it drifted from the first -- this one captured a
        # single \S+, which is the x component alone of a non-collinear
        # moment, so a cell magnetised along z read as unmagnetised.
        "magmom_in_incar": r"^\s+MAGMOM\s*=\s*(.+)$",
        "ldau": r"LDAU\s*=\s*([TF])",
    }
    outcar.read_pattern(patterns, postprocess=str)
    data = outcar.data

    def _first(key: str) -> str | None:
        matches = data.get(key) or []
        return matches[0][0].strip() if matches else None

    ispin = _first("ispin")
    return {
        # The first match: later "vasp.4.4" hits come from the citation
        # block in every OUTCAR's own header text, not the running binary.
        "vasp_version": _first("vasp_version"),
        "ispin": int(ispin) if ispin is not None else None,
        "noncollinear": _flag(_first("noncollinear")),
        "spin_orbit": _flag(_first("spin_orbit")),
        "nupdown": float(_first("nupdown")) if _first("nupdown") is not None else None,
        "magmom_in_incar": _first("magmom_in_incar") is not None,
        "ldau": _flag(_first("ldau")),
    }


def _flag(value: str | None) -> bool | None:
    if value is None:
        return None
    return value.upper().startswith("T")


# Both block readers below are hand-rolled line scanners rather than
# calls to pymatgen's read_table_pattern, and that is a deliberate
# retreat from an earlier design.
#
# WHY: read_table_pattern splices a row pattern into
# ``(?:\s+<row>)+`` and matches the whole table in one regex. With a row
# that itself contains ``\s``-quantifiers, that nests quantifiers over
# overlapping whitespace -- the textbook shape for catastrophic
# backtracking -- and ``finditer`` then runs it across the *whole* file,
# so every position that starts to look like a header is another chance
# to explode.
#
# It was reported doing exactly that: ``parse_nmr_calculation`` did not
# terminate on two real, trivial (one hydrogen atom, one k-point)
# OUTCARs from ``scripts/nmr_sz_convention``, with the stack in
# ``table_pattern.finditer``.
#
# **Not reproduced here, and that is stated rather than glossed.** Those
# two OUTCARs are not in this repository, and a hand-built file of the
# same shape does not trigger it (the old implementation ran in ~2 ms on
# 3-8 bands per spin). An early measurement suggesting otherwise turned
# out to be pymatgen's lazy import being paid by the first call, not
# backtracking. The likeliest remaining difference is everything a real
# OUTCAR has *after* the block -- hundreds of lines of further output for
# ``finditer`` to keep trying against -- but that is a hypothesis, not a
# measurement.
#
# The fix is therefore aimed at the class rather than the trigger: a line
# scanner cannot backtrack at all. It is O(number of lines), costs the
# same for every input, and needs neither the IndexError guard
# read_table_pattern required nor a tolerance for its quirks. Same
# reasoning and same conclusion as nmr.py's hand-rolled CSA block parser
# -- with the difference that there the motive was a wrong result, and
# here it is no result at all.
#
# TODO(the two hydrogen OUTCARs): commit them under tests/data/ and add
# the regression test that pins this -- see tests/test_nmr_validity.py's
# skipped test_degenerate_outcars_parse_promptly.
_OCCUPATION_HEADER = re.compile(r"band No\.\s+band energies\s+occupation")
_OCCUPATION_ROW = re.compile(r"^\s*\d+\s+([-+]?\d*\.\d+)\s+([-+]?\d*\.\d+)\s*$")

_MAGNETIZATION_HEADER = re.compile(r"^\s*magnetization \(x\)\s*$")
_MAGNETIZATION_ION_HEADER = re.compile(r"^\s*#\s*of\s+ion")
_MAGNETIZATION_ROW = re.compile(r"^\s*\d+((?:\s+[-+]?\d*\.\d+)+)\s*$")


def _read_local_moments(outcar) -> np.ndarray | None:
    """Per-site magnetic moments (muB) from the ``magnetization (x)``
    table, or ``None`` if VASP never printed one (``ISPIN=1``, or
    ``ISPIN=2`` without ``LORBIT``).

    The **last** such block, matching what VASP's own final printing
    means and what pymatgen's ``Outcar.magnetization`` takes: an ionic
    relaxation prints one per step, and only the converged one is the
    result.

    Takes the **last numeric column** of each row, which is VASP's own
    ``tot`` (the table is ``s p d tot``, or ``s p d f tot`` with f
    states), so the number of orbital columns is never assumed.
    """
    lines = _outcar_lines(outcar)
    moments: list[float] | None = None

    index = 0
    while index < len(lines):
        if not _MAGNETIZATION_HEADER.match(lines[index]):
            index += 1
            continue
        # Header, then (blank lines,) the "# of ion ..." column titles,
        # then a dashed rule, then the rows. Scan forward to the first
        # row rather than asserting the exact number of lines between,
        # which differs between VASP versions.
        cursor = index + 1
        seen_ion_header = False
        while cursor < len(lines) and not _MAGNETIZATION_ROW.match(lines[cursor]):
            if _MAGNETIZATION_ION_HEADER.match(lines[cursor]):
                seen_ion_header = True
            elif lines[cursor].strip() and not set(lines[cursor].strip()) <= {"-"}:
                break  # something else entirely: not this table after all
            cursor += 1
        if not seen_ion_header:
            index += 1
            continue

        block: list[float] = []
        while cursor < len(lines):
            match = _MAGNETIZATION_ROW.match(lines[cursor])
            if match is None:
                break
            block.append(float(match.group(1).split()[-1]))
            cursor += 1
        if block:
            moments = block  # keep the last block, not the first
        index = cursor

    return np.asarray(moments, dtype=float) if moments else None


def _outcar_lines(outcar) -> list[str]:
    """The OUTCAR's lines, read once per call.

    Goes through ``outcar.filename`` rather than any cached text because
    ``_outcar.load_outcar_for_reading`` deliberately skips
    ``Outcar.__init__`` (see that module), so ``_text`` is never set.
    """
    with open(outcar.filename, encoding="utf-8", errors="replace") as handle:
        return handle.read().splitlines()


def _detect_metallicity(
    outcar, ispin: int | None, vasprun_path: str | Path | None
) -> tuple[bool | None, str | None]:
    """``(metallic, note)``.

    ``vasprun.xml`` first when supplied -- pymatgen's
    ``eigenvalue_band_properties`` gives the gap directly. Otherwise fall
    back to the OUTCAR's own ``band No.  band energies     occupation``
    table and look for fractional occupations, which is the more robust
    of the two OUTCAR-only signals (a partially filled band at the Fermi
    level is what makes a metal; an apparent zero gap can also come from
    a single k-point sampling the wrong place in the zone).
    """
    if vasprun_path is not None:
        from pymatgen.io.vasp.outputs import Vasprun

        vasprun = Vasprun(str(vasprun_path), parse_eigen=True, parse_potcar_file=False)
        gap = float(vasprun.eigenvalue_band_properties[0])
        return gap <= 0.0, f"band gap {gap:.3f} eV from {Path(vasprun_path).name}"

    occupations = _read_occupations(outcar)
    if occupations is None:
        return None, None

    occ_max = 1.0 if ispin == 2 else 2.0
    fractional = occupations[
        (occupations > _FRACTIONAL_OCCUPATION_TOL)
        & (occupations < occ_max - _FRACTIONAL_OCCUPATION_TOL)
    ]
    if fractional.size:
        return True, (
            f"{fractional.size} fractionally occupied band(s) (occupation "
            f"between {_FRACTIONAL_OCCUPATION_TOL} and {occ_max}) in the "
            "OUTCAR's eigenvalue table -- partially filled at the Fermi "
            "level"
        )
    return False, "no fractionally occupied bands in the OUTCAR's eigenvalue table"


def _read_occupations(outcar) -> np.ndarray | None:
    """Every occupation in the OUTCAR's eigenvalue blocks, or ``None`` if
    there is no such block (a truncated file, or a run that never printed
    one).

    All blocks, not just the last: with ``ISPIN=2`` each spin channel
    prints its own, and a metal has to be detected from either.
    """
    lines = _outcar_lines(outcar)
    occupations: list[float] = []

    index = 0
    while index < len(lines):
        if _OCCUPATION_HEADER.search(lines[index]) is None:
            index += 1
            continue
        cursor = index + 1
        # VASP puts a blank line between the column titles and the first
        # row in some versions and not in others; skip blanks, then take
        # rows until something that is not one.
        while cursor < len(lines) and not lines[cursor].strip():
            cursor += 1
        while cursor < len(lines):
            match = _OCCUPATION_ROW.match(lines[cursor])
            if match is None:
                break
            occupations.append(float(match.group(2)))
            cursor += 1
        index = max(cursor, index + 1)

    return np.asarray(occupations, dtype=float) if occupations else None


# ---------------------------------------------------------------------------
# The check itself
# ---------------------------------------------------------------------------


def check_observable(
    observable: NMRObservable,
    classification: SystemClassification,
    *,
    backend: str = "vasp",
    force: bool = False,
    caller: str = "nmr",
) -> str:
    """Raise unless ``observable`` is the right quantity for
    ``classification``; return the validity token to record either way.

    Returns one of ``VALIDITY_VALIDATED`` (allowed, and both axes of the
    classification were established), ``VALIDITY_UNVERIFIED`` (allowed,
    but something -- usually the band gap -- could not be checked) or
    ``VALIDITY_FORCED`` (refused, and ``force=True`` overrode it, with a
    warning).

    Raises
    ------
    NMRValidityError
        With the physics and the alternative spelled out, when the
        combination is wrong and ``force`` is ``False``.
    """
    _check_backend(backend)
    rule = _COMPATIBILITY.get((backend, observable, classification.system_class))
    if rule is None:  # pragma: no cover -- the table is complete by construction
        raise NMRValidityError(
            f"No compatibility rule for backend={backend!r}, "
            f"observable={observable.value!r}, "
            f"system_class={classification.system_class.value!r} -- refusing "
            "rather than assuming this combination is safe."
        )

    if rule.verdict is _Verdict.ALLOW:
        if classification.fully_determined:
            return VALIDITY_VALIDATED
        warnings.warn(
            f"{caller}: {observable.value} is allowed for a "
            f"{classification.system_class.value} system, but the "
            "classification is incomplete "
            f"({'; '.join(classification.notes) or 'no detail recorded'}) -- "
            f"result marked validity={VALIDITY_UNVERIFIED!r}.",
            stacklevel=3,
        )
        return VALIDITY_UNVERIFIED

    message = _refusal_message(observable, classification, rule, backend)
    if not force:
        raise NMRValidityError(message)
    warnings.warn(
        f"force=True: {message}\n\nProceeding anyway. The result is marked "
        f"validity={VALIDITY_FORCED!r}, which is propagated into its "
        "metadata and written into any spectrum file produced from it, and "
        "is refused outright by report.analyse_defect. Do not report this "
        "as a computed NMR observable.",
        stacklevel=3,
    )
    return VALIDITY_FORCED


def _refusal_message(
    observable: NMRObservable,
    classification: SystemClassification,
    rule: _Rule,
    backend: str,
) -> str:
    """The user-facing refusal: what was detected, why it forbids this
    observable, and what to do instead -- in that order, because the
    first question on reading it is always "detected from what?"."""
    detected = f"system classified as {classification.system_class.value}"
    if classification.magnetic_sites:
        detected += f" ({classification.describe_moments()})"
    elif classification.notes:
        detected += f" ({classification.notes[0]})"

    lines = [
        f"{observable.value.upper()} unavailable for backend={backend!r}: {detected}.",
        f"Why: {rule.why}.",
    ]
    if rule.alternative:
        lines.append(f"Instead: {rule.alternative}.")
    lines.append("See docs/nmr_validity.md. Override with force=True (marked unvalidated).")
    return " ".join(lines)
