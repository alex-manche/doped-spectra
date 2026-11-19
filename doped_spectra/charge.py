"""Potential alignment between a defect supercell and its bulk reference.

What this is for
----------------
Every VASP calculation fixes its own electrostatic zero. Two supercells
therefore put their eigenvalues on two different energy scales, and any
quantity built by subtracting one calculation's one-electron energy from
another's -- an XAS edge position, a cross-supercell core-level shift --
carries that offset on top of the physics. The constant that puts them
back on a common scale is the *potential alignment*.

The decomposition, and why it decides everything else here
----------------------------------------------------------
The FNV/Kumagai schemes both posit, far from the defect::

    V_def(r) - V_bulk(r) = V_model(r) + V_short(r) + C ,   V_short -> 0

and then read ``C`` off as a far-field average. That is literally what
the two implementations execute -- ``pymatgen.analysis.defects.
corrections.freysoldt`` computes ``short = defavg - pureavg - v_R``
followed by ``C = mean(short)`` in a window far from the defect, and
``pydefect``'s eFNV computes ``diff_pot = potential - pc_potential``
averaged over sites beyond a radius.

``C`` is the alignment constant: the shift of the charged cell's energy
zero relative to the bulk one. It is *not* the finite-size energy
correction, which is ``E_Madelung + q*C`` and is a correction to a total
energy, meant to repair a formation energy. A spectrum never wants
``q*C``; it wants ``C``, in eV, subtracted from one-electron energies.

So ``DefectEntry.corrections`` -- a flat dict of scalar *energies* that
sums Madelung and alignment into one number -- is never read by this
module. Only ``corrections_metadata``, which keeps the two apart.

One quantity, two disjoint domains of validity
----------------------------------------------
Taking the naive far-field average of ``V_def - V_bulk`` straight out of
two OUTCARs gives ``C + <V_model>_far``, not ``C``. That contamination is
not a sign or unit convention to be fixed up: it is the image-charge term,
it is not small, and it depends on the size and shape of the supercell.
At ``q = 0`` it vanishes identically -- ``V_model == 0``, which is also why
``pydefect`` sets ``pc_potential = 0`` for a neutral defect -- and the two
expressions coincide.

That fixes the method as a *consequence of the charge*, not a user choice:

* ``q == 0``  -> the far-field OUTCAR route. Exact (no model term to
  subtract), and the only one available, since ``doped`` skips finite-size
  corrections for neutral defects altogether.
* ``q != 0``  -> ``corrections_metadata`` (eFNV/Kumagai or FNV), or a value
  the caller supplies. The OUTCAR route **refuses**: reproducing ``C``
  from raw potentials would mean re-implementing an Ewald sum, which this
  package does not do.

Sign conventions, which differ between the two libraries
--------------------------------------------------------
``doped`` negates VASP's core potentials when it builds its own site
potentials (``doped.utils.parsing.get_core_potentials_from_outcar``,
``return -1 * np.array(core_pots_list[-1])`` at parsing.py:221), while
``pymatgen``'s FNV works on un-negated LOCPOT planar averages. The two *energy* terms agree
(``-average_potential_diff * q`` for eFNV against ``+mean_alignment * q``
for FNV) precisely because the two ``C``-like quantities have opposite
signs. Everything this module returns is put in VASP's own un-negated
convention, the one ``xas.core_level_shift_from_outcar`` already reads
and ``xps.core_level_shifts``' ``alignment_shift`` already expects.

Two diagnostics on the result
-----------------------------
``C`` is recorded with **two** error bars, both in potential space:
``alignment_spread_sem_eV`` (standard error of the mean) and
``alignment_spread_sd_eV`` (scatter of the individual estimates). They
differ by roughly ``sqrt(n)``, and a reader needs both -- the standard
error assumes independent samples, and far-field sites are not
independent, because the residual varies systematically with distance
from the defect. So the standard error is optimistic, the standard
deviation pessimistic, and the truth sits between: on this repo's charged
pair, between 3.0 and 17.1 meV on a ``C`` of 14.8 meV.

``doped`` records one estimate per scheme but **not the same statistic**
-- a standard deviation for FNV, a standard error for eFNV -- so each
branch derives the other from what the metadata already carries (the
window size ``nobs``, or the sites themselves); see
``_spreads_from_correction_metadata``. The far-field OUTCAR route
computes both itself.

The warning runs on the standard error, the optimistic of the two, so
tripping it is a strong signal rather than a marginal one. FNV
additionally exposes ``alignment_axis_range_eV``, the peak-to-peak of its
three per-axis estimates, which is sharper still but has no eFNV
counterpart, so it is recorded and not warned on.

The spread is the better of the two checks because it needs no constant
to be believed: ``C`` is a constant offset by construction, so estimates
of it from different directions or different sites must agree, and a
scatter comparable to ``C`` itself says the far field is not flat
whatever the magnitude. The magnitude check that remains has an **upper**
bound only -- a small ``C`` means the correction scheme worked, and the
one real charged fixture here sits at 27 meV.

Neither sees a far field with no plateau at all. On eFNV the far-field
sites can agree closely with one another while sitting on a slope that
runs through the whole cell, so ``C`` is also recomputed with doped's
defect region 1.5 Angstrom smaller (``alignment_plateau_shift_eV``), and
a move large against both 0.1 eV of correction and ``C``'s standard error
warns. The sites that brings in need their point-charge potential, which
pydefect does not store; it comes from pydefect's own Ewald sum, checked
against the far-field values it did store (``_efnv_plateau_shift``).

Scope
-----
Bookkeeping, like ``geometry.py``: this module knows about charges,
potentials and where to read them, and nothing about any technique. It
imports neither ``xas`` nor ``xps``; they import it.
"""

from __future__ import annotations

import logging
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from pymatgen.core import Structure

from .geometry import sites_within

__all__ = [
    "Alignment",
    "charge_from_outcar",
    "far_field_site_indices",
    "wigner_seitz_radius",
    "potential_alignment_from_outcars",
    "potential_alignment_from_entry",
    "manual_alignment",
]

# A far-field average over a handful of atoms is dominated by whichever
# ones they happen to be. Not calibrated against anything measured -- a
# floor chosen for sanity, like ir._BORN_SUM_WARN_E, and worth revisiting
# against a real charged-defect supercell.
_MIN_FAR_FIELD_SITES = 8

# Upper bounds on |C| only. There is deliberately no lower one: C is what
# is *left* after the model potential is subtracted, so a small value is
# the healthy case -- the better the correction scheme works, the smaller
# it gets. An earlier guess of "0.05-0.5 eV for a charged cell" was simply
# wrong in its lower half.
#
# Measured calibration point: the real v_Cd(-2) in CdTe
# (tests/data/CdTe_vCd-2_fnv_parsed.json, FNV, dielectric 9.13) gives
# C = -27.07 meV. So 27 meV is a *healthy* charged-cell value, not a
# suspicious one. The upper bounds stay judgement calls -- nothing here
# measures how large C can legitimately get -- but they are now at least
# anchored below by a real number.
_ALIGNMENT_MAX_NEUTRAL_EV = 0.5
_ALIGNMENT_MAX_CHARGED_EV = 3.0
# Not a lower plausibility bound: a floor to catch an exact zero, which
# means a field that was never computed rather than an alignment that
# happens to be small. 0.1 meV is far below any real value.
_ALIGNMENT_NEAR_ZERO_EV = 1e-4

# The real diagnostic, and the one that needs no constant to be believed:
# how much the independent estimates of C disagree among themselves. Warn
# when that spread becomes comparable to C -- a C whose own estimates
# scatter is suspect at any magnitude.
#
# The check runs on the *standard error*, and that choice is what makes
# one threshold defensible across branches. The standard deviations are
# NOT comparable between them: FNV disperses over ~15 planar averages,
# each already smoothed over thousands of grid points, while eFNV
# disperses over individual site potentials, which keep the atomic-scale
# fluctuation the planar average has absorbed. That is why 5.6 meV and
# 17.1 meV on the two real fixtures say nothing about which cell is
# better -- different populations, not different quality. The standard
# error is an uncertainty *on C* in both cases, so it is the one number
# that means the same thing on either branch.
#
# 0.5 is a judgement call, not a calibration: the two real entries sit at
# 5.4% (FNV) and 20.2% (eFNV) on this statistic. The absolute floor keeps
# a tiny-but-consistent C (two nearly identical cells) from tripping the
# ratio on noise.
_ALIGNMENT_SPREAD_FRACTION = 0.5
_ALIGNMENT_SPREAD_FLOOR_EV = 1e-3

# eFNV only: does C depend on where the far field starts? It must not -- C
# is a constant by construction -- so the check shrinks doped's defect
# region and averages again. The spread check above cannot see this: on
# Y2Ti2O5S2's S_i(+6) (tests/data/Y2Ti2O5S2_efnv) the 11 far-field sites
# agree to a standard error of 11% of C, while the correction moves 2.8 eV
# between a 5 Angstrom region and doped's 11.42.
#
# The rule fires when 1.5 Angstrom less of defect region moves the
# correction (q * C) by more than 0.1 eV *and* by more than three of C's
# standard errors. Measured on doped 3.2.1's recomputes of all 61 charged
# Y2Ti2O5S2 entries (BlueBEAR job 62029364): it fires on 11 of the 18 S
# interstitials at q = +4..+6 and on none of the 30 other S interstitial
# states or the 13 vacancies; the CdTe v_Cd(-2) pair moves 0.011 eV. The
# margin on the case that motivated it is thin -- S_i(+6) moves 1.07 eV,
# 3.09 standard errors, because doped's standard error grows with the very
# scatter that signals no plateau.
_PLATEAU_SHRINK_ANG = 1.5
_PLATEAU_MOVE_EV = 0.1
_PLATEAU_MOVE_SEMS = 3.0
# The inner sites' point-charge potential is pydefect's Ewald sum, called
# exactly as its make_efnv_correction calls it. Before it is trusted, the
# stored far-field values are recomputed at this many sites and must come
# back within this tolerance: a different structure, dielectric or charge
# from the one doped used would fail here, and the check then does not run.
# The real records reproduce to 4e-7 V from their CONTCARs.
_PLATEAU_RECHECK_SITES = 3
_PLATEAU_RECHECK_TOL_V = 1e-4
# Site distances are recomputed from the entry's own structure and must
# match pydefect's, site by site, or the pairing of sites is not trusted.
_PLATEAU_DISTANCE_TOL_ANG = 1e-3
# e * 1e10 / epsilon_0: pydefect's conversion of its Ewald sum to volts for
# a unit charge in Angstrom (make_efnv_correction's unit_conversion).
_PYDEFECT_UNIT_CONVERSION = 180.95128169876497

# NELECT is a float in the OUTCAR; the neutral count is a sum of integer
# ZVALs times integer counts. Anything further from an integer than this
# means one of the two was not read correctly.
_CHARGE_INTEGER_TOL = 0.05

# The header ends where the first ionic/electronic step begins, and all
# three fields are written before it (checked against every OUTCAR fixture
# here: the first "Iteration" banner lands at line 873 against a NELECT at
# 504, 1781 against 1127, and so on). A structural stop rather than a line
# budget -- NFPP's header alone is 1127 lines, so any round number is
# either too small for some real file or large enough to be arbitrary.
_FIRST_IONIC_STEP = "Iteration"
# Backstop only, for a truncated file that never reaches a first step:
# far above any real header, so it never decides anything on a good file.
_HEADER_SCAN_LIMIT = 100_000

# VASP writes each of the three fields in a fixed shape, and each pattern
# is anchored to that shape rather than to a substring. The reason is a
# real bug, not tidiness: doped/ShakeNBreak name a charged defect's POSCAR
# "..._KV=-dNELECT=-2", so "NELECT" in line matched the *title* of exactly
# the files this function exists for, read the charge state as the
# electron count, and returned 564 - (-2) = 566 in place of -2. Every
# OUTCAR that had been validated against was neutral, so none carried the
# string.
#
# NELECT must start a field (not be the tail of "dNELECT"), and its line
# must carry VASP's own trailing description -- two independent guards,
# either of which alone rejects the POSCAR title. Both now live in the
# one place that describes this line, so the two readers of it cannot
# drift apart: this one scans the header only and wants the first match,
# _outcar.read_final_density scans the whole file and wants the last, but
# they agree on what they are looking for.
from ._outcar import NELECT_HEADER_RE as _NELECT_RE
# The per-species POTCAR blocks also carry ZVAL ("POMASS = 112.411; ZVAL
# = 12.000  mass and valenz"); only the summary line is wanted. Requiring
# the whole line to be "ZVAL = <numbers>" excludes those by construction
# rather than by the accident of where the name sits.
_ZVAL_SUMMARY_RE = re.compile(r"\s*ZVAL\s*=((?:\s+[-+]?\d+(?:\.\d*)?)+)\s*\Z")
_IONS_PER_TYPE_RE = re.compile(r"\s*ions per type\s*=((?:\s+\d+)+)\s*\Z")

_KNOWN_CORRECTION_KEYS = {
    "kumagai_charge_correction": "kumagai_efnv",
    "freysoldt_charge_correction": "freysoldt_fnv",
    # pymatgen's own DefectEntry.get_freysoldt_correction writes the bare
    # name (thermo.py), doped's writes the longer one (core.py). An entry
    # can carry either depending on which code path corrected it.
    "freysoldt": "freysoldt_fnv",
}


@dataclass(frozen=True)
class Alignment:
    """One potential-alignment constant and where it came from.

    ``delta_v_eV`` is ``C`` in VASP's un-negated convention, in eV: the
    number to *add* to the defect cell's one-electron energies to put them
    on the bulk cell's scale. Named ``_eV`` rather than ``_V`` because the
    whole existing chain (``xas.core_level_shift_from_outcar``,
    ``xps.core_level_shifts``' ``alignment_shift``, ``Spectrum.shifted``)
    is in eV and a second unit for the same number would be a trap; ``C``
    in volts and ``e*C`` in eV are numerically the same value.
    """

    delta_v_eV: float
    method: str  # "outcar_far_field" | "kumagai_efnv" | "freysoldt_fnv" | "manual"
    source: str
    charge: int | None = None
    radius_ang: float | None = None
    n_sites: int | None = None
    # Two error bars on C, both in eV and both in the same (potential,
    # not energy) space as delta_v_eV. They differ by roughly sqrt(n) and
    # a reader needs both: see _spread_from_doped_error for why neither
    # alone is the answer.
    spread_sem_eV: float | None = None   # standard error of the mean
    spread_sd_eV: float | None = None    # scatter of the individual estimates
    # What population spread_sd_eV disperses over. Recorded because the
    # standard deviations are NOT comparable between schemes -- planar
    # averages against individual site potentials -- and giving them one
    # name and one unit makes that easier to miss, not harder.
    spread_basis: str | None = None
    # FNV only: the peak-to-peak of the three per-axis estimates. A
    # sharper "do independent directions agree" signal than spread_eV
    # (1.4e-6 eV against 5.6e-3 on the real fixture) but with no eFNV
    # counterpart, so it is recorded and never warned on.
    axis_range_eV: float | None = None
    # eFNV only: how far C moves when doped's defect region shrinks by
    # _PLATEAU_SHRINK_ANG, in the same space as delta_v_eV. None when the
    # entry does not carry what the check needs (see _efnv_plateau_shift).
    plateau_shift_eV: float | None = None

    def as_metadata(self) -> dict:
        """The ``Spectrum.metadata`` keys this alignment contributes.

        ``aligned`` is the existing tombstone ``xas.require_aligned``
        reads; the rest are new and all carry their unit in the name.
        """
        return {
            "aligned": True,
            "alignment_shift_eV": self.delta_v_eV,
            "alignment_method": self.method,
            "alignment_source": self.source,
            "alignment_charge": self.charge,
            "alignment_radius_ang": self.radius_ang,
            "alignment_n_sites": self.n_sites,
            "alignment_spread_sem_eV": self.spread_sem_eV,
            "alignment_spread_sd_eV": self.spread_sd_eV,
            "alignment_spread_basis": self.spread_basis,
            "alignment_axis_range_eV": self.axis_range_eV,
            "alignment_plateau_shift_eV": self.plateau_shift_eV,
        }


def manual_alignment(delta_v_eV: float, source: str = "given by the caller") -> Alignment:
    """An alignment the caller worked out elsewhere.

    The documented escape hatch for a charged cell with no
    ``corrections_metadata``: this package will not invent ``C``, but it
    will apply and record one.
    """
    return Alignment(
        delta_v_eV=float(delta_v_eV), method="manual", source=source
    )


# ---------------------------------------------------------------------------
# Charge, deduced rather than declared
# ---------------------------------------------------------------------------


def _scan_outcar_header(outcar_path: Path) -> tuple[float | None, list[int] | None, list[float] | None]:
    """``(NELECT, ions per type, ZVAL per type)`` from an OUTCAR header.

    A line scan rather than ``Outcar.__init__``: ``_outcar.
    load_outcar_for_reading`` deliberately skips that eager parse (see its
    module docstring), and ``read_pseudo_zval`` alone is not enough -- it
    returns ``{symbol: zval}`` with no per-species *counts*, so it cannot
    be turned into an electron total. ``ions per type`` and the summary
    ``ZVAL`` line are both in POTCAR order, so they line up positionally
    without relying on dict ordering.

    Stops at the first ionic step (see ``_FIRST_IONIC_STEP``), and matches
    each field against VASP's own line shape rather than against a
    substring (see ``_NELECT_RE`` for the bug that forced this).

    A field that is present but carries no values -- a line truncated by
    whatever pruned the file -- comes back ``None``, exactly like an
    absent one. An empty list would otherwise pass every ``is None``
    check downstream, make ``sum()`` over the pairing zero, and turn the
    charge into ``-NELECT``: a plausible-looking integer that is simply
    wrong. Real case: an archived ``vac_1_Cd_-2/vasp_ncl/OUTCAR`` stripped
    of its POTCAR header gave -566 instead of -2.
    """
    nelect: float | None = None
    ions: list[int] | None = None
    zval: list[float] | None = None
    with open(outcar_path, errors="replace") as handle:
        for i, raw in enumerate(handle):
            if i >= _HEADER_SCAN_LIMIT or _FIRST_IONIC_STEP in raw:
                break
            line = raw.rstrip("\n")
            if nelect is None and (match := _NELECT_RE.search(line)):
                nelect = float(match.group(1))
            elif ions is None and (match := _IONS_PER_TYPE_RE.fullmatch(line)):
                ions = [int(x) for x in match.group(1).split()] or None
            elif zval is None and (match := _ZVAL_SUMMARY_RE.fullmatch(line)):
                zval = [float(x) for x in match.group(1).split()] or None
            if nelect is not None and ions is not None and zval is not None:
                break
    return nelect, ions, zval


def charge_from_outcar(outcar_path: str | Path) -> int:
    """Net charge of the cell in ``outcar_path``, as ``doped`` states it:
    ``+q`` for a cell missing electrons, ``-q`` for one that gained them
    (so ``v_Cd_-2``, with two extra electrons, gives ``-2``).

    Computed as ``sum(ions per type * ZVAL) - NELECT``, both read out of
    the OUTCAR header. This is a *selection* input, not merely a guard:
    the charge decides which alignment route is valid at all (see the
    module docstring), so a failure to determine it raises rather than
    defaulting to zero -- assuming neutral would silently pick the
    far-field OUTCAR route on a charged cell, which is exactly the error
    the split exists to prevent.
    """
    outcar_path = Path(outcar_path)
    if not outcar_path.exists():
        raise FileNotFoundError(outcar_path)

    nelect, ions, zval = _scan_outcar_header(outcar_path)
    fields = {
        "NELECT (the electron count)": nelect,
        "'ions per type' (the atom count per species)": ions,
        "the summary 'ZVAL' line (valence electrons per species)": zval,
    }
    missing = [name for name, value in fields.items() if value is None]
    if missing:
        raise ValueError(
            f"Cannot determine the net charge of {outcar_path}: "
            f"{'; '.join(missing)} -- absent, or present but carrying no "
            "values, in the header (everything before the first ionic "
            "step). That "
            "usually means the file is truncated, or was pruned for "
            "archiving: 'ZVAL' and the per-species masses live in the "
            "POTCAR header block, which is the first thing stripped to "
            "shrink an OUTCAR, while NELECT and 'ions per type' are "
            "written elsewhere and survive. The charge selects which "
            "potential-alignment route is valid, so it is not guessed at "
            "-- treating the missing piece as zero would make this return "
            "-NELECT, a plausible integer that is simply wrong. Pass "
            "charge= explicitly, or point at an unpruned OUTCAR for this "
            "calculation."
        )
    if len(ions) != len(zval):
        raise ValueError(
            f"Cannot determine the net charge of {outcar_path}: it lists "
            f"{len(ions)} ion type(s) ('ions per type' = {ions}) but "
            f"{len(zval)} ZVAL value(s) ({zval}). The two are written in "
            "POTCAR order and must line up. Pass charge= explicitly."
        )

    neutral = float(sum(count * z for count, z in zip(ions, zval)))
    charge = neutral - nelect
    if abs(charge - round(charge)) > _CHARGE_INTEGER_TOL:
        raise ValueError(
            f"Cannot determine the net charge of {outcar_path}: "
            f"sum(ions*ZVAL) = {neutral:g} and NELECT = {nelect:g} differ "
            f"by {charge:+g}, which is not an integer to within "
            f"{_CHARGE_INTEGER_TOL:g}. A supercell charge is an integer "
            "number of electrons, so one of the two was misread. Pass "
            "charge= explicitly."
        )
    return int(round(charge))


# ---------------------------------------------------------------------------
# The far field
# ---------------------------------------------------------------------------


def wigner_seitz_radius(structure: Structure) -> float:
    """Radius (Angstrom) of the largest sphere inscribed in the cell --
    the default far-field cutoff, matching ``pydefect``'s own default for
    ``defect_region_radius`` (``doped.corrections.doped_make_efnv_
    correction`` falls back to ``get_wigner_seitz_radius(lattice)``).

    Computed here rather than imported from ``pydefect`` so that the
    ``q = 0`` route stays usable without ``doped`` installed: half the
    smallest interplanar spacing, ``d_i = 1/|b_i|`` with ``b`` the
    reciprocal vectors without the ``2*pi``.
    """
    reciprocal = np.linalg.inv(np.asarray(structure.lattice.matrix, dtype=float)).T
    spacings = 1.0 / np.linalg.norm(reciprocal, axis=1)
    return float(spacings.min() / 2.0)


def far_field_site_indices(
    structure: Structure,
    defect_frac_coords: Sequence[float],
    radius: float | None = None,
    minimum: int = _MIN_FAR_FIELD_SITES,
) -> tuple[list[int], float]:
    """``(indices, radius)`` -- every site *beyond* ``radius`` of
    ``defect_frac_coords``, i.e. the complement of ``geometry.
    sites_within``, plus the radius actually used.

    ``radius=None`` uses ``wigner_seitz_radius(structure)``.
    """
    if radius is None:
        radius = wigner_seitz_radius(structure)
    near = set(sites_within(structure, defect_frac_coords, radius))
    far = [i for i in range(len(structure)) if i not in near]
    if len(far) < minimum:
        raise ValueError(
            f"Only {len(far)} of {len(structure)} sites lie beyond "
            f"{radius:.3g} Angstrom of the defect at "
            f"{tuple(float(x) for x in defect_frac_coords)}, which is too "
            f"few for a meaningful far-field average (at least {minimum} "
            "are needed). The supercell is too small for this alignment, "
            "or the radius is too large. Either is a real limitation and "
            "not a tolerance to loosen: an average over "
            f"{len(far)} site(s) is dominated by whichever ones they "
            "happen to be."
        )
    return far, float(radius)


def _core_potentials(outcar_path: Path) -> np.ndarray:
    """VASP's per-site "average (electrostatic) potential at core" at the
    last ionic step, **un-negated** -- the same convention as
    ``xas.core_level_shift_from_outcar``, which reads the same block.
    ``doped`` negates it (``get_core_potentials_from_outcar``, parsing.py:221); this module
    puts everything back in VASP's convention at the boundary instead of
    carrying two.

    A core-level run's OUTCAR has no such block on VASP 6.6.0; the refusal
    names the runs of the same cell that do (``_outcar.py``).
    """
    from ._convergence import require_scf_converged
    from ._outcar import load_outcar_for_reading, no_core_potentials_message

    require_scf_converged([outcar_path], "core-potential runs")
    outcar = load_outcar_for_reading(outcar_path)
    potentials = outcar.read_avg_core_poten()
    if not potentials:
        raise ValueError(no_core_potentials_message(outcar_path))
    return np.asarray(potentials[-1], dtype=float)


def _variance(values: np.ndarray) -> float:
    """Sample variance (one degree of freedom); zero for a single value."""
    values = np.asarray(values, dtype=float)
    return float(values.var(ddof=1)) if values.size > 1 else 0.0


def _sem(values: np.ndarray) -> float:
    """Standard error of the mean, matching what ``doped`` uses for its
    own eFNV error estimate (``scipy.stats.sem``, i.e. the sample standard
    deviation with one degree of freedom, over sqrt(n)). Zero for a single
    value, where there is no scatter to measure."""
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        return 0.0
    return float(values.std(ddof=1) / np.sqrt(values.size))


def _charged_outcar_route_refusal(charge: int, source: str) -> ValueError:
    """The refusal that keeps ``C`` and ``C + <V_model>`` apart."""
    return ValueError(
        f"{source} is a charged supercell (q = {charge:+d}), and the "
        "far-field OUTCAR route is only valid at q = 0. Far from the "
        "defect the two cells' potentials differ by "
        "V_model + V_short + C, with V_short -> 0; averaging raw "
        "(V_defect - V_bulk) therefore returns C + <V_model>, not C. The "
        "extra term is the image-charge potential of the compensating "
        "background -- it is not small, and it depends on the size and "
        "shape of the supercell, so it cannot be absorbed into a "
        "tolerance. At q = 0 it vanishes identically, which is why this "
        "route is exact there and refused here. Instead: take C from a "
        "doped DefectEntry that has been charge-corrected "
        "(potential_alignment_from_entry, reading "
        "corrections_metadata's eFNV/FNV alignment term), or pass the "
        "value yourself (manual_alignment / --alignment). This package "
        "will not re-implement the Ewald sum that would be needed to "
        "compute V_model here."
    )


def _warn_if_implausible(
    delta_v: float,
    charge: int | None,
    source: str,
    spread: float | None = None,
) -> None:
    """Two checks, in the spirit of ``ir.born_charge_sum``.

    The magnitude check has an upper bound only: C is the residual left
    after the model potential is subtracted, so a small value means the
    correction scheme worked, not that something is wrong. Only an exact
    zero is suspicious, and that is a separate, much lower floor.

    The spread check is the better of the two, because it needs no
    calibration at all: it asks whether C's own independent estimates
    agree with each other. A C whose estimates scatter by as much as C
    itself is unreliable at any magnitude, and that judgement is
    self-contained -- it does not depend on knowing how big C "should" be
    for this cell, which is exactly the thing no constant here knows.
    """
    magnitude = abs(delta_v)

    if magnitude < _ALIGNMENT_NEAR_ZERO_EV:
        warnings.warn(
            f"Potential alignment from {source} came out at "
            f"{delta_v:+.4g} eV, indistinguishable from exactly zero. A "
            "real alignment is small but not that small -- this usually "
            "means the field it was read from was never computed, or the "
            "two inputs are the same calculation. Applied and recorded as "
            "alignment_shift_eV anyway. Check it.",
            stacklevel=3,
        )
    else:
        limit = (
            _ALIGNMENT_MAX_NEUTRAL_EV if charge == 0 else _ALIGNMENT_MAX_CHARGED_EV
        )
        if magnitude > limit:
            kind = "two *neutral* cells" if charge == 0 else f"a q = {charge:+d} cell"
            warnings.warn(
                f"Potential alignment from {source} came out at "
                f"{delta_v:+.4g} eV, above {limit:g} eV for {kind}. That "
                "usually means the two calculations do not share an energy "
                "reference at all -- different POTCARs, different ENCUT, or "
                "a bulk cell that is not the same cell. Applied and "
                "recorded as alignment_shift_eV anyway; this is an upper "
                "plausibility bound, not a measurement. Check it.",
                stacklevel=3,
            )

    if spread is None:
        return
    if spread > _ALIGNMENT_SPREAD_FLOOR_EV and spread > _ALIGNMENT_SPREAD_FRACTION * magnitude:
        warnings.warn(
            f"Potential alignment from {source} is {delta_v:+.4g} eV but "
            f"the standard error on its own estimates is {spread:.3g} eV "
            f"({spread / magnitude:.0%} of the value). C is a constant "
            "offset by construction, so estimates of it taken from "
            "different directions or different far-field sites should "
            "agree closely; when they do not, the far field is not "
            "actually flat -- the supercell is too small for the defect's "
            "potential to have decayed, or the sampling region reaches "
            "into it. Applied and recorded as alignment_shift_eV, with "
            "both error bars in alignment_spread_sem_eV and "
            "alignment_spread_sd_eV. The check runs on the standard error, "
            "the optimistic of the two -- so tripping it is a strong "
            "signal. It needs no calibration: it compares the number "
            "against its own uncertainty.",
            stacklevel=3,
        )


def potential_alignment_from_outcars(
    defect_outcar: str | Path,
    bulk_outcar: str | Path,
    defect_structure: Structure,
    bulk_structure: Structure,
    defect_frac_coords: Sequence[float],
    radius: float | None = None,
    charge: int | None = None,
    allow_unconverged: bool = False,
) -> Alignment:
    """``C`` from the far field of two OUTCARs. **Neutral cells only.**

    Averages ``V_defect - V_bulk`` over the sites beyond ``radius`` of the
    defect, **per species**, then over species weighted by how many
    far-field sites each has. Per species because Cd and Te core
    potentials differ by far more than any alignment, so a mean over a
    mixed set would depend on the species ratio rather than on the
    physics; and independently in each cell rather than by pairing sites,
    which makes a vacancy (one cell with one atom fewer) fall out
    naturally -- the missing atom is at the defect centre, hence inside
    the radius and excluded from both far fields anyway.

    ``charge`` defaults to ``charge_from_outcar(defect_outcar)``. A
    non-zero charge raises: see the module docstring, and
    ``_charged_outcar_route_refusal`` for the message.

    Either run with an SCF that stopped at NELM short of EDIFF is refused;
    ``allow_unconverged=True`` reads it anyway and says so in ``source``
    (``_convergence.py``).
    """
    defect_outcar = Path(defect_outcar)
    bulk_outcar = Path(bulk_outcar)

    if charge is None:
        charge = charge_from_outcar(defect_outcar)
    if charge != 0:
        raise _charged_outcar_route_refusal(charge, str(defect_outcar))

    from ._convergence import scf_gate

    with scf_gate(allow_unconverged) as gate:
        defect_pot = _core_potentials(defect_outcar)
        bulk_pot = _core_potentials(bulk_outcar)
    for path, potentials, structure in (
        (defect_outcar, defect_pot, defect_structure),
        (bulk_outcar, bulk_pot, bulk_structure),
    ):
        if len(potentials) != len(structure):
            raise ValueError(
                f"{path} reports core potentials for {len(potentials)} "
                f"atoms, but the structure given for it has "
                f"{len(structure)}. They must be the same calculation."
            )

    defect_far, radius = far_field_site_indices(
        defect_structure, defect_frac_coords, radius
    )
    bulk_far, _ = far_field_site_indices(bulk_structure, defect_frac_coords, radius)

    def _by_species(structure, indices):
        grouped: dict[str, list[int]] = {}
        for i in indices:
            grouped.setdefault(structure[i].specie.symbol, []).append(i)
        return grouped

    defect_groups = _by_species(defect_structure, defect_far)
    bulk_groups = _by_species(bulk_structure, bulk_far)

    orphan = sorted(set(defect_groups) - set(bulk_groups))
    if orphan:
        raise ValueError(
            f"Species {orphan} appear in the defect cell's far field but "
            f"not in the bulk cell's, so there is nothing to reference "
            "them against. The two cells must be the same host material, "
            "and the far-field region must be the same region of space in "
            "both -- check defect_frac_coords is the defect's position in "
            "*both* cells' coordinates."
        )

    total_sites = 0
    weighted = 0.0
    # Per-species standard errors, combined the way the weighted mean
    # below combines the species themselves -- so the spread this route
    # reports answers the same question as the eFNV/FNV one: how much do
    # the individual far-field estimates of C disagree?
    variances: list[tuple[float, float]] = []
    site_variances: list[tuple[int, float]] = []
    for symbol, defect_indices in defect_groups.items():
        bulk_indices = bulk_groups[symbol]
        defect_values = defect_pot[defect_indices]
        bulk_values = bulk_pot[bulk_indices]
        delta = float(defect_values.mean() - bulk_values.mean())
        weighted += delta * len(defect_indices)
        total_sites += len(defect_indices)
        variances.append((len(defect_indices), _sem(defect_values) ** 2 + _sem(bulk_values) ** 2))
        site_variances.append(
            (len(defect_indices), _variance(defect_values) + _variance(bulk_values))
        )
    delta_v = weighted / total_sites
    spread_sem = float(
        np.sqrt(sum((n / total_sites) ** 2 * var for n, var in variances))
    )
    # The scatter of a *single* site's estimate, pooled within species --
    # the same quantity eFNV's site standard deviation reports, and the
    # pessimistic end of the error bar (see
    # _spreads_from_correction_metadata).
    pooled_weight = sum(max(n - 1, 0) for n, _ in site_variances)
    spread_sd = (
        float(np.sqrt(sum(max(n - 1, 0) * var for n, var in site_variances) / pooled_weight))
        if pooled_weight
        else None
    )

    source = f"{defect_outcar} vs {bulk_outcar}"
    if gate.overridden:
        source += " (SCF not converged in " + ", ".join(str(c.run) for c in gate.overridden) + \
            "; read with allow_unconverged)"
    _warn_if_implausible(delta_v, charge, source, spread_sem)
    return Alignment(
        delta_v_eV=delta_v,
        method="outcar_far_field",
        source=source,
        charge=charge,
        radius_ang=radius,
        n_sites=total_sites,
        spread_sem_eV=spread_sem,
        spread_sd_eV=spread_sd,
        spread_basis=(
            f"{total_sites} individual site potentials per cell, beyond "
            f"{radius:.3g} Angstrom of the defect"
        ),
    )


# ---------------------------------------------------------------------------
# The charged route: read C out of what doped already computed
# ---------------------------------------------------------------------------


def _spreads_from_correction_metadata(
    metadata: dict, key: str, payload: Any, charge: int | None
) -> tuple[float | None, float | None, str | None]:
    """``(sem, sd, basis)`` for ``C``; the two numbers in potential space
    (eV), ``basis`` naming the population ``sd`` disperses over.

    ``doped`` records one error estimate per scheme, but **not the same
    statistic** -- which is easy to miss, and was missed here until a
    charged pair made the two comparable:

    * FNV (``doped/core.py:425``): ``mean over axes of sqrt(variance of
      the sampling window)``, i.e. a **standard deviation**, times ``|q|``.
      The per-axis sample size is in the metadata (``nobs``), so the
      standard error follows by dividing by ``sqrt(nobs)``.
    * eFNV (``doped/core.py:588``): ``sem(diff_pot over far-field sites)``
      -- doped's own comment says "standard error of the mean" -- times
      ``|q|``. The sites are on the object, so the standard deviation
      follows from them directly.

    Both are recorded because neither alone is the answer. The standard
    error assumes independent samples, and far-field sites are not
    independent: the residual varies systematically with distance from
    the defect, because the model potential does not follow the real one
    exactly. So ``n`` correlated sites are worth fewer than ``n``
    measurements -- what is wanted is an effective ``n``, neither 33 nor
    1. The standard error is therefore optimistic, the standard deviation
    pessimistic, and the honest uncertainty sits between them: on this
    repo's own charged pair, between 3.0 and 17.1 meV on a ``C`` of
    14.8 meV.

    **The two standard deviations are not comparable across schemes**,
    which is why ``basis`` exists. FNV disperses over planar averages,
    each already smoothed over a whole grid plane; eFNV disperses over
    individual site potentials, which keep the atomic-scale fluctuation
    the planar average has absorbed. 5.6 meV against 17.1 meV on the two
    real fixtures is that difference, not a difference in quality. The
    standard *errors* are comparable -- each is an uncertainty on ``C`` --
    and are what the warning runs on.

    Dividing by ``|q|`` puts both back in the same space as
    ``delta_v_eV``, which is the only space they are comparable in.
    """
    error = metadata.get(f"{key}_error")
    if error is None or not charge:
        return None, None, None
    try:
        recorded = abs(float(error)) / abs(int(charge))
    except (TypeError, ValueError):
        return None, None, None

    if _KNOWN_CORRECTION_KEYS[key] == "kumagai_efnv":
        # doped's number is the standard error; recover the scatter from
        # the sites it was computed over.
        correction = payload.get("pydefect_ExtendedFnvCorrection") if isinstance(payload, dict) else None
        far = _efnv_far_field_diff_pot(correction)
        if far is None or len(far) < 2:
            return recorded, None, None
        return (
            recorded,
            float(np.std(far, ddof=1)),
            f"{len(far)} individual site potentials beyond the defect region radius",
        )

    # FNV: doped's number is the standard deviation; nobs is recorded
    # per axis, so the standard error follows.
    nobs = _fnv_window_size(payload)
    sem = recorded / np.sqrt(nobs) if nobs and nobs > 1 else None
    basis = (
        f"{nobs} planar averages per axis, each already smoothed over the "
        "whole grid plane"
        if nobs
        else None
    )
    return (float(sem) if sem is not None else None), recorded, basis


def _efnv_far_field_diff_pot(correction: Any) -> list[float] | None:
    """The ``diff_pot`` values ``average_potential_diff`` averages: the
    sites beyond the defect region radius, and nothing closer."""
    if correction is None or not hasattr(correction, "sites"):
        return None
    try:
        return [
            float(site.diff_pot)
            for site in correction.sites
            if site.distance > correction.defect_region_radius
        ]
    except (AttributeError, TypeError, ValueError):
        return None


def _efnv_plateau_shift(entry: Any, correction: Any) -> tuple[float, int, float] | None:
    """``(shift, n_added, radius)``: how far ``C`` moves when doped's
    defect region shrinks to ``radius``, which adds ``n_added`` sites to
    the far-field average; ``None`` when this entry cannot say.

    pydefect stores the point-charge potential only for the sites it
    averaged over (``None`` inside the region), so the sites a smaller
    region adds need it computed. That is pydefect's own Ewald sum, called
    exactly as ``make_efnv_correction`` calls it -- and as doped's copy of
    it in ``get_kumagai_correction`` does -- on the structures and
    dielectric the entry carries. This package still does not implement
    an Ewald sum.

    What it adds is a check that the sum is the one doped got, because a
    plateau check on the wrong structure would be worse than none: every
    site must pair up with pydefect's by distance, and the stored
    far-field point-charge potentials must come back. Anything short of
    that returns ``None`` and the check does not run.
    """
    charge = getattr(correction, "charge", None)
    sites = getattr(correction, "sites", None)
    radius = getattr(correction, "defect_region_radius", None)
    defect_coords = getattr(correction, "defect_coords", None)
    if not charge or not sites or radius is None or defect_coords is None:
        return None
    defect = _entry_structure(entry, "defect_supercell", "sc_entry")
    bulk = _entry_structure(entry, "bulk_supercell", "bulk_entry")
    metadata = getattr(entry, "calculation_metadata", None)
    dielectric = _dielectric_tensor(metadata.get("dielectric") if isinstance(metadata, dict) else None)
    if defect is None or bulk is None or dielectric is None:
        return None

    far = [i for i, site in enumerate(sites) if site.distance > radius]
    shrunk = max(radius - _PLATEAU_SHRINK_ANG, 0.0)
    shell = [i for i, site in enumerate(sites) if shrunk < site.distance <= radius]
    if not far or not shell or any(sites[i].pc_potential is None for i in far):
        return None

    # Imported as doped imports them (get_kumagai_correction): pydefect's
    # defaults pull in vise's, which announce their settings through
    # logging and, on first import, silence every UserWarning in the
    # process (vise/defaults.py) -- every warning this package gives,
    # this one included.
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with warnings.catch_warnings():
            from pydefect.analyzer.defect_structure_comparator import DefectStructureComparator
            from pydefect.corrections.ewald import Ewald
            from pydefect.defaults import defaults
    finally:
        logging.disable(previous)

    # The structures exactly as doped hands them to pydefect.
    defect = defect.copy()
    defect.remove_oxidation_states()
    bulk = bulk.copy()
    bulk.remove_oxidation_states()
    if bulk.lattice != defect.lattice:
        if not np.allclose(bulk.lattice.matrix, defect.lattice.matrix, atol=1e-2):
            return None
        bulk.lattice = defect.lattice
    try:
        mapping = list(DefectStructureComparator(defect, bulk).atom_mapping)
    except (ValueError, IndexError, KeyError, TypeError):
        return None
    # A different count means doped excluded sites, or this is not the
    # structure it used; either way the sites cannot be paired.
    if len(mapping) != len(sites):
        return None
    lattice = defect.lattice
    rel_coords = []
    for index, site in zip(mapping, sites):
        frac_coords = defect[index].frac_coords
        distance, _ = lattice.get_distance_and_image(defect_coords, frac_coords)
        if abs(distance - site.distance) > _PLATEAU_DISTANCE_TOL_ANG:
            return None
        rel_coords.append([x - y for x, y in zip(frac_coords, defect_coords)])

    try:
        ewald = Ewald(lattice.matrix, dielectric, accuracy=defaults.ewald_accuracy)
    except (ValueError, np.linalg.LinAlgError):
        return None

    def pc_potential(i: int) -> float:
        return float(ewald.atomic_site_potential(rel_coords[i]) * charge * _PYDEFECT_UNIT_CONVERSION)

    recheck = sorted(far, key=lambda i: sites[i].distance)[:_PLATEAU_RECHECK_SITES]
    if any(abs(pc_potential(i) - sites[i].pc_potential) > _PLATEAU_RECHECK_TOL_V for i in recheck):
        return None

    diff_pot = [sites[i].diff_pot for i in far] + [sites[i].potential - pc_potential(i) for i in shell]
    # -1: C is minus pydefect's average (_alignment_from_correction_metadata).
    shift = -(float(np.mean(diff_pot)) - float(correction.average_potential_diff))
    return shift, len(shell), shrunk


def _entry_structure(entry: Any, attribute: str, computed_entry: str) -> Structure | None:
    """A supercell from a doped ``DefectEntry``, where doped's own
    ``_get_defect_supercell``/``_get_bulk_supercell`` look for it."""
    structure = getattr(entry, attribute, None)
    if structure is None:
        structure = getattr(getattr(entry, computed_entry, None), "structure", None)
    return structure if isinstance(structure, Structure) else None


def _dielectric_tensor(dielectric: Any) -> np.ndarray | None:
    """A scalar, three diagonal components or a 3x3 tensor, as doped
    accepts them, as a 3x3 tensor."""
    if dielectric is None:
        return None
    try:
        tensor = np.asarray(dielectric, dtype=float)
    except (TypeError, ValueError):
        return None
    if tensor.shape == ():
        return np.eye(3) * float(tensor)
    if tensor.shape == (3,):
        return np.diag(tensor)
    return tensor if tensor.shape == (3, 3) else None


def _warn_if_no_plateau(
    plateau: tuple[float, int, float] | None,
    charge: int | None,
    sem: float | None,
    radius: float | None,
    source: str,
) -> None:
    """The eFNV plateau check: ``C`` must not depend on where the far
    field starts. Silent when the shift could not be computed or ``C`` has
    no standard error to compare it with, like the spread check."""
    if plateau is None or not charge or sem is None or radius is None:
        return
    shift, n_added, shrunk = plateau
    move = abs(charge * shift)
    if move > _PLATEAU_MOVE_EV and abs(shift) > _PLATEAU_MOVE_SEMS * sem:
        warnings.warn(
            f"Potential alignment from {source} has no plateau: shrinking "
            f"the eFNV defect region from {radius:.4g} to {shrunk:.4g} "
            f"Angstrom adds {n_added} sites to the far-field average and "
            f"moves C by {shift:+.3g} eV, the charge correction by "
            f"{charge * shift:+.3g} eV -- {abs(shift) / sem:.1f} times C's "
            "own standard error. C is a constant by construction, so it "
            "should not depend on where the far field starts; when it does, "
            "the defect's potential has not flattened inside this supercell "
            "and the eFNV assumption fails, so neither radius gives a "
            "measurement. The usual cause is a defect too delocalised, or "
            "too highly charged, for the cell. The standard error cannot "
            "show this: the far-field sites can agree closely with one "
            "another while sitting on a slope that runs through the whole "
            "cell. Applied and recorded as alignment_shift_eV anyway, with "
            "the move in alignment_plateau_shift_eV. A larger supercell "
            "would settle it; otherwise take the alignment from elsewhere "
            "(manual_alignment / --alignment).",
            stacklevel=3,
        )


def _fnv_window_size(payload: Any) -> int | None:
    """Points in FNV's sampling window, from the per-axis ``nobs`` its
    own uncertainty statistics record. The three axes share a window
    length, so the first one that reports it speaks for all."""
    if not isinstance(payload, dict):
        return None
    for axis in (payload.get("plot_data") or {}).values():
        try:
            return int(axis["pot_corr_uncertainty_md"]["stats"]["nobs"])
        except (KeyError, TypeError, ValueError):
            continue
    return None


def _axis_range_from_fnv(payload: Any) -> float | None:
    """Peak-to-peak of FNV's three per-axis alignment estimates.

    Three independent looks at the same constant, one per lattice
    direction, so their disagreement is the sharpest available statement
    that the far field really is flat. Recorded but never warned on:
    eFNV has no counterpart (it averages over sites, not directions), and
    a check that fires on only one of two schemes is worse than one that
    is merely recorded on both.
    """
    if not isinstance(payload, dict):
        return None
    alignments = payload.get("alignments")
    if not isinstance(alignments, dict) or len(alignments) < 2:
        return None
    try:
        values = [float(v) for v in alignments.values()]
    except (TypeError, ValueError):
        return None
    return max(values) - min(values)


def _alignment_from_correction_metadata(key: str, payload: Any, label: str) -> float:
    """``C`` out of one ``corrections_metadata`` entry, in VASP's
    un-negated convention.

    The two schemes disagree on sign, and the disagreement is real rather
    than cosmetic: ``pydefect``'s eFNV energy term is
    ``-average_potential_diff * q`` (``efnv_correction.py``) while
    ``pymatgen``'s FNV is ``+mean_alignments * q`` (``freysoldt.py``).
    Both energies are right, which forces the two potential quantities to
    have opposite signs -- because ``doped`` feeds eFNV site potentials it
    has already negated (``get_core_potentials_from_outcar``,
    parsing.py:221). So the eFNV
    value is negated back here and the FNV value is taken as-is.

    That reading is now backed by a direct measurement: running both
    schemes on the same charged pair gives the same sign for ``C`` (see
    the comment at the negation itself).
    """
    # The -1 below is confirmed by measurement, not only by reading
    # doped's source: on tests/data/CdTe_vCd-2_charged_pair/ -- a static
    # PBE SCF pair recomputed 2026-09-18 with LVHAR=.TRUE. precisely so
    # both schemes could run on the same potentials -- eFNV gives
    # C = -14.755 meV and FNV gives C = -7.530 meV, the *same sign*.
    # Without the negation eFNV would come out at +14.755 meV, opposite to
    # FNV, which is exactly what a spectrum shifted the wrong way looks
    # like. See test_the_two_schemes_agree_in_sign_and_magnitude.
    if _KNOWN_CORRECTION_KEYS[key] == "kumagai_efnv":
        correction = payload.get("pydefect_ExtendedFnvCorrection") if isinstance(payload, dict) else None
        if correction is None or not hasattr(correction, "average_potential_diff"):
            raise ValueError(
                f"{label}: corrections_metadata[{key!r}] does not hold a "
                "pydefect ExtendedFnvCorrection object with an "
                "average_potential_diff, so the alignment term cannot be "
                "read out of it. If this entry was reloaded from JSON by "
                "something other than monty's decoder, the object may "
                "still be a plain dict."
            )
        # -1: back into VASP's un-negated convention, see the docstring.
        return -float(correction.average_potential_diff)

    if not isinstance(payload, dict) or "mean_alignments" not in payload:
        raise ValueError(
            f"{label}: corrections_metadata[{key!r}] has no "
            "'mean_alignments' entry, which is where pymatgen's FNV "
            "correction records the potential alignment term "
            "(freysoldt.py builds it as mean(alignment_corrs) and then "
            "multiplies by q to get the energy). Without it there is no "
            "alignment constant to read."
        )
    return float(payload["mean_alignments"])


def potential_alignment_from_entry(entry: Any, label: str | None = None) -> Alignment:
    """``C`` from a ``doped`` ``DefectEntry`` that has been charge-corrected.

    Reads ``corrections_metadata`` only. ``entry.corrections`` is
    deliberately never touched: it holds ``E_Madelung + q*C`` summed into
    one scalar energy, which is the wrong quantity for a spectrum and
    cannot be un-summed.

    ``corrections_metadata`` is populated only when the entry came from
    parsed calculations, its charge state is non-zero, a dielectric was
    supplied, and the right output files were present -- so an empty one
    is the normal case, not an anomaly, and raises with that said.
    """
    label = label or getattr(entry, "name", None) or repr(entry)
    metadata = getattr(entry, "corrections_metadata", None)
    if not metadata:
        raise ValueError(
            f"{label} carries no corrections_metadata, so no potential "
            "alignment can be read from it. doped populates it only when "
            "the entry was parsed from finished calculations, has a "
            "non-zero charge state, was given a dielectric constant, and "
            "had the LOCPOTs or OUTCARs the correction needs -- an entry "
            "built by DefectsGenerator, or any neutral entry, never has "
            "it. For a neutral cell use potential_alignment_from_outcars; "
            "for a charged one, either re-parse it with a dielectric or "
            "pass the alignment yourself (manual_alignment)."
        )

    found: dict[str, float] = {}
    for key, payload in metadata.items():
        # doped stores its own error estimates alongside, under the same
        # name plus a suffix (core.py). They are not correction entries
        # and must not be mistaken for an unrecognised method.
        if key.endswith("_error"):
            continue
        if key not in _KNOWN_CORRECTION_KEYS:
            raise ValueError(
                f"{label}: corrections_metadata contains {key!r}, which "
                "this package does not know how to read a potential "
                "alignment out of. Known keys: "
                f"{sorted(_KNOWN_CORRECTION_KEYS)} (plus their '*_error' "
                "companions, which are ignored). A new doped correction "
                "method would look exactly like this, and quietly "
                'reporting "no alignment available" would hide it -- so '
                "this raises instead. If the alignment is not obtainable "
                "from this entry, pass it explicitly (manual_alignment)."
            )
        found[key] = _alignment_from_correction_metadata(key, payload, label)

    if not found:
        raise ValueError(
            f"{label}: corrections_metadata holds no recognised "
            f"correction entry (keys: {sorted(metadata)}), only error "
            "estimates or plotting data. Nothing to read an alignment "
            "from."
        )

    # eFNV is doped's own recommended default and is tried first by its
    # parser, so prefer it when an entry somehow carries both.
    key = (
        "kumagai_charge_correction"
        if "kumagai_charge_correction" in found
        else sorted(found)[0]
    )
    delta_v = found[key]
    charge = getattr(entry, "charge_state", None)
    source = f"{label} corrections_metadata[{key!r}]"
    sem, sd, basis = _spreads_from_correction_metadata(
        metadata, key, metadata[key], charge
    )
    axis_range = (
        _axis_range_from_fnv(metadata[key])
        if _KNOWN_CORRECTION_KEYS[key] == "freysoldt_fnv"
        else None
    )
    correction = (
        metadata[key].get("pydefect_ExtendedFnvCorrection")
        if _KNOWN_CORRECTION_KEYS[key] == "kumagai_efnv" and isinstance(metadata[key], dict)
        else None
    )
    plateau = _efnv_plateau_shift(entry, correction) if correction is not None else None
    _warn_if_implausible(delta_v, charge, source, sem)
    _warn_if_no_plateau(
        plateau, charge, sem, getattr(correction, "defect_region_radius", None), source
    )
    return Alignment(
        delta_v_eV=delta_v,
        method=_KNOWN_CORRECTION_KEYS[key],
        source=source,
        charge=int(charge) if charge is not None else None,
        spread_sem_eV=sem,
        spread_sd_eV=sd,
        spread_basis=basis,
        axis_range_eV=axis_range,
        plateau_shift_eV=plateau[0] if plateau is not None else None,
    )
