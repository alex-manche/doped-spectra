"""Per-group Fermi-contact shifts from spin-flip pairs, for cells whose
magnetic centres are not all alike.

Why one calculation is not enough
----------------------------------
``paramagnetic.contact_shift`` gives every centre one spin S and assumes
all of them aligned. In the paramagnetic (Curie) regime each centre's
thermal spin follows the field on its own, so the contact shift at a
nucleus n is a sum over centres i, each with its own S_i:

    delta_n = sum_i  a_{n,i} S_i (S_i + 1) g_e mu_B / (3 k_B T (gamma_n/2pi))

with ``a_{n,i}`` the coupling (MHz) of nucleus n to centre i **per unit
spin** of that centre. (For one group this is ``contact_shift``'s formula:
its ``A_ion = A_VASP <S_z>/S`` *is* ``sum_i a_{n,i}`` -- see below.)

A spin-polarised calculation gives the coupling of the whole spin
arrangement it converged to. Undoing VASP's normalisation by the cell's
total ``<S_z>`` (``paramagnetic.py``) gives

    U_n  =  A_VASP,n <S_z>_cell  =  sum_i a_{n,i} m_i

with ``m_i`` the S_z of centre i in that calculation (+S_i or -S_i).
One such sum cannot say how much of ``U_n`` came from which centre, and
the shift weights the centres differently (S_i(S_i+1), always positive,
against m_i, which carries the calculation's sign).

What a flip separates
----------------------
Put the centres into groups g whose members share one S_g and, in the
reference calculation, one direction s_g = +-1. Write
``c_{n,g} = sum_{i in g} a_{n,i}``. Then

    U_n(config)  =  sum_g  s_g(config) S_g c_{n,g}

A second calculation of the same cell with group d's centres reversed
changes only group d's term, so

    U_n(ref) - U_n(flip d)  =  2 s_d S_d c_{n,d}

-- the brief's ``A_n(ref) - A_n(flip) = 2 a_{n,d} m_d``, with the cell
normalisation undone in **each** calculation separately (the flip changes
<S_z>). G groups need G configurations: the reference plus one flip per
group but one, which is then the remainder. Flipping every group is
allowed too; the extra row is a consistency check, reported as a residual.
The shift is then

    delta_n = sum_g  c_{n,g} / (gamma_n/2pi) * g_e mu_B S_g (S_g + 1) / (3 k_B T)

**Sign.** ``c_{n,g}`` is per unit spin *along the field*, whatever
direction the group had in the reference: a group set antiparallel there
enters with ``s_g = -1`` in the design matrix, and its contribution to
the shift has the sign of ``c_{n,g}`` alone, because in the paramagnetic
regime every centre's thermal spin follows the field.

The linear system is ``hyperfine_pathways``' additive model with one
"pathway" per group: the same design matrix (``design_matrix``, signed
counts of centres), the same rank check (``check_separable``) and the
same least-squares solve with residuals (``solve_pathways``), one nucleus
at a time because the constants here are per nucleus, not transferable.
The per-centre-average constant it returns, ``b_{n,g}``, is the coupling
of one centre at full spin, so ``c_{n,g} = n_g b_{n,g} / S_g``.

Assumptions
------------
- **Isotropic contact only**; no pseudo-contact (dipolar) term, which
  needs a g-tensor VASP does not compute (``docs/nmr_validity.md``).
- **Curie regime**: ``law`` is ``"curie"`` or ``"curie_weiss"`` (one
  Weiss constant shared by every group). A measured susceptibility or
  mu_eff is the whole material's and does not say how it divides between
  groups, so those laws are refused here.
- **Groups uncoupled for S(S+1)**: each centre's thermal <S_z> is its own
  Curie value, as if the groups did not interact.
- **Additivity**: a flip changes the coupling only through the flipped
  group's spin. It is exact in the model above and tested, when every
  group is flipped, by the residual.
- VASP divides the printed coupling by the cell's **net** <S_z>
  (VASP wiki, "LHYPERFINE": A_iso = (2/3)(mu_0 gamma_e gamma_I / <S_z>)
  integral of the spin density at the nucleus, <S_z> the total spin).
  The hydrogen experiment in ``paramagnetic.py`` settled the direction of
  that normalisation on ferromagnetic cells (with NUPDOWN set,
  ``scripts/nmr_sz_convention/``); a cell with an antiparallel group is
  taken to follow the same definition, with <S_z> half its converged
  total magnetisation, and that <S_z> is checked against
  sum_g s_g n_g S_g. A cell whose net <S_z> is not
  positive is refused: what VASP divides by when the net spin points
  down was not established by the experiment.

Pair checks
------------
Each flip calculation is refused unless it is the reference cell with
exactly that group reversed: the same atoms in the same order and place
(``geometry.SAME_SUPERCELL_ANG``), every centre of the flipped group
reversed and every other centre not, no centre's moment changed by more
than ``moment_tolerance_mu_b``, and its converged <S_z> the one the
groups' spins predict. A flipped centre that fell back into the
reference's direction writes a perfectly normal OUTCAR; without these
checks, its coupling would be decomposed as if it had flipped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

__all__ = [
    "GROUP_LAWS",
    "S_Z_TOLERANCE",
    "MOMENT_TOLERANCE_MU_B",
    "CentreGroup",
    "GroupDecomposition",
    "resolve_groups",
    "check_flip_pair",
    "decompose_couplings",
    "group_contact_shift",
    "group_site_shifts",
]

#: The Curie laws a per-group conversion can use (module docstring).
GROUP_LAWS = ("curie", "curie_weiss")

#: |<S_z>(converged) - sum_g s_g n_g S_g| allowed, in units of hbar. The
#: smallest change of a cell's S_z is 1/2 (one electron more or fewer); a
#: tenth of that leaves room for the printed total magnetisation of a
#: gapped cell, which is an integer number of muB, and refuses a group
#: whose S is not the spin state its ions converged to. A choice, not a
#: physical constant.
S_Z_TOLERANCE = 0.05

#: How far (muB) a centre's local moment may change in magnitude between
#: the reference and a flip. Half of one unpaired electron's spin-only
#: moment (g_e S = 1.00 muB for S = 1/2, g_e = 2.0023, CODATA), the same
#: scale as ``nmr.MAGNETIC_CENTRE_THRESHOLD_MU_B``: a larger change is a
#: different spin state, not the same centre reversed. A choice.
MOMENT_TOLERANCE_MU_B = 0.5


@dataclass(frozen=True)
class CentreGroup:
    """One group of magnetic centres: their spin S, the sites (0-based)
    they are, and their direction in the reference calculation."""

    name: str
    spin: float
    sites: tuple[int, ...]
    selector: str | tuple[int, ...]
    sign: int  # +1 or -1: the members' direction in the reference
    moments_mu_b: tuple[float, ...]  # the reference's local moments, signed

    def as_metadata(self) -> dict:
        return {
            "spin": self.spin, "sites": list(self.sites), "n_centres": len(self.sites),
            "selector": self.selector if isinstance(self.selector, str) else list(self.selector),
            "sign_in_reference": "+" if self.sign > 0 else "-",
            "moments_mu_b": [round(m, 3) for m in self.moments_mu_b],
        }


@dataclass(frozen=True)
class GroupDecomposition:
    """``couplings_mhz[nucleus][group] = c_{n,g}``, the group's coupling per
    unit spin of each of its centres (module docstring), and how it was got."""

    groups: tuple[CentreGroup, ...]
    couplings_mhz: dict[int, dict[str, float]]
    configurations: dict[str, dict]  # label -> {"s_z", "flipped", ...}
    pair_checks: dict[str, dict]
    max_abs_residual_mhz: float
    n_configurations: int
    separability: dict = field(default_factory=dict)


def _centre_moments(result) -> dict[int, tuple[str | None, float]]:
    """``{site: (species, moment)}`` of every local moment the OUTCAR gave
    above ``nmr.MAGNETIC_CENTRE_THRESHOLD_MU_B``."""
    from .nmr import MAGNETIC_CENTRE_THRESHOLD_MU_B

    sites = ((result.metadata or {}).get("nmr_validity") or {}).get("magnetic_sites") or []
    return {
        int(site["index"]): (site.get("species"), float(site["moment_mu_b"]))
        for site in sites
        if abs(float(site.get("moment_mu_b") or 0.0)) >= MAGNETIC_CENTRE_THRESHOLD_MU_B
    }


def _all_moments(result) -> dict[int, float]:
    """Every local moment the OUTCAR gave (above nmr_validity's listing
    threshold), for checking a centre in a flip calculation."""
    sites = ((result.metadata or {}).get("nmr_validity") or {}).get("magnetic_sites") or []
    return {int(site["index"]): float(site["moment_mu_b"]) for site in sites}


def _selector(value, name: str) -> str | tuple[int, ...]:
    if value is None:
        return name
    if isinstance(value, str):
        text = value.strip()
        if text and all(part.strip().lstrip("-").isdigit() for part in text.split(",")):
            return tuple(int(part) for part in text.split(","))
        return text
    try:
        return tuple(int(i) for i in value)
    except (TypeError, ValueError):
        raise ValueError(f"group {name!r}: its sites are a species symbol or a list of 0-based site "
                         f"indices, got {value!r}") from None


def resolve_groups(
    reference,
    group_spins: Mapping[str, float],
    group_sites: Mapping[str, object] | None = None,
) -> tuple[CentreGroup, ...]:
    """The reference calculation's magnetic centres, divided into groups.

    ``group_spins``: ``{group: S}``. ``group_sites``: ``{group: selector}``,
    a species symbol (every magnetic centre of that species not claimed by
    a group given by indices) or 0-based site indices; a group without one
    is the species its name spells. Every magnetic centre (local moment of
    at least ``nmr.MAGNETIC_CENTRE_THRESHOLD_MU_B``) must be in exactly one
    group, every site of a group must be such a centre, and a group's
    members must point one way in the reference.
    """
    from .nmr import MAGNETIC_CENTRE_THRESHOLD_MU_B

    if not group_spins:
        raise ValueError("no groups: give each group of magnetic centres its spin S ({group: S})")
    group_sites = dict(group_sites or {})
    unknown = sorted(set(group_sites) - set(group_spins))
    if unknown:
        raise ValueError(f"sites are given for group(s) {unknown} with no spin S: give each group its S")
    for name, spin in group_spins.items():
        if not (np.isfinite(float(spin)) and float(spin) > 0):
            raise ValueError(f"group {name!r}: S must be positive, got {spin}; a centre with S = 0 has no "
                             "unpaired spin and is not a magnetic centre")
    centres = _centre_moments(reference)
    if not centres:
        raise ValueError(
            "the reference calculation reports no local moment of at least "
            f"{MAGNETIC_CENTRE_THRESHOLD_MU_B} muB, so its centres cannot be divided into groups (were the "
            "OUTCAR's local moments read? LORBIT must be set)")
    selectors = {name: _selector(group_sites.get(name), name) for name in group_spins}
    claimed: dict[int, str] = {}
    members: dict[str, list[int]] = {}
    for name, selector in selectors.items():
        if isinstance(selector, tuple):
            for site in selector:
                if site in claimed:
                    raise ValueError(f"site {site} is in group {claimed[site]!r} and group {name!r}")
                if site not in centres:
                    raise ValueError(
                        f"group {name!r}: site {site} is not a magnetic centre of the reference (no local "
                        f"moment of at least {MAGNETIC_CENTRE_THRESHOLD_MU_B} muB): an S given to it would "
                        "describe a spin the calculation does not have")
                claimed[site] = name
            members[name] = sorted(selector)
    by_species = [(name, s) for name, s in selectors.items() if isinstance(s, str)]
    seen = {}
    for name, species in by_species:
        if species in seen:
            raise ValueError(f"groups {seen[species]!r} and {name!r} both select species {species!r}: give "
                             "one of them its site indices")
        seen[species] = name
        chosen = sorted(i for i, (sp, _) in centres.items() if sp == species and i not in claimed)
        if not chosen:
            raise ValueError(
                f"group {name!r}: no magnetic centre of species {species!r} in the reference (its centres are "
                f"{sorted({str(sp) for sp, _ in centres.values()})}). Name the group after a species, or give "
                "its sites by index")
        for site in chosen:
            claimed[site] = name
        members[name] = chosen
    missing = sorted(set(centres) - set(claimed))
    if missing:
        listed = ", ".join(f"{i} ({centres[i][0]}, {centres[i][1]:+.2f} muB)" for i in missing[:8])
        raise ValueError(
            f"{len(missing)} magnetic centre(s) of the reference are in no group: {listed}"
            + (" ..." if len(missing) > 8 else "") + ". Every centre contributes to every contact "
            "shift, so each needs a group and an S")
    groups = []
    for name in group_spins:
        sites = tuple(members[name])
        moments = tuple(centres[i][1] for i in sites)
        signs = {1 if m > 0 else -1 for m in moments}
        if len(signs) != 1:
            raise ValueError(
                f"group {name!r} points both ways in the reference (moments "
                f"{', '.join(f'{m:+.2f}' for m in moments)} muB): a group is centres that share one S and "
                "one direction, so that one flip reverses all of them. Split it")
        groups.append(CentreGroup(name=str(name), spin=float(group_spins[name]), sites=sites,
                                  selector=selectors[name], sign=signs.pop(), moments_mu_b=moments))
    return tuple(groups)


def _expected_s_z(groups: Sequence[CentreGroup], flipped: Sequence[str] = ()) -> float:
    return float(sum((-g.sign if g.name in flipped else g.sign) * len(g.sites) * g.spin for g in groups))


def _check_s_z(label: str, s_z: float, groups, flipped=()) -> dict:
    expected = _expected_s_z(groups, flipped)
    if abs(s_z - expected) > S_Z_TOLERANCE:
        terms = " + ".join(f"({'-' if (g.sign < 0) != (g.name in flipped) else '+'}{len(g.sites)} x {g.spin:g})"
                           for g in groups)
        raise ValueError(
            f"{label} converged to <S_z> = {s_z:.4g} (half its total magnetisation), but its groups say "
            f"{terms} = {expected:.4g}. Either a group's S is not the spin state its ions are in, or a "
            "centre's moment collapsed or delocalised, or the cell is not the spin arrangement it is "
            f"given as. Refused rather than decomposed (tolerance {S_Z_TOLERANCE} hbar)")
    if s_z <= 0:
        raise ValueError(
            f"{label} converged to a net <S_z> = {s_z:.4g}, not positive. VASP divides the coupling it prints "
            "by the cell's <S_z>, and which way that goes when the net spin points down was not established "
            "(paramagnetic.py's hydrogen experiment is on ferromagnetic cells). Set the reference up with "
            "the majority spin up, and flip the smaller group")
    return {"s_z": s_z, "expected_s_z": expected, "s_z_tolerance": S_Z_TOLERANCE}


def _same_cell(reference, flip, label: str) -> dict:
    from .geometry import SAME_SUPERCELL_ANG

    a, b = reference.structure, flip.structure
    if a is None or b is None:
        raise ValueError(f"{label}: the cell of the {'reference' if a is None else 'flip'} calculation is not "
                         "known (no POSCAR was read), so it cannot be checked to be the reference's cell with "
                         "one group reversed")
    if len(a) != len(b) or [s.specie.symbol for s in a] != [s.specie.symbol for s in b]:
        raise ValueError(f"{label} does not have the reference's atoms in the reference's order: a flip pair "
                         "is one cell computed twice, and the decomposition subtracts atom by atom")
    if not np.allclose(a.lattice.matrix, b.lattice.matrix, atol=SAME_SUPERCELL_ANG, rtol=0):
        raise ValueError(f"{label} is not on the reference's lattice (within {SAME_SUPERCELL_ANG} A)")
    delta = np.asarray(a.frac_coords) - np.asarray(b.frac_coords)
    delta -= np.rint(delta)
    moved = float(np.linalg.norm(delta @ np.asarray(a.lattice.matrix), axis=1).max()) if len(a) else 0.0
    if moved > SAME_SUPERCELL_ANG:
        raise ValueError(
            f"{label}: an atom sits {moved:.3g} A from its place in the reference. A flip is a single point on "
            "the reference's geometry: a relaxed flip mixes a geometry change into the difference that is "
            f"meant to isolate one group's spin (tolerance {SAME_SUPERCELL_ANG} A)")
    return {"same_atoms": True, "largest_displacement_ang": moved, "tolerance_ang": SAME_SUPERCELL_ANG}


def check_flip_pair(
    reference,
    flip,
    group: CentreGroup,
    groups: Sequence[CentreGroup],
    *,
    label: str,
    moment_tolerance_mu_b: float = MOMENT_TOLERANCE_MU_B,
) -> dict:
    """Refuse ``flip`` unless it is ``reference`` with exactly ``group``
    reversed (module docstring, "Pair checks"); the checks, as a record."""
    if flip.calc_type != "hyperfine":
        raise ValueError(f"{label} is a {flip.calc_type!r} calculation, not a hyperfine (LHYPERFINE) one")
    record = _same_cell(reference, flip, label)
    reference_moments = {i: m for g in groups for i, m in zip(g.sites, g.moments_mu_b)}
    flip_moments = _all_moments(flip)
    collapsed, changed = [], []
    largest = 0.0
    for g in groups:
        for site in g.sites:
            before = reference_moments[site]
            after = flip_moments.get(site)
            wanted = -np.sign(before) if g.name == group.name else np.sign(before)
            if after is None or np.sign(after) != wanted:
                collapsed.append((g.name, site, before, after))
                continue
            change = abs(abs(after) - abs(before))
            largest = max(largest, change)
            if change > moment_tolerance_mu_b:
                changed.append((g.name, site, before, after))
    if collapsed:
        rows = "\n".join(
            f"    group {name!r}, site {site}: {before:+.3f} muB in the reference, "
            + ("no moment reported" if after is None else f"{after:+.3f} muB here")
            + (" (should have reversed)" if name == group.name else " (should have kept its direction)")
            for name, site, before, after in collapsed)
        raise ValueError(
            f"{label} is not the reference with group {group.name!r} reversed:\n{rows}\n\n"
            "A flipped centre that fell back into the reference's direction writes a normal OUTCAR, and its "
            "coupling would be decomposed as if it had flipped. Raise the flipped centres' initial MAGMOM, or "
            "converge more conservatively (ALGO, AMIX, NELM); a missing moment usually means LORBIT was unset")
    if changed:
        rows = "\n".join(f"    group {name!r}, site {site}: |{before:+.3f}| -> |{after:+.3f}| muB"
                         for name, site, before, after in changed)
        raise ValueError(
            f"{label}: centre moments changed by more than {moment_tolerance_mu_b} muB between the reference "
            f"and the flip:\n{rows}\nThat is a different spin state, not the same centre reversed, and the "
            "difference of the two couplings would not isolate one group's spin")
    return {**record, "flipped_group": group.name, "n_reversed": len(group.sites),
            "largest_moment_change_mu_b": largest, "moment_tolerance_mu_b": moment_tolerance_mu_b}


def _unnormalised(result, include_core_polarisation: bool, nuclei: Sequence[int], label: str,
                  s_z: float) -> dict[int, float]:
    """``U_n = A_VASP,n <S_z>`` for every nucleus (module docstring)."""
    values = {}
    for n in nuclei:
        site = result.sites[n]
        if site.a_tot_mhz is None:
            raise ValueError(f"{label}: no contact coupling parsed for site {n}, which the reference has")
        a = float(site.a_tot_mhz)
        if include_core_polarisation:
            if site.a_1c_mhz is None:
                raise ValueError(f"{label}: include_core_polarisation=True but site {n} has no A_1c column")
            a += float(site.a_1c_mhz)
        values[n] = a * s_z
    return values


def decompose_couplings(
    reference,
    flips: Mapping[str, object],
    groups: Sequence[CentreGroup],
    *,
    include_core_polarisation: bool,
    moment_tolerance_mu_b: float = MOMENT_TOLERANCE_MU_B,
    max_residual_mhz: float | None = None,
    labels: Mapping[str, str] | None = None,
) -> GroupDecomposition:
    """``c_{n,g}`` for every nucleus the reference has a coupling for, from
    the reference and one flip per group but at most one (module docstring).

    ``flips``: ``{group: parsed flip calculation}``. ``labels``: how to name
    each calculation in messages and the record (``{"reference": ...,
    group: ...}``, e.g. their directories).
    """
    from .hyperfine_pathways import Pathways, check_separable, solve_pathways
    from .nmr import _resolve_s_z_cell

    labels = dict(labels or {})
    names = [g.name for g in groups]
    by_name = {g.name: g for g in groups}
    unknown = sorted(set(flips) - set(names))
    if unknown:
        raise ValueError(f"flip calculation(s) given for {unknown}, which are not groups ({names})")
    unflipped = [name for name in names if name not in flips]
    if len(unflipped) > 1:
        raise ValueError(
            f"groups {unflipped} have no flip calculation. One calculation gives each nucleus one coupling, "
            f"the sum over every group; separating {len(names)} groups needs {len(names) - 1} flip(s), one "
            "per group but one (the remainder). Give a flip directory for all but one of "
            f"{unflipped}")
    if reference.calc_type != "hyperfine":
        raise ValueError(f"{labels.get('reference', 'the reference')} is a {reference.calc_type!r} calculation, "
                         "not a hyperfine (LHYPERFINE) one")

    reference_label = labels.get("reference", "the reference calculation")
    configurations = {"reference": {"label": reference_label, "flipped": None,
                                    **_check_s_z(reference_label, _resolve_s_z_cell(reference, None), groups)}}
    pair_checks = {}
    order = [name for name in names if name in flips]
    for name in order:
        label = labels.get(name, f"the flip of group {name!r}")
        pair_checks[name] = check_flip_pair(reference, flips[name], by_name[name], groups, label=label,
                                            moment_tolerance_mu_b=moment_tolerance_mu_b)
        configurations[name] = {"label": label, "flipped": name,
                                **_check_s_z(label, _resolve_s_z_cell(flips[name], None), groups, (name,))}

    # The design: one column per group, one row per calculation, the signed
    # count of each group's centres (hyperfine_pathways.design_matrix).
    centres = [site for g in groups for site in g.sites]
    group_of = {site: g.name for g in groups for site in g.sites}
    rows = [[by_name[group_of[c]].sign for c in centres]]
    rows += [[-by_name[name].sign if group_of[c] == name else by_name[group_of[c]].sign for c in centres]
             for name in order]
    spins = np.array(rows, dtype=int)

    nuclei = [i for i, site in enumerate(reference.sites)
              if site.a_tot_mhz is not None and site.gyromagnetic_ratio_mhz_per_t]
    if not nuclei:
        raise ValueError(f"{reference_label}: no site has both a contact coupling and a gyromagnetic ratio")
    for name in order:
        for n in nuclei:
            gamma = reference.sites[n].gyromagnetic_ratio_mhz_per_t
            other = flips[name].sites[n].gyromagnetic_ratio_mhz_per_t
            if other is None or not np.isclose(float(gamma), float(other), rtol=1e-9, atol=0):
                raise ValueError(
                    f"{configurations[name]['label']}: site {n} has gyromagnetic ratio {other} MHz/T, the "
                    f"reference {gamma}: the two were run with different NGYROMAG, so their couplings are in "
                    "different units")
    measured = {"reference": _unnormalised(reference, include_core_polarisation, nuclei, reference_label,
                                           configurations["reference"]["s_z"])}
    for name in order:
        measured[name] = _unnormalised(flips[name], include_core_polarisation, nuclei,
                                       configurations[name]["label"], configurations[name]["s_z"])
    keys = ["reference", *order]

    def pathways_for(n):
        return Pathways(labels={(n, c): group_of[c] for c in centres}, names=tuple(sorted(names)),
                        classifier="centre_group")

    separability = check_separable(pathways_for(nuclei[0]), [nuclei[0]], centres, spins)
    couplings: dict[int, dict[str, float]] = {}
    largest = 0.0
    for n in nuclei:
        pathways = pathways_for(n)
        solution = solve_pathways(pathways, [n], centres, spins,
                                  {(n, k): measured[key][n] for k, key in enumerate(keys)},
                                  max_residual_mhz=max_residual_mhz)
        largest = max(largest, solution.max_abs_residual_mhz)
        # b_g: one centre at full spin S_g; c_g = n_g b_g / S_g.
        couplings[n] = {g.name: len(g.sites) * solution.constants_mhz[g.name] / g.spin for g in groups}
    return GroupDecomposition(groups=tuple(groups), couplings_mhz=couplings, configurations=configurations,
                              pair_checks=pair_checks, max_abs_residual_mhz=largest,
                              n_configurations=len(keys), separability=separability)


def _check_law(law: str) -> None:
    if law not in GROUP_LAWS:
        raise ValueError(
            f"law={law!r} cannot be used per group: a measured susceptibility or mu_eff is the whole "
            "material's, and says nothing about how it divides between groups of centres with different "
            f"S. Use one of {list(GROUP_LAWS)}")


def group_contact_shift(
    couplings_mhz: Mapping[str, float],
    group_spins: Mapping[str, float],
    *,
    gyromagnetic_ratio_mhz_per_t: float,
    g_electron: float,
    temperature_k: float,
    law: str = "curie",
    theta_k: float | None = None,
) -> dict:
    """``delta_n`` (ppm) from the groups' couplings per unit spin
    ``c_{n,g}`` (module docstring): each group's B_hf = c/(gamma/2pi) times
    its own Curie factor g_e mu_B S_g(S_g+1)/(3 k_B T) (or T - Theta),
    ``paramagnetic._curie_factor_per_tesla`` with S = S_g."""
    from .paramagnetic import _curie_factor_per_tesla

    _check_law(law)
    if temperature_k <= 0:
        raise ValueError(f"temperature_k must be positive, got {temperature_k}")
    if not gyromagnetic_ratio_mhz_per_t:
        raise ValueError("gyromagnetic_ratio_mhz_per_t is zero: an NMR-silent nucleus has no shift")
    per_group = {}
    for name, coupling in couplings_mhz.items():
        factor = _curie_factor_per_tesla(law, spin=float(group_spins[name]), g_electron=g_electron,
                                         temperature_k=temperature_k, theta_k=theta_k,
                                         chi_molar_m3_per_mol=None, mu_eff_bohr=None)
        field_t = float(coupling) / gyromagnetic_ratio_mhz_per_t
        per_group[name] = {"coupling_mhz": float(coupling), "hyperfine_field_t": field_t,
                           "curie_factor_per_tesla": factor, "contact_ppm": field_t * factor * 1e6}
    return {"contact_ppm": float(sum(v["contact_ppm"] for v in per_group.values())), "groups": per_group}


def group_site_shifts(
    reference,
    flips: Mapping[str, object] | None,
    *,
    group_spins: Mapping[str, float],
    group_sites: Mapping[str, object] | None = None,
    g_electron: float,
    temperature_k: float,
    include_core_polarisation: bool,
    orbital_shift_ppm: float,
    orbital_shift_source: str,
    law: str = "curie",
    theta_k: float | None = None,
    moment_tolerance_mu_b: float = MOMENT_TOLERANCE_MU_B,
    max_residual_mhz: float | None = None,
    labels: Mapping[str, str] | None = None,
) -> tuple[np.ndarray, list[dict | None], dict]:
    """``(shifts_ppm, per-site records, the inputs used)``, as
    ``nmr._paramagnetic_site_shifts`` gives them, by groups of centres with
    their own S and spin-flip pairs (module docstring)."""
    from .nmr import _magnetic_centres, _mixed_centres
    from .paramagnetic import total_shift

    _check_law(law)
    if reference.calc_type != "hyperfine":
        raise ValueError(
            f"paramagnetic shifts need a calc_type='hyperfine' result, got {reference.calc_type!r}: the contact "
            "term is what a paramagnetic shift is made of, and LCHIMAG does not compute it")
    groups = resolve_groups(reference, group_spins, group_sites)
    decomposition = decompose_couplings(reference, flips or {}, groups,
                                        include_core_polarisation=include_core_polarisation,
                                        moment_tolerance_mu_b=moment_tolerance_mu_b,
                                        max_residual_mhz=max_residual_mhz, labels=labels)
    spins = {g.name: g.spin for g in groups}
    shifts = np.full(len(reference.sites), np.nan)
    records: list[dict | None] = [None] * len(reference.sites)
    for n, couplings in decomposition.couplings_mhz.items():
        site = reference.sites[n]
        contact = group_contact_shift(
            couplings, spins, gyromagnetic_ratio_mhz_per_t=site.gyromagnetic_ratio_mhz_per_t,
            g_electron=g_electron, temperature_k=temperature_k, law=law, theta_k=theta_k)
        total = total_shift(_Contact(contact["contact_ppm"], law), orbital_shift_ppm=float(orbital_shift_ppm),
                            orbital_shift_source=orbital_shift_source)
        shifts[n] = total["shift_ppm"]
        records[n] = {"index": site.index, "species": site.species,
                      "couplings_per_unit_spin_mhz": {k: v["coupling_mhz"] for k, v in contact["groups"].items()},
                      "contact_ppm_by_group": {k: v["contact_ppm"] for k, v in contact["groups"].items()},
                      "contact_ppm": total["contact_ppm"], "orbital_ppm": total["orbital_ppm"],
                      "shift_ppm": total["shift_ppm"]}
    centres = _magnetic_centres(reference)
    inputs = {
        "law": law, "g_electron": g_electron, "temperature_k": temperature_k, "theta_k": theta_k,
        "spin_model": (
            "per group of centres, from spin-flip pairs: delta_n = sum_g c_{n,g} S_g(S_g+1) g_e mu_B / "
            "(3 k_B T gamma_n/2pi), c_{n,g} the group's coupling per unit spin from U_n = A_VASP <S_z> of the "
            "reference and each flip; isotropic contact only, no pseudo-contact term, Curie regime, groups "
            "uncoupled for S(S+1) (docs/paramagnetic.md)"),
        "groups": {g.name: g.as_metadata() for g in groups},
        "group_spins": spins,
        "remainder_group": next((g.name for g in groups if g.name not in (flips or {})), None),
        "couplings_per_unit_spin_mhz": {int(n): dict(c) for n, c in decomposition.couplings_mhz.items()},
        "configurations": decomposition.configurations,
        "flip_pair_checks": decomposition.pair_checks,
        "max_abs_residual_mhz": decomposition.max_abs_residual_mhz,
        "n_configurations": decomposition.n_configurations,
        "separability": decomposition.separability,
        "magnetic_centres": centres,
        "mixed_magnetic_centres": _mixed_centres(centres) or None,
        "s_z_cell": decomposition.configurations["reference"]["s_z"],
        "s_z_cell_source": "converged total magnetisation / 2",
        "n_magnetic_centres": sum(len(g.sites) for g in groups),
        "magnetic_order": (reference.metadata or {}).get("magnetic_order"),
        "include_core_polarisation": include_core_polarisation,
        "moment_tolerance_mu_b": moment_tolerance_mu_b,
        "orbital_shift_ppm": orbital_shift_ppm, "orbital_shift_source": orbital_shift_source,
        "complete": orbital_shift_source != "omitted",
    }
    return shifts, records, inputs


@dataclass(frozen=True)
class _Contact:
    """What ``paramagnetic.total_shift`` reads off a ``ContactShift``."""

    shift_ppm: float
    law: str
