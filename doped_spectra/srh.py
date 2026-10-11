"""Shockley-Read-Hall steady-state trapping: how a defect's charge states
are populated while photo-excited carriers are present, given its capture
coefficients. It supplies the populations for ``tas.
defect_transient_absorption`` (tas.py's module docstring, part 6), which
otherwise takes them as an input.

0. The model
------------
A defect has a chain of charge states. Each adjacent pair (q, q-1) is
linked by two capture processes:

- electron capture by q, taking it to q-1: rate C_n^q n per defect;
- hole capture by q-1, taking it back to q: rate C_p^(q-1) p per defect.

The capture coefficients C (cm^3/s) are inputs, from ``nonrad`` or
``CarrierCapture.jl``. Nothing here computes them.

A chain whose only transitions are between adjacent states is a
birth-death process, so its stationary populations follow from one ratio
per link::

    N_(q-1) / N_q = C_n^q n / (C_p^(q-1) p)

For two states that is the textbook deep-level SRH occupancy,
f = C_n n / (C_n n + C_p p). Net electron capture across a link equals
net hole capture across it in the steady state. The sum over links is the
recombination rate through the defect, R, recorded as
``recombination_rate_cm3_s``. For two states it is
N_X C_n C_p n p / (C_n n + C_p p).

1. Self-consistency with the carriers
-------------------------------------
The defect's populations set how many carriers it holds, and so the free
densities, which in turn set its populations. The bookkeeping is the one
``tas.defect_transient_absorption`` uses. With the pump off, every defect
sits in ``dark_charge``. Relative to that, a defect k states above has
captured k holes, and k below, k electrons. Out of the carrier_density P
pairs still present::

    n = P - N_X T_e(n / p),    p = P - N_X T_h(n / p)

T_e and T_h are the electrons and holes held per defect.

Because the populations depend on n and p only through their ratio, this
is one equation in u = ln(n / p):

    phi(u) = ln n(u) - ln p(u) - u = 0

phi falls strictly as u rises: T_e grows with u and T_h shrinks, so n
falls and p rises. It runs from +inf, where p reaches 0, to -inf, where n
does. So the root is unique, and brentq on u always finds it.

2. What it assumes
------------------
- **Capture only, unless there is a dark Fermi level.** Without one,
  this is the deep-level limit: the emission terms C_n n_1 and C_p p_1 are
  negligible next to C_n n and C_p p. The TAS host's dark state then has
  no free carriers (a full valence band and an empty conduction band),
  and that is only self-consistent for deep levels.
  Given the transition levels, ``thermal_densities`` (from
  ``tas.thermal_emission_densities``, on the host's own states) turns
  that assumption into a check. It warns wherever n_1 or p_1 reaches 10%
  of the free density it competes with. With a dark Fermi level, emission
  is included instead (part 3), and its rates come from the dark state.
- **Traps in quasi-steady state with the free carriers.** Trapping is
  fast next to the decay of the pair population P. The recorded
  ``pair_lifetime_s``, P / R, says how fast P itself is falling. A
  snapshot at a delay much longer than that is outside the model.
- **Adjacent charge states only.** A capture changes the charge by one.

3. Thermal emission, with a dark Fermi level
--------------------------------------------
Emission needs a dark state that has carriers to emit into.

- **The dark state.** At a dark Fermi level E_F (an input: doped's
  equilibrium Fermi level, say, placed on the host's energy scale), the
  host holds background densities n_0 and p_0 on its own states
  (``tas.dark_carrier_densities``). The defect's charge states are spread
  in thermodynamic equilibrium (``equilibrium_populations``)::

      N_(q-1) / N_q = exp((E_F - eps(q/q-1)) / kT)

  This is doped's own charge-state ratio at E_F, with degeneracy factors
  taken as 1. ``from_doped.dark_defect_state`` gives the distribution
  with them, from doped itself, and detailed balance carries them into
  the emission rates.
- **Emission rates, by detailed balance with the dark state.** Electron
  emission from q-1 is C_n^q n_1, and hole emission from q is C_p^(q-1)
  p_1. In the dark, each capture is balanced by its own reverse emission,
  which fixes both (``detailed_balance_densities``)::

      n_1 = n_0 N_q / N_(q-1),    p_1 = p_0 N_(q-1) / N_q

  With the equilibrium populations, n_1 = n_0 exp((eps - E_F) / kT). In a
  non-degenerate host that is the textbook n_1: the density with the
  Fermi level at the level, whatever E_F is.
  ``tas.thermal_emission_densities`` computes that density on the host's
  states, and the tests check that the two agree. Each link's ratio
  becomes::

      N_(q-1) / N_q = (C_n^q n + C_p^(q-1) p_1) / (C_p^(q-1) p + C_n^q n_1)

  So the dark state is the steady state with no pump, and the
  recombination rate vanishes there, by construction rather than to
  within the host's statistics. Near a band edge the host is degenerate,
  and one rate constant per carrier no longer describes capture from it;
  ``tas.dark_carrier_densities`` warns when the dark host is.
- **The pump,** with P pairs, adds to the background: n = n_0 + P - N_X
  e and p = p_0 + P - N_X h.
- **Captured carriers** are taken along the chain, since a dark state
  spread over several charges has no single "dark charge" to count from.
  Across each link, the net population that moved below it captured that
  many electrons, and the net that moved above it that many holes
  (``captured_carriers``). This is the one minimal decomposition a chain
  allows. With a single dark state it is the rule of part 1.
- **The solve.** With emission, the populations depend on n and p
  separately, not only on n/p. The solve is two nested brentq calls in
  (ln n, ln p). The inner one is monotone in n; the outer one runs from
  "no free holes" to "all of them", with a sign change guaranteed at the
  ends.

4. Several defect species
-------------------------
Defects of several kinds in one sample share the free carriers. Each
species follows the same n and p, and what any of them holds is gone
from the bands for all of them (``shared_steady_state_trapping``, with
one ``DefectSpecies`` each)::

    n = n_0 + P - sum_X N_X e_X,    p = p_0 + P - sum_X N_X h_X

Each species keeps its own chain, dark state and coefficients, and the
solve is the one for a single species with sums in it:

- **Capture only:** every species still depends on n/p alone, so it is
  still one monotone equation in ln(n/p).
- **With emission:** the nested solve in (ln n, ln p).

The species must all be capture only, or all have a dark distribution at
the one dark Fermi level. A plentiful species that captures fast starves
the others, which then see far fewer carriers than they would alone.
``steady_state_trapping`` is this with one species.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from math import fsum
from typing import Sequence

import numpy as np

__all__ = [
    "DefectSpecies",
    "SharedTrappingState",
    "TrappingSteadyState",
    "captured_carriers",
    "chain_populations",
    "detailed_balance_densities",
    "equilibrium_populations",
    "shared_steady_state_trapping",
    "steady_state_trapping",
]

# Above this, thermal emission competes with capture on a link, and the
# capture-only steady state is not the right one (module docstring, part 2).
_EMISSION_WARNING = 0.1


@dataclass
class TrappingSteadyState:
    """The defect's populations and the carriers left in the bands, in the
    SRH steady state (module docstring)."""

    populations: dict[int, float]  # fraction of the defects in each charge state
    defect_concentration_cm3: float
    dark_charge: int | None  # None: a distribution, in dark_populations
    carrier_density_cm3: float  # the pairs P, free and captured together
    free_electron_density_cm3: float
    free_hole_density_cm3: float
    electrons_captured_cm3: float
    holes_captured_cm3: float
    recombination_rate_cm3_s: float
    pair_lifetime_s: float | None  # P / R: how fast P itself decays
    metadata: dict = field(default_factory=dict)
    # With a dark Fermi level (module docstring, part 3), the dark state is a
    # distribution and the bands hold background carriers.
    dark_populations: dict[int, float] | None = None  # None: all in dark_charge
    dark_electron_density_cm3: float = 0.0
    dark_hole_density_cm3: float = 0.0
    emission: bool = False

    def dark_distribution(self) -> dict[int, float]:
        """The dark fractions: the distribution, or all in ``dark_charge``."""
        if self.dark_populations is not None:
            return dict(self.dark_populations)
        return {q: float(q == self.dark_charge) for q in self.populations}

    def summary(self) -> dict:
        """JSON-ready record, for a spectrum's metadata."""
        label = _charge_label
        return {
            "populations_from": "srh_steady_state",
            "thermal_emission": self.emission,
            "populations": {label(q): f for q, f in sorted(self.populations.items())},
            "dark_populations": {label(q): f for q, f in sorted(self.dark_distribution().items())},
            "free_electron_density_cm-3": self.free_electron_density_cm3,
            "free_hole_density_cm-3": self.free_hole_density_cm3,
            "dark_electron_density_cm-3": self.dark_electron_density_cm3,
            "dark_hole_density_cm-3": self.dark_hole_density_cm3,
            "recombination_rate_cm-3_s-1": self.recombination_rate_cm3_s,
            "pair_lifetime_s": self.pair_lifetime_s,
            **self.metadata,
        }


def _charge_label(charge: int) -> str:
    return "0" if charge == 0 else f"{charge:+d}"


def _chain(electron_capture: dict, hole_capture: dict, dark_charge: int | None = None) -> list[int]:
    """The charge states the coefficients link, highest first, after
    checking each link has both coefficients, positive, and that the chain
    is contiguous and contains ``dark_charge`` (when one is given)."""
    electron_capture = {int(q): float(c) for q, c in electron_capture.items()}
    hole_capture = {int(q): float(c) for q, c in hole_capture.items()}
    uppers = set(electron_capture) | {q + 1 for q in hole_capture}
    if not uppers:
        raise ValueError("No capture coefficients given")
    for upper in sorted(uppers, reverse=True):
        cn, cp = electron_capture.get(upper), hole_capture.get(upper - 1)
        pair = f"({_charge_label(upper)}/{_charge_label(upper - 1)})"
        if cn is None or cp is None:
            raise ValueError(
                f"The {pair} link needs both coefficients: electron capture by "
                f"{_charge_label(upper)} and hole capture by {_charge_label(upper - 1)}. "
                "Without one of them it is not a steady state but a one-way trap; "
                "give the missing process a small positive value to make it "
                "negligible rather than absent."
            )
        if not (cn > 0 and cp > 0):
            raise ValueError(f"Capture coefficients must be positive (cm^3/s); {pair} has C_n={cn}, C_p={cp}")
    states = sorted(uppers | {q - 1 for q in uppers}, reverse=True)
    unlinked = [q for q in states[:-1] if q not in uppers]
    if states != list(range(states[0], states[-1] - 1, -1)) or unlinked:
        raise ValueError(
            f"The capture coefficients do not link one chain of charge states: {states}"
            + (f", with no link below {', '.join(_charge_label(q) for q in unlinked)}" if unlinked else "")
        )
    if dark_charge is not None and dark_charge not in states:
        raise ValueError(f"dark_charge {dark_charge} is not in the chain the coefficients link: {states}")
    return states


def _boltzmann_eV_per_K() -> float:
    from scipy.constants import physical_constants

    return physical_constants["Boltzmann constant in eV/K"][0]


def equilibrium_populations(
    transition_levels: dict[int, float], fermi_level: float, temperature: float
) -> dict[int, float]:
    """A defect's charge states in thermal equilibrium at Fermi level
    ``fermi_level``: N_(q-1)/N_q = exp((E_F - eps(q/q-1)) / kT), with
    degeneracy factors taken as 1 (module docstring, part 3).

    ``transition_levels[q]`` is the (q/q-1) level. The levels and the Fermi
    level are both in eV above the same VBM (the host's, on its energy
    scale), and must link one contiguous chain.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be positive (K), got {temperature}")
    levels = {int(q): float(e) for q, e in transition_levels.items()}
    if not levels:
        raise ValueError("No transition levels given")
    uppers = sorted(levels, reverse=True)
    if uppers != list(range(uppers[0], uppers[-1] - 1, -1)):
        raise ValueError(f"The transition levels do not link one chain of charge states: {uppers}")
    kT = _boltzmann_eV_per_K() * temperature
    states = uppers + [uppers[-1] - 1]
    logs = [0.0]
    for upper in uppers:
        logs.append(logs[-1] + (fermi_level - levels[upper]) / kT)
    logs = np.array(logs)
    weights = np.exp(logs - logs.max())
    weights /= weights.sum()
    return {q: float(w) for q, w in zip(states, weights)}


def captured_carriers(dark: dict[int, float], light: dict[int, float]) -> tuple[float, float]:
    """``(electrons, holes)`` per defect that going from the ``dark``
    fractions to the ``light`` ones took from the bands.

    Across each link of the chain, the net population that moved below it
    captured that many electrons, and the net that moved above it that many
    holes (module docstring, part 3). With one dark state this is the rule
    "k states below captured k electrons, k above k holes".
    """
    states = set(dark) | set(light)
    chain = range(min(states), max(states) + 1)
    d = [float(dark.get(q, 0.0)) for q in chain]
    f = [float(light.get(q, 0.0)) for q in chain]
    electrons = holes = 0.0
    for k in range(1, len(chain)):  # the link between chain[k] and chain[k - 1]
        below = (fsum(f[:k]), fsum(d[:k]))
        above = (fsum(f[k:]), fsum(d[k:]))
        # The same net move, counted on the side holding less population,
        # which rounds least: a single dark state then gives its exact rule.
        moved = below[0] - below[1] if sum(below) <= sum(above) else above[1] - above[0]
        if moved > 0:
            electrons += moved
        else:
            holes -= moved
    return electrons, holes


def chain_populations(
    electron_capture: dict[int, float],
    hole_capture: dict[int, float],
    electron_density: float,
    hole_density: float,
    *,
    dark_charge: int | None = None,
    thermal_densities: dict[int, tuple[float, float]] | None = None,
) -> dict[int, float]:
    """The stationary fractions of a defect's charge states at free densities
    n and p (cm^-3). Capture only (module docstring, part 0), or with
    emission when ``thermal_densities`` gives each link's (n_1, p_1) (part
    3).

    ``electron_capture[q]`` is C_n for q -> q-1, and ``hole_capture[q]`` is
    C_p for q -> q+1, both in cm^3/s.
    """
    if not (electron_density > 0 and hole_density > 0):
        raise ValueError(
            "chain_populations needs both free densities positive; with no carriers of "
            f"one kind the chain has no steady state (n={electron_density}, p={hole_density})"
        )
    electron_capture = {int(q): float(c) for q, c in electron_capture.items()}
    hole_capture = {int(q): float(c) for q, c in hole_capture.items()}
    states = _chain(electron_capture, hole_capture, dark_charge)
    return _populations(states, electron_capture, hole_capture, np.log(electron_density),
                        np.log(hole_density), _checked_thermal(thermal_densities, states))


def _checked_thermal(thermal_densities, states: list[int]):
    if thermal_densities is None:
        return None
    thermal = {int(q): (float(n1), float(p1)) for q, (n1, p1) in thermal_densities.items()}
    missing = [q for q in states[:-1] if q not in thermal]
    if missing:
        raise ValueError(
            "thermal_densities has no (n_1, p_1) for the link(s) below "
            + ", ".join(_charge_label(q) for q in missing)
        )
    return thermal


def _populations(states: list[int], electron_capture: dict, hole_capture: dict,
                 log_n: float, log_p: float, thermal: dict | None = None) -> dict[int, float]:
    """Stationary fractions at ln n = ``log_n``, ln p = ``log_p``, in log
    space, so that extreme densities neither overflow nor divide 0 by 0.
    Capture only depends on n/p alone, so it may be called with ln p = 0 and
    ln n = ln(n/p)."""
    logs = [0.0]
    for upper in states[:-1]:
        cn, cp = electron_capture[upper], hole_capture[upper - 1]
        n1, p1 = thermal[upper] if thermal else (0.0, 0.0)
        log_down = np.logaddexp(np.log(cn) + log_n, np.log(cp * p1) if p1 > 0 else -np.inf)
        log_up = np.logaddexp(np.log(cp) + log_p, np.log(cn * n1) if n1 > 0 else -np.inf)
        logs.append(logs[-1] + log_down - log_up)
    logs = np.array(logs)
    weights = np.exp(logs - logs.max())
    weights /= weights.sum()
    return {q: float(w) for q, w in zip(states, weights)}


def steady_state_trapping(
    defect_concentration: float,
    dark: int | dict[int, float],
    carrier_density: float,
    electron_capture: dict[int, float],
    hole_capture: dict[int, float],
    *,
    thermal_densities: dict[int, tuple[float, float]] | None = None,
    background: tuple[float, float] | None = None,
) -> TrappingSteadyState:
    """The SRH steady state of a defect at ``defect_concentration`` (cm^-3)
    sharing ``carrier_density`` photo-excited pairs (cm^-3) with the bands:
    its populations, and the free densities they leave (module docstring,
    parts 0-1, and 3 with emission).

    Parameters
    ----------
    dark
        The dark state. Either a charge state, with every defect in it (the
        capture-only case), or ``{q: fraction}``: a distribution over the
        whole chain, ``equilibrium_populations`` at the dark Fermi level.
        A distribution goes with ``background``, since only emission
        sustains one, and emission needs one: its rates come from detailed
        balance with it.
    electron_capture, hole_capture
        ``{q: C}`` in cm^3/s. ``electron_capture[q]`` is capture of an
        electron by state q (q -> q-1). ``hole_capture[q]`` is capture of a
        hole by state q (q -> q+1). Every link of the chain needs both.
    thermal_densities
        ``{q: (n_1, p_1)}`` for the (q/q-1) link, from ``tas.
        thermal_emission_densities``: the capture-only check, which warns
        where emission would compete with capture (part 2). Not with
        ``background``, which takes the emission rates from the dark state
        instead.
    background
        ``(n_0, p_0)``: the dark free densities at the dark Fermi level,
        from ``tas.dark_carrier_densities``. Giving it switches thermal
        emission on (part 3).

    Returns
    -------
    ``TrappingSteadyState``. Pass it to ``tas.defect_transient_absorption``
    as ``light_populations``.
    """
    if defect_concentration <= 0:
        raise ValueError(f"defect_concentration must be positive (cm^-3), got {defect_concentration}")
    shared = shared_steady_state_trapping(
        [DefectSpecies("defect", defect_concentration, dark, electron_capture, hole_capture, thermal_densities)],
        carrier_density, background=background, _stacklevel=4,
    )
    return shared.species["defect"]


@dataclass
class DefectSpecies:
    """One defect species, to share the carriers with others in
    ``shared_steady_state_trapping`` or ``kinetics.pump_probe_kinetics``
    (module docstring, part 4). The fields are ``steady_state_trapping``'s
    arguments for one defect; ``name`` keeps the species apart."""

    name: str
    concentration_cm3: float
    dark: int | dict[int, float]
    electron_capture: dict[int, float]
    hole_capture: dict[int, float]
    thermal_densities: dict[int, tuple[float, float]] | None = None  # the capture-only check


@dataclass
class SharedTrappingState:
    """Several defect species in one SRH steady state, sharing the free
    carriers (module docstring, part 4). Each species' own state is in
    ``species``, with the shared free densities and its own populations,
    captured carriers and recombination rate."""

    species: dict[str, TrappingSteadyState]
    carrier_density_cm3: float
    free_electron_density_cm3: float
    free_hole_density_cm3: float
    recombination_rate_cm3_s: float  # through all of them
    pair_lifetime_s: float | None
    dark_electron_density_cm3: float = 0.0
    dark_hole_density_cm3: float = 0.0
    emission: bool = False
    metadata: dict = field(default_factory=dict)

    def summary(self) -> dict:
        """JSON-ready record, for a spectrum's metadata."""
        return {
            "populations_from": "srh_steady_state",
            "thermal_emission": self.emission,
            "free_electron_density_cm-3": self.free_electron_density_cm3,
            "free_hole_density_cm-3": self.free_hole_density_cm3,
            "dark_electron_density_cm-3": self.dark_electron_density_cm3,
            "dark_hole_density_cm-3": self.dark_hole_density_cm3,
            "recombination_rate_cm-3_s-1": self.recombination_rate_cm3_s,
            "pair_lifetime_s": self.pair_lifetime_s,
            "defects": {name: state.summary() for name, state in self.species.items()},
            **self.metadata,
        }


@dataclass
class _Species:
    """A ``DefectSpecies``, checked and ready to solve: its chain, its dark
    fractions over it, and its emission densities (None: capture only)."""

    name: str
    n_x: float
    states: list[int]
    electron_capture: dict[int, float]
    hole_capture: dict[int, float]
    dark: dict[int, float]
    dark_charge: int | None
    thermal: dict[int, tuple[float, float]] | None
    check: dict | None
    record: dict


def _prepare(species: DefectSpecies, background: tuple[float, float] | None) -> _Species:
    n_x = float(species.concentration_cm3)
    if not n_x > 0:
        raise ValueError(f"The concentration of {species.name} must be positive (cm^-3), got {species.concentration_cm3}")
    electron_capture = {int(q): float(c) for q, c in (species.electron_capture or {}).items()}
    hole_capture = {int(q): float(c) for q, c in (species.hole_capture or {}).items()}
    dark = species.dark
    record = {
        "electron_capture_cm3_s": {_charge_label(q): c for q, c in sorted(electron_capture.items())},
        "hole_capture_cm3_s": {_charge_label(q): c for q, c in sorted(hole_capture.items())},
    }
    if background is not None:
        if species.thermal_densities is not None:
            raise ValueError(
                "thermal_densities is the capture-only check (srh.py's module docstring, part "
                "2). With background, the emission rates come from detailed balance with the "
                "dark state instead (part 3), so leave thermal_densities out."
            )
        if not isinstance(dark, dict):
            raise ValueError(
                "Thermal emission takes its rates from detailed balance with the dark state, so "
                "it needs that state as a distribution over the chain: equilibrium_populations "
                "at the dark Fermi level (srh.py's module docstring, part 3), not one charge state"
            )
        fractions = {int(q): float(f) for q, f in dark.items()}
        if any(f < 0 for f in fractions.values()) or abs(sum(fractions.values()) - 1.0) > 1e-9:
            raise ValueError(f"The dark populations must be fractions summing to 1, got {dark}")
        states = _chain(electron_capture, hole_capture)
        extra = set(fractions) - set(states)
        if extra:
            raise ValueError(f"The dark populations include charge states the chain does not: {sorted(extra)}")
        dark_full = {q: fractions.get(q, 0.0) for q in states}
        thermal = detailed_balance_densities(dark_full, background)
        record.update({"thermal_densities_from": "detailed_balance",
                       "thermal_densities_cm-3": {_charge_label(q): [n1, p1] for q, (n1, p1) in sorted(thermal.items())}})
        return _Species(species.name, n_x, states, electron_capture, hole_capture, dark_full, None, thermal, None, record)
    if isinstance(dark, dict):
        raise ValueError(
            "A dark state spread over several charge states only exists with thermal "
            "emission: give background, the dark free densities (srh.py's module "
            "docstring, part 3), or a single dark charge state"
        )
    dark_charge = int(dark)
    states = _chain(electron_capture, hole_capture, dark_charge)
    check = species.thermal_densities
    record["thermal_densities_cm-3"] = (
        {_charge_label(int(q)): [float(v) for v in pair] for q, pair in sorted(check.items())} if check else None
    )
    return _Species(species.name, n_x, states, electron_capture, hole_capture,
                    {q: float(q == dark_charge) for q in states}, dark_charge, None, check, record)


def shared_steady_state_trapping(
    species: Sequence[DefectSpecies],
    carrier_density: float,
    *,
    background: tuple[float, float] | None = None,
    _stacklevel: int = 2,
) -> SharedTrappingState:
    """The SRH steady state of several defect species sharing
    ``carrier_density`` pairs (cm^-3) with the bands (module docstring,
    part 4): each one's populations, and the free densities they leave
    together.

    Every species is as ``steady_state_trapping`` takes one: all capture
    only (one dark charge state each, no ``background``), or all with
    thermal emission (dark distributions at one dark Fermi level, and its
    ``background``). The species need distinct names.
    """
    if carrier_density < 0:
        raise ValueError(f"carrier_density must be non-negative (cm^-3), got {carrier_density}")
    species = list(species)
    if not species:
        raise ValueError("No defect species given")
    names = [sp.name for sp in species]
    if len(set(names)) != len(names):
        raise ValueError(f"The defect species need distinct names, got {names}")
    if background is not None:
        n0, p0 = (float(v) for v in background)
        if n0 < 0 or p0 < 0:
            raise ValueError(f"background densities must be non-negative, got n_0={n0}, p_0={p0}")
        background = (n0, p0)
    prepared = [_prepare(sp, background) for sp in species]
    pairs = float(carrier_density)
    if background is None:
        return _capture_only(prepared, pairs, _stacklevel + 1)
    return _with_emission(prepared, pairs, background)


def _sum_captured(prepared: list[_Species], populations: list[dict]) -> tuple[float, float]:
    """Electrons and holes per cm^3 all species hold beyond their dark states."""
    electrons = holes = 0.0
    for sp, pops in zip(prepared, populations):
        e, h = captured_carriers(sp.dark, pops)
        electrons += sp.n_x * e
        holes += sp.n_x * h
    return electrons, holes


def _shared_state(prepared: list[_Species], populations: list[dict], pairs: float, n: float, p: float,
                  recombination: list[float], background: tuple[float, float] | None) -> SharedTrappingState:
    total = float(sum(recombination))
    lifetime = pairs / total if total > 0 and pairs > 0 else None
    n0, p0 = background if background is not None else (0.0, 0.0)
    names = [sp.name for sp in prepared]
    states = {}
    for sp, pops, rate in zip(prepared, populations, recombination):
        electrons, holes = captured_carriers(sp.dark, pops)
        record = dict(sp.record)
        if len(prepared) > 1:
            record["shared_with"] = [name for name in names if name != sp.name]
        states[sp.name] = TrappingSteadyState(
            populations=pops,
            defect_concentration_cm3=sp.n_x,
            dark_charge=sp.dark_charge,
            carrier_density_cm3=pairs,
            free_electron_density_cm3=float(n),
            free_hole_density_cm3=float(p),
            electrons_captured_cm3=sp.n_x * electrons,
            holes_captured_cm3=sp.n_x * holes,
            recombination_rate_cm3_s=float(rate),
            pair_lifetime_s=lifetime,
            metadata=record,
            dark_populations=dict(sp.dark) if background is not None else None,
            dark_electron_density_cm3=n0,
            dark_hole_density_cm3=p0,
            emission=background is not None,
        )
    return SharedTrappingState(
        species=states, carrier_density_cm3=pairs, free_electron_density_cm3=float(n),
        free_hole_density_cm3=float(p), recombination_rate_cm3_s=total, pair_lifetime_s=lifetime,
        dark_electron_density_cm3=n0, dark_hole_density_cm3=p0, emission=background is not None,
    )


def _capture_only(prepared: list[_Species], pairs: float, stacklevel: int) -> SharedTrappingState:
    """Capture only (module docstring, parts 1 and 4): every species'
    populations depend on n/p alone, so the shared solve is still one
    monotone equation in u = ln(n/p)."""
    from scipy.optimize import brentq

    if pairs == 0:
        # No pairs, nothing to capture: the dark states, as tas.py assumes.
        populations = [dict(sp.dark) for sp in prepared]
        return _shared_state(prepared, populations, 0.0, 0.0, 0.0, [0.0] * len(prepared), None)
    total = sum(sp.n_x for sp in prepared)

    def free(u: float) -> tuple[float, float, list]:
        populations = [_populations(sp.states, sp.electron_capture, sp.hole_capture, u, 0.0) for sp in prepared]
        electrons, holes = _sum_captured(prepared, populations)
        return pairs - electrons, pairs - holes, populations

    def phi(u: float) -> float:
        n, p, _ = free(u)
        if n <= 0 and p <= 0:
            raise ValueError(
                f"{total:.3g} cm^-3 of these defects hold more carriers than the {pairs:.3g} "
                "cm^-3 pairs the pump made, for any split between electrons and holes"
            )
        if p <= 0:
            return 1e300
        if n <= 0:
            return -1e300
        return float(np.log(n) - np.log(p) - u)

    lo, hi = -50.0, 50.0
    while phi(lo) <= 0:
        lo *= 2.0
        if lo < -5000:
            raise RuntimeError("No lower bracket for the SRH steady state")
    while phi(hi) >= 0:
        hi *= 2.0
        if hi > 5000:
            raise RuntimeError("No upper bracket for the SRH steady state")
    u = brentq(phi, lo, hi, xtol=1e-13, maxiter=500)
    n, p, populations = free(u)
    recombination = [sp.n_x * sum(pops[upper] * sp.electron_capture[upper] * n for upper in sp.states[:-1])
                     for sp, pops in zip(prepared, populations)]
    for sp in prepared:
        if sp.check:
            _warn_where_emission_matters(sp.check, sp.states, n, p, stacklevel=stacklevel)
    return _shared_state(prepared, populations, pairs, n, p, recombination, None)


def detailed_balance_densities(
    dark: dict[int, float], background: tuple[float, float]
) -> dict[int, tuple[float, float]]:
    """``{q: (n_1, p_1)}`` for each (q/q-1) link of the chain ``dark``
    spans: the densities at which thermal emission balances capture in the
    dark state, n_1 = n_0 N_q / N_(q-1) and p_1 = p_0 N_(q-1) / N_q (module
    docstring, part 3).

    ``dark`` is the dark distribution, ``equilibrium_populations`` at the
    dark Fermi level, and ``background`` the ``(n_0, p_0)`` the host holds
    there (``tas.dark_carrier_densities``). Every state of the chain needs a
    dark population, or its links have no balance to take the rates from.
    """
    n0, p0 = (float(v) for v in background)
    if n0 < 0 or p0 < 0:
        raise ValueError(f"background densities must be non-negative, got n_0={n0}, p_0={p0}")
    fractions = {int(q): float(f) for q, f in dark.items()}
    states = sorted(fractions, reverse=True)
    if not states or states != list(range(states[0], states[-1] - 1, -1)):
        raise ValueError(f"The dark populations do not cover one chain of charge states: {states}")
    empty = [q for q in states if not fractions[q] > 0]
    if empty and len(states) > 1:
        raise ValueError(
            "The dark state has no population in charge state(s) "
            + ", ".join(_charge_label(q) for q in empty)
            + ", so detailed balance cannot fix the emission rates of the links they "
            "join. Give the full equilibrium distribution (srh.equilibrium_populations), "
            "which populates every state of the chain."
        )
    return {upper: (n0 * fractions[upper] / fractions[upper - 1], p0 * fractions[upper - 1] / fractions[upper])
            for upper in states[:-1]}


# How far below the most free carriers there can be the solve looks, in
# ln units: e^-80 of it is 1e-35 relative, zero for any purpose here.
_LOG_SPAN = 80.0
# And how far above: exp(ln x) can round a unit below x, which would leave a
# density that no defect takes from just short of the bracket's end.
_LOG_ROUNDING = 1e-9


def _with_emission(prepared: list[_Species], pairs: float, background: tuple[float, float]) -> SharedTrappingState:
    """The steady state with thermal emission and background carriers
    (module docstring, parts 3 and 4)."""
    from scipy.optimize import brentq

    n0, p0 = background
    n_cap, p_cap = n0 + pairs, p0 + pairs
    if not (n_cap > 0 and p_cap > 0):
        raise ValueError(
            f"With n_0={n0:.3g}, p_0={p0:.3g} and {pairs:.3g} pairs there are no carriers of one "
            "kind at all, so the chain has no steady state"
        )
    total = sum(sp.n_x for sp in prepared)

    def state(log_n: float, log_p: float) -> tuple[list, float, float]:
        populations = [_populations(sp.states, sp.electron_capture, sp.hole_capture, log_n, log_p, sp.thermal)
                       for sp in prepared]
        electrons, holes = _sum_captured(prepared, populations)
        return populations, electrons, holes

    def electrons_left(log_n: float, log_p: float) -> float:
        _, electrons, _ = state(log_n, log_p)
        return np.exp(log_n) - (n_cap - electrons)

    def solve_n(log_p: float) -> float:
        lo, hi = np.log(n_cap) - _LOG_SPAN, np.log(n_cap) + _LOG_ROUNDING
        if electrons_left(lo, log_p) >= 0:
            return lo  # the defects would take every free electron: n pinned at ~0
        return brentq(electrons_left, lo, hi, args=(log_p,), xtol=1e-13, maxiter=500)

    def holes_left(log_p: float) -> float:
        _, _, holes = state(solve_n(log_p), log_p)
        return np.exp(log_p) - (p_cap - holes)

    lo_p, hi_p = np.log(p_cap) - _LOG_SPAN, np.log(p_cap) + _LOG_ROUNDING
    if holes_left(lo_p) >= 0:
        raise ValueError(
            f"{total:.3g} cm^-3 of these defects would hold more holes than the {p_cap:.3g} "
            "cm^-3 the bands have, even with none left free"
        )
    log_p = brentq(holes_left, lo_p, hi_p, xtol=1e-13, maxiter=500)
    log_n = solve_n(log_p)
    populations, electrons, holes = state(log_n, log_p)
    n, p = float(np.exp(log_n)), float(np.exp(log_p))
    if abs(n - (n_cap - electrons)) > 1e-6 * n_cap:
        raise ValueError(
            f"{total:.3g} cm^-3 of these defects would hold more electrons than the {n_cap:.3g} "
            "cm^-3 the bands have, even with none left free"
        )
    recombination = [
        sp.n_x * sum(pops[upper] * sp.electron_capture[upper] * n
                     - pops[upper - 1] * sp.electron_capture[upper] * sp.thermal[upper][0]
                     for upper in sp.states[:-1])
        for sp, pops in zip(prepared, populations)
    ]
    return _shared_state(prepared, populations, pairs, n, p, recombination, background)


def _warn_where_emission_matters(thermal_densities: dict, states: list[int], n: float, p: float,
                                 stacklevel: int = 3) -> None:
    for upper in states[:-1]:
        if upper not in thermal_densities:
            continue
        n1, p1 = thermal_densities[upper]
        worst = max(n1 / n, p1 / p)
        if worst > _EMISSION_WARNING:
            warnings.warn(
                f"srh.steady_state_trapping: at the ({_charge_label(upper)}/{_charge_label(upper - 1)}) "
                f"level, thermal emission reaches {worst:.2g}x the capture it competes with "
                f"(n_1 = {n1:.3g}, p_1 = {p1:.3g} against n = {n:.3g}, p = {p:.3g} cm^-3). "
                "This steady state is capture-only, the deep-level limit (srh.py, part 2), "
                "and this level is too shallow for it at this temperature. Give the dark "
                "Fermi level, and emission is included (part 3).",
                stacklevel=stacklevel,
            )
