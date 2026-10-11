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
- **Capture only, no thermal emission.** This is the deep-level limit:
  the emission terms C_n n_1 and C_p p_1 are negligible next to C_n n and
  C_p p. The TAS host's dark state has no free carriers (a full valence
  band and an empty conduction band), and that is only self-consistent
  for deep levels. Including emission properly needs the dark Fermi level
  and its background carriers, from doped's thermodynamics, which comes
  later.
  Given the transition levels, ``thermal_densities`` (from
  ``tas.thermal_emission_densities``, on the host's own states) turns
  that assumption into a check. It warns wherever n_1 or p_1 reaches 10%
  of the free density it competes with.
- **Traps in quasi-steady state with the free carriers.** Trapping is
  fast next to the decay of the pair population P. The recorded
  ``pair_lifetime_s``, P / R, says how fast P itself is falling. A
  snapshot at a delay much longer than that is outside the model.
- **Adjacent charge states only.** A capture changes the charge by one.
  Degeneracy factors play no part, since they enter only through emission.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

__all__ = ["TrappingSteadyState", "chain_populations", "steady_state_trapping"]

# Above this, thermal emission competes with capture on a link, and the
# capture-only steady state is not the right one (module docstring, part 2).
_EMISSION_WARNING = 0.1


@dataclass
class TrappingSteadyState:
    """The defect's populations and the carriers left in the bands, in the
    SRH steady state (module docstring)."""

    populations: dict[int, float]  # fraction of the defects in each charge state
    defect_concentration_cm3: float
    dark_charge: int
    carrier_density_cm3: float  # the pairs P, free and captured together
    free_electron_density_cm3: float
    free_hole_density_cm3: float
    electrons_captured_cm3: float
    holes_captured_cm3: float
    recombination_rate_cm3_s: float
    pair_lifetime_s: float | None  # P / R: how fast P itself decays
    metadata: dict = field(default_factory=dict)

    def summary(self) -> dict:
        """JSON-ready record, for a spectrum's metadata."""
        label = _charge_label
        return {
            "populations_from": "srh_steady_state",
            "populations": {label(q): f for q, f in sorted(self.populations.items())},
            "free_electron_density_cm-3": self.free_electron_density_cm3,
            "free_hole_density_cm-3": self.free_hole_density_cm3,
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


def chain_populations(
    electron_capture: dict[int, float],
    hole_capture: dict[int, float],
    electron_density: float,
    hole_density: float,
    *,
    dark_charge: int | None = None,
) -> dict[int, float]:
    """The stationary fractions of a defect's charge states at free densities
    n and p (cm^-3), capture only (module docstring, part 0).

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
    return _populations(states, electron_capture, hole_capture, np.log(electron_density / hole_density))


def _populations(states: list[int], electron_capture: dict, hole_capture: dict, log_ratio: float) -> dict[int, float]:
    """Stationary fractions at ln(n / p) = ``log_ratio``, in log space, so
    that extreme ratios neither overflow nor divide 0 by 0."""
    logs = [0.0]
    for upper in states[:-1]:
        logs.append(logs[-1] + np.log(electron_capture[upper]) - np.log(hole_capture[upper - 1]) + log_ratio)
    logs = np.array(logs)
    weights = np.exp(logs - logs.max())
    weights /= weights.sum()
    return {q: float(w) for q, w in zip(states, weights)}


def _held(populations: dict[int, float], dark_charge: int) -> tuple[float, float]:
    """Electrons and holes held per defect, relative to the dark state."""
    electrons = sum((dark_charge - q) * f for q, f in populations.items() if q < dark_charge)
    holes = sum((q - dark_charge) * f for q, f in populations.items() if q > dark_charge)
    return electrons, holes


def steady_state_trapping(
    defect_concentration: float,
    dark_charge: int,
    carrier_density: float,
    electron_capture: dict[int, float],
    hole_capture: dict[int, float],
    *,
    thermal_densities: dict[int, tuple[float, float]] | None = None,
) -> TrappingSteadyState:
    """The SRH steady state of a defect at ``defect_concentration`` (cm^-3)
    sharing ``carrier_density`` photo-excited pairs (cm^-3) with the bands:
    its populations, and the free densities they leave (module docstring,
    parts 0-1).

    Parameters
    ----------
    electron_capture, hole_capture
        ``{q: C}`` in cm^3/s. ``electron_capture[q]`` is capture of an
        electron by state q (q -> q-1). ``hole_capture[q]`` is capture of a
        hole by state q (q -> q+1). Every link of the chain needs both.
    thermal_densities
        ``{q: (n_1, p_1)}`` for the (q/q-1) link, from ``tas.
        thermal_emission_densities``. Used only to warn where capture-only
        does not hold (module docstring, part 2).

    Returns
    -------
    ``TrappingSteadyState``. Pass it to ``tas.defect_transient_absorption``
    as ``light_populations``.
    """
    if defect_concentration <= 0:
        raise ValueError(f"defect_concentration must be positive (cm^-3), got {defect_concentration}")
    if carrier_density < 0:
        raise ValueError(f"carrier_density must be non-negative (cm^-3), got {carrier_density}")
    dark_charge = int(dark_charge)
    electron_capture = {int(q): float(c) for q, c in electron_capture.items()}
    hole_capture = {int(q): float(c) for q, c in hole_capture.items()}
    states = _chain(electron_capture, hole_capture, dark_charge)
    record = {
        "electron_capture_cm3_s": {_charge_label(q): c for q, c in sorted(electron_capture.items())},
        "hole_capture_cm3_s": {_charge_label(q): c for q, c in sorted(hole_capture.items())},
    }
    if carrier_density == 0:
        # No pairs, nothing to capture: the dark state, as tas.py assumes.
        return TrappingSteadyState({q: float(q == dark_charge) for q in states}, float(defect_concentration),
                                   dark_charge, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None, record)

    pairs, n_x = float(carrier_density), float(defect_concentration)

    def free(u: float) -> tuple[float, float, dict]:
        populations = _populations(states, electron_capture, hole_capture, u)
        electrons, holes = _held(populations, dark_charge)
        return pairs - n_x * electrons, pairs - n_x * holes, populations

    def phi(u: float) -> float:
        n, p, _ = free(u)
        if n <= 0 and p <= 0:
            raise ValueError(
                f"{n_x:.3g} cm^-3 of these defects hold more carriers than the {pairs:.3g} "
                "cm^-3 pairs the pump made, for any split between electrons and holes"
            )
        if p <= 0:
            return 1e300
        if n <= 0:
            return -1e300
        return float(np.log(n) - np.log(p) - u)

    from scipy.optimize import brentq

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
    electrons, holes = _held(populations, dark_charge)

    recombination = n_x * sum(populations[upper] * electron_capture[upper] * n for upper in states[:-1])
    if thermal_densities:
        _warn_where_emission_matters(thermal_densities, states, n, p)

    return TrappingSteadyState(
        populations=populations,
        defect_concentration_cm3=n_x,
        dark_charge=dark_charge,
        carrier_density_cm3=pairs,
        free_electron_density_cm3=float(n),
        free_hole_density_cm3=float(p),
        electrons_captured_cm3=n_x * electrons,
        holes_captured_cm3=n_x * holes,
        recombination_rate_cm3_s=float(recombination),
        pair_lifetime_s=pairs / recombination if recombination > 0 else None,
        metadata={
            **record,
            "thermal_densities_cm-3": (
                {_charge_label(q): list(v) for q, v in sorted(thermal_densities.items())}
                if thermal_densities else None
            ),
        },
    )


def _warn_where_emission_matters(thermal_densities: dict, states: list[int], n: float, p: float) -> None:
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
                "and this level is too shallow for it at this temperature.",
                stacklevel=3,
            )
