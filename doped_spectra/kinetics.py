"""Carrier kinetics after a pump pulse: the free densities and a defect's
charge-state populations across pump-probe delays, integrated in time
rather than solved as one quasi-steady snapshot (srh.py). Each delay then
gives a TAS spectrum (``tas.transient_absorption_kinetics``), and
together they make the delay-energy map a TAS experiment measures.

0. The model
------------
The pulse is short next to every delay: at t = 0 it leaves P_0
electron-hole pairs in the bands, over any dark background, n = n_0 + P_0
and p = p_0 + P_0, with the defect still in its dark state. From then on
the carriers recombine through three channels:

- **The defect**, as in srh.py: on each link (q/q-1) of its chain,
  electron capture by q (C_n^q n) and hole emission from q (C_p^(q-1)
  p_1) move it down; hole capture by q-1 (C_p^(q-1) p) and electron
  emission from q-1 (C_n^q n_1) move it up. The emission densities come
  from detailed balance with the dark state when there is a dark Fermi
  level (srh.py, part 3), and are zero otherwise (capture only)::

      dN_q/dt = sum over q's links of the flows in minus the flows out
      dn/dt  = -N_X sum_links C_n^q (f_q n - f_(q-1) n_1) - R_band
      dp/dt  = -N_X sum_links C_p^(q-1) (f_(q-1) p - f_q p_1) - R_band

  With several species (srh.py, part 4), each has its own chain, and
  the sums run over every species' links.

- **Radiative** band-to-band recombination, B (n p - n_0 p_0).
- **Auger** recombination, (C_A,n n + C_A,p p)(n p - n_0 p_0): eeh and
  hhe.

All three vanish in the dark state, so it is where the system returns.
The coefficients are inputs: nonrad or CarrierCapture.jl for C_n and
C_p, and measurements or the literature for B and C_A. Nothing here
computes them.

1. What it conserves, and how it is solved
------------------------------------------
Charge: p - n + N_X sum_q q f_q stays at its value at t = 0, and the
fractions sum to 1. Both are recorded, as residuals, rather than imposed.

The equations are stiff: a capture time 1/(C n) can be picoseconds and a
delay milliseconds. They are integrated with an implicit method (BDF) in
ln n, ln p and the fractions f_q. The logarithms keep the densities
positive as they fall by many orders of magnitude.

The pairs still present at each delay, P(t), are counted as srh.py does:
the free excess over the background, plus the carriers the defects hold
in excess of their dark states (``srh.captured_carriers``). Counted from
the electrons or from the holes, P differs only by the integration's
charge error, and the larger count is kept. So each delay's state is
what ``tas.defect_transient_absorption`` (or, with several species,
``tas.defects_transient_absorption``) takes, and the free densities it
gives back are the integrated ones, to that error and never below zero.

Written as d ln n/dt per carrier, the equations never divide by a
density. Without a background, once every pair has recombined, the
minority carrier keeps falling until it underflows to zero, and that
must stay harmless.

2. What it assumes
------------------
- **Thermalised carriers from the start.** Each delay's TAS uses
  quasi-Fermi levels at the lattice temperature (tas.py, part 1), so the
  sub-picosecond cooling of hot carriers is not modelled. Delays shorter
  than that are outside the model.
- **Uniform excitation, no transport.** No diffusion out of the probed
  volume, and no surface recombination.
- **Constant coefficients.** No capture coefficient that depends on the
  carrier temperature, and no band-gap renormalisation with density.

3. Against srh.py's quasi-steady snapshot
-----------------------------------------
When trapping is fast next to the decay of P, the populations at each
delay settle to srh.steady_state_trapping's at that delay's P. The tests
check that limit. Where it does not hold, at early delays, or for a
defect that empties slowly, the snapshot is wrong and this is not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .srh import DefectSpecies, SharedTrappingState, TrappingSteadyState, _prepare, captured_carriers

__all__ = ["KineticSnapshot", "PumpProbeKinetics", "SharedKineticSnapshot", "SpeciesKinetics", "pump_probe_kinetics"]


@dataclass
class KineticSnapshot(TrappingSteadyState):
    """One species' trapping state at one delay of a ``PumpProbeKinetics``:
    what ``tas.defect_transient_absorption`` takes as ``light_populations``.
    ``recombination_rate_cm3_s`` is the rate at which pairs are lost at
    that moment, and ``pair_lifetime_s`` is P over it."""

    delay_s: float = 0.0

    def summary(self) -> dict:
        return {**super().summary(), "populations_from": "kinetics", "delay_s": self.delay_s}


@dataclass
class SharedKineticSnapshot(SharedTrappingState):
    """Several species' state at one delay: what
    ``tas.defects_transient_absorption`` takes as ``light_populations``."""

    delay_s: float = 0.0

    def summary(self) -> dict:
        return {**super().summary(), "populations_from": "kinetics", "delay_s": self.delay_s}


@dataclass
class SpeciesKinetics:
    """One defect species across the delays of a ``PumpProbeKinetics``."""

    name: str
    concentration_cm3: float
    populations: dict[int, np.ndarray]  # fraction in each charge state, at each delay
    dark_populations: dict[int, float]
    dark_charge: int | None  # None: a distribution, with emission
    rates_cm3_s: dict[str, np.ndarray]  # its own net electron and hole capture
    metadata: dict = field(default_factory=dict)


@dataclass
class PumpProbeKinetics:
    """The carriers and the defects at each delay after the pulse (module
    docstring). Densities in cm^-3; the free ones are totals, over the dark
    background."""

    delays_s: np.ndarray
    electron_density_cm3: np.ndarray
    hole_density_cm3: np.ndarray
    pairs_cm3: np.ndarray  # P(t): free and captured together
    species: dict[str, SpeciesKinetics]  # {} without a defect
    rates_cm3_s: dict[str, np.ndarray]  # by channel, all species together, at each delay
    carrier_density_cm3: float  # P_0
    dark_electron_density_cm3: float
    dark_hole_density_cm3: float
    emission: bool
    metadata: dict = field(default_factory=dict)

    @property
    def has_defect(self) -> bool:
        return bool(self.species)

    def _only(self) -> SpeciesKinetics | None:
        if len(self.species) > 1:
            raise ValueError(f"These kinetics have several defect species ({', '.join(self.species)}): "
                             "take each from .species")
        return next(iter(self.species.values()), None)

    @property
    def populations(self) -> dict[int, np.ndarray]:
        """The one defect species' populations ({} without one)."""
        only = self._only()
        return {} if only is None else only.populations

    @property
    def defect_concentration_cm3(self) -> float:
        """The one defect species' concentration (0 without one)."""
        only = self._only()
        return 0.0 if only is None else only.concentration_cm3

    @property
    def dark_populations(self) -> dict[int, float]:
        """The one defect species' dark fractions ({} without one)."""
        only = self._only()
        return {} if only is None else only.dark_populations

    def snapshot(self, index: int) -> KineticSnapshot | SharedKineticSnapshot:
        """The state at ``delays_s[index]``: a ``KineticSnapshot`` for
        ``tas.defect_transient_absorption`` with one species, a
        ``SharedKineticSnapshot`` for ``tas.defects_transient_absorption``
        with several."""
        if not self.has_defect:
            raise ValueError("These kinetics have no defect, so no trapping state to take a snapshot of")
        pairs = float(self.pairs_cm3[index])
        loss = float(self.rates_cm3_s["pair_loss"][index])
        lifetime = pairs / loss if loss > 0 and pairs > 0 else None
        n, p = float(self.electron_density_cm3[index]), float(self.hole_density_cm3[index])
        delay = float(self.delays_s[index])
        states = {}
        for name, sp in self.species.items():
            populations = {q: float(f[index]) for q, f in sp.populations.items()}
            electrons, holes = captured_carriers(sp.dark_populations, populations)
            record = dict(sp.metadata)
            if len(self.species) > 1:
                record["shared_with"] = [other for other in self.species if other != name]
            states[name] = KineticSnapshot(
                populations=populations,
                defect_concentration_cm3=sp.concentration_cm3,
                dark_charge=sp.dark_charge,
                carrier_density_cm3=pairs,
                free_electron_density_cm3=n,
                free_hole_density_cm3=p,
                electrons_captured_cm3=sp.concentration_cm3 * electrons,
                holes_captured_cm3=sp.concentration_cm3 * holes,
                recombination_rate_cm3_s=loss,
                pair_lifetime_s=lifetime,
                metadata=record,
                dark_populations=dict(sp.dark_populations) if self.emission else None,
                dark_electron_density_cm3=self.dark_electron_density_cm3,
                dark_hole_density_cm3=self.dark_hole_density_cm3,
                emission=self.emission,
                delay_s=delay,
            )
        if len(states) == 1:
            return next(iter(states.values()))
        return SharedKineticSnapshot(
            species=states, carrier_density_cm3=pairs, free_electron_density_cm3=n, free_hole_density_cm3=p,
            recombination_rate_cm3_s=loss, pair_lifetime_s=lifetime,
            dark_electron_density_cm3=self.dark_electron_density_cm3,
            dark_hole_density_cm3=self.dark_hole_density_cm3, emission=self.emission, delay_s=delay,
        )

    def defect_species(self) -> list[DefectSpecies]:
        """The species as ``srh.DefectSpecies``, for ``tas.defects_transient_absorption``."""
        return [DefectSpecies(name, sp.concentration_cm3,
                              dict(sp.dark_populations) if sp.dark_charge is None else sp.dark_charge,
                              sp.metadata.get("electron_capture"), sp.metadata.get("hole_capture"))
                for name, sp in self.species.items()]


def pump_probe_kinetics(
    carrier_density: float,
    delays,
    *,
    species: Sequence[DefectSpecies] | None = None,
    defect_concentration: float | None = None,
    dark: int | dict[int, float] | None = None,
    electron_capture: dict[int, float] | None = None,
    hole_capture: dict[int, float] | None = None,
    background: tuple[float, float] | None = None,
    radiative: float = 0.0,
    auger_electron: float = 0.0,
    auger_hole: float = 0.0,
    rtol: float = 1e-8,
) -> PumpProbeKinetics:
    """The carriers and the defects at each of ``delays`` (s) after a pulse
    that left ``carrier_density`` pairs (cm^-3) at t = 0 (module docstring).

    Parameters
    ----------
    carrier_density
        P_0, the pairs at t = 0, over any dark background.
    delays
        Pump-probe delays in s, ascending, from 0.
    species
        ``srh.DefectSpecies``, each with its concentration, dark state and
        capture coefficients, all sharing the carriers. All capture only, or
        all with ``background`` (module docstring, part 4).
    defect_concentration, dark, electron_capture, hole_capture
        Instead of ``species``, for a single defect, as
        ``srh.steady_state_trapping`` takes it. Without either, no defect:
        only radiative and Auger recombination.
    background
        (n_0, p_0), the dark free densities: thermal emission on, by
        detailed balance with each species' dark distribution. It can be
        given without a defect too.
    radiative
        B, cm^3/s.
    auger_electron, auger_hole
        C_A,n (eeh) and C_A,p (hhe), cm^6/s.
    rtol
        The integrator's relative tolerance.
    """
    from scipy.integrate import solve_ivp

    pairs0 = float(carrier_density)
    if not pairs0 > 0:
        raise ValueError(f"carrier_density must be positive (cm^-3), got {carrier_density}")
    delays = np.asarray(delays, dtype=float).ravel()
    if delays.size == 0 or delays[0] < 0 or np.any(np.diff(delays) <= 0):
        raise ValueError("delays must be non-negative and strictly ascending (s)")
    for name, value in (("radiative", radiative), ("auger_electron", auger_electron), ("auger_hole", auger_hole)):
        if value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}")
    n0, p0 = (0.0, 0.0) if background is None else (float(background[0]), float(background[1]))
    if n0 < 0 or p0 < 0:
        raise ValueError(f"background densities must be non-negative, got n_0={n0}, p_0={p0}")

    single = defect_concentration is not None or dark is not None or electron_capture or hole_capture
    if species is not None and single:
        raise ValueError("Give the defects as species, or one defect's arguments, not both")
    if single:
        if defect_concentration is None:
            raise ValueError("dark and the capture coefficients describe a defect: give defect_concentration too")
        if dark is None or not electron_capture or not hole_capture:
            raise ValueError("A defect needs its dark state and both sets of capture coefficients")
        species = [DefectSpecies("defect", defect_concentration, dark, electron_capture, hole_capture)]
    species = list(species or [])
    names = [sp.name for sp in species]
    if len(set(names)) != len(names):
        raise ValueError(f"The defect species need distinct names, got {names}")
    prepared = [_prepare(sp, None if background is None else (n0, p0)) for sp in species]

    # The state: ln n, ln p, then each species' fractions in turn.
    offsets = np.cumsum([0] + [len(sp.states) for sp in prepared])
    links = []  # (species index, offset of the upper state, C_n, C_p, n_1, p_1)
    for i, sp in enumerate(prepared):
        for k, upper in enumerate(sp.states[:-1]):
            n1, p1 = sp.thermal[upper] if sp.thermal else (0.0, 0.0)
            links.append((i, offsets[i] + k, sp.electron_capture[upper], sp.hole_capture[upper - 1], n1, p1))
    n_x = np.repeat([sp.n_x for sp in prepared], [len(sp.states) for sp in prepared]) if prepared else np.zeros(0)
    charges = np.concatenate([np.asarray(sp.states, dtype=float) for sp in prepared]) if prepared else np.zeros(0)
    dark_vector = np.concatenate([[sp.dark[q] for q in sp.states] for sp in prepared]) if prepared else np.zeros(0)
    band = (float(radiative), float(auger_electron), float(auger_hole))

    def channels(n, p, f):
        """Each species' net electron and hole capture, the flows between
        charge states, and band recombination."""
        capture_n = np.zeros(len(prepared))
        capture_p = np.zeros(len(prepared))
        flows = np.zeros(f.shape[0])
        for i, k, cn, cp, n1, p1 in links:
            down = f[k] * (cn * n + cp * p1)
            up = f[k + 1] * (cp * p + cn * n1)
            flows[k] += up - down
            flows[k + 1] += down - up
            capture_n[i] += prepared[i].n_x * cn * (f[k] * n - f[k + 1] * n1)
            capture_p[i] += prepared[i].n_x * cp * (f[k + 1] * p - f[k] * p1)
        excess_product = n * p - n0 * p0
        return capture_n, capture_p, flows, band[0] * excess_product, (band[1] * n + band[2] * p) * excess_product

    def rhs(_, y):
        """d ln n/dt and d ln p/dt written out per carrier rather than as
        dn/dt over n: without a background, once every pair has recombined,
        n and p keep falling until they underflow, and must not be divided
        by."""
        n, p, f = np.exp(y[0]), np.exp(y[1]), y[2:]
        # Only emission and the background divide by a density, and with a
        # background neither density falls far below it.
        inverse_n, inverse_p = (np.exp(-y[0]), np.exp(-y[1])) if background is not None else (0.0, 0.0)
        log_n_rate = log_p_rate = 0.0
        flows = np.zeros(f.shape[0])
        for i, k, cn, cp, n1, p1 in links:
            down = f[k] * (cn * n + cp * p1)
            up = f[k + 1] * (cp * p + cn * n1)
            flows[k] += up - down
            flows[k + 1] += down - up
            log_n_rate -= prepared[i].n_x * cn * (f[k] - (f[k + 1] * n1 * inverse_n if n1 else 0.0))
            log_p_rate -= prepared[i].n_x * cp * (f[k + 1] - (f[k] * p1 * inverse_p if p1 else 0.0))
        coefficient = band[0] + band[1] * n + band[2] * p
        if coefficient:
            dark_product = n0 * p0
            log_n_rate -= coefficient * (p - (dark_product * inverse_n if dark_product else 0.0))
            log_p_rate -= coefficient * (n - (dark_product * inverse_p if dark_product else 0.0))
        return np.concatenate(([log_n_rate, log_p_rate], flows))

    y0 = np.concatenate(([np.log(n0 + pairs0), np.log(p0 + pairs0)], dark_vector))
    # ln n and ln p to rtol; fractions far below anything that shows.
    atol = np.concatenate(([rtol, rtol], np.full(dark_vector.size, 1e-14)))
    if delays[-1] > 0:
        solution = solve_ivp(rhs, (0.0, float(delays[-1])), y0, method="BDF", t_eval=delays,
                             rtol=rtol, atol=atol)
        if not solution.success:
            raise RuntimeError(f"The kinetics did not integrate: {solution.message}")
        y = solution.y
    else:
        y = y0[:, None]
    n, p, f = np.exp(y[0]), np.exp(y[1]), y[2:]

    pairs = np.empty(delays.size)
    rates = {key: np.empty(delays.size) for key in
             ("electron_capture", "hole_capture", "radiative", "auger", "pair_loss")}
    species_rates = [{"electron_capture": np.empty(delays.size), "hole_capture": np.empty(delays.size)}
                     for _ in prepared]
    for t in range(delays.size):
        capture_n, capture_p, flows, radiative_rate, auger_rate = channels(n[t], p[t], f[:, t])
        held_electrons = held_holes = 0.0  # what all species hold beyond their dark states
        held_rate = 0.0  # and how fast that changes
        for i, sp in enumerate(prepared):
            block = slice(offsets[i], offsets[i + 1])
            populations = {q: float(x) for q, x in zip(sp.states, f[block, t])}
            electrons, holes = captured_carriers(sp.dark, populations)
            held_electrons += sp.n_x * electrons
            held_holes += sp.n_x * holes
            # dP/dt counts the defect's change on every link whose net move
            # is down: those links hold electrons (srh.captured_carriers).
            below = np.cumsum(f[block, t][::-1])[::-1][1:]
            below_dark = np.cumsum(dark_vector[block][::-1])[::-1][1:]
            rate_below = np.cumsum(flows[block][::-1])[::-1][1:]
            held_rate += sp.n_x * float(np.sum(rate_below[below > below_dark]))
            species_rates[i]["electron_capture"][t] = capture_n[i]
            species_rates[i]["hole_capture"][t] = capture_p[i]
        # Counted from the electrons or from the holes, P differs only by the
        # integration's charge error. The larger count keeps the free
        # densities a snapshot gives back (P less what is held) at or above
        # the integrated ones, never below zero.
        pairs[t] = max(n[t] - n0 + held_electrons, p[t] - p0 + held_holes)
        rates["electron_capture"][t], rates["hole_capture"][t] = capture_n.sum(), capture_p.sum()
        rates["radiative"][t], rates["auger"][t] = radiative_rate, auger_rate
        rates["pair_loss"][t] = capture_n.sum() + radiative_rate + auger_rate - held_rate

    charge = p - n + (n_x * charges) @ f if prepared else p - n
    scale = n0 + p0 + pairs0 + float(np.sum([sp.n_x * np.max(np.abs(sp.states)) for sp in prepared]))
    # Once the pairs have all but recombined, integration error can leave a
    # few below zero: none left, not fewer than none.
    if np.any(pairs < -1e-6 * scale):
        raise RuntimeError(f"The pairs came out at {pairs.min():.3g} cm^-3, below zero beyond any "
                           "rounding: tighten rtol")
    pairs = np.maximum(pairs, 0.0)
    fraction_residual = max((float(np.max(np.abs(f[offsets[i]:offsets[i + 1]].sum(axis=0) - 1.0)))
                             for i in range(len(prepared))), default=0.0)
    record = {
        "radiative_cm3_s": band[0],
        "auger_electron_cm6_s": band[1],
        "auger_hole_cm6_s": band[2],
        "charge_residual": float(np.max(np.abs(charge - charge[0])) / scale),
        "fraction_residual": fraction_residual,
        "rtol": rtol,
    }
    if len(prepared) == 1:
        # One defect: its coefficients where the single-defect record has them.
        record.update({key: prepared[0].record.get(key) for key in
                       ("electron_capture_cm3_s", "hole_capture_cm3_s", "thermal_densities_cm-3")})
    trajectories = {}
    for i, sp in enumerate(prepared):
        block = f[offsets[i]:offsets[i + 1]]
        trajectories[sp.name] = SpeciesKinetics(
            name=sp.name,
            concentration_cm3=sp.n_x,
            populations={q: block[k].copy() for k, q in enumerate(sp.states)},
            dark_populations=dict(sp.dark),
            dark_charge=sp.dark_charge,
            rates_cm3_s=species_rates[i],
            metadata={**sp.record, "electron_capture": dict(sp.electron_capture),
                      "hole_capture": dict(sp.hole_capture)},
        )
    return PumpProbeKinetics(
        delays_s=delays,
        electron_density_cm3=n,
        hole_density_cm3=p,
        pairs_cm3=pairs,
        species=trajectories,
        rates_cm3_s=rates,
        carrier_density_cm3=pairs0,
        dark_electron_density_cm3=n0,
        dark_hole_density_cm3=p0,
        emission=background is not None and bool(prepared),
        metadata=record,
    )
