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
the free excess over the background, plus the carriers the defect holds
in excess of its dark state (``srh.captured_carriers``). So each delay's
state is exactly what ``tas.defect_transient_absorption`` takes, and its
free densities come out as the integrated ones.

2. What it assumes
------------------
- **Thermalised carriers from the start.** Each delay's TAS uses
  quasi-Fermi levels at the lattice temperature (tas.py, part 1), so the
  sub-picosecond cooling of hot carriers is not modelled. Delays shorter
  than that are outside the model.
- **Uniform excitation, no transport.** No diffusion out of the probed
  volume, and no surface recombination.
- **One defect species.** Several would share n and p; that is a natural
  extension, not done.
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

import numpy as np

from .srh import TrappingSteadyState, _chain, _charge_label, captured_carriers, detailed_balance_densities

__all__ = ["KineticSnapshot", "PumpProbeKinetics", "pump_probe_kinetics"]


@dataclass
class KineticSnapshot(TrappingSteadyState):
    """The trapping state at one delay of a ``PumpProbeKinetics``: what
    ``tas.defect_transient_absorption`` takes as ``light_populations``.
    ``recombination_rate_cm3_s`` is the rate at which pairs are lost at
    that moment, and ``pair_lifetime_s`` is P over it."""

    delay_s: float = 0.0

    def summary(self) -> dict:
        return {**super().summary(), "populations_from": "kinetics", "delay_s": self.delay_s}


@dataclass
class PumpProbeKinetics:
    """The carriers and the defect at each delay after the pulse (module
    docstring). Densities in cm^-3; the free ones are totals, over the dark
    background."""

    delays_s: np.ndarray
    electron_density_cm3: np.ndarray
    hole_density_cm3: np.ndarray
    pairs_cm3: np.ndarray  # P(t): free and captured together
    populations: dict[int, np.ndarray]  # fraction of the defects in each charge state; {} without one
    rates_cm3_s: dict[str, np.ndarray]  # by channel, at each delay
    carrier_density_cm3: float  # P_0
    defect_concentration_cm3: float  # 0 without a defect
    dark_populations: dict[int, float]
    dark_electron_density_cm3: float
    dark_hole_density_cm3: float
    emission: bool
    metadata: dict = field(default_factory=dict)

    @property
    def has_defect(self) -> bool:
        return self.defect_concentration_cm3 > 0

    def snapshot(self, index: int) -> KineticSnapshot:
        """The state at ``delays_s[index]``, for ``tas.defect_transient_absorption``."""
        if not self.has_defect:
            raise ValueError("These kinetics have no defect, so no trapping state to take a snapshot of")
        populations = {q: float(f[index]) for q, f in self.populations.items()}
        electrons, holes = captured_carriers(self.dark_populations, populations)
        pairs = float(self.pairs_cm3[index])
        loss = float(self.rates_cm3_s["pair_loss"][index])
        single = [q for q, f in self.dark_populations.items() if f == 1.0]
        return KineticSnapshot(
            populations=populations,
            defect_concentration_cm3=self.defect_concentration_cm3,
            dark_charge=single[0] if single and not self.emission else None,
            carrier_density_cm3=pairs,
            free_electron_density_cm3=float(self.electron_density_cm3[index]),
            free_hole_density_cm3=float(self.hole_density_cm3[index]),
            electrons_captured_cm3=self.defect_concentration_cm3 * electrons,
            holes_captured_cm3=self.defect_concentration_cm3 * holes,
            recombination_rate_cm3_s=loss,
            pair_lifetime_s=pairs / loss if loss > 0 and pairs > 0 else None,
            metadata={k: v for k, v in self.metadata.items() if k.endswith("_cm3_s") or k.endswith("_cm6_s")},
            dark_populations=dict(self.dark_populations) if self.emission else None,
            dark_electron_density_cm3=self.dark_electron_density_cm3,
            dark_hole_density_cm3=self.dark_hole_density_cm3,
            emission=self.emission,
            delay_s=float(self.delays_s[index]),
        )


def pump_probe_kinetics(
    carrier_density: float,
    delays,
    *,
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
    """The carriers and the defect at each of ``delays`` (s) after a pulse
    that left ``carrier_density`` pairs (cm^-3) at t = 0 (module docstring).

    Parameters
    ----------
    carrier_density
        P_0, the pairs at t = 0, over any dark background.
    delays
        Pump-probe delays in s, ascending, from 0.
    defect_concentration, dark, electron_capture, hole_capture, background
        The defect, as for ``srh.steady_state_trapping``: N_X, its dark
        state (one charge state, capture only; or with ``background``, a
        distribution, and thermal emission by detailed balance), and its
        capture coefficients. Without ``defect_concentration``, no defect:
        only radiative and Auger recombination. ``background`` (n_0, p_0)
        can be given without a defect too.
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

    n_x = 0.0 if defect_concentration is None else float(defect_concentration)
    states: list[int] = []
    dark_full: dict[int, float] = {}
    thermal = None
    ec: dict[int, float] = {}
    hc: dict[int, float] = {}
    if defect_concentration is not None:
        if n_x <= 0:
            raise ValueError(f"defect_concentration must be positive (cm^-3), got {defect_concentration}")
        if dark is None or not electron_capture or not hole_capture:
            raise ValueError("A defect needs its dark state and both sets of capture coefficients")
        ec = {int(q): float(c) for q, c in electron_capture.items()}
        hc = {int(q): float(c) for q, c in hole_capture.items()}
        if isinstance(dark, dict):
            if background is None:
                raise ValueError(
                    "A dark state spread over several charge states only exists with thermal "
                    "emission: give background, the dark free densities (srh.py, part 3)"
                )
            states = _chain(ec, hc)
            fractions = {int(q): float(f) for q, f in dark.items()}
            extra = set(fractions) - set(states)
            if extra:
                raise ValueError(f"The dark populations include charge states the chain does not: {sorted(extra)}")
            if any(f < 0 for f in fractions.values()) or abs(sum(fractions.values()) - 1.0) > 1e-9:
                raise ValueError(f"The dark populations must be fractions summing to 1, got {dark}")
            dark_full = {q: fractions.get(q, 0.0) for q in states}
            thermal = detailed_balance_densities(dark_full, (n0, p0))
        else:
            if background is not None:
                raise ValueError(
                    "Thermal emission takes its rates from detailed balance with the dark state, so "
                    "with background the dark state must be a distribution over the chain "
                    "(srh.equilibrium_populations at the dark Fermi level), not one charge state"
                )
            states = _chain(ec, hc, int(dark))
            dark_full = {q: float(q == int(dark)) for q in states}
    elif dark is not None or electron_capture or hole_capture:
        raise ValueError("dark and the capture coefficients describe a defect: give defect_concentration too")

    links = [(k, upper, ec[upper], hc[upper - 1], *(thermal[upper] if thermal else (0.0, 0.0)))
             for k, upper in enumerate(states[:-1])]
    charges = np.array(states, dtype=float)
    band = (float(radiative), float(auger_electron), float(auger_hole))

    def channels(n, p, f):
        """Net electron and hole capture by the defect, and band recombination."""
        capture_n = capture_p = 0.0
        flows = np.zeros(len(states))
        for k, _, cn, cp, n1, p1 in links:
            down = f[k] * (cn * n + cp * p1)
            up = f[k + 1] * (cp * p + cn * n1)
            flows[k] += up - down
            flows[k + 1] += down - up
            capture_n += n_x * cn * (f[k] * n - f[k + 1] * n1)
            capture_p += n_x * cp * (f[k + 1] * p - f[k] * p1)
        excess_product = n * p - n0 * p0
        radiative_rate = band[0] * excess_product
        auger_rate = (band[1] * n + band[2] * p) * excess_product
        return capture_n, capture_p, flows, radiative_rate, auger_rate

    def rhs(_, y):
        n, p, f = np.exp(y[0]), np.exp(y[1]), y[2:]
        capture_n, capture_p, flows, radiative_rate, auger_rate = channels(n, p, f)
        band_rate = radiative_rate + auger_rate
        return np.concatenate(([(-capture_n - band_rate) / n, (-capture_p - band_rate) / p], flows))

    y0 = np.concatenate(([np.log(n0 + pairs0), np.log(p0 + pairs0)], [dark_full[q] for q in states]))
    # ln n and ln p to rtol; fractions far below anything that shows.
    atol = np.concatenate(([rtol, rtol], np.full(len(states), 1e-14)))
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
    for i in range(delays.size):
        populations = {q: float(f[k, i]) for k, q in enumerate(states)}
        electrons, _ = captured_carriers(dark_full, populations) if states else (0.0, 0.0)
        pairs[i] = n[i] - n0 + n_x * electrons
        capture_n, capture_p, flows, radiative_rate, auger_rate = channels(n[i], p[i], f[:, i])
        rates["electron_capture"][i], rates["hole_capture"][i] = capture_n, capture_p
        rates["radiative"][i], rates["auger"][i] = radiative_rate, auger_rate
        # dP/dt: the free electrons' change, plus the defect's on every link
        # whose net move is down (those count as electrons held).
        below = np.cumsum(f[::-1, i])[::-1][1:]  # fraction below each link
        below_dark = np.cumsum([dark_full[q] for q in states][::-1])[::-1][1:]
        held = below > below_dark
        rate_below = np.cumsum(flows[::-1])[::-1][1:]
        rates["pair_loss"][i] = capture_n + radiative_rate + auger_rate - n_x * float(np.sum(rate_below[held]))

    charge = p - n + n_x * (charges @ f if states else 0.0)
    scale = n0 + p0 + pairs0 + n_x * (np.max(np.abs(charges)) if states else 0.0)
    # Once the pairs have all but recombined, integration error can leave a
    # few below zero: none left, not fewer than none.
    if np.any(pairs < -1e-6 * scale):
        raise RuntimeError(f"The pairs came out at {pairs.min():.3g} cm^-3, below zero beyond any "
                           "rounding: tighten rtol")
    pairs = np.maximum(pairs, 0.0)
    record = {
        "radiative_cm3_s": band[0],
        "auger_electron_cm6_s": band[1],
        "auger_hole_cm6_s": band[2],
        "electron_capture_cm3_s": {_charge_label(q): c for q, c in sorted(ec.items())},
        "hole_capture_cm3_s": {_charge_label(q): c for q, c in sorted(hc.items())},
        "thermal_densities_cm-3": ({_charge_label(q): list(v) for q, v in sorted(thermal.items())}
                                   if thermal else None),
        "charge_residual": float(np.max(np.abs(charge - charge[0])) / scale) if delays.size else 0.0,
        "fraction_residual": float(np.max(np.abs(f.sum(axis=0) - 1.0))) if states else 0.0,
        "rtol": rtol,
    }
    return PumpProbeKinetics(
        delays_s=delays,
        electron_density_cm3=n,
        hole_density_cm3=p,
        pairs_cm3=pairs,
        populations={q: f[k].copy() for k, q in enumerate(states)},
        rates_cm3_s=rates,
        carrier_density_cm3=pairs0,
        defect_concentration_cm3=n_x,
        dark_populations=dark_full,
        dark_electron_density_cm3=n0,
        dark_hole_density_cm3=p0,
        emission=thermal is not None,
        metadata=record,
    )
