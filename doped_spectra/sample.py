"""What a sample with real defect concentrations shows: the bulk spectrum
plus, for each defect and charge state, its concentration times what one
defect adds.

    S_sample = S_bulk + sum_X sum_q N_X f_{X,q} dS_{X,q}

0. The sum, and where it holds
------------------------------
N_X is the concentration of defect X (cm^-3), f_{X,q} the fraction of it in
charge state q, and dS_{X,q} the **per-defect excess**: the defect
supercell's spectrum minus the bulk's for the same volume, per defect, in
physical units. It is the dilute-limit slope dS/dN, as
``optical.absorption_cross_section`` is for UV-Vis; ``defect_absorption``
multiplies that by N, and ``spec tas defect`` adds charge-state
populations. This module does the same for every technique where it means
something (part 2). The sum assumes the defects are independent: each one
alone in its own perturbed region, as in its supercell (part 3).

1. Concentrations and fractions
-------------------------------
From the ``--defects`` file (``defects_file``, the loader ``spec tas``
shares): the file's ``concentration``, or doped's through
``from_doped.dark_defect_state``, in equilibrium or quenched from an
annealing temperature, at a chemical-potential limit, at a given or solved
Fermi level. doped's documentation calls the quenched ("frozen defect")
approach the more valid one when an annealing temperature is known. A
charge state with no calculation is dropped if it holds no more than
``max_dropped`` of the defect (``DarkDefectState.restricted_to``), and
refused otherwise.

2. The per-defect excess, technique by technique
------------------------------------------------
Every builder returns dS per defect on a grid, in the units that N
(cm^-3) times it gives the sample spectrum's, and the bulk S on the same
grid. Extensive quantities of a cell are made per defect as
S_defect_cell - (V_defect / V_bulk) S_bulk_cell: the defect cell holds one
defect and V_defect of host. Each technique is one ``Route`` in
``ROUTES``: its builder, whether it is lines or a continuous spectrum,
and the ``spec sample`` flags it takes, which it needs, and the builder
option each becomes.

- UV-Vis: ``optical.absorption_cross_section``, routed (cm^2).
- EELS: not summed itself. The loss -Im(1/eps) is not linear in N; eps
  is. ``eels_excess`` gives dQ = V (eps_defect - eps_bulk) (cm^3, complex),
  and ``transformed`` sums eps and takes the loss of the sum (part 2b).
- IR: one oscillator per mode, in absolute units (part 5): cm^2.
- Raman: activities relative to the bulk's strongest line per volume. No
  absolute cross-section: that needs the laser frequency and resonance.
- Photoemission: the excess PDOS from ``compare_bulk_defect_pdos``.
- NMR, XPS: the bulk's line is its sites' lines, area one. Each site
  within R moves from its own bulk site's line to its own shift (sites
  paired by position, ``geometry.pair_sites``), and an atom the defect
  cell has not (a vacancy, a substituted site) takes its line away. The
  fraction of affected nuclei is N n_R / n_species.
- XAS: the bulk per absorber, its sites' multiplicity-weighted mean. Each
  absorber within R moves to its own spectrum from its own bulk site's,
  paired as NMR and XPS are, and an absorber the defect cell has not takes
  its bulk site's away. Where the bulk's absorbers are all one site, that
  site is every absorber's own.
- XAS at a dopant's own edge (``dopant_edge``, ``--dopant-edge``): an
  element the host has not (Ti, Nb, Mo in NFPP) has no bulk spectrum to
  take an excess against. Its edge is the per-absorber average over every
  dopant absorber in the sample, sum_X sum_q N_X f_{X,q} sum_sites mu_site
  / sum_X sum_q N_X f_{X,q} n_X, with n_X the absorbers in X's cell counted
  from its structure. No bulk term, no excess (``dopant_edge_average``).
- XPS of a dopant's own line (``dopant_line``, ``--dopant-line``): the
  same average, per dopant atom, of each atom's line (area one) at its
  shift against a named reference compound run at the same settings
  (MoO2 for Mo), Delta E = (BE_atom + C_q) - (<BE>_ref + C_ref): C_q the
  defect cell's alignment, as for a host line, C_ref the reference
  cell's, given (two compounds share no far field to compute it from).
  With the reference's measured binding energy, BE_ref,exp + Delta E is
  the absolute one (``xps_dopant_line``, ``dopant_line_average``).
- Moessbauer, EFG: as NMR, from LEFG runs, each atom one line of area
  one: a 57Fe quadrupole doublet at +-|Delta E_Q|/2 with the isomer shift
  set to zero, or a Lorentzian at the atom's |C_Q| or eta
  (``quadrupole_excess``).
- TAS: ``tas.defects_transient_absorption`` already is the sample
  spectrum, through ``spec tas defect --defects`` and the same file.
- PL: not applicable. Concentration scales the intensity, not the shape.

2b. Sum what adds, then transform
---------------------------------
Where the measured quantity is a non-linear function T of one that adds
in N (EELS: L = -Im(1/eps) of eps), the route names T (``Route.transform``,
``TRANSFORMS``) and ``transformed`` gives

    S_sample = T(Q_bulk + sum N f dQ),

where dQ = V (Q_defect - Q_bulk) is the linear excess, carried beside each
excess in ``metadata["linear"]``. The bulk is T(Q_bulk); a contribution is
N f V (T(Q_defect) - T(Q_bulk)), the "scaled defect transform" a sum of the
measured quantity itself would use. ``non_additivity`` is
T(sum) - (T(Q_bulk) + sum of those): how wrong summing T would be. It
goes to zero with N, at first order in N: T(Q + N dQ) is linear in N at
small N, but its slope T'(Q) dQ is V (T(Q + dQ/V) - T(Q)) only when dQ/V
is small. So relative to the defect signal it need not vanish
(``checks["non_additivity"]``).

3. Checks, recorded in the metadata
-----------------------------------
- N_X V_cell > 1: the sample is more concentrated than the supercell, so
  its result is extrapolated. Refused.
- The defects are independent only while their perturbed regions do not
  overlap. The probability that a defect has another within its region is
  P = 1 - exp(-sum_X N_X V_R,X), with V_R the sphere of the perturbed
  radius (by default half the defect supercell's smallest width: the
  calculation says nothing past it). Above ``OVERLAP_WARNING`` it warns.
- A defect whose charge state has several configurations in doped within
  ``CONFIGURATION_WINDOW_KT`` kT of the lowest needs the file to say
  which one its spectrum is (``configurations``). Never picked silently.
- Two supercell sizes (``larger_dirs``): the difference of the two
  excesses is recorded, as the DAS code records its chord against the
  dilute-limit slope.

4. Outputs
----------
The sample spectrum, each defect and charge state's contribution, the
bulk, and a visibility table: in each window ``windows.interesting_windows``
finds, the defect signal relative to the bulk, "visible" or not only
against a detection limit the user gives. Scans: the same over annealing
temperatures, chemical-potential limits, Fermi levels, or a concentration
series (``concentration_scale``: the fixed totals scaled, neutrality
re-solved at them, ``defects_file``'s "A concentration series"). A series
point past N V_cell > 1 is kept in the scan as a ``RefusedPoint``, with
why, not dropped.

5. IR in absolute units
-----------------------
One damped oscillator per mode in a medium of index n (Lorentz model,
SI): eps(w) = eps_inf + sum_m A_m / (w_m^2 - w^2 - i g w), with
A_m = N |z_m|^2 e^2 / (3 eps0 u) for a randomly oriented or cubic sample,
z_m = sum_a Z*_a . X_m,a in e/sqrt(amu) as ``ionic_dielectric_tensor``
takes it. For weak absorption alpha = w eps''/(n c), and the oscillator
sum rule int_0^inf w eps''(w) dw = pi A/2 holds whatever the damping, so
int alpha dw = pi A / (2 n c); with nu = w / (2 pi c),

    int alpha dnu = N |z_m|^2 e^2 / (12 n c^2 eps0 u).

Its static limit, sum_m A_m / w_m^2, is the orientation average of
``ionic_dielectric_tensor`` at N = 1/V: ``tests/test_sample.py`` checks
both that and the integral against the full oscillator model. n is the
host's refractive index there, by default sqrt(eps_inf) (recorded). Two
limits: inside the host's reststrahlen band the bulk absorbs 10^4-10^5
cm^-1, so a dilute-perturbation transmission picture does not apply there;
and the Lorentz local-field factor is not included.
"""

from __future__ import annotations

import dataclasses
import functools
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ._convergence import scf_gate
from .core import Spectrum, lorentzian

__all__ = [
    "OVERLAP_WARNING",
    "CONFIGURATION_WINDOW_KT",
    "IR_INTEGRATED_ABSORPTION_CM",
    "SampleSpectrum",
    "DiluteLimitError",
    "RefusedPoint",
    "sample_spectrum",
    "visibility_table",
    "configuration_check",
    "ir_integrated_absorption",
    "ir_excess",
    "optical_excess",
    "eels_excess",
    "TRANSFORMS",
    "transformed",
    "raman_excess",
    "raman_excess_from_spectra",
    "photoemission_excess",
    "pdos_excess_from_spectra",
    "site_shift_excess",
    "site_excess_from_rows",
    "paramagnetic_nmr_excess",
    "xas_excess",
    "xas_excess_from_sites",
    "DopantEdgeError",
    "xas_dopant_edge",
    "xas_dopant_edge_from_sites",
    "dopant_edge_average",
    "DopantLineError",
    "xps_dopant_line",
    "dopant_line_average",
    "quadrupole_excess",
    "quadrupole_excess_from_results",
    "QUADRUPOLE_QUANTITIES",
    "NOT_A_SAMPLE_SUM",
    "SAMPLE_DEFECT_KEYS",
    "Route",
    "ROUTES",
    "TECHNIQUES",
    "technique_dirs",
    "born_donors",
    "dirs_by_technique",
    "build_excesses",
    "dark_states",
    "sample_from_file",
    "scan",
]

#: The probability of a neighbour within a defect's perturbed region above
#: which the defects are no longer independent (part 3). The sum leaves out
#: the pair term, which is of that order relative to the defect signal: at
#: 0.05, a twentieth.
OVERLAP_WARNING = 0.05

#: Configurations of one charge state within this many kT of the lowest
#: hold at least e^-3, 5%, of it each (degeneracies aside): the file must
#: say which one its spectrum is (part 3).
CONFIGURATION_WINDOW_KT = 3.0


def _ir_prefactor_cm() -> float:
    from scipy.constants import atomic_mass, c, e, epsilon_0

    return e**2 / (12.0 * c**2 * epsilon_0 * atomic_mass) * 100.0


#: int alpha dnu per unit concentration, per e^2/amu of |z_m|^2, at n = 1:
#: cm (so N in cm^-3 times it is cm^-2), part 5.
IR_INTEGRATED_ABSORPTION_CM = _ir_prefactor_cm()


# ---------------------------------------------------------------------------
# The sum (parts 0, 3, 4)
# ---------------------------------------------------------------------------


@dataclass
class SampleSpectrum:
    """A sample spectrum and what it is made of: the bulk, each defect and
    charge state's contribution N f dS, the per-defect excesses dS, and the
    checks."""

    sample: Spectrum
    bulk: Spectrum
    contributions: dict[str, Spectrum]
    excess: dict[str, Spectrum]
    checks: dict = field(default_factory=dict)
    #: ``transformed`` only: T(sum) - (T(bulk) + sum of contributions).
    non_additivity: Spectrum | None = None

    @property
    def defect_signal(self) -> np.ndarray:
        return self.sample.intensities - self.bulk.intensities


class DiluteLimitError(ValueError):
    """A defect above its supercell's own concentration, N V_cell > 1
    (part 3): ``defect``, its ``concentration_cm3`` and the supercell's
    ``supercell_concentration_cm3``."""

    def __init__(self, message: str, *, defect: str, concentration_cm3: float, supercell_concentration_cm3: float):
        super().__init__(message)
        self.defect = defect
        self.concentration_cm3 = concentration_cm3
        self.supercell_concentration_cm3 = supercell_concentration_cm3


@dataclass(frozen=True)
class RefusedPoint:
    """A concentration-series point with no spectrum (``scan``): a defect
    there is above its supercell's own concentration, which the sum
    refuses (part 3). Kept in its place in the scan, with why."""

    reason: str
    defect: str
    concentration_cm3: float
    supercell_concentration_cm3: float
    conditions: dict

    def record(self) -> dict:
        """JSON-ready, for the scan's row."""
        return {"refused": self.reason, "defect": self.defect,
                "defect_concentration_cm-3": self.concentration_cm3,
                "supercell_defect_concentration_cm-3": self.supercell_concentration_cm3,
                "conditions": dict(self.conditions)}


def _label(name: str, charge: int) -> str:
    from .srh import _charge_label

    return f"{name}, q = {_charge_label(charge)}"


def sample_spectrum(
    bulk: Spectrum,
    excess: dict[str, dict[int, Spectrum]],
    states: dict,
    *,
    overlap_warning: float = OVERLAP_WARNING,
    metadata: dict | None = None,
) -> SampleSpectrum:
    """S_bulk + sum N_X f_{X,q} dS_{X,q} (module docstring, parts 0 and 3).

    ``bulk``: the bulk spectrum per volume on the grid every excess shares.
    ``excess``: ``{defect: {q: dS}}``, per defect, from a builder (part 2),
    each recording ``supercell_volume_A3``, ``defects_per_cell`` and
    ``perturbed_radius_ang``. ``states``: ``{defect: DarkState}`` from the
    ``--defects`` file, whose fractions name the charge states used."""
    positions = np.asarray(bulk.positions, dtype=float)
    total = np.array(bulk.intensities, dtype=float)
    contributions, excesses, defects, exposure = {}, {}, {}, 0.0
    for name, state in states.items():
        if name not in excess:
            raise ValueError(f"no excess spectra for {name}")
        fractions = state.fractions()
        missing = [q for q, f in fractions.items() if f > 0 and q not in excess[name]]
        if missing:
            raise ValueError(f"{name} has no spectrum for charge state(s) {missing}, which hold "
                             f"{sum(fractions[q] for q in missing):.3g} of it")
        concentration = float(state.concentration_cm3)
        volumes, radii, parts = [], [], {}
        for charge, fraction in sorted(fractions.items(), reverse=True):
            delta = excess[name][charge]
            if delta.positions.shape != positions.shape or not np.allclose(delta.positions, positions):
                raise ValueError(f"the excess of {_label(name, charge)} is not on the bulk's grid")
            md = delta.metadata
            per_defect_volume = float(md["supercell_volume_A3"]) / int(md.get("defects_per_cell", 1))
            volumes.append(per_defect_volume)
            radii.append(float(md["perturbed_radius_ang"]))
            label = _label(name, charge)
            part = concentration * fraction * np.asarray(delta.intensities, dtype=float)
            contributions[label] = Spectrum(positions=positions, intensities=part, kind=bulk.kind, units=bulk.units,
                                            is_stick=False, metadata={**md, "quantity": "sample_contribution",
                                                                      "intensity_units": bulk.metadata.get("intensity_units"),
                                                                      "defect_concentration_cm-3": concentration,
                                                                      "fraction": fraction})
            excesses[label] = delta
            total = total + part
            parts[label] = {"fraction": fraction, **{k: md[k] for k in ("supercell_nonlinearity",
                                                                       "supercell_size_difference",
                                                                       "configuration") if k in md}}
        supercell = 1e24 / max(volumes)
        if concentration > supercell:
            raise DiluteLimitError(
                f"{name}: {concentration:.3g} cm^-3 is above its supercell's own defect concentration "
                f"({supercell:.3g} cm^-3, one per {max(volumes):.4g} A^3). The excess is the dilute limit, so the "
                "sample would be more concentrated than the calculation: use a smaller concentration or a "
                "smaller supercell's result knowingly.",
                defect=name, concentration_cm3=concentration, supercell_concentration_cm3=supercell,
            )
        radius = max(radii)
        exposure += concentration * 4.0 / 3.0 * np.pi * radius**3 * 1e-24
        defects[name] = {
            "defect_concentration_cm-3": concentration,
            "kind": getattr(state, "kind", None),
            "kind_from": getattr(state, "kind_from", None),
            "concentration_from": state.concentration_from,
            "dark_state_from": state.source,
            "fermi_level_eV": state.fermi_level_eV,
            "fractions": {lbl.split("q = ")[1]: v["fraction"] for lbl, v in parts.items()},
            "supercell_defect_concentration_cm-3": supercell,
            "reference_cell_volume_A3": max(volumes),
            "defects_per_cell": [int(excess[name][q].metadata.get("defects_per_cell", 1)) for q in sorted(fractions)
                                 if q in excess[name]],
            "population": state.population,
            "perturbed_radius_ang": radius,
            "charge_states": parts,
            "doped": state.record,
        }
    overlap = float(1.0 - np.exp(-exposure))
    if overlap > overlap_warning:
        warnings.warn(
            f"At these concentrations a defect has another within its perturbed region with probability "
            f"{overlap:.2g}, above {overlap_warning:g}: the defects are no longer independent, and the sum "
            "leaves out what they do to each other (sample.py, part 3).",
            stacklevel=2,
        )
    checks = {"overlap_probability": overlap, "overlap_warning": overlap_warning,
              "overlap_note": ("a warning, not a restriction: the dilute sum leaves out defect-defect terms of "
                               "about this relative size; N V_cell > 1 is the hard limit"),
              "concentration_units": "cm^-3", "defects": defects}
    md = {**bulk.metadata, "quantity": "sample_spectrum", "checks": checks, **(metadata or {})}
    sample = Spectrum(positions=positions, intensities=total, kind=bulk.kind, units=bulk.units, is_stick=False,
                      metadata=md)
    return SampleSpectrum(sample=sample, bulk=bulk, contributions=contributions, excess=excesses, checks=checks)


def _energy_loss(eps: np.ndarray) -> np.ndarray:
    from .optical import loss_function

    return loss_function(eps)


#: The named transforms of ``transformed`` (part 2b): the measured quantity
#: from the linear one, ``{name: f(array) -> real array}``.
TRANSFORMS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    # EELS loss Im(-1/eps), the rule of optical.energy_loss_function
    # (M. Dressel & G. Gruener, Electrodynamics of Solids).
    "energy_loss": _energy_loss,
}


def _linear_of(spectrum: Spectrum, what: str) -> np.ndarray:
    linear = spectrum.metadata.get("linear")
    if linear is None:
        raise ValueError(f"{what} carries no linear quantity (metadata['linear']) to sum before the transform")
    values = np.asarray(linear["real"], dtype=float)
    if linear.get("imag") is not None:
        values = values + 1j * np.asarray(linear["imag"], dtype=float)
    if values.shape != np.shape(spectrum.positions):
        raise ValueError(f"{what}: its linear quantity is not on its own grid")
    return values


def _without_linear(spectrum: Spectrum) -> Spectrum:
    md = {k: v for k, v in spectrum.metadata.items() if k != "linear"}
    return Spectrum(positions=spectrum.positions, intensities=spectrum.intensities, kind=spectrum.kind,
                    units=spectrum.units, is_stick=False, labels=None, metadata=md)


def transformed(
    bulk: Spectrum,
    excess: dict[str, dict[int, Spectrum]],
    states: dict,
    transform: str,
    *,
    overlap_warning: float = OVERLAP_WARNING,
    metadata: dict | None = None,
) -> SampleSpectrum:
    """T(Q_bulk + sum N_X f_{X,q} dQ_{X,q}) (part 2b): sum the quantity that
    adds in N, then apply ``TRANSFORMS[transform]``.

    ``bulk`` and each excess are as ``sample_spectrum`` takes them, their
    intensities already the measured quantity (T(Q_bulk); V (T(Q_defect) -
    T(Q_bulk)) per defect), with the linear one in ``metadata["linear"]``:
    ``{"real": array, "imag": array or None}``, Q_bulk or dQ on the same
    grid. Every check of ``sample_spectrum`` applies, the dilute-limit
    refusal with them. The contributions are the scaled defect
    transforms; the sample is T of the linear sum; ``non_additivity`` (a
    Spectrum, summarised in ``checks``) is the sample less the bulk and
    the contributions."""
    if transform not in TRANSFORMS:
        raise ValueError(f"no transform {transform!r}; the transforms are {', '.join(TRANSFORMS)}")
    function = TRANSFORMS[transform]
    bulk_linear = _linear_of(bulk, "the bulk")
    plain_excess = {name: {q: _without_linear(d) for q, d in charges.items()} for name, charges in excess.items()}
    summed = sample_spectrum(_without_linear(bulk), plain_excess, states, overlap_warning=overlap_warning,
                             metadata=metadata)
    labels = {_label(name, q): (name, q) for name, charges in excess.items() for q in charges}
    linear_sum = bulk_linear
    for label, part in summed.contributions.items():
        name, charge = labels[label]
        weight = float(part.metadata["defect_concentration_cm-3"]) * float(part.metadata["fraction"])
        linear_sum = linear_sum + weight * _linear_of(excess[name][charge], f"the excess of {label}")
    bulk_values = np.asarray(function(bulk_linear), dtype=float)
    sample_values = np.asarray(function(linear_sum), dtype=float)
    additive = bulk_values + sum((np.asarray(p.intensities, dtype=float) for p in summed.contributions.values()),
                                 np.zeros_like(bulk_values))
    difference = sample_values - additive
    signal = float(np.max(np.abs(sample_values - bulk_values)))
    worst = float(np.max(np.abs(difference)))
    checks = {**summed.checks, "non_additivity": {
        "transform": transform, "max_abs": worst, "relative_to_defect_signal": worst / signal if signal > 0 else 0.0,
        "note": ("T(sum) - (T(bulk) + the scaled defect transforms): what summing the measured quantity itself "
                 "would get wrong. It falls with N at first order, as the defect signal does (sample.py, part 2b)."),
    }}
    md = {**summed.sample.metadata, "checks": checks, "transform": transform,
          "linear_quantity": bulk.metadata["linear"].get("quantity"), "non_additivity": difference}
    positions = summed.sample.positions
    sample = Spectrum(positions=positions, intensities=sample_values, kind=bulk.kind, units=bulk.units,
                      is_stick=False, metadata=md)
    bulk_out = Spectrum(positions=positions, intensities=bulk_values, kind=bulk.kind, units=bulk.units, is_stick=False,
                        metadata=dict(summed.bulk.metadata))
    non_additivity = Spectrum(positions=positions, intensities=difference, kind=bulk.kind, units=bulk.units,
                              is_stick=False, metadata={"quantity": "non_additivity", "transform": transform,
                                                        "intensity_units": bulk.metadata.get("intensity_units")})
    return SampleSpectrum(sample=sample, bulk=bulk_out, contributions=summed.contributions, excess=summed.excess,
                          checks=checks, non_additivity=non_additivity)


def visibility_table(
    result: SampleSpectrum,
    *,
    detection_limit: float | None = None,
    absolute_detection_limit: float | None = None,
    threshold: float = 0.05,
) -> dict:
    """Where the defects show, and by how much (module docstring, part 4).

    The windows are ``windows.interesting_windows`` of the sample against
    the bulk. At real concentrations the change may be below ``threshold``
    everywhere; then they are the supercell's own (one defect per cell,
    the fractions applied), and the table says so. In each window: the
    defect signal (largest |S_sample - S_bulk|), the bulk's largest |S|,
    their ratio, and each contribution's largest |N f dS|. "Visible" only
    against a limit the user gives: ``detection_limit`` relative to the
    bulk in the window, or ``absolute_detection_limit`` in the spectrum's
    units."""
    from .windows import interesting_windows

    windows = interesting_windows(result.sample, reference=result.bulk, threshold=threshold)
    found_in = "sample"
    if not windows:
        cell = np.array(result.bulk.intensities, dtype=float)
        for label, delta in result.excess.items():
            fraction = result.contributions[label].metadata["fraction"]
            cell = cell + fraction * delta.intensities * 1e24 / (
                float(delta.metadata["supercell_volume_A3"]) / int(delta.metadata.get("defects_per_cell", 1)))
        supercell = Spectrum(positions=result.bulk.positions, intensities=cell, kind=result.bulk.kind,
                             units=result.bulk.units, is_stick=False)
        windows = interesting_windows(supercell, reference=result.bulk, threshold=threshold)
        found_in = "supercell"
    x = np.asarray(result.sample.positions)
    rows = []
    for window in windows:
        inside = (x >= window["xmin"]) & (x <= window["xmax"])
        if not inside.any():
            continue
        signal = float(np.abs(result.defect_signal[inside]).max())
        bulk = float(np.abs(result.bulk.intensities[inside]).max())
        relative = signal / bulk if bulk > 0 else float("inf")
        if detection_limit is not None:
            visible = relative >= detection_limit
        elif absolute_detection_limit is not None:
            visible = signal >= absolute_detection_limit
        else:
            visible = None
        rows.append({
            "xmin": float(window["xmin"]), "xmax": float(window["xmax"]), "center": float(window["center"]),
            "defect_signal": signal, "bulk": bulk, "relative_to_bulk": relative, "visible": visible,
            "contributions": {label: float(np.abs(part.intensities[inside]).max())
                              for label, part in result.contributions.items()},
        })
    return {
        "windows_from": found_in,
        "threshold": threshold,
        "detection_limit": detection_limit,
        "absolute_detection_limit": absolute_detection_limit,
        "intensity_units": result.bulk.metadata.get("intensity_units"),
        "rows": rows,
        "note": None if detection_limit is not None or absolute_detection_limit is not None else
        "no detection limit given: nothing is called visible or not",
    }


def configuration_check(thermo, defect: str, charges, temperature: float, chosen: dict | None = None,
                        window_kt: float = CONFIGURATION_WINDOW_KT) -> dict:
    """For each charge state of ``defect`` in ``charges``: its
    configurations in doped within ``window_kt`` kT of the lowest. Where
    there are several, ``chosen`` (``{q: doped entry name}``, the file's
    ``configurations``) must say which one the spectrum is; refused
    otherwise. ``temperature``: the annealing temperature when the
    populations were frozen there, else the measurement's."""
    from scipy.constants import physical_constants

    kt = physical_constants["Boltzmann constant in eV/K"][0] * temperature
    chosen = {int(q): str(v) for q, v in (chosen or {}).items()}
    record = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="No chemical potentials supplied")
        entries = list(thermo.all_entries[defect])
    for charge in sorted({int(q) for q in charges}, reverse=True):
        energies = {str(entry.name): float(entry.formation_energy(vbm=thermo.vbm, fermi_level=0.0))
                    for entry in entries if int(entry.charge_state) == charge}
        if not energies:
            continue
        lowest = min(energies.values())
        near = {name: energy - lowest for name, energy in energies.items() if energy - lowest <= window_kt * kt}
        if charge in chosen and chosen[charge] not in energies:
            raise ValueError(f"{defect}: configuration {chosen[charge]!r} is not a q = {charge:+d} entry in doped; "
                             f"those are {sorted(energies)}")
        if len(near) > 1 and charge not in chosen:
            raise ValueError(
                f"{defect} has {len(near)} configurations in charge state q = {charge:+d} within "
                f"{window_kt:g} kT ({window_kt * kt:.3g} eV) of the lowest: {', '.join(sorted(near))}. Say which one "
                f"the spectrum for q = {charge:+d} is, with configurations: {{{charge}: <name>}} in the defects file. "
                "None is picked silently."
            )
        name = chosen.get(charge, min(energies, key=energies.get))
        weights = {n: np.exp(-(e - lowest) / kt) for n, e in energies.items()}
        record[str(charge)] = {
            "configuration": name, "above_lowest_eV": energies[name] - lowest,
            "share_of_charge_state": float(weights[name] / sum(weights.values())),
            "configurations_within_window": sorted(near), "window_eV": window_kt * kt,
        }
    return record


# ---------------------------------------------------------------------------
# Builders (part 2)
# ---------------------------------------------------------------------------


def _half_width(structure) -> float:
    from .hessian import perpendicular_widths

    return float(perpendicular_widths(structure.lattice).min() / 2.0)


def _excess(positions, intensities, kind, units, *, volume_a3, perturbed_radius, intensity_units, record) -> Spectrum:
    return Spectrum(positions=np.asarray(positions, dtype=float), intensities=np.asarray(intensities, dtype=float),
                    kind=kind, units=units, is_stick=False,
                    metadata={"quantity": "per_defect_excess", "intensity_units": intensity_units,
                              "supercell_volume_A3": float(volume_a3), "defects_per_cell": 1,
                              "perturbed_radius_ang": float(perturbed_radius), **record})


def ir_integrated_absorption(intensities_e2_amu, refractive_index: float) -> np.ndarray:
    """int alpha dnu per unit concentration of each mode (cm): |z_m|^2
    e^2 / (12 n c^2 eps0 u), part 5. ``intensities_e2_amu``: |z_m|^2, as
    ``ir_spectrum_from_arrays`` gives it."""
    if refractive_index <= 0:
        raise ValueError(f"refractive_index must be positive, got {refractive_index}")
    return IR_INTEGRATED_ABSORPTION_CM * np.asarray(intensities_e2_amu, dtype=float) / float(refractive_index)


def _ir_cross_section(spectrum: Spectrum, grid: np.ndarray, linewidth: float, refractive_index: float) -> np.ndarray:
    """sigma(nu) of one cell, cm^2: each mode's integrated absorption on a
    Lorentzian of FWHM ``linewidth``, area one."""
    strengths = ir_integrated_absorption(spectrum.intensities, refractive_index)
    out = np.zeros_like(grid)
    for position, strength in zip(spectrum.positions, strengths):
        out += strength * lorentzian(grid, float(position), linewidth)
    return out


def ir_excess(
    defect_dir,
    bulk_dir,
    grid_cm1: np.ndarray | None = None,
    *,
    linewidth_cm1: float,
    refractive_index: float | None = None,
    perturbed_radius: float | None = None,
    fill=None,
    born_from=None,
    drop_below_cm1: float = 5.0,
) -> tuple[Spectrum, Spectrum]:
    """``(dS, S_bulk)`` for IR (part 5): the defect cell's absorption cross-
    section minus the bulk's for the same volume, per defect, in cm^2, and
    the bulk's absorption coefficient alpha(nu) in cm^-1, both on
    ``grid_cm1`` (by default 0 to past the highest mode, a tenth of a
    linewidth apart). ``refractive_index``: the host's at these wavenumbers,
    by default sqrt(eps_inf) from the bulk's Born-charge run. ``fill``:
    for a ``--displace-within`` defect calculation, its filler (``hessian.py``)."""
    from .ir import gamma_point_ir_spectrum, is_partial_hessian_directory, mode_cell, parse_born_charges

    if linewidth_cm1 <= 0:
        raise ValueError(f"linewidth_cm1 must be positive, got {linewidth_cm1}")
    if fill is None and is_partial_hessian_directory(defect_dir):
        raise ValueError(_CLAMPED_REFUSAL.format(directory=defect_dir))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        bulk = gamma_point_ir_spectrum(bulk_dir, drop_below_cm1=drop_below_cm1)
        defect = gamma_point_ir_spectrum(defect_dir, drop_below_cm1=drop_below_cm1, fill=fill, born_from=born_from)
    grid = _stick_grid([bulk.positions, defect.positions], linewidth_cm1, lowest=0.0) if grid_cm1 is None else \
        np.asarray(grid_cm1, dtype=float)
    bulk_cell, defect_cell = mode_cell(bulk_dir), mode_cell(defect_dir)
    if refractive_index is None:
        _, eps_inf = parse_born_charges(bulk_dir)
        refractive_index, n_from = float(np.sqrt(np.trace(eps_inf) / 3.0)), "sqrt(eps_inf) of the bulk"
    else:
        n_from = "given"
    ratio = defect_cell.volume / bulk_cell.volume
    sigma_bulk = _ir_cross_section(bulk, grid, linewidth_cm1, refractive_index)
    delta = _ir_cross_section(defect, grid, linewidth_cm1, refractive_index) - ratio * sigma_bulk
    alpha_bulk = sigma_bulk / (bulk_cell.volume * 1e-24)
    record = {
        "technique": "IR", "defect_dir": str(defect_dir), "bulk_dir": str(bulk_dir),
        "refractive_index": refractive_index, "refractive_index_from": n_from, "linewidth_cm1": linewidth_cm1,
        "line_shape": "lorentzian, area one", "defect_mode_source": defect.metadata.get("mode_source"),
        # Where the defect's Born charges came from: its own LEPSILON, or a
        # donor, with the donor's identity, cell hash, electron count and
        # the neutral-response approximation (ir.gamma_point_ir_spectrum).
        "born_charges": {
            "from": defect.metadata.get("born_from", str(defect_dir)),
            "born_charge_sum": defect.metadata.get("born_charge_sum"),
            **{k: defect.metadata[k] for k in ("born_from_cell", "born_from_poscar_sha256", "supercell_poscar_sha256",
                                               "born_from_charge", "born_response", "born_approximation")
               if k in defect.metadata},
        },
        "limits": "no local-field factor; inside the host's reststrahlen band the bulk absorbs 1e4-1e5 cm^-1 "
                  "and a dilute-perturbation transmission picture does not apply there",
    }
    excess = _excess(grid, delta, "ir", "cm-1", volume_a3=defect_cell.volume,
                     perturbed_radius=perturbed_radius or _half_width(defect_cell), intensity_units="cm^2",
                     record=record)
    bulk_spectrum = Spectrum(positions=grid, intensities=alpha_bulk, kind="ir", units="cm-1", is_stick=False,
                             metadata={"quantity": "bulk_absorption_coefficient", "intensity_units": "cm^-1",
                                       "supercell_volume_A3": bulk_cell.volume, **record})
    return excess, bulk_spectrum


def optical_excess(
    defect_dir,
    bulk_dir,
    grid_eV: np.ndarray | None = None,
    *,
    component: str = "isotropic",
    local_field_effects: bool | None = None,
    perturbed_radius: float | None = None,
) -> tuple[Spectrum, Spectrum]:
    """``(dS, S_bulk)`` for UV-Vis, routed through
    ``optical.absorption_cross_section`` (cm^2 per defect) and
    ``absorption_coefficient`` (cm^-1), on the bulk's grid where the
    cross-section covers it."""
    from . import optical

    defect = optical.parse_optical_calculation(defect_dir, local_field_effects=local_field_effects)
    bulk = optical.parse_optical_calculation(bulk_dir, local_field_effects=local_field_effects)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sigma = optical.absorption_cross_section(defect, bulk, component=component)
    alpha = optical.absorption_coefficient(bulk, component=component)
    grid = np.asarray(alpha.positions if grid_eV is None else grid_eV, dtype=float)
    lo, hi = float(sigma.positions.min()), float(sigma.positions.max())
    grid = grid[(grid >= lo) & (grid <= hi)]
    if grid.size < 2:
        raise ValueError(f"the cross-section of {defect_dir} covers {lo:.3g}-{hi:.3g} eV, outside the bulk's grid")
    md = sigma.metadata
    structure = defect.structure
    radius = perturbed_radius or (_half_width(structure) if structure is not None else None)
    if radius is None:
        raise ValueError(f"{defect_dir}: no structure to take a perturbed radius from; pass perturbed_radius")
    record = {"technique": "optical", "defect_dir": str(defect_dir), "bulk_dir": str(bulk_dir),
              "component": component, "supercell_nonlinearity": md.get("supercell_nonlinearity"),
              "warnings": [str(w.message) for w in caught]}
    excess = _excess(grid, np.interp(grid, sigma.positions, sigma.intensities), "optical", "eV",
                     volume_a3=md["supercell_volume_A3"], perturbed_radius=radius, intensity_units="cm^2",
                     record=record)
    bulk_spectrum = Spectrum(positions=grid, intensities=np.interp(grid, alpha.positions, alpha.intensities),
                             kind="optical", units="eV", is_stick=False,
                             metadata={"quantity": "bulk_absorption_coefficient", "intensity_units": "cm^-1",
                                       "bulk_dir": str(bulk_dir), "component": component})
    return excess, bulk_spectrum


def eels_excess(
    defect_dir,
    bulk_dir,
    *,
    component: str = "isotropic",
    local_field_effects: bool | None = None,
    perturbed_radius: float | None = None,
) -> tuple[Spectrum, Spectrum]:
    """``(dS, S_bulk)`` for EELS (part 2b). Intensities are the loss
    L = -Im(1/eps) (``optical.loss_function``, the rule of
    ``energy_loss_function``): L(eps_bulk), and V (L(eps_defect) -
    L(eps_bulk)) in cm^3 per defect. The linear quantity rides in
    ``metadata["linear"]`` for ``transformed`` to sum: eps_bulk, and
    dQ = V (eps_defect - eps_bulk) in cm^3. On the bulk's own energies
    where the defect's cover them, the defect's eps splined onto them
    (``optical._complex_eps``, as the UV-Vis cross-section); no
    broadening beyond the runs' own (CSHIFT, eta). Refused when either
    run has no real part of eps."""
    from . import optical

    defect = optical.parse_optical_calculation(defect_dir, local_field_effects=local_field_effects)
    bulk = optical.parse_optical_calculation(bulk_dir, local_field_effects=local_field_effects)
    for directory, diel in ((defect_dir, defect), (bulk_dir, bulk)):
        eps1, eps2 = optical._eps1_eps2(diel, component)
        if not np.all(np.isfinite(eps1)) or (not np.any(eps1) and np.any(eps2)):
            raise ValueError(f"{directory}: the {component} dielectric function has no real part (eps1 missing or "
                             "all zero). The loss -Im(1/eps) needs eps1 as well as eps2: rerun so that the real part "
                             "is written (VASP LOPTICS writes both blocks)")
    if defect.structure is None:
        raise ValueError(f"{defect_dir}: no structure to take the supercell volume from")
    lo, hi = float(defect.energies_eV.min()), float(defect.energies_eV.max())
    grid = np.asarray(bulk.energies_eV, dtype=float)
    grid = grid[(grid >= lo) & (grid <= hi)]
    if grid.size < 2:
        raise ValueError(f"the dielectric function of {defect_dir} covers {lo:.3g}-{hi:.3g} eV, outside the "
                         "bulk's grid")
    eps_bulk = optical._complex_eps(bulk, component, grid)
    eps_defect = optical._complex_eps(defect, component, grid)
    volume_a3 = float(defect.structure.volume)
    volume_cm3 = volume_a3 * 1e-24
    delta = volume_cm3 * (eps_defect - eps_bulk)
    loss_bulk = optical.loss_function(eps_bulk)
    radius = perturbed_radius or _half_width(defect.structure)
    record = {"technique": "eels", "defect_dir": str(defect_dir), "bulk_dir": str(bulk_dir), "component": component,
              "linear": {"quantity": "dielectric_function_excess", "units": "cm^3", "real": delta.real,
                         "imag": delta.imag}}
    excess = _excess(grid, volume_cm3 * (optical.loss_function(eps_defect) - loss_bulk), "optical", "eV",
                     volume_a3=volume_a3, perturbed_radius=radius, intensity_units="cm^3", record=record)
    bulk_spectrum = Spectrum(positions=grid, intensities=loss_bulk, kind="optical", units="eV", is_stick=False,
                             metadata={"quantity": "bulk_energy_loss_function", "intensity_units": "dimensionless",
                                       "bulk_dir": str(bulk_dir), "component": component,
                                       "linear": {"quantity": "dielectric_function", "units": "dimensionless",
                                                  "real": eps_bulk.real, "imag": eps_bulk.imag}})
    return excess, bulk_spectrum


# The bulk's lines closer than this are one line (degenerate members): the
# "strongest line" Raman intensities are relative to.
LINE_MERGE_CM1 = 0.1


_CLAMPED_REFUSAL = (
    "{directory} is a --displace-within calculation, and with no filler its modes are those of a clamped "
    "crystal: a few local modes, not the cell's. The excess is the whole defect cell less the bulk, so it needs "
    "the cell's modes: give a filler (fill=, CLI --fill bulk --bulk-fc DIR or --fill mlip --model M)."
)


def _stick_grid(position_sets, linewidth: float, lowest: float | None = None) -> np.ndarray:
    """A grid for broadened lines: their range and 20 linewidths beyond,
    a tenth of a linewidth apart (at least 2000 and at most 200000
    points), starting no lower than ``lowest``."""
    values = np.concatenate([np.asarray(p, dtype=float).ravel() for p in position_sets])
    lo, hi = float(values.min()) - 20 * linewidth, float(values.max()) + 20 * linewidth
    if lowest is not None:
        lo = max(lo, lowest)
    points = int(np.clip((hi - lo) / (linewidth / 10.0), 2000, 200000)) + 1
    return np.linspace(lo, hi, points)


def _broadened(positions, intensities, grid, linewidth) -> np.ndarray:
    out = np.zeros_like(np.asarray(grid, dtype=float))
    for position, intensity in zip(positions, intensities):
        out += float(intensity) * lorentzian(grid, float(position), linewidth)
    return out


def _structure_of(directory: Path):
    """The cell of a calculation directory: POSCAR or CONTCAR, else the
    vasprun.xml's structure."""
    from pymatgen.core import Structure

    for name in ("POSCAR", "CONTCAR"):
        if (directory / name).exists():
            return Structure.from_file(directory / name)
    run = _vasprun_path(directory)
    from pymatgen.io.vasp.outputs import Vasprun

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Vasprun(str(run), parse_dos=False, parse_eigen=False, parse_potcar_file=False).final_structure


def _vasprun_path(directory: Path) -> Path:
    for name in ("vasprun.xml", "vasprun.xml.gz"):
        if (Path(directory) / name).exists():
            return Path(directory) / name
    raise FileNotFoundError(f"no vasprun.xml in {directory}")


def _raman_source(source, *, fill=None, bulk_tensors=None):
    """``(activity sticks, cell volume A^3, cell or None, route)`` of a Raman
    calculation (``raman_manifest.yaml``) or of an IR ``--with-epsilon``
    one (atomic Raman tensors)."""
    import yaml

    source = Path(source)
    if (source / "raman_manifest.yaml").exists():
        from .raman import parse_raman_calculation

        provenance = yaml.safe_load((source / "raman_manifest.yaml").read_text())["provenance"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            spectrum = parse_raman_calculation(source)
        return spectrum, float(provenance["cell_volume_ang3"]), None, "per-mode d(eps)/dQ"
    if (source / "partial_hessian.yaml").exists() or (source / "phonopy_disp.yaml").exists():
        from .atomic_raman import atomic_raman_spectrum
        from .ir import mode_cell

        if fill is None and (source / "partial_hessian.yaml").exists():
            raise ValueError(_CLAMPED_REFUSAL.format(directory=source))

        cell = mode_cell(source)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            spectrum = atomic_raman_spectrum(source, fill=fill, bulk_tensors=bulk_tensors)
        return spectrum, float(cell.volume), cell, "atomic Raman tensors"
    raise ValueError(f"{source} is neither a 'spec raman setup' calculation (raman_manifest.yaml) nor an "
                     "'spec ir setup --with-epsilon' one")


def raman_excess(
    defect_source,
    bulk_source,
    grid_cm1: np.ndarray | None = None,
    *,
    linewidth_cm1: float,
    perturbed_radius: float | None = None,
    fill=None,
    bulk_tensors=None,
) -> tuple[Spectrum, Spectrum]:
    """``(dS, S_bulk)`` for Raman from two calculations (``_raman_source``):
    see ``raman_excess_from_spectra``."""
    defect, v_def, cell, defect_route = _raman_source(defect_source, fill=fill, bulk_tensors=bulk_tensors)
    bulk, v_bulk, _, bulk_route = _raman_source(bulk_source)
    radius = perturbed_radius or (_half_width(cell) if cell is not None else v_def ** (1 / 3) / 2)
    record = {"defect_source": str(defect_source), "bulk_source": str(bulk_source), "defect_route": defect_route,
              "bulk_route": bulk_route, "perturbed_radius_from": "given" if perturbed_radius else
              ("half the defect cell's smallest width" if cell is not None else "half the cube root of the cell volume")}
    return raman_excess_from_spectra(defect, v_def, bulk, v_bulk, grid_cm1, linewidth_cm1=linewidth_cm1,
                                     perturbed_radius=radius, record=record)


def raman_excess_from_spectra(
    defect: Spectrum,
    defect_volume_a3: float,
    bulk: Spectrum,
    bulk_volume_a3: float,
    grid_cm1: np.ndarray | None,
    *,
    linewidth_cm1: float,
    perturbed_radius: float,
    record: dict | None = None,
) -> tuple[Spectrum, Spectrum]:
    """``(dS, S_bulk)`` for Raman, relative: the bulk's spectrum per volume
    with its strongest line (degenerate members summed) of area one, and
    what one defect adds to it, from the two cells' activity sticks. Only
    relative intensities: an absolute cross-section needs the laser
    frequency and resonance."""
    if linewidth_cm1 <= 0:
        raise ValueError(f"linewidth_cm1 must be positive, got {linewidth_cm1}")
    grid = _stick_grid([bulk.positions, defect.positions], linewidth_cm1, lowest=0.0) if grid_cm1 is None else \
        np.asarray(grid_cm1, dtype=float)
    order = np.argsort(bulk.positions)
    positions, activities = np.asarray(bulk.positions)[order], np.asarray(bulk.intensities)[order]
    lines, current = [], [positions[0], activities[0]]
    for position, activity in zip(positions[1:], activities[1:]):
        if position - current[0] <= LINE_MERGE_CM1:
            current[1] += activity
        else:
            lines.append(tuple(current))
            current = [position, activity]
    lines.append(tuple(current))
    strongest_at, strongest = max(lines, key=lambda line: line[1])
    if strongest <= 0:
        raise ValueError("the bulk has no Raman-active line to be relative to")
    bulk_cell = _broadened(bulk.positions, bulk.intensities, grid, linewidth_cm1)
    defect_cell = _broadened(defect.positions, defect.intensities, grid, linewidth_cm1)
    per_volume = strongest / (bulk_volume_a3 * 1e-24)
    record = {
        "technique": "Raman", "linewidth_cm1": linewidth_cm1, **(record or {}),
        "relative_to": f"the bulk's strongest line, at {strongest_at:.2f} cm^-1, area one per volume",
        "limits": "relative intensities only: no absolute Raman cross-section (laser frequency, resonance)",
    }
    excess = _excess(grid, (defect_cell - defect_volume_a3 / bulk_volume_a3 * bulk_cell) / per_volume, "raman",
                     "cm-1", volume_a3=defect_volume_a3, perturbed_radius=perturbed_radius,
                     intensity_units="cm^3, relative", record=record)
    bulk_spectrum = Spectrum(positions=grid, intensities=bulk_cell / strongest, kind="raman", units="cm-1",
                             is_stick=False, metadata={"quantity": "bulk_raman_relative",
                                                       "intensity_units": "relative (strongest bulk line area 1)",
                                                       **record})
    return excess, bulk_spectrum


def photoemission_excess(
    defect_dir,
    bulk_dir,
    grid_eV: np.ndarray | None = None,
    *,
    perturbed_radius: float | None = None,
    **options,
) -> tuple[Spectrum, Spectrum]:
    """``(dS, S_bulk)`` for photoemission: the excess cross-section-
    weighted PDOS per defect, through ``compare_bulk_defect_pdos`` with
    its own occupied-only and energy rules (``options`` go to it), and the
    bulk's per volume. Each calculation's energy zero is its own E_F, as
    that module takes it."""
    from .photoemission import compare_bulk_defect_pdos

    defect_dir, bulk_dir = Path(defect_dir), Path(bulk_dir)
    result = compare_bulk_defect_pdos(str(_vasprun_path(bulk_dir)), str(_vasprun_path(defect_dir)), **options)
    bulk, defect = result["bulk"], result["defect"]
    defect_cell, bulk_cell = _structure_of(defect_dir), _structure_of(bulk_dir)
    record = {"defect_dir": str(defect_dir), "bulk_dir": str(bulk_dir), "options": options}
    return pdos_excess_from_spectra(defect, defect_cell.volume, bulk, bulk_cell.volume, grid_eV,
                                    perturbed_radius=perturbed_radius or _half_width(defect_cell), record=record)


def pdos_excess_from_spectra(
    defect: Spectrum,
    defect_volume_a3: float,
    bulk: Spectrum,
    bulk_volume_a3: float,
    grid_eV: np.ndarray | None = None,
    *,
    perturbed_radius: float,
    record: dict | None = None,
) -> tuple[Spectrum, Spectrum]:
    """``(dS, S_bulk)`` for photoemission from the two cells' weighted PDOS
    (``compare_bulk_defect_pdos``): the defect cell's minus the bulk's for
    the same volume, per defect, and the bulk's per volume."""
    grid = np.asarray(bulk.positions if grid_eV is None else grid_eV, dtype=float)
    lo, hi = float(np.min(defect.positions)), float(np.max(defect.positions))
    grid = grid[(grid >= lo) & (grid <= hi)]
    if grid.size < 2:
        raise ValueError(f"the defect's PDOS ({lo:.3g}-{hi:.3g} eV) does not overlap the bulk's grid")
    order_b, order_d = np.argsort(bulk.positions), np.argsort(defect.positions)
    on_bulk = np.interp(grid, np.asarray(bulk.positions)[order_b], np.asarray(bulk.intensities)[order_b])
    on_defect = np.interp(grid, np.asarray(defect.positions)[order_d], np.asarray(defect.intensities)[order_d])
    ratio = defect_volume_a3 / bulk_volume_a3
    record = {"technique": "photoemission", "energy_zero": "each calculation's own E_F (photoemission.py)",
              **(record or {})}
    excess = _excess(grid, on_defect - ratio * on_bulk, "photoemission", "eV", volume_a3=defect_volume_a3,
                     perturbed_radius=perturbed_radius, intensity_units="weighted states/eV", record=record)
    bulk_spectrum = Spectrum(positions=grid, intensities=on_bulk / (bulk_volume_a3 * 1e-24), kind="photoemission",
                             units="eV", is_stick=False,
                             metadata={"quantity": "bulk_pdos_per_volume", "intensity_units": "weighted states/eV/cm^3",
                                       **record})
    return excess, bulk_spectrum


def site_shift_excess(
    technique: str,
    defect_dir,
    bulk_dir,
    grid: np.ndarray | None = None,
    *,
    species: str,
    linewidth: float,
    radius: float,
    defect_frac_coords=None,
    level: str | None = None,
    charge: int = 0,
    alignment_eV: float | None = None,
) -> tuple[Spectrum, Spectrum]:
    """``(dS, S_bulk)`` for NMR or XPS of ``species``, site-resolved. The
    bulk's line is its ``species`` sites' lines, area one, each at its own
    shift against the species' bulk mean (one line at zero where the sites
    are all equivalent). One defect moves the n_R sites within ``radius``,
    each from its own bulk site's line (``geometry.pair_sites``) to its
    shift against the same mean; an atom the defect cell has not, a
    vacancy or the site a substitution took, takes its line away. Against
    the species mean alone, each site's shift would carry its own site's
    offset, and a host with inequivalent sites (NFPP's O 1s spans 1.8 eV)
    would show as defect signal. N times the recorded
    ``affected_per_defect_cm3`` is the fraction of nuclei affected,
    N n_R / n_species. A charged XPS cell needs ``alignment_eV``, as
    ``spec xps parse`` refuses one without."""
    from .geometry import pair_sites

    defect_dir, bulk_dir = Path(defect_dir), Path(bulk_dir)
    cells = {d: _structure_of(d) if any((d / n).exists() for n in ("POSCAR", "CONTCAR")) else None
             for d in (defect_dir, bulk_dir)}
    if technique == "nmr":
        from .nmr import g0_constant, nmr_shifts, parse_nmr_calculation, shifts_vs_distance

        defect = parse_nmr_calculation(defect_dir, structure=cells[defect_dir])
        bulk = parse_nmr_calculation(bulk_dir, structure=cells[bulk_dir])
        structure = defect.structure or _structure_of(defect_dir)
        frac = _defect_position(defect, defect_frac_coords, defect_dir)
        rows = shifts_vs_distance(defect, structure, frac, reference=bulk)
        # The bulk's own sites against its mean: a second parse, since
        # nmr_shifts reads "reference is result" as self-referencing near a
        # defect.
        own = nmr_shifts(bulk, parse_nmr_calculation(bulk_dir, structure=cells[bulk_dir]))
        bulk_values = {site.index: float(value) for site, value in zip(bulk.sites, own)}
        key, kind, units = "shift_ppm", "nmr", "ppm"
        # Each cell adds its own G=0 term to every shielding (nmr.py, "G=0
        # handling"); against an external bulk they differ, and the
        # difference sits in every shift as a constant. nmr_shifts has
        # warned of it, through shifts_vs_distance above; recorded here.
        g0_offset = g0_constant(bulk) - g0_constant(defect)
    elif technique == "xps":
        from .geometry import distance_table
        from .xps import core_level_shifts, parse_xps_calculation

        if level is None:
            raise ValueError("XPS needs the core level (level=, CLI --level)")
        if charge != 0 and alignment_eV is None:
            raise ValueError(
                f"{defect_dir} is a charged supercell (q = {charge:+d}), and its core levels sit on an energy zero "
                "displaced from the bulk's by of order a volt. Give its alignment in the defects file "
                "(alignment: {q: eV}), as 'spec xps parse' needs --alignment for it."
            )
        defect = parse_xps_calculation(defect_dir, levels=[level], structure=cells[defect_dir])
        bulk = parse_xps_calculation(bulk_dir, levels=[level], structure=cells[bulk_dir])
        structure = defect.structure or _structure_of(defect_dir)
        frac = _defect_position(defect, defect_frac_coords, defect_dir)
        shifts = _per_atom(core_level_shifts(defect, bulk, level, alignment_shift=alignment_eV or 0.0),
                           defect, structure, species, level, defect_dir)
        rows = distance_table(structure, frac, list(shifts), [species] * len(shifts), list(shifts.values()),
                              value_key="shift_eV")
        with warnings.catch_warnings():
            # "a different supercell with alignment 0": a second parse of the same one.
            warnings.simplefilter("ignore", UserWarning)
            own = core_level_shifts(bulk, parse_xps_calculation(bulk_dir, levels=[level], structure=cells[bulk_dir]),
                                    level)
        bulk_structure = bulk.structure or _structure_of(bulk_dir)
        bulk_values = _per_atom(own, bulk, bulk_structure, species, level, bulk_dir)
        key, kind, units = "shift_eV", "xps", "eV"
    else:
        raise ValueError(f"site_shift_excess is for nmr and xps, not {technique!r}")
    bulk_structure = bulk.structure or _structure_of(bulk_dir)
    count = sum(1 for site in bulk_structure if site.specie.symbol == species)
    if count == 0:
        raise ValueError(f"the bulk has no {species}")
    bulk_values = {j: value for j, value in bulk_values.items() if bulk_structure[j].specie.symbol == species}
    if len(bulk_values) != count or not all(np.isfinite(v) for v in bulk_values.values()):
        raise ValueError(f"{bulk_dir}: not every {species} atom of the bulk has a value")
    pairing = pair_sites(structure, bulk_structure, species)
    for label, cell, indices in (("removed from", bulk_structure, pairing["removed"]),
                                 ("added to", structure, pairing["added"])):
        beyond = [i for i in indices if cell.lattice.get_distance_and_image(frac, cell[i].frac_coords)[0] > radius]
        if beyond:
            raise ValueError(
                f"{defect_dir}: {len(beyond)} {species} atom(s) {label} the defect cell lie beyond R = {radius:g} A "
                "of the defect: the defect is not where its position says, or the two cells are not one supercell"
            )
    record = {"defect_dir": str(defect_dir), "bulk_dir": str(bulk_dir), "level": level,
              "alignment_eV": alignment_eV, "charge": charge,
              "pairing": {"largest_displacement_ang": pairing["largest_displacement_ang"],
                          "tolerance_ang": pairing["tolerance_ang"],
                          "removed": pairing["removed"], "added": pairing["added"]}}
    if technique == "nmr":
        record["g0_offset_in_shifts_ppm"] = g0_offset
        record["validity"] = {"defect": defect.validity, "bulk": bulk.validity}
    partners = {row["site_index"]: pairing["partners"].get(row["site_index"])
                for row in rows if row["species"] == species}
    return site_excess_from_rows(rows, value_key=key, species=species, grid=grid, linewidth=linewidth,
                                 radius=radius, species_density_cm3=count / (bulk_structure.volume * 1e-24),
                                 kind=kind, units=units, volume_a3=structure.volume, record=record,
                                 bulk_shifts=bulk_values, partners=partners, removed=pairing["removed"])


def _defect_position(result, defect_frac_coords, directory):
    frac = defect_frac_coords if defect_frac_coords is not None else result.metadata.get("defect_frac_coords")
    if frac is None:
        raise ValueError(f"{directory}: where is the defect? Give defect_frac_coords in the defects file")
    return frac


#: ``generate_xps_calculation``'s default: its manifest lists one site per
#: group of equivalent sites at this tolerance, with the group's size.
XPS_SYMPREC = 0.01


def _per_atom(values: dict[int, float], result, structure, species: str, level: str, directory) -> dict[int, float]:
    """``{atom: value}`` for every ``species`` atom of ``structure``, from
    an XPS result's ``{site: value}`` at ``level``. A calculation set up on
    symmetry-inequivalent sites reports one site per group of equivalent
    ones, with the group's size as its multiplicity; each atom takes its
    group's value. Every group (``SpacegroupAnalyzer`` at ``XPS_SYMPREC``)
    must hold one reported site of that multiplicity, or this refuses:
    which atoms a site stands for is then not known."""
    reported = {s.index: s.multiplicity for s in result.sites
                if s.level == level and str(s.species) == species and s.index in values}
    atoms = _atoms_of_sites(reported, structure, species, directory, f"{species} {level}")
    return {i: float(values[site]) for i, site in atoms.items()}


def _atoms_of_sites(reported: dict[int, int], structure, species: str, directory, what: str) -> dict[int, int]:
    """``{atom: the reported site standing for it}`` for every ``species``
    atom of ``structure``, from ``{site: multiplicity}``: a calculation set
    up on symmetry-inequivalent sites reports one site per group of
    equivalent atoms (``SpacegroupAnalyzer`` at ``XPS_SYMPREC``, which is
    also ``generate_xas_calculation``'s default), with the group's size. A
    group without exactly one reported site of that multiplicity is
    refused: which atoms a site stands for is then not known."""
    atoms = [i for i, site in enumerate(structure) if site.specie.symbol == species]
    if set(reported) == set(atoms):
        return {i: i for i in atoms}
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    groups = SpacegroupAnalyzer(structure, symprec=XPS_SYMPREC).get_symmetrized_structure().equivalent_indices
    out: dict[int, int] = {}
    for group in groups:
        if structure[group[0]].specie.symbol != species:
            continue
        sites = [i for i in group if i in reported]
        if len(sites) != 1 or reported[sites[0]] != len(group):
            raise ValueError(
                f"{directory}: its {what} sites and multiplicities "
                f"({', '.join(f'{i}: {reported[i]}' for i in sites) or 'none'}) do not match a group of "
                f"{len(group)} equivalent atoms at symprec {XPS_SYMPREC}, so which atoms each site stands for is "
                "not known. Set it up on every atom, or at the symprec it was set up with."
            )
        out.update({i: sites[0] for i in group})
    return out


def site_excess_from_rows(
    rows: list[dict],
    *,
    value_key: str,
    species: str,
    grid: np.ndarray | None,
    linewidth: float,
    radius: float,
    species_density_cm3: float,
    kind: str,
    units: str,
    volume_a3: float,
    record: dict | None = None,
    bulk_shifts: dict[int, float] | None = None,
    partners: dict[int, int | None] | None = None,
    removed=(),
    line=lorentzian,
) -> tuple[Spectrum, Spectrum]:
    """``(dS, S_bulk)`` from a ``shifts_vs_distance`` table referenced to
    the bulk's species mean. dS is per defect, in cm^3: N dS added to the
    bulk line moves the fraction N n_R / n_species of its area.

    With ``bulk_shifts`` (``{bulk atom: its shift against the same mean}``,
    every ``species`` atom of the bulk), the bulk's line is its atoms'
    lines, area one. Each of the n_R rows within ``radius`` moves from its
    own bulk site's line (``partners``: ``{row site: bulk atom}``, None for
    an atom the bulk has not) to its shift, and each bulk atom in
    ``removed`` (no partner: a vacancy, a substituted site) takes its line
    away. Without, the bulk is one line at zero and each row moves from
    it: right only where every ``species`` atom of the host is one site,
    as in CdTe.

    ``line(grid, position, linewidth)``: one atom's line, of area one (the
    fraction above counts atoms, so a line of another area would scale
    it). Every line here is drawn with it: the bulk's, each row's at its
    shift and at its own site, and each removed atom's. By default a
    Lorentzian of FWHM ``linewidth``; another (a quadrupole doublet, say)
    is recorded as ``line_shape``, its ``description`` or else its name.
    With ``grid=None`` the grid reaches 20 linewidths past the largest
    shift, so a line wider than that needs a grid given."""
    near = [row for row in rows if row["species"] == species and row["distance_ang"] <= radius]
    far = [row for row in rows if row["species"] == species and row["distance_ang"] > radius]
    if not near:
        raise ValueError(f"no {species} within {radius:g} A of the defect")
    if bulk_shifts is None:
        offsets, own = {}, {row["site_index"]: 0.0 for row in near + far}
        removed = ()
    else:
        if partners is None:
            raise ValueError("bulk_shifts needs partners: which bulk atom each row's site is")
        offsets = {int(j): float(v) for j, v in bulk_shifts.items()}
        own = {row["site_index"]: (None if partners.get(row["site_index"]) is None
                                   else offsets[partners[row["site_index"]]]) for row in near + far}
    if grid is None:
        reach = max([abs(float(row[value_key])) for row in near] + [abs(v) for v in offsets.values()])
        grid = _stick_grid([[-reach, reach]], linewidth)
    grid = np.asarray(grid, dtype=float)
    if offsets:
        bulk_line = sum(line(grid, v, linewidth) for v in offsets.values()) / len(offsets)
    else:
        bulk_line = line(grid, 0.0, linewidth)
    moved = np.zeros_like(grid)
    for row in near:
        moved += line(grid, float(row[value_key]), linewidth)
        if own[row["site_index"]] is not None:
            moved -= line(grid, own[row["site_index"]], linewidth)
    for j in removed:
        moved -= line(grid, offsets[int(j)], linewidth)

    def against_own(row):
        reference = own[row["site_index"]]
        return float(row[value_key]) - (reference if reference is not None else 0.0)

    beyond = max((abs(against_own(row)) for row in far), default=0.0)
    if beyond > linewidth / 2:
        warnings.warn(f"a {species} site beyond R = {radius:g} A is shifted by {beyond:.3g} {units} from its own "
                      "bulk site, more than half the linewidth: R leaves part of the defect out.", stacklevel=2)
    record = {
        "technique": kind.upper(), "species": species, "radius_ang": radius, "linewidth": linewidth,
        "sites_within_radius": len(near), "affected_per_defect_cm3": len(near) / species_density_cm3,
        "species_density_cm-3": species_density_cm3, "largest_shift_beyond_radius": beyond,
        "referenced_to": "each site's own bulk site" if offsets else "one bulk line at zero",
        "bulk_sites": len(offsets) or None,
        "bulk_site_spread": (max(offsets.values()) - min(offsets.values())) if offsets else 0.0,
        "removed_per_defect": len(removed),
        "added_per_defect": sum(1 for row in near if own[row["site_index"]] is None),
        "sites": [{"site_index": int(r["site_index"]), "distance_ang": float(r["distance_ang"]),
                   "shift": float(r[value_key]),
                   "bulk_site": None if partners is None or partners.get(r["site_index"]) is None
                   else int(partners[r["site_index"]]),
                   "shift_against_own_site": against_own(r) if own[r["site_index"]] is not None else None}
                  for r in near],
        # The default is left unrecorded, so the output is the one before
        # line= existed.
        **({} if line is lorentzian else
           {"line_shape": getattr(line, "description", None) or getattr(line, "__name__", repr(line))}),
        **(record or {}),
    }
    excess = _excess(grid, moved / species_density_cm3, kind, units, volume_a3=volume_a3, perturbed_radius=radius,
                     intensity_units="cm^3 (of the bulk line's area one)", record=record)
    bulk_spectrum = Spectrum(positions=grid, intensities=bulk_line, kind=kind, units=units, is_stick=False,
                             metadata={"quantity": "bulk_line", "intensity_units": f"per {units}, area one",
                                       **record})
    return excess, bulk_spectrum


#: A cell whose converged total magnetisation is below this (muB) is closed
#: shell. The smallest open shell, one unpaired electron (S = 1/2), gives a
#: spin-only 2<S_z> = g_e S = 1.00 muB (g_e = 2.0023, CODATA); half of it
#: separates the two, the same 0.5 muB ``nmr.MAGNETIC_CENTRE_THRESHOLD_MU_B``
#: takes for one site's moment.
CLOSED_SHELL_MU_B = 0.5


def _read_nmr_cell(directory):
    """``nmr.parse_nmr_calculation`` of ``directory``, on its own POSCAR or
    CONTCAR when it has one. One function, so tests can stand in for VASP."""
    from .nmr import parse_nmr_calculation

    directory = Path(directory)
    cell = _structure_of(directory) if any((directory / n).exists() for n in ("POSCAR", "CONTCAR")) else None
    return parse_nmr_calculation(directory, structure=cell)


def _paramagnetic_cell(directory, *, species, spin, temperature_k, g_electron, include_core_polarisation,
                       closed_shell_allowed: bool, flip_dirs=None, group_spins=None, group_sites=None):
    """``(result, structure, {atom: Fermi-contact shift, ppm}, record)`` of one
    hyperfine cell, for every ``species`` atom, at ``temperature_k`` by the
    Curie law (``nmr._paramagnetic_site_shifts``: VASP's coupling, which is
    per cell <S_z>, made each site's B_hf; ``paramagnetic.py``). The
    orbital term is the caller's. A closed-shell cell is refused unless
    ``closed_shell_allowed`` (a diamagnetic host): its contact shifts are
    then zero, which is what no unpaired spin means. With ``group_spins``
    (``{group: S}``) and ``flip_dirs`` (``{group: DIR}``, spin-flip
    calculations of this cell), each group of centres has its own S
    (``paramagnetic_flip.group_site_shifts``) instead of one ``spin``."""
    from .nmr import _magnetic_centres, _paramagnetic_site_shifts

    result = _read_nmr_cell(directory)
    structure = result.structure or _structure_of(Path(directory))
    if result.calc_type != "hyperfine":
        raise ValueError(f"{directory}: a {result.calc_type!r} calculation, not a hyperfine one (LHYPERFINE): "
                         "a paramagnetic shift is its Fermi-contact term, which only a hyperfine run gives")
    evidence = ((result.metadata or {}).get("nmr_validity") or {}).get("evidence") or {}
    total = evidence.get("total_magnetisation_mu_b")
    closed = (total is not None and abs(float(total)) < CLOSED_SHELL_MU_B) or (spin is not None and float(spin) == 0)
    atoms = [i for i, site in enumerate(result.sites) if site.species == species]
    if closed:
        if not closed_shell_allowed:
            raise ValueError(
                f"{directory} is closed shell (total magnetisation {total} muB, S = {spin}) and is given as "
                "paramagnetic: it has no unpaired spin, so no Fermi-contact shift, and the Curie conversion "
                "divides by its <S_z>. Its NMR is shielding: 'spec sample --technique nmr' on an LCHIMAG run. "
                f"(Closed shell: S = 0, or below {CLOSED_SHELL_MU_B} muB.)"
            )
        return result, structure, {i: 0.0 for i in atoms}, {
            "closed_shell": True, "total_magnetisation_mu_b": total,
            "contact": "zero: a closed-shell cell has no unpaired spin"}
    if group_spins is not None or flip_dirs or group_sites:
        from .paramagnetic_flip import group_site_shifts

        if group_spins is None:
            raise ValueError(f"{directory}: flip_dirs and group_sites need group_spins, the S of each group of "
                             "centres")
        flip_dirs = dict(flip_dirs or {})
        flips = {group: _read_nmr_cell(path) for group, path in flip_dirs.items()}
        shifts, _, inputs = group_site_shifts(
            result, flips, group_spins=group_spins, group_sites=group_sites, g_electron=g_electron,
            temperature_k=temperature_k, include_core_polarisation=include_core_polarisation,
            orbital_shift_ppm=0.0, orbital_shift_source="added by spec sample",
            labels={"reference": str(directory), **{g: str(path) for g, path in flip_dirs.items()}})
        n_centres = inputs["n_magnetic_centres"]
        inputs = {**inputs, "flip_dirs": {g: str(path) for g, path in flip_dirs.items()}}
    else:
        if spin is None:
            raise ValueError(f"{directory}: give the spin S of its magnetic centres (--spin, or spin: {{q: S}})")
        n_centres = sum(c["n_sites"] for c in _magnetic_centres(result))
        if n_centres == 0:
            raise ValueError(
                f"{directory}: no local moment above the magnetic-centre threshold was read from its OUTCAR, so "
                "the number of centres, which <S_z>/S is checked against, is not known")
        shifts, _, inputs = _paramagnetic_site_shifts(
            result, spin=float(spin), g_electron=g_electron, temperature_k=temperature_k,
            n_magnetic_centres=n_centres, include_core_polarisation=include_core_polarisation,
            orbital_shift_ppm=0.0, orbital_shift_source="added by spec sample")
    contact = {i: float(shifts[i]) for i in atoms}
    missing = [i for i, v in contact.items() if not np.isfinite(v)]
    if missing:
        raise ValueError(f"{directory}: {len(missing)} {species} atom(s) have no hyperfine coupling or no "
                         "gyromagnetic ratio (NGYROMAG); every one is needed")
    inputs = {k: v for k, v in inputs.items() if not k.startswith("orbital") and k != "complete"}
    return result, structure, contact, {"closed_shell": False, "n_magnetic_centres": n_centres, **inputs}


def _orbital_deviations(shielding_dir, bulk_shielding, structure, species, what) -> tuple[dict, dict]:
    """``({atom: orbital shift against the bulk's species mean}, record)``
    from an LCHIMAG cell of the same atoms as the hyperfine cell
    ``structure`` (``nmr.nmr_shifts`` against the bulk's shielding run)."""
    from .nmr import g0_constant, nmr_shifts

    # Two parses: nmr_shifts reads "reference is result" as self-referencing.
    cell, bulk = _read_nmr_cell(shielding_dir), _read_nmr_cell(bulk_shielding)
    if cell.calc_type != "shielding" or bulk.calc_type != "shielding":
        raise ValueError(f"{shielding_dir}, {bulk_shielding}: the orbital term needs shielding (LCHIMAG) runs")
    other = cell.structure or _structure_of(Path(shielding_dir))
    if len(other) != len(structure) or any(a.specie != b.specie for a, b in zip(other, structure)) or np.max(
            np.abs((other.frac_coords - structure.frac_coords + 0.5) % 1.0 - 0.5)) > 1e-3:
        raise ValueError(f"{shielding_dir} is not the cell of {what}: the same atoms, in the same order and "
                         "place, are needed to add each atom's orbital shift to its contact shift")
    values = nmr_shifts(cell, bulk)
    deviations = {i: float(values[i]) for i, site in enumerate(cell.sites) if site.species == species}
    if not all(np.isfinite(v) for v in deviations.values()):
        raise ValueError(f"{shielding_dir}: not every {species} atom has a shielding")
    return deviations, {"shielding_dir": str(shielding_dir), "validity": cell.validity,
                        "g0_offset_in_shifts_ppm": g0_constant(bulk) - g0_constant(cell)}


def paramagnetic_nmr_excess(
    defect_dir,
    bulk_dir,
    grid: np.ndarray | None = None,
    *,
    species: str,
    linewidth: float,
    radius: float,
    temperature_k: float | None,
    spin: float | None,
    bulk_spin: float | None,
    g_electron: float,
    include_core_polarisation: bool,
    orbital_shift_ppm: float,
    orbital_shift_source: str,
    shielding_dir=None,
    bulk_shielding=None,
    defect_frac_coords=None,
    charge: int = 0,
    flip_dirs=None,
    group_spins=None,
    group_sites=None,
) -> tuple[Spectrum, Spectrum]:
    """``(dS, S_bulk)`` for the paramagnetic NMR of ``species``, site by
    site, at ``temperature_k``. Each atom's shift is

        delta_i = delta_FC,i(T) + delta_orb + d_orb,i

    delta_FC,i the Fermi-contact shift of its hyperfine (LHYPERFINE) cell
    by the Curie law, g_e mu_B S(S+1) B_hf,i / (3 k_B T)
    (``paramagnetic.contact_shift``); delta_orb the stated orbital shift
    of the species (``orbital_shift_source``, as ``spec nmr parse
    --paramagnetic`` takes it); d_orb,i, given shielding (LCHIMAG) cells
    of the same atoms (``shielding_dir``, ``bulk_shielding``), each atom's
    orbital shift against the bulk's mean, else zero. The shifts are
    absolute: a contact shift is a displacement from the diamagnetic
    position, not against a reference.

    The bulk's line is its ``species`` atoms' lines at their shifts, area
    one. The defect cell's atoms within ``radius`` replace their own bulk
    atoms' lines (``geometry.pair_sites``), as in ``site_shift_excess``,
    through ``site_excess_from_rows``. Every line is one atom's, linear
    in N, and nothing transforms the sum: ``non_additivity`` is recorded
    as zero.

    ``spin``: S of the defect cell's magnetic centres; ``bulk_spin`` the
    host's. A closed-shell defect cell (S = 0, or a converged
    magnetisation below ``CLOSED_SHELL_MU_B``) is refused: given as
    paramagnetic, it is not. A closed-shell bulk is a diamagnetic host,
    its contact shifts zero. ``temperature_k`` has no default.

    A defect cell whose centres are not alike (a dopant with its own S, or
    antiparallel to the host) takes ``group_spins`` (``{group: S}``),
    ``flip_dirs`` (``{group: DIR}``, the same cell with that group's
    spins reversed, one per group but one) and optionally
    ``group_sites`` (``{group: species or site indices}``): each group
    then enters with its own S(S+1), every centre along the field
    (``paramagnetic_flip.py``), and ``spin`` is not used for it. Without
    them, such a cell is refused (``nmr._paramagnetic_site_shifts``)."""
    from .geometry import distance_table, pair_sites

    if temperature_k is None:
        raise ValueError("a paramagnetic shift goes as 1/T: give the temperature it is measured at "
                         "(spec sample --shift-temperature K); it has no default")
    if temperature_k <= 0:
        raise ValueError(f"the measurement temperature must be positive, got {temperature_k} K")
    if (shielding_dir is None) != (bulk_shielding is None):
        raise ValueError(f"{defect_dir}: the orbital term per atom needs shielding cells of both the defect state "
                         "(shielding_dirs: {q: DIR}) and the bulk (--bulk-shielding), or of neither")
    common = dict(species=species, temperature_k=temperature_k, g_electron=g_electron,
                  include_core_polarisation=include_core_polarisation)
    defect, structure, contact, defect_record = _paramagnetic_cell(
        defect_dir, spin=None if group_spins is not None else spin, closed_shell_allowed=False,
        flip_dirs=flip_dirs, group_spins=group_spins, group_sites=group_sites, **common)
    _, bulk_structure, bulk_contact, bulk_record = _paramagnetic_cell(bulk_dir, spin=bulk_spin,
                                                                      closed_shell_allowed=True, **common)
    if not bulk_contact:
        raise ValueError(f"the bulk has no {species}")
    orbital_record = {"orbital_shift_ppm": orbital_shift_ppm, "orbital_shift_source": orbital_shift_source,
                      "per_atom": shielding_dir is not None}
    deviations, bulk_deviations = dict.fromkeys(contact, 0.0), dict.fromkeys(bulk_contact, 0.0)
    if shielding_dir is not None:
        deviations, orbital_record["defect"] = _orbital_deviations(shielding_dir, bulk_shielding, structure,
                                                                   species, defect_dir)
        bulk_deviations, orbital_record["bulk"] = _orbital_deviations(bulk_shielding, bulk_shielding,
                                                                      bulk_structure, species, bulk_dir)
    shifts = {i: contact[i] + orbital_shift_ppm + deviations[i] for i in contact}
    bulk_values = {j: bulk_contact[j] + orbital_shift_ppm + bulk_deviations[j] for j in bulk_contact}
    frac = _defect_position(defect, defect_frac_coords, defect_dir)
    pairing = pair_sites(structure, bulk_structure, species)
    for label, cell, indices in (("removed from", bulk_structure, pairing["removed"]),
                                 ("added to", structure, pairing["added"])):
        beyond = [i for i in indices if cell.lattice.get_distance_and_image(frac, cell[i].frac_coords)[0] > radius]
        if beyond:
            raise ValueError(
                f"{defect_dir}: {len(beyond)} {species} atom(s) {label} the defect cell lie beyond R = {radius:g} A "
                "of the defect: the defect is not where its position says, or the two cells are not one supercell")
    rows = distance_table(structure, frac, list(shifts), [species] * len(shifts), list(shifts.values()),
                          value_key="shift_ppm")
    record = {
        "defect_dir": str(defect_dir), "bulk_dir": str(bulk_dir), "charge": charge,
        "shift_kind": "paramagnetic (Fermi contact + orbital)", "temperature_K": temperature_k, "law": "curie",
        "paramagnetic": {"defect": defect_record, "bulk": bulk_record}, "orbital": orbital_record,
        "contact_ppm": {"defect": {int(i): v for i, v in contact.items()},
                        "bulk": {int(j): v for j, v in bulk_contact.items()}},
        "validity": {"defect": defect.validity},
        "non_additivity": {"value": 0.0, "why": "each line is one atom's: the sample is linear in N and is not "
                                                "transformed after the sum"},
        "pairing": {"largest_displacement_ang": pairing["largest_displacement_ang"],
                    "tolerance_ang": pairing["tolerance_ang"],
                    "removed": pairing["removed"], "added": pairing["added"]},
    }
    partners = {row["site_index"]: pairing["partners"].get(row["site_index"]) for row in rows}
    return site_excess_from_rows(rows, value_key="shift_ppm", species=species, grid=grid, linewidth=linewidth,
                                 radius=radius,
                                 species_density_cm3=len(bulk_values) / (bulk_structure.volume * 1e-24),
                                 kind="nmr", units="ppm", volume_a3=structure.volume, record=record,
                                 bulk_shifts=bulk_values, partners=partners, removed=pairing["removed"])


# ---------------------------------------------------------------------------
# Quadrupole routes: 57Fe Moessbauer doublets and the NMR EFG (C_Q, eta)
# ---------------------------------------------------------------------------

#: What each quadrupole route sums: ``(value key, unit, Spectrum kind)``.
#: ``mossbauer``: |Delta E_Q| of 57Fe in mm/s, Doppler velocity
#: (``nmr.mossbauer_quadrupole_splitting_mm_s``); ``c_q``: |C_Q| = |e Q
#: V_zz / h| in MHz (a powder measures its magnitude); ``eta``: the EFG
#: asymmetry, dimensionless, 0 to 1.
QUADRUPOLE_QUANTITIES = {
    "mossbauer": ("splitting_mm_s", "mm/s", "mossbauer"),
    "c_q": ("c_q_mhz", "MHz", "efg"),
    "eta": ("eta", "1", "efg"),
}

#: The note every Moessbauer excess carries (docs/techniques.md).
MOSSBAUER_NOTE = (
    "Quadrupole doublets only: every 57Fe doublet is centred at zero velocity, because the isomer shift is not "
    "computed (it needs the contact density at the nucleus and a calibration against measured shifts, which "
    "this package does not do). Each site's area is its 57Fe count: equal natural abundance and equal "
    "Lamb-Moessbauer factor at every Fe site, a thin absorber, a random powder (equal doublet lines)."
)


def _quadrupole_doublet(grid, splitting, linewidth):
    """One 57Fe site's zero-field powder doublet, area one: two Lorentzians
    of FWHM ``linewidth`` at -|Delta E_Q|/2 and +|Delta E_Q|/2 about a zero
    isomer shift. Equal halves: the two 3/2 -> 1/2 transitions of a
    randomly oriented thin absorber have equal intensity (P. Guetlich, E.
    Bill, A. X. Trautwein, Moessbauer Spectroscopy and Transition Metal
    Chemistry, Springer 2011, ch. 4, electric quadrupole interaction)."""
    half = abs(float(splitting)) / 2.0
    return 0.5 * (lorentzian(grid, -half, linewidth) + lorentzian(grid, half, linewidth))


_quadrupole_doublet.description = "57Fe quadrupole doublet at +-|dE_Q|/2, isomer shift zero, Lorentzian halves"


def _quadrupole_values(result, structure, species: str, quantity: str, where) -> dict[int, float]:
    """``{atom: value}`` for every ``species`` atom of a parsed LEFG run,
    refusing an atom without one."""
    values = {}
    for site in result.sites:
        if structure[site.index].specie.symbol != species:
            continue
        if quantity == "mossbauer":
            value = site.quadrupole_splitting_mm_s
        elif quantity == "c_q":
            value = None if site.c_q_mhz is None else abs(site.c_q_mhz)
        else:
            value = site.eta_efg
        if value is None or not np.isfinite(value):
            raise ValueError(
                f"{where}: {species} atom {site.index} has no {QUADRUPOLE_QUANTITIES[quantity][0]}: "
                + ("no quadrupole moment is known for it (set QUAD_EFG in the run, or add a sourced value "
                   "to nmr.QUAD_EFG_MOMENTS)" if quantity == "c_q" else "it is not an LEFG run")
            )
        values[site.index] = float(value)
    count = sum(1 for s in structure if s.specie.symbol == species)
    if len(values) != count:
        raise ValueError(f"{where}: {count - len(values)} of its {count} {species} atoms have no EFG")
    return values


def check_quadrupole_species(quantity: str, species: str) -> None:
    """Refuse a species the route cannot observe. Moessbauer is 57Fe only
    (the one isotope whose Q and E_gamma are in ``nmr``). The EFG route
    needs a quadrupolar isotope (I > 1/2, ``nmr.QUAD_EFG_MOMENTS`` not
    None); Fe has none: its 160 mb is the 57Fe Moessbauer state's."""
    from .nmr import QUAD_EFG_MOMENTS

    if quantity == "mossbauer":
        if species != "Fe":
            raise ValueError(f"Moessbauer here is 57Fe only, not {species}: no other isotope's excited-state Q "
                             "and gamma energy are in the package")
        return
    if species == "Fe":
        raise ValueError("Fe has no quadrupolar NMR isotope (57Fe is I = 1/2 in its ground state); its 160 mb is "
                         "the Moessbauer state's: use --technique mossbauer")
    if species in QUAD_EFG_MOMENTS and QUAD_EFG_MOMENTS[species] is None:
        raise ValueError(f"{species} has no quadrupolar isotope (I <= 1/2, nmr.QUAD_EFG_MOMENTS), so it has no "
                         "C_Q or eta to observe")


def quadrupole_excess_from_results(
    defect,
    bulk,
    *,
    structure,
    bulk_structure,
    defect_frac_coords,
    quantity: str,
    species: str,
    linewidth: float,
    radius: float,
    grid: np.ndarray | None = None,
    record: dict | None = None,
    where="the defect cell",
) -> tuple[Spectrum, Spectrum]:
    """``(dS, S_bulk)`` from two parsed LEFG runs (``nmr.NMRResult``).

    ``quantity="mossbauer"``: each Fe atom is one 57Fe doublet of area one
    at +-|Delta E_Q|/2 (mm/s, isomer shift zero, ``MOSSBAUER_NOTE``), so a
    site's area fraction is its share of the Fe atoms. ``"c_q"``, ``"eta"``:
    each ``species`` atom is one Lorentzian of area one at its |C_Q| (MHz)
    or eta (dimensionless): a site-weighted distribution.

    The sum is ``site_excess_from_rows``'s: the bulk's lines, area one;
    each atom within ``radius`` of the defect moves from its own bulk
    site's line (``geometry.pair_sites``) to its own; an atom the defect
    cell has not (a vacancy, the site a substitution took) takes its line
    away. Counting atoms is linear in N: N dS added to the bulk is the
    sample's lines, with no remainder but the overlap of defects (part 3)."""
    from .geometry import distance_table, pair_sites

    if quantity not in QUADRUPOLE_QUANTITIES:
        raise ValueError(f"quantity is one of {', '.join(QUADRUPOLE_QUANTITIES)}, not {quantity!r}")
    check_quadrupole_species(quantity, species)
    key, units, kind = QUADRUPOLE_QUANTITIES[quantity]
    count = sum(1 for site in bulk_structure if site.specie.symbol == species)
    if count == 0:
        raise ValueError(f"the bulk has no {species}")
    bulk_values = _quadrupole_values(bulk, bulk_structure, species, quantity, "the bulk")
    own = _quadrupole_values(defect, structure, species, quantity, where)
    frac = defect_frac_coords
    rows = distance_table(structure, frac, list(own), [species] * len(own), list(own.values()), value_key=key)
    pairing = pair_sites(structure, bulk_structure, species)
    for label, cell, indices in (("removed from", bulk_structure, pairing["removed"]),
                                 ("added to", structure, pairing["added"])):
        beyond = [i for i in indices if cell.lattice.get_distance_and_image(frac, cell[i].frac_coords)[0] > radius]
        if beyond:
            raise ValueError(
                f"{where}: {len(beyond)} {species} atom(s) {label} the defect cell lie beyond R = {radius:g} A "
                "of the defect: the defect is not where its position says, or the two cells are not one supercell"
            )
    if quantity == "mossbauer":
        about = {"isotope": "57Fe", "isomer_shift_mm_s": 0.0, "notes": MOSSBAUER_NOTE}
    else:
        about = {"notes": f"{species} {'|C_Q| (MHz)' if quantity == 'c_q' else 'EFG asymmetry eta'}: one "
                          "Lorentzian of area one per atom, a site-weighted distribution, not a lineshape"}
    record = {"quantity_summed": quantity, "value_units": units, **about,
              "pairing": {"largest_displacement_ang": pairing["largest_displacement_ang"],
                          "tolerance_ang": pairing["tolerance_ang"],
                          "removed": pairing["removed"], "added": pairing["added"]},
              **(record or {})}
    partners = {row["site_index"]: pairing["partners"].get(row["site_index"]) for row in rows}
    excess, bulk_spectrum = site_excess_from_rows(
        rows, value_key=key, species=species, grid=grid, linewidth=linewidth, radius=radius,
        species_density_cm3=count / (bulk_structure.volume * 1e-24), kind=kind, units=units,
        volume_a3=structure.volume, record=record, bulk_shifts=bulk_values, partners=partners,
        removed=pairing["removed"], line=_quadrupole_doublet if quantity == "mossbauer" else lorentzian)
    # site_excess_from_rows names the technique by kind; this one's is the quantity's.
    for spectrum in (excess, bulk_spectrum):
        spectrum.metadata["technique"] = "MOSSBAUER" if quantity == "mossbauer" else f"EFG ({quantity})"
    return excess, bulk_spectrum


def quadrupole_excess(
    defect_dir,
    bulk_dir,
    grid: np.ndarray | None = None,
    *,
    quantity: str,
    species: str,
    linewidth: float,
    radius: float,
    defect_frac_coords=None,
    charge: int = 0,
) -> tuple[Spectrum, Spectrum]:
    """``quadrupole_excess_from_results`` for two LEFG run directories,
    parsed with ``nmr.parse_nmr_calculation``. The EFG is a ground-state
    density property and nothing here sits on an energy zero, so a charged
    cell needs no alignment."""
    from .nmr import parse_nmr_calculation

    check_quadrupole_species(quantity, species)  # before any parse
    defect_dir, bulk_dir = Path(defect_dir), Path(bulk_dir)
    cells = {d: _structure_of(d) if any((d / n).exists() for n in ("POSCAR", "CONTCAR")) else None
             for d in (defect_dir, bulk_dir)}
    defect = parse_nmr_calculation(defect_dir, structure=cells[defect_dir])
    bulk = parse_nmr_calculation(bulk_dir, structure=cells[bulk_dir])
    structure = defect.structure or _structure_of(defect_dir)
    bulk_structure = bulk.structure or _structure_of(bulk_dir)
    frac = _defect_position(defect, defect_frac_coords, defect_dir)
    return quadrupole_excess_from_results(
        defect, bulk, structure=structure, bulk_structure=bulk_structure, defect_frac_coords=frac,
        quantity=quantity, species=species, linewidth=linewidth, radius=radius, grid=grid, where=defect_dir,
        record={"defect_dir": str(defect_dir), "bulk_dir": str(bulk_dir), "charge": charge,
                "validity": {"defect": defect.validity, "bulk": bulk.validity}})


def xas_excess(
    defect_dir,
    bulk_dir,
    grid_eV: np.ndarray | None = None,
    *,
    radius: float,
    alignment_eV: float | None = None,
) -> tuple[Spectrum, Spectrum]:
    """``(dS, S_bulk)`` for XAS from two ``spec xas setup`` calculations:
    see ``xas_excess_from_sites``. The host's absorber density comes from
    the bulk's POSCAR, the defect's volume from its own.

    Where the bulk's absorbers are several inequivalent sites, each
    absorber within ``radius`` moves from its own bulk site's spectrum
    (``_own_xas_sites``: sites paired by position, ``geometry.pair_sites``),
    as NMR and XPS do, so the bulk must be set up on the supercell the
    defect cell was made from. Where they are all one site, its spectrum is
    every absorber's own, and the bulk may be any cell of the host."""
    import yaml

    from .xas import parse_xas_calculation

    defect_dir, bulk_dir = Path(defect_dir), Path(bulk_dir)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        defect, bulk = parse_xas_calculation(defect_dir), parse_xas_calculation(bulk_dir)
    bulk_structure, defect_structure = _structure_of(bulk_dir), _structure_of(defect_dir)
    species = next(iter(bulk["sites"].values())).metadata.get("species")
    count = sum(1 for site in bulk_structure if site.specie.symbol == species)
    if count == 0:
        raise DopantEdgeError(f"{bulk_dir}: the bulk cell has no {species} atom, so there is no host absorber to "
                              f"take an excess per; for a dopant's own edge use --dopant-edge {species}")
    sites, own, removed = defect["sites"], None, ()
    record = {"defect_dir": str(defect_dir), "bulk_dir": str(bulk_dir)}
    if len(bulk["sites"]) > 1:
        manifest = yaml.safe_load((defect_dir / "xas_manifest.yaml").read_text()) or {}
        frac = (manifest.get("provenance") or {}).get("defect_frac_coords")
        if frac is None:
            raise ValueError(f"{defect_dir}: its manifest records no defect_frac_coords: set it up with them")
        sites, own, removed, pairing = _own_xas_sites(defect["sites"], bulk["sites"], defect_structure,
                                                      bulk_structure, species, radius, frac, defect_dir, bulk_dir)
        record["pairing"] = pairing
    return xas_excess_from_sites(
        sites, bulk["sites"], grid_eV, radius=radius, alignment_eV=alignment_eV,
        absorber_density_cm3=count / (bulk_structure.volume * 1e-24), defect_volume_a3=defect_structure.volume,
        record=record, own=own, removed=removed,
    )


def _own_xas_sites(defect_sites, bulk_sites, structure, bulk_structure, species, radius, defect_frac_coords,
                   defect_dir, bulk_dir):
    """The defect's absorbers within ``radius``, one per atom, each with
    its own bulk site's spectrum (``None`` for an absorber the bulk has
    not), and the bulk spectra of the absorbers the defect cell has not:
    ``(sites, own, removed, pairing record)``. Both calculations report
    one site per group of equivalent atoms, expanded here to every atom."""
    from .core import Spectrum
    from .geometry import pair_sites

    def multiplicities(spectra):
        return {int(i): int(s.metadata.get("multiplicity", 1)) for i, s in spectra.items()}

    of_defect_atom = _atoms_of_sites(multiplicities(defect_sites), structure, species, defect_dir,
                                     f"{species} absorber")
    of_bulk_atom = _atoms_of_sites(multiplicities(bulk_sites), bulk_structure, species, bulk_dir,
                                   f"{species} absorber")
    try:
        pairing = pair_sites(structure, bulk_structure, species)
    except ValueError as exc:
        raise ValueError(
            f"{exc}. The bulk's {species} absorbers are {len(bulk_sites)} inequivalent sites, so each of the "
            "defect's must be compared with its own: set the bulk XAS up on the bulk supercell the defect cell was "
            "made from."
        ) from exc
    frac = np.asarray(defect_frac_coords, dtype=float)
    sites, own = {}, {}
    for atom, site in of_defect_atom.items():
        spectrum = defect_sites[site]
        distance = spectrum.metadata.get("distance_to_defect")
        if distance is None or float(distance) > radius:
            continue
        sites[atom] = Spectrum(positions=spectrum.positions, intensities=spectrum.intensities, kind=spectrum.kind,
                               units=spectrum.units, is_stick=spectrum.is_stick,
                               metadata={**spectrum.metadata, "multiplicity": 1, "reported_site": site})
        partner = pairing["partners"].get(atom)
        own[atom] = None if partner is None else bulk_sites[of_bulk_atom[partner]]
    removed = []
    for j in pairing["removed"]:
        distance = bulk_structure.lattice.get_distance_and_image(frac, bulk_structure[j].frac_coords)[0]
        if distance > radius:
            raise ValueError(
                f"{defect_dir}: a {species} absorber the defect cell has not lies {distance:.3g} A from the defect, "
                f"beyond R = {radius:g} A: the defect is not where its position says, or the cells are not one "
                "supercell"
            )
        removed.append(bulk_sites[of_bulk_atom[j]])
    record = {"largest_displacement_ang": pairing["largest_displacement_ang"],
              "tolerance_ang": pairing["tolerance_ang"], "removed": pairing["removed"], "added": pairing["added"],
              "bulk_sites": len(bulk_sites)}
    return sites, own, removed, record


def xas_excess_from_sites(
    sites: dict[int, Spectrum],
    bulk_sites: dict[int, Spectrum],
    grid_eV: np.ndarray | None = None,
    *,
    radius: float,
    absorber_density_cm3: float,
    defect_volume_a3: float,
    alignment_eV: float | None = None,
    record: dict | None = None,
    own: dict | None = None,
    removed=(),
) -> tuple[Spectrum, Spectrum]:
    """``(dS, S_bulk)`` for XAS, site-resolved: the bulk's spectrum per
    absorber (its sites' multiplicity-weighted mean), and one defect's
    absorbers within ``radius`` (``distance_to_defect``) each moved to
    their own, multiplicities counted, per host absorber. Spectra of a
    charged cell must be aligned: ``alignment_eV`` shifts them, and
    ``xas.require_aligned`` refuses them otherwise.

    Each absorber moves from the bulk's mean, unless ``own`` gives its own
    bulk site's spectrum (``{site: Spectrum}``, ``None`` for an absorber
    the bulk has not), and each spectrum in ``removed``, a bulk absorber
    the defect cell has not (a vacancy, the site a substitution took), is
    taken away. The mean is right only where the bulk's absorbers are all
    one site: otherwise each absorber's own site's difference from the
    mean shows as defect signal (``xas_excess`` pairs them).

    Every absorber within ``radius`` must have its own calculation. One
    set up beyond the setup's ``max_radius`` reads the shared far-site
    calculation (``shares_dir_with``), whose spectrum may be another site
    altogether, so a ``radius`` past the setup's is refused.

    The sum is on the energies every spectrum it uses covers: the bulk's
    sites, the absorbers within ``radius`` and the removed ones. FEFF writes
    each site on its own absolute window, which moves with its edge (NFPP:
    55 eV windows up to 0.6 eV apart), so the grid is the first bulk site's
    points within that common range, and ``energy_range_eV`` and
    ``trimmed_eV`` record what was kept. Spectra that share less than half
    the bulk's window are not on one energy scale and are refused. A given
    ``grid_eV`` must be covered by all of them.

    The excess and the bulk keep the kind and units of the spectra given:
    mu(E) (``xas``, eV) or chi(k) (``exafs``, A^-1), which are summed the
    same way, absorber by absorber. Spectra of two quantities are refused.
    ``alignment_eV`` moves an energy axis only: chi(k) is not shifted
    rigidly by a change of E0, since k = sqrt(2 m_e (E - E0)) / hbar, so a
    nonzero one on another axis is refused."""
    from .charge import manual_alignment
    from .xas import require_aligned

    if not absorber_density_cm3 > 0:
        raise DopantEdgeError(f"the host's absorber density is {absorber_density_cm3!r} cm^-3: an edge the host has "
                              "no absorber of has no excess per host absorber (use the dopant-edge route)")
    borrowed = sorted((float(s.metadata["distance_to_defect"]), index, s.metadata["shares_dir_with"])
                      for index, s in sites.items()
                      if s.metadata.get("shares_dir_with") is not None
                      and s.metadata.get("distance_to_defect") is not None
                      and float(s.metadata["distance_to_defect"]) <= radius)
    if borrowed:
        listed = ", ".join(f"{index} at {distance:.3g} A reads site {source}'s"
                           for distance, index, source in borrowed[:5])
        raise ValueError(
            f"{len(borrowed)} absorber(s) within R = {radius:g} A of the defect have no calculation of their own "
            f"({listed}{', ...' if len(borrowed) > 5 else ''}): they lie beyond the max_radius the defect was set "
            f"up with and read the shared far-site calculation. Sum with a radius below {borrowed[0][0]:.3g} A, or "
            f"set the defect up again with --max-radius {radius:g} or more."
        )
    references = list(bulk_sites.values())
    kind, units = references[0].kind, references[0].units
    quantities = {(s.kind, s.units) for s in [*references, *sites.values(), *removed,
                                              *(s for s in (own or {}).values() if s is not None)]}
    if len(quantities) > 1:
        raise ValueError(
            f"the spectra are not one quantity: {', '.join(f'{k} in {u}' for k, u in sorted(quantities))}. "
            "Sum mu(E) with mu(E) and chi(k) with chi(k)."
        )
    if alignment_eV and units != "eV":
        raise ValueError(
            f"alignment_eV = {alignment_eV:g} eV is a shift of the energy zero, and these spectra are on {units}: "
            "a change of E0 does not move chi(k) rigidly (k = sqrt(2 m_e (E - E0)) / hbar). Align the mu(E) the "
            "chi(k) is extracted from instead."
        )
    sites = dict(sites)
    if alignment_eV is not None:
        alignment = manual_alignment(float(alignment_eV), source="defects file")
        for index, spectrum in sites.items():
            shifted = spectrum.shifted(alignment.delta_v_eV)
            shifted.metadata.update(alignment.as_metadata())
            sites[index] = shifted
    require_aligned({f"site {i}": s for i, s in sites.items()}, caller="sample.xas_excess")
    weights = np.array([float(s.metadata.get("multiplicity", 1)) for s in references])
    within = {}
    for index, spectrum in sites.items():
        distance = spectrum.metadata.get("distance_to_defect")
        if distance is None:
            raise ValueError(f"site {index} has no distance_to_defect: set the calculation up with --defect-frac-coords")
        if float(distance) <= radius:
            within[index] = spectrum
    if not within:
        raise ValueError(f"no absorber within {radius:g} A of the defect")
    used = {f"bulk site {i}": s for i, s in bulk_sites.items()}
    used.update({f"site {i}": s for i, s in within.items()})
    used.update({f"removed absorber {k}": s for k, s in enumerate(removed)})
    grid, energy_record = _common_xas_grid(used, references[0], grid_eV, units)
    mean_bulk = sum(w * np.interp(grid, s.positions, s.intensities) for w, s in zip(weights, references)) / weights.sum()
    moved, distances, affected = np.zeros_like(grid), [], 0.0
    for index, spectrum in within.items():
        distance = spectrum.metadata["distance_to_defect"]
        multiplicity = float(spectrum.metadata.get("multiplicity", 1))
        if own is None:
            reference = mean_bulk
        elif own[index] is None:  # an absorber the bulk has not: nothing moves away
            reference = np.zeros_like(grid)
        else:
            reference = np.interp(grid, own[index].positions, own[index].intensities)
        moved += multiplicity * (np.interp(grid, spectrum.positions, spectrum.intensities) - reference)
        distances.append(float(distance))
        affected += multiplicity
    for spectrum in removed:
        moved -= np.interp(grid, spectrum.positions, spectrum.intensities)
    record = {"technique": kind.upper(), "species": references[0].metadata.get("species"), "radius_ang": radius,
              **energy_record,
              "absorbers_within_radius": affected, "distances_ang": distances,
              "affected_per_defect_cm3": affected / absorber_density_cm3,
              "absorber_density_cm-3": absorber_density_cm3, "alignment_eV": alignment_eV,
              "referenced_to": "the bulk's mean" if own is None else "each absorber's own bulk site",
              "removed_per_defect": len(removed), **(record or {})}
    excess = _excess(grid, moved / absorber_density_cm3, kind, units, volume_a3=defect_volume_a3,
                     perturbed_radius=radius, intensity_units="cm^3 (per host absorber)", record=record)
    bulk_spectrum = Spectrum(positions=grid, intensities=mean_bulk, kind=kind, units=units, is_stick=False,
                             metadata={"quantity": f"bulk_{kind}_per_absorber", "intensity_units": "per absorber",
                                       "aligned": True, **record})
    return excess, bulk_spectrum


class DopantEdgeError(ValueError):
    """A dopant-edge XAS sum that cannot be made: the edge element is in the
    host (use the host-edge route), absent from a defect cell, or held by no
    defect of the sample, which would be a division by zero absorbers."""


def xas_dopant_edge_from_sites(
    sites: dict[int, Spectrum],
    *,
    absorbers_per_cell: int,
    defect_volume_a3: float,
    perturbed_radius: float,
    alignment_eV: float | None = None,
    record: dict | None = None,
) -> tuple[Spectrum, Spectrum]:
    """``(sum, zero)`` for a dopant's own edge in one defect cell: the sum
    of its absorbers' spectra, sum_sites multiplicity * mu_site (per defect,
    not per absorber), and a zero "bulk" on the same grid, since the host
    has no such absorber. ``absorbers_per_cell``, the atoms of the element
    in the cell's structure, is recorded as ``dopant_absorbers_per_defect``
    and must equal the sites' multiplicities: every absorber is counted
    once. ``dopant_edge_average`` divides the sample's sum by the
    concentration-weighted absorber count. Charged cells must be aligned,
    as for ``xas_excess_from_sites``."""
    from .charge import manual_alignment
    from .xas import require_aligned

    if absorbers_per_cell <= 0:
        raise DopantEdgeError("the defect cell has no absorber of the edge's element: it adds nothing to the "
                              "dopant edge; leave it out of the sum")
    if not sites:
        raise DopantEdgeError("no absorber spectrum to sum")
    quantities = {(s.kind, s.units) for s in sites.values()}
    if len(quantities) > 1:
        raise ValueError(f"the spectra are not one quantity: {sorted(quantities)}")
    first = next(iter(sites.values()))
    kind, units = first.kind, first.units
    if alignment_eV and units != "eV":
        raise ValueError(f"alignment_eV = {alignment_eV:g} eV shifts an energy zero; these spectra are on {units}")
    sites = dict(sites)
    if alignment_eV is not None:
        alignment = manual_alignment(float(alignment_eV), source="defects file")
        for index, spectrum in sites.items():
            shifted = spectrum.shifted(alignment.delta_v_eV)
            shifted.metadata.update(alignment.as_metadata())
            sites[index] = shifted
    require_aligned({f"site {i}": s for i, s in sites.items()}, caller="sample.xas_dopant_edge")
    shared = sorted(i for i, s in sites.items() if s.metadata.get("shares_dir_with") is not None)
    if shared:
        raise DopantEdgeError(f"site(s) {shared} read another site's calculation (beyond the setup's max_radius): "
                              "every dopant absorber needs its own; set the defect up with a larger --max-radius")
    counted = sum(float(s.metadata.get("multiplicity", 1)) for s in sites.values())
    if abs(counted - absorbers_per_cell) > 1e-9:
        raise DopantEdgeError(f"the sites' multiplicities count {counted:g} absorbers and the cell has "
                              f"{absorbers_per_cell}: each must be counted once")
    grid, energy_record = _common_xas_grid({f"site {i}": s for i, s in sites.items()}, first, None, units)
    total = sum(float(s.metadata.get("multiplicity", 1)) * np.interp(grid, s.positions, s.intensities)
                for s in sites.values())
    note = ("dopant edge: an element the host has not, so there is no bulk term and no excess; the sample "
            "spectrum is the per-absorber average over every dopant absorber, weighted by concentration")
    record = {"technique": kind.upper(), "species": first.metadata.get("species"), "dopant_edge": True,
              "dopant_absorbers_per_defect": int(absorbers_per_cell), "alignment_eV": alignment_eV,
              "notes": note, **energy_record, **(record or {})}
    summed = _excess(grid, total, kind, units, volume_a3=defect_volume_a3, perturbed_radius=perturbed_radius,
                     intensity_units="per defect (sum over its dopant absorbers)", record=record)
    summed.metadata["quantity"] = "per_defect_dopant_edge_sum"
    zero = Spectrum(positions=grid, intensities=np.zeros_like(grid), kind=kind, units=units, is_stick=False,
                    metadata={"quantity": "no_bulk_term", "intensity_units": "per dopant absorber", "aligned": True,
                              **record})
    return summed, zero


def xas_dopant_edge(defect_dir, bulk_dir, *, species: str, radius: float,
                    alignment_eV: float | None = None) -> tuple[Spectrum, Spectrum]:
    """``xas_dopant_edge_from_sites`` from a ``spec xas setup`` calculation
    of ``species`` in the defect cell; the absorber count is the cell's
    atoms of ``species``. Refused when the bulk cell has ``species`` (the
    host-edge route applies) or the defect cell has none. ``radius`` is
    only the perturbed radius of the overlap check."""
    from .xas import parse_xas_calculation

    defect_dir, bulk_dir = Path(defect_dir), Path(bulk_dir)
    bulk_structure = _structure_of(bulk_dir)
    if any(site.specie.symbol == species for site in bulk_structure):
        raise DopantEdgeError(f"{bulk_dir}: the host has {species}, so its {species} edge is a host edge: sum it "
                              "without --dopant-edge")
    structure = _structure_of(defect_dir)
    count = sum(1 for site in structure if site.specie.symbol == species)
    if count == 0:
        raise DopantEdgeError(f"{defect_dir}: {species} is in neither the host nor this defect cell: it has no "
                              f"{species} absorber, so it adds nothing to the {species} edge; leave it out")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        defect = parse_xas_calculation(defect_dir)
    found = {s.metadata.get("species") for s in defect["sites"].values()}
    if found != {species}:
        raise DopantEdgeError(f"{defect_dir}: its XAS calculation is of {sorted(map(str, found))}, not {species}")
    return xas_dopant_edge_from_sites(defect["sites"], absorbers_per_cell=count,
                                      defect_volume_a3=structure.volume, perturbed_radius=radius,
                                      alignment_eV=alignment_eV,
                                      record={"defect_dir": str(defect_dir), "bulk_dir": str(bulk_dir)})


def dopant_edge_average(result: SampleSpectrum) -> SampleSpectrum:
    """The sample's dopant edge per dopant absorber: ``sample_spectrum``'s
    sum_X sum_q N_X f_{X,q} sum_sites mu (its bulk is zero) divided by
    sum_X sum_q N_X f_{X,q} n_X, the dopant absorbers per cm^3. The
    contributions are divided by the same total, so they add up to the
    average. Refused when no defect holds an absorber."""
    return _per_dopant_average(
        result, count_key="dopant_absorbers_per_defect", density_key="dopant_absorbers_cm-3",
        per="per dopant absorber", quantity="dopant_edge", error=DopantEdgeError,
        empty="no defect of the sample holds an absorber of this edge (zero concentration of dopant absorbers): "
              "there is no dopant edge to average")


def _per_dopant_average(result: SampleSpectrum, *, count_key: str, density_key: str, per: str, quantity: str,
                        error: type, empty: str) -> SampleSpectrum:
    """``result`` (a sum with no bulk term) divided by sum_X sum_q N_X
    f_{X,q} n_X, the dopant atoms per cm^3, with n_X each contribution's
    ``count_key``: ``dopant_edge_average``'s and ``dopant_line_average``'s
    common step."""
    atoms = sum(float(part.metadata["defect_concentration_cm-3"]) * float(part.metadata["fraction"])
                * float(part.metadata[count_key]) for part in result.contributions.values())
    if not atoms > 0:
        raise error(empty)
    note = result.bulk.metadata.get("notes")

    def scaled(spectrum, name):
        return Spectrum(positions=spectrum.positions, intensities=np.asarray(spectrum.intensities) / atoms,
                        kind=spectrum.kind, units=spectrum.units, is_stick=False,
                        metadata={**spectrum.metadata, "quantity": name, "intensity_units": per,
                                  density_key: atoms, "notes": note})

    sample = scaled(result.sample, f"sample_{quantity}")
    contributions = {label: scaled(part, f"{quantity}_contribution") for label, part in result.contributions.items()}
    checks = {**result.checks, density_key: atoms, "notes": note}
    sample.metadata["checks"] = checks
    return SampleSpectrum(sample=sample, bulk=result.bulk, contributions=contributions, excess=result.excess,
                          checks=checks)


class DopantLineError(ValueError):
    """A dopant-line XPS sum that cannot be made: the element is in the
    host (its line is a host line), absent from a defect cell, held by no
    defect of the sample, or the reference compound it is shifted against
    is missing, lacks the element or level, or was not run at the defect
    cells' settings."""


def _titels(directory: Path) -> dict[str, str] | None:
    """``{element: POTCAR TITEL}`` of a run, from its POTCAR or else the
    OUTCAR's echo of it (the header, ``ir._TITEL_SCAN_LINES`` lines);
    ``None`` when neither is there."""
    from .from_doped import _potcar_element, potcar_titels
    from .ir import _TITEL_SCAN_LINES

    if (directory / "POTCAR").exists():
        titels = potcar_titels(directory / "POTCAR")
    elif (directory / "OUTCAR").exists():
        titels = []
        with open(directory / "OUTCAR", errors="replace") as handle:
            for i, line in enumerate(handle):
                if i >= _TITEL_SCAN_LINES:
                    break
                if line.strip().startswith("TITEL") and "=" in line:
                    value = " ".join(line.split("=", 1)[1].split())
                    if value and value not in titels:
                        titels.append(value)
    else:
        return None
    return {_potcar_element(t): t for t in titels} or None


def reference_settings_check(defect_dir, reference_dir) -> dict:
    """Refuse a reference compound run at other settings than the defect
    cell whose dopant line is shifted against it, and record what was and
    was not compared. The rules are ``pl_workflow.check_consistent_settings``'
    for two runs that must share a level of theory: another functional,
    another U on an element both cells have, another ENCUT (one set and one
    left at its POTCARs' default included), another POTCAR for an element
    both have. Also another XPS method (initial or final state) or, final
    state, another core-hole charge or treatment. Spin is not compared: it
    is the reference compound's own physics, not a setting (MoO2 is a
    metal, the doped host need not be). What a directory does not record
    (no ENCUT in either, no POTCAR or OUTCAR echo of one) is listed under
    ``not_compared`` and warned about, not assumed equal."""
    import yaml

    from .pl_workflow import run_settings

    defect_dir, reference_dir = Path(defect_dir), Path(reference_dir)
    pair = f"{defect_dir} and the reference compound {reference_dir}"
    settings = {}
    for name, directory in (("defect", defect_dir), ("reference", reference_dir)):
        try:
            settings[name] = run_settings(directory)
        except (FileNotFoundError, ValueError) as exc:
            raise DopantLineError(f"{directory}: its settings cannot be read ({exc}), so whether the reference "
                                  "compound was run at the defect cell's cannot be checked") from None
        settings[name]["potcar"] = settings[name]["potcar"] or _titels(directory)
        manifest = yaml.safe_load((directory / "xps_manifest.yaml").read_text())["provenance"]
        settings[name]["xps"] = {key: manifest.get(key) for key in ("method", "level", "cl_z", "core_hole_method")
                                 if key in manifest}
    defect, reference = settings["defect"], settings["reference"]
    if defect["xps"].get("method") != reference["xps"].get("method"):
        raise DopantLineError(f"{pair} are not one XPS method: {defect['xps'].get('method')} and "
                              f"{reference['xps'].get('method')}. An initial-state level and a final-state one "
                              "differ by the screening of the core hole, which is no chemical shift.")
    for key in ("cl_z", "core_hole_method"):
        if defect["xps"].get(key) != reference["xps"].get(key):
            raise DopantLineError(f"{pair} use different {key}: {defect['xps'].get(key)} and "
                                  f"{reference['xps'].get(key)}.")
    if defect["functional"] != reference["functional"]:
        raise DopantLineError(f"{pair} use different functionals: {defect['functional']} and "
                              f"{reference['functional']}. Core levels of two functionals are not one scale.")
    elements = {s.specie.symbol for s in _structure_of(defect_dir)} & {s.specie.symbol for s in
                                                                         _structure_of(reference_dir)}
    for element in sorted(elements):
        a, b = defect["hubbard_u"].get(element, 0.0), reference["hubbard_u"].get(element, 0.0)
        if abs(a - b) > 1e-6:
            raise DopantLineError(f"{pair} use different U on {element}: {a:g} and {b:g} eV.")
    not_compared = []
    if defect["encut_eV"] is None and reference["encut_eV"] is None:
        not_compared.append("ENCUT: set in neither, so each ran at its own POTCARs' default, which need not be one")
    elif defect["encut_eV"] is None or reference["encut_eV"] is None:
        raise DopantLineError(f"{pair}: one sets ENCUT ({defect['encut_eV'] or reference['encut_eV']:g} eV) and "
                              "the other runs at its POTCARs' default. Set the same ENCUT in both.")
    elif abs(defect["encut_eV"] - reference["encut_eV"]) > 1e-6:
        raise DopantLineError(f"{pair} use different ENCUT: {defect['encut_eV']:g} and "
                              f"{reference['encut_eV']:g} eV.")
    if defect["potcar"] is None or reference["potcar"] is None:
        not_compared.append("POTCARs: no POTCAR, nor an OUTCAR echo of one, in one of them")
    else:
        for element in sorted(elements):
            ours, theirs = defect["potcar"].get(element), reference["potcar"].get(element)
            if ours is None or theirs is None:
                not_compared.append(f"POTCAR of {element}: not listed in one of them")
            elif ours != theirs:
                raise DopantLineError(f"{pair} use different POTCARs for {element}: {ours!r} and {theirs!r}. "
                                      "A core level is the POTCAR's frozen core: two of them are two scales.")
    if not_compared:
        warnings.warn(f"{pair}: not compared, since not recorded: {'; '.join(not_compared)}. Recorded.",
                      stacklevel=3)
    return {"defect": defect, "reference": reference, "compared_elements": sorted(elements),
            "not_compared": not_compared}


def _reference_level(reference_dir: Path, element: str, level: str) -> dict:
    """The reference compound's mean ``element`` ``level`` binding energy
    over its atoms (each reported site weighted by the atoms it stands
    for, as ``xps.core_level_shifts`` takes a host's), with its formula
    and spread."""
    from .xps import parse_xps_calculation

    structure = _structure_of(reference_dir)
    if not any(site.specie.symbol == element for site in structure):
        raise DopantLineError(f"{reference_dir}: the reference compound ({structure.composition.reduced_formula}) "
                              f"has no {element}, so it is no reference for the {element} {level} line")
    result = parse_xps_calculation(reference_dir, levels=[level], structure=structure)
    values = {s.index: s.binding_energy_eV for s in result.sites if s.level == level and str(s.species) == element}
    if not values:
        raise DopantLineError(f"{reference_dir}: its XPS run reports no {element} {level} (set it up for {element}, "
                              "and check the level's label: 3d, 2p, ...)")
    atoms = _per_atom(values, result, structure, element, level, reference_dir)
    energies = np.array(list(atoms.values()), dtype=float)
    return {"reference_dir": str(reference_dir), "formula": structure.composition.reduced_formula,
            "element": element, "level": level, "atoms": len(atoms),
            "mean_binding_energy_eV": float(energies.mean()),
            "site_spread_eV": float(energies.max() - energies.min())}


def xps_dopant_line(
    defect_dir,
    bulk_dir,
    grid: np.ndarray | None = None,
    *,
    element: str,
    level: str,
    linewidth: float,
    radius: float,
    reference_dir,
    reference_alignment_eV: float | None,
    reference_be_eV: float | None = None,
    charge: int = 0,
    alignment_eV: float | None = None,
) -> tuple[Spectrum, Spectrum]:
    """``(sum, zero)`` for the XPS line of a dopant the host has not, in one
    defect cell: each ``element`` atom's line (a Lorentzian of FWHM
    ``linewidth``, area one) at its shift against the reference compound,

        Delta E = (BE_atom + C_q) - (<BE>_ref + C_ref),

    summed over the cell's atoms of ``element`` (per defect, not per atom),
    and a zero "bulk" on the same grid. BE is ``xps.py``'s binding energy,
    minus the core eigenvalue; <BE>_ref the reference's mean over its atoms
    of the element. C_q (``alignment_eV``) is the defect cell's potential
    alignment, the defects file's ``alignment: {q: eV}``, added as it is to
    a host line's binding energies (``site_shift_excess``,
    ``xps.core_level_shifts``' ``alignment_shift``); a charged cell needs
    one. C_ref (``reference_alignment_eV``) is the reference compound's, in
    the same convention, and must be given: two compounds share no far
    field, so nothing here can compute it, and 0 (each cell's own average
    electrostatic potential as its zero, VASP's) is a choice to be stated,
    not a default. With ``reference_be_eV``, the reference's measured
    binding energy at this level, BE_ref,exp + Delta E is each atom's
    absolute binding energy, recorded.

    Refused (``DopantLineError``): ``element`` in the host, or in neither
    the host nor this cell; a reference that is missing, lacks the element
    or the level, or was run at other settings (``reference_settings_check``).
    ``radius`` is only the perturbed radius of the overlap check."""
    from .xps import core_level_shifts, parse_xps_calculation

    defect_dir, bulk_dir = Path(defect_dir), Path(bulk_dir)
    what = f"{element} {level}"
    if any(site.specie.symbol == element for site in _structure_of(bulk_dir)):
        raise DopantLineError(f"{bulk_dir}: the host has {element}, so its {what} line is a host line: sum it "
                              "with --species, without --dopant-line")
    structure = _structure_of(defect_dir)
    count = sum(1 for site in structure if site.specie.symbol == element)
    if count == 0:
        raise DopantLineError(f"{defect_dir}: {element} is in neither the host nor this defect cell: it has no "
                              f"{element} atom, so it adds nothing to the {what} line; leave it out")
    if reference_dir is None:
        raise DopantLineError(f"a dopant's {what} line has no host site to be shifted against: name the reference "
                              f"compound's XPS run, an {element} compound run at the same settings "
                              "(reference_dir=, CLI --reference-compound DIR)")
    reference_dir = Path(reference_dir)
    if not (reference_dir / "xps_manifest.yaml").exists():
        raise DopantLineError(f"{reference_dir}: no xps_manifest.yaml, so it is not an XPS run of the reference "
                              "compound ('spec xps setup' it, or 'spec xps manifest' a run made by hand)")
    if reference_alignment_eV is None:
        raise DopantLineError(
            f"the reference compound {reference_dir} is another crystal than the defect cell's host, with no far "
            "field in common, so no potential alignment between them can be computed here. Give the one you use "
            "(reference_alignment_eV=, CLI --reference-alignment EV; 0 takes each cell's own average "
            "electrostatic potential as its zero, as VASP does): it is recorded with the result."
        )
    if charge != 0 and alignment_eV is None:
        raise DopantLineError(
            f"{defect_dir} is a charged supercell (q = {charge:+d}), and its core levels sit on an energy zero "
            "displaced from the bulk's by of order a volt. Give its alignment in the defects file "
            "(alignment: {q: eV}), as for a host line."
        )
    defect = parse_xps_calculation(defect_dir, levels=[level], structure=structure)
    settings = reference_settings_check(defect_dir, reference_dir)
    reference = _reference_level(reference_dir, element, level)
    if reference["site_spread_eV"] > linewidth / 2:
        warnings.warn(f"{reference_dir}: its {what} sites spread over {reference['site_spread_eV']:.3g} eV, more "
                      "than half the linewidth, so its mean is no one site's (several oxidation states?). Recorded.",
                      stacklevel=3)
    # One number for the reference, C_ref added to its mean as C_q is to
    # each atom's binding energy: core_level_shifts' absolute mode.
    shifted_zero = reference["mean_binding_energy_eV"] + float(reference_alignment_eV)
    ours = {s.index for s in defect.sites if s.level == level and str(s.species) == element}
    if not ours:
        raise DopantLineError(f"{defect_dir}: its XPS run reports no {what} (set it up with {element} among its "
                              "species)")
    shifts = {i: v for i, v in core_level_shifts(defect, shifted_zero, level, alignment_shift=alignment_eV or 0.0)
              .items() if i in ours}
    # Every atom of the element, each counted once: a site stands for the
    # atoms of its symmetry group, or the grouping is refused.
    atoms = _per_atom(shifts, defect, structure, element, level, defect_dir)
    if grid is None:
        grid = _stick_grid([list(atoms.values())], linewidth)
    grid = np.asarray(grid, dtype=float)
    total = sum(lorentzian(grid, value, linewidth) for value in atoms.values())
    note = ("dopant line: an element the host has not, so there is no bulk term and no excess; the sample "
            "spectrum is the per-atom average over every dopant atom, weighted by concentration, on an axis of "
            "shifts from the reference compound")
    record = {
        "technique": "XPS", "species": element, "level": level, "dopant_line": True, "linewidth": linewidth,
        "dopant_atoms_per_defect": int(count), "defect_dir": str(defect_dir), "bulk_dir": str(bulk_dir),
        "charge": charge, "alignment_eV": alignment_eV,
        "reference": {**reference, "alignment_eV": float(reference_alignment_eV),
                      "alignment_source": "given (reference_alignment_eV, CLI --reference-alignment)",
                      "binding_energy_eV": reference_be_eV, "settings": settings},
        "shift_rule": "(BE_atom + alignment_eV) - (reference mean BE + reference alignment_eV)",
        "dopant_shift_sum_eV": float(sum(atoms.values())),
        "atoms": [{"atom_index": int(i), "shift_eV": float(v),
                   "binding_energy_eV": None if reference_be_eV is None else float(reference_be_eV) + float(v)}
                  for i, v in sorted(atoms.items())],
        "notes": note,
    }
    summed = _excess(grid, total, "xps", "eV", volume_a3=structure.volume, perturbed_radius=radius,
                     intensity_units="per defect (sum over its dopant atoms' lines, area one each)", record=record)
    summed.metadata["quantity"] = "per_defect_dopant_line_sum"
    zero = Spectrum(positions=grid, intensities=np.zeros_like(grid), kind="xps", units="eV", is_stick=False,
                    metadata={"quantity": "no_bulk_term", "intensity_units": "per dopant atom", **record})
    return summed, zero


def dopant_line_average(result: SampleSpectrum) -> SampleSpectrum:
    """The sample's dopant line per dopant atom: ``sample_spectrum``'s
    sum_X sum_q N_X f_{X,q} sum_atoms L(E - Delta E_atom) (its bulk is
    zero) divided by sum_X sum_q N_X f_{X,q} n_X, as
    ``dopant_edge_average``. Recorded in ``checks``: the same average of
    the atoms' shifts (``mean_shift_eV``), and with the reference's
    measured binding energy, the absolute one (``mean_binding_energy_eV``)."""
    out = _per_dopant_average(
        result, count_key="dopant_atoms_per_defect", density_key="dopant_atoms_cm-3", per="per dopant atom",
        quantity="dopant_line", error=DopantLineError,
        empty="no defect of the sample holds an atom of this element (zero concentration of dopant atoms): there "
              "is no dopant line to average")
    shifts = sum(float(part.metadata["defect_concentration_cm-3"]) * float(part.metadata["fraction"])
                 * float(part.metadata["dopant_shift_sum_eV"]) for part in result.contributions.values())
    mean = shifts / out.checks["dopant_atoms_cm-3"]
    reference = result.bulk.metadata.get("reference") or {}
    absolute = reference.get("binding_energy_eV")
    out.checks.update({"mean_shift_eV": mean, "reference": {k: v for k, v in reference.items() if k != "settings"},
                       "mean_binding_energy_eV": None if absolute is None else float(absolute) + mean})
    return out


def _common_xas_grid(spectra: dict, first_bulk, grid_eV, units: str = "eV") -> tuple[np.ndarray, dict]:
    """The points an XAS sum is on (``xas_excess_from_sites``): ``grid_eV``
    if given, which every spectrum must cover, else the first bulk site's
    points within the range every spectrum covers. ``units``: the spectra's
    axis, for the messages; the record's keys say eV whatever it is."""
    ranges = {name: (float(np.min(s.positions)), float(np.max(s.positions))) for name, s in spectra.items()}
    if grid_eV is not None:
        grid = np.asarray(grid_eV, dtype=float)
        for name, (lo, hi) in ranges.items():
            if grid.min() < lo - 1e-9 or grid.max() > hi + 1e-9:
                raise ValueError(f"{name} covers {lo:.4g}-{hi:.4g} {units}, not the grid asked for "
                                 f"({grid.min():.4g}-{grid.max():.4g} {units})")
        return grid, {"energy_range_eV": [float(grid.min()), float(grid.max())], "trimmed_eV": None}
    lo = max(r[0] for r in ranges.values())
    hi = min(r[1] for r in ranges.values())
    base = np.asarray(first_bulk.positions, dtype=float)
    grid = base[(base >= lo - 1e-9) & (base <= hi + 1e-9)]
    width = float(base.max() - base.min())
    if len(grid) < 2 or float(grid.max() - grid.min()) < 0.5 * width:
        narrowest = max(ranges, key=lambda name: ranges[name][0])
        raise ValueError(
            f"the spectra share only {max(hi - lo, 0.0):.3g} {units} of the bulk's {width:.3g} {units} window "
            f"({narrowest} starts at {ranges[narrowest][0]:.4g} {units}): they are not on one energy scale. "
            "Align them first (a charged VASP cell needs its alignment), or set them up on one window."
        )
    return grid, {"energy_range_eV": [float(grid.min()), float(grid.max())],
                  "trimmed_eV": [float(grid.min() - base.min()), float(base.max() - grid.max())]}


#: What ``spec sample`` refuses, and why (module docstring, part 2).
NOT_A_SAMPLE_SUM = {
    "pl": "PL is not a sum over defects: concentration scales the intensity, not the shape.",
    "tas": "TAS at real concentrations is 'spec tas defect --defects FILE' (the same file): it needs the host "
           "and the pump, and it already adds every defect and charge state, with the carriers they share.",
}


# ---------------------------------------------------------------------------
# From the --defects file (spec sample)
# ---------------------------------------------------------------------------

#: The keys ``spec sample`` adds to the shared ``--defects`` file.
#: ``born_from`` (IR only, new in this version): ``{q: DIR}``, the Born-charge
#: and eps_inf donor of each charged state -- the same defect supercell at
#: that state's geometry, run at the neutral electron count
#: (``ir.gamma_point_ir_spectrum(born_from=...)``). Per defect and per
#: charge state, because different defects and states have different
#: cells; a file without it reads exactly as before.
SAMPLE_DEFECT_KEYS = {"dirs", "configurations", "larger_dirs", "defect_frac_coords", "alignment", "born_from",
                      "shielding_dirs", "spin", "flip_dirs", "group_spins", "group_sites"}
SAMPLE_TOP_LEVEL_KEYS = {"larger_bulk"}
SCAN_PARAMETERS = ("annealing_temperature", "chempot_limit", "dark_fermi_level", "concentration_scale")


def technique_dirs(file, name: str, technique: str, key: str = "dirs") -> dict[int, Path]:
    """``{q: directory}`` of ``name`` for ``technique``: the file's
    ``dirs: {q: path}``, or ``dirs: {technique: {q: path}}`` when one file
    serves several techniques."""
    from .defects_file import DefectsFileError

    raw = file.defects[name].get(key)
    if not raw:
        if key != "dirs":
            return {}
        raise DefectsFileError(f"{file.path}: {name} needs dirs: its {technique} calculation for each charge state")
    if not isinstance(raw, dict):
        raise DefectsFileError(f"{file.path}: {name}'s {key} must be a mapping")
    keys = [str(k).strip() for k in raw]
    if all(k.lstrip("+-").isdigit() for k in keys):
        chosen = raw
    elif technique in raw:
        chosen = raw[technique]
    else:
        raise DefectsFileError(f"{file.path}: {name}'s {key} has no {technique!r} entry; it has {sorted(map(str, raw))}")
    return file.charges(chosen, key, name, convert=file.resolve_path)


def dirs_by_technique(file) -> dict[str, set[str]]:
    """``{defect: techniques}`` when every defect's ``dirs`` names its
    techniques (``dirs: {ir: {0: ...}}``), as a report over several
    techniques needs; refused when any gives bare charge states."""
    from .defects_file import DefectsFileError

    out = {}
    for name, settings in file.defects.items():
        raw = settings.get("dirs") or {}
        if not isinstance(raw, dict):
            raise DefectsFileError(f"{file.path}: {name}'s dirs must be a mapping")
        if raw and all(str(k).strip().lstrip("+-").isdigit() for k in raw):
            raise DefectsFileError(f"{file.path}: {name}'s dirs give charge states without a technique; over "
                                   "several techniques they must name it: dirs: {ir: {0: DIR}, xps: {0: DIR}}")
        out[name] = {str(k) for k in raw}
    return out


def born_donors(file, name: str, technique: str, charges) -> dict[int, Path]:
    """``{q: donor directory}`` from ``name``'s ``born_from`` (IR only),
    checked against the charge states it has directories for."""
    from .defects_file import DefectsFileError

    raw = file.defects[name].get("born_from")
    if raw is None:
        return {}
    if technique != "ir":
        raise DefectsFileError(f"{file.path}: {name}'s born_from is the Born-charge donor of an IR calculation; "
                               f"it does not apply to {technique}")
    if file.defects[name].get("larger_dirs"):
        raise DefectsFileError(f"{file.path}: {name} has both born_from and larger_dirs; a donor is one cell's, and "
                               "the larger supercell's donors are not supported -- drop one")
    donors = technique_dirs(file, name, technique, key="born_from")
    extra = sorted(set(donors) - set(charges))
    if extra:
        raise DefectsFileError(f"{file.path}: {name}'s born_from names charge state(s) {extra} with no IR "
                               f"directory; it has {sorted(charges)}")
    if 0 in donors:
        raise DefectsFileError(f"{file.path}: {name}'s born_from gives a donor for q = 0, whose own LEPSILON "
                               "already is a neutral response; a donor is for the charged states only")
    return donors


# ---------------------------------------------------------------------------
# The routes: one per technique (spec sample)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Route:
    """One technique of ``spec sample``: how one defect's excess is built,
    and the flags it takes. A new technique is one entry in ``ROUTES``.

    ``build(defect_dir, bulk_dir, options, *, charge, alignment,
    defect_frac_coords, born_from)`` gives ``(dS, S_bulk)`` (part 2) for
    one charge state's directory. ``options`` is its own copy of the
    builder options; the keywords are what the defects file says of that
    state (``alignment`` in eV or None, ``born_from`` the IR Born-charge
    donor or None), and a builder takes the ones it uses.

    ``sticks``: broadened lines (IR, Raman, NMR, XPS), summed on the union
    of their ranges (zero outside, unless ``common_grid`` draws them again
    on it); else a continuous spectrum, summed on the range every spectrum
    covers (``build_excesses``).

    ``flags``: ``{flag: builder option}``, each ``spec sample`` flag by its
    argparse name. ``None`` for a flag the CLI reads itself: a filler's,
    which together make the one option ``fill``. Every other flag is
    refused for this technique. ``required``: the flags it cannot do
    without, in the order the error lists them. ``defaults``: what a flag
    not given, or given a false value (0, ""), passes instead.
    ``per_state``: for a route that takes more of each charge state than
    the keywords above, ``per_state(file, name, charges)`` gives
    ``{q: {keyword: value}}``, passed to ``build`` with them."""

    build: Callable[..., tuple[Spectrum, Spectrum]]
    sticks: bool
    flags: Mapping[str, str | None]
    required: tuple[str, ...] = ()
    defaults: Mapping[str, object] = field(default_factory=dict)
    per_state: Callable[..., dict] | None = None
    #: A key of ``TRANSFORMS`` when the measured quantity is not the one
    #: that adds (part 2b): the sum is then ``transformed``'s.
    transform: str | None = None
    #: Lines only: the builder takes ``grid=``, and ``build_excesses``
    #: builds every excess, and the bulk, again on the sum's grid. Each
    #: builder's own grid reaches only its lines' range plus 20 linewidths,
    #: and a Lorentzian's tails do not end there: interpolated with zeros
    #: outside, a narrower excess left the tails of the line it takes away
    #: unsubtracted (NFPP Fe 2p: 2.6-4.5e-5 of its area), and the bulk,
    #: the first builder's, was cut and interpolated the same way (NFPP
    #: 57Fe: 6.4e-4 of its maximum). Every route drawing site lines
    #: through ``site_excess_from_rows`` sets it (XPS, NMR, paramagnetic
    #: NMR, Moessbauer, EFG). IR and Raman do not: their builders take
    #: ``grid_cm1``, and a second pass would compute the modes again.
    common_grid: bool = False
    #: ``{flag: required flag}``: a flag that, given, stands for a required
    #: one (``--dopant-line Mo`` names the element ``--species`` would).
    stands_for: Mapping[str, str] = field(default_factory=dict)


#: A filler's flags, which complete a ``--displace-within`` defect
#: calculation (``hessian.py``): the CLI makes the one option ``fill`` of
#: them all (``cli._filler_from_args``).
_FILLER_FLAGS = {"fill": "fill", **dict.fromkeys(("bulk_fc", "cutoff", "model", "device", "mlip_validation",
                                                  "mlip_relax", "no_conservative_check", "model_head",
                                                  "allow_level_mismatch"))}

#: ``spec sample --radius`` when not given (A): the sites within it are the
#: defect's own (NMR, XPS, XAS). A choice, not a constant, and recorded in
#: every excess as ``radius_ang``.
_DEFAULT_SITE_RADIUS_ANG = 6.0


def _optical_route(defect_dir, bulk_dir, options, **_):
    radius = options.pop("perturbed_radius", None)
    return optical_excess(defect_dir, bulk_dir, perturbed_radius=radius, **options)


def _eels_route(defect_dir, bulk_dir, options, **_):
    return eels_excess(defect_dir, bulk_dir, **options)


def _ir_route(defect_dir, bulk_dir, options, *, charge, born_from, **_):
    from .ir import is_partial_hessian_directory

    radius, fill = options.pop("perturbed_radius", None), options.pop("fill", None)
    if charge != 0 and born_from is None:
        warnings.warn(
            f"{defect_dir} (q = {charge:+d}) takes its Born charges from its own LEPSILON run: the dielectric "
            "response of a charged periodic cell is ill defined. Give born_from: {q: DIR} in the defects "
            "file (a neutral-count donor of this cell) -- recorded either way.",
            stacklevel=4,  # past build_excesses and sample_from_file (or scan), to their caller
        )
    return ir_excess(defect_dir, bulk_dir, perturbed_radius=radius, born_from=born_from,
                     fill=fill if fill is not None and is_partial_hessian_directory(defect_dir) else None, **options)


def _raman_route(defect_dir, bulk_dir, options, **_):
    from .ir import is_partial_hessian_directory

    radius, fill = options.pop("perturbed_radius", None), options.pop("fill", None)
    partial = (Path(defect_dir) / "partial_hessian.yaml").exists() and is_partial_hessian_directory(defect_dir)
    return raman_excess(defect_dir, bulk_dir, perturbed_radius=radius, fill=fill if partial else None, **options)


def _photoemission_route(defect_dir, bulk_dir, options, **_):
    radius = options.pop("perturbed_radius", None)
    return photoemission_excess(defect_dir, bulk_dir, perturbed_radius=radius, **options)


def _site_shift_route(technique, defect_dir, bulk_dir, options, *, charge, alignment, defect_frac_coords, **_):
    options.pop("perturbed_radius", None)  # their R is the perturbed radius
    return site_shift_excess(technique, defect_dir, bulk_dir, charge=charge, alignment_eV=alignment,
                             defect_frac_coords=defect_frac_coords, **options)


def _quadrupole_route(technique, defect_dir, bulk_dir, options, *, charge, defect_frac_coords, **_):
    options.pop("perturbed_radius", None)  # its R is the perturbed radius
    if technique == "mossbauer":
        quantity, options["species"] = "mossbauer", "Fe"
    else:
        quantity = options.pop("quantity", None) or "c_q"
    return quadrupole_excess(defect_dir, bulk_dir, quantity=quantity, charge=charge,
                             defect_frac_coords=defect_frac_coords, **options)


#: The XPS route's dopant-line options (``xps_dopant_line``), by builder
#: option; none but ``dopant_line`` applies without it.
_DOPANT_LINE_OPTIONS = ("reference_dir", "reference_alignment_eV", "reference_be_eV")


def _xps_route(defect_dir, bulk_dir, options, *, charge, alignment, defect_frac_coords, **_):
    """A host line (``site_shift_excess``), or with ``dopant_line`` the
    dopant's own (``xps_dopant_line``)."""
    element = options.pop("dopant_line", None)
    dopant = {key: options.pop(key, None) for key in _DOPANT_LINE_OPTIONS}
    if not element:
        given = [key for key, value in dopant.items() if value is not None]
        if given:
            raise DopantLineError(f"{', '.join(given)} belong to a dopant's own line: give dopant_line (CLI "
                                  "--dopant-line ELEMENT), or leave them out")
        return _site_shift_route("xps", defect_dir, bulk_dir, options, charge=charge, alignment=alignment,
                                 defect_frac_coords=defect_frac_coords)
    species = options.pop("species", None)
    if species and species != element:
        raise DopantLineError(f"--species {species} and --dopant-line {element}: the dopant line is of its own "
                              "element; give one of them")
    options.pop("perturbed_radius", None)  # its R is the perturbed radius
    return xps_dopant_line(defect_dir, bulk_dir, options.pop("grid", None), element=element, level=options["level"],
                           linewidth=options["linewidth"], radius=options["radius"], charge=charge,
                           alignment_eV=alignment, **dopant)


def _paramagnetic_nmr_state(file, name, charges) -> dict[int, dict]:
    """Each charge state's ``spin`` (S of its magnetic centres, default
    ``--spin``) and ``shielding_dir``, from the defects file's
    ``spin: {q: S}`` and ``shielding_dirs: {q: DIR}`` (paramagnetic NMR);
    and, for a state whose centres are not alike, ``group_spins: {q:
    {group: S}}``, ``flip_dirs: {q: {group: DIR}}`` (spin-flip runs of
    that state's cell) and ``group_sites: {q: {group: species or [site
    indices]}}`` (``paramagnetic_flip.py``)."""
    from .defects_file import DefectsFileError

    def by_group(convert):
        def converted(mapping):
            if not isinstance(mapping, dict):
                raise ValueError(f"expected {{group: value}}, got {mapping!r}")
            return {str(group): convert(value) for group, value in mapping.items()}
        return converted

    settings = file.defects[name]
    spins = file.charges(settings.get("spin"), "spin", name)
    shielding = file.charges(settings.get("shielding_dirs"), "shielding_dirs", name, convert=file.resolve_path)
    group_spins = file.charges(settings.get("group_spins"), "group_spins", name, convert=by_group(float))
    flips = file.charges(settings.get("flip_dirs"), "flip_dirs", name, convert=by_group(file.resolve_path))
    sites = file.charges(settings.get("group_sites"), "group_sites", name,
                         convert=by_group(lambda v: v if isinstance(v, str) else [int(i) for i in v]))
    for key, given in (("spin", spins), ("shielding_dirs", shielding), ("group_spins", group_spins),
                       ("flip_dirs", flips), ("group_sites", sites)):
        extra = sorted(set(given) - set(charges))
        if extra:
            raise DefectsFileError(f"{file.path}: {name}'s {key} names charge state(s) {extra} with no "
                                   f"paramagnetic_nmr directory; it has {sorted(charges)}")
    if shielding and settings.get("larger_dirs"):
        raise DefectsFileError(f"{file.path}: {name} has shielding_dirs and larger_dirs; a shielding cell is one "
                               "supercell's -- drop one")
    if (flips or sites or group_spins) and settings.get("larger_dirs"):
        raise DefectsFileError(f"{file.path}: {name} has group_spins, flip_dirs or group_sites and larger_dirs; "
                               "a flip pair is one supercell's -- drop one")
    for q in sorted(set(flips) | set(sites)):
        if q not in group_spins:
            raise DefectsFileError(f"{file.path}: {name}'s state {q:+d} has flip_dirs or group_sites but no "
                                   "group_spins: give each group of its centres its S")
    both = sorted(set(spins) & set(group_spins))
    if both:
        raise DefectsFileError(f"{file.path}: {name}'s state(s) {both} have both spin and group_spins: one S for "
                               "the cell, or one per group of centres -- drop one")
    return {q: {"spin": spins.get(q), "shielding_dir": shielding.get(q), "flip_dirs": flips.get(q),
                "group_spins": group_spins.get(q), "group_sites": sites.get(q)} for q in charges}


def _paramagnetic_nmr_route(defect_dir, bulk_dir, options, *, charge, defect_frac_coords, spin=None,
                            shielding_dir=None, flip_dirs=None, group_spins=None, group_sites=None, **_):
    options.pop("perturbed_radius", None)  # its R is the perturbed radius
    core = options.pop("include_core_polarisation")
    if core not in ("yes", "no"):
        raise ValueError(f"--core-polarisation is yes or no, not {core!r}")
    bulk_spin = options.pop("spin")
    return paramagnetic_nmr_excess(defect_dir, bulk_dir, charge=charge, defect_frac_coords=defect_frac_coords,
                                   spin=bulk_spin if spin is None else spin, bulk_spin=bulk_spin,
                                   shielding_dir=shielding_dir, include_core_polarisation=core == "yes",
                                   flip_dirs=flip_dirs, group_spins=group_spins, group_sites=group_sites, **options)


def _xas_route(defect_dir, bulk_dir, options, *, alignment, **_):
    options.pop("perturbed_radius", None)  # its R is the perturbed radius
    dopant = options.pop("dopant_edge", None)
    if dopant:
        return xas_dopant_edge(defect_dir, bulk_dir, species=dopant, radius=options["radius"], alignment_eV=alignment)
    return xas_excess(defect_dir, bulk_dir, alignment_eV=alignment, **options)


#: Every technique ``spec sample`` sums, in the order the CLI lists them.
ROUTES: dict[str, Route] = {
    "optical": Route(_optical_route, sticks=False,
                     flags={"component": "component", "perturbed_radius": "perturbed_radius"}),
    "eels": Route(_eels_route, sticks=False, transform="energy_loss",
                  flags={"component": "component", "perturbed_radius": "perturbed_radius"}),
    "ir": Route(_ir_route, sticks=True, required=("linewidth",),
                flags={"linewidth": "linewidth_cm1", "refractive_index": "refractive_index",
                       "perturbed_radius": "perturbed_radius", **_FILLER_FLAGS}),
    # An empty --bulk-tensors is no tensors.
    "raman": Route(_raman_route, sticks=True, required=("linewidth",), defaults={"bulk_tensors": None},
                   flags={"linewidth": "linewidth_cm1", "bulk_tensors": "bulk_tensors",
                          "perturbed_radius": "perturbed_radius", **_FILLER_FLAGS}),
    "photoemission": Route(_photoemission_route, sticks=False, flags={"perturbed_radius": "perturbed_radius"}),
    "nmr": Route(functools.partial(_site_shift_route, "nmr"), sticks=True, common_grid=True,
                 required=("linewidth", "species"),
                 defaults={"radius": _DEFAULT_SITE_RADIUS_ANG},
                 flags={"linewidth": "linewidth", "species": "species", "radius": "radius"}),
    # --dopant-line X: the line of a dopant the host has not, against a
    # reference compound (xps_dopant_line); --species is then X.
    "xps": Route(_xps_route, sticks=True, common_grid=True,
                 required=("linewidth", "species", "level"), defaults={"radius": _DEFAULT_SITE_RADIUS_ANG},
                 stands_for={"dopant_line": "species"},
                 flags={"linewidth": "linewidth", "species": "species", "level": "level", "radius": "radius",
                        "dopant_line": "dopant_line", "reference_compound": "reference_dir",
                        "reference_alignment": "reference_alignment_eV", "reference_be": "reference_be_eV"}),
    "xas": Route(_xas_route, sticks=False, defaults={"radius": _DEFAULT_SITE_RADIUS_ANG},
                 flags={"radius": "radius", "dopant_edge": "dopant_edge"}),
    # 57Fe only: --linewidth is each doublet line's FWHM, mm/s.
    "mossbauer": Route(functools.partial(_quadrupole_route, "mossbauer"), sticks=True, common_grid=True,
                       required=("linewidth",),
                       defaults={"radius": _DEFAULT_SITE_RADIUS_ANG},
                       flags={"linewidth": "linewidth", "radius": "radius"}),
    # --efg-quantity c_q (|C_Q|, MHz; the default) or eta (dimensionless).
    "efg": Route(functools.partial(_quadrupole_route, "efg"), sticks=True, common_grid=True,
                 required=("linewidth", "species"),
                 defaults={"radius": _DEFAULT_SITE_RADIUS_ANG, "efg_quantity": "c_q"},
                 flags={"linewidth": "linewidth", "species": "species", "radius": "radius",
                        "efg_quantity": "quantity"}),
    # Each state's spin and shielding cell come from the defects file (per_state).
    "paramagnetic_nmr": Route(
        _paramagnetic_nmr_route, sticks=True, common_grid=True, per_state=_paramagnetic_nmr_state,
        required=("linewidth", "species", "shift_temperature", "spin", "g_electron", "core_polarisation",
                  "orbital_shift", "orbital_shift_source"),
        defaults={"radius": _DEFAULT_SITE_RADIUS_ANG},
        flags={"linewidth": "linewidth", "species": "species", "radius": "radius",
               "shift_temperature": "temperature_k", "spin": "spin", "g_electron": "g_electron",
               "core_polarisation": "include_core_polarisation", "orbital_shift": "orbital_shift_ppm",
               "orbital_shift_source": "orbital_shift_source", "bulk_shielding": "bulk_shielding"}),
}

#: The techniques of ``ROUTES``, for what only needs their names.
TECHNIQUES = tuple(ROUTES)


def _on_grid(spectrum: Spectrum, grid: np.ndarray, zero_outside: bool) -> Spectrum:
    order = np.argsort(spectrum.positions)
    x, y = np.asarray(spectrum.positions)[order], np.asarray(spectrum.intensities)[order]
    values = np.interp(grid, x, y, left=0.0, right=0.0) if zero_outside else np.interp(grid, x, y)
    metadata = dict(spectrum.metadata)
    linear = metadata.get("linear")
    if linear is not None:  # a transformed route's linear quantity moves with it (part 2b)
        metadata["linear"] = {**linear, **{
            k: (np.interp(grid, x, np.asarray(linear[k], dtype=float)[order], left=0.0, right=0.0) if zero_outside
                else np.interp(grid, x, np.asarray(linear[k], dtype=float)[order]))
            for k in ("real", "imag") if linear.get(k) is not None}}
    return Spectrum(positions=grid, intensities=values, kind=spectrum.kind, units=spectrum.units, is_stick=False,
                    labels=None, metadata=metadata)


def build_excesses(technique: str, bulk_dir, file, *, options: dict | None = None,
                   allow_unconverged: bool = False) -> tuple[Spectrum, dict]:
    """The bulk spectrum and ``{defect: {q: dS}}`` for every defect and
    charge state the file gives a directory for, on one grid: for lines
    (IR, Raman, NMR, XPS) the union of their ranges, for continuous
    spectra (UV-Vis, photoemission, XAS) the range all of them cover. A
    second supercell size (``larger_dirs``, with ``larger_bulk``) is built
    too, and its difference recorded. ``allow_unconverged``: read VASP runs
    whose SCF stopped at NELM anyway, which every parser refuses otherwise
    (``_convergence.py``)."""
    if technique in NOT_A_SAMPLE_SUM:
        raise ValueError(NOT_A_SAMPLE_SUM[technique])
    if technique not in ROUTES:
        raise ValueError(f"no sample spectrum for {technique!r}; the techniques are {', '.join(ROUTES)}")
    route = ROUTES[technique]
    options = options or {}
    bulk_dir = Path(bulk_dir)
    gate = scf_gate(allow_unconverged)
    built, bulks, larger = {}, [], {}
    larger_bulk = file.extra.get("larger_bulk")
    fill = options.get("fill")
    takes_filler = "fill" in route.flags.values()
    filled = []
    for name, settings in file.defects.items():
        alignment = file.charges(settings.get("alignment"), "alignment", name)
        frac = settings.get("defect_frac_coords")
        directories = technique_dirs(file, name, technique)
        donors = born_donors(file, name, technique, directories)
        own = route.per_state(file, name, directories) if route.per_state is not None else {}
        for charge, directory in directories.items():
            if fill is not None and takes_filler:
                from .ir import is_partial_hessian_directory

                if is_partial_hessian_directory(directory):
                    filled.append(directory)
            with gate:
                delta, bulk = route.build(directory, bulk_dir, dict(options), charge=charge,
                                          alignment=alignment.get(charge), defect_frac_coords=frac,
                                          born_from=donors.get(charge), **own.get(charge, {}))
            built.setdefault(name, {})[charge] = delta
            bulks.append(bulk)
        for charge, directory in technique_dirs(file, name, technique, key="larger_dirs").items():
            if larger_bulk is None:
                from .defects_file import DefectsFileError

                raise DefectsFileError(f"{file.path}: larger_dirs need larger_bulk, the bulk of that supercell")
            with gate:
                larger[(name, charge)] = route.build(directory, file.resolve_path(larger_bulk), dict(options),
                                                     charge=charge, alignment=alignment.get(charge),
                                                     defect_frac_coords=frac, born_from=None,
                                                     **own.get(charge, {}))[0]
    if fill is not None and takes_filler and not filled:
        raise ValueError(f"--fill {getattr(fill, 'name', fill)} completes a --displace-within calculation, and none "
                         "of the defects file's directories is one: it would apply to nothing")
    sticks = route.sticks
    if sticks:
        lo = min(float(np.min(b.positions)) for b in bulks + [d for q in built.values() for d in q.values()])
        hi = max(float(np.max(b.positions)) for b in bulks + [d for q in built.values() for d in q.values()])
        step = min(float(np.min(np.diff(np.sort(d.positions)))) for d in bulks)
    else:
        spectra = bulks + [d for q in built.values() for d in q.values()]
        lo = max(float(np.min(sp.positions)) for sp in spectra)
        hi = min(float(np.max(sp.positions)) for sp in spectra)
        step = min(float(np.min(np.diff(np.sort(sp.positions)))) for sp in bulks)
        if hi <= lo:
            raise ValueError("the spectra share no energy range")
    redrawn = sticks and route.common_grid and options.get("grid") is not None
    grid = options["grid"] if redrawn else np.linspace(lo, hi, int(np.clip((hi - lo) / step, 2, 200000)) + 1)
    if sticks and route.common_grid and not redrawn:
        # Every line drawn again on the sum's grid, not on its own
        # builder's, cut at 20 linewidths and padded with zeros
        # (Route.common_grid). This pass has warned of everything once.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return build_excesses(technique, bulk_dir, file, options={**options, "grid": grid},
                                  allow_unconverged=allow_unconverged)
    bulk = _on_grid(bulks[0], grid, zero_outside=sticks)
    excess = {name: {q: _on_grid(d, grid, zero_outside=sticks) for q, d in charges.items()}
              for name, charges in built.items()}
    for (name, charge), other in larger.items():
        if charge not in excess.get(name, {}):
            continue
        delta = excess[name][charge]
        on_grid = _on_grid(other, grid, zero_outside=sticks).intensities
        scale = float(np.max(np.abs(on_grid))) or 1.0
        delta.metadata["supercell_size_difference"] = {
            "larger_supercell_volume_A3": other.metadata["supercell_volume_A3"],
            "relative_difference": float(np.max(np.abs(on_grid - delta.intensities)) / scale),
        }
    return bulk, excess


def host_elements(file, bulk_dir=None) -> set[str] | None:
    """The host's elements, for a defect's ``kind``: from doped's bulk
    supercell when the file has a doped block, else from the bulk
    directory's POSCAR, CONTCAR or vasprun.xml; ``None`` when neither
    gives them."""
    if file.thermo is not None:
        for entry in getattr(file.thermo, "defect_entries", {}).values():
            entry = entry if not isinstance(entry, (list, tuple)) else entry[0]
            cell = getattr(entry, "bulk_supercell", None) or getattr(getattr(entry, "defect", None), "structure", None)
            if cell is not None:
                return {el.symbol for el in cell.composition.elements}
    if bulk_dir is not None:
        directory = Path(bulk_dir)
        try:
            if any((directory / n).exists() for n in ("POSCAR", "CONTCAR")) or _vasprun_path(directory):
                return {el.symbol for el in _structure_of(directory).composition.elements}
        except Exception:  # no readable cell: the kind is then the file's, unchecked
            return None
    return None


def dark_states(file, technique: str, *, temperature: float = 300.0, max_dropped: float | None = None,
                overrides: dict | None = None, bulk_dir=None) -> dict:
    """Each defect's concentration and charge-state fractions, kept to the
    charge states it has a ``technique`` directory for, with the
    configurations checked against doped (part 3), and its ``kind``
    (``defects_file.defect_kind``) against the host of ``bulk_dir``."""
    from .defects_file import MAX_DROPPED, defect_kind

    hosts = host_elements(file, bulk_dir)

    states = {}
    for name, settings in file.defects.items():
        keep = set(technique_dirs(file, name, technique))
        state = file.dark_state(name, temperature=temperature, keep=keep,
                                max_dropped=MAX_DROPPED if max_dropped is None else max_dropped, overrides=overrides)
        if file.thermo is not None:
            record = state.record or {}
            frozen_at = record.get("annealing_temperature_K") if record.get("fermi_level_from") == "quenched" else None
            configurations = configuration_check(file.thermo, str(settings.get("doped_name", name)), keep,
                                                 float(frozen_at or temperature), settings.get("configurations"))
            state = dataclasses.replace(state, record={**record, "configurations": configurations})
        kind, kind_from = defect_kind(file.doped_name(name), hosts, settings.get("kind"))
        states[name] = dataclasses.replace(state, kind=kind, kind_from=kind_from)
    return states


def sample_from_file(technique: str, bulk_dir, file, *, temperature: float = 300.0, max_dropped: float | None = None,
                     options: dict | None = None, overrides: dict | None = None,
                     built: tuple | None = None, allow_unconverged: bool = False) -> SampleSpectrum:
    """The sample spectrum of ``technique`` for the defects in ``file``
    (module docstring): ``build_excesses``, ``dark_states``,
    ``sample_spectrum``. ``built`` reuses ``build_excesses``' result,
    for a scan. ``allow_unconverged`` as ``build_excesses``; the runs it
    let through are listed in the metadata."""
    with scf_gate(allow_unconverged) as gate:
        bulk, excess = built if built is not None else build_excesses(technique, bulk_dir, file, options=options)
    states = dark_states(file, technique, temperature=temperature, max_dropped=max_dropped, overrides=overrides,
                         bulk_dir=bulk_dir)
    for name, state in states.items():
        configurations = (state.record or {}).get("configurations") or {}
        for charge, delta in excess[name].items():
            if str(charge) in configurations:
                delta.metadata["configuration"] = configurations[str(charge)]
    metadata = {"technique": technique, "bulk_dir": str(bulk_dir), "defects_file": str(file.path),
                "temperature_K": temperature, "max_dropped": max_dropped, "conditions": overrides or {},
                **(gate.provenance() if built is None else {})}
    transform = ROUTES[technique].transform if technique in ROUTES else None
    if transform is not None:
        return transformed(bulk, {name: excess[name] for name in states}, states, transform, metadata=metadata)
    result = sample_spectrum(bulk, {name: excess[name] for name in states}, states, metadata=metadata)
    if bulk.metadata.get("dopant_line"):
        return dopant_line_average(result)
    return dopant_edge_average(result) if bulk.metadata.get("dopant_edge") else result


def scan(technique: str, bulk_dir, file, parameter: str, values, *, temperature: float = 300.0,
         max_dropped: float | None = None, options: dict | None = None,
         allow_unconverged: bool = False, scaled_defects=None) -> list[tuple]:
    """The sample spectrum at each of ``values`` of ``parameter``
    (``annealing_temperature``, ``chempot_limit`` or ``dark_fermi_level``),
    through ``dark_defect_state`` at each point; the excesses are built
    once.

    ``concentration_scale``: a concentration series. Each value is the
    factor on the fixed totals of ``scaled_defects`` (default every one),
    with neutrality re-solved at them where doped solves it, so the free
    defects follow (``DefectsFile.scaling``); without a doped block the
    file's concentrations scale alone. A point where a defect is above its
    supercell's own concentration is a ``RefusedPoint`` in its place, not
    an error: the series keeps what it could not draw, and why.

    Returns ``[(value, SampleSpectrum or RefusedPoint), ...]`` in the order
    given."""
    if parameter not in SCAN_PARAMETERS:
        raise ValueError(f"scan over {parameter!r}? The conditions are {', '.join(SCAN_PARAMETERS)}")
    series = parameter == "concentration_scale"
    if scaled_defects is not None and not series:
        raise ValueError(f"scaled_defects names what a concentration_scale scan scales, not a {parameter} scan")
    if parameter not in ("dark_fermi_level", "concentration_scale") and file.thermo is None:
        raise ValueError(f"a scan over {parameter} needs a 'doped' block in the defects file")
    conditions = []
    for value in values:
        overrides = {parameter: value}
        if series:
            resolved = file.scaling({**overrides, "scaled_defects": scaled_defects})  # refused before any build
            overrides["scaled_defects"] = list(resolved.requested)
        conditions.append(overrides)
    with scf_gate(allow_unconverged) as gate:
        built = build_excesses(technique, bulk_dir, file, options=options)
    samples = []
    for value, overrides in zip(values, conditions):
        try:
            point = sample_from_file(technique, bulk_dir, file, temperature=temperature, max_dropped=max_dropped,
                                     overrides=overrides, built=built)
        except DiluteLimitError as exc:
            if not series:
                raise
            point = RefusedPoint(reason=str(exc), defect=exc.defect, concentration_cm3=exc.concentration_cm3,
                                 supercell_concentration_cm3=exc.supercell_concentration_cm3, conditions=overrides)
        else:
            point.sample.metadata.update(gate.provenance())
        samples.append((value, point))
    return samples
