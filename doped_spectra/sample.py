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
defect and V_defect of host.

- UV-Vis: ``optical.absorption_cross_section``, routed (cm^2).
- IR: one oscillator per mode, in absolute units (part 5): cm^2.
- Raman: activities relative to the bulk's strongest line per volume. No
  absolute cross-section: that needs the laser frequency and resonance.
- Photoemission: the excess PDOS from ``compare_bulk_defect_pdos``.
- NMR, XPS: the sites within R, each moved from the bulk's line to its
  own; the fraction of affected nuclei is N n_R / n_species.
- TAS: ``tas.defects_transient_absorption`` already is the sample
  spectrum, through ``spec tas defect --defects`` and the same file.
- PL: not applicable. Concentration scales the intensity, not the shape.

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
temperatures or chemical-potential limits.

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

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .core import Spectrum, lorentzian

__all__ = [
    "OVERLAP_WARNING",
    "CONFIGURATION_WINDOW_KT",
    "IR_INTEGRATED_ABSORPTION_CM",
    "SampleSpectrum",
    "sample_spectrum",
    "visibility_table",
    "configuration_check",
    "ir_integrated_absorption",
    "ir_excess",
    "optical_excess",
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

    @property
    def defect_signal(self) -> np.ndarray:
        return self.sample.intensities - self.bulk.intensities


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
            raise ValueError(
                f"{name}: {concentration:.3g} cm^-3 is above its supercell's own defect concentration "
                f"({supercell:.3g} cm^-3, one per {max(volumes):.4g} A^3). The excess is the dilute limit, so the "
                "sample would be more concentrated than the calculation: use a smaller concentration or a "
                "smaller supercell's result knowingly."
            )
        radius = max(radii)
        exposure += concentration * 4.0 / 3.0 * np.pi * radius**3 * 1e-24
        defects[name] = {
            "defect_concentration_cm-3": concentration,
            "concentration_from": state.concentration_from,
            "dark_state_from": state.source,
            "fermi_level_eV": state.fermi_level_eV,
            "fractions": {lbl.split("q = ")[1]: v["fraction"] for lbl, v in parts.items()},
            "supercell_defect_concentration_cm-3": supercell,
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
    checks = {"overlap_probability": overlap, "overlap_warning": overlap_warning, "defects": defects}
    md = {**bulk.metadata, "quantity": "sample_spectrum", "checks": checks, **(metadata or {})}
    sample = Spectrum(positions=positions, intensities=total, kind=bulk.kind, units=bulk.units, is_stick=False,
                      metadata=md)
    return SampleSpectrum(sample=sample, bulk=bulk, contributions=contributions, excess=excesses, checks=checks)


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
    grid_cm1: np.ndarray,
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
    ``grid_cm1``. ``refractive_index``: the host's at these wavenumbers,
    by default sqrt(eps_inf) from the bulk's Born-charge run. ``fill``:
    for a ``--displace-within`` defect calculation, its filler (``hessian.py``)."""
    from .ir import gamma_point_ir_spectrum, mode_cell, parse_born_charges

    if linewidth_cm1 <= 0:
        raise ValueError(f"linewidth_cm1 must be positive, got {linewidth_cm1}")
    grid = np.asarray(grid_cm1, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        bulk = gamma_point_ir_spectrum(bulk_dir, drop_below_cm1=drop_below_cm1)
        defect = gamma_point_ir_spectrum(defect_dir, drop_below_cm1=drop_below_cm1, fill=fill, born_from=born_from)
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
