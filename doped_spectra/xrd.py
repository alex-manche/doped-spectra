"""X-ray (and neutron) powder diffraction, and what dilute defects do to it.

0. What is and is not meaningful
--------------------------------
A powder pattern is easy to compute. Making it say something about dilute
defects is the work. At 10^16-10^19 cm^-3 (site fractions below about
10^-3) the Bragg intensities barely change; what can be measured is
usually the lattice-parameter shift, so the shift, against a resolution
the user gives, is the result. The pattern of a **defect supercell** is
not a sample's: its superlattice reflections come from the periodic order
of defects no real sample has. It is refused unless asked for, and then
labelled as such.

1. Patterns and structure factors
---------------------------------
``structure_factors`` returns complex F_hkl, vectorised, with pymatgen's
atomic scattering parameters and conventions (``XRDCalculator``): f =
Z - 41.78214 s^2 sum_i a_i exp(-b_i s^2), s = sin(theta)/lambda,
occupancies, a Debye-Waller factor exp(-B s^2), and the
Lorentz-polarisation factor (1 + cos^2 2theta) / (sin^2 theta cos theta).
Neutrons take pymatgen's coherent scattering lengths (``NDCalculator``)
and the Lorentz factor 1 / (sin^2 theta cos theta). ``powder_pattern``
merges and filters reflections as pymatgen does, so bulk CdTe reproduces
``XRDCalculator().get_pattern(structure, scaled=False)`` and
``NDCalculator`` (``tests/test_xrd.py``). pymatgen's ``get_pattern``
returns merged intensities only; the excess of part 2 needs the complex
amplitudes, which is why this exists. **No anomalous dispersion** (f',
f''): it matters near an absorption edge of an element in the sample, so
check the edges against the wavelength. No absorption,
extinction or preferred orientation, and the neutron lengths are real
(pymatgen's), so absorbing nuclei such as Cd are not treated as such.

2. The average crystal at real concentrations
---------------------------------------------
2a. **The lattice parameter, from the elastic dipole** (Clouet, Varvenne &
Jourdan, arXiv:1802.04062, Eq. 33). In a fixed-cell relaxation the defect
leaves a residual stress; P_ij = -V (sigma_ij^defect - sigma_ij^bulk), the
bulk from the same supercell and settings, so that the Pulay stress
cancels (the INCARs must match; refused otherwise). The relaxation volume
tensor is DeltaV_ij = S_ijkl P_kl, and the mean strain at concentrations
N_X is eps_ij = sum_X N_X S_ijkl P_kl^X; for a cubic host,
delta a / a = N DeltaV / 3 with DeltaV = Tr P / (3B). Elastic constants
are given, or read from a VASP IBRION = 6, ISIF = 3 OUTCAR ("TOTAL
ELASTIC MODULI"). The bulk modulus alone is used only for a cubic host.

The sign of VASP's printed stress is **not assumed**: ``VASP_STRESS_SIGN``
stays ``None`` until it is measured on real ISPIN = 2 output
(``measure_stress_sign``: pressure must rise on compression;
``studies/2026-10-15_xrd_stress_sign/``). Until then the OUTCAR route
needs ``stress_sign`` given, recorded. Every ISPIN = 1 stress of the VASP
6.6.0 build in ``docs/pitfalls.md`` is wrong (2,144 kB on 64-atom CdTe), so
those runs are refused.

**Charged defects.** The pressure of a charged periodic cell is not
uniquely defined (Bruneval, Varvenne, Crocombette & Clouet, PRB 91,
024107 (2015)). q != 0 is refused unless ``allow_charged``, recorded.

2b. **Static displacements and occupancy, to first order in N.**
DeltaF_X(G) = F_defect cell(G) - F_bulk cell(G) at the bulk's reciprocal
lattice points only, the defect cell first aligned onto the tiled bulk.
Per primitive cell, F(G) = F_bulk(G) + sum_X N_X Omega_prim DeltaF_X(G).
For an unrelaxed defect this is exactly a fractional-occupancy model. The
supercell matrix comes from the cells and a non-integer one is refused;
the superlattice reflections are dropped and counted. **Diffuse (Huang)
scattering is not included.**

2c. **Peak shifts.** Delta(2theta) = -2 tan(theta) eps_G, eps_G the strain
along G, for the strongest reflections, against a resolution the user
gives. No instrument numbers are built in.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np

from .core import Spectrum

__all__ = [
    "KBAR_TO_EV_PER_A3",
    "VASP_STRESS_SIGN",
    "wavelength_of",
    "reflections",
    "structure_factors",
    "lorentz_factor",
    "powder_pattern",
    "fundamental_reflections",
    "structure_factor_excess",
    "read_outcar_stress",
    "outcar_settings",
    "measure_stress_sign",
    "elastic_dipole",
    "read_elastic_moduli",
    "cubic_elastic_constants",
    "relaxation_volume_tensor",
    "mean_strain",
    "peak_shifts",
]

#: One kbar in eV/A^3: 1e8 Pa over 160.2176634 GPa.
KBAR_TO_EV_PER_A3 = 1e8 / 1.602176634e11

#: Standard (tensile-positive) stress = VASP_STRESS_SIGN x VASP's printed
#: "in kB" stress. ``None`` until measured on real output (module
#: docstring, part 2a).
VASP_STRESS_SIGN: int | None = None

_XRD_REASON = ("Its reflections are mapped onto the bulk's through M, so the bulk structure must be the cell "
               "the defect supercell was built from, or one that tiles it without rotation.")


def wavelength_of(value) -> float:
    """A wavelength in A: a pymatgen name (``CuKa``, ``MoKa1``, ...) or a
    number."""
    from pymatgen.analysis.diffraction.xrd import WAVELENGTHS

    if isinstance(value, str) and value in WAVELENGTHS:
        return float(WAVELENGTHS[value])
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"wavelength {value!r}: give A, or one of {', '.join(WAVELENGTHS)}") from None


# ---------------------------------------------------------------------------
# Part 1: structure factors and patterns
# ---------------------------------------------------------------------------


def reflections(lattice, wavelength: float, two_theta_range=(0.0, 90.0)) -> tuple[np.ndarray, np.ndarray]:
    """``(hkl, g)`` of the reflections within ``two_theta_range`` (degrees;
    ``None`` for the whole limiting sphere), g = 1/d in 1/A, in pymatgen's
    order: by g, then by -h, -k, -l."""
    if two_theta_range is None:
        min_r, max_r = 0.0, 2.0 / wavelength
    else:
        min_r, max_r = (2.0 * math.sin(math.radians(t / 2.0)) / wavelength for t in two_theta_range)
    points = lattice.reciprocal_lattice_crystallographic.get_points_in_sphere([[0, 0, 0]], [0, 0, 0], max_r)
    if min_r:
        points = [p for p in points if p[1] >= min_r]
    points = sorted(points, key=lambda p: (p[1], -p[0][0], -p[0][1], -p[0][2]))
    hkl = np.array([[round(i) for i in p[0]] for p in points if p[1] != 0], dtype=int).reshape(-1, 3)
    g = np.array([p[1] for p in points if p[1] != 0], dtype=float)
    return hkl, g


def _scatterers(structure, probe: str, debye_waller: dict | None):
    """Per (site, species): fractional coordinates, occupancy, Debye-Waller
    B, and the X-ray parameters (Z, a_i, b_i) or the neutron length."""
    from pymatgen.analysis.diffraction.neutron import ATOMIC_SCATTERING_LEN
    from pymatgen.analysis.diffraction.xrd import ATOMIC_SCATTERING_PARAMS

    debye_waller = debye_waller or {}
    frac, occupancy, dw, zs, coeffs, lengths = [], [], [], [], [], []
    for site in structure:
        for species, occu in site.species.items():
            symbol = species.symbol
            if probe == "xray":
                if symbol not in ATOMIC_SCATTERING_PARAMS:
                    raise ValueError(f"no X-ray scattering parameters for {symbol} in pymatgen")
                zs.append(species.Z)
                coeffs.append(ATOMIC_SCATTERING_PARAMS[symbol])
            elif probe == "neutron":
                if symbol not in ATOMIC_SCATTERING_LEN:
                    raise ValueError(f"no neutron scattering length for {symbol} in pymatgen")
                lengths.append(ATOMIC_SCATTERING_LEN[symbol])
            else:
                raise ValueError(f"probe must be 'xray' or 'neutron', got {probe!r}")
            frac.append(site.frac_coords)
            occupancy.append(occu)
            dw.append(debye_waller.get(symbol, 0.0))
    return (np.array(frac, dtype=float), np.array(occupancy, dtype=float), np.array(dw, dtype=float),
            np.array(zs, dtype=float), np.array(coeffs, dtype=float), np.array(lengths, dtype=float))


def structure_factors(structure, hkl, *, probe: str = "xray", debye_waller: dict | None = None,
                      lattice=None) -> np.ndarray:
    """Complex F_hkl of ``structure`` at Miller indices ``hkl`` (n, 3), in
    its own cell, vectorised (module docstring, part 1). ``lattice``: the
    one that sets s = 1/(2d) (default the structure's own)."""
    hkl = np.atleast_2d(np.asarray(hkl, dtype=float))
    lattice = structure.lattice if lattice is None else lattice
    reciprocal = np.asarray(lattice.reciprocal_lattice_crystallographic.matrix, dtype=float)
    g = np.linalg.norm(hkl @ reciprocal, axis=1)
    s2 = (g / 2.0) ** 2
    frac, occupancy, dw, zs, coeffs, lengths = _scatterers(structure, probe, debye_waller)
    phase = np.exp(2j * np.pi * (frac @ hkl.T))  # (sites, n)
    if probe == "xray":
        a, b = coeffs[:, :, 0], coeffs[:, :, 1]  # (sites, 4)
        form = zs[:, None] - 41.78214 * s2[None, :] * np.einsum("mi,min->mn", a, np.exp(-b[:, :, None] * s2[None, None, :]))
    else:
        form = np.repeat(lengths[:, None], len(g), axis=1)
    return np.sum(occupancy[:, None] * form * np.exp(-dw[:, None] * s2[None, :]) * phase, axis=0)


def lorentz_factor(theta: np.ndarray, probe: str = "xray") -> np.ndarray:
    """pymatgen's Lorentz(-polarisation) factor at Bragg angle ``theta``
    (radians): (1 + cos^2 2theta) / (sin^2 theta cos theta) for X-rays, 1 /
    (sin^2 theta cos theta) for neutrons."""
    theta = np.asarray(theta, dtype=float)
    base = 1.0 / (np.sin(theta) ** 2 * np.cos(theta))
    return (1.0 + np.cos(2.0 * theta) ** 2) * base if probe == "xray" else base


def _merge(two_theta, intensity, hkl, d, is_hex: bool):
    """pymatgen's merging: a reflection within TWO_THETA_TOL of an earlier
    one adds to it; then lines below SCALED_INTENSITY_TOL of the strongest
    are dropped, and the indices grouped into families."""
    from pymatgen.analysis.diffraction.core import AbstractDiffractionPatternCalculator as Calc
    from pymatgen.analysis.diffraction.core import get_unique_families

    peaks: dict[float, list] = {}
    order: list[float] = []
    for tt, value, index, spacing in zip(two_theta, intensity, hkl, d):
        label = tuple(int(i) for i in index)
        if is_hex:
            label = (label[0], label[1], -label[0] - label[1], label[2])
        near = np.where(np.abs(np.subtract(order, tt)) < Calc.TWO_THETA_TOL)[0]
        if len(near):
            peaks[order[near[0]]][0] += value
            peaks[order[near[0]]][1].append(label)
        else:
            peaks[tt] = [value, [label], spacing]
            order.append(tt)
    strongest = max(v[0] for v in peaks.values())
    x, y, families, spacings = [], [], [], []
    for tt in sorted(peaks):
        value, labels, spacing = peaks[tt]
        if value / strongest * 100 > Calc.SCALED_INTENSITY_TOL:
            x.append(tt)
            y.append(value)
            families.append([{"hkl": k, "multiplicity": m} for k, m in get_unique_families(labels).items()])
            spacings.append(spacing)
    return np.array(x), np.array(y), families, spacings


def powder_pattern(
    structure,
    *,
    wavelength="CuKa",
    two_theta_range=(0.0, 90.0),
    probe: str = "xray",
    debye_waller: dict | None = None,
    defect_supercell: bool = False,
    metadata: dict | None = None,
) -> Spectrum:
    """The powder pattern of ``structure``'s periodic crystal: sticks at 2theta
    (degrees), intensities |F|^2 times the Lorentz(-polarisation) factor,
    unscaled, labelled by hkl family (module docstring, part 1).
    ``defect_supercell``: the caller knows this is a defect supercell and
    wants its pattern anyway; it is labelled as not a sample's."""
    lam = wavelength_of(wavelength)
    hkl, g = reflections(structure.lattice, lam, two_theta_range)
    if not len(hkl):
        raise ValueError(f"no reflection between {two_theta_range} degrees at {lam} A")
    theta = np.arcsin(lam * g / 2.0)
    f = structure_factors(structure, hkl, probe=probe, debye_waller=debye_waller)
    intensity = (f * f.conjugate()).real * lorentz_factor(theta, probe)
    x, y, families, spacings = _merge(np.degrees(2 * theta), intensity, hkl, 1.0 / g, structure.lattice.is_hexagonal())
    labels = [" ".join(f"({' '.join(str(i) for i in fam['hkl'])})" for fam in group) for group in families]
    md = {
        "technique": "XRD" if probe == "xray" else "neutron diffraction",
        "quantity": "powder_pattern", "probe": probe, "wavelength_ang": lam,
        "two_theta_range_deg": list(two_theta_range) if two_theta_range is not None else None,
        "intensity_units": "|F|^2 x Lorentz factor, unscaled", "hkls": families, "d_hkls_ang": spacings,
        "debye_waller": debye_waller or {}, "formula": structure.composition.reduced_formula,
        "not_included": "anomalous dispersion (f', f''), absorption, extinction, preferred orientation",
        **(metadata or {}),
    }
    if defect_supercell:
        md["warning"] = ("DEFECT SUPERCELL PATTERN, NOT A SAMPLE'S: its superlattice reflections come from the "
                         "periodic order of defects that no real sample has")
    return Spectrum(positions=x, intensities=y, kind="xrd", units="deg", is_stick=True, labels=labels, metadata=md)


# ---------------------------------------------------------------------------
# Part 2b: the defect's structure-factor excess
# ---------------------------------------------------------------------------


def fundamental_reflections(hkl_super, matrix) -> tuple[np.ndarray, np.ndarray]:
    """Which supercell reflections are the bulk's: h_bulk = M^-1 h_super
    integer, with supercell lattice = M @ bulk lattice. Returns the mask
    and the bulk indices."""
    hkl_super = np.atleast_2d(np.asarray(hkl_super, dtype=float))
    bulk = hkl_super @ np.linalg.inv(np.asarray(matrix, dtype=float)).T
    mask = np.all(np.abs(bulk - np.rint(bulk)) < 1e-8, axis=1)
    return mask, np.rint(bulk).astype(int)


def _aligned(defect, bulk, matrix, tolerance: float):
    """The defect cell shifted so its atoms sit on the bulk tiled by
    ``matrix``: the translation that puts most of them within
    ``tolerance`` A of a bulk site of their species. Refused below 90%."""
    from pymatgen.core import Structure

    tiled = bulk.copy()
    tiled.make_supercell(matrix)
    lattice = np.asarray(defect.lattice.matrix)
    species_d = np.array([s.specie.symbol for s in defect])
    species_t = np.array([s.specie.symbol for s in tiled])
    frac_d, frac_t = np.asarray(defect.frac_coords), np.asarray(tiled.frac_coords)
    best = (-1, None)
    anchor = next((i for i, sp in enumerate(species_d) if sp in set(species_t)), None)
    if anchor is None:
        raise ValueError("the defect cell shares no species with the bulk")
    for j in np.flatnonzero(species_t == species_d[anchor]):
        shift = frac_d[anchor] - frac_t[j]
        moved = frac_d - shift
        matched = 0
        for sp in set(species_d):
            a, b = moved[species_d == sp], frac_t[species_t == sp]
            if not len(b):
                continue
            delta = a[:, None, :] - b[None, :, :]
            delta -= np.rint(delta)
            distance = np.linalg.norm(delta @ lattice, axis=2)
            matched += int(np.sum(distance.min(axis=1) <= tolerance))
        if matched > best[0]:
            best = (matched, shift)
    fraction = best[0] / len(defect)
    if fraction < 0.9:
        raise ValueError(f"only {fraction:.0%} of the defect cell's atoms sit within {tolerance} A of the tiled "
                         "bulk: it is not this bulk's supercell with a point defect")
    shifted = Structure(defect.lattice, [site.species for site in defect], np.asarray(defect.frac_coords) - best[1],
                        to_unit_cell=True)
    return shifted, {"translation_frac": [float(v) for v in best[1]], "atoms_on_bulk_sites": best[0]}


def structure_factor_excess(
    defect,
    bulk,
    hkl_bulk,
    *,
    probe: str = "xray",
    debye_waller: dict | None = None,
    match_tolerance: float = 0.5,
) -> tuple[np.ndarray, dict]:
    """DeltaF(G) = F_defect cell(G) - F_bulk cell(G) at the bulk's
    reflections ``hkl_bulk`` (module docstring, part 2b), the defect cell
    aligned onto the bulk tiled by M (``hessian.supercell_matrix``; a
    non-integer M is refused). F_bulk cell = det(M) F_bulk. Per primitive
    cell of the sample, F = F_bulk + N Omega_bulk DeltaF."""
    from .hessian import supercell_matrix

    matrix = supercell_matrix(defect.lattice, bulk.lattice, reason=_XRD_REASON)
    aligned, record = _aligned(defect, bulk, matrix, match_tolerance)
    hkl_bulk = np.atleast_2d(np.asarray(hkl_bulk, dtype=int))
    hkl_super = hkl_bulk @ matrix.T
    f_defect = structure_factors(aligned, hkl_super, probe=probe, debye_waller=debye_waller)
    f_bulk = round(abs(np.linalg.det(matrix))) * structure_factors(bulk, hkl_bulk, probe=probe,
                                                                    debye_waller=debye_waller)
    record.update(supercell_matrix=matrix.tolist(), cells=int(round(abs(np.linalg.det(matrix)))))
    return f_defect - f_bulk, record


# ---------------------------------------------------------------------------
# Part 2a: the elastic dipole and the mean strain
# ---------------------------------------------------------------------------


def read_outcar_stress(path) -> np.ndarray:
    """The last "in kB" stress of a VASP OUTCAR, as printed (XX YY ZZ XY YZ
    ZX), as a symmetric 3x3 in kB, VASP's own sign."""
    lines = [line for line in Path(path).read_text(errors="replace").splitlines() if line.strip().startswith("in kB")]
    if not lines:
        raise ValueError(f"{path}: no 'in kB' stress (was ISIF >= 1?)")
    xx, yy, zz, xy, yz, zx = (float(v) for v in lines[-1].split()[2:8])
    return np.array([[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]])


_SETTING_TAGS = ("ENCUT", "PREC", "ISPIN", "ISIF", "GGA", "LDAU", "LHFCALC", "NELECT")


def outcar_settings(path) -> dict:
    """The settings a stress comparison needs to match, from an OUTCAR's
    parameter echo, with the VASP version and the cell volume."""
    import re

    text = Path(path).read_text(errors="replace")
    settings: dict = {}
    for tag in _SETTING_TAGS:
        match = re.search(rf"^\s*{tag}\s*=\s*(\S+)", text, flags=re.MULTILINE)
        settings[tag] = match.group(1).rstrip(";") if match else None
    version = re.search(r"vasp\.(\d+\.\d+\.\d+)", text)
    settings["VASP"] = version.group(1) if version else None
    volumes = re.findall(r"volume of cell\s*:\s*([0-9.]+)", text)
    settings["volume_A3"] = float(volumes[-1]) if volumes else None
    return settings


def _refuse_ispin1_660(settings: dict, path) -> None:
    if settings.get("ISPIN") == "1" and str(settings.get("VASP", "")).startswith("6.6.0"):
        raise ValueError(
            f"{path} is an ISPIN = 1 run of VASP 6.6.0, whose stresses are wrong on one build (docs/pitfalls.md, "
            "'Known issues': 2,144 kB on 64-atom CdTe). Rerun at ISPIN = 2."
        )


def measure_stress_sign(compressed_outcar, expanded_outcar) -> dict:
    """VASP's stress sign, measured: the same cell compressed and expanded,
    same settings. Pressure must rise on compression (a positive bulk
    modulus), so the printed mean stress of the compressed cell, less the
    expanded one's, is positive if VASP prints pressure (compressive
    positive) and negative if it prints tensile-positive stress. Returns
    the sign that turns VASP's printed stress into the tensile-positive
    one, with the numbers."""
    a, b = outcar_settings(compressed_outcar), outcar_settings(expanded_outcar)
    for settings, path in ((a, compressed_outcar), (b, expanded_outcar)):
        _refuse_ispin1_660(settings, path)
    differ = [t for t in _SETTING_TAGS if t != "ISIF" and a[t] != b[t]]
    if differ:
        raise ValueError(f"the two runs differ in {differ}: the measurement needs the same settings")
    if not (a["volume_A3"] and b["volume_A3"]) or a["volume_A3"] >= b["volume_A3"]:
        raise ValueError(f"{compressed_outcar} must have the smaller volume ({a['volume_A3']} vs {b['volume_A3']} A^3)")
    mean_a = float(np.trace(read_outcar_stress(compressed_outcar)) / 3)
    mean_b = float(np.trace(read_outcar_stress(expanded_outcar)) / 3)
    if mean_a == mean_b:
        raise ValueError("the two printed stresses are the same: the strain is too small to tell")
    return {"sign": -1 if mean_a > mean_b else 1, "printed_mean_kB": {"compressed": mean_a, "expanded": mean_b},
            "volumes_A3": {"compressed": a["volume_A3"], "expanded": b["volume_A3"]}, "settings": a}


def elastic_dipole(
    defect_outcar,
    bulk_outcar,
    *,
    stress_sign: int | None = None,
    charge: int = 0,
    allow_charged: bool = False,
) -> tuple[np.ndarray, dict]:
    """P_ij = -V (sigma_ij^defect - sigma_ij^bulk), in eV, from the residual
    stresses of a fixed-cell defect relaxation and the bulk supercell with
    the same settings (module docstring, part 2a). ``stress_sign``: the
    measured sign of VASP's printed stress (default ``VASP_STRESS_SIGN``,
    refused while that is unmeasured). A charged cell is refused unless
    ``allow_charged``."""
    sign = VASP_STRESS_SIGN if stress_sign is None else int(stress_sign)
    if sign not in (1, -1):
        raise ValueError(
            "The sign of VASP's printed stress has not been measured on real output yet (xrd.py, part 2a): "
            "measure it (xrd.measure_stress_sign; studies/2026-10-15_xrd_stress_sign/) and pass "
            "stress_sign= (CLI --vasp-stress-sign), which is recorded."
        )
    if charge != 0 and not allow_charged:
        raise ValueError(
            f"q = {charge:+d}: the pressure of a charged periodic cell is not uniquely defined (Bruneval, Varvenne, "
            "Crocombette & Clouet, PRB 91, 024107 (2015)), so neither is its elastic dipole. allow_charged= "
            "(CLI --allow-charged) proceeds with that caveat recorded."
        )
    d, b = outcar_settings(defect_outcar), outcar_settings(bulk_outcar)
    for settings, path in ((d, defect_outcar), (b, bulk_outcar)):
        _refuse_ispin1_660(settings, path)
    differ = [t for t in _SETTING_TAGS if t not in ("ISIF", "NELECT") and d[t] != b[t]]
    if differ:
        raise ValueError(f"{defect_outcar} and {bulk_outcar} differ in {differ}: the Pulay stress cancels only "
                         "between runs with the same settings")
    if d["volume_A3"] is None or b["volume_A3"] is None or abs(d["volume_A3"] - b["volume_A3"]) > 1e-3 * b["volume_A3"]:
        raise ValueError(f"the defect cell ({d['volume_A3']} A^3) and the bulk supercell ({b['volume_A3']} A^3) "
                         "must be the same fixed cell")
    stress = sign * (read_outcar_stress(defect_outcar) - read_outcar_stress(bulk_outcar)) * KBAR_TO_EV_PER_A3
    dipole = -d["volume_A3"] * stress
    record = {"stress_sign": sign, "stress_sign_from": "VASP_STRESS_SIGN" if stress_sign is None else "given",
              "volume_A3": d["volume_A3"], "residual_stress_eV_per_A3": stress.tolist(), "charge": charge,
              "settings": {t: d[t] for t in _SETTING_TAGS}}
    if charge != 0:
        record["caveat"] = ("charged cell: its pressure, and so this dipole, is not uniquely defined (Bruneval et "
                            "al., PRB 91, 024107 (2015))")
    return dipole, record


def read_elastic_moduli(path) -> np.ndarray:
    """The 6x6 elastic tensor (GPa, Voigt order xx yy zz yz xz xy) from a VASP
    IBRION = 6, ISIF = 3 OUTCAR's "TOTAL ELASTIC MODULI (kBar)" table,
    whose rows and columns VASP orders XX YY ZZ XY YZ ZX."""
    lines = Path(path).read_text(errors="replace").splitlines()
    starts = [k for k, line in enumerate(lines) if "TOTAL ELASTIC MODULI" in line]
    if not starts:
        raise ValueError(f"{path}: no 'TOTAL ELASTIC MODULI' (an IBRION = 6, ISIF = 3 run prints it)")
    rows = []
    for line in lines[starts[-1] + 1:]:
        parts = line.split()
        if len(parts) == 7 and parts[0] in ("XX", "YY", "ZZ", "XY", "YZ", "ZX"):
            rows.append([float(v) for v in parts[1:]])
        if len(rows) == 6:
            break
    if len(rows) != 6:
        raise ValueError(f"{path}: the TOTAL ELASTIC MODULI table is incomplete")
    vasp = np.array(rows) / 10.0  # kBar -> GPa
    order = [0, 1, 2, 4, 5, 3]  # VASP XX YY ZZ XY YZ ZX -> Voigt xx yy zz yz xz(=zx) xy
    return vasp[np.ix_(order, order)]


def cubic_elastic_constants(c11: float, c12: float, c44: float) -> np.ndarray:
    """The 6x6 Voigt elastic tensor (GPa) of a cubic crystal."""
    c = np.zeros((6, 6))
    c[:3, :3] = c12
    np.fill_diagonal(c[:3, :3], c11)
    c[3, 3] = c[4, 4] = c[5, 5] = c44
    return c


def relaxation_volume_tensor(dipole: np.ndarray, elastic_gpa: np.ndarray) -> np.ndarray:
    """DeltaV_ij = S_ijkl P_kl (A^3) from P (eV) and C (GPa, Voigt): the
    strain of one defect per unit volume."""
    elastic = np.asarray(elastic_gpa, dtype=float) / 160.2176634  # GPa -> eV/A^3
    p = np.asarray(dipole, dtype=float)
    voigt = np.array([p[0, 0], p[1, 1], p[2, 2], p[1, 2], p[0, 2], p[0, 1]])
    e = np.linalg.solve(elastic, voigt)  # engineering shears
    return np.array([[e[0], e[5] / 2, e[4] / 2], [e[5] / 2, e[1], e[3] / 2], [e[4] / 2, e[3] / 2, e[2]]])


def mean_strain(terms) -> np.ndarray:
    """eps_ij = sum_X N_X DeltaV_ij^X: ``terms`` is ``[(N in cm^-3, DeltaV
    in A^3), ...]``, one per defect and charge state (with its fraction
    in N)."""
    total = np.zeros((3, 3))
    for concentration, volume in terms:
        total += float(concentration) * 1e-24 * np.asarray(volume, dtype=float)
    return total


def peak_shifts(lattice, hkl, strain: np.ndarray, wavelength) -> tuple[np.ndarray, np.ndarray]:
    """``(two_theta, Delta two_theta)`` in degrees of reflections ``hkl`` of
    ``lattice`` under ``strain``: Delta(2theta) = -2 tan(theta) eps_G, with
    eps_G = g.strain.g along the unit reciprocal vector (module docstring,
    part 2c)."""
    lam = wavelength_of(wavelength)
    reciprocal = np.asarray(lattice.reciprocal_lattice_crystallographic.matrix, dtype=float)
    vectors = np.atleast_2d(np.asarray(hkl, dtype=float)) @ reciprocal
    g = np.linalg.norm(vectors, axis=1)
    unit = vectors / g[:, None]
    along = np.einsum("ni,ij,nj->n", unit, np.asarray(strain, dtype=float), unit)
    theta = np.arcsin(lam * g / 2.0)
    return np.degrees(2 * theta), np.degrees(-2.0 * np.tan(theta) * along)
