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
The constants are those of the cell they were measured on, which
``elastic_cell_mismatch`` compares with the defects' host supercell: the
strain and the pressure between the two are recorded, and a strain above
``ELASTIC_CELL_STRAIN_WARN`` is warned about. What it does to the constants
is not estimated.

The sign of VASP's printed stress is **measured, not assumed**
(``measure_stress_sign``: pressure must rise on compression). On VASP
6.6.0, ISPIN = 2, primitive CdTe at 0.99 and 1.01 a0 printed a larger mean
for the compressed cell, so VASP prints pressure and ``VASP_STRESS_SIGN``
is -1 (``studies/2026-10-15_xrd_stress_sign/``, BlueBEAR job 57845878;
at a0 the print, +13.27 kB, agrees with -dE/dV, +14.58 kB). ``stress_sign``
overrides it, recorded. Every ISPIN = 1 stress of the VASP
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
    "read_outcar_lattice",
    "outcar_settings",
    "measure_stress_sign",
    "elastic_dipole",
    "read_elastic_moduli",
    "elastic_tensor_from_strains",
    "read_elastic_cell",
    "elastic_cell_mismatch",
    "strained_lattice",
    "voigt_strain_tensor",
    "cubic_elastic_constants",
    "relaxation_volume_tensor",
    "orientation_average",
    "mean_strain",
    "peak_shifts",
    "sample_pattern",
    "XRD_DEFECT_KEYS",
    "sample_from_defects_file",
]

def _read_text(path) -> str:
    """A text file, gzipped or not (an OUTCAR may be stored as .gz)."""
    from monty.io import zopen

    with zopen(str(path), "rb") as handle:
        return handle.read().decode(errors="replace")


#: One kbar in eV/A^3: 1e8 Pa over 160.2176634 GPa.
KBAR_TO_EV_PER_A3 = 1e8 / 1.602176634e11

#: Standard (tensile-positive) stress = VASP_STRESS_SIGN x VASP's printed
#: "in kB" stress. Measured: VASP prints pressure (module docstring, part 2a).
VASP_STRESS_SIGN: int | None = -1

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
    wavelength=None,
    two_theta_range=(0.0, 90.0),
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
    if wavelength is not None:
        every, _ = reflections(defect.lattice, wavelength_of(wavelength), two_theta_range)
        mask, _ = fundamental_reflections(every, matrix)
        record["superlattice_reflections_dropped"] = int((~mask).sum())
        record["superlattice_note"] = ("the defect cell's own superlattice reflections come from its periodic "
                                       "order of defects, which a sample does not have: dropped")
    return f_defect - f_bulk, record


# ---------------------------------------------------------------------------
# Part 2a: the elastic dipole and the mean strain
# ---------------------------------------------------------------------------


def read_outcar_stress(path, first: bool = False) -> np.ndarray:
    """The last "in kB" stress of a VASP OUTCAR, as printed (XX YY ZZ XY YZ
    ZX), as a symmetric 3x3 in kB, VASP's own sign. With ``first``, the
    first one: the unstrained cell's in an IBRION = 6 run, whose later
    ones are its strained cells'."""
    lines = [line for line in _read_text(path).splitlines() if line.strip().startswith("in kB")]
    if not lines:
        raise ValueError(f"{path}: no 'in kB' stress (was ISIF >= 1?)")
    xx, yy, zz, xy, yz, zx = (float(v) for v in lines[0 if first else -1].split()[2:8])
    return np.array([[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]])


def read_outcar_lattice(path, first: bool = False) -> np.ndarray | None:
    """The direct lattice vectors (rows, A) of a VASP OUTCAR: its last
    "direct lattice vectors" block, or with ``first`` its first (as
    ``read_outcar_stress``). None if it prints none, which no VASP run
    does."""
    import re

    lines = _read_text(path).splitlines()
    starts = [k for k, line in enumerate(lines) if "direct lattice vectors" in line]
    if not starts:
        return None
    start = starts[0 if first else -1]
    # Six F13.9 numbers a row, which run together when one is large and negative.
    rows = [re.findall(r"-?\d+\.\d+", line)[:3] for line in lines[start + 1:start + 4]]
    if len(rows) != 3 or any(len(row) != 3 for row in rows):
        raise ValueError(f"{path}: the lattice vectors after line {start + 1} are incomplete")
    return np.array(rows, dtype=float)


_SETTING_TAGS = ("ENCUT", "PREC", "ISPIN", "ISIF", "GGA", "LDAU", "LHFCALC", "NELECT")


def outcar_settings(path) -> dict:
    """The settings a stress comparison needs to match, from an OUTCAR's
    parameter echo, with the VASP version and the cell volume."""
    import re

    text = _read_text(path)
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


def measure_stress_sign(compressed_outcar, expanded_outcar, allow_unconverged: bool = False) -> dict:
    """VASP's stress sign, measured: the same cell compressed and expanded,
    same settings. Pressure must rise on compression (a positive bulk
    modulus), so the printed mean stress of the compressed cell, less the
    expanded one's, is positive if VASP prints pressure (compressive
    positive) and negative if it prints tensile-positive stress. Returns
    the sign that turns VASP's printed stress into the tensile-positive
    one, with the numbers. A run whose SCF stopped at NELM short of EDIFF
    is refused unless ``allow_unconverged`` (``_convergence.py``)."""
    from ._convergence import require_scf_converged, scf_gate

    with scf_gate(allow_unconverged):
        require_scf_converged([compressed_outcar, expanded_outcar], "stress runs")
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
    allow_unconverged: bool = False,
) -> tuple[np.ndarray, dict]:
    """P_ij = -V (sigma_ij^defect - sigma_ij^bulk), in eV, from the residual
    stresses of a fixed-cell defect relaxation and the bulk supercell with
    the same settings (module docstring, part 2a). ``stress_sign``: the
    measured sign of VASP's printed stress (default ``VASP_STRESS_SIGN``,
    -1, measured). A charged cell is refused unless
    ``allow_charged``. A run whose last ionic step's SCF stopped at NELM
    short of EDIFF is refused unless ``allow_unconverged``, which the
    record notes (``_convergence.py``); the earlier steps of a relaxation
    are not used, and not judged."""
    from ._convergence import require_scf_converged, scf_gate

    sign = VASP_STRESS_SIGN if stress_sign is None else int(stress_sign)
    if sign not in (1, -1):
        raise ValueError(
            f"stress_sign must be +1 or -1, not {stress_sign!r} (xrd.measure_stress_sign; VASP 6.6.0 "
            "prints pressure, so -1: studies/2026-10-15_xrd_stress_sign/)"
        )
    if charge != 0 and not allow_charged:
        raise ValueError(
            f"q = {charge:+d}: the pressure of a charged periodic cell is not uniquely defined (Bruneval, Varvenne, "
            "Crocombette & Clouet, PRB 91, 024107 (2015)), so neither is its elastic dipole. allow_charged= "
            "(CLI --allow-charged) proceeds with that caveat recorded."
        )
    with scf_gate(allow_unconverged) as gate:
        require_scf_converged([defect_outcar, bulk_outcar], "stress runs", final_only=True)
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
              "settings": {t: d[t] for t in _SETTING_TAGS}, **gate.provenance()}
    if charge != 0:
        record["caveat"] = ("charged cell: its pressure, and so this dipole, is not uniquely defined (Bruneval et "
                            "al., PRB 91, 024107 (2015))")
    return dipole, record


#: The order of VASP's elastic tables and printed stress (XX YY ZZ XY YZ ZX)
#: as Voigt indices (xx yy zz yz xz xy).
_VASP_TO_VOIGT = [0, 1, 2, 4, 5, 3]


def read_elastic_moduli(path, table: str = "TOTAL ELASTIC MODULI", allow_unconverged: bool = False) -> np.ndarray:
    """The 6x6 elastic tensor (GPa, Voigt order xx yy zz yz xz xy) from a VASP
    OUTCAR's ``table`` (kBar), whose rows and columns VASP orders XX YY ZZ
    XY YZ ZX. The default is an IBRION = 6, ISIF = 3 run's total; "ELASTIC
    MODULI CONTR FROM IONIC RELAXATION" is the part a DFPT or finite
    displacement run at ISIF = 2 prints, which ``elastic_tensor_from_strains``
    adds to the clamped-ion tensor. Every displacement's SCF enters the
    table, so one that stopped at NELM short of EDIFF is refused unless
    ``allow_unconverged`` (``_convergence.py``)."""
    from ._convergence import require_scf_converged, scf_gate

    with scf_gate(allow_unconverged):
        require_scf_converged([path], "elastic-moduli runs")
    lines = _read_text(path).splitlines()
    starts = [k for k, line in enumerate(lines) if table in line]
    if not starts:
        raise ValueError(f"{path}: no '{table}' (an IBRION = 6, ISIF = 3 run prints the total)")
    rows = []
    for line in lines[starts[-1] + 1:]:
        parts = line.split()
        if len(parts) == 7 and parts[0] in ("XX", "YY", "ZZ", "XY", "YZ", "ZX"):
            rows.append([float(v) for v in parts[1:]])
        if len(rows) == 6:
            break
    if len(rows) != 6:
        raise ValueError(f"{path}: the {table} table is incomplete")
    vasp = np.array(rows) / 10.0  # kBar -> GPa
    return vasp[np.ix_(_VASP_TO_VOIGT, _VASP_TO_VOIGT)]


def voigt_strain_tensor(component: int, delta: float) -> np.ndarray:
    """The symmetric strain tensor of Voigt component ``component`` (0-5:
    xx yy zz yz xz xy) at engineering strain ``delta``: a shear's two
    off-diagonal elements are delta / 2 each."""
    pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    i, j = pairs[component]
    eps = np.zeros((3, 3))
    if i == j:
        eps[i, i] = delta
    else:
        eps[i, j] = eps[j, i] = delta / 2
    return eps


def strained_lattice(lattice: np.ndarray, component: int, delta: float) -> np.ndarray:
    """Lattice vectors (rows) under Voigt strain ``component`` at ``delta``,
    the atoms' fractional coordinates kept: r' = (1 + eps) r."""
    return np.asarray(lattice, dtype=float) @ (np.eye(3) + voigt_strain_tensor(component, delta)).T


def elastic_tensor_from_strains(
    outcars: dict, delta: float, *, ionic_outcar=None, stress_sign: int | None = None,
    allow_unconverged: bool = False,
) -> tuple[np.ndarray, dict]:
    """The elastic tensor (GPa, Voigt) from statics strained by +/- ``delta``
    along each Voigt component, the ions at fixed fractional coordinates:
    ``outcars[(component, +1 or -1)]``. Central differences of the
    standard (tensile-positive) stress give the clamped-ion tensor,
    C_ij = d sigma_i / d eps_j; with ``ionic_outcar``, its "ELASTIC MODULI
    CONTR FROM IONIC RELAXATION" is added, which is how VASP's own total is
    made. The sign of VASP's stress is the measured one
    (``VASP_STRESS_SIGN``) unless given. The runs must share their settings,
    and the record has the clamped tensor, the ionic part and the
    asymmetry of the result before it is symmetrised, and the cell the
    runs straddle (``cell``: its lattice and printed stress), which
    ``sample_from_defects_file`` compares with the defects' host. A strained static
    whose SCF stopped at NELM short of EDIFF gives a stress, and so a column
    of the tensor, that is not converged: refused, with the ionic run,
    unless ``allow_unconverged`` (``_convergence.py``), which is recorded."""
    from ._convergence import require_scf_converged, scf_gate

    sign = VASP_STRESS_SIGN if stress_sign is None else int(stress_sign)
    if sign not in (1, -1):
        raise ValueError(f"stress_sign must be +1 or -1, not {stress_sign!r}")
    missing = [(j, s) for j in range(6) for s in (1, -1) if (j, s) not in outcars]
    if missing:
        raise ValueError(f"no strained run for (component, sign) {missing}")
    settings = {key: outcar_settings(path) for key, path in outcars.items()}
    reference = settings[(0, 1)]
    for key, found in settings.items():
        _refuse_ispin1_660(found, outcars[key])
        differ = [t for t in _SETTING_TAGS if found[t] != reference[t]]
        if differ:
            raise ValueError(f"the strained runs differ in {differ} ({outcars[key]}): they must share settings")

    def voigt_stress(path) -> np.ndarray:
        s = sign * read_outcar_stress(path) / 10.0  # kB -> GPa, standard sign
        return np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])

    with scf_gate(allow_unconverged) as gate:
        require_scf_converged(list(outcars.values()), "strained statics")
        clamped = np.zeros((6, 6))
        for j in range(6):
            clamped[:, j] = (voigt_stress(outcars[(j, 1)]) - voigt_stress(outcars[(j, -1)])) / (2 * delta)
        ionic = (read_elastic_moduli(ionic_outcar, "ELASTIC MODULI CONTR FROM IONIC RELAXATION")
                 if ionic_outcar else None)
    total = clamped + (ionic if ionic is not None else 0.0)
    asymmetry = float(np.abs(total - total.T).max() / np.abs(total).max())
    symmetric = 0.5 * (total + total.T)
    eigenvalues = np.linalg.eigvalsh(symmetric)
    return symmetric, {
        "clamped_gpa": clamped.tolist(),
        "ionic_gpa": ionic.tolist() if ionic is not None else None,
        "ionic_from": str(ionic_outcar) if ionic_outcar else None,
        "strain": delta,
        "stress_sign": sign,
        "asymmetry_before_symmetrising": asymmetry,
        "eigenvalues_gpa": eigenvalues.tolist(),
        "positive_definite": bool(eigenvalues.min() > 0),
        "settings": {k: v for k, v in reference.items() if k != "volume_A3"},
        "cell": _straddled_cell(outcars),
        **gate.provenance(),
    }


#: The linear strain between the cell elastic constants were measured on and
#: the defects' host supercell above which ``sample_from_defects_file``
#: warns. A choice, not a measurement: two relaxations of one cell at one
#: level of theory agree far closer than 0.5%, and the case that prompted
#: the check (NFPP, studies/2026-10-19_nfpp_xrd) is 1.5 to 2.1%.
ELASTIC_CELL_STRAIN_WARN = 0.005

#: How far from integers M = host lattice @ inverse(tensor's lattice) may be
#: for the host to count as a supercell of the tensor's cell: a strain e
#: between them moves an element of M by about e times the cell multiple.
_ELASTIC_CELL_MATRIX_TOL = 0.2


def _straddled_cell(outcars: dict) -> dict:
    """The cell strained statics straddle: the +/- lattices average to the
    unstrained one exactly, and their printed stresses to its own up to
    second order in the strain."""
    lattices = [read_outcar_lattice(path) for path in outcars.values()]
    return {
        "lattice_A": None if any(found is None for found in lattices) else np.mean(lattices, axis=0).tolist(),
        "printed_stress_kB": np.mean([read_outcar_stress(path) for path in outcars.values()], axis=0).tolist(),
    }


def read_elastic_cell(source) -> dict:
    """The cell elastic constants were measured on, as
    ``sample_from_defects_file`` takes it (``elastic_cell``), from the run
    itself: an OUTCAR gives its first lattice and its first printed stress
    (the unstrained cell of an IBRION = 6 run; the only one of a static),
    any other file is read as a structure and gives the lattice alone."""
    if "OUTCAR" in Path(source).name:
        lattice = read_outcar_lattice(source, first=True)
        if lattice is None:
            raise ValueError(f"{source}: no 'direct lattice vectors', so no cell to compare")
        return {"lattice_A": lattice.tolist(), "printed_stress_kB": read_outcar_stress(source, first=True).tolist(),
                "from": str(source)}
    from pymatgen.core import Structure

    return {"lattice_A": Structure.from_file(source).lattice.matrix.tolist(), "printed_stress_kB": None,
            "from": str(source)}


def elastic_cell_mismatch(tensor_cell: dict | None, host_cell: dict, stress_sign: int | None = None) -> dict:
    """How far the cell elastic constants were measured on is from the
    defects' host supercell. Each cell is ``{"lattice_A": rows, or None,
    "printed_stress_kB": VASP's 3x3, or None}`` (``read_elastic_cell``, or
    the ``cell`` that ``elastic_tensor_from_strains`` records).

    The relaxation volume is S P with the compliance S of the crystal the
    dipole P was measured in, so constants from a cell at another volume
    are another crystal's. The record has both cells, the integer M with
    host = M @ tensor's cell, the strain that takes the tensor's cell
    (tiled by M) onto the host, its largest principal value, the volume
    change, and the two pressures (-``stress_sign`` x the printed mean,
    ``VASP_STRESS_SIGN`` by default) with their difference. ``mismatch``
    is whether the largest strain exceeds ``ELASTIC_CELL_STRAIN_WARN``;
    None when the cells cannot be related (no lattice, or the host is not
    an integer supercell of the tensor's cell in the same orientation),
    which ``note`` says. How far the constants are off is not estimated."""
    from pymatgen.core import Lattice

    sign = VASP_STRESS_SIGN if stress_sign is None else int(stress_sign)

    def describe(cell: dict) -> dict:
        out = {"lengths_A": None, "angles_deg": None, "volume_A3": None, "pressure_GPa": None}
        if cell.get("lattice_A") is not None:
            lattice = Lattice(np.asarray(cell["lattice_A"], dtype=float))
            out.update(lengths_A=list(lattice.abc), angles_deg=list(lattice.angles), volume_A3=float(lattice.volume))
        if cell.get("printed_stress_kB") is not None:
            out["pressure_GPa"] = float(-sign * np.trace(np.asarray(cell["printed_stress_kB"], dtype=float)) / 30.0)
        if cell.get("from"):
            out["from"] = cell["from"]
        return out

    record = {"compared": False, "mismatch": None, "host_cell": describe(host_cell), "supercell_matrix": None,
              "strain_tensor_cell_to_host": None, "largest_strain": None, "volume_change": None,
              "pressure_difference_GPa": None, "warn_above_strain": ELASTIC_CELL_STRAIN_WARN}
    if not tensor_cell or (tensor_cell.get("lattice_A") is None and tensor_cell.get("printed_stress_kB") is None):
        record["note"] = ("no cell came with the elastic constants, so they were not compared with the host "
                          "supercell's (give the run they came from: elastic_cell=, CLI --elastic-cell)")
        return record
    record["tensor_cell"] = describe(tensor_cell)
    pressures = (record["tensor_cell"]["pressure_GPa"], record["host_cell"]["pressure_GPa"])
    apart = ""
    if None not in pressures:
        record["pressure_difference_GPa"] = pressures[1] - pressures[0]
        apart = f", pressure {record['pressure_difference_GPa']:+.1f} GPa"
    if tensor_cell.get("lattice_A") is None or host_cell.get("lattice_A") is None:
        missing = "elastic constants' cell" if tensor_cell.get("lattice_A") is None else "host supercell's OUTCAR"
        record["note"] = f"the {missing} gives no lattice, so the cells were not compared" + (
            f" (host against the constants' cell: {apart[2:]})" if apart else "")
        return record
    tensor = np.asarray(tensor_cell["lattice_A"], dtype=float)
    host = np.asarray(host_cell["lattice_A"], dtype=float)
    matrix = host @ np.linalg.inv(tensor)
    rounded = np.rint(matrix)
    if np.abs(matrix - rounded).max() > _ELASTIC_CELL_MATRIX_TOL or np.linalg.det(rounded) < 0.5:
        record["note"] = (
            "the host supercell is not an integer supercell of the elastic constants' cell in the same orientation "
            f"(host = M @ cell gives M = {np.round(matrix, 3).tolist()}), so no strain between them was computed: "
            "their lengths, angles and pressures are recorded as they are")
        return record
    tiled = rounded @ tensor
    deformation = np.linalg.solve(tiled, host).T  # host vectors = deformation @ tiled vectors
    strain = 0.5 * (deformation + deformation.T) - np.eye(3)
    largest = float(np.abs(np.linalg.eigvalsh(strain)).max())
    volume_change = float(abs(np.linalg.det(host)) / abs(np.linalg.det(tiled)) - 1.0)
    record.update(compared=True, mismatch=bool(largest > ELASTIC_CELL_STRAIN_WARN),
                  supercell_matrix=rounded.astype(int).tolist(), strain_tensor_cell_to_host=strain.tolist(),
                  largest_strain=largest, volume_change=volume_change)
    record["note"] = (f"strained by up to {100 * largest:.1f}% from the defects' host supercell (host volume "
                      f"{100 * volume_change:+.1f}%{apart})")
    return record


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


def orientation_average(tensor: np.ndarray, bulk, symprec: float = 0.1) -> tuple[np.ndarray, dict]:
    """A rank-2 tensor (a defect's relaxation volume or elastic dipole)
    averaged over the host's point-group rotations, (1/|G|) sum R T R^T: a
    sample holds the defect in every orientation its site allows, equally
    if nothing poles it. The trace is kept; in an orthorhombic host the
    shear parts vanish. Returns the average and the point group used."""
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    analyzer = SpacegroupAnalyzer(bulk, symprec=symprec)
    rotations = [op.rotation_matrix for op in analyzer.get_point_group_operations(cartesian=True)]
    tensor = np.asarray(tensor, dtype=float)
    average = sum(r @ tensor @ r.T for r in rotations) / len(rotations)
    return average, {"point_group": analyzer.get_point_group_symbol(), "operations": len(rotations),
                     "symprec": symprec}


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


# ---------------------------------------------------------------------------
# The sample's pattern (part 2)
# ---------------------------------------------------------------------------


def _crystal_system(structure) -> str:
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    return SpacegroupAnalyzer(structure, symprec=1e-3).get_crystal_system()


def _looks_cubic(elastic: np.ndarray) -> bool:
    c = np.asarray(elastic, dtype=float)
    scale = max(np.abs(c).max(), 1e-12)
    pattern = cubic_elastic_constants(c[0, 0], c[0, 1], c[3, 3])
    return bool(np.abs(c - pattern).max() <= 1e-6 * scale)


def _strained(structure, strain: np.ndarray):
    """``structure`` with its lattice vectors a -> a (I + strain), the
    same fractional coordinates."""
    from pymatgen.core import Lattice, Structure

    matrix = np.asarray(structure.lattice.matrix) @ (np.eye(3) + np.asarray(strain, dtype=float))
    return Structure(Lattice(matrix), [site.species for site in structure], structure.frac_coords)


def sample_pattern(
    bulk,
    contributions: list[dict],
    *,
    wavelength="CuKa",
    two_theta_range=(0.0, 90.0),
    probe: str = "xray",
    debye_waller: dict | None = None,
    resolution_deg: float | None = None,
    strongest: int = 5,
    metadata: dict | None = None,
    average_orientations: bool = True,
) -> tuple[Spectrum, Spectrum, dict]:
    """The pattern of the bulk with dilute defects, to first order in N
    (module docstring, part 2), the bulk's own, and the record.

    ``contributions``: one per defect and charge state, ``{"label",
    "concentration_cm3"`` (N f), ``"excess"`` (``structure_factor_excess``
    at this function's bulk reflections, or None), ``"relaxation_volume"``
    (DeltaV in A^3, or None)``}``. The lattice takes the mean strain
    sum N DeltaV; the amplitudes, per bulk cell, F_bulk + N V_bulk DeltaF.
    The shifts of the ``strongest`` reflections go against
    ``resolution_deg``, which the user gives; none is built in. With
    ``average_orientations`` (the default) each relaxation volume is
    averaged over the host's point group first (``orientation_average``):
    one supercell holds the defect in one orientation, a sample in all of
    them. The excess amplitudes are not averaged: they are the supercell's
    orientation's."""
    lam = wavelength_of(wavelength)
    hkl, g = reflections(bulk.lattice, lam, two_theta_range)
    averaging = None
    terms = []
    for c in contributions:
        if c.get("relaxation_volume") is None:
            continue
        volume = np.asarray(c["relaxation_volume"], dtype=float)
        if average_orientations:
            volume, averaging = orientation_average(volume, bulk)
        terms.append((c["concentration_cm3"], volume))
    strain = mean_strain(terms)
    strained = _strained(bulk, strain)
    amplitude = structure_factors(strained, hkl, probe=probe, debye_waller=debye_waller)
    for c in contributions:
        if c.get("excess") is not None:
            excess = np.asarray(c["excess"])
            if excess.shape != amplitude.shape:
                raise ValueError(f"{c['label']}: the excess is not at this pattern's {len(hkl)} reflections")
            amplitude = amplitude + c["concentration_cm3"] * 1e-24 * bulk.volume * excess
    reciprocal = np.asarray(strained.lattice.reciprocal_lattice_crystallographic.matrix, dtype=float)
    g_strained = np.linalg.norm(hkl @ reciprocal, axis=1)
    inside = lam * g_strained / 2.0 < 1.0
    theta = np.arcsin(lam * g_strained[inside] / 2.0)
    intensity = (amplitude[inside] * amplitude[inside].conjugate()).real * lorentz_factor(theta, probe)
    x, y, families, spacings = _merge(np.degrees(2 * theta), intensity, hkl[inside], 1.0 / g_strained[inside],
                                      bulk.lattice.is_hexagonal())
    reference = powder_pattern(bulk, wavelength=lam, two_theta_range=two_theta_range, probe=probe,
                               debye_waller=debye_waller)

    order = np.argsort(reference.intensities)[::-1][:strongest]
    rows = []
    for k in order:
        family = reference.metadata["hkls"][k][0]["hkl"]
        index = family if len(family) == 3 else (family[0], family[1], family[3])
        two_theta, shift = peak_shifts(bulk.lattice, [index], strain, lam)
        near = int(np.argmin(np.abs(x - reference.positions[k])))
        rows.append({
            "hkl": list(index), "two_theta_deg": float(two_theta[0]), "shift_deg": float(shift[0]),
            "relative_intensity_change": float(y[near] / reference.intensities[k] - 1.0),
            "visible": None if resolution_deg is None else bool(abs(shift[0]) >= resolution_deg),
        })
    cubic = _crystal_system(bulk) == "cubic"
    record = {
        "mean_strain": strain.tolist(),
        "orientation_average": averaging if average_orientations else "off: each defect in its supercell's orientation",
        "excess_amplitudes": "of the supercell's orientation, not averaged over the host's point group",
        "delta_a_over_a": float(np.trace(strain) / 3.0) if cubic else None,
        "strongest_reflections": rows,
        "resolution_deg": resolution_deg,
        "resolution_note": None if resolution_deg is not None else
        "no resolution given: nothing is called visible or not",
        "contributions": [{k: v for k, v in c.items() if k not in ("excess",)} for c in contributions],
        "not_included": "diffuse (Huang) scattering; anomalous dispersion; terms beyond first order in N",
    }
    md = {**reference.metadata, "quantity": "sample_powder_pattern", "sample": record,
          "bulk_pattern": {"positions": reference.positions.tolist(), "intensities": reference.intensities.tolist(),
                           "labels": reference.labels}, **(metadata or {})}
    labels = [" ".join(f"({' '.join(str(i) for i in fam['hkl'])})" for fam in group) for group in families]
    sample = Spectrum(positions=x, intensities=y, kind="xrd", units="deg", is_stick=True, labels=labels, metadata=md)
    return sample, reference, record


#: The keys ``spec xrd sample`` adds to the shared ``--defects`` file: a
#: fixed-cell relaxation per charge state (its CONTCAR and OUTCAR).
XRD_DEFECT_KEYS = {"dirs", "configurations"}


def _relaxed_structure(directory: Path):
    from pymatgen.core import Structure

    for name in ("CONTCAR", "POSCAR"):
        if (directory / name).exists() and (directory / name).stat().st_size > 0:
            return Structure.from_file(directory / name)
    raise FileNotFoundError(f"no CONTCAR or POSCAR in {directory}")


def sample_from_defects_file(
    bulk,
    bulk_supercell_dir,
    file,
    *,
    elastic_gpa: np.ndarray | None,
    stress_sign: int | None = None,
    allow_charged: bool = False,
    temperature: float = 300.0,
    max_dropped: float | None = None,
    allow_unconverged: bool = False,
    elastic_cell: dict | None = None,
    **pattern,
) -> tuple[Spectrum, Spectrum, dict]:
    """``sample_pattern`` for the defects in a ``--defects`` file (the loader
    ``spec sample`` and ``spec tas`` share): for each defect and charge
    state, its fixed-cell relaxation (``dirs: {q: DIR}`` or ``dirs: {xrd:
    {q: DIR}}``) gives the excess amplitude (CONTCAR) and the elastic
    dipole (OUTCAR, against ``bulk_supercell_dir``'s OUTCAR); concentrations
    and fractions as ``sample.dark_states``. Without ``elastic_gpa`` the
    lattice is left unstrained, and the record says so.
    ``allow_unconverged`` reads relaxations whose last SCF stopped at
    NELM anyway (``elastic_dipole``); each dipole's record notes it.

    ``elastic_cell``: the cell ``elastic_gpa`` was measured on
    (``read_elastic_cell``, or the ``cell`` of ``elastic_tensor_from_strains``'s
    record). It is compared with the host supercell's own, from
    ``bulk_supercell_dir``'s OUTCAR, and the record's
    ``elastic_tensor_cell`` has the result (``elastic_cell_mismatch``);
    more than ``ELASTIC_CELL_STRAIN_WARN`` of strain between them warns.
    Without it the record says that nothing was compared."""
    from .sample import dark_states, technique_dirs

    if elastic_gpa is not None and _crystal_system(bulk) != "cubic" and _looks_cubic(elastic_gpa):
        warnings.warn(f"The host is {_crystal_system(bulk)}, and its elastic constants have cubic symmetry: an "
                      "isotropic approximation, not the host's. Give its full elastic tensor (an IBRION = 6, "
                      "ISIF = 3 OUTCAR) for the anisotropic strain.", stacklevel=2)
    bulk_supercell_dir = Path(bulk_supercell_dir)
    lam = wavelength_of(pattern.get("wavelength", "CuKa"))
    two_theta_range = pattern.get("two_theta_range", (0.0, 90.0))
    hkl, _ = reflections(bulk.lattice, lam, two_theta_range)
    states = dark_states(file, "xrd", temperature=temperature, max_dropped=max_dropped, bulk_dir=bulk_supercell_dir)
    contributions, details = [], {}
    for name, state in states.items():
        for charge, directory in technique_dirs(file, name, "xrd").items():
            fraction = state.fractions().get(charge, 0.0)
            if fraction == 0.0:
                continue
            excess, record = structure_factor_excess(_relaxed_structure(directory), bulk, hkl,
                                                     probe=pattern.get("probe", "xray"),
                                                     debye_waller=pattern.get("debye_waller"),
                                                     wavelength=lam, two_theta_range=two_theta_range)
            volume = None
            if elastic_gpa is not None:
                dipole, dipole_record = elastic_dipole(directory / "OUTCAR", bulk_supercell_dir / "OUTCAR",
                                                       stress_sign=stress_sign, charge=charge,
                                                       allow_charged=allow_charged,
                                                       allow_unconverged=allow_unconverged)
                volume = relaxation_volume_tensor(dipole, elastic_gpa)
                record.update(elastic_dipole_eV=dipole.tolist(), dipole=dipole_record,
                              relaxation_volume_A3=float(np.trace(volume)))
            label = f"{name}, q = {charge:+d}" if charge else f"{name}, q = 0"
            contributions.append({"label": label, "concentration_cm3": state.concentration_cm3 * fraction,
                                  "excess": excess, "relaxation_volume": volume,
                                  "relaxation_volume_A3": None if volume is None else float(np.trace(volume))})
            details[label] = record
    sample, reference, record = sample_pattern(bulk, contributions, metadata={"defects_file": str(file.path)},
                                               **pattern)
    record["per_charge_state"] = details
    record["lattice_strain_from"] = "elastic dipoles" if elastic_gpa is not None else \
        "nothing: no elastic constants given, so the lattice is left unstrained"
    if elastic_gpa is not None:
        host_outcar = bulk_supercell_dir / "OUTCAR"
        host_lattice = read_outcar_lattice(host_outcar)
        compared = elastic_cell_mismatch(
            elastic_cell,
            {"lattice_A": None if host_lattice is None else host_lattice.tolist(),
             "printed_stress_kB": read_outcar_stress(host_outcar).tolist(), "from": str(host_outcar)},
            stress_sign=stress_sign,
        )
        if compared["mismatch"]:
            warnings.warn(
                f"The elastic constants were measured on a cell {compared['note']}. They are that cell's, not the "
                "host's: the relaxation volumes and the lattice shifts carry the difference, which is not "
                "estimated here. Measuring the tensor on the host cell (xrd.elastic_tensor_from_strains) removes it.",
                stacklevel=2,
            )
        record["elastic_tensor_cell"] = compared
    sample.metadata["sample"] = record
    return sample, reference, record
