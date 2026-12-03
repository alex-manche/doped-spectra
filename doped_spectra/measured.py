"""Measured spectra: read with their units, source and checksum, and
compared with computed ones by stated rules, so that disagreement shows.

0. The sidecar
--------------
A measured spectrum is a CSV and a YAML sidecar that names it::

    file: fe_k_xanes.csv
    technique: xas                  # a core.SpectrumKind value
    x: {column: energy, units: eV}
    y: {column: mu, units: arb, quantity: normalised absorption}
    source:
      reference: A. Author et al., J. Mater. Chem. A 12, 345 (2024)
      doi: 10.1039/d4ta00000a       # null for unpublished data
      figure: Fig. 3b               # null if not read from a figure
      digitised: true
    conditions: {temperature_K: 300, mode: fluorescence}
    reference_file: fe_k_xanes_undoped.csv   # optional: the undoped sample

Every key but ``reference_file`` is required (``conditions`` may be
``{}``), and an unknown key is refused rather than ignored. Digitised data
name their figure. Paths are relative to the sidecar. A column is a header
name, or a 0-based index for a file without a header (a digitiser's
export). Lines starting with ``#`` are skipped. Rows are sorted by x. A
repeated x, or an empty, non-numeric or non-finite cell, is refused with
its line, not averaged or dropped. The file's SHA-256 is recorded, so a
comparison says which bytes it used.

1. Units
--------
x and y each need a unit this module knows; a missing or unknown one is
refused, and so is an x unit that does not fit the technique (an XAS in
ppm). x is converted only by exact factors:

- within a dimension (meV, eV, keV; A, nm, um);
- between energy and wavenumber, by hc/e, exact in SI since 2019;
- on a photon axis only (IR, UV-Vis, PL, TAS), between wavelength and
  energy or wavenumber: E = hc/(e lambda). Elsewhere a length is a
  distance (EXAFS R), or needs the laser line (a Raman shift), and is
  refused.

A conversion needs ``y.per_x`` stated: ``true`` when y is a density per
unit x (a PL spectrum per nm), which takes the exact Jacobian
|dx_file/dx|, so the area is kept; ``false`` when y is a value at each x
(absorbance, absorption coefficient), which is kept. Without it the
conversion is refused: a band read per nm and drawn per eV without the
Jacobian moves and changes shape. y itself is never converted.

2. Alignment and normalisation: stated rules, nothing fitted
------------------------------------------------------------
``agreement`` moves the computed spectrum onto the measured axis by one
rule, and scales each side by one rule. No shift, scale or broadening is
optimised against the data: a fitted shift would make a wrong spectrum
agree. Alignment rules:

- ``none``;
- ``shift``: a constant the user gives;
- ``edge_half_step``: the computed and measured edges meet where each
  crosses half its own edge step. The edge is the steepest rise; the
  step is the mean over a post-edge window minus the mean over a
  pre-edge window, both given as offsets from the edge (``EdgeWindows``).
  The crossing is the upward one nearest the steepest rise, interpolated
  linearly;
- ``reference_peak``: the highest point in a stated window meets its
  partner (a host line). A highest point at the window's edge is not a
  peak, and is refused.

Normalisation rules:

- ``none``;
- ``max``, ``area``: each side by its own largest magnitude, or area,
  over the compared range;
- ``edge_step``: each side less its pre-edge mean, over its edge step;
- ``host_peak``: each side over the height of its host's peak in a stated
  window (the measured axis), which keeps the ratio of the defect's
  feature to the bulk's.

Each side is scaled once, at the stated alignment, and the same scale is
used at zero shift. A computed stick spectrum is refused: broaden it with
a stated width first.

3. Agreement: numbers, not grades
---------------------------------
On the measured points the computed spectrum covers, ``agreement``
records the Pearson r, the RMS difference and the largest difference
(and where it is), both over the measured range (max - min), and peaks
matched one to one within a tolerance, with their heights:
``scipy.signal.find_peaks`` on each side at a stated prominence (a
fraction of that side's own range), each measured peak taken by the
nearest computed one of the same sign, closest pairs first. Unmatched
peaks are listed on both sides, and the fraction of the measured points
the computed spectrum covers is recorded, so a comparison over a sliver
of the data shows as one. An RMS over a wide range dilutes a
disagreement in one place (a defect line three times too strong), so the
largest difference and the heights are kept beside it. Every metric is
also given at zero shift.

``mode="difference"`` compares the measured doped-minus-undoped
spectrum with the computed defect signal (sample minus bulk). Alignment
then comes from the bulk and the undoped spectrum, and normalisation from
the host: ``host_peak`` or ``edge_step`` of the bulk and undoped spectra,
or ``none``. ``max`` and ``area`` are refused there: scaling a
difference by itself erases its size, which is what it says about the
defects.

``compare_parameters`` sets computed parameters beside a published fit
table (a Mössbauer quadrupole splitting per site), paired by name only.

Nothing here passes or fails. A checker reads the numbers.

4. The computed axis, the residual and the caption
--------------------------------------------------
An XPS dopant line (``sample.dopant_line_average``) is on an axis of
shifts Delta E from a reference compound. With the reference's measured
binding energy E recorded (``spec sample --reference-be E``),
``agreement`` compares it on absolute binding energy, E + Delta E
(``absolute_axis``): the axis a measured spectrum is on, so that zero
shift means no alignment at all. Without E it stays on Delta E, and a
comparison with no alignment rule is refused: a shift is not a binding
energy.

``broaden`` turns a computed stick spectrum (a per-state parse) into a
curve by a stated width and line shape, on a grid that reaches both the
sticks and the measured range; nothing is chosen for the user.

``residual`` is measured - computed on the measured points a comparison
used, at its stated alignment or at zero shift, interpolated as the
metrics were. ``caption`` says in words where the measured data come
from and which rules were applied.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import get_args

import numpy as np
from scipy import constants
from scipy.integrate import trapezoid
from scipy.signal import find_peaks

from .core import Spectrum, SpectrumKind

__all__ = [
    "ALIGNMENTS", "Agreement", "EdgeWindows", "MeasuredDataError", "Metrics", "NORMALISATIONS", "X_UNITS",
    "Y_UNITS", "absolute_axis", "agreement", "broaden", "canonical_x_units", "caption", "compare_parameters",
    "convert_x", "edge", "read_measured", "reference_peak", "residual",
]


class MeasuredDataError(ValueError):
    """A measured spectrum, its sidecar, or a comparison, that cannot be read or made as stated."""


#: h c / e in eV m, exact: h, c and e are defined constants in SI since 2019.
HC_EV_M = constants.h * constants.c / constants.e

#: x unit -> (dimension, size in the dimension's base unit). Exact factors only.
X_UNITS = {
    "eV": ("energy", 1.0), "meV": ("energy", 1e-3), "keV": ("energy", 1e3),
    "cm-1": ("wavenumber", 1.0),
    "nm": ("length", 1.0), "A": ("length", 0.1), "um": ("length", 1e3),
    "A^-1": ("inverse_length", 1.0), "nm^-1": ("inverse_length", 0.1),
    "ppm": ("chemical_shift", 1.0),
    "mm/s": ("velocity", 1.0),
    "deg": ("angle", 1.0),
    "Hz": ("frequency", 1.0), "kHz": ("frequency", 1e3), "MHz": ("frequency", 1e6),
    "1": ("dimensionless", 1.0),
}
_X_ALIASES = {
    "cm^-1": "cm-1", "1/cm": "cm-1", "cm⁻¹": "cm-1", "Å": "A", "angstrom": "A", "µm": "um", "μm": "um",
    "Å^-1": "A^-1", "1/A": "A^-1", "Å⁻¹": "A^-1", "1/nm": "nm^-1", "mm s-1": "mm/s", "degrees": "deg",
    "°": "deg", "dimensionless": "1",
}

#: y units: recorded, never converted.
Y_UNITS = {"arb", "counts", "counts/s", "1", "%", "cm-1", "cm^2"}
_Y_ALIASES = {"a.u.": "arb", "arb. units": "arb", "arbitrary": "arb", "cps": "counts/s",
              "dimensionless": "1", "cm^-1": "cm-1", "1/cm": "cm-1", "cm2": "cm^2"}

#: The x dimensions each kind is measured in.
_KIND_DIMENSIONS = {
    "ir": {"wavenumber", "energy", "length"},
    "raman": {"wavenumber", "energy"},
    "nmr": {"chemical_shift"},
    "xas": {"energy"},
    "xps": {"energy"},
    "optical": {"energy", "wavenumber", "length"},
    "photoemission": {"energy"},
    "pl": {"energy", "wavenumber", "length"},
    "exafs": {"inverse_length", "length"},
    "tas": {"energy", "wavenumber", "length"},
    "xrd": {"angle", "inverse_length"},
    "huang_rhys": {"energy", "wavenumber"},  # a phonon energy, not a photon's
    "mossbauer": {"velocity"},
    "efg": {"frequency", "dimensionless"},  # |C_Q| or eta
}
_PHOTON_KINDS = {"ir", "optical", "pl", "tas"}
assert set(_KIND_DIMENSIONS) == set(get_args(SpectrumKind)), "every SpectrumKind needs its x dimensions here"

_TOP_KEYS = {"file", "technique", "x", "y", "source", "conditions"}
_OPTIONAL_TOP_KEYS = {"reference_file"}
_SOURCE_KEYS = {"reference", "doi", "figure", "digitised"}


def _x_unit(units, *, where: str = "x") -> str:
    """The canonical spelling of an x unit; a missing or unknown one is refused."""
    if not isinstance(units, str) or not units.strip():
        raise MeasuredDataError(f"{where}: no units given; give one of {sorted(X_UNITS)}")
    name = _X_ALIASES.get(units.strip(), units.strip())
    if name not in X_UNITS:
        raise MeasuredDataError(f"{where}: unknown units {units!r}; give one of {sorted(X_UNITS)}")
    return name


def canonical_x_units(units: str) -> str:
    """The spelling of an x unit this module uses (``"cm^-1"`` -> ``"cm-1"``); an unknown one is refused."""
    return _x_unit(units, where="units")


def _y_unit(units, *, where: str = "y") -> str:
    if not isinstance(units, str) or not units.strip():
        raise MeasuredDataError(f"{where}: no units given; give one of {sorted(Y_UNITS)}")
    name = _Y_ALIASES.get(units.strip(), units.strip())
    if name not in Y_UNITS:
        raise MeasuredDataError(f"{where}: unknown units {units!r}; give one of {sorted(Y_UNITS)}")
    return name


def _to_energy_ev(dimension: str, value: np.ndarray) -> np.ndarray:
    """A photon's energy (eV) from its energy, wavenumber or wavelength, each in its base unit."""
    if dimension == "energy":
        return value
    if dimension == "wavenumber":
        return value * HC_EV_M * 1e2
    return HC_EV_M * 1e9 / value  # wavelength in nm


def _from_energy_ev(dimension: str, energy: np.ndarray) -> np.ndarray:
    if dimension == "energy":
        return energy
    if dimension == "wavenumber":
        return energy / (HC_EV_M * 1e2)
    return HC_EV_M * 1e9 / energy


def _conversion(source: str, target: str, kind: str | None) -> str:
    """How ``source`` x units become ``target``: none, linear or reciprocal; refused without an exact factor."""
    if source == target:
        return "none"
    (dim_s, _), (dim_t, _) = X_UNITS[source], X_UNITS[target]
    if dim_s == dim_t:
        return "linear"
    spectral = {"energy", "wavenumber"}
    if {dim_s, dim_t} <= spectral:
        return "linear"
    if {dim_s, dim_t} <= spectral | {"length"} and kind in _PHOTON_KINDS:
        return "reciprocal"
    raise MeasuredDataError(
        f"no exact conversion from {source} to {target}{f' for {kind!r}' if kind else ''}: only within a "
        "dimension, between energy and wavenumber, and between wavelength and photon energy on a photon axis "
        f"({', '.join(sorted(_PHOTON_KINDS))})"
    )


def convert_x(x, source: str, target: str, *, kind: str | None) -> tuple[np.ndarray, np.ndarray, str]:
    """``x`` in ``source`` units as ``target`` units, with |dx_source/dx_target| at each point (the
    Jacobian a density per unit x takes) and the conversion's type (``"none"``, ``"linear"`` or
    ``"reciprocal"``). Exact factors only (module docstring, part 1)."""
    source, target = _x_unit(source, where="source"), _x_unit(target, where="target")
    how = _conversion(source, target, kind)
    x = np.asarray(x, dtype=float)
    (dim_s, scale_s), (dim_t, scale_t) = X_UNITS[source], X_UNITS[target]
    if how == "none":
        return x.copy(), np.ones_like(x), how
    if how == "linear":
        factor = (scale_s / scale_t if dim_s == dim_t
                  else float(_from_energy_ev(dim_t, _to_energy_ev(dim_s, scale_s))) / scale_t)
        return x * factor, np.full_like(x, 1.0 / abs(factor)), how
    if np.any(x <= 0):
        raise MeasuredDataError(f"{source} converts to {target} as 1/x, so every x must be positive")
    converted = _from_energy_ev(dim_t, _to_energy_ev(dim_s, x * scale_s)) / scale_t
    return converted, x / converted, how


def _checked_keys(block, required: set[str], optional: set[str], where: str) -> dict:
    if not isinstance(block, dict):
        raise MeasuredDataError(f"{where}: expected a mapping, got {type(block).__name__}")
    missing = sorted(required - set(block))
    if missing:
        raise MeasuredDataError(f"{where}: missing key(s) {missing}")
    unknown = sorted(set(block) - required - optional)
    if unknown:
        raise MeasuredDataError(f"{where}: unknown key(s) {unknown}; expected {sorted(required | optional)}")
    return block


def _column_spec(spec, where: str):
    if isinstance(spec, bool) or not isinstance(spec, (str, int)) or (isinstance(spec, str) and not spec.strip()):
        raise MeasuredDataError(f"{where}: a column is a header name or a 0-based index, got {spec!r}")
    if isinstance(spec, int) and spec < 0:
        raise MeasuredDataError(f"{where}: a column index starts at 0, got {spec}")
    return spec


def _is_number(cell: str) -> bool:
    try:
        float(cell)
    except ValueError:
        return False
    return True


def _read_columns(path: Path, x_spec, y_spec) -> tuple[np.ndarray, np.ndarray]:
    """The two columns of ``path``, sorted by x; bad cells and repeated x refused with their line."""
    if not path.is_file():
        raise MeasuredDataError(f"{path}: no such file")
    lines = [(number, line) for number, line in enumerate(path.read_text().splitlines(), 1)
             if line.strip() and not line.lstrip().startswith("#")]
    rows = [(number, [cell.strip() for cell in cells])
            for (number, _), cells in zip(lines, csv.reader(line for _, line in lines))]
    if not rows:
        raise MeasuredDataError(f"{path}: no rows")
    header, numbers = None, [_is_number(cell) for cell in rows[0][1]]
    if not any(numbers):
        header, rows = rows[0][1], rows[1:]
    elif not all(numbers):
        raise MeasuredDataError(f"{path}, line {rows[0][0]}: the first row mixes numbers and text, so it is "
                                "neither a header nor data")
    indices = []
    for spec in (x_spec, y_spec):
        if isinstance(spec, str):
            if header is None:
                raise MeasuredDataError(f"{path}: column {spec!r} named, but the file has no header; "
                                        "give a 0-based index")
            if spec not in header:
                raise MeasuredDataError(f"{path}: no column {spec!r}; the header has {header}")
            indices.append(header.index(spec))
        else:
            indices.append(spec)
    values = []
    for number, cells in rows:
        row = []
        for index in indices:
            if index >= len(cells):
                raise MeasuredDataError(f"{path}, line {number}: no column {index} (the row has {len(cells)})")
            cell = cells[index]
            if not cell:
                raise MeasuredDataError(f"{path}, line {number}: column {index} is empty")
            if not _is_number(cell):
                raise MeasuredDataError(f"{path}, line {number}: {cell!r} is not a number")
            if not np.isfinite(float(cell)):
                raise MeasuredDataError(f"{path}, line {number}: {cell!r} is not finite")
            row.append(float(cell))
        values.append(row)
    if len(values) < 2:
        raise MeasuredDataError(f"{path}: {len(values)} data row(s); a spectrum needs at least two")
    data = np.array(values)
    data = data[np.argsort(data[:, 0], kind="stable")]
    repeated = np.unique(data[:-1, 0][np.diff(data[:, 0]) == 0])
    if repeated.size:
        raise MeasuredDataError(f"{path}: x repeated at {repeated.tolist()}; a measured x appears once "
                                "(nothing is averaged or dropped here)")
    return data[:, 0], data[:, 1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_measured(sidecar: str | Path, *, x_units: str | None = None, reference: bool = False) -> Spectrum:
    """The measured spectrum a YAML sidecar names (module docstring, part 0).

    ``x_units``: convert x to these, exactly (part 1); ``None`` keeps the
    file's. ``reference=True``: the sidecar's undoped ``reference_file``
    instead, read with the same columns, units and conversion.

    The metadata record the source, conditions, columns, units, the
    conversion, and each file's SHA-256 (``file_sha256``, and the
    reference's as ``reference_file_sha256`` when there is one)."""
    import yaml

    sidecar = Path(sidecar)
    data = yaml.safe_load(sidecar.read_text())
    where = str(sidecar)
    _checked_keys(data, _TOP_KEYS, _OPTIONAL_TOP_KEYS, where)
    kinds = get_args(SpectrumKind)
    technique = data["technique"]
    if technique not in kinds:
        raise MeasuredDataError(f"{where}: technique {technique!r} is not a spectrum kind; give one of {list(kinds)}")
    x_block = _checked_keys(data["x"], {"column", "units"}, set(), f"{where}: x")
    y_block = _checked_keys(data["y"], {"column", "units", "quantity"}, {"per_x"}, f"{where}: y")
    source = _checked_keys(data["source"], _SOURCE_KEYS, set(), f"{where}: source")
    if not isinstance(source["reference"], str) or not source["reference"].strip():
        raise MeasuredDataError(f"{where}: source.reference must name where the data come from")
    if not isinstance(source["digitised"], bool):
        raise MeasuredDataError(f"{where}: source.digitised must be true or false")
    if source["digitised"] and not source["figure"]:
        raise MeasuredDataError(f"{where}: digitised data must name their figure (source.figure)")
    conditions = data["conditions"]
    if not isinstance(conditions, dict):
        raise MeasuredDataError(f"{where}: conditions must be a mapping ({{}} if none are stated)")
    quantity = y_block["quantity"]
    if not isinstance(quantity, str) or not quantity.strip():
        raise MeasuredDataError(f"{where}: y.quantity must say what y is (e.g. absorbance)")
    per_x = y_block.get("per_x")
    if per_x is not None and not isinstance(per_x, bool):
        raise MeasuredDataError(f"{where}: y.per_x must be true or false")

    file_units = _x_unit(x_block["units"], where=f"{where}: x")
    y_units = _y_unit(y_block["units"], where=f"{where}: y")
    dimension = X_UNITS[file_units][0]
    if dimension not in _KIND_DIMENSIONS[technique]:
        raise MeasuredDataError(f"{where}: x in {file_units} ({dimension}) does not fit {technique!r}, which is "
                                f"measured in {sorted(_KIND_DIMENSIONS[technique])}")
    target = file_units if x_units is None else _x_unit(x_units, where="x_units")

    for key in ("file", "reference_file"):
        if data.get(key) is not None and not isinstance(data[key], str):
            raise MeasuredDataError(f"{where}: {key} must be a path, relative to the sidecar")
    paths = {"sample": sidecar.parent / data["file"]}
    if data.get("reference_file") is not None:
        paths["reference"] = sidecar.parent / data["reference_file"]
    role = "reference" if reference else "sample"
    if role not in paths:
        raise MeasuredDataError(f"{where}: no reference_file given, so there is no undoped spectrum to read")
    path = paths[role]
    x, y = _read_columns(path, _column_spec(x_block["column"], f"{where}: x.column"),
                         _column_spec(y_block["column"], f"{where}: y.column"))

    how = _conversion(file_units, target, technique)
    jacobian_applied = False
    if how != "none":
        if per_x is None:
            raise MeasuredDataError(
                f"{where}: converting x from {file_units} to {target} needs y.per_x: true if y is a density "
                "per unit x (it takes the Jacobian), false if it is a value at each x"
            )
        x, jacobian, how = convert_x(x, file_units, target, kind=technique)
        if per_x:
            y = y * jacobian
            jacobian_applied = True
        order = np.argsort(x)
        x, y = x[order], y[order]

    metadata = {
        "measured": True,
        "role": role,
        "sidecar": str(sidecar),
        "file": str(path),
        "file_sha256": _sha256(path),
        "technique": technique,
        "source": dict(source),
        "conditions": dict(conditions),
        "x_column": x_block["column"],
        "x_units_in_file": file_units,
        "x_conversion": how,
        "y_column": y_block["column"],
        "intensity_units": y_units,
        "quantity": quantity,
        "y_per_x": per_x,
        "y_jacobian_applied": jacobian_applied,
    }
    if "reference" in paths:
        metadata["reference_file"] = str(paths["reference"])
        metadata["reference_file_sha256"] = _sha256(paths["reference"])
    return Spectrum(positions=x, intensities=y, kind=technique, units=target, is_stick=False, metadata=metadata)


# ---------------------------------------------------------------------------
# Alignment and normalisation by stated rules (part 2)
# ---------------------------------------------------------------------------

ALIGNMENTS = ("none", "shift", "edge_half_step", "reference_peak")
NORMALISATIONS = ("none", "max", "area", "edge_step", "host_peak")


@dataclass(frozen=True)
class EdgeWindows:
    """Pre- and post-edge windows, each (start, end) as offsets in x units
    from the edge (the steepest rise): ``pre`` below it, ``post`` above."""

    pre: tuple[float, float]
    post: tuple[float, float]

    def __post_init__(self) -> None:
        pre, post = tuple(float(v) for v in self.pre), tuple(float(v) for v in self.post)
        if len(pre) != 2 or not pre[0] < pre[1] <= 0.0:
            raise MeasuredDataError(f"pre-edge window {self.pre}: needs start < end <= 0, below the edge")
        if len(post) != 2 or not 0.0 <= post[0] < post[1]:
            raise MeasuredDataError(f"post-edge window {self.post}: needs 0 <= start < end, above the edge")
        object.__setattr__(self, "pre", pre)
        object.__setattr__(self, "post", post)


def _xy(spectrum: Spectrum, what: str) -> tuple[np.ndarray, np.ndarray]:
    """Sorted, finite (x, y) of a continuous spectrum."""
    if spectrum.is_stick:
        raise MeasuredDataError(f"the {what} spectrum is a stick spectrum: broaden it with a stated width first "
                                "(nothing here chooses a broadening)")
    x, y = np.asarray(spectrum.positions, dtype=float), np.asarray(spectrum.intensities, dtype=float)
    if x.size < 2:
        raise MeasuredDataError(f"the {what} spectrum has {x.size} point(s); a curve needs at least two")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise MeasuredDataError(f"the {what} spectrum has non-finite values")
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    if np.any(np.diff(x) == 0):
        raise MeasuredDataError(f"the {what} spectrum repeats an x")
    return x, y


def _window(window, what: str) -> tuple[float, float]:
    try:
        lo, hi = (float(v) for v in window)
    except (TypeError, ValueError):
        raise MeasuredDataError(f"{what}: expected (start, end), got {window!r}") from None
    if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
        raise MeasuredDataError(f"{what}: needs finite start < end, got {window!r}")
    return lo, hi


def edge(spectrum: Spectrum, windows: EdgeWindows) -> dict:
    """The edge of ``spectrum`` (part 2): its steepest rise, the pre- and
    post-edge means over ``windows``, the step between them, and the
    upward half-step crossing nearest the steepest rise."""
    x, y = _xy(spectrum, spectrum.kind)
    at = float(x[int(np.argmax(np.gradient(y, x)))])
    means = {}
    for name, (start, end) in (("pre", windows.pre), ("post", windows.post)):
        inside = (x >= at + start) & (x <= at + end)
        if not inside.any():
            raise MeasuredDataError(
                f"no points in the {name}-edge window [{at + start:g}, {at + end:g}]: the steepest rise is at "
                f"{at:g} and the spectrum spans {x[0]:g} to {x[-1]:g}"
            )
        means[name] = float(np.mean(y[inside]))
    step = means["post"] - means["pre"]
    if step <= 0:
        raise MeasuredDataError(f"edge step {step:g}: the post-edge mean is not above the pre-edge mean")
    level = means["pre"] + step / 2
    up = np.flatnonzero((y[:-1] < level) & (y[1:] >= level))
    j = int(up[np.argmin(np.abs(x[up] - at))])  # the rise itself crosses, so `up` is never empty
    half = float(x[j] + (level - y[j]) * (x[j + 1] - x[j]) / (y[j + 1] - y[j]))
    return {"steepest_rise": at, "pre_mean": means["pre"], "post_mean": means["post"], "step": step,
            "half_step": half}


def reference_peak(spectrum: Spectrum, window) -> float:
    """x of the highest point of ``spectrum`` in ``window`` (part 2). A
    highest point at the window's edge is not a peak inside it, and is
    refused."""
    lo, hi = _window(window, "peak window")
    x, y = _xy(spectrum, spectrum.kind)
    inside = np.flatnonzero((x >= lo) & (x <= hi))
    if inside.size < 3:
        raise MeasuredDataError(f"{inside.size} point(s) in the peak window [{lo:g}, {hi:g}]; a peak needs three")
    k = int(inside[np.argmax(y[inside])])
    if k in (inside[0], inside[-1]):
        raise MeasuredDataError(f"the highest point in [{lo:g}, {hi:g}] is at its edge (x = {x[k]:g}): no peak "
                                "inside the window")
    return float(x[k])


# ---------------------------------------------------------------------------
# Agreement (part 3)
# ---------------------------------------------------------------------------


@dataclass
class Metrics:
    """One comparison at one shift of the computed spectrum (part 3).

    ``points`` measured points are compared, of ``measured_points`` in the
    requested range (``coverage`` is their ratio). ``nrms`` and
    ``max_deviation`` are the RMS and the largest |computed - measured| on
    those points, over the measured spectrum's range there (max - min);
    ``max_deviation_at`` is where the largest is. Peaks are ``{"x",
    "sign", "height"}``; a match is ``{"computed", "measured", "delta"}``
    (computed - measured), ``"sign"``, and each side's normalised height.
    A metric that cannot be computed is ``None``, and ``note`` says
    why."""

    shift: float
    compared_range: tuple[float, float] | None
    points: int
    measured_points: int
    coverage: float
    pearson_r: float | None
    nrms: float | None
    max_deviation: float | None
    max_deviation_at: float | None
    matched: list[dict]
    unmatched_computed: list[dict]
    unmatched_measured: list[dict]
    note: str | None = None


@dataclass
class Agreement:
    """What ``agreement`` compared and how, with the metrics at the stated
    alignment and at zero shift. ``curves`` holds the aligned, normalised
    curves (for an overlay; ``computed_x_unshifted`` is the computed axis
    at zero shift); ``as_dict`` leaves them out."""

    mode: str
    units: str
    alignment: dict
    normalisation: dict
    peaks: dict
    x_range: tuple[float, float] | None
    aligned: Metrics
    zero_shift: Metrics
    measured_source: dict
    #: How the computed axis was put on the measured one before any
    #: alignment (``absolute_axis``), or ``None`` if it was not moved.
    computed_axis: dict | None = None
    curves: dict = field(default_factory=dict, repr=False)

    def as_dict(self) -> dict:
        out = dataclasses.asdict(self)
        out.pop("curves")
        return out


def _compared_range(xc: np.ndarray, xm: np.ndarray, x_range) -> tuple[float, float] | None:
    lo, hi = max(xc[0], xm[0]), min(xc[-1], xm[-1])
    if x_range is not None:
        lo, hi = max(lo, x_range[0]), min(hi, x_range[1])
    return (float(lo), float(hi)) if lo < hi else None


def _peaks(x: np.ndarray, y: np.ndarray, prominence: float, troughs: bool) -> list[tuple[float, int, float]]:
    """(x, sign, height) of each peak, and of each trough if ``troughs``."""
    spread = float(y.max() - y.min()) if y.size else 0.0
    if y.size < 3 or spread == 0:
        return []
    found = [(float(x[i]), 1, float(y[i])) for i in find_peaks(y, prominence=prominence * spread)[0]]
    if troughs:
        found += [(float(x[i]), -1, float(y[i])) for i in find_peaks(-y, prominence=prominence * spread)[0]]
    return sorted(found)


def _match(computed: list, measured: list, tolerance: float) -> tuple[list[dict], list[dict], list[dict]]:
    """One-to-one: pairs of the same sign within ``tolerance``, closest first."""
    pairs = sorted((abs(c[0] - m[0]), i, j) for i, c in enumerate(computed) for j, m in enumerate(measured)
                   if c[1] == m[1] and abs(c[0] - m[0]) <= tolerance)
    used_c, used_m, matched = set(), set(), []
    for _, i, j in pairs:
        if i in used_c or j in used_m:
            continue
        used_c.add(i)
        used_m.add(j)
        matched.append({"computed": computed[i][0], "measured": measured[j][0],
                        "delta": computed[i][0] - measured[j][0], "sign": computed[i][1],
                        "computed_height": computed[i][2], "measured_height": measured[j][2]})
    matched.sort(key=lambda pair: pair["measured"])
    return (matched,
            [{"x": x, "sign": sign, "height": h} for i, (x, sign, h) in enumerate(computed) if i not in used_c],
            [{"x": x, "sign": sign, "height": h} for j, (x, sign, h) in enumerate(measured) if j not in used_m])


def _metrics(xc, yc, xm, ym, shift, x_range, tolerance, prominence, troughs) -> Metrics:
    total = int(xm.size if x_range is None else np.count_nonzero((xm >= x_range[0]) & (xm <= x_range[1])))
    window = _compared_range(xc + shift, xm, x_range)
    mask = np.zeros(xm.shape, dtype=bool) if window is None else (xm >= window[0]) & (xm <= window[1])
    n = int(np.count_nonzero(mask))
    empty = Metrics(shift=float(shift), compared_range=window, points=n, measured_points=total,
                    coverage=n / total if total else 0.0, pearson_r=None, nrms=None, max_deviation=None,
                    max_deviation_at=None, matched=[], unmatched_computed=[], unmatched_measured=[])
    if n < 3:
        empty.note = f"{n} measured point(s) overlap the computed spectrum at this shift; metrics need three"
        return empty
    m = ym[mask]
    c = np.interp(xm[mask], xc + shift, yc)
    notes = []
    if np.std(c) == 0 or np.std(m) == 0:
        r = None
        notes.append("one side is constant over the compared range, so r is undefined")
    else:
        r = float(np.corrcoef(c, m)[0, 1])
    spread = float(m.max() - m.min())
    deviation = np.abs(c - m)
    k = int(np.argmax(deviation))
    largest_at = float(xm[mask][k])
    if spread > 0:
        nrms = float(np.sqrt(np.mean(deviation**2)) / spread)
        largest = float(deviation[k] / spread)
    else:
        nrms = largest = None
        notes.append("the measured spectrum is constant over the compared range, so nRMS is undefined")
    inside = (xc + shift >= window[0]) & (xc + shift <= window[1])
    matched, unmatched_c, unmatched_m = _match(_peaks(xc[inside] + shift, yc[inside], prominence, troughs),
                                               _peaks(xm[mask], m, prominence, troughs), tolerance)
    return dataclasses.replace(empty, pearson_r=r, nrms=nrms, max_deviation=largest, max_deviation_at=largest_at,
                               matched=matched, unmatched_computed=unmatched_c, unmatched_measured=unmatched_m,
                               note="; ".join(notes) or None)


def _scale(rule: str, *, x, y, shift, window, edges, host, host_window) -> dict:
    """Offset and scale for one side (part 2), at the stated alignment."""
    if rule == "none":
        return {"offset": 0.0, "scale": 1.0}
    if rule in ("max", "area"):
        inside = (x + shift >= window[0]) & (x + shift <= window[1])
        value = float(np.max(np.abs(y[inside]))) if rule == "max" else float(trapezoid(y[inside], x[inside]))
        if not value > 0:
            raise MeasuredDataError(f"{rule} normalisation: the {rule} over the compared range is {value:g}")
        return {"offset": 0.0, "scale": value}
    if rule == "edge_step":
        return {"offset": edges["pre_mean"] if host is None else 0.0, "scale": edges["step"]}
    lo, hi = host_window
    peak = reference_peak(host, (lo - shift, hi - shift))
    hx, hy = _xy(host, host.kind)
    height = float(hy[np.searchsorted(hx, peak)])
    if not height > 0:
        raise MeasuredDataError(f"host_peak normalisation: the host peak at {peak + shift:g} has height {height:g}")
    return {"offset": 0.0, "scale": height, "host_peak_at": peak + shift}


def agreement(
    computed,
    measured: Spectrum,
    *,
    tolerance: float,
    alignment: str = "none",
    shift: float | None = None,
    edge_windows: EdgeWindows | Mapping | None = None,
    peak_window: tuple[float, float] | None = None,
    computed_peak_window: tuple[float, float] | None = None,
    normalisation: str = "max",
    host_window: tuple[float, float] | None = None,
    prominence: float = 0.05,
    troughs: bool | None = None,
    x_range: tuple[float, float] | None = None,
    mode: str = "direct",
    computed_bulk: Spectrum | None = None,
    measured_reference: Spectrum | None = None,
) -> Agreement:
    """How a computed spectrum agrees with a measured one, by stated rules
    (module docstring, parts 2 and 3). Nothing is fitted, and nothing is
    graded.

    ``computed``: a continuous ``Spectrum``, or a ``sample.SampleSpectrum``
    (its sample, and in ``mode="difference"`` its bulk). ``tolerance``: the
    largest |x_computed - x_measured| of a matched peak pair, in x units.
    ``alignment``, with ``shift`` (``"shift"``), ``edge_windows``
    (``"edge_half_step"``) or ``peak_window`` and, if the computed peak is
    elsewhere on its own axis, ``computed_peak_window``
    (``"reference_peak"``). ``normalisation``, with ``edge_windows``
    (``"edge_step"``) or ``host_window`` on the measured axis
    (``"host_peak"``). A parameter the rules do not use is refused, not
    ignored. ``prominence``: find_peaks' prominence as a fraction of each
    side's range. ``troughs``: also match minima (default: in difference
    mode only). ``x_range``: compare only there (measured axis).
    ``mode="difference"`` needs ``computed_bulk`` (or a SampleSpectrum) and
    ``measured_reference``, the undoped spectrum
    (``read_measured(..., reference=True)``)."""
    from .sample import SampleSpectrum

    if mode not in ("direct", "difference"):
        raise MeasuredDataError(f"mode {mode!r}: give 'direct' or 'difference'")
    if isinstance(computed, SampleSpectrum):
        if computed_bulk is not None:
            raise MeasuredDataError("a SampleSpectrum carries its own bulk: do not give computed_bulk as well")
        computed, computed_bulk = computed.sample, (computed.bulk if mode == "difference" else None)
    computed, axis = absolute_axis(computed)
    if computed_bulk is not None:
        computed_bulk, _ = absolute_axis(computed_bulk)
    if axis is not None and axis["to"] is None and alignment == "none":
        raise MeasuredDataError(
            f"the computed {axis['element']} {axis['level']} line is on an axis of shifts from "
            f"{axis['reference_formula']}, not of binding energies, and no measured binding energy of the reference "
            "is recorded: give it (spec sample --reference-be E) to compare on absolute binding energy, or state an "
            "alignment rule (shift, reference_peak)"
        )
    if alignment not in ALIGNMENTS:
        raise MeasuredDataError(f"alignment {alignment!r}: give one of {ALIGNMENTS}")
    if normalisation not in NORMALISATIONS:
        raise MeasuredDataError(f"normalisation {normalisation!r}: give one of {NORMALISATIONS}")
    given = {name for name, value in (("shift", shift), ("edge_windows", edge_windows), ("peak_window", peak_window),
                                      ("computed_peak_window", computed_peak_window),
                                      ("host_window", host_window)) if value is not None}
    needed = {"none": set(), "shift": {"shift"}, "edge_half_step": {"edge_windows"},
              "reference_peak": {"peak_window"}}[alignment]
    needed = needed | {"edge_step": {"edge_windows"}, "host_peak": {"host_window"}}.get(normalisation, set())
    optional = {"computed_peak_window"} if alignment == "reference_peak" else set()
    if needed - given:
        raise MeasuredDataError(f"alignment {alignment!r} with normalisation {normalisation!r} needs "
                                f"{sorted(needed - given)}")
    if given - needed - optional:
        raise MeasuredDataError(f"{sorted(given - needed - optional)} not used by alignment {alignment!r} with "
                                f"normalisation {normalisation!r}; refused rather than ignored")
    if mode == "difference":
        if normalisation in ("max", "area"):
            raise MeasuredDataError(
                f"normalisation {normalisation!r} in difference mode would scale each difference by itself and "
                "erase its size; use 'host_peak' or 'edge_step' (from the bulk and the undoped spectrum) or 'none'"
            )
        if computed_bulk is None or measured_reference is None:
            raise MeasuredDataError("difference mode needs computed_bulk (or a SampleSpectrum) and "
                                    "measured_reference, the undoped spectrum")
    elif computed_bulk is not None or measured_reference is not None:
        raise MeasuredDataError("computed_bulk and measured_reference are for mode='difference'")
    if not (np.isfinite(tolerance) and tolerance > 0):
        raise MeasuredDataError(f"tolerance {tolerance!r}: needs a positive width in x units")
    if not 0 < prominence <= 1:
        raise MeasuredDataError(f"prominence {prominence!r}: a fraction of each side's range, in (0, 1]")
    if x_range is not None:
        x_range = _window(x_range, "x_range")
    if isinstance(edge_windows, Mapping):
        edge_windows = EdgeWindows(**edge_windows)
    troughs = (mode == "difference") if troughs is None else bool(troughs)

    others = {"measured": measured, "computed bulk": computed_bulk, "undoped": measured_reference}
    for what, other in others.items():
        if other is None:
            continue
        if other.units != computed.units:
            raise MeasuredDataError(f"the computed spectrum is in {computed.units} and the {what} one in "
                                    f"{other.units}: read it with x_units={computed.units!r} (exact conversions "
                                    "only)")
        if other.kind != computed.kind:
            raise MeasuredDataError(f"the computed spectrum is {computed.kind!r} and the {what} one {other.kind!r}")

    xc, yc = _xy(computed, "computed")
    xm, ym = _xy(measured, "measured")
    host_c, host_m = (computed_bulk, measured_reference) if mode == "difference" else (computed, measured)
    source = {key: measured.metadata[key] for key in ("file", "file_sha256", "source") if key in measured.metadata}

    details: dict = {}
    if alignment == "none":
        delta = 0.0
    elif alignment == "shift":
        delta = float(shift)
        if not np.isfinite(delta):
            raise MeasuredDataError(f"shift {shift!r} is not finite")
    elif alignment == "edge_half_step":
        details = {"computed_edge": edge(host_c, edge_windows), "measured_edge": edge(host_m, edge_windows)}
        delta = details["measured_edge"]["half_step"] - details["computed_edge"]["half_step"]
    else:
        window_c = peak_window if computed_peak_window is None else computed_peak_window
        details = {"computed_peak": reference_peak(host_c, window_c),
                   "measured_peak": reference_peak(host_m, peak_window),
                   "peak_window": tuple(peak_window), "computed_peak_window": tuple(window_c)}
        delta = details["measured_peak"] - details["computed_peak"]

    if mode == "difference":
        xb, yb = _xy(computed_bulk, "computed bulk")
        if xb.shape != xc.shape or not np.allclose(xb, xc):
            raise MeasuredDataError("the computed sample and bulk are not on one grid")
        xr, yr = _xy(measured_reference, "undoped")
        inside = (xm >= xr[0]) & (xm <= xr[-1])
        if np.count_nonzero(inside) < 3:
            raise MeasuredDataError("fewer than three measured points lie within the undoped spectrum's range")
        source.update({f"undoped_{key}": measured_reference.metadata[key] for key in ("file", "file_sha256")
                       if key in measured_reference.metadata})
        source["points_outside_undoped_range"] = int(np.count_nonzero(~inside))
        yc = yc - yb
        xm, ym = xm[inside], ym[inside] - np.interp(xm[inside], xr, yr)

    window = _compared_range(xc + delta, xm, x_range)
    if window is None:
        raise MeasuredDataError(f"at the stated alignment (shift {delta:g} {computed.units}) the computed spectrum "
                                "does not overlap the measured one" + (" within x_range" if x_range else ""))
    edges = {}
    if normalisation == "edge_step":
        edges = {"computed": edge(host_c, edge_windows), "measured": edge(host_m, edge_windows)}
    scales = {
        side: _scale(normalisation, x=x, y=y, shift=s, window=window, edges=edges.get(side),
                     host=host if mode == "difference" or normalisation == "host_peak" else None,
                     host_window=host_window)
        for side, x, y, s, host in (("computed", xc, yc, delta, host_c), ("measured", xm, ym, 0.0, host_m))
    }
    yc = (yc - scales["computed"]["offset"]) / scales["computed"]["scale"]
    ym = (ym - scales["measured"]["offset"]) / scales["measured"]["scale"]
    host_names = {"computed": "computed bulk", "measured": "undoped"} if mode == "difference" else \
        {"computed": "computed", "measured": "measured"}
    normalisation_record = {"rule": normalisation, **{side: {**scales[side], "from": host_names[side]}
                                                      for side in scales}}
    if edge_windows is not None:
        normalisation_record["edge_windows"] = {"pre": edge_windows.pre, "post": edge_windows.post}
    if host_window is not None:
        normalisation_record["host_window"] = tuple(host_window)

    args = (x_range, tolerance, prominence, troughs)
    return Agreement(
        mode=mode,
        units=computed.units,
        alignment={"rule": alignment, "shift": float(delta), **({"from": host_names} if details else {}), **details},
        normalisation=normalisation_record,
        peaks={"prominence": prominence, "prominence_of": "each side's range over the compared points",
               "tolerance": float(tolerance), "troughs": troughs, "matching": "one to one, same sign, closest first"},
        x_range=x_range,
        aligned=_metrics(xc, yc, xm, ym, delta, *args),
        zero_shift=_metrics(xc, yc, xm, ym, 0.0, *args),
        measured_source=source,
        computed_axis=axis,
        curves={"computed_x": xc + delta, "computed_x_unshifted": xc, "computed_y": yc, "measured_x": xm,
                "measured_y": ym},
    )


def absolute_axis(spectrum: Spectrum) -> tuple[Spectrum, dict | None]:
    """``spectrum`` on the axis a measured spectrum is on, and how (part 4).

    An XPS dopant line (``metadata["dopant_line"]``, from
    ``sample.xps_dopant_line`` and ``dopant_line_average``) is on an axis
    of shifts Delta E from a reference compound. With the reference's
    measured binding energy E recorded (``metadata["reference"]
    ["binding_energy_eV"]``, ``spec sample --reference-be``), it is
    returned on E + Delta E, the absolute binding energy
    ``sample.xps_dopant_line`` records per atom, with a record of the
    conversion (``"to": "absolute binding energy"``). Without E it is
    returned as given, with ``"to": None``. A spectrum already converted
    is returned as given, with its record; any other spectrum as given,
    with ``None``."""
    md = spectrum.metadata or {}
    if md.get("axis_conversion") is not None:
        return spectrum, md["axis_conversion"]
    if spectrum.kind != "xps" or not md.get("dopant_line"):
        return spectrum, None
    reference = md.get("reference") or {}
    energy = reference.get("binding_energy_eV")
    record = {"from": "shift from the reference compound's mean binding energy (Delta E)",
              "element": reference.get("element", md.get("species")), "level": reference.get("level", md.get("level")),
              "reference_formula": reference.get("formula"), "reference_dir": reference.get("reference_dir"),
              "reference_binding_energy_eV": None if energy is None else float(energy)}
    if energy is None:
        return spectrum, {**record, "to": None, "rule": None}
    record.update({"to": "absolute binding energy", "rule": "BE = reference measured BE + Delta E",
                   "added_eV": float(energy)})
    moved = Spectrum(positions=np.asarray(spectrum.positions, dtype=float) + float(energy),
                     intensities=np.array(spectrum.intensities, dtype=float), kind=spectrum.kind,
                     units=spectrum.units, is_stick=spectrum.is_stick,
                     labels=list(spectrum.labels) if spectrum.labels else None,
                     metadata={**md, "axis_conversion": record})
    return moved, record


def residual(result: Agreement, at: str = "aligned") -> tuple[np.ndarray, np.ndarray]:
    """``(x, measured - computed)`` on the measured points ``result``
    compared, at its stated alignment (``"aligned"``) or at zero shift
    (``"zero_shift"``): the points, and the linear interpolation of the
    normalised computed curve, that its metrics used (part 4). Empty where
    nothing overlapped."""
    if at not in ("aligned", "zero_shift"):
        raise MeasuredDataError(f"residual at {at!r}: give 'aligned' or 'zero_shift'")
    metrics = getattr(result, at)
    curves = result.curves
    if not curves:
        raise MeasuredDataError("this Agreement carries no curves (read back from JSON?): compute it again")
    if metrics.compared_range is None:
        return np.empty(0), np.empty(0)
    xm, ym = curves["measured_x"], curves["measured_y"]
    lo, hi = metrics.compared_range
    mask = (xm >= lo) & (xm <= hi)
    computed = np.interp(xm[mask], curves["computed_x_unshifted"] + metrics.shift, curves["computed_y"])
    return xm[mask].copy(), ym[mask] - computed


#: Grid points per FWHM in ``broaden``. Linear interpolation between points
#: h apart is off by at most h^2 |f''| / 8 at a peak: with h = FWHM / 20,
#: 0.25% of a Lorentzian's height (f''(0) = -2 f(0) / gamma^2, gamma =
#: FWHM / 2) and 0.17% of a Gaussian's (f''(0) = -f(0) / sigma^2).
_POINTS_PER_FWHM = 20
#: FWHMs of grid beyond the outermost stick and the measured range.
_BROADEN_PAD_FWHM = 10.0


def broaden(computed: Spectrum, *, fwhm: float, shape: str = "lorentzian", measured: Spectrum | None = None,
            shift: float = 0.0) -> Spectrum:
    """A stick spectrum as a curve (part 4): each stick a ``shape`` line of
    the stated ``fwhm`` (x units) and area equal to its intensity
    (``core.lorentzian``, ``core.gaussian``), on a uniform grid of step
    ``fwhm / 20`` from 10 FWHM below to 10 FWHM above the sticks and, with
    ``measured``, its range moved back by ``shift``. Nothing is chosen
    here: a curve (``is_stick=False``), or a width that is not positive, is
    refused."""
    if not computed.is_stick:
        raise MeasuredDataError("the computed spectrum is already a curve (is_stick false): broadening it again "
                                "would smear it twice; give no width")
    if shape not in ("lorentzian", "gaussian"):
        raise MeasuredDataError(f"line shape {shape!r}: give 'lorentzian' or 'gaussian'")
    if not (np.isfinite(fwhm) and fwhm > 0):
        raise MeasuredDataError(f"FWHM {fwhm!r}: needs a positive width in x units")
    positions = np.asarray(computed.positions, dtype=float)
    if positions.size == 0:
        raise MeasuredDataError("the computed stick spectrum has no sticks")
    lo, hi = float(positions.min()), float(positions.max())
    if measured is not None:
        xm = np.asarray(measured.positions, dtype=float)
        lo, hi = min(lo, float(xm.min()) - shift), max(hi, float(xm.max()) - shift)
    step = fwhm / _POINTS_PER_FWHM
    # On whole multiples of the step, so a stick at a round number is on the grid.
    lo = np.floor((lo - _BROADEN_PAD_FWHM * fwhm) / step) * step
    hi = hi + _BROADEN_PAD_FWHM * fwhm
    points = int(np.ceil((hi - lo) / step)) + 1
    if points > 2_000_000:
        raise MeasuredDataError(f"a grid of {points} points ({lo:g} to {hi:g} in steps of {step:g}): the FWHM is "
                                "too small for the range")
    grid = lo + step * np.arange(points)
    hi = float(grid[-1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Spectrum.broadened warns only for curves, refused above
        x, y = computed.broadened(x=grid, fwhm=fwhm, shape=shape)
    record = {"fwhm": float(fwhm), "shape": shape, "units": computed.units, "grid_step": float(grid[1] - grid[0]),
              "grid_range": (float(lo), float(hi)), "area_of_each_line": "its stick's intensity"}
    return Spectrum(positions=x, intensities=y, kind=computed.kind, units=computed.units, is_stick=False,
                    metadata={**(computed.metadata or {}), "broadening": record})


_ALIGNMENT_WORDS = {
    "none": "none",
    "shift": "a stated shift",
    "edge_half_step": "the edges meet at half their own edge step",
    "reference_peak": "the highest points in a stated window meet",
}
_NORMALISATION_WORDS = {
    "none": "none (each side as given)",
    "max": "each side by its own largest magnitude over the compared range",
    "area": "each side by its own area over the compared range",
    "edge_step": "each side less its pre-edge mean, over its edge step",
    "host_peak": "each side over its host's peak",
}


def caption(result: Agreement) -> str:
    """In words (part 4): the measured data's source, DOI and figure, the
    computed axis, the alignment and normalisation rules, and what the
    residual is."""
    source = (result.measured_source or {}).get("source") or {}
    parts = [source.get("reference") or "no source named"]
    if source.get("doi"):
        parts.append(f"doi:{source['doi']}")
    if source.get("figure"):
        parts.append(str(source["figure"]) + (", digitised" if source.get("digitised") else ""))
    units = result.units
    text = [f"Measured: {', '.join(parts)}."]
    axis = result.computed_axis
    if axis is not None and axis.get("to"):
        text.append(f"Computed {axis['element']} {axis['level']} on absolute binding energy: "
                    f"{axis['reference_binding_energy_eV']:g} eV (measured, {axis['reference_formula']}) + Delta E.")
    elif axis is not None:
        text.append(f"Computed {axis['element']} {axis['level']} on shifts from {axis['reference_formula']}.")
    rule, shift = result.alignment["rule"], result.alignment["shift"]
    where = ""
    if rule == "reference_peak":
        lo, hi = result.alignment["peak_window"]
        where = f" ({lo:g}-{hi:g} {units})"
    text.append(f"Alignment: {_ALIGNMENT_WORDS[rule]}{where}; computed moved by {shift:+.4g} {units}.")
    text.append(f"Normalisation: {_NORMALISATION_WORDS[result.normalisation['rule']]}.")
    if result.mode == "difference":
        text.append("Compared: doped minus undoped, against the computed sample minus bulk.")
    text.append("Residual: measured - computed on the measured points. Metrics also at zero shift; nothing fitted.")
    return " ".join(text)


def compare_parameters(
    computed: Mapping[str, float],
    measured: Mapping,
    *,
    computed_units: str,
    measured_units: str,
    pairs: Mapping[str, str] | None = None,
    magnitude: bool = False,
) -> dict:
    """Computed parameters beside a published fit table, paired by name only
    (part 3): no pairing is chosen by closeness.

    ``computed``: ``{name: value}``. ``measured``: ``{name: value}`` or
    ``{name: (value, uncertainty)}``. ``pairs``: ``{computed name: measured
    name}``, one to one; by default the names they share. Computed values
    are converted to ``measured_units`` exactly, or refused.
    ``magnitude=True`` compares |values| (a powder Mössbauer doublet does
    not give the sign of its splitting). Each row records the difference
    (computed - measured) and, with an uncertainty, the difference over it;
    names left unpaired are listed on both sides."""
    source, target = _x_unit(computed_units, where="computed_units"), _x_unit(measured_units, where="measured_units")
    _conversion(source, target, None)
    if pairs is None:
        pairs = {name: name for name in computed if name in measured}
    unknown_c = sorted(set(pairs) - set(computed))
    unknown_m = sorted(set(pairs.values()) - set(measured))
    if unknown_c or unknown_m:
        raise MeasuredDataError(f"pairs name what is not there: computed {unknown_c}, measured {unknown_m}")
    if len(set(pairs.values())) != len(pairs):
        raise MeasuredDataError("pairs must be one to one: a measured name is paired twice")
    rows = []
    for name_c, name_m in pairs.items():
        entry = measured[name_m]
        value_m, sigma = (entry, None) if np.isscalar(entry) else tuple(entry)
        value_m = float(value_m)
        if sigma is not None and not float(sigma) >= 0:
            raise MeasuredDataError(f"{name_m}: uncertainty {sigma!r} is not >= 0")
        value_c = float(convert_x([float(computed[name_c])], source, target, kind=None)[0][0])
        if magnitude:
            value_c, value_m = abs(value_c), abs(value_m)
        difference = value_c - value_m
        rows.append({
            "computed_name": name_c, "measured_name": name_m, "computed": value_c, "measured": value_m,
            "uncertainty": None if sigma is None else float(sigma), "difference": difference,
            "difference_over_uncertainty": difference / float(sigma) if sigma else None,
        })
    return {
        "units": target,
        "computed_units": source,
        "compared": "magnitude" if magnitude else "value",
        "rows": rows,
        "unpaired_computed": sorted(set(computed) - set(pairs)),
        "unpaired_measured": sorted(set(measured) - set(pairs.values())),
    }
