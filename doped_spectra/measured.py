"""Measured spectra: read with their units, source and checksum.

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
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import get_args

import numpy as np
from scipy import constants

from .core import Spectrum, SpectrumKind

__all__ = ["MeasuredDataError", "X_UNITS", "Y_UNITS", "convert_x", "read_measured"]


class MeasuredDataError(ValueError):
    """A measured spectrum, or its sidecar, that cannot be read as stated."""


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


def _conversion(source: str, target: str, kind: str) -> str:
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
        f"no exact conversion from {source} to {target} for {kind!r}: only within a dimension, between "
        "energy and wavenumber, and between wavelength and photon energy on a photon axis "
        f"({', '.join(sorted(_PHOTON_KINDS))})"
    )


def convert_x(x, source: str, target: str, *, kind: str) -> tuple[np.ndarray, np.ndarray, str]:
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
