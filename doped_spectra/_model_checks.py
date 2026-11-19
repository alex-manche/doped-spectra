"""The checks both force-model routes share: the hybrid Hessian
(``hessian.MLIPFiller``, ``--fill mlip``) and the whole-cell route
(``ir.nep_phonon``, ``--backend nep``). One small module, so the two
routes cannot drift apart in what they refuse, warn about and record.

0. Charge provenance of DFT runs
--------------------------------
``run_charge_info(path)`` reads a run's charge state from NELECT and the
POTCAR valences (ZVAL) -- a vasprun.xml's ``<parameters>`` and
``<atominfo>`` blocks, or an OUTCAR's header -- and says which of these it
is:

- ``"neutral"`` / ``"charged"``: known, with ``charge`` and ``source``;
- ``"unknown"``: the fields are absent (a trimmed fixture, a forces-only
  vasprun.xml) -- *not* neutral;
- ``"unreadable"``: the fields are there and malformed (a non-numeric
  NELECT, a broken XML header, a non-integer charge, counts that do not
  line up).

Only those parse failures are caught. Anything else is a bug and raises.
The vasprun.xml reader streams the header and stops at the first ionic
step, so checking every displacement run of a 1,248-run calculation
reads a few kilobytes of each rather than every force block.

Each record also carries NELECT, ISPIN and NUPDOWN, read from the same
header, and ``spin_channels``: the electrons in each spin channel when
NUPDOWN fixes the moment (ISPIN = 2, NUPDOWN >= 0), ``None`` otherwise.
A fixed NUPDOWN whose parity differs from NELECT's gives half-integer
channels, a partly filled band by construction: a donor run at NELECT + 1
with the charged state's NUPDOWN is the real case.

``runs_charge_info(paths)`` checks the runs of one calculation together:
every displacement must be the same electronic state, so runs whose known
charges, or whose NUPDOWN, differ are ``"conflicting"``, which
``require_consistent`` refuses whatever the model.

1. What a model knows about charge
----------------------------------
``model_charge_capability`` describes the loaded provider, without
assuming every ASE calculator is charge-blind:

- ``"charge_independent"``: the provider *declares* it
  (``charge_capability = "charge_independent"``), e.g. an analytical
  spring model;
- ``"fixed_state"``: trained on one charge state, which its training
  record (``<model>.training.yaml``, from ``spec ir mlip-data``) names;
- ``"charge_conditioned"``: a model that takes the cell's total charge as
  an input. **No adapter in this package passes a total charge to a
  model**, so a record claiming this is reported as ``"unknown"`` with a
  note, never as charge-aware;
- ``"unknown"``: no record says (MACE/MatterSim foundation models and
  NEP89 as loaded here carry none).

A qNEP model's predicted atomic charges and Born tensors are a *response*
of a model trained on one state; they are not conditioning on the total
defect charge, and are recorded as such.

``check_charge_compatibility`` applies one policy to both routes: a known
mismatch between the model's training charge and the cell's charge
raises; conflicting runs raise; anything that could not be checked warns
and is recorded as unchecked -- never as compatible.

2. Model identity and validation status
---------------------------------------
``validation_status`` decides whether a spectrum may say
``validated: true``, from a ``backends.mlip.validate_model`` record:

- ``"not_run"``: no record;
- ``"different_weights"``: the record is for other weights (hashes
  differ, or names differ where no hash exists), or for another head of
  a multi-head model's weights;
- ``"identity_unverifiable"``: neither side has a file hash, so only
  names could be compared -- a matching name is not matching bytes, and
  this is not called validated;
- ``"out_of_scope"``: the record's own scope (its charge state, its
  fixed NUPDOWN, its species) does not cover this calculation;
- ``"failed"`` / ``"passed"``: the record's own verdict, for these weights,
  within its scope. "Passed" means passed *for the documented scope*: the
  partial Hessian of the displaced atoms of the validation calculation,
  and held-out forces.

Exploratory use of an unvalidated model is allowed and recorded as such.
"""

from __future__ import annotations

import math
import re
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

__all__ = [
    "CHARGE_STATUSES",
    "CHARGE_CAPABILITIES",
    "VALIDATION_STATUSES",
    "run_charge_info",
    "runs_charge_info",
    "spin_channels",
    "require_consistent",
    "model_charge_capability",
    "check_charge_compatibility",
    "validation_status",
    "finite_or_none",
]

CHARGE_STATUSES = ("neutral", "charged", "unknown", "unreadable", "conflicting")
CHARGE_CAPABILITIES = ("charge_independent", "fixed_state", "charge_conditioned", "unknown")
VALIDATION_STATUSES = ("not_run", "passed", "failed", "different_weights", "identity_unverifiable",
                       "out_of_scope")

#: How far sum(ZVAL) - NELECT may sit from an integer and still be read as
#: a charge state, as ``charge.charge_from_outcar`` allows.
_CHARGE_INTEGER_TOL = 1e-3

_SHA256 = re.compile(r"[0-9a-f]{64}")


def finite_or_none(value):
    """``float(value)``, or ``None`` for a NaN or infinity: a diagnostic that
    could not be computed is recorded as absent, never as a number."""
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


# ---------------------------------------------------------------------------
# 0. Charge provenance of DFT runs
# ---------------------------------------------------------------------------


def _number(value: float | None):
    """An integral float as an int (NELECT 1299.0 -> 1299), else as given."""
    if value is None or not math.isfinite(value):
        return None
    return int(round(value)) if abs(value - round(value)) < 1e-6 else value


def spin_channels(nelect: float | None, nupdown: float | None, ispin: int | None) -> list | None:
    """``[up, down]`` electrons when NUPDOWN fixes the moment (ISPIN = 2,
    NUPDOWN >= 0); ``None`` when it does not, or a field is unknown. A
    half-integer pair means NELECT and NUPDOWN differ in parity."""
    if nelect is None or nupdown is None or ispin != 2 or nupdown < 0:
        return None
    return [_number((nelect + nupdown) / 2), _number((nelect - nupdown) / 2)]


def _info(status: str, path, charge=None, detail: str | None = None, source: str | None = None,
          ispin: int | None = None, nelect: float | None = None, nupdown: float | None = None) -> dict:
    return {"status": status, "charge": charge, "path": str(path), "source": source, "detail": detail,
            "ispin": ispin, "nelect": _number(nelect), "nupdown": _number(nupdown),
            "spin_channels": spin_channels(nelect, nupdown, ispin)}


def _from_counts(path, nelect, counts: list[tuple[int, float]], source: str, ispin: int | None = None,
                 nupdown: float | None = None) -> dict:
    spin = {"ispin": ispin, "nelect": nelect, "nupdown": nupdown}
    neutral = sum(n * z for n, z in counts)
    charge = neutral - nelect
    if abs(charge - round(charge)) > _CHARGE_INTEGER_TOL:
        return _info("unreadable", path, detail=(
            f"sum(ions x ZVAL) = {neutral:g} and NELECT = {nelect:g} differ by {charge:+g}, "
            "not an integer number of electrons"), source=source, **spin)
    q = int(round(charge))
    return _info("neutral" if q == 0 else "charged", path, charge=q, source=source, **spin)


def _vasprun_charge_info(path: Path) -> dict:
    from monty.io import zopen

    source = "NELECT and POTCAR valences (ZVAL) in vasprun.xml"
    nelect = None
    ispin = None
    nupdown = None
    counts: list[tuple[int, float]] | None = None
    try:
        with zopen(str(path), "rb") as handle:
            for event, element in ET.iterparse(handle, events=("start", "end")):
                tag = element.tag
                if event == "start":
                    if tag == "calculation":
                        break  # past the header: the first ionic step
                    continue
                if tag == "i" and element.attrib.get("name") == "ISPIN" and ispin is None:
                    try:
                        ispin = int(float((element.text or "").strip()))
                    except ValueError:
                        ispin = None  # recorded as unknown; the spin is provenance, not the charge
                if tag == "i" and element.attrib.get("name") == "NUPDOWN" and nupdown is None:
                    try:
                        nupdown = float((element.text or "").strip())
                    except ValueError:
                        nupdown = None  # recorded as unknown, as ISPIN is
                if tag == "i" and element.attrib.get("name") == "NELECT" and nelect is None:
                    text = (element.text or "").strip()
                    try:
                        nelect = float(text)
                    except ValueError:
                        return _info("unreadable", path, detail=f"NELECT is {text!r}", source=source)
                elif tag == "array" and element.attrib.get("name") == "atomtypes":
                    counts = []
                    for row in element.iter("rc"):
                        cells = [(c.text or "").strip() for c in row.findall("c")]
                        try:
                            counts.append((int(cells[0]), float(cells[3])))
                        except (IndexError, ValueError):
                            return _info("unreadable", path, detail=f"atomtypes row {cells}", source=source)
                if nelect is not None and counts is not None:
                    break
    except ET.ParseError as exc:
        if nelect is None or counts is None:
            return _info("unreadable", path, detail=f"XML parse error before the header was read: {exc}",
                         source=source)
    missing = [name for name, value in (("NELECT", nelect), ("atominfo/atomtypes (ZVAL)", counts))
               if value is None]
    if missing:
        return _info("unknown", path, detail=f"no {' or '.join(missing)} in the file", source=source)
    if not counts:
        return _info("unreadable", path, detail="atomtypes block with no rows", source=source)
    return _from_counts(path, nelect, counts, source, ispin=ispin, nupdown=nupdown)


def _outcar_charge_info(path: Path) -> dict:
    from .charge import _scan_outcar_header

    source = "NELECT, ions per type and ZVAL in the OUTCAR header"
    try:
        nelect, ions, zval = _scan_outcar_header(path)
    except ValueError as exc:  # a field that matched the line shape and would not convert
        return _info("unreadable", path, detail=str(exc), source=source)
    missing = [name for name, value in (("NELECT", nelect), ("ions per type", ions), ("ZVAL", zval))
               if value is None]
    if missing:
        return _info("unknown", path, detail=f"no {', '.join(missing)} in the header", source=source)
    if len(ions) != len(zval):
        return _info("unreadable", path, detail=f"{len(ions)} ion types but {len(zval)} ZVAL values",
                     source=source)
    ispin, nupdown = _outcar_spin(path)
    return _from_counts(path, nelect, list(zip(ions, zval)), source, ispin=ispin, nupdown=nupdown)


_OUTCAR_ISPIN = re.compile(r"^\s*ISPIN\s*=\s*(\d+)")
_OUTCAR_NUPDOWN = re.compile(r"^\s*NUPDOWN\s*=\s*(-?\d+(?:\.\d*)?)")


def _outcar_spin(path: Path) -> tuple[int | None, float | None]:
    """``(ISPIN, NUPDOWN)`` from an OUTCAR's header (``ISPIN  =  2  spin
    polarized ...``, ``NUPDOWN=  91.0000  fix difference up-down``)."""
    ispin = nupdown = None
    with open(path, errors="replace") as handle:
        for i, line in enumerate(handle):
            if i > 5000:
                break
            if ispin is None and (match := _OUTCAR_ISPIN.match(line)):
                ispin = int(match.group(1))
            elif nupdown is None and (match := _OUTCAR_NUPDOWN.match(line)):
                nupdown = float(match.group(1))
            if ispin is not None and nupdown is not None:
                break
    return ispin, nupdown


def run_charge_info(path) -> dict:
    """The charge provenance of one VASP run (module docstring, part 0):
    ``path`` is a vasprun.xml (gzipped or not), an OUTCAR, or a directory
    holding either (vasprun.xml first)."""
    path = Path(path)
    if path.is_dir():
        for name in ("vasprun.xml", "vasprun.xml.gz", "OUTCAR", "OUTCAR.gz"):
            if (path / name).exists():
                path = path / name
                break
        else:
            return _info("unknown", path, detail="no vasprun.xml or OUTCAR in the directory")
    if not path.exists():
        return _info("unknown", path, detail="file not found")
    if path.name.startswith("OUTCAR"):
        return _outcar_charge_info(path)
    return _vasprun_charge_info(path)


def runs_charge_info(paths, what: str = "the displacement runs") -> dict:
    """The charge state of a set of runs that must share one electronic
    state, checked across all of them rather than taken from the first."""
    infos = [run_charge_info(p) for p in paths]
    known = [i for i in infos if i["status"] in ("neutral", "charged")]
    charges = sorted({i["charge"] for i in known})
    unreadable = [i for i in infos if i["status"] == "unreadable"]
    record = {
        "what": what,
        "runs": len(infos),
        "runs_with_charge": len(known),
        "runs_without_charge": sum(i["status"] == "unknown" for i in infos),
        "runs_unreadable": len(unreadable),
        "source": known[0]["source"] if known else (infos[0]["source"] if infos else None),
        "charge": None,
        "detail": None,
        # ISPIN of the runs that record it: provenance of the spin
        # treatment, not a check that the intended spin state was reached.
        "ispin": sorted({i["ispin"] for i in infos if i.get("ispin") is not None}),
        # NELECT and NUPDOWN likewise (NUPDOWN -1: the moment is not
        # fixed), and the spin channels they give.
        "nelect": sorted({i["nelect"] for i in infos if i.get("nelect") is not None}),
        "nupdown": sorted({i["nupdown"] for i in infos if i.get("nupdown") is not None}),
        "spin_channels": sorted({tuple(i["spin_channels"]) for i in infos if i.get("spin_channels")}),
    }
    record["spin_channels"] = [list(c) for c in record["spin_channels"]]
    if len(charges) > 1:
        examples = {q: next(i["path"] for i in known if i["charge"] == q) for q in charges}
        record.update(status="conflicting", charges=charges, detail=(
            f"{what} are at different charge states {charges} (e.g. "
            + ", ".join(f"q = {q:+d}: {p}" for q, p in examples.items()) + ")"))
    elif len(record["nupdown"]) > 1:
        examples = {m: next(i["path"] for i in infos if i.get("nupdown") == m) for m in record["nupdown"]}
        record.update(status="conflicting", charge=charges[0] if charges else None, detail=(
            f"{what} are at different NUPDOWN {record['nupdown']}, different magnetic states (e.g. "
            + ", ".join(f"NUPDOWN = {m:g}: {p}" for m, p in examples.items()) + ")"))
    elif unreadable:
        record.update(status="unreadable", charge=charges[0] if charges else None,
                      detail=f"{len(unreadable)} run(s) unreadable, e.g. {unreadable[0]['path']}: "
                             f"{unreadable[0]['detail']}")
    elif charges:
        q = charges[0]
        record.update(status="neutral" if q == 0 else "charged", charge=q)
        if record["runs_without_charge"]:
            record["detail"] = (f"{record['runs_without_charge']} of {len(infos)} runs carry no NELECT/ZVAL; "
                                "the charge is from the others")
    else:
        record.update(status="unknown", detail=infos[0]["detail"] if infos else "no runs")
    return record


def require_consistent(info: dict) -> dict:
    """Refuse runs of one calculation at different charge states: their
    force differences are not the Hessian of any one state."""
    if info.get("status") == "conflicting":
        raise ValueError(
            f"{info['detail']}. Every displacement of one force-constant calculation must be the "
            "same electronic state (same NELECT and NUPDOWN); re-run the odd ones out."
        )
    return info


# ---------------------------------------------------------------------------
# 1. What a model knows about charge
# ---------------------------------------------------------------------------


def model_charge_capability(record: dict | None, provider=None) -> dict:
    """What the loaded provider knows about charge (module docstring, part 1)."""
    record = record or {}
    for obj in (provider, getattr(provider, "calculator", None)):
        declared = getattr(obj, "charge_capability", None)
        if declared == "charge_independent":
            return {"kind": "charge_independent", "training_charge": None,
                    "source": f"declared by {type(obj).__name__}"}
    notes = []
    if record.get("charge_conditioned"):
        notes.append("the record says the model is conditioned on the total charge, but no adapter in "
                     "doped-spectra passes a total charge to a model, so it is not used as one")
    if record.get("charge_mode"):
        notes.append("qNEP (charge_mode != 0): predicted atomic charges and Born tensors are a response of a "
                     "model trained on one electronic state, not conditioning on the cell's total charge")
    trained = (record.get("training") or {}).get("charge_state")
    if trained is not None:
        return {"kind": "fixed_state", "training_charge": int(trained),
                "source": "the model's training record (<model>.training.yaml)", "notes": notes}
    return {"kind": "unknown", "training_charge": None,
            "source": "no training record names a charge state", "notes": notes}


def check_charge_compatibility(capability: dict, calculation: dict, *, route: str, stacklevel: int = 3) -> dict:
    """One policy for both model routes (module docstring, part 1): refuse a
    known mismatch or conflicting runs, warn and record whatever could not
    be checked. Returns the record the spectrum keeps."""
    require_consistent(calculation)
    kind = capability.get("kind")
    q_cell = calculation.get("charge")
    known_cell = calculation.get("status") in ("neutral", "charged")
    record = {"route": route, "model": capability, "calculation": calculation}
    if kind == "charge_independent":
        return {**record, "status": "not_applicable", "checked": True}
    if kind == "fixed_state":
        trained = int(capability["training_charge"])
        if known_cell:
            if trained != q_cell:
                raise ValueError(
                    f"The potential was trained on charge state {trained:+d}, and this cell is {q_cell:+d} "
                    f"({calculation.get('source')}). A potential trained on one electronic state does not "
                    "describe another: train one per charge state."
                )
            return {**record, "status": "compatible", "checked": True}
        status = f"unchecked: calculation charge {calculation.get('status')}"
        why = (f"the model was trained on q = {trained:+d}, and this calculation's charge state is "
               f"{calculation.get('status')} ({calculation.get('detail')})")
    else:
        status = "unchecked: model training charge unknown"
        why = (f"the model records no training charge state, and this calculation is "
               + (f"q = {q_cell:+d}" if known_cell else f"of {calculation.get('status')} charge"))
    warnings.warn(
        f"{route}: charge compatibility of model and calculation NOT checked -- {why}. Recorded as "
        "unchecked; a model fitted to another electronic state gives force constants of that state.",
        stacklevel=stacklevel,
    )
    return {**record, "status": status, "checked": False}


# ---------------------------------------------------------------------------
# 2. Model identity and validation status
# ---------------------------------------------------------------------------


def _digest(model: dict) -> str | None:
    value = str((model or {}).get("weights_sha256"))
    return value if _SHA256.fullmatch(value) else None


def _moments(value) -> list[float]:
    """The NUPDOWN values of a charge record (``runs_charge_info``'s list,
    or one number), sorted."""
    if value is None:
        return []
    values = value if isinstance(value, (list, tuple)) else [value]
    return sorted(float(v) for v in values)


def _shown(moments: list[float]) -> str:
    return ", ".join(f"{m:g}" for m in moments)


def validation_status(validation: dict | None, model: dict | None, *, charge: dict | None = None,
                      species=None, route: str | None = None) -> dict:
    """Whether a spectrum from ``model`` may say ``validated: true`` (module
    docstring, part 2), with the reason in ``validation_status``.
    ``charge``: this calculation's charge record, whose ``nupdown`` is
    checked too; ``species``: its elements; all checked against the
    validation record's ``scope``."""
    model = model or {}
    if validation is None:
        return {"validated": False, "validation_status": "not_run",
                "validation": "not run: see 'spec ir mlip-validate'", "identity": None}
    validated_model = validation.get("model") or {}
    ours, theirs = _digest(model), _digest(validated_model)
    if ours and theirs:
        identity = "sha256"
        same = ours == theirs
    else:
        identity = "name_only"
        same = validated_model.get("name") == model.get("name")
    base = {"validation": validation, "identity": identity}
    if not same:
        return {**base, "validated": False, "validation_status": "different_weights",
                "validation": {**validation, "note": "this validation is for other weights than the model in use"}}
    # The heads of a multi-head model share their weights, so the hash
    # cannot tell them apart: another head is another model.
    if validated_model.get("head") != model.get("head"):
        return {**base, "validated": False, "validation_status": "different_weights",
                "validation": {**validation, "note": (
                    f"this validation is for head {validated_model.get('head')!r} of these weights, and the "
                    f"model in use is head {model.get('head')!r}")}}
    if identity == "name_only":
        return {**base, "validated": False, "validation_status": "identity_unverifiable",
                "validation": {**validation, "note": (
                    "the names match but no weights hash exists on both sides, so the validated model and "
                    "the one in use cannot be shown to be the same bytes")}}
    scope = validation.get("scope") or {}
    problems = []
    scope_charge = (scope.get("charge") or {}).get("charge")
    if charge is not None and scope_charge is not None and charge.get("charge") is not None \
            and int(scope_charge) != int(charge["charge"]):
        problems.append(f"validated at q = {int(scope_charge):+d}, used at q = {int(charge['charge']):+d}")
    # NUPDOWN names the magnetic state as NELECT names the charge. Only
    # fixed moments can be compared: -1 leaves the moment to VASP, and the
    # state it found is not in the record.
    validated_at = _moments((scope.get("charge") or {}).get("nupdown"))
    used_at = _moments((charge or {}).get("nupdown"))
    fixed = all(m >= 0 for m in validated_at + used_at)
    if validated_at and used_at and fixed and validated_at != used_at:
        problems.append(f"validated at NUPDOWN = {_shown(validated_at)}, used at NUPDOWN = {_shown(used_at)}")
    if species is not None and scope.get("species") is not None:
        outside = sorted(set(species) - set(scope["species"]))
        if outside:
            problems.append(f"validated on {', '.join(scope['species'])}; this cell also has {', '.join(outside)}")
    if problems:
        return {**base, "validated": False, "validation_status": "out_of_scope",
                "validation": {**validation, "note": "; ".join(problems)}}
    passed = bool(validation.get("validated"))
    out = {**base, "validated": passed, "validation_status": "passed" if passed else "failed"}
    if not scope:
        out["scope_note"] = "this validation record predates scope recording; its charge and species are unchecked"
    elif validated_at and used_at and not fixed and validated_at != used_at:
        out["scope_note"] = (
            f"validated at NUPDOWN = {_shown(validated_at)}, used at NUPDOWN = {_shown(used_at)}: -1 leaves the "
            "moment to VASP, so the two magnetic states were not compared")
    if passed:
        out["validated_for"] = scope.get("task", "the partial Hessian of the validation calculation's displaced "
                                                 "atoms, and held-out forces")
        if route:
            out["used_for"] = route
    return out
