"""Versioned request and result contracts, diagnostics, and strict JSON.

Everything an agent reads or writes through ``doped_spectra.agent`` is
plain JSON: dicts, lists, strings, finite numbers, booleans and null.
``to_json`` refuses NaN and infinity rather than writing them -- a value
that could not be computed is ``null`` with a diagnostic, never a number.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "1"
REQUEST_SCHEMA = "doped-spectra.agent.request"
RESULT_SCHEMA = "doped-spectra.agent.result"
SUPPORTED_REQUEST_VERSIONS = ("1",)

#: Operation status. Scientific validity is a separate field.
STATUSES = ("complete", "partial", "blocked", "unsupported", "invalid", "error")
#: Exit code of ``spec agent ...`` for each status.
EXIT_CODES = {"complete": 0, "partial": 0, "blocked": 3, "unsupported": 3, "invalid": 2, "error": 1}
#: What the result means scientifically, whatever the operation status.
VALIDITY = ("not_applicable", "not_assessed", "conditional", "unvalidated")

SEVERITIES = ("error", "warning", "info")

#: Every diagnostic code this version emits, with its kind (for capability-gap
#: records) and one line of meaning. Documented in docs/agent.md.
DIAGNOSTIC_CODES: dict[str, tuple[str, str]] = {
    "INVALID_REQUEST": ("missing_user_input", "the request does not match the schema"),
    "UNSUPPORTED_SCHEMA_VERSION": ("missing_user_input", "the request's schema version is not one this package reads"),
    "ACTION_NOT_ALLOWED": ("missing_user_input", "the request's allowed_actions do not include this operation"),
    "PATH_NOT_FOUND": ("missing_user_input", "a supplied path does not exist"),
    "UNRECOGNISED_IR_LAYOUT": ("missing_user_input", "a directory is none of the IR calculation layouts"),
    "MISSING_DISPLACEMENT_OUTPUT": ("missing_user_input", "displacement runs have no force output yet"),
    "MISSING_BORN_CHARGES": ("missing_user_input", "no LEPSILON output for Born charges"),
    "UNKNOWN_CHARGE_STATE": ("missing_user_input", "neither the request nor the runs establish the charge state"),
    "CHARGE_CONFLICT": ("missing_user_input", "the supplied charge disagrees with the runs' NELECT"),
    "CONFLICTING_RUN_CHARGES": ("implementation_bug", "displacement runs of one calculation are at different "
                                "charges or NUPDOWN"),
    "UNREADABLE_CHARGE": ("missing_user_input", "a run's NELECT/ZVAL header is malformed"),
    "CHARGED_CELL_OWN_BORN_CHARGES": ("unvalidated_method", "a charged cell would use its own LEPSILON response"),
    "DONOR_UNVERIFIED": ("missing_user_input", "a Born-charge donor's electron count or gap could not be checked"),
    "DONOR_NO_GAP": ("missing_user_input", "a Born-charge donor has no gap: a band partly filled, or half-integer "
                     "spin channels"),
    "INCOMPATIBLE_DONOR_CELL": ("missing_user_input", "a Born-charge donor is not the same cell"),
    "INCOMPATIBLE_REFERENCE_CELL": ("missing_user_input", "the reference cell cannot be mapped onto the defect cell"),
    "PARTIAL_HESSIAN_NEEDS_FILLER": ("missing_user_input", "a clamped partial Hessian cannot be mixed at a concentration"),
    "MISSING_DIELECTRIC_DERIVATIVES": ("missing_user_input", "no --with-epsilon runs: Raman cannot reuse the IR runs"),
    "EPSILON_RUNS_UNKNOWN": ("missing_user_input", "no manifest says whether the runs computed eps"),
    "MISSING_REFERENCE": ("missing_user_input", "no reference (bulk) calculation was supplied"),
    "MISSING_CONCENTRATION": ("missing_user_input", "a defect has no concentration"),
    "MISSING_POPULATION": ("missing_user_input", "a defect has no charge-state population"),
    "UNTRUSTED_MODEL": ("missing_user_input", "a model is not a known name and not in the trusted configuration"),
    "MODEL_EVALUATION_LIMIT": ("missing_user_input", "the route needs more model evaluations than the request allows"),
    "UNVALIDATED_MODEL": ("unvalidated_method", "the model has no passing validation for these weights and scope"),
    "OPTIONAL_DEPENDENCY_MISSING": ("missing_dependency", "a Python package the route needs is not importable"),
    "UNSUPPORTED_TECHNIQUE": ("new_feature", "the agent interface has no action for this technique yet"),
    "UNSUPPORTED_SAMPLE_WORKFLOW": ("unsupported_method", "the technique is not a linear sample mixture"),
    "UNSUPPORTED_COMBINATION": ("unsupported_method", "the requested combination of routes is not implemented"),
    "DETECTABILITY_UNRESOLVED": ("missing_user_input", "no detection limit was supplied"),
    "UNCERTAINTY_NOT_QUANTIFIED": ("unvalidated_method", "no convergence or uncertainty estimate exists for the number"),
    "SCIENTIFIC_GUARD": ("unsupported_method", "a scientific check in the package refused the calculation"),
    "LIBRARY_WARNING": ("unvalidated_method", "the scientific code warned; the text is kept"),
    "OUTPUT_EXISTS": ("missing_user_input", "the output directory already holds files"),
    "ARTIFACT_CHANGED": ("missing_user_input", "a saved artifact no longer matches its recorded hash"),
    "AWAITING_EXTERNAL_RESULTS": ("missing_user_input", "inputs exist; the external calculation has not produced output"),
    "INTERNAL_ERROR": ("implementation_bug", "an unexpected exception inside doped-spectra"),
}


#: Codes that make an operation ``blocked`` wherever they are filed: a known
#: incompatibility, not merely an input still to come.
BLOCKING_CODES = frozenset({"CHARGE_CONFLICT", "CONFLICTING_RUN_CHARGES", "INCOMPATIBLE_DONOR_CELL",
                            "INCOMPATIBLE_REFERENCE_CELL", "UNTRUSTED_MODEL", "MODEL_EVALUATION_LIMIT",
                            "SCIENTIFIC_GUARD", "UNSUPPORTED_COMBINATION", "OUTPUT_EXISTS", "ACTION_NOT_ALLOWED",
                            "ARTIFACT_CHANGED"})


class RequestError(ValueError):
    """A request that does not match the schema; carries its diagnostics."""

    def __init__(self, diagnostics: list[dict]):
        self.diagnostics = diagnostics
        super().__init__("; ".join(d["message"] for d in diagnostics))


def diagnostic(code: str, message: str, *, severity: str = "error", field: str | None = None,
               step: str | None = None, remedy: str | None = None, details: Any = None,
               blocks_interpretation: bool | None = None) -> dict:
    """One structured diagnostic. ``blocks_interpretation``: whether the
    issue prevents a conclusion (True) or only limits it (False); by
    default errors block and warnings limit."""
    if code not in DIAGNOSTIC_CODES:
        raise KeyError(f"undocumented diagnostic code {code!r}")
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be one of {SEVERITIES}")
    return {
        "code": code,
        "kind": DIAGNOSTIC_CODES[code][0],
        "severity": severity,
        "field": field,
        "step": step,
        "message": message,
        "details": jsonable(details),
        "remedy": remedy,
        "blocks_interpretation": severity == "error" if blocks_interpretation is None else bool(blocks_interpretation),
    }


# ---------------------------------------------------------------------------
# Strict JSON
# ---------------------------------------------------------------------------


def jsonable(value):
    """``value`` as plain JSON types; NaN/inf become ``None``."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [jsonable(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    return str(value)


def to_json(value, indent: int | None = 1) -> str:
    """Strict JSON text: refuses NaN and infinity after ``jsonable``."""
    return json.dumps(jsonable(value), indent=indent, allow_nan=False, sort_keys=False)


# ---------------------------------------------------------------------------
# The result envelope
# ---------------------------------------------------------------------------


@dataclass
class Result:
    """What every operation returns (``as_dict`` is the JSON)."""

    operation: str
    request_id: str | None = None
    status: str = "complete"
    scientific_validity: str = "not_assessed"
    data: dict = field(default_factory=dict)
    findings: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    missing_inputs: list = field(default_factory=list)
    next_actions: list = field(default_factory=list)
    artifacts: list = field(default_factory=list)
    provenance: dict = field(default_factory=dict)

    def add(self, item: dict) -> None:
        """File a diagnostic under errors, missing_inputs or warnings."""
        if item["severity"] == "error" and item["kind"] != "missing_user_input":
            self.errors.append(item)
        elif item["kind"] == "missing_user_input" and item["severity"] != "info":
            self.missing_inputs.append(item)
        else:
            self.warnings.append(item)

    def extend(self, items) -> None:
        for item in items:
            self.add(item)

    @property
    def blocking(self) -> list[dict]:
        return [d for d in self.errors + self.missing_inputs + self.warnings if d["blocks_interpretation"]]

    @property
    def blocked(self) -> bool:
        """A known incompatibility, or an error other than a missing input."""
        everything = self.errors + self.missing_inputs + self.warnings
        return any(d["code"] in BLOCKING_CODES for d in everything) or any(
            d["blocks_interpretation"] for d in self.errors if d["code"] not in ("UNSUPPORTED_TECHNIQUE",))

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.status]

    def as_dict(self) -> dict:
        from .. import __version__

        if self.status not in STATUSES:
            raise ValueError(f"status {self.status!r} not in {STATUSES}")
        if self.scientific_validity not in VALIDITY:
            raise ValueError(f"scientific_validity {self.scientific_validity!r} not in {VALIDITY}")
        return jsonable({
            "schema": RESULT_SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "package_version": __version__,
            "operation": self.operation,
            "request_id": self.request_id,
            "status": self.status,
            "scientific_validity": self.scientific_validity,
            "data": self.data,
            "findings": self.findings,
            "warnings": self.warnings,
            "errors": self.errors,
            "missing_inputs": self.missing_inputs,
            "next_actions": self.next_actions,
            "artifacts": self.artifacts,
            "provenance": self.provenance,
        })


# ---------------------------------------------------------------------------
# The request (schema version 1)
# ---------------------------------------------------------------------------

ACTIONS = ("inspect", "plan", "prepare", "analyse", "report")
OBSERVABLE_NAMES = ("ir", "raman", "nmr", "xps", "xas", "xanes", "exafs", "optical", "eels", "photoemission",
                    "pl", "tas", "xrd", "mossbauer")
MODE_SOURCES = ("dft", "bulk_fill", "mlip_fill", "whole_cell_model")
CONCENTRATION_UNITS = ("cm^-3",)
_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")

_TOP = {"schema_version", "request_id", "question", "observables", "material", "reference", "defects",
        "mode_source", "temperature_K", "settings", "output_dir", "allowed_actions", "limits"}
_MATERIAL = {"name", "formula"}
_REFERENCE = {"ir_dir", "with_epsilon_dir"}
_DEFECT = {"name", "states", "concentration", "population"}
_STATE = {"charge", "charge_source", "ir_dir", "born_from", "structure", "setup"}
_SETUP = {"displace_within_ang", "defect_frac_coords", "with_epsilon"}
_MODE_SOURCE = {"kind", "bulk_fc", "cutoff_ang", "model"}
_CONCENTRATION = {"value", "unit", "source"}
_POPULATION = {"kind", "charge", "levels_eV", "fermi_level_eV", "source"}
_SETTINGS = {"ir_linewidth_cm1", "drop_below_cm1", "detection_limit_relative", "max_dropped"}
_LIMITS = {"max_model_force_evaluations"}

#: Defaults the request may leave out, recorded as defaults in every result.
DEFAULTS = {
    "temperature_K": 300.0,
    "settings.ir_linewidth_cm1": 5.0,
    "settings.drop_below_cm1": 5.0,
    "settings.detection_limit_relative": None,
    "settings.max_dropped": 1e-3,
    "limits.max_model_force_evaluations": 0,
    "allowed_actions": ["inspect", "plan"],
    "mode_source.kind": "dft",
}


class _Checker:
    def __init__(self):
        self.problems: list[dict] = []

    def fail(self, field_name: str, message: str, remedy: str | None = None) -> None:
        self.problems.append(diagnostic("INVALID_REQUEST", message, field=field_name, remedy=remedy))

    def mapping(self, value, where: str, allowed: set[str], required: tuple[str, ...] = ()) -> dict:
        if not isinstance(value, dict):
            self.fail(where, f"{where} must be an object")
            return {}
        unknown = sorted(set(value) - allowed)
        if unknown:
            self.fail(where, f"unknown key(s) in {where}: {unknown}", f"allowed: {sorted(allowed)}")
        for key in required:
            if key not in value:
                self.fail(f"{where}.{key}", f"{where}.{key} is required")
        return value

    def number(self, value, where: str, *, positive: bool = False, non_negative: bool = False, integer: bool = False):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            self.fail(where, f"{where} must be a number, got {type(value).__name__}")
            return None
        if not math.isfinite(float(value)):
            self.fail(where, f"{where} must be finite, got {value}")
            return None
        if integer and float(value) != int(value):
            self.fail(where, f"{where} must be an integer, got {value}")
            return None
        if positive and value <= 0:
            self.fail(where, f"{where} must be positive, got {value}")
        if non_negative and value < 0:
            self.fail(where, f"{where} must not be negative, got {value}")
        return int(value) if integer else float(value)

    def text(self, value, where: str) -> str | None:
        if not isinstance(value, str) or not value.strip():
            self.fail(where, f"{where} must be a non-empty string")
            return None
        return value

    def path(self, value, where: str, base: Path) -> str | None:
        text = self.text(value, where)
        if text is None:
            return None
        return str((base / text).resolve()) if not Path(text).is_absolute() else str(Path(text))


def validate_request(raw, base_dir: str | Path = ".") -> dict:
    """The normalised request, or ``RequestError`` with every problem found.

    Paths are resolved relative to ``base_dir`` (the request file's own
    directory on the CLI). The returned dict separates what the request
    supplied from the defaults applied (``_defaults_applied``) and what is
    still unresolved (``_unresolved``); nothing is inferred from the free
    text in ``question``."""
    base = Path(base_dir)
    check = _Checker()
    if not isinstance(raw, dict):
        raise RequestError([diagnostic("INVALID_REQUEST", "the request must be a JSON object")])
    version = raw.get("schema_version")
    if version is None:
        raise RequestError([diagnostic("INVALID_REQUEST", "schema_version is required", field="schema_version",
                                       remedy=f'add "schema_version": "{SCHEMA_VERSION}"')])
    if str(version) not in SUPPORTED_REQUEST_VERSIONS:
        raise RequestError([diagnostic(
            "UNSUPPORTED_SCHEMA_VERSION", f"request schema_version {version!r} is not supported",
            field="schema_version", remedy=f"this package reads {list(SUPPORTED_REQUEST_VERSIONS)}")])
    check.mapping(raw, "request", _TOP, required=("request_id", "observables"))
    defaults: dict[str, Any] = {}
    unresolved: list[dict] = []
    out: dict[str, Any] = {"schema_version": SCHEMA_VERSION}

    request_id = raw.get("request_id")
    if request_id is not None and (not isinstance(request_id, str) or not _ID.fullmatch(request_id)):
        check.fail("request_id", "request_id must be 1-64 characters of letters, digits, '.', '_' or '-'")
    out["request_id"] = request_id
    question = raw.get("question")
    if question is not None and not isinstance(question, str):
        check.fail("question", "question must be a string (it is context only, never parsed)")
    out["question"] = question

    observables = raw.get("observables")
    if not isinstance(observables, list) or not observables:
        check.fail("observables", "observables must be a non-empty list")
        observables = []
    for name in observables:
        if name not in OBSERVABLE_NAMES:
            check.fail("observables", f"unknown observable {name!r}", f"one of {list(OBSERVABLE_NAMES)}")
    out["observables"] = [o for o in observables if o in OBSERVABLE_NAMES]

    material = raw.get("material") or {}
    check.mapping(material, "material", _MATERIAL)
    out["material"] = {k: material[k] for k in _MATERIAL if isinstance(material, dict) and k in material}

    reference = raw.get("reference")
    if reference is None:
        out["reference"] = None
    else:
        check.mapping(reference, "reference", _REFERENCE)
        out["reference"] = {k: check.path(reference[k], f"reference.{k}", base) for k in _REFERENCE
                            if isinstance(reference, dict) and reference.get(k) is not None}

    mode = raw.get("mode_source")
    if mode is None:
        mode = {"kind": "dft"}
        defaults["mode_source.kind"] = "dft"
    check.mapping(mode, "mode_source", _MODE_SOURCE, required=("kind",))
    kind = mode.get("kind") if isinstance(mode, dict) else None
    if kind not in MODE_SOURCES:
        check.fail("mode_source.kind", f"mode_source.kind {kind!r} is not one of {list(MODE_SOURCES)}")
    normal_mode: dict[str, Any] = {"kind": kind}
    if isinstance(mode, dict):
        if mode.get("bulk_fc") is not None:
            normal_mode["bulk_fc"] = check.path(mode["bulk_fc"], "mode_source.bulk_fc", base)
        if mode.get("cutoff_ang") is not None:
            normal_mode["cutoff_ang"] = check.number(mode["cutoff_ang"], "mode_source.cutoff_ang", positive=True)
        if mode.get("model") is not None:
            normal_mode["model"] = check.text(mode["model"], "mode_source.model")
        if kind == "bulk_fill" and "bulk_fc" not in normal_mode:
            check.fail("mode_source.bulk_fc", "mode_source.kind 'bulk_fill' needs bulk_fc: the bulk IR calculation")
        if kind != "bulk_fill" and ("bulk_fc" in normal_mode or "cutoff_ang" in normal_mode):
            check.fail("mode_source", "bulk_fc and cutoff_ang belong to mode_source.kind 'bulk_fill'")
        if kind in ("mlip_fill", "whole_cell_model") and "model" not in normal_mode:
            check.fail("mode_source.model", f"mode_source.kind {kind!r} needs model")
        if kind in ("dft", "bulk_fill") and "model" in normal_mode:
            check.fail("mode_source.model", f"model does not apply to mode_source.kind {kind!r}")
    out["mode_source"] = normal_mode

    defects_raw = raw.get("defects") or []
    if not isinstance(defects_raw, list):
        check.fail("defects", "defects must be a list")
        defects_raw = []
    defects, names = [], set()
    for i, d in enumerate(defects_raw):
        where = f"defects[{i}]"
        d = check.mapping(d, where, _DEFECT, required=("name", "states"))
        name = check.text(d.get("name"), f"{where}.name")
        if name in names:
            check.fail(f"{where}.name", f"defect name {name!r} appears twice")
        names.add(name)
        states_raw = d.get("states") or []
        if not isinstance(states_raw, list) or not states_raw:
            check.fail(f"{where}.states", "states must be a non-empty list")
            states_raw = []
        states, charges = [], []
        for j, st in enumerate(states_raw):
            sw = f"{where}.states[{j}]"
            st = check.mapping(st, sw, _STATE)
            charge = st.get("charge")
            if charge is not None:
                charge = check.number(charge, f"{sw}.charge", integer=True)
                if st.get("charge_source") in (None, ""):
                    check.fail(f"{sw}.charge_source", "a supplied charge needs charge_source (who established it)",
                               "e.g. 'doped DefectEntry v_Cd_-2' or 'user'")
            else:
                unresolved.append({"field": f"{sw}.charge", "note": "unknown; read from the runs' NELECT if they have it"})
            if charge is not None and charge in charges:
                check.fail(f"{sw}.charge", f"{name} has two states with charge {charge}")
            charges.append(charge)
            state = {"charge": charge, "charge_source": st.get("charge_source")}
            for key in ("ir_dir", "born_from", "structure"):
                if st.get(key) is not None:
                    state[key] = check.path(st[key], f"{sw}.{key}", base)
            if "ir_dir" not in state and "structure" not in state:
                check.fail(sw, "a state needs ir_dir (a calculation) or structure (to plan one)")
            if st.get("setup") is not None:
                setup = check.mapping(st["setup"], f"{sw}.setup", _SETUP)
                normal_setup: dict[str, Any] = {}
                if setup.get("displace_within_ang") is not None:
                    normal_setup["displace_within_ang"] = check.number(setup["displace_within_ang"],
                                                                       f"{sw}.setup.displace_within_ang", positive=True)
                coords = setup.get("defect_frac_coords")
                if coords is not None:
                    if not (isinstance(coords, list) and len(coords) == 3):
                        check.fail(f"{sw}.setup.defect_frac_coords", "defect_frac_coords must be three numbers")
                    else:
                        normal_setup["defect_frac_coords"] = [check.number(c, f"{sw}.setup.defect_frac_coords")
                                                              for c in coords]
                if "displace_within_ang" in normal_setup and "defect_frac_coords" not in normal_setup:
                    check.fail(f"{sw}.setup", "displace_within_ang needs defect_frac_coords")
                if setup.get("with_epsilon") is not None:
                    if not isinstance(setup["with_epsilon"], bool):
                        check.fail(f"{sw}.setup.with_epsilon", "with_epsilon must be true or false")
                    normal_setup["with_epsilon"] = bool(setup["with_epsilon"])
                state["setup"] = normal_setup
            states.append(state)
        defect = {"name": name, "states": states, "concentration": None, "population": None}
        if d.get("concentration") is not None:
            c = check.mapping(d["concentration"], f"{where}.concentration", _CONCENTRATION, required=("value", "unit"))
            value = check.number(c.get("value"), f"{where}.concentration.value", positive=True) if "value" in c else None
            unit = c.get("unit")
            if unit not in CONCENTRATION_UNITS:
                check.fail(f"{where}.concentration.unit", f"unit {unit!r} is not supported",
                           "give cm^-3 (defects of this species per cm^3, all charge states); ppm and at.% need "
                           "a reference-site basis this version does not take")
            defect["concentration"] = {"value": value, "unit": unit, "source": c.get("source", "request")}
        if d.get("population") is not None:
            p = check.mapping(d["population"], f"{where}.population", _POPULATION, required=("kind",))
            pk = p.get("kind")
            pop: dict[str, Any] = {"kind": pk, "source": p.get("source", "request")}
            if pk == "single_charge_state":
                if "charge" not in p:
                    check.fail(f"{where}.population.charge", "single_charge_state needs charge")
                else:
                    pop["charge"] = check.number(p["charge"], f"{where}.population.charge", integer=True)
                if "levels_eV" in p or "fermi_level_eV" in p:
                    check.fail(f"{where}.population", "levels_eV and fermi_level_eV belong to kind 'transition_levels'")
            elif pk == "transition_levels":
                levels = p.get("levels_eV")
                if not isinstance(levels, dict) or not levels:
                    check.fail(f"{where}.population.levels_eV", "levels_eV must map q to the (q/q-1) level, eV")
                    levels = {}
                normal_levels = {}
                for q, e in levels.items():
                    try:
                        qi = int(q)
                    except (TypeError, ValueError):
                        check.fail(f"{where}.population.levels_eV", f"charge key {q!r} is not an integer")
                        continue
                    normal_levels[qi] = check.number(e, f"{where}.population.levels_eV.{q}")
                pop["levels_eV"] = normal_levels
                if "fermi_level_eV" not in p:
                    check.fail(f"{where}.population.fermi_level_eV", "transition_levels needs fermi_level_eV")
                else:
                    pop["fermi_level_eV"] = check.number(p["fermi_level_eV"], f"{where}.population.fermi_level_eV")
                if "charge" in p:
                    check.fail(f"{where}.population.charge", "charge belongs to kind 'single_charge_state'")
            else:
                check.fail(f"{where}.population.kind", f"population kind {pk!r} is not one of "
                           "['single_charge_state', 'transition_levels']",
                           "doped thermodynamics are used through 'spec sample' defects files directly")
            defect["population"] = pop
        defects.append(defect)
    out["defects"] = defects
    fermi = {d["population"].get("fermi_level_eV") for d in defects
             if d["population"] and d["population"]["kind"] == "transition_levels"}
    if len(fermi) > 1:
        check.fail("defects", "every transition_levels population must share one fermi_level_eV (one sample)")

    temperature = raw.get("temperature_K")
    if temperature is None:
        temperature = DEFAULTS["temperature_K"]
        defaults["temperature_K"] = temperature
    out["temperature_K"] = check.number(temperature, "temperature_K", positive=True)

    settings = raw.get("settings") or {}
    check.mapping(settings, "settings", _SETTINGS)
    normal_settings = {}
    for key in ("ir_linewidth_cm1", "drop_below_cm1", "detection_limit_relative", "max_dropped"):
        if isinstance(settings, dict) and settings.get(key) is not None:
            normal_settings[key] = check.number(settings[key], f"settings.{key}",
                                                positive=key != "drop_below_cm1", non_negative=True)
        else:
            normal_settings[key] = DEFAULTS[f"settings.{key}"]
            defaults[f"settings.{key}"] = normal_settings[key]
    out["settings"] = normal_settings

    limits = raw.get("limits") or {}
    check.mapping(limits, "limits", _LIMITS)
    if isinstance(limits, dict) and limits.get("max_model_force_evaluations") is not None:
        out["limits"] = {"max_model_force_evaluations": check.number(
            limits["max_model_force_evaluations"], "limits.max_model_force_evaluations", integer=True,
            non_negative=True)}
    else:
        out["limits"] = {"max_model_force_evaluations": 0}
        defaults["limits.max_model_force_evaluations"] = 0

    actions = raw.get("allowed_actions")
    if actions is None:
        actions = list(DEFAULTS["allowed_actions"])
        defaults["allowed_actions"] = actions
    if not isinstance(actions, list) or any(a not in ACTIONS for a in actions):
        check.fail("allowed_actions", f"allowed_actions must be a list drawn from {list(ACTIONS)}")
        actions = []
    out["allowed_actions"] = list(actions)
    out["output_dir"] = check.path(raw["output_dir"], "output_dir", base) if raw.get("output_dir") else None

    if check.problems:
        raise RequestError(check.problems)
    out["_defaults_applied"] = defaults
    out["_unresolved"] = unresolved
    return out


def load_request(source) -> tuple[dict, Path]:
    """``(raw request, base directory)`` from a path or a dict."""
    if isinstance(source, dict):
        return source, Path(".")
    path = Path(source)
    try:
        return json.loads(path.read_text()), path.resolve().parent
    except FileNotFoundError:
        raise RequestError([diagnostic("PATH_NOT_FOUND", f"request file {path} does not exist", field="request")])
    except json.JSONDecodeError as exc:
        raise RequestError([diagnostic("INVALID_REQUEST", f"request file {path} is not JSON: {exc}",
                                       field="request")]) from None
