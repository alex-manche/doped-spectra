"""A deterministic interface for AI agents (and scripts) over doped-spectra.

Every operation returns the same JSON envelope (``_schema.Result``); the
``spec agent ...`` commands print exactly that envelope and nothing else on
stdout. No LLM, API key or service is involved: the free-text ``question``
of a request is carried as context for the report and never parsed.

    from doped_spectra import agent

    agent.capabilities()
    agent.inspect("request.json")
    agent.plan("request.json")
    agent.prepare("plan.json", "prepared/")
    agent.analyse("request.json", "results/")
    agent.report("results/result.json", "report/")
    agent.gap("request.json", "gaps/")

Each returns the envelope as a dict; ``agent.run(operation, ...)`` is the
one dispatcher both these functions and the CLI use. See docs/agent.md.

Trust: a request may name a model only from ``backends.mlip.KNOWN_MODELS``.
Anything else -- a file, or ``module:function`` -- must be listed in
``trusted_models``, which comes from the caller (the CLI's
``--trusted-models FILE``), never from the request.
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path

from ._schema import (
    DIAGNOSTIC_CODES,
    EXIT_CODES,
    SCHEMA_VERSION,
    RequestError,
    Result,
    diagnostic,
    load_request,
    to_json,
    validate_request,
)

__all__ = ["SCHEMA_VERSION", "DIAGNOSTIC_CODES", "EXIT_CODES", "run", "capabilities", "inspect", "plan", "prepare",
           "analyse", "report", "gap", "validate_request", "load_trusted_models", "to_json"]

OPERATIONS = ("capabilities", "inspect", "plan", "prepare", "analyse", "report", "gap")


def load_trusted_models(path) -> list[str]:
    """The trusted model specs of a configuration file:
    ``{"trusted_models": ["path/to/model.model", "module:function"]}``."""
    data = json.loads(Path(path).read_text())
    models = data.get("trusted_models") if isinstance(data, dict) else None
    if not isinstance(models, list) or not all(isinstance(m, str) for m in models) or set(data) - {"trusted_models"}:
        raise RequestError([diagnostic("INVALID_REQUEST", f"{path}: expected {{\"trusted_models\": [\"...\"]}}",
                                       field="trusted_models")])
    return models


def _request(source):
    raw, base = load_request(source)
    return validate_request(raw, base)


def _run(operation: str, *, request=None, plan=None, result=None, output_dir=None, trusted_models=()) -> Result:
    from ._analyse import analyse_request
    from ._capabilities import capabilities as describe
    from ._inspect import inspect_request
    from ._plan import plan_request
    from ._prepare import capability_gap, prepare_plan
    from ._report import report_result

    if operation == "capabilities":
        out = Result(operation="capabilities", scientific_validity="not_applicable", data=describe())
        return out
    if operation == "report":
        return report_result(result, output_dir)
    if operation == "prepare":
        saved = plan if isinstance(plan, dict) else json.loads(Path(plan).read_text())
        return prepare_plan(saved, output_dir)
    normalised = _request(request)
    inspection = inspect_request(normalised)
    if operation == "inspect":
        return inspection
    planned = plan_request(normalised, inspection, trusted_models)
    if operation == "plan":
        return planned
    if operation == "gap":
        return capability_gap(normalised, planned, output_dir)
    if operation == "analyse":
        output = output_dir or normalised.get("output_dir")
        if output is None:
            raise RequestError([diagnostic("INVALID_REQUEST", "analyse needs an output directory",
                                           field="output_dir", remedy="--output-dir DIR, or output_dir in the request")])
        return analyse_request(normalised, planned, output, trusted={m: m for m in trusted_models})
    raise ValueError(f"unknown operation {operation!r}")


def run(operation: str, **kwargs) -> dict:
    """Run one operation; always returns the result envelope as a dict,
    including for a malformed request (``status: invalid``) or an
    unexpected failure (``status: error``, with the traceback in the
    diagnostic's details rather than on the screen)."""
    if operation not in OPERATIONS:
        out = Result(operation=str(operation), status="invalid", scientific_validity="not_applicable")
        out.add(diagnostic("INVALID_REQUEST", f"unknown operation {operation!r}", remedy=f"one of {list(OPERATIONS)}"))
        return out.as_dict()
    try:
        return _run(operation, **kwargs).as_dict()
    except RequestError as exc:
        out = Result(operation=operation, status="invalid", scientific_validity="not_applicable")
        out.extend(exc.diagnostics)
        return out.as_dict()
    except Exception as exc:  # noqa: BLE001 -- the envelope boundary: reported, never swallowed silently
        out = Result(operation=operation, status="error", scientific_validity="not_applicable")
        out.add(diagnostic("INTERNAL_ERROR", f"{type(exc).__name__}: {exc}",
                           details={"traceback": traceback.format_exc()},
                           remedy="export a capability-gap record or report the reproducer"))
        return out.as_dict()


def capabilities() -> dict:
    return run("capabilities")


def inspect(request) -> dict:
    return run("inspect", request=request)


def plan(request, trusted_models=()) -> dict:
    return run("plan", request=request, trusted_models=tuple(trusted_models))


def prepare(plan, output_dir) -> dict:
    return run("prepare", plan=plan, output_dir=output_dir)


def analyse(request, output_dir=None, trusted_models=()) -> dict:
    return run("analyse", request=request, output_dir=output_dir, trusted_models=tuple(trusted_models))


def report(result, output_dir) -> dict:
    return run("report", result=result, output_dir=output_dir)


def gap(request, output_dir, trusted_models=()) -> dict:
    return run("gap", request=request, output_dir=output_dir, trusted_models=tuple(trusted_models))
