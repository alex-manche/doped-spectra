"""``prepare`` and ``gap``: files written for someone else to act on.

``prepare`` writes, into a new directory: the VASP inputs of any IR
calculation the plan needs and the request supplied a structure for
(``ir.generate_ir_calculation``, unchanged), and an external-run handoff
saying which directories to run, how many statics, and what to check after.
It runs no engine and submits nothing; a directory of inputs is not a
running calculation, and the handoff says so.

``gap`` writes a local capability-gap record for a developer. It opens no
issue, sends nothing, edits no code and marks nothing implemented.
"""

from __future__ import annotations

from pathlib import Path

from ._analyse import require_new_output, sha256_file
from ._schema import DIAGNOSTIC_CODES, Result, diagnostic, to_json


def prepare_plan(plan: dict, output_dir) -> Result:
    """The ``prepare`` operation on a saved plan (``plan.as_dict()``)."""
    from pymatgen.core import Structure

    from .. import ir

    output_dir = Path(output_dir).resolve()
    request = (plan.get("data") or {}).get("request") or {}
    result = Result(operation="prepare", request_id=plan.get("request_id"), scientific_validity="not_applicable")
    if plan.get("operation") != "plan":
        result.add(diagnostic("INVALID_REQUEST", "prepare takes a plan result ('spec agent plan')", field="plan"))
        result.status = "invalid"
        return result
    if "prepare" not in (request.get("allowed_actions") or []):
        result.add(diagnostic("ACTION_NOT_ALLOWED", "the plan's request does not allow 'prepare'",
                              field="allowed_actions", remedy="add 'prepare' to allowed_actions and plan again"))
    if plan.get("status") in ("blocked", "unsupported"):
        result.add(diagnostic("SCIENTIFIC_GUARD", f"the plan is {plan['status']}; nothing is prepared from it",
                              field="plan"))
    result.extend(require_new_output(output_dir, "prepare"))
    if result.blocked:
        result.status = "blocked"
        return result
    output_dir.mkdir(parents=True, exist_ok=True)
    steps = plan["data"]["steps"]
    written, handoff = [], []
    new_dirs: dict[str, list[str]] = {}  # run step -> the directories its prepare step wrote
    for step in steps:
        if step["kind"] == "prepare_inputs":
            structure = Structure.from_file(step["inputs"][0])
            setup = step["parameters"]
            target = output_dir / step["id"].replace("prepare_ir_", "ir_")
            info = ir.generate_ir_calculation(
                structure, target, displace_within=setup.get("displace_within_ang"),
                defect_frac_coords=setup.get("defect_frac_coords"), with_epsilon=bool(setup.get("with_epsilon")))
            written.append({"step": step["id"], "directory": str(target),
                            "statics": len(info.get("displacement_dirs") or [])})
            new_dirs[step["id"].replace("prepare_ir_", "run_ir_")] = (
                [str(d) for d in info.get("displacement_dirs") or []]
                + ([str(info["born_charges_dir"])] if info.get("born_charges_dir") else []))
            result.add(diagnostic("AWAITING_EXTERNAL_RESULTS", f"{target}: inputs written; no calculation has run",
                                  step=step["id"], severity="info", blocks_interpretation=False))
        if step["kind"] == "external_calculation":
            handoff.append({"step": step["id"], "title": step["title"],
                            "directories": step["inputs"] or new_dirs.get(step["id"], []),
                            "operations": step["cost"]["operations"], "unit": step["cost"]["unit"],
                            "count_source": step["cost"]["source"], "wall_time": step["cost"]["wall_time"],
                            "after_the_run": step["completion_checks"], "state": "awaiting_external_results",
                            "permission": step["permission"]})
    lines = ["# External calculations to run", "",
             "Nothing here has been run or submitted. An input directory existing does not mean a calculation is",
             "running. Run these on your compute host, then run 'spec agent inspect' again.", ""]
    for item in handoff:
        lines.append(f"## {item['title']}")
        lines.append(f"- {item['operations']} {item['unit']} ({item['count_source']}); wall time: {item['wall_time']}")
        for d in item["directories"]:
            lines.append(f"- `{d}`")
        for check in item["after_the_run"]:
            lines.append(f"- check: {check}")
        lines.append("")
    (output_dir / "external_runs.md").write_text("\n".join(lines))
    (output_dir / "external_runs.json").write_text(to_json(handoff))
    result.data = {"written": written, "external_runs": handoff, "executed": False}
    result.artifacts = [{"id": "P-handoff", "path": "external_runs.json", "kind": "handoff",
                         "sha256": sha256_file(output_dir / "external_runs.json")},
                        {"id": "P-handoff-md", "path": "external_runs.md", "kind": "handoff",
                         "sha256": sha256_file(output_dir / "external_runs.md")}]
    result.status = "complete"
    result.next_actions = [{"action": "run the listed calculations on your compute host (outside this package)",
                            "why": "the plan's remaining steps need their output"},
                           {"action": "spec agent inspect --request REQUEST --json", "why": "after the runs finish"}]
    return result


#: Which modules a developer would touch for each diagnostic, where known.
_AFFECTED = {
    "UNSUPPORTED_TECHNIQUE": ["doped_spectra/agent/_plan.py", "doped_spectra/agent/_analyse.py",
                              "doped_spectra/agent/_capabilities.py (TECHNIQUE_FAMILIES)"],
    "UNSUPPORTED_COMBINATION": ["doped_spectra/sample.py", "doped_spectra/agent/_analyse.py"],
    "UNSUPPORTED_SAMPLE_WORKFLOW": ["doped_spectra/sample.py"],
    "UNVALIDATED_MODEL": ["doped_spectra/backends/mlip.py (validate_model)", "docs/validation_protocols.md"],
    "CONFLICTING_RUN_CHARGES": ["doped_spectra/_model_checks.py"],
    "INTERNAL_ERROR": ["see the traceback in the diagnostic's details"],
}

_ACCEPTANCE = {
    "UNSUPPORTED_TECHNIQUE": ["'spec agent capabilities' lists the new agent action as implemented",
                              "inspect/plan/analyse return structured diagnostics for the technique's missing inputs",
                              "an end-to-end test on a stored or analytical fixture"],
    "UNSUPPORTED_COMBINATION": ["the combination either runs through the package's own guards or is refused with "
                                "a documented reason", "a regression test for both outcomes"],
    "UNVALIDATED_MODEL": ["a validation record of the same weights, within the requested charge state and species"],
    "INTERNAL_ERROR": ["the reproducer runs without an exception, or fails with a documented diagnostic"],
}


def capability_gap(request: dict, plan: Result | dict, output_dir) -> Result:
    """The ``gap`` operation: a local development handoff from a plan."""
    from ._capabilities import TECHNIQUE_FAMILIES

    plan = plan.as_dict() if isinstance(plan, Result) else plan
    output_dir = Path(output_dir).resolve()
    result = Result(operation="gap", request_id=request.get("request_id"), scientific_validity="not_applicable")
    result.extend(require_new_output(output_dir, "gap"))
    if result.blocked:
        result.status = "blocked"
        return result
    diagnostics = plan.get("errors", []) + plan.get("missing_inputs", []) + plan.get("warnings", [])
    by_kind: dict[str, list] = {}
    for d in diagnostics:
        by_kind.setdefault(d["kind"], []).append({k: d[k] for k in ("code", "severity", "field", "message", "remedy")})
    requested = request.get("observables") or []
    codes = sorted({d["code"] for d in diagnostics})
    record = {
        "schema": "doped-spectra.agent.capability_gap", "schema_version": "1",
        "request_id": request.get("request_id"),
        "researcher_objective": request.get("question"),
        "requested_capability": {"observables": requested, "mode_source": request.get("mode_source")},
        "current_behaviour": {name: TECHNIQUE_FAMILIES.get(name, {}).get("agent") or "capabilities_only"
                              for name in requested},
        "why_not_satisfied": by_kind,
        "classification": {kind: [d["code"] for d in items] for kind, items in by_kind.items()},
        "classification_meaning": {
            "missing_user_input": "the request or its files lack something the researcher can supply",
            "missing_dependency": "a Python package is not installed",
            "unsupported_method": "the science is not implemented as requested",
            "implementation_bug": "doped-spectra misbehaved; needs a fix",
            "unvalidated_method": "implemented, without validation for this use",
            "new_feature": "a capability this version does not have",
        },
        "reproducer": {"request": {k: v for k, v in request.items() if not k.startswith("_")},
                       "command": "spec agent plan --request request.json --json"},
        "diagnostic_codes": codes,
        "proposed_acceptance_criteria": sorted({c for code in codes for c in _ACCEPTANCE.get(code, [])}),
        "scientific_validation_required": [
            "a comparison against an authentic calculation or measurement for the stated scope",
            "docs/validation_protocols.md updated with the protocol and its status"],
        "affected_modules": sorted({m for code in codes for m in _AFFECTED.get(code, [])}),
        "actions_taken": "none: no issue opened, no message sent, no code edited, no capability marked implemented",
        "review": "a developer implements and tests the change; a human reviews the scientific conclusions and release",
    }
    unknown = [c for c in codes if c not in DIAGNOSTIC_CODES]
    if unknown:
        raise KeyError(f"undocumented codes {unknown}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "capability_gap.json").write_text(to_json(record))
    md = [f"# Capability gap: {request.get('request_id')}", "", f"Objective: {request.get('question') or '(none given)'}",
          "", f"Requested: {', '.join(requested)}; mode source {(request.get('mode_source') or {}).get('kind')}", "",
          "## Why the current routes do not satisfy it", ""]
    for kind, items in by_kind.items():
        md.append(f"### {kind}")
        md += [f"- {d['code']}: {d['message']}" for d in items]
        md.append("")
    md += ["## Proposed acceptance criteria", ""] + [f"- {c}" for c in record["proposed_acceptance_criteria"]] + [
        "", "## Scientific validation required", ""] + [f"- {c}" for c in record["scientific_validation_required"]] + [
        "", f"Actions taken: {record['actions_taken']}.", ""]
    (output_dir / "capability_gap.md").write_text("\n".join(md))
    result.data = record
    result.artifacts = [{"id": "G-record", "path": "capability_gap.json", "kind": "capability_gap",
                         "sha256": sha256_file(output_dir / "capability_gap.json")},
                        {"id": "G-summary", "path": "capability_gap.md", "kind": "capability_gap",
                         "sha256": sha256_file(output_dir / "capability_gap.md")}]
    result.status = "complete"
    return result
