"""``plan``: an ordered workflow from a request and its inspection, read-only.

Every step says what it reads and writes, whether it is local analysis, an
input preparation, an external calculation (handed off, never run here) or
a decision for the researcher, and what it costs *as far as that is known*:
an operation count with its source, never an invented wall time.
"""

from __future__ import annotations

from ._schema import Result, diagnostic

AGENT_OBSERVABLES = ("ir", "raman")
_WALL_TIME = "unknown: depends on the cell, functional and machine; not estimated here"

#: Upper bound on the extra force calls of the mlip filler's reciprocity
#: guard (``backends.mlip.check_conservative``: 6 pairs, two columns each,
#: two calls per column).
_GUARD_CALLS = 24


def _step(step_id, title, kind, *, depends_on=(), inputs=(), operation=None, parameters=None, artifacts=(),
          preconditions=(), checks=(), cost=None, permission="none: local, read-only", status="ready") -> dict:
    return {"id": step_id, "title": title, "kind": kind, "depends_on": list(depends_on), "inputs": list(inputs),
            "operation": operation, "parameters": parameters or {}, "expected_artifacts": list(artifacts),
            "preconditions": list(preconditions), "completion_checks": list(checks),
            "cost": cost or {"operations": 0, "unit": None, "source": "local analysis", "wall_time": "seconds"},
            "permission": permission, "status": status}


def state_label(defect_name: str, state: dict, index: int) -> str:
    """A stable identifier for one charge state of one defect."""
    value = (state.get("charge") or {}).get("value")
    if value is None:
        return f"{defect_name}_state{index}"
    return f"{defect_name}_q{'p' if value > 0 else 'm' if value < 0 else ''}{abs(value)}"


def donor_spin_note(state: dict, charge: int) -> str:
    """What a neutral-count donor of a charged state with a fixed moment
    needs: NUPDOWN of the neutral count's parity, or its spin channels are
    half-integers (the first NFPP donors, NELECT + 1 at the charged state's
    NUPDOWN). Empty when the moment is not fixed or not recorded."""
    spin = state.get("magnetic_state") or {}
    if spin.get("moment") != "fixed" or len(spin["nupdown"]) != 1 or len(spin["nelect"]) != 1:
        return ""
    m, n = spin["nupdown"][0], spin["nelect"][0]
    if not (isinstance(m, int) and isinstance(n, int)):
        return ""  # a fractional NUPDOWN or NELECT has no parity to state
    neutral = n + charge  # q = neutral count - NELECT
    if (neutral + m) % 2:
        either = " or ".join(str(x) for x in (m - 1, m + 1) if x >= 0)
        return (f" This state runs NELECT = {n} at NUPDOWN = {m}; at the neutral count ({neutral}) that NUPDOWN "
                f"gives half-integer spin channels, so the donor needs another: the neutral state's own, or {either}.")
    return (f" This state runs NELECT = {n} at NUPDOWN = {m}; a donor at the neutral count ({neutral}) needs a "
            "NUPDOWN of the same parity, the neutral state's own where it has one.")


def _model_trusted(model: str, trusted: set[str]) -> bool:
    from ..backends.mlip import KNOWN_MODELS

    return model in KNOWN_MODELS or model in trusted


def plan_request(request: dict, inspection: Result, trusted_models=()) -> Result:
    """The ``plan`` operation: ``inspection`` is ``inspect_request``'s result."""
    result = Result(operation="plan", request_id=request["request_id"], scientific_validity="not_assessed")
    result.extend(inspection.errors + inspection.missing_inputs + inspection.warnings)
    trusted = set(trusted_models)
    steps, decisions, external = [], [], []
    observables = request["observables"]
    supported = [o for o in observables if o in AGENT_OBSERVABLES]
    for name in observables:
        if name not in AGENT_OBSERVABLES:
            result.add(diagnostic(
                "UNSUPPORTED_TECHNIQUE", f"the agent interface has no plan for {name!r} in this version; its own "
                f"'spec {name}' commands exist (spec agent capabilities)", field="observables", severity="error",
                remedy="use the technique's CLI directly, or export a capability-gap record ('spec agent gap')"))
    data = inspection.data
    mode = request["mode_source"]
    ref = data.get("reference") or {}
    analyse_inputs = []

    # Model routes: trust and evaluation budget, before anything else.
    model_calls = 0
    if mode["kind"] in ("mlip_fill", "whole_cell_model"):
        if not _model_trusted(mode["model"], trusted):
            result.add(diagnostic(
                "UNTRUSTED_MODEL", f"mode_source.model {mode['model']!r} is not a known model name and is not in "
                "the trusted configuration; a request cannot make this package import or load arbitrary code",
                field="mode_source.model", severity="error",
                remedy="name a known model (spec agent capabilities), or list it in a trusted-models file passed "
                       "with --trusted-models"))
        result.add(diagnostic("UNVALIDATED_MODEL", "no validation record is supplied for this model: any spectrum "
                              "from it is exploratory (validated: false)", field="mode_source.model",
                              severity="warning", blocks_interpretation=False,
                              remedy="validate it with 'spec ir mlip-validate' on held-out DFT"))

    for i, defect in enumerate(data["defects"]):
        for j, state in enumerate(defect["states"]):
            label = state_label(defect["name"], state, j)
            where = f"defects[{i}].states[{j}]"
            req_state = request["defects"][i]["states"][j]
            ir = state.get("ir")
            ready = True
            born_missing = False  # blocks IR intensities only; the frequencies need forces alone
            no_born_because = "no Born charges: no LEPSILON output, no born_from"
            if ir is None and state.get("structure"):
                setup = req_state.get("setup") or {}
                count = state["planned_force_runs"]
                steps.append(_step(
                    f"prepare_ir_{label}", f"write the IR inputs of {defect['name']} ({where})", "prepare_inputs",
                    inputs=[req_state["structure"]], operation="spec agent prepare (ir.generate_ir_calculation)",
                    parameters=setup, artifacts=["phonon_displacements/disp-*/{POSCAR,INCAR,KPOINTS}",
                                                 "born_charges/", "ir_manifest.yaml or partial_hessian.yaml"],
                    cost={"operations": 0, "unit": None, "source": "writes files only", "wall_time": "seconds"},
                    permission="allowed_actions must include 'prepare'"))
                external.append({"step": f"run_ir_{label}", "statics": count["statics"] + 1,
                                 "count_source": count["count_source"] + " + one LEPSILON run"})
                steps.append(_step(
                    f"run_ir_{label}", f"run VASP for {defect['name']} (external)", "external_calculation",
                    depends_on=[f"prepare_ir_{label}"], operation="external: VASP on your compute host",
                    cost={"operations": count["statics"] + 1, "unit": "VASP statics",
                          "source": count["count_source"] + " + one LEPSILON", "wall_time": _WALL_TIME},
                    checks=["every disp-*/vasprun.xml exists and converged (NELM not reached)",
                            "NELECT of every run gives the intended charge state"],
                    permission="researcher approval: new external compute", status="awaiting_external_results"))
                ready = False
            elif ir is not None and ir.get("exists") and ir.get("layout"):
                runs = ir["force_runs"]
                if runs["missing_count"]:
                    steps.append(_step(
                        f"run_ir_{label}", f"finish the force runs of {defect['name']} (external)",
                        "external_calculation", inputs=runs["missing"], operation="external: VASP",
                        cost={"operations": runs["missing_count"], "unit": "VASP statics",
                              "source": runs["count_source"], "wall_time": _WALL_TIME},
                        checks=["vasprun.xml in every listed directory"],
                        permission="researcher approval: new external compute", status="awaiting_external_results"))
                    external.append({"step": f"run_ir_{label}", "statics": runs["missing_count"],
                                     "count_source": runs["count_source"], "directories": runs["missing"]})
                    ready = False
                if not ir["born_charges"]["present"] and not req_state.get("born_from"):
                    steps.append(_step(
                        f"run_born_{label}", f"run the LEPSILON (Born charge) calculation of {defect['name']}",
                        "external_calculation", operation="external: VASP LEPSILON",
                        cost={"operations": 1, "unit": "VASP LEPSILON runs", "source": "one per cell",
                              "wall_time": _WALL_TIME},
                        permission="researcher approval: new external compute", status="awaiting_external_results"))
                    born_missing = True
            else:
                ready = False
            charge = state["charge"]
            if charge.get("status") in ("unknown", "conflict"):
                decisions.append({"id": f"charge_{label}", "question": f"What is the charge state of {where}?",
                                  "why": "it decides the donor, the population mapping and the model check; "
                                         "unknown is never taken as neutral",
                                  "options": ["supply charge and charge_source", "rerun with NELECT recorded"]})
                ready = False
            if charge.get("value") not in (None, 0) and not req_state.get("born_from"):
                # Not a recommendation: whether the neutral cell has a gap is
                # unknown until it runs, and for the NFPP dopants none did.
                decisions.append({"id": f"donor_{label}", "question": f"Where should the IR intensities of "
                                  f"{defect['name']} q = {charge['value']:+d} get their Born charges?",
                                  "why": "a charged cell's own LEPSILON response is ill defined. A donor (the same "
                                         "cell at the neutral count, one LEPSILON run) helps only if that neutral "
                                         "cell has a gap, which is not known before it runs; a donor without one is "
                                         "refused." + donor_spin_note(state, charge["value"]),
                                  "options": ["add born_from: a neutral-count donor with a gap (1 LEPSILON)",
                                              "accept the own-response approximation (recorded)",
                                              "frequencies only: no IR intensities"]})
            donor = state.get("born_from") or {}
            if donor.get("has_gap") is False:
                born_missing = True
                no_born_because = "the Born-charge donor has no gap"
                decisions.append({"id": f"donor_{label}", "question": f"The Born-charge donor of {defect['name']} "
                                  f"({where}) has no gap: replace it, or keep the frequencies only?",
                                  "why": "Born charges are a linear response, which needs a gap, so this donor "
                                         "gives no IR intensities; the frequencies need forces alone and are "
                                         "given either way." + (donor_spin_note(state, charge["value"])
                                                                if charge.get("value") else ""),
                                  "options": ["born_from: a donor at another NUPDOWN that has a gap (1 LEPSILON)",
                                              "frequencies only: no IR intensities"]})
            if ir is not None and ir.get("layout") == "partial_hessian" and mode["kind"] == "dft":
                decisions.append({"id": f"filler_{label}", "question": f"How should the atoms outside R of "
                                  f"{defect['name']} be described?",
                                  "why": "a clamped partial Hessian gives local modes only, and cannot be mixed at "
                                         "a concentration (it has no host modes to subtract)",
                                  "options": ["bulk_fill (bulk force constants; needs bulk_fc)",
                                              "mlip_fill (a trusted, preferably validated potential)",
                                              "keep clamped: local-mode frequencies only, no sample spectrum"]})
            if ir is not None and ir.get("structure") and mode["kind"] in ("mlip_fill", "whole_cell_model"):
                atoms = ir["structure"]["atoms"]
                if mode["kind"] == "whole_cell_model":
                    calls = 6 * atoms + 1
                else:
                    outside = atoms - ((ir.get("partial_hessian") or {}).get("displaced_atoms") or 0)
                    calls = 6 * outside + 1 + _GUARD_CALLS
                model_calls += calls
            if ready:
                analyse_inputs.append(label)
            steps.append(_step(
                f"analyse_ir_{label}", f"IR of {defect['name']} ({where})", "local_analysis",
                depends_on=[s["id"] for s in steps if s["id"].endswith(label) and s["kind"] != "local_analysis"],
                inputs=[req_state.get("ir_dir")], operation="spec agent analyse (ir.gamma_point_ir_spectrum)",
                parameters={"mode_source": mode, "born_from": req_state.get("born_from"),
                            "drop_below_cm1": request["settings"]["drop_below_cm1"]},
                artifacts=[f"spectra/ir_{label}.json"],
                checks=["eps_ion/Born sum diagnostics recorded", "imaginary modes reported, not hidden"],
                permission="allowed_actions must include 'analyse'",
                status="ready" if ready and not born_missing else "awaiting_inputs"))
            if ready and born_missing:
                steps.append(_step(
                    f"analyse_modes_{label}", f"Gamma-point mode frequencies of {defect['name']} ({where}), "
                    "without IR intensities", "local_analysis", inputs=[req_state.get("ir_dir")],
                    operation="spec agent analyse (ir.gamma_modes)",
                    parameters={"mode_source": mode, "drop_below_cm1": request["settings"]["drop_below_cm1"],
                                "intensities_missing_because": no_born_because},
                    artifacts=[f"modes/modes_{label}.json"],
                    checks=["imaginary modes reported, not hidden", f"no IR intensities ({no_born_because})"],
                    permission="allowed_actions must include 'analyse'"))

    if model_calls:
        limit = request["limits"]["max_model_force_evaluations"]
        cost = {"operations": model_calls, "unit": "model force evaluations",
                "source": "6 per atom the model describes, +1 residual, +guard calls (upper bound)",
                "wall_time": "unknown: depends on the model and machine"}
        steps.append(_step("model_force_constants", "force constants from the model", "local_analysis",
                           operation=f"{mode['kind']} via the package's own route", cost=cost,
                           permission="limits.max_model_force_evaluations", status="ready"))
        if model_calls > limit:
            result.add(diagnostic(
                "MODEL_EVALUATION_LIMIT", f"this route needs up to {model_calls} model force evaluations and the "
                f"request allows {limit}", field="limits.max_model_force_evaluations", severity="error",
                remedy=f"raise limits.max_model_force_evaluations to at least {model_calls}, or use mode_source dft"))

    # The sample at real concentrations.
    sample_ok = "ir" in supported and bool(data["defects"])
    for i, defect in enumerate(data["defects"] if "ir" in supported else []):
        if defect["concentration"] is None:
            result.add(diagnostic("MISSING_CONCENTRATION", f"{defect['name']} has no concentration: the sample "
                                  "spectrum cannot be built", field=f"defects[{i}].concentration", severity="warning",
                                  blocks_interpretation=False, remedy="give concentration: {value, unit: cm^-3}"))
            sample_ok = False
        if defect["population"] is None:
            result.add(diagnostic("MISSING_POPULATION", f"{defect['name']} has no charge-state population",
                                  field=f"defects[{i}].population", severity="warning", blocks_interpretation=False,
                                  remedy="give population: single_charge_state or transition_levels"))
            sample_ok = False
        for state in defect["states"]:
            if state["charge"].get("value") is None:
                sample_ok = False
            if (state.get("ir") or {}).get("layout") == "partial_hessian" and mode["kind"] == "dft":
                sample_ok = False
                result.add(diagnostic("PARTIAL_HESSIAN_NEEDS_FILLER", f"{defect['name']}: a clamped partial Hessian "
                                      "cannot be mixed at a concentration", field="mode_source.kind",
                                      severity="warning", blocks_interpretation=False,
                                      remedy="mode_source.kind bulk_fill (with bulk_fc) or mlip_fill"))
    if not ref or any(s["status"] != "ready" for s in steps if s["id"].startswith("analyse_ir_")):
        sample_ok = False
    if "ir" in supported:
        detection = request["settings"]["detection_limit_relative"]
        steps.append(_step(
            "sample_ir", "IR of the sample at the given concentrations (spec sample)", "local_analysis",
            depends_on=[s["id"] for s in steps if s["id"].startswith("analyse_ir_")],
            operation="sample.sample_from_file('ir', ...)",
            parameters={"linewidth_cm1": request["settings"]["ir_linewidth_cm1"],
                        "temperature_K": request["temperature_K"], "detection_limit_relative": detection},
            artifacts=["spectra/sample_ir.json", "spectra/bulk_ir.json", "figures/sample_ir.png"],
            checks=["N V_cell <= 1 (refused otherwise)", "overlap probability recorded"],
            permission="allowed_actions must include 'analyse'", status="ready" if sample_ok else "awaiting_inputs"))
        if detection is None:
            result.add(diagnostic("DETECTABILITY_UNRESOLVED", "no detection limit given: the defect signal's size is "
                                  "reported, and whether it can be measured is left unresolved",
                                  field="settings.detection_limit_relative", severity="info",
                                  blocks_interpretation=False))

    if "raman" in supported:
        _plan_raman(request, data, steps, decisions, result)

    # A report renders what analyse saved, so it is ready only when some
    # analysis can run now: a partial one is reported as partial, nothing
    # is not reported at all.
    analyses = [s for s in steps if s["kind"] == "local_analysis"]
    steps.append(_step("report", "researcher report from the saved result", "report",
                       depends_on=[s["id"] for s in analyses],
                       operation="spec agent report", artifacts=["summary.md", "figures/*.png", "result.json"],
                       permission="none: renders a saved result",
                       status="ready" if any(s["status"] == "ready" for s in analyses) else "awaiting_inputs"))

    if not supported:
        result.status = "unsupported"
    elif result.blocked:
        result.status = "blocked"
    elif any(s["status"] != "ready" for s in steps) or decisions:
        result.status = "partial"
    else:
        result.status = "complete"
    result.data = {"request": {k: v for k, v in request.items()}, "steps": steps, "decisions": decisions,
                   "external_handoff": external,
                   "now": [s["id"] for s in steps if s["status"] == "ready" and s["kind"] in ("local_analysis", "report")],
                   "inspection": data}
    result.next_actions = _next_actions(result, request)
    result.provenance = {"read_only": True, "derived_from": "inspect", "trusted_models": sorted(trusted)}
    return result


def _plan_raman(request: dict, data: dict, steps: list, decisions: list, result: Result) -> None:
    ref = data.get("reference") or {}
    mode = request["mode_source"]
    for i, defect in enumerate(data["defects"]):
        for j, state in enumerate(defect["states"]):
            ir = state.get("ir") or {}
            label = state_label(defect["name"], state, j)
            eps = ir.get("with_epsilon")
            moves_outer = ir.get("layout") == "partial_hessian" and mode["kind"] != "dft"
            if eps is True:
                needs_bulk = moves_outer and ref.get("with_epsilon") is not True
                if needs_bulk:
                    result.add(diagnostic(
                        "MISSING_DIELECTRIC_DERIVATIVES", f"{defect['name']}: the hybrid modes move atoms outside R, "
                        "whose d(eps)/du the displacement runs do not give; the reference must be set up "
                        "--with-epsilon to supply bulk tensors", field="reference.ir_dir", severity="warning",
                        blocks_interpretation=False))
                steps.append(_step(
                    f"analyse_raman_{label}", f"Raman of {defect['name']} from the IR runs' atomic tensors",
                    "local_analysis", depends_on=[f"analyse_ir_{label}"],
                    operation="atomic_raman.atomic_raman_spectrum",
                    parameters={"bulk_tensors": ref.get("path") if moves_outer else None},
                    artifacts=[f"spectra/raman_{label}.json"],
                    checks=["Raman sum rule recorded", "signal-to-noise of the eps differences recorded"],
                    permission="allowed_actions must include 'analyse'",
                    status="awaiting_inputs" if needs_bulk else "ready"))
                continue
            if eps is None:
                result.add(diagnostic(
                    "EPSILON_RUNS_UNKNOWN", f"{defect['name']}: no setup manifest says whether the IR runs computed "
                    "eps, so Raman reuse cannot be established from the files", field=f"defects[{i}].states[{j}]",
                    severity="warning", blocks_interpretation=False))
            else:
                result.add(diagnostic(
                    "MISSING_DIELECTRIC_DERIVATIVES", f"{defect['name']}: the IR runs computed forces only; their "
                    "modes can be reused for Raman, their dielectric derivatives do not exist",
                    field=f"defects[{i}].states[{j}]", severity="warning", blocks_interpretation=False))
            statics = (ir.get("force_runs") or {}).get("expected")
            decisions.append({
                "id": f"raman_route_{label}",
                "question": f"Which Raman route for {defect['name']}?",
                "why": "the existing IR runs give the modes; the Raman response needs dielectric data they lack",
                "options": [
                    f"rerun the IR statics --with-epsilon: {statics} statics, each with a LEPSILON "
                    "(count from the existing calculation)" if statics else "rerun the IR statics --with-epsilon",
                    "per-mode Raman (spec raman setup): 2 eps runs per selected mode; the count depends on the "
                    "frequency window you choose",
                    "projection onto bulk Raman tensors (needs a bulk --with-epsilon calculation; poorly projected "
                    "modes are left out)",
                ]})


def _next_actions(result: Result, request: dict) -> list[dict]:
    actions = []
    if result.status == "unsupported" or any(d["code"] == "UNSUPPORTED_TECHNIQUE" for d in result.errors):
        actions.append({"action": "spec agent gap --request REQUEST --output-dir gaps --json",
                        "why": "record what is unsupported as a local development handoff"})
    if result.status == "blocked":
        actions.append({"action": "fix the errors listed, then plan again", "why": "a blocking problem was found"})
        return actions
    if result.data["now"] and "analyse" in request["allowed_actions"]:
        actions.append({"action": "spec agent analyse --request REQUEST --output-dir RESULTS --json",
                        "why": f"ready now: {', '.join(result.data['now'])}"})
    elif result.data["now"]:
        actions.append({"action": "add 'analyse' to allowed_actions", "why": "steps are ready but not authorised"})
    if result.data["external_handoff"]:
        actions.append({"action": "spec agent prepare --plan PLAN --output-dir PREPARED --json",
                        "why": "write the external-run handoff (and any new inputs); runs nothing"})
    for decision in result.data["decisions"]:
        actions.append({"action": f"ask the researcher: {decision['question']}", "why": decision["why"]})
    return actions
