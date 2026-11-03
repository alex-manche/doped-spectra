"""Capability discovery: every technique family, what the agent interface
can do for each, and every IR/Raman route with three separate answers --
implementation, availability here, and evidence.

Built from the package's own registries (``backends._CAPABILITIES``,
``backends.ROUTES``, ``sample.TECHNIQUES``/``NOT_A_SAMPLE_SUM``), so it
cannot drift into a second table. Only ``TECHNIQUE_FAMILIES`` is new: the
agent actions per family, which nothing else records.
"""

from __future__ import annotations

import importlib.util

from ._schema import ACTIONS, DIAGNOSTIC_CODES, MODE_SOURCES, SCHEMA_VERSION, STATUSES, VALIDITY

#: Agent actions per technique family. "implemented" means the agent
#: operation exists and is tested; "capabilities_only" means the family is
#: described here and usable through its own ``spec`` commands, but the
#: agent cannot inspect, plan or analyse it yet.
TECHNIQUE_FAMILIES = {
    "ir": {"commands": ["spec ir setup", "spec ir parse", "spec ir plot", "spec sample --technique ir"],
           "agent": {"inspect": "implemented", "plan": "implemented", "prepare": "implemented",
                     "analyse": "implemented", "report": "implemented"},
           "notes": "Conventional, partial, hybrid (bulk or MLIP filler) and whole-cell-model modes; DFT Born "
                    "charges (own or a neutral donor); sample spectra in absolute units (cm^2 per defect)."},
    "raman": {"commands": ["spec raman setup", "spec raman parse", "spec sample --technique raman"],
              "agent": {"inspect": "implemented", "plan": "implemented", "prepare": "not_implemented",
                        "analyse": "partial", "report": "implemented"},
              "notes": "The agent inspects whether IR runs can be reused and plans the Raman route; it analyses "
                       "only the atomic-tensor route (IR runs set up --with-epsilon). Per-mode, projection and "
                       "tensor-model Raman are CLI-only. Activities are relative, never absolute cross-sections."},
    "nmr": {"commands": ["spec nmr setup", "spec nmr parse"], "agent": {}, "notes": "Shielding, EFG, paramagnetic."},
    "xps": {"commands": ["spec xps setup", "spec xps parse"], "agent": {},
            "notes": "Core-level shifts, not absolute binding energies; charged cells need an alignment."},
    "xas": {"commands": ["spec xas setup", "spec xanes setup", "spec exafs setup", "spec xas parse"], "agent": {},
            "notes": "VASP core hole, FEFF clusters (neutral) or GPAW K edge (closed shell, neutral)."},
    "optical": {"commands": ["spec optical setup", "spec optical parse", "spec optical das"], "agent": {},
                "notes": "UV-Vis/EELS, independent-particle response; no excitons."},
    "photoemission": {"commands": ["spec photoemission setup", "spec photoemission parse"], "agent": {},
                      "notes": "Projected DOS weighted by Galore cross-sections."},
    "pl": {"commands": ["spec pl setup", "spec pl parse"], "agent": {},
           "notes": "1D configuration coordinate; not a sample mixture (concentration scales intensity only)."},
    "tas": {"commands": ["spec tas setup", "spec tas parse", "spec tas defect", "spec tas kinetics"], "agent": {},
            "notes": "Pump-probe with carrier populations and kinetics; its own model, not a sample mixture."},
    "xrd": {"commands": ["spec xrd pattern", "spec xrd sample"], "agent": {},
            "notes": "Diffraction and the average crystal; its own concentration model (spec xrd sample)."},
    "mossbauer": {"commands": ["spec nmr parse (EFG rows)"], "agent": {}, "implementation": "partial",
                  "notes": "Only the 57Fe quadrupole splitting from an EFG run; no isomer shift, no full spectrum."},
}


def _importable(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _route(route) -> dict:
    missing = [name for name in route.requires if not _importable(name)]
    if missing:
        availability = "optional_dependency_missing"
    elif route.model_input:
        availability = "model_or_input_missing"
    else:
        availability = "ready"
    return {
        "key": route.key,
        "technique": route.technique,
        "modes": route.modes,
        "response": route.response,
        "command": route.command,
        "implementation": route.implementation,
        "availability": {
            "parse_and_analysis": availability,
            "missing_packages": missing,
            "external_execution": f"needs {route.engine} on your compute host (never run here)" if route.engine else None,
            "needs_trained_model": route.model_input,
        },
        "evidence": {"level": route.evidence, "description": route.validation,
                     "scope_note": "evidence of the implementation, not a validation of your system"},
        "stages": {"input_preparation": "spec setup / agent prepare", "external_execution": "user",
                   "parsing": "implemented", "analysis": "implemented", "reporting": "implemented"},
    }


def capabilities() -> dict:
    """The data of ``spec agent capabilities``."""
    from .. import sample
    from ..backends import _CAPABILITIES, EVIDENCE_LEVELS, IMPLEMENTATION_LEVELS, ROUTES

    families = {}
    for name, family in TECHNIQUE_FAMILIES.items():
        engines = sorted(engine for engine, cap in _CAPABILITIES.items()
                         if cap.supports(name) or (name == "xas" and cap.supports("xanes")))
        if name in sample.TECHNIQUES:
            mixing = "linear sample mixture (spec sample)"
        elif name in sample.NOT_A_SAMPLE_SUM:
            mixing = "not a sample mixture: " + sample.NOT_A_SAMPLE_SUM[name]
        elif name == "xrd":
            mixing = "own concentration model (spec xrd sample)"
        else:
            mixing = "none"
        families[name] = {
            "implementation": family.get("implementation", "implemented"),
            "engines": engines,
            "commands": family["commands"],
            "agent_actions": {action: family["agent"].get(action, "capabilities_only") for action in ACTIONS},
            "concentration_model": mixing,
            "notes": family["notes"],
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "actions": {
            "capabilities": "this description",
            "inspect": "read the supplied paths only; report inputs, missing outputs, provenance, compatibility",
            "plan": "an ordered workflow: local steps, external-run handoffs, decisions; read-only",
            "prepare": "write input/configuration files into a new output directory; runs no engine",
            "analyse": "run the package's own IR/Raman/sample code on completed data; writes results and figures",
            "report": "render summary.md and figures from a saved result, without recomputing",
            "gap": "write a local capability-gap record for a developer; opens nothing, edits nothing",
        },
        "technique_families": families,
        "routes": [_route(route) for route in ROUTES],
        "mode_sources": list(MODE_SOURCES),
        "vocabulary": {
            "engine": "the external electronic-structure code whose runs are set up and parsed (VASP, FEFF, GPAW)",
            "force_provider": "DFT displacement runs, or an interatomic potential; forces give modes, never intensities",
            "mode_construction": "full, partial (clamped), hybrid (DFT rows + bulk or MLIP filler), whole-cell model",
            "born_charge_source": "the cell's own LEPSILON, or a neutral-count donor of the same cell",
            "raman_response": "DFT eps per mode, atomic d(eps)/du from --with-epsilon runs, bulk tensors, or a "
                              "rank-2 tensor model",
            "charge": "a predicted atomic charge is not conditioning on the cell's total charge; no adapter here "
                      "passes a total charge to a model",
        },
        "implementation_levels": list(IMPLEMENTATION_LEVELS),
        "evidence_levels": list(EVIDENCE_LEVELS),
        "statuses": list(STATUSES),
        "scientific_validity": list(VALIDITY),
        "diagnostic_codes": {code: {"kind": kind, "meaning": meaning}
                             for code, (kind, meaning) in DIAGNOSTIC_CODES.items()},
    }
