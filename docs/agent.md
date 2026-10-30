# The agent interface: a guide for AI agents (and scripts)

`spec agent ...` and `doped_spectra.agent` are a thin, deterministic JSON
interface over the package's own scientific code. No LLM, API key or
service is involved; an agent framework is not required. This page is
enough to use it without reading the source.

- [Commands](#commands) and the Python entry points
- [The request](#the-request-schema-version-1) and [the result envelope](#the-result-envelope)
- [Status, validity, evidence](#status-scientific-validity-and-evidence)
- [Diagnostic codes](#diagnostic-codes)
- [How to work with a researcher](#how-to-work-with-a-researcher)
- [Worked examples A-E](#worked-examples)
- [Trust and safety](#trust-and-safety)

## Commands

| Command | Python | Reads | Writes |
|---|---|---|---|
| `spec agent capabilities --json` | `agent.capabilities()` | nothing | nothing |
| `spec agent inspect --request R.json --json` | `agent.inspect(R)` | the request's paths (headers, manifests, structures) | nothing |
| `spec agent plan --request R.json [--trusted-models T.json] --json` | `agent.plan(R, trusted_models=[...])` | as inspect | nothing |
| `spec agent prepare --plan P.json --output-dir DIR --json` | `agent.prepare(P, DIR)` | the saved plan, the structures it names | DIR: VASP inputs, `external_runs.{json,md}` |
| `spec agent analyse --request R.json [--output-dir DIR] [--trusted-models T.json] --json` | `agent.analyse(R, DIR, trusted_models=[...])` | the request's calculations (copied to `DIR/staging/` first) | DIR: `result.json`, `request.json`, `spectra/`, `figures/`, `inputs/`, `modes/` |
| `spec agent report --result DIR/result.json --output-dir REPORT --json` | `agent.report(result, REPORT)` | the saved result and its artifacts | REPORT: `summary.md`, `result.json` (byte copy), `figures/`, `report.json` |
| `spec agent gap --request R.json --output-dir GAPS --json` | `agent.gap(R, GAPS)` | as plan | GAPS: `capability_gap.{json,md}` |

`agent.run(operation, **kwargs)` is the one dispatcher both use, so the
CLI and Python results are the same JSON. Output is always JSON (`--json`
is accepted for clarity). Every operation that writes needs a new or empty
directory and refuses otherwise (`OUTPUT_EXISTS`).

**Machine output.** stdout holds exactly one JSON document, with no ANSI
codes, no NaN and no Infinity (a value that could not be computed is
`null`). A malformed command line or request is answered with an
`invalid` envelope on stdout too. Warnings from the scientific code are
recorded in the envelope (`LIBRARY_WARNING`); other chatter goes to stderr.
Nothing reads stdin.

**Exit codes.** `0` complete or partial; `3` blocked or unsupported; `2`
invalid request or command line; `1` unexpected error (the traceback is in
the diagnostic's `details`, not on screen). The exit code reports the
operation; read `status` and `scientific_validity` for the science.

## The request (schema version 1)

```json
{
  "schema_version": "1",
  "request_id": "vcd-ir-1",
  "question": "How does v_Cd change the IR, and does it matter at 1e17 cm^-3? (context only, never parsed)",
  "observables": ["ir", "raman"],
  "material": {"name": "CdTe"},
  "reference": {"ir_dir": "bulk/ir"},
  "mode_source": {"kind": "bulk_fill", "bulk_fc": "bulk/ir", "cutoff_ang": null},
  "defects": [{
    "name": "v_Cd",
    "states": [
      {"charge": 0, "charge_source": "doped DefectEntry v_Cd_0", "ir_dir": "vcd0/ir"},
      {"charge": -2, "charge_source": "doped DefectEntry v_Cd_-2", "ir_dir": "vcd-2/ir", "born_from": "vcd-2/donor"},
      {"charge": -1, "charge_source": "user", "structure": "vcd-1/CONTCAR",
       "setup": {"displace_within_ang": 4.0, "defect_frac_coords": [0.5, 0.5, 0.5], "with_epsilon": false}}
    ],
    "concentration": {"value": 1e17, "unit": "cm^-3", "source": "SIMS (illustrative)"},
    "population": {"kind": "transition_levels", "levels_eV": {"0": 0.3, "-1": 0.6}, "fermi_level_eV": 0.45}
  }],
  "temperature_K": 300,
  "settings": {"ir_linewidth_cm1": 5, "drop_below_cm1": 5, "detection_limit_relative": 0.001, "max_dropped": 0.001},
  "limits": {"max_model_force_evaluations": 0},
  "allowed_actions": ["inspect", "plan", "prepare", "analyse", "report"],
  "output_dir": "results"
}
```

The values are illustrative. Paths are relative to the request file.
Unknown keys, non-finite numbers, unsupported units and conflicting
options are refused with the field named.

- `charge`: an integer with a `charge_source`, or absent. Absent means
  **unknown**: inspect reads NELECT and the POTCAR valences from every run;
  if they say nothing, it stays unknown (`UNKNOWN_CHARGE_STATE`), never 0.
  A supplied charge that contradicts NELECT blocks (`CHARGE_CONFLICT`).
- `mode_source.kind`: `dft` (the directory's own runs; a
  `--displace-within` run stays a clamped partial Hessian), `bulk_fill`,
  `mlip_fill` or `whole_cell_model` (both need `model` and
  `limits.max_model_force_evaluations`).
- `concentration.unit`: `cm^-3` only (defects of the species, every charge
  state). ppm and at.% need a reference-site basis this version does not
  take.
- `population.kind`: `single_charge_state` (`charge`) or
  `transition_levels` (`levels_eV` keyed by q for the (q/q-1) level, and
  `fermi_level_eV`). The populations are as supplied, not re-solved for
  charge neutrality; doped thermodynamics are used through `spec sample`
  defects files directly.
- `allowed_actions`: default `["inspect", "plan"]`. `prepare` and
  `analyse` must be listed to run.

Every result keeps the defaults it applied (`provenance.defaults_applied`)
and what was unresolved (`provenance.unresolved`), apart from what was
supplied.

## The result envelope

```json
{"schema": "doped-spectra.agent.result", "schema_version": "1", "package_version": "...",
 "operation": "analyse", "request_id": "vcd-ir-1",
 "status": "partial", "scientific_validity": "conditional",
 "data": {}, "findings": [], "warnings": [], "errors": [], "missing_inputs": [],
 "next_actions": [], "artifacts": [], "provenance": {}}
```

- `findings`: `{id, type, statement, metric, units, evidence, limitations}`.
  `type` is `observation` (what the data show), `interpretation`,
  `hypothesis` (needs more evidence) or `recommendation`. `evidence` lists
  artifact ids. Cite findings by id, with their `limitations`: they say
  what the number rests on, such as a neutral donor's Born charges (lines
  to identify, not intensity ratios), a clamped Hessian (which raises
  every mode), a Born-charge sum away from zero, or another charge state's
  calculation.
- Defect weight: where a calculation records its defect site (a
  `displace_within` one), each mode's weight on the defect (m|u|^2 on its
  atoms, over the mode) is measured. Those atoms are the one on the site
  (a substitution or an interstitial), or for a vacancy every atom within
  1.5 x the nearest one's distance. `F-ir-<state>-defect-modes` names the
  IR modes with the most, and `F-ir-<state>-local-hypothesis` the top
  one. Being above the host band is reported, never taken as localised.
  When the only atoms that move are the defect's (a clamped Hessian of a
  vacancy's neighbours), every mode is wholly on them, and no mode is
  called localised.
- `artifacts`: `{id, path, kind, description, sha256, ...}`. Spectra are
  files (compact summaries are in `data`), so an agent never has to read
  thousands of numbers to answer.
- Diagnostics: `{code, kind, severity, field, step, message, details,
  remedy, blocks_interpretation}`. Missing inputs go to `missing_inputs`,
  problems to `errors`, limitations to `warnings`.

## Status, scientific validity and evidence

`status` is about the operation:

- `complete`: everything requested was done.
- `partial`: some of it was done. **Never present a partial result as the
  complete answer**; `data.not_analysed` says what is missing.
  A state whose force runs are complete but which has no usable Born
  charges (no LEPSILON output and no `born_from`, or a donor with no gap)
  still gets its Gamma-point
  frequencies, with no IR intensities: `analyse_modes_<state>` in the
  plan, `data.modes` and `modes/modes_<state>.json` from analyse. Its IR
  is listed in `data.not_analysed`. Each mode's weight on the defect is
  given too (the defect weight below), and the finding names the modes
  with the most. Frequencies use no Born charges, so
  a charged cell's own-LEPSILON caveat does not make them `unvalidated`.
  This is the route for a clamped partial Hessian kept for local-mode
  frequencies only.
- `blocked`: a known incompatibility or a refusal (wrong charge, untrusted
  model, an output directory in use). Nothing was computed.
- `unsupported`: the request asks for something this version cannot do.
  This is not an empty success.
- `invalid`, `error`: see above.

`scientific_validity` is about the conclusion, whatever the status:
`conditional` (valid under the listed assumptions, not independently
validated), `unvalidated` (rests on an unvalidated model, or on a charged
cell's own dielectric response), `not_assessed` or `not_applicable`.

Each route in `capabilities` carries three separate answers. Never collapse
them into one "supported":

- `implementation`: `implemented`, `partial` or `unsupported`.
- `availability.parse_and_analysis`: `ready`,
  `optional_dependency_missing` or `model_or_input_missing`. Execution
  always needs the external engine, on the user's machine.
- `evidence.level`: `not_validated`, `analytical`, `stored_outputs`,
  `real_execution` or `benchmarked`. This is evidence for the
  implementation, not a validation of the researcher's system.

An installed package does not make a route validated. A force model gives
modes, never intensities. A whole-cell model route is not an MLIP-filled
hybrid. Predicted atomic charges are not conditioning on the total charge.

## Diagnostic codes

| Code | Kind | Meaning |
|---|---|---|
| `INVALID_REQUEST` | missing_user_input | the request does not match the schema |
| `UNSUPPORTED_SCHEMA_VERSION` | missing_user_input | a schema version this package does not read |
| `ACTION_NOT_ALLOWED` | missing_user_input | `allowed_actions` does not include the operation |
| `PATH_NOT_FOUND` | missing_user_input | a supplied path does not exist |
| `UNRECOGNISED_IR_LAYOUT` | missing_user_input | a directory is not an IR calculation |
| `MISSING_DISPLACEMENT_OUTPUT` | missing_user_input | some displacement runs have no vasprun.xml |
| `AWAITING_EXTERNAL_RESULTS` | missing_user_input | inputs exist, no run has produced output |
| `MISSING_BORN_CHARGES` | missing_user_input | no LEPSILON output |
| `UNKNOWN_CHARGE_STATE` | missing_user_input | the charge is not established (never taken as neutral) |
| `CHARGE_CONFLICT` | missing_user_input | supplied charge contradicts NELECT (blocks) |
| `CONFLICTING_RUN_CHARGES` | implementation_bug | runs of one calculation at different charges or NUPDOWN (blocks) |
| `UNREADABLE_CHARGE` | missing_user_input | a malformed NELECT/ZVAL header |
| `CHARGED_CELL_OWN_BORN_CHARGES` | unvalidated_method | a charged cell would use its own LEPSILON |
| `DONOR_UNVERIFIED` | missing_user_input | a donor's electron count or gap could not be checked |
| `DONOR_NO_GAP` | missing_user_input | a donor has a partly filled band, or half-integer spin channels |
| `INCOMPATIBLE_DONOR_CELL` | missing_user_input | a donor is not the same cell (blocks) |
| `INCOMPATIBLE_REFERENCE_CELL` | missing_user_input | the bulk cannot be mapped onto the defect cell (blocks) |
| `PARTIAL_HESSIAN_NEEDS_FILLER` | missing_user_input | a clamped partial Hessian cannot be mixed |
| `MISSING_DIELECTRIC_DERIVATIVES` | missing_user_input | no `--with-epsilon` runs for Raman reuse |
| `EPSILON_RUNS_UNKNOWN` | missing_user_input | no manifest says whether eps was computed |
| `MISSING_REFERENCE` | missing_user_input | no bulk calculation |
| `MISSING_CONCENTRATION` | missing_user_input | a defect has no concentration |
| `MISSING_POPULATION` | missing_user_input | a defect has no population |
| `UNTRUSTED_MODEL` | missing_user_input | a model neither known nor trusted (blocks) |
| `MODEL_EVALUATION_LIMIT` | missing_user_input | the route needs more model calls than allowed (blocks) |
| `UNVALIDATED_MODEL` | unvalidated_method | no validation for these weights and scope |
| `OPTIONAL_DEPENDENCY_MISSING` | missing_dependency | a needed package is not importable |
| `UNSUPPORTED_TECHNIQUE` | new_feature | no agent action for this technique yet |
| `UNSUPPORTED_SAMPLE_WORKFLOW` | unsupported_method | not a linear sample mixture |
| `UNSUPPORTED_COMBINATION` | unsupported_method | the combination is not implemented (blocks) |
| `DETECTABILITY_UNRESOLVED` | missing_user_input | no detection limit: size reported, visibility not called |
| `UNCERTAINTY_NOT_QUANTIFIED` | unvalidated_method | no convergence or uncertainty estimate |
| `SCIENTIFIC_GUARD` | unsupported_method | a scientific check refused the calculation (blocks) |
| `LIBRARY_WARNING` | unvalidated_method | a warning from the scientific code, verbatim |
| `OUTPUT_EXISTS` | missing_user_input | the output directory holds files (blocks) |
| `ARTIFACT_CHANGED` | missing_user_input | a saved artifact no longer matches its hash (blocks) |
| `INTERNAL_ERROR` | implementation_bug | an unexpected exception |

## How to work with a researcher

1. **Discover**: `spec agent capabilities`. Only IR (every action) and
   Raman (inspect, plan, and analysis of atomic-tensor reuse) have agent
   actions in this version. The other families are listed with their CLI
   commands; use those directly or record a gap.
2. **Inspect before asking.** Write a request with what you know and run
   `inspect`. It reads charge states from NELECT, each state's magnetic
   state (ISPIN, NELECT, NUPDOWN and the spin channels, as
   `magnetic_state`), layouts, run counts, whether eps was computed,
   donors (their gap too) and cell relations. Ask the researcher
   only about what `plan` lists under `decisions`, and only when the choice
   changes the result.
3. **Plan.** Report what can be done now (`data.now`), what is missing
   (`missing_inputs`), the external calculations with their counts and
   sources (`data.external_handoff`), and the decisions. Costs are counts
   of runs or model calls with their source; wall time is "unknown" unless
   it is known. Do not treat an unknown cost as permission.
4. **Prepare** only when allowed; it writes inputs and a handoff and runs
   nothing. A directory of inputs is `awaiting_external_results`, not
   "running".
5. **Analyse**, then **report**. Lead with the question, the conclusion
   the data allow, the main number and its main condition. Use the
   findings' types: say "observation", "hypothesis"; never claim a unique
   identification from one matching line. Do not call a feature detectable
   unless the request supplied a detection limit. Give no confidence
   percentage: the uncertainty is "not quantified" unless one is supplied.
6. **Unsupported or broken**: return the honest envelope, then
   `spec agent gap`. The record classifies each diagnostic as missing user
   input, missing dependency, unsupported method, implementation bug,
   unvalidated method or new feature. It opens nothing and edits nothing.
   A developer implements and tests the change and updates
   `TECHNIQUE_FAMILIES`/`backends.ROUTES`; a human reviews the science.
7. **Which code**: `provenance.code` says which doped-spectra produced the
   result: the directory it was imported from, its commit (from git in a
   checkout, or from `git archive`'s `_git_archive.txt` in an export) and
   whether files under `doped_spectra/` were modified, and the installed
   distribution with whether it is that directory. `package_version` is the
   installed version only when it is; a tree imported ahead of it on
   `PYTHONPATH` reports `0.0.0+unknown`, since the installed version would
   describe other code.
8. **Reproduce**: `result.json`'s `provenance.reproduce` and the saved
   `request.json` (defaults resolved, paths absolute). The structure
   fingerprints are recorded as computed; the VASP outputs are not hashed,
   and the record says so.

## Worked examples

`examples/agent/run_demo.py OUTPUT_DIR` runs all five on the spring-network
calculations the test suite uses. They are **analytical models, not real
VASP output**, so every number is illustrative.

**A. Completed neutral IR.** `inspect` (complete) → `plan` (complete;
`DETECTABILITY_UNRESOLVED`) → `analyse` (complete, conditional) →
`report`. The summary opens with
`At X: 1e+17 cm^-3, the largest change the defects make to the IR
absorption is ... cm^-1, ... of the bulk's maximum ... Whether it is
measurable is unresolved: no detection limit was given. [F-sample-ir-signal]`.

**B. Incomplete runs.** `plan` is `partial`. It lists
`MISSING_DISPLACEMENT_OUTPUT` (32 of 42 runs) and `MISSING_BORN_CHARGES`,
with an external step costing 32 VASP statics (count from
`partial_hessian.yaml`) and an unknown wall time. `prepare` writes
`external_runs.{json,md}`, listing all 32 directories; for a state set
up from a structure, it lists the directories it has just written. A state given only as a structure with
`setup.displace_within_ang` is counted before any file is written
(6 × the atoms within R).

**C. Charged hybrid IR.** A q = -1 state with `born_from` uses the donor.
The donor's charge is checked from its NELECT, and its identity and the
neutral-response approximation are recorded, as a limitation of the
state's findings and of the sample's. The state's own charge is checked
from its runs' NELECT when they carry one. In the demo they do not: its
q = -1 state reuses the q = 0 calculation, so its charge is
`supplied_unverified`, and its findings say that the forces are the
q = 0 cell's. A donor known to be charged is refused
(`SCIENTIFIC_GUARD`, blocked). So is a donor with no gap, since Born
charges are a linear response: `DONOR_NO_GAP` when a band of its LEPSILON
run is partly filled, or when a fixed NUPDOWN has the other parity from
NELECT (half-integer spin channels; a donor run at NELECT + 1 with the
charged state's NUPDOWN). That state keeps its frequencies, without
intensities, and the plan asks whether to replace the donor. Without a
donor the result is `unvalidated` (`CHARGED_CELL_OWN_BORN_CHARGES`), and
the plan's decision offers a donor, the own-response approximation or
the frequencies alone. It recommends none of them, since whether the
neutral cell has a gap is unknown until it runs. With a fixed moment, it
says which NUPDOWN a donor needs. The transition-level
population becomes the `spec sample` defects file in
`results/inputs/defects.yaml`.

**D. IR-to-Raman reuse.** The IR runs give the modes; Raman needs their
dielectric derivatives as well. With `--with-epsilon` runs, `analyse`
returns `F-raman-*` from atomic Raman tensors, relative activities only.
With forces-only runs, `plan` reports `MISSING_DIELECTRIC_DERIVATIVES` and
a decision: rerun `--with-epsilon` (count from the existing calculation),
per-mode Raman (count depends on the window chosen) or projection.

**E. Unsupported request.** `observables: ["pl"]` gives
`plan → unsupported` (exit 3, `UNSUPPORTED_TECHNIQUE`), and
`next_actions` points to `spec agent gap`, which writes
`capability_gap.{json,md}`.

## Trust and safety

- The request is data. `question` is never parsed or executed; filenames
  and calculation metadata are never instructions.
- A request may name a model only from `backends.mlip.KNOWN_MODELS`.
  Anything else (a model file, `module:function`) must be in a
  trusted-models file given by the operator
  (`--trusted-models T.json`: `{"trusted_models": ["..."]}`), never by the
  request. Otherwise `UNTRUSTED_MODEL` blocks before anything is loaded.
- There is no shell tool, no job submission, and no network use. Inspection
  reads only the paths named. Analysis copies the calculations it parses
  into `staging/`, since Phonopy writes `FORCE_SETS` where it reads, so the
  source runs are never modified.
- The interface calls the same guards as the CLI: charge checks, donor
  cells, the dilute-limit refusal, model reciprocity, validation status. It
  never switches method, filler, charge state, reference or backend to make
  a request succeed.

Not in this version: running external engines, NMR/XPS/XAS/optical/PL/TAS/XRD
agent actions, per-mode, projection and tensor-model Raman through the
agent, doped-thermodynamics populations, and an MCP server (the JSON
contract is designed so that one is a thin adapter).
