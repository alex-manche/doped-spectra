"""The agent interface end to end, on small analytical calculations.

    PYTHONPATH=. python examples/agent/run_demo.py OUTPUT_DIR

Builds the spring-network IR calculations the test suite uses (they are
analytical models, not real VASP output: every number below is
illustrative), then runs the ``spec agent`` commands an agent would, as
subprocesses, printing each envelope's status and where it wrote things:

A. completed neutral IR: inspect -> plan -> analyse -> report
B. incomplete runs: plan -> prepare (an external-run handoff)
C. a charged state with a neutral Born-charge donor, at a concentration
D. IR-to-Raman reuse from --with-epsilon runs
E. an unsupported request -> a capability-gap record
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

import _agent_fixtures as fx  # noqa: E402


def spec(*argv: str) -> dict:
    run = subprocess.run([sys.executable, "-m", "doped_spectra.cli", "agent", *argv], capture_output=True, text=True,
                         env={"PYTHONPATH": f"{ROOT}:{ROOT / 'tests'}", "PATH": "/usr/bin:/bin", "MPLBACKEND": "Agg"})
    envelope = json.loads(run.stdout)
    codes = sorted({d["code"] for d in envelope["errors"] + envelope["missing_inputs"] + envelope["warnings"]})
    print(f"  spec agent {argv[0]}: exit {run.returncode}, status {envelope['status']}, "
          f"validity {envelope['scientific_validity']}; codes {codes}")
    return envelope


def request(path: Path, **fields) -> Path:
    return fx.write_request(path, **fields)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    bulk, defect = fx.network(out / "calcs")
    neutral = {"name": "X", "states": [{"charge": 0, "charge_source": "illustrative: user", "ir_dir": str(defect)}],
               "concentration": {"value": 1e17, "unit": "cm^-3", "source": "illustrative"},
               "population": {"kind": "single_charge_state", "charge": 0}}
    common = {"reference": {"ir_dir": str(bulk)}, "mode_source": {"kind": "bulk_fill", "bulk_fc": str(bulk)},
              "allowed_actions": ["inspect", "plan", "prepare", "analyse", "report"]}

    print("A. completed neutral IR")
    a = request(out / "A_request.json", request_id="A-neutral-ir", defects=[neutral],
                question="How does defect X change the IR spectrum, and does it matter at 1e17 cm^-3? (illustrative)",
                **common)
    spec("inspect", "--request", str(a))
    spec("plan", "--request", str(a))
    spec("analyse", "--request", str(a), "--output-dir", str(out / "A_results"))
    spec("report", "--result", str(out / "A_results" / "result.json"), "--output-dir", str(out / "A_report"))

    print("B. incomplete displacement and Born data")
    partial = fx.copy(defect, out / "calcs" / "defect_unfinished")
    fx.strip_runs(partial, keep=10)
    b = request(out / "B_request.json", request_id="B-incomplete",
                defects=[{**neutral, "states": [{"charge": 0, "charge_source": "illustrative", "ir_dir": str(partial)}]}],
                **common)
    plan = spec("plan", "--request", str(b))
    (out / "B_plan.json").write_text(json.dumps(plan, indent=1))
    spec("prepare", "--plan", str(out / "B_plan.json"), "--output-dir", str(out / "B_prepared"))

    print("C. charged hybrid IR with a neutral Born-charge donor")
    donor = fx.donor(out / "calcs" / "donor_qm1", defect, 2.0)
    c = request(out / "C_request.json", request_id="C-charged-hybrid", defects=[{
        "name": "X", "states": [{"charge": 0, "charge_source": "illustrative", "ir_dir": str(defect)},
                                {"charge": -1, "charge_source": "illustrative", "ir_dir": str(defect),
                                 "born_from": str(donor)}],
        "concentration": {"value": 1e17, "unit": "cm^-3"},
        "population": {"kind": "transition_levels", "levels_eV": {"0": 0.4}, "fermi_level_eV": 0.45}}],
        settings={"detection_limit_relative": 1e-3}, **common)
    spec("analyse", "--request", str(c), "--output-dir", str(out / "C_results"))
    spec("report", "--result", str(out / "C_results" / "result.json"), "--output-dir", str(out / "C_report"))

    print("D. IR-to-Raman reuse")
    reference, vcd = fx.raman_pair(out / "calcs" / "raman")
    d = request(out / "D_request.json", request_id="D-raman-reuse", observables=["ir", "raman"],
                reference={"ir_dir": str(reference)},
                defects=[{"name": "vCd", "states": [{"charge": 0, "charge_source": "illustrative", "ir_dir": str(vcd)}]}],
                allowed_actions=["inspect", "plan", "analyse", "report"])
    spec("analyse", "--request", str(d), "--output-dir", str(out / "D_results"))
    spec("report", "--result", str(out / "D_results" / "result.json"), "--output-dir", str(out / "D_report"))

    print("E. unsupported request")
    e = request(out / "E_request.json", request_id="E-unsupported", observables=["pl"],
                question="What is the PL line shape of X? (illustrative)",
                defects=[{"name": "X", "states": [{"charge": 0, "charge_source": "illustrative", "ir_dir": str(defect)}]}])
    spec("plan", "--request", str(e))
    spec("gap", "--request", str(e), "--output-dir", str(out / "E_gap"))
    print(f"\nWrote everything under {out}; start with {out / 'A_report' / 'summary.md'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
