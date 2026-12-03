#!/usr/bin/env python3
"""results/*.json (refcheck.py summary) -> one YAML table on stdout."""
import json
from pathlib import Path

import yaml

import refcommon as rc

out = {}
for name, comp in rc.compounds().items():
    f = Path("results") / f"{name}.json"
    if not f.exists():
        out[name] = {"status": "no result"}
        continue
    r = json.loads(f.read_text())
    out[name] = {
        "oxidation": r["oxidation"], "pass": r["pass"], "verdict": r["verdict"],
        "moment_per_cation_muB": r.get("moment_per_cation_muB"), "moment_class": r.get("moment_class"),
        "relax_max_force_eV_A": r.get("relax", {}).get("max_force_eV_A"),
        "volume_change_percent": r.get("relax", {}).get("volume_change_percent"),
        "xps_scf_steps": r.get("xps_static", {}).get("scf_steps_max"),
    }
print(yaml.safe_dump(out, sort_keys=False))
