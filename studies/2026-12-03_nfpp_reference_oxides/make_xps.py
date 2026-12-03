#!/usr/bin/env python3
"""Step 3 (README.md): the XPS static of one compound, from its relaxed
CONTCAR, written by the package's own 'spec xps setup' as NFPP tier-1's bulk
run was (tier-1 generate.py: --method initial_state, the physics tags as
--incar overrides, then the SCF recipe edited in line by line), so the
directory carries xps_manifest.yaml and 'spec sample --reference-compound'
and 'spec xps parse' read it like the NFPP runs.

    python make_xps.py runs/MoO2          # runs/MoO2/relax/CONTCAR -> runs/MoO2/xps/
    python make_xps.py runs/MoO2 --dry-run

Run by job.sh on the compute node after the relaxation (the package imports
pymatgen), with PYTHONPATH on the repo clone. Never overwrites a started run.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import refcommon as rc

DEFAULT_PYTHON = "/rds/homes/m/manchea/miniconda3/envs/toolbox/bin/python"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="runs/<name>")
    parser.add_argument("--python", default=os.environ.get("SPEC_PYTHON", DEFAULT_PYTHON))
    parser.add_argument("--repo", type=Path, default=rc.HERE.parents[1], help="the repo clone (PYTHONPATH)")
    parser.add_argument("--dry-run", action="store_true", help="print the command and the INCAR, write nothing")
    args = parser.parse_args()

    run = args.run.resolve()
    name = run.name
    comp = rc.compounds()[name]
    relaxed = run / "relax" / "CONTCAR"
    out = run / "xps"
    if (out / "OUTCAR").exists():
        print(f"{name}: the XPS static has started; left alone")
        return 0
    info = rc.read_poscar(relaxed)
    if info["species"] != rc.read_poscar(rc.HERE / comp["structure"])["species"]:
        sys.exit(f"{relaxed}: species order changed from the start structure")
    mesh = rc.kmesh(info["lattice"])
    overrides = {
        "ENCUT": "400", "ISPIN": "2", "MAGMOM": rc.magmom(comp, info),
        "LMAXMIX": "4", "LASPH": "True", "ADDGRID": "True", "PREC": "Accurate", "GGA": "PE",
        **{k: v for k, v in rc.ldau_lines(info)},
    }
    if comp.get("nupdown") is not None:
        overrides["NUPDOWN"] = str(float(comp["nupdown"]))
    command = [args.python, "-m", "doped_spectra.cli", "xps", "setup", "--method", "initial_state",
               "--structure", str(relaxed), "--potcar", str(run / "POTCAR"), "--output-dir", str(out),
               "--kpoints", " ".join(map(str, mesh))]
    for tag, value in overrides.items():
        command += ["--incar", f"{tag}={value}"]
    if args.dry_run:
        print(" ".join(command))
        return 0
    env = {**os.environ, "PYTHONPATH": str(args.repo)}
    done = subprocess.run(command, env=env, capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"{' '.join(command)}\n{done.stdout}\n{done.stderr}")
    # The NFPP campaign's SCF recipe, as tier-1 generate.py applies it, and the
    # tags the package's setup leaves to its own spelling (GGA = Pe) or does not
    # know (KPAR, a performance tag only).
    text = (out / "INCAR").read_text()
    text = rc.edit_incar(text, {**rc.RECIPE, "GGA": "PE", "KPAR": str(rc.KPAR)})
    (out / "INCAR").write_text(text)
    print(f"{name}: wrote {out} (k-mesh {'x'.join(map(str, mesh))})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
