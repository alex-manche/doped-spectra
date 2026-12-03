#!/usr/bin/env python3
"""Step 4 (README.md): FEFF10 XANES inputs for the K edge of each compound's
cation, from the RELAXED cell, by the package's own 'spec xanes setup' with
its defaults, which is how the NFPP campaign (../2026-10-23_nfpp_xas
generate.py) wrote its folders: a 10 A cluster, the final-state-rule core
hole, the SCF card the package chooses by absorber (Mo, Nb, Ti, Fe get its
transition-metal mixing), LDOS left out. No --max-radius: there is no defect
here, so every inequivalent absorber of the cell is a site.

    python make_feff.py                 # all compounds whose relaxation is done
    python make_feff.py --only MoO2

Writes feff/<name>/<element>/site-*/feff.inp. A folder that already holds FEFF
output is kept. job_feff.sh calls it per compound (--only) on the compute node,
so no pymatgen runs on the login node; without --only it also writes feff_dirs.txt.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import refcommon as rc

DEFAULT_PYTHON = "/rds/homes/m/manchea/miniconda3/envs/toolbox/bin/python"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=rc.HERE, help="holds runs/; feff/ and feff_dirs.txt go here")
    parser.add_argument("--only", default=None)
    parser.add_argument("--python", default=os.environ.get("SPEC_PYTHON", DEFAULT_PYTHON))
    parser.add_argument("--repo", type=Path, default=rc.HERE.parents[1])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    lines, skipped = [], []
    for name, comp in rc.compounds().items():
        if args.only and name != args.only:
            continue
        contcar = args.root / "runs" / name / "relax" / "CONTCAR"
        if not (args.root / "runs" / name / "relax" / ".relax_done").exists() and not args.dry_run:
            skipped.append(f"{name}: relaxation not done")
            continue
        for element in comp["feff"]:
            out = args.root / "feff" / name / element
            if any(out.glob("site-*/feff.log")):
                print(f"{name}/{element}: holds FEFF output; kept")
            else:
                if out.exists() and not args.dry_run:
                    shutil.rmtree(out)
                command = [args.python, "-m", "doped_spectra.cli", "xanes", "setup", "--structure", str(contcar),
                           "--absorber-species", element, "--edge", "K", "--output-dir", str(out)]
                if args.dry_run:
                    command.append("--dry-run")
                done = subprocess.run(command, env={**os.environ, "PYTHONPATH": str(args.repo)},
                                      capture_output=True, text=True)
                if done.returncode:
                    sys.exit(f"{' '.join(command)}\n{done.stdout}\n{done.stderr}")
            lines.append(str(out.relative_to(args.root)))
            sites = len(list(out.glob("site-*")))
            print(f"{name}/{element}: {sites} site(s)")
    for s in skipped:
        print("skipped:", s)
    if not args.dry_run and not args.only:
        (args.root / "feff_dirs.txt").write_text("\n".join(lines) + "\n")
        print(f"{len(lines)} FEFF folders in feff_dirs.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
