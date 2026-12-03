#!/usr/bin/env python3
"""Step 1 (README.md): the reference compounds' relaxation inputs and POTCARs,
on BlueBEAR's login node (light: text and a few file copies).

For each compound of compounds.yaml, in array-task order:

    runs/<name>/relax/{POSCAR, INCAR, KPOINTS}   ISIF 3 at the NFPP defect settings
    runs/<name>/POTCAR                           built from the explicit element -> variant
                                                 map and checked against NFPP's own POTCARs
    dirs.txt                                     line N = runs/<name> for array task N
    potcar_check.yaml                            what was compared with what

The POTCAR is built from /rds/homes/m/manchea/POT/PBE/potpaw_PBE.54, never
from POSCAR line 6, and every element NFPP also uses must equal the NFPP
production relaxations' dataset line for line, apart from the SHA256/COPYR
header lines the PBE.54 library adds (michael_archive, read-only:
refcommon.PRODUCTION_POTCARS). The XPS static is written after the
relaxation, by make_xps.py, from its CONTCAR.

    python prepare.py                    # on BlueBEAR, toolbox env (pyyaml only)
    python prepare.py --root SCRATCH --library ~/Documents/Bham/MY_PSP/POT_GGA_PAW_PBE_54 --no-production
                                         # the local dry run (dryrun.py)

Writes only under --root (default: this folder's runs/, dirs.txt). Re-running
is safe against a live array: a stage whose OUTCAR exists is left alone.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml

import refcommon as rc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=rc.HERE, help="where runs/ and dirs.txt are written")
    parser.add_argument("--library", type=Path, default=rc.POTCAR_LIBRARY)
    parser.add_argument("--archive", type=Path, default=rc.ARCHIVE)
    parser.add_argument("--no-production", action="store_true",
                        help="skip the check against michael_archive's POTCARs (a local dry run only)")
    args = parser.parse_args()

    comps = rc.compounds()
    runs = args.root / "runs"
    lines, check = [], {}
    for task, (name, comp) in enumerate(comps.items(), start=1):
        src = rc.HERE / comp["structure"]
        info = rc.read_poscar(src)
        relax = runs / name / "relax"
        if (relax / "OUTCAR").exists():
            print(f"{task:2d} {name}: relaxation has started; inputs left alone")
        else:
            relax.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, relax / "POSCAR")
            (relax / "INCAR").write_text(rc.incar_text(name, comp, info, "relax"))
            (relax / "KPOINTS").write_text(rc.kpoints_text(rc.kmesh(info["lattice"])))
        potcar, found = rc.build_potcar(info["species"], args.library)
        entry = {"task": task, "species": info["species"], "titels": found}
        if args.no_production:
            entry["production_check"] = "skipped (local dry run)"
        else:
            entry["production_check"] = rc.check_against_production(potcar, args.archive)
        (runs / name).mkdir(parents=True, exist_ok=True)
        (runs / name / "POTCAR").write_text(potcar)
        check[name] = entry
        lines.append(f"runs/{name}")
        print(f"{task:2d} {name}: {' '.join(info['species'])}  {info['natoms']} atoms  k-mesh "
              f"{'x'.join(map(str, rc.kmesh(info['lattice'])))}  {', '.join(found)}")
    (args.root / "dirs.txt").write_text("\n".join(lines) + "\n")
    (args.root / "potcar_check.yaml").write_text(yaml.safe_dump(check, sort_keys=False))
    print(f"{len(lines)} compounds; dirs.txt and potcar_check.yaml written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
