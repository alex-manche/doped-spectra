#!/usr/bin/env python3
"""The clamped-ion elastic tensor of NFPP: 13 statics of the DFPT run's
104-atom cell, unstrained and strained +/- 1% along each Voigt component,
the ions at fixed fractional coordinates (README.md).

The cell, KPOINTS and INCAR are the DFPT run's (Dielectric/ionic), so its
"ELASTIC MODULI CONTR FROM IONIC RELAXATION" adds to these runs' clamped
tensor as VASP adds them. Only what makes it a static changes: IBRION = -1,
NSW = 0, no LEPSILON/LRPA, EDIFF 1e-7, and the parallelisation.

    python generate.py               # writes runs/, dirs.txt and strains.yaml
    python generate.py --stage host  # the same on the defects' host cell:
                                     # runs_host/, dirs_host.txt, strains_host.yaml

--stage host strains the 104-atom cell the defect calculations used
(../2026-10-19_nfpp_xrd/bulk_cell.vasp, 18.00 x 10.61 x 6.49 A) instead
of the DFPT cell, its atoms regrouped into the DFPT run's species order
(Na O P Fe), which its INCAR (MAGMOM, U) and POTCAR follow.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

import yaml  # noqa: E402
from pymatgen.core import Structure  # noqa: E402
from pymatgen.io.vasp.inputs import Incar, Kpoints, Poscar  # noqa: E402

from doped_spectra.vasp_binary import vasp_binary_for  # noqa: E402
from doped_spectra.xrd import strained_lattice  # noqa: E402

HOST_CELL = HERE.parent / "2026-10-19_nfpp_xrd" / "bulk_cell.vasp"
SOURCE = Path("/rds/projects/s/scanlodo-nexgenna/pyrophosphate/Dielectric/ionic")
DELTA = 0.01
VOIGT = ["xx", "yy", "zz", "yz", "xz", "xy"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=SOURCE, help="the DFPT run (default: Dielectric/ionic)")
    parser.add_argument("--stage", choices=("dfpt", "host"), default="dfpt",
                        help="strain the DFPT run's cell (default) or the defects' host cell")
    args = parser.parse_args()
    suffix = "" if args.stage == "dfpt" else "_host"

    reference = Structure.from_file(args.source / "POSCAR")
    if args.stage == "dfpt":
        structure = reference
    else:
        cell = Structure.from_file(HOST_CELL)
        order = [str(e) for e in reference.composition.elements]  # the POSCAR's species order
        sites = sorted(cell, key=lambda site: order.index(site.specie.symbol))
        structure = Structure(cell.lattice, [x.specie for x in sites], [x.frac_coords for x in sites])
        if [str(e) for e in structure.composition.elements] != order or structure.composition != reference.composition:
            sys.exit(f"the host cell {structure.composition} does not regroup into {reference.composition}")
    kpoints = Kpoints.from_file(args.source / "KPOINTS")
    incar = Incar.from_file(args.source / "INCAR")
    if incar.get("ISPIN") != 2 or not incar.get("LDAU"):
        sys.exit(f"{args.source}/INCAR is not the ISPIN = 2 GGA+U run these must match")
    for tag in ("LEPSILON", "LRPA", "SYSTEM"):
        incar.pop(tag, None)
    incar.update({"IBRION": -1, "NSW": 0, "ISIF": 2, "EDIFF": 1e-7, "NCORE": 6, "KPAR": 2,
                  "LWAVE": False, "LCHARG": False, "NELM": 200})
    binary = vasp_binary_for(kpoints, incar)

    runs = [("e0", None, 0)] + [(f"{VOIGT[j]}{'+' if s > 0 else '-'}", j, s) for j in range(6) for s in (1, -1)]
    lines, record = [], []
    for name, component, sign in runs:
        cell = structure.copy()
        if component is not None:
            cell = Structure(strained_lattice(structure.lattice.matrix, component, sign * DELTA),
                             structure.species, structure.frac_coords)
        directory = HERE / f"runs{suffix}" / name
        directory.mkdir(parents=True, exist_ok=True)
        Poscar(cell).write_file(directory / "POSCAR")
        incar.write_file(directory / "INCAR")
        kpoints.write_file(directory / "KPOINTS")
        (directory / "binary.txt").write_text(binary + "\n")
        lines.append(str(directory.relative_to(HERE)))
        record.append({"dir": lines[-1], "component": component, "sign": sign,
                       "volume_A3": round(float(cell.volume), 4)})
    (HERE / f"dirs{suffix}.txt").write_text("\n".join(lines) + "\n")
    (HERE / f"strains{suffix}.yaml").write_text(yaml.safe_dump({
        "source": str(args.source), "stage": args.stage, "cell": str(HOST_CELL if suffix else args.source / "POSCAR"),
        "delta": DELTA, "voigt_order": VOIGT, "vasp_binary": binary,
        "runs": record}, sort_keys=False))
    print(f"{len(lines)} runs (e0 and +/- {DELTA:g} along {', '.join(VOIGT)}); {binary}; "
          f"volume {structure.volume:.2f} A^3")
    return 0


if __name__ == "__main__":
    sys.exit(main())
