#!/usr/bin/env python3
"""The clamped-ion elastic tensor of NFPP: 13 statics of the DFPT run's
104-atom cell, unstrained and strained +/- 1% along each Voigt component,
the ions at fixed fractional coordinates (README.md).

The cell, KPOINTS and INCAR are the DFPT run's (Dielectric/ionic), so its
"ELASTIC MODULI CONTR FROM IONIC RELAXATION" adds to these runs' clamped
tensor as VASP adds them. Only what makes it a static changes: IBRION = -1,
NSW = 0, no LEPSILON/LRPA, EDIFF 1e-7, and the parallelisation.

    python generate.py          # writes runs/, dirs.txt and strains.yaml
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

SOURCE = Path("/rds/projects/s/scanlodo-nexgenna/pyrophosphate/Dielectric/ionic")
DELTA = 0.01
VOIGT = ["xx", "yy", "zz", "yz", "xz", "xy"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=SOURCE, help="the DFPT run (default: Dielectric/ionic)")
    args = parser.parse_args()

    structure = Structure.from_file(args.source / "POSCAR")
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
        directory = HERE / "runs" / name
        directory.mkdir(parents=True, exist_ok=True)
        Poscar(cell).write_file(directory / "POSCAR")
        incar.write_file(directory / "INCAR")
        kpoints.write_file(directory / "KPOINTS")
        (directory / "binary.txt").write_text(binary + "\n")
        lines.append(str(directory.relative_to(HERE)))
        record.append({"dir": lines[-1], "component": component, "sign": sign,
                       "volume_A3": round(float(cell.volume), 4)})
    (HERE / "dirs.txt").write_text("\n".join(lines) + "\n")
    (HERE / "strains.yaml").write_text(yaml.safe_dump({
        "source": str(args.source), "delta": DELTA, "voigt_order": VOIGT, "vasp_binary": binary,
        "runs": record}, sort_keys=False))
    print(f"{len(lines)} runs (e0 and +/- {DELTA:g} along {', '.join(VOIGT)}); {binary}; "
          f"volume {structure.volume:.2f} A^3")
    return 0


if __name__ == "__main__":
    sys.exit(main())
