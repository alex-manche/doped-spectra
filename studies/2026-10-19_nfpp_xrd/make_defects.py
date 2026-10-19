#!/usr/bin/env python3
"""The --defects files of the NFPP XRD samples (README.md): one per dopant
and limit, from ../2026-10-19_nfpp_concentrations/out/fixed_anneal_*.csv.

Every (defect, charge) above MIN_CM3 becomes its own entry, with its
concentration, its charge as dark_charge, and its fixed-cell relaxation as
dirs: the defect_path doped recorded for that entry in the thermodynamics
the concentrations came from: the dopant's own file for the dopant, and
for the vacancies the last of Ti's, Nb's and Mo's files that has the
entry, as concentrations.py merged them. What is dropped below MIN_CM3 is
printed.

    python make_defects.py      # writes defects_<dopant>_<limit>.yaml and bulk_cell.vasp

It also writes bulk_cell.vasp, the 104-atom host cell the defect
calculations used, folded out of their bulk supercell
(Host/bulk_supercell_v66, 208 atoms): 18.00 x 10.61 x 6.49 A, not the
DFPT run's 18.39 x 10.77 x 6.60 A (README.md).
"""

from __future__ import annotations

import csv
import gzip
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
CSV = Path("/rds/projects/s/scanlodo-nexgenna/claude_runs/2026-10-19_nfpp_concentrations/out")
SUPERCELL = Path("/rds/projects/s/scanlodo-nexgenna/michael_archive/pyrophosphate/Host/bulk_supercell_v66")
THERMO = Path("/rds/projects/s/scanlodo-nexgenna/michael_archive/pyrophosphate/analysis_v66")
DOPANTS, LIMITS = ("Ti", "Nb", "Mo"), ("reducing", "oxidising")
#: A dopant at x = 0.05 is 1.6e20 cm^-3; 1e15 shifts the lattice 1e5 times less.
MIN_CM3 = 1e15


def defect_paths(dopant: str) -> dict[str, str]:
    """{entry name with charge: defect_path} from a thermodynamics file, read
    as text: loading it whole needs ~10 GB."""
    paths, pattern = {}, re.compile(rb'"defect_path": *"([^"]+)"')
    tail = b""
    with gzip.open(THERMO / dopant / f"{dopant}_thermo.json.gz", "rb") as handle:
        while chunk := handle.read(1 << 24):
            text = tail + chunk
            for match in pattern.finditer(text):
                path = match.group(1).decode()
                paths[Path(path).name] = path
            tail = text[-4096:]
    return paths


def host_cell():
    """The 104-atom cell of the 208-atom bulk supercell: its lattice rows
    are A + C, A + B and 2C, so C = a3 / 2, A = a1 - C, B = a2 - A."""
    import numpy as np
    from pymatgen.core import Lattice, Structure

    big = Structure.from_file(SUPERCELL / "CONTCAR")
    a1, a2, a3 = big.lattice.matrix
    c = a3 / 2
    a = a1 - c
    b = a2 - a
    lattice = Lattice([a, b, c])
    small = Structure(lattice, big.species, lattice.get_fractional_coords(big.cart_coords) % 1.0)
    small.merge_sites(tol=0.05, mode="delete")
    if len(small) * 2 != len(big) or small.composition.reduced_formula != big.composition.reduced_formula:
        sys.exit(f"folding the bulk supercell gave {small.composition}, not half of {big.composition}")
    if abs(small.volume * 2 - big.volume) > 1e-6 * big.volume:
        sys.exit("the folded cell is not half the supercell's volume")
    small.to(filename=str(HERE / "bulk_cell.vasp"), fmt="poscar")
    print(f"bulk_cell.vasp: {small.composition}, a b c = {np.round(small.lattice.abc, 4)} A")


def main() -> int:
    host_cell()
    paths = {d: defect_paths(d) for d in DOPANTS}
    intrinsic = {}
    for d in DOPANTS:  # concentrations.py's order: the last file with a name wins
        intrinsic.update({k: v for k, v in paths[d].items() if k.startswith("v_")})
    for dopant in DOPANTS:
        for limit in LIMITS:
            rows = list(csv.DictReader(open(CSV / f"fixed_anneal_{dopant}_{limit}.csv")))
            defects, dropped = {}, 0.0
            for row in rows:
                name, charge, conc = row["Defect"], int(float(row["Charge"])), float(row["Concentration (cm^-3)"])
                if not (name.startswith(f"{dopant}_Fe") or name.startswith("v_")):
                    continue
                if conc < MIN_CM3:
                    dropped += conc
                    continue
                key = f"{name}_{charge:+d}" if charge else f"{name}_0"
                source = paths[dopant] if name.startswith(dopant) else intrinsic
                if key not in source:
                    sys.exit(f"no defect_path for {key} in the thermodynamics: refusing to guess a directory")
                directory = Path(source[key])
                for needed in ("CONTCAR", "OUTCAR"):
                    if not (directory / needed).exists():
                        sys.exit(f"{directory} has no {needed}")
                defects[key] = {"concentration": conc, "dark_charge": charge, "dirs": {charge: str(directory)}}
            out = HERE / f"defects_{dopant}_{limit}.yaml"
            out.write_text(yaml.safe_dump({"defects": defects}, sort_keys=False))
            total = sum(d["concentration"] for d in defects.values())
            print(f"{out.name}: {len(defects)} entries, {total:.3e} cm^-3; dropped below {MIN_CM3:g}: {dropped:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
