#!/usr/bin/env python3
"""The LEPSILON statics of the two atoms of the v_Cd(0) cell furthest from
the vacancy, one Cd and one Te, each moved +/- u along x, y and z: 12 runs
(README.md).

Everything but the positions is the atomic-Raman runs' own: the cell and
u from their partial_hessian.yaml, INCAR and KPOINTS copied from their
first displacement. So the tensors here compare with theirs, and with the
bulk's, directly.

    python generate.py          # writes runs/, dirs.txt and far_atoms.yaml
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from pymatgen.core import Structure  # noqa: E402
from pymatgen.io.vasp.inputs import Incar, Kpoints, Poscar  # noqa: E402

from doped_spectra.vasp_binary import vasp_binary_for  # noqa: E402

SOURCE = HERE.parent / "2026-10-15_vCd0_atomic_raman" / "runs" / "vCd0_eps"


def distance(structure: Structure, centre, atom: int) -> float:
    return float(structure.lattice.get_distance_and_image(centre, structure[atom].frac_coords)[0])


def furthest(structure: Structure, centre, species: str) -> int:
    atoms = [a for a in range(len(structure)) if structure[a].specie.symbol == species]
    return max(atoms, key=lambda a: distance(structure, centre, a))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=SOURCE,
                        help="the atomic-Raman --displace-within root (default: its v_Cd(0) runs)")
    args = parser.parse_args()

    data = yaml.safe_load((args.source / "partial_hessian.yaml").read_text())
    provenance = data["provenance"]
    structure = Structure.from_dict(provenance["structure"])
    centre = provenance["defect_frac_coords"]
    u = float(provenance["distance_ang"])
    template = args.source / data["displacements"][0]["dir"]
    incar, kpoints = Incar.from_file(template / "INCAR"), Kpoints.from_file(template / "KPOINTS")
    if incar.get("ISPIN") != 2 or not incar.get("LEPSILON"):
        sys.exit(f"{template}/INCAR is not an ISPIN = 2 LEPSILON run: these runs must match the atomic-Raman ones")
    binary = vasp_binary_for(kpoints, incar)

    atoms = [furthest(structure, centre, "Cd"), furthest(structure, centre, "Te")]
    radius = float(provenance["displace_within_ang"])
    for atom in atoms:
        if distance(structure, centre, atom) <= radius:
            sys.exit(f"atom {atom} is within R = {radius} A of the source runs: nothing new to learn")

    root = HERE / "runs"
    entries, lines = [], []
    for atom in atoms:
        name = f"{structure[atom].specie.symbol}{atom}"
        for axis in range(3):
            for sign in (1, -1):
                moved = structure.copy()
                shift = np.zeros(3)
                shift[axis] = sign * u
                moved.translate_sites([atom], shift, frac_coords=False, to_unit_cell=False)
                directory = root / f"{name}_{'xyz'[axis]}{'+' if sign > 0 else '-'}"
                directory.mkdir(parents=True, exist_ok=True)
                Poscar(moved).write_file(directory / "POSCAR")
                incar.write_file(directory / "INCAR")
                kpoints.write_file(directory / "KPOINTS")
                (directory / "binary.txt").write_text(binary + "\n")
                entries.append({"dir": str(directory.relative_to(HERE)), "atom": atom, "axis": "xyz"[axis],
                                "sign": sign})
                lines.append(str(directory.relative_to(HERE)))

    (HERE / "dirs.txt").write_text("\n".join(lines) + "\n")
    manifest = {
        "structure": provenance["structure"],
        "defect_frac_coords": centre,
        "distance_ang": u,
        "atoms": [{"atom": a, "species": structure[a].specie.symbol,
                   "distance_from_vacancy_ang": round(distance(structure, centre, a), 3)} for a in atoms],
        "displacements": entries,
        "source": str(args.source.resolve()),
        "incar_and_kpoints_from": str(template.resolve()),
        "vasp_binary": binary,
    }
    (HERE / "far_atoms.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    for a in manifest["atoms"]:
        print(f"atom {a['atom']} ({a['species']}), {a['distance_from_vacancy_ang']} A from the vacancy")
    print(f"{len(lines)} runs in dirs.txt, +/- {u} A along x, y, z; {binary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
