#!/usr/bin/env python3
"""Write the inputs of the stress-sign measurement and the v_Cd(0) elastic
dipole (README.md).

Stage 1, required:
- runs/sign_a0.99, runs/sign_a1.00, runs/sign_a1.01: primitive CdTe at
  0.99, 1.00 and 1.01 times the fixtures' lattice parameter (6.5434 A),
  static, Gamma-centred 8x8x8. Pressure must rise on compression: which
  way VASP prints it settles the sign xrd.py needs.
- runs/elastic: primitive CdTe, IBRION = 6, ISIF = 3, the same mesh: the
  elastic constants ("TOTAL ELASTIC MODULI").
- runs/vCd0_gamma, runs/bulk_gamma: the relaxed v_Cd(0) cell and the 64-atom
  bulk at the same 13.087 A, static, Gamma only like the relaxation: the
  residual stresses of the elastic dipole.

Stage 2, optional: runs/vCd0_k222, runs/bulk_k222, the same pair on a
Gamma-centred 2x2x2 mesh, for how far Gamma-only stresses are from
converged.

All at ISPIN = 2 with zero moments (inputs.force_ispin2) and ENCUT = 450 eV,
the fixtures' value; the package's static INCAR otherwise.

    python generate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import phonopy  # noqa: E402
from pymatgen.core import Lattice, Structure  # noqa: E402
from pymatgen.io.vasp.inputs import Incar, Kpoints, Poscar  # noqa: E402

from doped_spectra.inputs import force_ispin2, phonon_incar  # noqa: E402
from doped_spectra.phonons import phonopy_to_pmg  # noqa: E402
from doped_spectra.vasp_binary import vasp_binary_for  # noqa: E402

A = 6.5434
ENCUT = 450.0
NMR_OUTCAR = REPO / "tests" / "data" / "CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR"
BULK = REPO / "tests" / "data" / "CdTe_bulk_IR" / "phonopy_disp.yaml"


def primitive(scale: float) -> Structure:
    a = A * scale
    return Structure(Lattice([[0, a / 2, a / 2], [a / 2, 0, a / 2], [a / 2, a / 2, 0]]), ["Cd", "Te"],
                     [[0, 0, 0], [0.25, 0.25, 0.25]])


def vcd0() -> Structure:
    """The relaxed v_Cd(0) cell, as the atomic-Raman runs take it."""
    lines = NMR_OUTCAR.read_text(errors="replace").splitlines()
    i = next(k for k, line in enumerate(lines) if "direct lattice vectors" in line)
    lattice = np.array([[float(x) for x in lines[i + 1 + r].split()[:3]] for r in range(3)])
    j = next(k for k, line in enumerate(lines) if "position of ions in fractional coordinates" in line)
    frac = np.array([[float(x) for x in lines[j + 1 + r].split()[:3]] for r in range(63)])
    return Structure(Lattice(lattice), ["Cd"] * 31 + ["Te"] * 32, frac)


def write(name: str, structure: Structure, incar: Incar, kpoints: Kpoints) -> str:
    directory = HERE / "runs" / name
    directory.mkdir(parents=True, exist_ok=True)
    Poscar(structure).write_file(directory / "POSCAR")
    incar.write_file(directory / "INCAR")
    kpoints.write_file(directory / "KPOINTS")
    (directory / "binary.txt").write_text(vasp_binary_for(kpoints, incar) + "\n")
    return f"runs/{name}"


def main() -> None:
    mesh, gamma, k222 = (Kpoints.gamma_automatic((8, 8, 8)), Kpoints.gamma_automatic((1, 1, 1)),
                         Kpoints.gamma_automatic((2, 2, 2)))
    bulk = phonopy_to_pmg(phonopy.load(BULK, produce_fc=False, is_nac=False).supercell)
    defect = vcd0()
    if not np.allclose(defect.lattice.matrix, bulk.lattice.matrix, atol=1e-3):
        sys.exit("the v_Cd(0) cell and the bulk supercell are not the same fixed cell")
    stage1, stage2 = [], []
    with force_ispin2(primitive(1.0), source="studies/2026-10-15_xrd_stress_sign"):
        for scale in (0.99, 1.00, 1.01):
            stage1.append(write(f"sign_a{scale:.2f}", primitive(scale), phonon_incar({"ENCUT": ENCUT}), mesh))
        elastic = phonon_incar({"ENCUT": ENCUT, "IBRION": 6, "ISIF": 3, "NFREE": 2, "POTIM": 0.015, "NSW": 1})
        stage1.append(write("elastic", primitive(1.0), elastic, mesh))
    with force_ispin2(defect, source="studies/2026-10-15_xrd_stress_sign"):
        stage1.append(write("vCd0_gamma", defect, phonon_incar({"ENCUT": ENCUT}), gamma))
        stage2.append(write("vCd0_k222", defect, phonon_incar({"ENCUT": ENCUT}), k222))
    with force_ispin2(bulk, source="studies/2026-10-15_xrd_stress_sign"):
        stage1.append(write("bulk_gamma", bulk, phonon_incar({"ENCUT": ENCUT}), gamma))
        stage2.append(write("bulk_k222", bulk, phonon_incar({"ENCUT": ENCUT}), k222))
    (HERE / "dirs.txt").write_text("\n".join(stage1 + stage2) + "\n")
    print(f"{len(stage1)} runs in stage 1 (lines 1-{len(stage1)} of dirs.txt), {len(stage2)} more in stage 2")


if __name__ == "__main__":
    main()
