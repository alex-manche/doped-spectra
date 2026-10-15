#!/usr/bin/env python3
"""Write the inputs of the v_Cd(0) atomic-Raman validation (README.md).

- runs/vCd0_eps: spec ir setup --displace-within 6 --with-epsilon on the
  relaxed v_Cd(0) cell, around the vacancy: 28 atoms, 168 LEPSILON statics,
  nearest first, in stages to 5.1, 5.5 and 6.0 A.
- runs/bulk_eps: spec ir setup --with-epsilon on the 64-atom bulk cell of
  tests/data/CdTe_bulk_IR, Phonopy's symmetry-reduced displacements: the
  bulk Raman tensors for the atoms outside R, Gamma-only like the defect.

Both at ISPIN = 2 with zero moments (inputs.force_ispin2), and at the
fixtures' ENCUT = 450 eV, which --check-against also requires of the full
IR run. dirs.txt lists
the bulk's two runs first, then the defect's by distance from the vacancy,
so the four Te within 3 A finish first.

The v_Cd(0) cell defaults to the one in
tests/data/CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR (PBE-relaxed, Te-Te dimer 2.829
A, 13.0868 A cube). --structure takes the full run's own POSCAR instead,
and --check-against refuses a cell that is not the full IR run's, atom
for atom: spec raman parse --modes-from needs the two to be one cell.

    python generate.py [--structure POSCAR] [--check-against FULL_RUN/phonopy_disp.yaml]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import phonopy  # noqa: E402
from pymatgen.core import Lattice, Structure  # noqa: E402
from pymatgen.io.vasp.inputs import Kpoints, Incar  # noqa: E402

from doped_spectra.inputs import force_ispin2  # noqa: E402
from doped_spectra.ir import generate_ir_calculation  # noqa: E402
from doped_spectra.phonons import phonopy_to_pmg  # noqa: E402
from doped_spectra.vasp_binary import vasp_binary_for  # noqa: E402

# Within 5.0 A the bulk tensors would refuse the cell: two second-shell
# Cd the relaxation moved 0.51 and 0.57 A from their bulk sites sit at
# 5.00 and 5.08 A. R = 5.1 A takes them in (16 atoms, 96 runs); the runs
# go on to 6.0 A (28 atoms, 168), nearest first, because on the bond-model
# dry run the weak lines and the sum rule were still converging there.
RADIUS = 6.0
STAGES = (5.1, 5.5, 6.0)
NMR_OUTCAR = REPO / "tests" / "data" / "CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR"
BULK = REPO / "tests" / "data" / "CdTe_bulk_IR" / "phonopy_disp.yaml"


def fixture_encut() -> float:
    """ENCUT of the CdTe fixtures, from the bulk IR runs' own INCAR (450
    eV), the setting of the v_Cd(0) runs too. The package's INCARs set
    none, and VASP would take the POTCARs' largest ENMAX, 274 eV."""
    import warnings

    from pymatgen.io.vasp.outputs import Vasprun

    path = REPO / "tests" / "data" / "CdTe_bulk_IR" / "phonon_displacements" / "disp-001" / "vasprun.xml"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = Vasprun(str(path), parse_dos=False, parse_eigen=False, parse_potcar_file=False)
    return float(run.incar["ENCUT"])


def from_outcar(path: Path) -> Structure:
    lines = path.read_text(errors="replace").splitlines()
    i = next(k for k, line in enumerate(lines) if "direct lattice vectors" in line)
    lattice = np.array([[float(x) for x in lines[i + 1 + r].split()[:3]] for r in range(3)])
    j = next(k for k, line in enumerate(lines) if "position of ions in fractional coordinates" in line)
    frac = np.array([[float(x) for x in lines[j + 1 + r].split()[:3]] for r in range(63)])
    return Structure(Lattice(lattice), ["Cd"] * 31 + ["Te"] * 32, frac)


def check_against(structure: Structure, phonopy_yaml: Path, encut: float) -> None:
    incar = phonopy_yaml.parent / "phonon_displacements" / "disp-001" / "INCAR"
    if not incar.exists():
        sys.exit(f"no {incar}: cannot check the full run's ENCUT")
    if abs(float(Incar.from_file(incar).get("ENCUT", 0.0)) - encut) > 1e-6:
        sys.exit(f"{incar}: ENCUT is not {encut:g} eV, the bulk fixture's; the runs here would not match it")
    full = phonopy_to_pmg(phonopy.load(phonopy_yaml, produce_fc=False, is_nac=False).supercell)
    if [s.specie.symbol for s in full] != [s.specie.symbol for s in structure]:
        sys.exit(f"{phonopy_yaml}: another atom order or count than this cell; pass --structure its POSCAR")
    delta = np.asarray(full.frac_coords) - np.asarray(structure.frac_coords)
    delta -= np.rint(delta)
    moved = float(np.linalg.norm(delta @ structure.lattice.matrix, axis=1).max())
    if moved > 1e-3 or not np.allclose(full.lattice.matrix, structure.lattice.matrix, atol=1e-4):
        sys.exit(f"{phonopy_yaml}: atoms up to {moved:.3g} A from this cell's; pass --structure its POSCAR")
    print(f"same cell as {phonopy_yaml} (atoms within {moved:.1e} A)")


def vacancy_site(structure: Structure, bulk: Structure) -> list[float]:
    from doped.utils.parsing import get_defect_type_site_idxs_and_unrelaxed_structure

    kind, index, _, _ = get_defect_type_site_idxs_and_unrelaxed_structure(bulk, structure)
    assert kind == "vacancy", kind
    return [float(c) for c in bulk[index].frac_coords]


def record(directories: list[Path], kpoints: Kpoints) -> None:
    for directory in directories:
        incar = Incar.from_file(directory / "INCAR")
        (directory / "binary.txt").write_text(vasp_binary_for(kpoints, incar) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--structure", type=Path, default=None)
    parser.add_argument("--check-against", type=Path, default=None)
    args = parser.parse_args()

    structure = Structure.from_file(args.structure) if args.structure else from_outcar(NMR_OUTCAR)
    encut = fixture_encut()
    if args.check_against:
        check_against(structure, args.check_against, encut)
    bulk = phonopy_to_pmg(phonopy.load(BULK, produce_fc=False, is_nac=False).supercell)
    centre = vacancy_site(structure, bulk)
    kpoints = Kpoints.gamma_automatic((1, 1, 1))

    with force_ispin2(structure, source="studies/2026-10-15_vCd0_atomic_raman"):
        defect = generate_ir_calculation(
            structure, HERE / "runs" / "vCd0_eps", displace_within=RADIUS,
            defect_frac_coords=centre, with_epsilon=True, kpoints=kpoints,
            phonon_incar_settings={"ENCUT": encut}, born_incar_settings={"ENCUT": encut},
        )
    with force_ispin2(bulk, source="studies/2026-10-15_vCd0_atomic_raman"):
        reference = generate_ir_calculation(bulk, HERE / "runs" / "bulk_eps", with_epsilon=True, kpoints=kpoints,
                                            phonon_incar_settings={"ENCUT": encut},
                                            born_incar_settings={"ENCUT": encut})

    order = _by_distance(structure, centre)
    record(reference["displacement_dirs"] + list(defect["displacement_dirs"]), kpoints)
    lines = [str(d.relative_to(HERE)) for d in reference["displacement_dirs"]] + [str(d.relative_to(HERE)) for d in order]
    (HERE / "dirs.txt").write_text("\n".join(lines) + "\n")
    distances = [structure.lattice.get_distance_and_image(centre, structure[a].frac_coords)[0]
                 for a in defect["displaced_atoms"]]
    stages = ", ".join(f"lines 1-{2 + 6 * sum(d <= r for d in distances)} reach {r:g} A" for r in STAGES)
    print(f"vacancy at {np.round(centre, 4).tolist()}; {len(defect['displaced_atoms'])} atoms within {RADIUS:g} A, "
          f"{len(defect['displacement_dirs'])} runs + {len(reference['displacement_dirs'])} bulk; {stages}")


def _by_distance(structure: Structure, centre) -> list[Path]:
    """The defect's run directories, nearest displaced atom first."""
    import yaml

    data = yaml.safe_load((HERE / "runs" / "vCd0_eps" / "partial_hessian.yaml").read_text())
    distance = {
        int(atom): structure.lattice.get_distance_and_image(centre, structure[int(atom)].frac_coords)[0]
        for atom in data["provenance"]["displaced_atoms"]
    }
    entries = sorted(data["displacements"], key=lambda e: (distance[e["atom"]], e["atom"]))
    return [HERE / "runs" / "vCd0_eps" / e["dir"] for e in entries]


if __name__ == "__main__":
    main()
