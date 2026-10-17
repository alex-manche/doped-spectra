#!/usr/bin/env python3
"""Write the 50 rattled statics of the v_Cd(0) potential check (README.md).

runs/rattled/rattle-001 ... rattle-050: the relaxed v_Cd(0) cell with every
atom moved uniformly within 0.04 A (Zhou et al., arXiv:2509.00498), plain
force statics at ISPIN = 2 with zero moments (inputs.force_ispin2),
Gamma-only, the package's own INCAR at the fixtures' ENCUT = 450 eV, as the
atomic-Raman runs. 40 train the potential and 10 are held out (spec ir
mlip-data --hold-out 0.2).

The cell is the one the atomic-Raman runs use, read from
../2026-10-15_vCd0_atomic_raman/runs/vCd0_eps/partial_hessian.yaml: the
potential is validated against those runs, so the two must be one cell.
Run that folder's generate.py first, or pass --structure, which is then
checked against it when it exists.

    python generate.py [--structure POSCAR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from pymatgen.core import Structure  # noqa: E402
from pymatgen.io.vasp.inputs import Incar, Kpoints  # noqa: E402

from doped_spectra.inputs import force_ispin2  # noqa: E402
from doped_spectra.ir import write_rattled_statics  # noqa: E402
from doped_spectra.vasp_binary import vasp_binary_for  # noqa: E402

COUNT, AMPLITUDE, SEED = 50, 0.04, 0
VALIDATION_RUNS = HERE.parent / "2026-10-15_vCd0_atomic_raman" / "runs" / "vCd0_eps" / "partial_hessian.yaml"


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


def validation_cell() -> Structure | None:
    if not VALIDATION_RUNS.exists():
        return None
    return Structure.from_dict(yaml.safe_load(VALIDATION_RUNS.read_text())["provenance"]["structure"])


def same_cell(a: Structure, b: Structure) -> float:
    """The largest distance between matching atoms, or inf for another
    atom order or lattice."""
    if [s.specie.symbol for s in a] != [s.specie.symbol for s in b]:
        return float("inf")
    if not np.allclose(a.lattice.matrix, b.lattice.matrix, atol=1e-4):
        return float("inf")
    delta = np.asarray(a.frac_coords) - np.asarray(b.frac_coords)
    delta -= np.rint(delta)
    return float(np.linalg.norm(delta @ a.lattice.matrix, axis=1).max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--structure", type=Path, default=None)
    args = parser.parse_args()

    reference = validation_cell()
    if args.structure is None and reference is None:
        sys.exit(f"no {VALIDATION_RUNS}: run ../2026-10-15_vCd0_atomic_raman/generate.py first, or pass --structure")
    structure = Structure.from_file(args.structure) if args.structure else reference
    if reference is not None and args.structure is not None:
        moved = same_cell(structure, reference)
        if moved > 1e-3:
            sys.exit(f"{args.structure} is not the cell of {VALIDATION_RUNS} (atoms up to {moved:.3g} A apart)")

    kpoints = Kpoints.gamma_automatic((1, 1, 1))
    root = HERE / "runs" / "rattled"
    with force_ispin2(structure, source="studies/2026-10-15_vCd0_mlip"):
        dirs, record = write_rattled_statics(structure, root, COUNT, AMPLITUDE, SEED,
                                             incar_settings={"ENCUT": fixture_encut()}, kpoints=kpoints)
    for directory in dirs:
        incar = Incar.from_file(directory / "INCAR")
        (directory / "binary.txt").write_text(vasp_binary_for(kpoints, incar) + "\n")
    (root / "rattled.yaml").write_text(yaml.safe_dump(
        {**record, "cell_from": str(args.structure or VALIDATION_RUNS)}, sort_keys=False))
    (HERE / "dirs.txt").write_text("\n".join(str(d.relative_to(HERE)) for d in dirs) + "\n")
    print(f"{len(dirs)} rattled statics of the {len(structure)}-atom cell from {args.structure or VALIDATION_RUNS}, "
          f"every atom within {AMPLITUDE} A; dirs.txt has {len(dirs)} lines")


if __name__ == "__main__":
    main()
