#!/usr/bin/env python3
"""Write the inputs of the eps displacement-noise test (see README.md).

One Cd atom of the 64-atom CdTe cell of tests/data/CdTe_bulk_IR is moved
+/- u along x, for u = 0.005, 0.01, 0.02 and 0.04 A, with LEPSILON at
EDIFF = 1e-6 and 1e-8, and LCALCEPS at u = 0.01 and 0.02 A with EDIFF =
1e-8: 20 runs. The INCARs are the package's own
(inputs.raman_dielectric_incar, NCORE = 1) with the fixture's ENCUT = 450
eV, at ISPIN = 2 with MAGMOM = 64*0.0 (inputs.force_ispin2), as every new
VASP 6.6.0 run here must be.

    python generate.py            # writes runs/ and dirs.txt next to this file
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import phonopy  # noqa: E402
from pymatgen.io.vasp.inputs import Kpoints, Poscar  # noqa: E402

from doped_spectra.inputs import force_ispin2, raman_dielectric_incar  # noqa: E402
from doped_spectra.phonons import phonopy_to_pmg  # noqa: E402
from doped_spectra.vasp_binary import vasp_binary_for  # noqa: E402

CASES = (
    [("lepsilon", ediff, u) for ediff in (1e-6, 1e-8) for u in (0.005, 0.01, 0.02, 0.04)]
    + [("lcalceps", 1e-8, u) for u in (0.01, 0.02)]
)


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


def main() -> None:
    cell = phonopy_to_pmg(phonopy.load(
        REPO / "tests" / "data" / "CdTe_bulk_IR" / "phonopy_disp.yaml", produce_fc=False, is_nac=False,
    ).supercell)
    assert cell[0].specie.symbol == "Cd" and np.allclose(cell[0].frac_coords, 0)
    kpoints = Kpoints.gamma_automatic((1, 1, 1))
    encut = fixture_encut()
    names = []
    with force_ispin2(cell, source="studies/2026-10-15_eps_displacement_noise"):
        for method, ediff, u in CASES:
            incar = raman_dielectric_incar({"EDIFF": ediff, "ENCUT": encut}, method=method)
            for sign, label in ((1, "plus"), (-1, "minus")):
                name = f"{method}_ediff{ediff:.0e}_u{u:g}_{label}"
                directory = HERE / "runs" / name
                directory.mkdir(parents=True, exist_ok=True)
                moved = cell.copy()
                moved.translate_sites([0], [sign * u, 0.0, 0.0], frac_coords=False)
                Poscar(moved).write_file(directory / "POSCAR")
                incar.write_file(directory / "INCAR")
                kpoints.write_file(directory / "KPOINTS")
                (directory / "binary.txt").write_text(vasp_binary_for(kpoints, incar) + "\n")
                names.append(f"runs/{name}")
    (HERE / "dirs.txt").write_text("\n".join(names) + "\n")
    print(f"wrote {len(names)} runs under {HERE / 'runs'}")


if __name__ == "__main__":
    main()
