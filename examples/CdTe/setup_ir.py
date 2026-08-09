#!/usr/bin/env python
"""Generate Phonopy displacement + LEPSILON VASP inputs for the IR workflow.

Usage
-----
    python setup_ir.py v_Cd_0/ [-o v_Cd_0_IR] [--potcar v_Cd_0/POTCAR]

``v_Cd_0/`` should contain the relaxed structure of a doped defect
supercell (a ``CONTCAR``, or a ``POSCAR`` if you've already copied/renamed
it) and, ideally, the ``POTCAR`` used for the relaxation (copied verbatim
into every generated directory — displacements/LEPSILON don't change
species or their ordering, so there is no need to regenerate it from a
local pseudopotential library).

Writes, under the output directory (default ``<relaxed_dir>_IR``):

    phonopy_disp.yaml                      # displacement dataset bookkeeping
    phonon_displacements/disp-001/{POSCAR,INCAR,KPOINTS}
    phonon_displacements/disp-002/...
    born_charges/{POSCAR,INCAR,KPOINTS}    # undisplaced cell, LEPSILON

Run these on your HPC, then see ``parse_ir.py`` to turn the results into an
IR spectrum.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pymatgen.core import Structure

from doped_spectroscopy.ir import generate_ir_calculation


def _find_structure_file(relaxed_dir: Path) -> Path:
    for name in ("CONTCAR", "POSCAR"):
        candidate = relaxed_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No CONTCAR or POSCAR found in {relaxed_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "relaxed_dir",
        type=Path,
        help="Directory with the relaxed CONTCAR/POSCAR (and ideally POTCAR) "
        "of the (defect) supercell",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Where to write the displacement/LEPSILON folders "
        "(default: <relaxed_dir>_IR)",
    )
    parser.add_argument(
        "--distance",
        type=float,
        default=0.01,
        help="Finite-displacement magnitude in Angstrom (default: 0.01)",
    )
    parser.add_argument(
        "--potcar",
        type=Path,
        default=None,
        help="POTCAR to copy into every generated directory "
        "(default: <relaxed_dir>/POTCAR if present)",
    )
    args = parser.parse_args()

    structure = Structure.from_file(_find_structure_file(args.relaxed_dir))

    output_dir = args.output_dir or args.relaxed_dir.parent / f"{args.relaxed_dir.name}_IR"
    potcar_path = args.potcar
    if potcar_path is None:
        default_potcar = args.relaxed_dir / "POTCAR"
        if default_potcar.exists():
            potcar_path = default_potcar

    info = generate_ir_calculation(
        structure, output_dir, distance=args.distance, potcar_path=potcar_path
    )

    n = len(info["displacement_dirs"])
    print(f"Wrote {n} displacement folder(s) to {output_dir / 'phonon_displacements'}")
    print(f"Wrote LEPSILON (Born charges) folder to {info['born_charges_dir']}")
    print(f"Displacement dataset saved to {info['phonopy_yaml']}")
    if potcar_path is None:
        print(
            "No POTCAR copied (pass --potcar, or put one in the relaxed_dir) "
            "-- add one to every folder before submitting."
        )


if __name__ == "__main__":
    main()
