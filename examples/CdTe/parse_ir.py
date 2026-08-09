#!/usr/bin/env python
"""Parse finished IR (Phonopy displacements + LEPSILON) VASP calculations
into a Gamma-point IR spectrum.

Usage
-----
    python parse_ir.py v_Cd_0_IR/ [--drop-below-cm1 5] [--npz spectrum.npz]

``v_Cd_0_IR/`` is the directory written by ``setup_ir.py``: it must contain
``phonopy_disp.yaml``, one ``vasprun.xml`` per
``phonon_displacements/disp-*/`` and ``born_charges/vasprun.xml``, all now
populated by finished VASP runs.

As a side effect (standard Phonopy bookkeeping, reusable with other tools)
this writes ``FORCE_SETS`` in ``v_Cd_0_IR/``.
"""

from __future__ import annotations

import argparse

from doped_spectroscopy.ir import gamma_point_ir_spectrum


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "ir_dir", help="Directory written by setup_ir.py, now with finished VASP outputs"
    )
    parser.add_argument(
        "--drop-below-cm1",
        type=float,
        default=5.0,
        help="Discard acoustic/imaginary modes below this frequency (default: 5.0)",
    )
    parser.add_argument(
        "--npz",
        default=None,
        help="Optional path to also save positions/intensities as a .npz file",
    )
    args = parser.parse_args()

    spectrum = gamma_point_ir_spectrum(args.ir_dir, drop_below_cm1=args.drop_below_cm1)

    print(f"{len(spectrum.positions)} IR-active mode(s) above {args.drop_below_cm1} cm^-1:")
    for i in spectrum.intensities.argsort()[::-1]:
        print(f"  {spectrum.positions[i]:9.2f} cm^-1   I = {spectrum.intensities[i]:.4g}")

    if args.npz:
        import numpy as np

        np.savez(args.npz, positions=spectrum.positions, intensities=spectrum.intensities)
        print(f"Saved to {args.npz}")


if __name__ == "__main__":
    main()
