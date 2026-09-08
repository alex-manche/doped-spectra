#!/usr/bin/env python3
"""Write the two VASP inputs that settle how VASP normalises A_iso --
the ``<S_z>`` prefactor question that blocks ``paramagnetic.py``.

The experiment (one hydrogen atom in a box, then two of them far apart
in a doubled box) is deliberately the cheapest thing that can answer it:
no U, no hybrid, no transition metal, a few minutes each. It is
**bookkeeping, not physics** -- which is the point. Whether VASP divides
the hyperfine coupling by the cell's total ``<S_z>`` is a question about
normalisation, and the functional cannot change the answer.

    cell A: 1 H, box L,        NUPDOWN=1 -> M = 1 muB -> <S_z> = 1/2
    cell B: 2 H, box 2L x L x L, NUPDOWN=2 -> M = 2 muB -> <S_z> = 1

If the hypothesis is right, ``A_VASP`` in cell B is **half** of cell A's,
and ``A_VASP * <S_z>`` is the same in both. If it is not, the
normalisation assumption is wrong and no contact-shift conversion should
be written on top of it -- see ``analyse.py``, which states the pass
criterion and applies it.

``NUPDOWN`` is not optional here. Two hydrogen atoms 10 A apart converge
just as happily to an antiferromagnetic arrangement with M = 0, which
would make ``<S_z>`` zero and the whole comparison meaningless. Fixing
the moment per cell is what makes ``magnetic_order="FM"`` a true
statement about these directories rather than a label.

Deliberately calls this project's own, UNMODIFIED production functions
(``doped_spectra.nmr.generate_nmr_calculation`` /
``inputs.nmr_hyperfine_incar``), following
``scripts/xas_diagnostics/generate_variants.py``: every INCAR here is
exactly what the real pipeline writes, so the experiment also exercises
the setup path it is meant to validate. Nothing under ``doped_spectra/``
is touched by running this.

Usage
-----
    python generate_inputs.py --output-dir sz_convention_out

``--gamma-h`` **defaults to CODATA's own value** for the free proton
(``nmr.proton_gyromagnetic_ratio_mhz_per_t``, i.e.
``scipy.constants.physical_constants``), and stays an override.

It used to be required, on the grounds that this package sources no
gyromagnetic ratios. That was the wrong call for *this* nucleus: 1H is a
bare proton, so its ratio is a fundamental constant rather than a
nuclear-data-table entry, and making a human type it into an experiment
whose entire purpose is to eliminate bookkeeping errors is exactly the
data-entry point that experiment exists to remove. (It is not a
precedent: CODATA says nothing about 23Na, 31P, 113Cd or 125Te, which
remain absent from the table until a compilation is read.)

Note the invariance test itself is **independent of the value** anyway:
it is a common multiplicative factor in both cells, so it cancels in the
ratio. It matters only for the secondary, absolute cross-check against
the ~1420 MHz hydrogen splitting (``analyse.py``).

Needs a real H POTCAR, which this script never fabricates (POTCARs are
licensed VASP data). Pass ``--potcar`` to have it copied into both
directories, or drop your own in afterwards.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pymatgen.core import Lattice, Structure

from doped_spectra.nmr import (
    generate_nmr_calculation,
    ngyromag_for,
    proton_gyromagnetic_ratio_mhz_per_t,
)

# One H at a box corner, then two at opposite ends of a box doubled along
# x. 10 A is comfortably beyond any 1s overlap, and doubling only one
# axis keeps the other two periodic distances identical between the
# cells, so the two atoms' local environments are as alike as a periodic
# calculation allows.
DEFAULT_BOX_ANGSTROM = 10.0


def build_cells(box: float) -> dict[str, Structure]:
    return {
        "one_h": Structure(Lattice.cubic(box), ["H"], [[0.0, 0.0, 0.0]]),
        "two_h": Structure(
            Lattice.from_parameters(2 * box, box, box, 90, 90, 90),
            ["H", "H"],
            [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--gamma-h", type=float, default=None,
        help="gamma/2pi for 1H in MHz/T. Defaults to CODATA's free-proton "
             "value via scipy (see this script's docstring); override only "
             "to reproduce someone else's number. The invariance check does "
             "not depend on it at all; the absolute ~1420 MHz cross-check "
             "does.",
    )
    parser.add_argument("--output-dir", default="sz_convention_out")
    parser.add_argument("--box", type=float, default=DEFAULT_BOX_ANGSTROM, help="box edge, Angstrom")
    parser.add_argument(
        "--encut", type=float, default=500.0,
        help="ENCUT (eV). Higher than a bulk calculation would need: the "
             "contact coupling samples the spin density *at* the nucleus, "
             "which is the least converged thing in a plane-wave basis. "
             "Same value in both cells, which is what the comparison needs.",
    )
    parser.add_argument("--potcar", default=None, help="real H POTCAR, copied into both directories")
    args = parser.parse_args(argv)

    # Resolved here rather than as an argparse default so the source is
    # printed with the value: an experiment about bookkeeping should say
    # where its one input number came from.
    gamma_h = args.gamma_h
    if gamma_h is None:
        gamma_h = proton_gyromagnetic_ratio_mhz_per_t()
        print(f"gamma(1H)/2pi = {gamma_h} MHz/T  (CODATA, via scipy.constants)")
    else:
        print(f"gamma(1H)/2pi = {gamma_h} MHz/T  (supplied on the command line)")

    output_dir = Path(args.output_dir)
    written = []
    for name, structure in build_cells(args.box).items():
        n_atoms = len(structure)
        info = generate_nmr_calculation(
            structure,
            output_dir / name,
            calc_type="hyperfine",
            # Via the table (which now carries 1H from CODATA) rather
            # than an inline override, so the ordering helper and the
            # sourced entry are both exercised.
            ngyromag=ngyromag_for(structure, {"H": gamma_h}),
            magnetic_order="FM",
            incar_settings={
                "ENCUT": args.encut,
                # The whole point: one unpaired electron per atom, all
                # aligned. Without NUPDOWN the two-atom cell can converge
                # antiferromagnetically (M = 0) and the comparison
                # silently measures nothing.
                "NUPDOWN": n_atoms,
                "MAGMOM": f"{n_atoms}*1.0",
                # An isolated atom in a large box: LREAL=False (the
                # package default) is fine and more accurate here, and
                # the cell is small enough that it costs nothing.
            },
            potcar_path=args.potcar,
        )
        written.append(info)
        print(f"wrote {info['output_dir']}  (NUPDOWN={n_atoms}, <S_z> = {n_atoms / 2})")

    print(
        "\nRun VASP in each directory, then:\n"
        f"  python {Path(__file__).with_name('analyse.py')} {output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
