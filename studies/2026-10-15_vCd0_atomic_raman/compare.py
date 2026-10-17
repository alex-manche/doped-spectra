#!/usr/bin/env python3
"""The verdict of the v_Cd(0) atomic-Raman validation (README.md).

The reference is the per-mode Raman of the 9 dimer-selected modes: 18
LEPSILON runs, each cell displaced along one mode
(examples/CdTe/cdte_figures/vCd0_raman.npz, frequencies and intensities).
The new route takes the same modes, those of the full 378-static
finite-displacement run (--full-fd), with the atomic Raman tensors of the
runs here: DFT within R of the vacancy, the bulk's outside.

Pass, at the largest finished R of 5.1, 5.5 and 6.0 A (6.0 once every run
is in): the dimer line's intensity over the strongest of the other eight
within 10% of the reference's (2334 / 242.8 = 9.6), and the three
strongest of the nine in the same order. Also printed for every finished
R: each line's intensity against the reference's and the sum rule; and
the projection's captured weight for each of the nine. R = 3 A is tried
too, and refused: two Cd the relaxation moved by more than 0.5 A sit
outside it.

    python compare.py --full-fd /rds/projects/s/scanlodo-nexgenna/cdte_ir/pbe/v_Cd_0/_IR     # exits 1 on a fail

Nothing is written into --full-fd: its modes are parsed through a scratch
directory of symlinks.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from pymatgen.core import Structure  # noqa: E402

from doped_spectra.atomic_raman import atomic_raman_spectrum, projected_raman_spectrum  # noqa: E402
from doped_spectra.geometry import sites_within  # noqa: E402

REFERENCE = REPO / "examples" / "CdTe" / "cdte_figures" / "vCd0_raman.npz"
TOLERANCE = 0.10


def view(full_fd: Path, scratch: Path) -> Path:
    root = scratch / "full_fd"
    root.mkdir()
    for name in ("phonopy_disp.yaml", "phonon_displacements", "born_charges"):
        os.symlink((full_fd / name).resolve(), root / name)
    return root


def within(radius: float, scratch: Path) -> Path:
    """The runs of the atoms within ``radius`` of the vacancy only."""
    source = HERE / "runs" / "vCd0_eps"
    data = yaml.safe_load((source / "partial_hessian.yaml").read_text())
    provenance = data["provenance"]
    atoms = set(sites_within(Structure.from_dict(provenance["structure"]), provenance["defect_frac_coords"], radius))
    root = scratch / f"R{radius:g}"
    (root / "phonon_displacements").mkdir(parents=True)
    kept = [e for e in data["displacements"] if e["atom"] in atoms]
    for entry in kept:
        os.symlink((source / entry["dir"]).resolve(), root / entry["dir"])
    provenance = {**provenance, "displace_within_ang": radius, "displaced_atoms": sorted(atoms)}
    (root / "partial_hessian.yaml").write_text(
        yaml.safe_dump({**data, "provenance": provenance, "displacements": kept}, sort_keys=False)
    )
    return root


def matched(spectrum, frequencies) -> np.ndarray:
    """The new route's intensity of each reference mode, by frequency."""
    out = []
    for f in frequencies:
        k = int(np.argmin(np.abs(spectrum.positions - f)))
        if abs(spectrum.positions[k] - f) > 0.1:
            sys.exit(f"no mode within 0.1 cm^-1 of the reference's {f:.2f}: are these the same modes?")
        out.append(spectrum.intensities[k])
    return np.asarray(out)


def verdict(label: str, new: np.ndarray, ref_f: np.ndarray, ref_i: np.ndarray) -> bool:
    dimer = int(np.argmax(ref_f))  # 153.58 cm^-1, the highest of the nine
    others = [k for k in range(len(ref_f)) if k != dimer]
    ratio_ref = ref_i[dimer] / ref_i[others].max()
    ratio_new = new[dimer] / new[others].max()
    top_ref, top_new = np.argsort(ref_i)[::-1][:3], np.argsort(new)[::-1][:3]
    ok = abs(ratio_new / ratio_ref - 1) <= TOLERANCE and list(top_ref) == list(top_new)
    print(f"\n{label}: dimer over the strongest other line {ratio_new:.2f} (reference {ratio_ref:.2f}); "
          f"top three {'the same' if list(top_ref) == list(top_new) else 'DIFFERENT'} -> {'PASS' if ok else 'FAIL'}")
    for f, a, b in zip(ref_f, ref_i, new):
        print(f"  {f:8.2f} cm^-1  per-mode {a:10.4g}  atomic {b:10.4g}  ratio {b / a:6.3f}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full-fd", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=REFERENCE,
                        help="per-mode frequencies and intensities (default: the real nine)")
    args = parser.parse_args()
    reference = np.load(args.reference)
    ref_f, ref_i = np.asarray(reference["freqs"]), np.asarray(reference["ints"])

    warnings.simplefilter("ignore")
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        modes = view(args.full_fd.resolve(), scratch)
        bulk = HERE / "runs" / "bulk_eps"
        passed = True
        verdicts = {}
        for radius in (3.0, 5.1, 5.5, 6.0):
            try:
                spectrum = atomic_raman_spectrum(within(radius, scratch), bulk_tensors=bulk, modes_from=modes)
            except FileNotFoundError:
                print(f"\nR = {radius:g} A: runs not all finished")
                continue
            except ValueError as exc:
                print(f"\nR = {radius:g} A: refused -- {exc}")
                continue
            verdicts[radius] = verdict(f"R = {radius:g} A", matched(spectrum, ref_f), ref_f, ref_i)
            print(f"  sum rule: {spectrum.metadata['sum_rule']['status']}, "
                  f"{spectrum.metadata['sum_rule']['relative']:.2%}")
        judged = [r for r in verdicts if r >= 5.1]
        passed = bool(judged) and verdicts[max(judged)]
        print(f"\nverdict at R = {max(judged):g} A: {'PASS' if passed else 'FAIL'}" if judged else "\nno radius >= 5.1 A finished")
        projected = projected_raman_spectrum(modes, bulk)
        captured = np.asarray(projected.metadata["projection"]["captured_weight"])
        print("\nprojection, captured weight of each reference mode:")
        positions = {int(j): f for j, f in enumerate(_frequencies(modes))}
        for f in ref_f:
            j = min(positions, key=lambda k: abs(positions[k] - f))
            print(f"  {f:8.2f} cm^-1  {captured[j]:.3f}{'  (not described)' if captured[j] < 0.8 else ''}")
    return 0 if passed else 1


def _frequencies(modes: Path) -> np.ndarray:
    from doped_spectra.ir import gamma_modes

    return gamma_modes(modes)[0]


if __name__ == "__main__":
    sys.exit(main())
