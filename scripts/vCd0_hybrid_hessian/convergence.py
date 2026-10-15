#!/usr/bin/env python3
"""How the v_Cd(0) Te-Te dimer stretch and the IR spectrum converge with
R, for each filler, against the full finite-displacement result.

Reads a fixture written by ``extract_fixture.py``. For each R up to the
fixture's own radius it keeps the statics of the atoms within R, exactly
what ``spec ir setup --displace-within R`` would have run, and parses them
with each filler:

- ``clamped``: the partial Hessian;
- ``bulk``: bulk force constants from ``--bulk-fc`` (by default the
  64-atom ``tests/data/CdTe_bulk_IR``).

A radius the bulk filler refuses (an atom outside it more than 0.5 A from
its bulk site, as two second-shell Cd of the relaxed v_Cd(0) are within
5.08 A) is recorded as refused, with the reason.

Per (R, filler) it reports the dimer stretch (the mode with the largest
weight on the two dimer atoms), its weight, and how far the IR spectrum
is from the full one: the L1 distance between the two, each broadened
with a Gaussian of ``--fwhm`` cm^-1, over the L1 norm of the full one.

Usage
-----
    python convergence.py --fixture tests/data/CdTe_vCd0_IR_near
    python convergence.py --fixture DIR --radii 3 5.1 6 --markdown table.md --figure convergence.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from pymatgen.core import Structure  # noqa: E402

from doped_spectra import ir  # noqa: E402
from doped_spectra.core import Spectrum  # noqa: E402
from doped_spectra.geometry import sites_within  # noqa: E402
from doped_spectra.hessian import BulkFiller  # noqa: E402
from doped_spectra.phonons import rank_modes_by_character  # noqa: E402


def subset(fixture: Path, radius: float, scratch: Path) -> tuple[Path, int]:
    """A displace_within directory holding the fixture's statics of the
    atoms within ``radius`` only, as symlinks."""
    import yaml

    data = yaml.safe_load((fixture / "partial_hessian.yaml").read_text())
    provenance = data["provenance"]
    structure = Structure.from_dict(provenance["structure"])
    if radius > provenance["displace_within_ang"] + 1e-9:
        raise ValueError(f"R = {radius} is past the fixture's own {provenance['displace_within_ang']} A")
    atoms = set(sites_within(structure, provenance["defect_frac_coords"], radius))
    root = scratch / f"R{radius:g}"
    (root / "phonon_displacements").mkdir(parents=True)
    os.symlink((fixture / "born_charges").resolve(), root / "born_charges")
    kept = [entry for entry in data["displacements"] if entry["atom"] in atoms]
    for entry in kept:
        os.symlink((fixture / entry["dir"]).resolve(), root / entry["dir"])
    provenance = {**provenance, "displace_within_ang": float(radius), "displaced_atoms": sorted(atoms)}
    with open(root / "partial_hessian.yaml", "w") as handle:
        yaml.safe_dump({**data, "provenance": provenance, "displacements": kept}, handle, sort_keys=False)
    return root, len(atoms)


def broadened(positions, intensities, fwhm: float, grid: np.ndarray) -> np.ndarray:
    spectrum = Spectrum(positions=positions, intensities=intensities, kind="ir", units="cm-1", is_stick=True)
    return spectrum.broadened(grid, fwhm=fwhm, shape="gaussian")[1]


def dimer_mode(freqs, eig, structure: Structure, dimer: list[int]) -> dict:
    row = rank_modes_by_character(freqs, eig, structure, dimer)[0]
    return {"frequency_cm1": row["frequency_cm1"], "weight": row["weight"], "stretch": row["stretch"]}


def converge(fixture: Path, bulk_fc: Path, radii: list[float], fwhm: float) -> dict:
    reference = json.loads((fixture / "reference_full_fd.json").read_text())
    import yaml

    structure = Structure.from_dict(yaml.safe_load((fixture / "partial_hessian.yaml").read_text())["provenance"]["structure"])
    dimer = reference["dimer"]["atoms"]
    full = reference["dimer"]["modes_by_weight"][0]
    grid = np.linspace(0.0, 1.1 * max(reference["frequencies_cm1"]) + 5 * fwhm, 4000)
    full_ir = broadened(reference["ir_spectrum"]["positions_cm1"], reference["ir_spectrum"]["intensities"], fwhm, grid)
    fillers = {"clamped": None, "bulk": BulkFiller(bulk_fc)}

    rows = []
    with tempfile.TemporaryDirectory() as scratch:
        for radius in radii:
            root, n_atoms = subset(fixture, radius, Path(scratch))
            for name, fill in fillers.items():
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        freqs, eig, provenance = ir.gamma_modes(root, fill=fill)
                        spectrum = ir.gamma_point_ir_spectrum(root, fill=fill)
                except ValueError as exc:
                    rows.append({"radius_ang": radius, "atoms": n_atoms, "statics": 6 * n_atoms,
                                 "filler": name, "refused": str(exc)})
                    continue
                mode = dimer_mode(freqs, eig, structure, dimer)
                ir_curve = broadened(spectrum.positions, spectrum.intensities, fwhm, grid)
                row = {
                    "radius_ang": radius, "atoms": n_atoms, "statics": 6 * n_atoms, "filler": name,
                    "dimer_cm1": mode["frequency_cm1"],
                    "dimer_shift_cm1": mode["frequency_cm1"] - full["frequency_cm1"],
                    "dimer_weight": mode["weight"],
                    "ir_l1_difference": float(np.abs(ir_curve - full_ir).sum() / np.abs(full_ir).sum()),
                    "ir_total": float(spectrum.intensities.sum()),
                }
                if name != "clamped":
                    hybrid = provenance["hybrid_hessian"]
                    row["acoustic_cm1"] = hybrid["acoustic_cm1"]
                    edge = hybrid["bulk"]["dft_rows_against_bulk"][-1]
                    row["edge_row_difference"] = edge["relative_difference"]
                rows.append(row)
    return {
        "full": {"dimer_cm1": full["frequency_cm1"], "dimer_weight": full["weight"],
                 "statics": reference["n_statics"],
                 "ir_total": float(np.sum(reference["ir_spectrum"]["intensities"]))},
        "fwhm_cm1": fwhm,
        "rows": rows,
    }


def markdown(result: dict) -> str:
    full = result["full"]
    lines = [
        f"| R (Å) | atoms / statics | filler | dimer stretch (cm⁻¹) | shift from full | weight on dimer | IR L1 difference ({result['fwhm_cm1']:g} cm⁻¹ Gaussian) |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in result["rows"]:
        if "refused" in row:
            reason = row["refused"].split(". ")[0]
            lines.append(f"| {row['radius_ang']:g} | {row['atoms']} / {row['statics']} | {row['filler']} | "
                         f"refused: {reason} | | | |")
            continue
        lines.append(
            f"| {row['radius_ang']:g} | {row['atoms']} / {row['statics']} | {row['filler']} | "
            f"{row['dimer_cm1']:.2f} | {row['dimer_shift_cm1']:+.2f} | {row['dimer_weight']:.3f} | "
            f"{row['ir_l1_difference']:.3f} |"
        )
    lines.append(f"| full | 63 / {full['statics']} | — | {full['dimer_cm1']:.2f} | 0 | {full['dimer_weight']:.3f} | 0 |")
    return "\n".join(lines)


def figure(result: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    for name, marker in (("clamped", "o"), ("bulk", "s")):
        rows = [r for r in result["rows"] if r["filler"] == name and "refused" not in r]
        axes[0].plot([r["radius_ang"] for r in rows], [r["dimer_cm1"] for r in rows], marker=marker, label=name)
        axes[1].plot([r["radius_ang"] for r in rows], [r["ir_l1_difference"] for r in rows], marker=marker, label=name)
    axes[0].axhline(result["full"]["dimer_cm1"], color="k", ls="--", lw=1, label="full")
    axes[0].set(xlabel="R (Å)", ylabel="Te–Te stretch (cm$^{-1}$)")
    axes[1].set(xlabel="R (Å)", ylabel="IR L1 difference from full")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixture", type=Path, default=REPO / "tests" / "data" / "CdTe_vCd0_IR_near")
    parser.add_argument("--bulk-fc", type=Path, default=REPO / "tests" / "data" / "CdTe_bulk_IR")
    parser.add_argument("--radii", type=float, nargs="+", default=[3.0, 5.1, 5.5, 6.0])
    parser.add_argument("--fwhm", type=float, default=3.0, help="Gaussian FWHM for the IR comparison, cm^-1")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--markdown", type=Path, default=None)
    parser.add_argument("--figure", type=Path, default=None)
    args = parser.parse_args()

    import shutil

    with tempfile.TemporaryDirectory() as scratch:
        bulk = Path(scratch) / "bulk"
        shutil.copytree(args.bulk_fc, bulk)  # parse_force_sets writes FORCE_SETS beside the dataset
        result = converge(args.fixture, bulk, args.radii, args.fwhm)
    table = markdown(result)
    print(table)
    if args.json:
        args.json.write_text(json.dumps(result, indent=1))
    if args.markdown:
        args.markdown.write_text(table + "\n")
    if args.figure:
        figure(result, args.figure)


if __name__ == "__main__":
    main()
