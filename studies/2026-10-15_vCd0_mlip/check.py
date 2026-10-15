#!/usr/bin/env python3
"""The verdict of the v_Cd(0) potential check (README.md).

1. The gate: backends.mlip.validate_model on the atomic-Raman displacement
   runs of the atoms within R of the vacancy (DFT the potential was not
   trained on, at ISPIN = 2 like its training data), at the largest
   finished R of 5.1, 5.5 and 6.0 A, with the held-out statics
   data/test.xyz.
2. The modes: --fill mlip at R = 3 A (the four Te of the dimer shell
   displaced, the other 59 atoms from the potential, the two Cd the
   relaxation moved by 0.5 A among them) and at that largest R, beside
   --fill bulk where it accepts the cell (from 5.1 A) and the full
   finite-displacement result (reference_full_fd.json of the
   hybrid-Hessian fixture, scripts/vCd0_hybrid_hessian/): the dimer
   stretch, its weight on the two dimer atoms, the rigid translations.

At 6 A the DFT rows decide the dimer stretch nearly alone: on a spring
model of this cell a potential 10% too stiff moved it by 0.04 cm^-1. At
3 A the potential carries it. So the verdict is taken at both.

Pass, written before any number: the fine-tuned model passes the gate at
its defaults; at R = 3 A and at the largest finished R, the dimer stretch
is within 1 cm^-1 of the full result's, its weight within 0.02 of the
full result's, and the three rigid translations within 1 cm^-1 of zero.
Each --also model (mace-mpa-0, say, not fine-tuned) is reported, not
judged.

    python check.py --model vCd0_0.model --fixture ../../tests/data/CdTe_vCd0_IR_near [--also mace-mpa-0]
    # exits 1 on a fail, 2 when it cannot judge; writes check.json

Nothing is written into the atomic-Raman runs: they are read through a
scratch directory of symlinks.
"""

from __future__ import annotations

import argparse
import json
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

from doped_spectra import ir  # noqa: E402
from doped_spectra.backends.mlip import load_model, validate_model  # noqa: E402
from doped_spectra.geometry import sites_within  # noqa: E402
from doped_spectra.hessian import BulkFiller, MLIPFiller  # noqa: E402
from doped_spectra.phonons import rank_modes_by_character  # noqa: E402

RUNS = HERE.parent / "2026-10-15_vCd0_atomic_raman" / "runs" / "vCd0_eps"
BULK = REPO / "tests" / "data" / "CdTe_bulk_IR"
STAGES = (3.0, 5.1, 5.5, 6.0)
DIMER_CM1, DIMER_WEIGHT, ACOUSTIC_CM1 = 1.0, 0.02, 1.0


def finished(directory: Path) -> bool:
    return (directory / "vasprun.xml").exists() or (directory / "vasprun.xml.gz").exists()


def within(runs: Path, radius: float, scratch: Path) -> Path | None:
    """The runs of the atoms within ``radius`` of the vacancy, as a
    displace_within directory of symlinks; None until all of them are in."""
    data = yaml.safe_load((runs / "partial_hessian.yaml").read_text())
    provenance = data["provenance"]
    atoms = set(sites_within(Structure.from_dict(provenance["structure"]), provenance["defect_frac_coords"], radius))
    kept = [entry for entry in data["displacements"] if entry["atom"] in atoms]
    if not all(finished(runs / entry["dir"]) for entry in kept):
        return None
    root = scratch / f"R{radius:g}"
    (root / "phonon_displacements").mkdir(parents=True)
    for entry in kept:
        os.symlink((runs / entry["dir"]).resolve(), root / entry["dir"])
    provenance = {**provenance, "displace_within_ang": radius, "displaced_atoms": sorted(atoms)}
    (root / "partial_hessian.yaml").write_text(
        yaml.safe_dump({**data, "provenance": provenance, "displacements": kept}, sort_keys=False)
    )
    return root


def the_cell(root: Path) -> Structure:
    return Structure.from_dict(yaml.safe_load((root / "partial_hessian.yaml").read_text())["provenance"]["structure"])


def reference(fixture: Path, structure: Structure) -> dict:
    """The full result, refused unless the fixture is the same cell."""
    cell = the_cell(fixture)
    delta = np.asarray(cell.frac_coords) - np.asarray(structure.frac_coords)
    delta -= np.rint(delta)
    same = [s.specie.symbol for s in cell] == [s.specie.symbol for s in structure]
    if not same or np.linalg.norm(delta @ structure.lattice.matrix, axis=1).max() > 1e-3:
        sys.exit(f"{fixture} is not the cell of the atomic-Raman runs: the comparison would mean nothing")
    full = json.loads((fixture / "reference_full_fd.json").read_text())
    best = full["dimer"]["modes_by_weight"][0]
    return {"dimer": full["dimer"]["atoms"], "dimer_cm1": best["frequency_cm1"], "dimer_weight": best["weight"]}


def modes(root: Path, fill, structure: Structure, dimer: list[int]) -> dict:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        freqs, eig, provenance = ir.gamma_modes(root, fill=fill)
    row = rank_modes_by_character(freqs, eig, structure, dimer)[0]
    hybrid = provenance["hybrid_hessian"]
    return {
        "dimer_cm1": float(row["frequency_cm1"]), "dimer_weight": float(row["weight"]),
        "acoustic_cm1": hybrid["acoustic_cm1"], "mlip": hybrid.get("mlip"),
        "warnings": [str(w.message) for w in caught],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="The fine-tuned model (vCd0_0.model)")
    parser.add_argument("--fixture", type=Path, default=None,
                        help="The hybrid-Hessian fixture, with reference_full_fd.json")
    parser.add_argument("--also", action="append", default=[], help="Further models, reported, not judged")
    parser.add_argument("--held-out", type=Path, default=HERE / "data" / "test.xyz")
    parser.add_argument("--ignore-setting", action="append", default=[])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--runs", type=Path, default=RUNS, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, default=HERE / "check.json")
    args = parser.parse_args()

    result: dict = {"stages": {}}
    with tempfile.TemporaryDirectory() as scratch:
        roots = {r: d for r in STAGES if (d := within(args.runs, r, Path(scratch))) is not None}
        largest = max((r for r in roots if r > STAGES[0]), default=None)
        if STAGES[0] not in roots or largest is None:
            print(f"the runs within {STAGES[1]} A of the vacancy are not all in ({args.runs}): nothing to judge")
            return 2
        structure = the_cell(roots[largest])
        full = reference(args.fixture, structure) if args.fixture else None
        dimer = full["dimer"] if full else sorted(
            min(((i, j) for i in range(len(structure)) for j in range(i) if structure[i].specie.symbol == "Te"
                 and structure[j].specie.symbol == "Te"), key=lambda p: structure.get_distance(*p)))
        result.update(dimer_atoms=dimer, full=full, gate_radius_ang=largest)
        print(f"dimer atoms {dimer}; stages finished: {', '.join(f'{r:g}' for r in roots)} A")
        if full:
            print(f"  full finite displacement: dimer stretch {full['dimer_cm1']:.2f} cm^-1, weight {full['dimer_weight']:.3f}")

        models = {spec: load_model(spec, device=args.device) for spec in [args.model, *args.also]}
        gates = {}
        for spec, (calculator, model) in models.items():
            gates[spec] = validate_model(calculator, roots[largest], model=model, ignore_settings=args.ignore_setting,
                                         held_out=args.held_out if args.held_out.exists() else None)
            failed = [k for k, ok in gates[spec]["checks"].items() if not ok]
            print(f"  gate at R = {largest:g} A, {spec}: {'passed' if gates[spec]['validated'] else 'FAILED'}"
                  + (f" ({', '.join(failed)})" if failed else ""))
        result["gates"] = gates

        for radius in (STAGES[0], largest):
            stage: dict = {}
            try:
                stage["bulk"] = modes(roots[radius], BulkFiller(BULK), structure, dimer)
                shown = f"dimer {stage['bulk']['dimer_cm1']:.2f} cm^-1, weight {stage['bulk']['dimer_weight']:.3f}"
            except ValueError as exc:
                stage["bulk"] = {"refused": str(exc)}
                shown = "refused"
            print(f"  R = {radius:g} A, --fill bulk: {shown}")
            for spec, (calculator, model) in models.items():
                fill = MLIPFiller(calculator, model=model, validation=gates[spec], relax=radius == largest)
                stage[spec] = modes(roots[radius], fill, structure, dimer)
                print(f"  R = {radius:g} A, --fill mlip --model {spec}: dimer {stage[spec]['dimer_cm1']:.2f} cm^-1, "
                      f"weight {stage[spec]['dimer_weight']:.3f}; translations {stage[spec]['acoustic_cm1']} cm^-1")
            result["stages"][f"{radius:g}"] = stage

    checks = {"gate": bool(gates[args.model]["validated"])}
    for radius in (STAGES[0], largest):
        judged = result["stages"][f"{radius:g}"][args.model]
        checks[f"translations at {radius:g} A"] = max(abs(f) for f in judged["acoustic_cm1"]) <= ACOUSTIC_CM1
        if full:
            checks[f"dimer stretch at {radius:g} A"] = abs(judged["dimer_cm1"] - full["dimer_cm1"]) <= DIMER_CM1
            checks[f"dimer weight at {radius:g} A"] = abs(judged["dimer_weight"] - full["dimer_weight"]) <= DIMER_WEIGHT
    result["checks"] = checks
    result["passed"] = bool(full) and all(checks.values())
    args.output.write_text(json.dumps(result, indent=1, default=str))
    print(f"wrote {args.output}")
    if not full:
        print("no --fixture: no verdict on the dimer stretch")
        return 2
    print("PASS" if result["passed"] else f"FAIL: {', '.join(k for k, ok in checks.items() if not ok)}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
