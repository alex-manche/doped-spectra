#!/usr/bin/env python3
"""Why the atomic Raman tensors of v_Cd(0) do not sum to zero (README.md,
"Result"). compare.py found the sum rule 47% off at R = 6 A.

Every atom outside R takes the bulk tensor of its site, so the residual
splits exactly, with B_a the bulk tensor of atom a's site and D_a = T_a - B_a
the change the defect made to the tensor of a DFT atom:

    sum_a T_a = sum over all sites of B_a  +  sum over the DFT atoms of D_a
              = -B(vacant Cd site) + sum_bulk_residual  +  sum of D_a

The bulk sums to zero over its own cell (if it does: printed first), so
the first term is minus the tensor of the missing Cd. The sum rule holds
when the D_a of the atoms within R add up to that. This prints:

- the bulk's own sum rule;
- at each R, the three terms, relative to the largest tensor, as
  compare.py measures it;
- shell by shell, how much of the missing Cd's tensor the D_a have made up
  so far (the cumulative sum projected onto it: 1 is complete);
- atom by atom, how far each DFT tensor is from its site's bulk tensor;
- whether, beyond the first shell, the changes are one tensor C with the
  sign of each atom's charge (D_a = q_a C, q = +1 for Cd and -1 for Te), or
  one tensor whatever the species (D_a = C): the share of the changes each
  explains, and the sum rule if the atoms outside R take B_a + q_a C.

    python sum_rule.py                  # writes sum_rule.json

It reads runs/ only, and writes nothing there.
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

from doped_spectra.atomic_raman import atomic_raman_tensors  # noqa: E402
from doped_spectra.geometry import sites_within  # noqa: E402
from doped_spectra.hessian import DefectRegion, map_onto_bulk  # noqa: E402

#: Wide enough that the dimer Te, about 0.9 A from their bulk sites, map.
MATCH_TOLERANCE_ANG = 1.5

#: Beyond the vacancy's four Te (2.1-2.6 A): the atoms the uniform-term
#: test fits.
FAR_FROM_ANG = 4.0


def _norm(tensor: np.ndarray) -> float:
    return float(np.sqrt((np.asarray(tensor) ** 2).sum()))


def within(source: Path, radius: float, scratch: Path) -> Path:
    """The runs of ``source`` (a --displace-within root) within ``radius``."""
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


def bulk_sum_rule(bulk) -> dict:
    largest = max(_norm(t) for t in bulk.tensors)
    by_species = {}
    for site, tensor in zip(bulk.structure, bulk.tensors):
        by_species.setdefault(site.specie.symbol, []).append(_norm(tensor))
    return {"relative": _norm(bulk.tensors.sum(axis=0)) / largest,
            "largest": largest,
            "mean_norm_by_species": {k: float(np.mean(v)) for k, v in by_species.items()}}


def decompose(source: Path, bulk, radius: float, scratch: Path) -> dict:
    local = atomic_raman_tensors(within(source, radius, scratch))
    structure, known = local.structure, local.known
    centre = local.record["defect_frac_coords"]
    region = DefectRegion(structure=structure, displaced=tuple(int(a) for a in np.flatnonzero(known)),
                          radius=radius, defect_frac_coords=tuple(centre))
    sites = map_onto_bulk(region, bulk.structure, MATCH_TOLERANCE_ANG)
    scale = bulk.volume / float(structure.volume)
    on_site = np.array([scale * bulk.tensors[sites.bulk_atom(a)] for a in range(len(structure))])

    hybrid = np.where(known[:, None, None, None], local.tensors, on_site)
    largest = max(_norm(t) for t in hybrid)
    change = np.where(known[:, None, None, None], local.tensors - on_site, 0.0)
    all_sites = on_site.sum(axis=0)
    total = hybrid.sum(axis=0)
    target = -all_sites  # what the changes must add up to

    def distance(atom):
        return float(structure.lattice.get_distance_and_image(centre, structure[atom].frac_coords)[0])

    atoms = sorted(np.flatnonzero(known), key=distance)
    cumulative, running = [], np.zeros_like(total)
    for atom in atoms:
        running = running + change[atom]
        cumulative.append({
            "atom": int(atom), "species": structure[atom].specie.symbol, "distance_ang": round(distance(atom), 3),
            "dft_norm": _norm(local.tensors[atom]), "bulk_norm": _norm(on_site[atom]),
            "change_over_bulk": _norm(change[atom]) / _norm(on_site[atom]) if _norm(on_site[atom]) else None,
            "made_up": float(np.sum(running * target) / np.sum(target * target)) if _norm(target) else None,
            "left_over_relative": _norm(running - target) / largest,
        })
    far = [a for a in atoms if distance(a) > FAR_FROM_ANG]
    uniform = {}
    if len(far) >= 2 and sum(_norm(change[a]) ** 2 for a in far) > 0:
        charge = {a: (1.0 if structure[a].specie.symbol == "Cd" else -1.0) for a in range(len(structure))}
        total_d2 = sum(_norm(change[a]) ** 2 for a in far)
        signed = sum(charge[a] * change[a] for a in far) / len(far)
        same = sum(change[a] for a in far) / len(far)
        outside = [a for a in range(len(structure)) if not known[a]]
        uniform = {
            "atoms": len(far),
            "explained_by_charge_signed": 1 - sum(_norm(change[a] - charge[a] * signed) ** 2 for a in far) / total_d2,
            "explained_by_same_tensor": 1 - sum(_norm(change[a] - same) ** 2 for a in far) / total_d2,
            "sum_rule_with_charge_signed": _norm(total + sum(charge[a] * signed for a in outside)) / largest,
            "sum_rule_with_same_tensor": _norm(total + len(outside) * same) / largest,
            "c_norm_over_bulk": _norm(signed) / _norm(on_site[far[0]]),
        }
    return {
        "radius_ang": radius,
        "largest": largest,
        "relative_total": _norm(total) / largest,
        "relative_bulk_on_every_site": _norm(all_sites) / largest,
        "relative_sum_of_changes": _norm(change.sum(axis=0)) / largest,
        "identity_error": _norm(total - (all_sites + change.sum(axis=0))) / largest,
        "atoms": cumulative,
        "uniform_term": uniform,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--defect", type=Path, default=HERE / "runs" / "vCd0_eps")
    parser.add_argument("--bulk", type=Path, default=HERE / "runs" / "bulk_eps")
    parser.add_argument("--radii", type=float, nargs="+", default=[5.1, 5.5, 6.0])
    parser.add_argument("--output", type=Path, default=HERE / "sum_rule.json")
    args = parser.parse_args()
    warnings.simplefilter("ignore")

    bulk = atomic_raman_tensors(args.bulk)
    record = {"bulk": bulk_sum_rule(bulk), "radii": []}
    b = record["bulk"]
    print(f"bulk: the sum over its own cell is {b['relative']:.2%} of its largest tensor; mean tensor norm "
          + ", ".join(f"{k} {v:.4g}" for k, v in b["mean_norm_by_species"].items()) + " (1/A)")
    with tempfile.TemporaryDirectory() as scratch:
        for radius in args.radii:
            r = decompose(args.defect.resolve(), bulk, radius, Path(scratch))
            record["radii"].append(r)
            print(f"\nR = {radius:g} A: sum rule {r['relative_total']:.1%} of the largest tensor ({r['largest']:.4g})")
            print(f"  bulk tensors on every site (minus the missing Cd): {r['relative_bulk_on_every_site']:.1%}")
            print(f"  sum of the changes D = T_dft - T_bulk over the DFT atoms: {r['relative_sum_of_changes']:.1%}")
            print(f"  (identity check: {r['identity_error']:.1e})")
            print("  atom  species  distance  |T_dft|   |T_bulk|  |D|/|T_bulk|  made up  left over")
            for a in r["atoms"]:
                print(f"  {a['atom']:4d}  {a['species']:>7}  {a['distance_ang']:7.3f}  {a['dft_norm']:8.4g}  "
                      f"{a['bulk_norm']:8.4g}  {a['change_over_bulk']:11.3f}  {a['made_up']:7.3f}  "
                      f"{a['left_over_relative']:8.1%}")
            u = r["uniform_term"]
            if u:
                print(f"  beyond {FAR_FROM_ANG:g} A ({u['atoms']} atoms): one tensor signed by charge explains "
                      f"{u['explained_by_charge_signed']:.0%} of the changes (|C| = {u['c_norm_over_bulk']:.2f} "
                      f"|T_bulk|), one tensor for all {u['explained_by_same_tensor']:.0%}")
                print(f"  sum rule if the atoms outside R take B + qC: {u['sum_rule_with_charge_signed']:.1%}; "
                      f"B + C: {u['sum_rule_with_same_tensor']:.1%}")
    args.output.write_text(json.dumps(record, indent=1))
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
