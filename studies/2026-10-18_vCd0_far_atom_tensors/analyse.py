#!/usr/bin/env python3
"""The verdict of the far-atom runs (README.md): are the atomic Raman
tensors of the two atoms furthest from the vacancy the bulk's?

    python analyse.py          # exits 1 if a run is missing

For each atom: d(eps)/du from its +/- pairs, against the bulk tensor of
its site (the atomic-Raman bulk runs, mapped as sum_rule.py maps them),
as |T - T_bulk| / |T_bulk|, with the signal-to-noise of its pairs.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from pymatgen.core import Structure  # noqa: E402

from doped_spectra.atomic_raman import _read_eps, atomic_raman_tensors  # noqa: E402
from doped_spectra.hessian import DefectRegion, map_onto_bulk  # noqa: E402

BULK = HERE.parent / "2026-10-15_vCd0_atomic_raman" / "runs" / "bulk_eps"
#: Written before any number (README.md).
BULK_LIKE, NOT_BULK_LIKE = 0.2, 0.5


def _norm(t) -> float:
    return float(np.sqrt((np.asarray(t) ** 2).sum()))


def main() -> int:
    warnings.simplefilter("ignore")
    manifest = yaml.safe_load((HERE / "far_atoms.yaml").read_text())
    structure = Structure.from_dict(manifest["structure"])
    u = float(manifest["distance_ang"])
    eps = {}
    for entry in manifest["displacements"]:
        path = HERE / entry["dir"] / "vasprun.xml"
        if not path.exists():
            print(f"missing {path}")
            return 1
        eps[(entry["atom"], "xyz".index(entry["axis"]), entry["sign"])] = _read_eps(path)

    bulk = atomic_raman_tensors(BULK)
    atoms = [a["atom"] for a in manifest["atoms"]]
    # Every atom counted as displaced, so the map refuses nothing and
    # bulk_atom finds each one's site within the tolerance.
    region = DefectRegion(structure=structure, displaced=tuple(range(len(structure))), radius=20.0,
                          defect_frac_coords=tuple(manifest["defect_frac_coords"]))
    sites = map_onto_bulk(region, bulk.structure, 1.5)
    scale = bulk.volume / float(structure.volume)

    verdicts = []
    for a in manifest["atoms"]:
        atom = a["atom"]
        tensor = np.array([(eps[(atom, k, 1)] - eps[(atom, k, -1)]) / (2 * u) for k in range(3)])
        even = np.array([0.5 * (eps[(atom, k, 1)] + eps[(atom, k, -1)]) for k in range(3)])
        noise = float(np.sqrt(np.mean(np.sum((even - even.mean(axis=0)) ** 2, axis=(1, 2)))))
        signal = np.median([0.5 * _norm(eps[(atom, k, 1)] - eps[(atom, k, -1)]) for k in range(3)])
        reference = scale * bulk.tensors[sites.bulk_atom(atom)]
        change = _norm(tensor - reference) / _norm(reference)
        verdict = "bulk-like" if change < BULK_LIKE else "NOT bulk-like" if change > NOT_BULK_LIKE else "in between"
        verdicts.append(verdict)
        print(f"atom {atom} ({a['species']}, {a['distance_from_vacancy_ang']} A): |T| {_norm(tensor):.4g}, "
              f"|T_bulk| {_norm(reference):.4g}, |T - T_bulk| / |T_bulk| {change:.3f} -> {verdict}; "
              f"signal-to-noise {signal / noise if noise else float('inf'):.3g}")
        print("  T (beta = x, y, z rows of eps_ij):")
        print("  " + np.array2string(np.round(tensor, 4), prefix="  "))
        print("  T_bulk:")
        print("  " + np.array2string(np.round(reference, 4), prefix="  "))
    if all(v == "bulk-like" for v in verdicts):
        print("\nverdict: the change decays; the far atoms are bulk-like")
    elif all(v == "NOT bulk-like" for v in verdicts):
        print("\nverdict: the change spans the cell; no atom of this cell is bulk-like")
    else:
        print("\nverdict: mixed; see README.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
