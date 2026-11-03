#!/usr/bin/env python3
"""The verdict of the NFPP elastic runs (README.md): the clamped-ion tensor
from the strained statics, plus the DFPT run's ionic contribution, written
to elastic_tensor.json for 'spec xrd sample --elastic-tensor'.

    python analyse.py               # exits 1 on a fail
    python analyse.py --stage host  # the host cell's runs: elastic_tensor_host.json,
                                    # and its clamped tensor against the DFPT cell's
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from doped_spectra import xrd  # noqa: E402

#: Written before any number (README.md).
MAX_ASYMMETRY = 0.05


def main() -> int:
    host = "--stage" in sys.argv and sys.argv[sys.argv.index("--stage") + 1] == "host"
    suffix = "_host" if host else ""
    plan = yaml.safe_load((HERE / f"strains{suffix}.yaml").read_text())
    outcars = {}
    for run in plan["runs"]:
        path = HERE / run["dir"] / "OUTCAR"
        if not path.exists():
            print(f"missing {path}")
            return 1
        if run["component"] is not None:
            outcars[(run["component"], run["sign"])] = path
    ionic = Path(plan["source"]) / "OUTCAR"
    tensor, record = xrd.elastic_tensor_from_strains(outcars, plan["delta"], ionic_outcar=ionic)
    clamped = np.array(record["clamped_gpa"])
    compliance = np.linalg.inv(tensor)
    voigt_b = (tensor[:3, :3].sum()) / 9
    reuss_b = 1 / compliance[:3, :3].sum()
    np.set_printoptions(precision=1, suppress=True, linewidth=120)
    print("clamped-ion tensor (GPa, Voigt xx yy zz yz xz xy):\n", clamped)
    print("ionic contribution (DFPT):\n", np.array(record["ionic_gpa"]))
    print("total:\n", tensor)
    print(f"eigenvalues {np.round(record['eigenvalues_gpa'], 1)} GPa; asymmetry before symmetrising "
          f"{record['asymmetry_before_symmetrising']:.1%}")
    print(f"bulk modulus: Voigt {voigt_b:.1f} GPa, Reuss {reuss_b:.1f} GPa")
    e0 = HERE / f"runs{suffix}" / "e0" / "OUTCAR"
    print(f"unstrained stress (printed, kB): {np.round(np.diag(xrd.read_outcar_stress(e0)), 2)}")

    passed = record["positive_definite"] and record["asymmetry_before_symmetrising"] <= MAX_ASYMMETRY
    if host and (HERE / "elastic_tensor.json").exists():
        other = np.array(json.loads((HERE / "elastic_tensor.json").read_text())["clamped_gpa"])
        print("clamped tensor, host cell minus DFPT cell (GPa):\n", clamped - other)
        print(f"clamped bulk modulus (Voigt): host {clamped[:3, :3].sum() / 9:.1f} GPa, "
              f"DFPT cell {other[:3, :3].sum() / 9:.1f} GPa")
    (HERE / f"elastic_tensor{suffix}.json").write_text(json.dumps({
        "elastic_gpa": tensor.tolist(), "voigt_order": ["xx", "yy", "zz", "yz", "xz", "xy"],
        "bulk_modulus_gpa": {"voigt": voigt_b, "reuss": reuss_b}, **record,
        "runs": str(HERE / f"runs{suffix}"), "stage": plan.get("stage", "dfpt"),
        "ionic_from_another_cell": host, "passed": passed}, indent=1))
    print(f"wrote {HERE / f'elastic_tensor{suffix}.json'}")
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
