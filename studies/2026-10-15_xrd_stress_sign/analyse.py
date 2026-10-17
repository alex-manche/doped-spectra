#!/usr/bin/env python3
"""The verdict of the stress-sign measurement and the v_Cd(0) elastic dipole
(README.md). Writes result.json; exits 1 on a fail.

1. The sign: xrd.measure_stress_sign on CdTe at 0.99 and 1.01 a0; the
   energies must agree: -dE/dV at a0, from a quadratic through the three
   cells, has the sign the measured convention predicts for the printed
   pressure, and is within 20% (or 2 kB) of it.
2. The elastic constants: the bulk modulus (C11 + 2 C12)/3 from
   "TOTAL ELASTIC MODULI" within 10% of the one from E(V).
3. The dipole of v_Cd(0), Gamma only (and on 2x2x2 when stage 2 has run):
   reported, with its relaxation volume and delta a / a at 1e17 cm^-3.

    python analyse.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import numpy as np  # noqa: E402

from doped_spectra import xrd  # noqa: E402

RUNS = HERE / "runs"


def energy(outcar: Path) -> float:
    values = re.findall(r"free  energy   TOTEN\s*=\s*(-?[0-9.]+)", outcar.read_text(errors="replace"))
    if not values:
        raise ValueError(f"{outcar}: no TOTEN")
    return float(values[-1])


def main() -> int:
    result: dict = {}
    checks: dict = {}
    sign = xrd.measure_stress_sign(RUNS / "sign_a0.99" / "OUTCAR", RUNS / "sign_a1.01" / "OUTCAR")
    result["sign"] = sign
    volumes, energies = [], []
    for scale in ("0.99", "1.00", "1.01"):
        outcar = RUNS / f"sign_a{scale}" / "OUTCAR"
        volumes.append(xrd.outcar_settings(outcar)["volume_A3"])
        energies.append(energy(outcar))
    c2, c1, _ = np.polyfit(volumes, energies, 2)
    v0 = volumes[1]
    pressure_from_energies = -(c1 + 2 * c2 * v0) / xrd.KBAR_TO_EV_PER_A3  # kB, compressive positive
    printed = float(np.trace(xrd.read_outcar_stress(RUNS / "sign_a1.00" / "OUTCAR")) / 3)
    pressure_printed = -sign["sign"] * printed  # what the measured convention says the pressure is
    agree = (np.sign(pressure_from_energies) == np.sign(pressure_printed)
             and abs(pressure_from_energies - pressure_printed) <= max(0.2 * abs(pressure_printed), 2.0))
    result["pressure_kB"] = {"from_energies": pressure_from_energies, "printed_as_measured": pressure_printed}
    checks["sign_agrees_with_energies"] = bool(agree)
    print(f"VASP prints {'pressure (compressive positive)' if sign['sign'] == -1 else 'tensile-positive stress'}: "
          f"sign {sign['sign']:+d}; at a0 the energies give {pressure_from_energies:+.2f} kB, the print "
          f"{pressure_printed:+.2f} kB")

    elastic = xrd.read_elastic_moduli(RUNS / "elastic" / "OUTCAR")
    bulk_from_moduli = (elastic[0, 0] + 2 * elastic[0, 1]) / 3
    bulk_from_energies = 2 * c2 * v0 * 160.2176634  # GPa
    checks["bulk_modulus_agrees"] = bool(abs(bulk_from_moduli - bulk_from_energies) <= 0.1 * bulk_from_energies)
    result["elastic_GPa"] = {"C11": elastic[0, 0], "C12": elastic[0, 1], "C44": elastic[3, 3],
                             "B_from_moduli": bulk_from_moduli, "B_from_energies": bulk_from_energies}
    print(f"C11 {elastic[0, 0]:.1f}, C12 {elastic[0, 1]:.1f}, C44 {elastic[3, 3]:.1f} GPa; B {bulk_from_moduli:.1f} "
          f"from them, {bulk_from_energies:.1f} from E(V)")

    for mesh in ("gamma", "k222"):
        defect, bulk = RUNS / f"vCd0_{mesh}" / "OUTCAR", RUNS / f"bulk_{mesh}" / "OUTCAR"
        if not (defect.exists() and bulk.exists()):
            continue
        dipole, record = xrd.elastic_dipole(defect, bulk, stress_sign=sign["sign"])
        volume = xrd.relaxation_volume_tensor(dipole, elastic)
        result[f"vCd0_{mesh}"] = {"dipole_eV": dipole.tolist(), "relaxation_volume_A3": float(np.trace(volume)),
                                  "delta_a_over_a_at_1e17": float(1e17 * 1e-24 * np.trace(volume) / 3),
                                  "dipole_record": record}
        print(f"v_Cd(0), {mesh}: Tr P = {np.trace(dipole):+.2f} eV, relaxation volume {np.trace(volume):+.2f} A^3, "
              f"delta a / a {1e17 * 1e-24 * np.trace(volume) / 3:+.2e} at 1e17 cm^-3")
    result["checks"] = checks
    (HERE / "result.json").write_text(json.dumps(result, indent=1, default=float))
    print("PASS" if all(checks.values()) else f"FAIL: {', '.join(k for k, ok in checks.items() if not ok)}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
