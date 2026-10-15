#!/usr/bin/env python3
"""The verdict of the eps displacement-noise test (README.md).

In ideal zinc blende, moving a Cd atom along x may change only eps_yz
(= eps_zy) at first order: every other component of
(eps(+u) - eps(-u)) / 2u is zero by symmetry, and what is measured there
is noise. Even orders cancel in the +/- difference, so that is all it is.

For each method, EDIFF and u this prints d(eps_yz)/du_x, its noise (the
rms of the other eight components) and their ratio, and picks:

- the default displacement: the smallest u whose d(eps_yz)/du_x is
  within 2% of the value at the next larger u and whose signal-to-noise
  is at least 30, ten times the warning level of atomic_raman.py;
- EDIFF: 1e-6 if, at that u, it gives d(eps_yz)/du_x within 1% of 1e-8's.

    python analyse.py            # exits 1 if no displacement passes
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import numpy as np  # noqa: E402

from doped_spectra.raman import _read_epsilon  # noqa: E402

DRIFT = 0.02
SIGNAL_TO_NOISE = 30.0
EDIFF_AGREEMENT = 0.01


def derivative(method: str, ediff: str, u: str) -> np.ndarray | None:
    runs = [HERE / "runs" / f"{method}_ediff{ediff}_u{u}_{sign}" / "vasprun.xml" for sign in ("plus", "minus")]
    if not all(run.exists() for run in runs):
        return None
    plus, minus = (np.asarray(_read_epsilon(run), dtype=float) for run in runs)
    return (plus - minus) / (2.0 * float(u))


def table() -> dict:
    rows = {}
    for directory in sorted((HERE / "runs").glob("*_plus")):
        method, ediff, u, _ = directory.name.split("_")
        tensor = derivative(method, ediff[len("ediff"):], u[1:])
        if tensor is None:
            continue
        signal = 0.5 * (tensor[1, 2] + tensor[2, 1])
        mask = np.ones((3, 3), dtype=bool)
        mask[1, 2] = mask[2, 1] = False
        noise = float(np.sqrt(np.mean(tensor[mask] ** 2)))
        rows[(method, ediff[len("ediff"):], float(u[1:]))] = {
            "signal": float(signal), "noise": noise,
            "ratio": abs(signal) / noise if noise > 0 else np.inf,
        }
    return rows


def main() -> int:
    rows = table()
    if not rows:
        print("no finished pairs under runs/")
        return 1
    print(f"{'method':9s} {'EDIFF':7s} {'u (A)':>6s} {'d eps_yz/du_x':>14s} {'noise':>10s} {'S/N':>8s}")
    for (method, ediff, u), row in sorted(rows.items()):
        print(f"{method:9s} {ediff:7s} {u:6.3f} {row['signal']:14.6g} {row['noise']:10.3g} {row['ratio']:8.3g}")

    tight = sorted(u for (method, ediff, u) in rows if method == "lepsilon" and ediff == "1e-08")
    chosen = None
    for small, large in zip(tight, tight[1:]):
        a, b = rows[("lepsilon", "1e-08", small)], rows[("lepsilon", "1e-08", large)]
        if abs(a["signal"] - b["signal"]) <= DRIFT * abs(b["signal"]) and a["ratio"] >= SIGNAL_TO_NOISE:
            chosen = small
            break
    if chosen is None:
        print(f"\nFAIL: no u with d eps_yz/du_x within {DRIFT:.0%} of the next and S/N >= {SIGNAL_TO_NOISE:g}")
        return 1
    print(f"\ndefault displacement: {chosen:g} A (LEPSILON, EDIFF = 1e-8)")
    loose = rows.get(("lepsilon", "1e-06", chosen))
    if loose is not None:
        tight_value = rows[("lepsilon", "1e-08", chosen)]["signal"]
        agrees = abs(loose["signal"] - tight_value) <= EDIFF_AGREEMENT * abs(tight_value)
        print(f"EDIFF = 1e-6 at {chosen:g} A {'agrees' if agrees else 'does NOT agree'} with 1e-8 "
              f"to {EDIFF_AGREEMENT:.0%}: use EDIFF = {'1e-6' if agrees else '1e-8'}")
    for (method, ediff, u), row in sorted(rows.items()):
        if method == "lcalceps":
            reference = rows.get(("lepsilon", "1e-08", u))
            if reference:
                print(f"LCALCEPS at {u:g} A: {row['signal'] / reference['signal'] - 1:+.1%} from LEPSILON, S/N {row['ratio']:.3g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
