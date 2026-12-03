#!/usr/bin/env python3
"""K-edge position of FEFF xmu.dat files (stdlib only), the same number for the
references here and for the NFPP dopant sites, so their difference is the edge shift.

    python edge_position.py feff/MoO2/Mo
    python edge_position.py feff/*/*  /rds/.../2026-10-23_nfpp_xas/runs/xanes/Mo_Fe_C1_O2.04_+1/Mo

Each argument is an xmu.dat, a site-*/ folder or a folder of sites. Two positions per
site, in eV on FEFF's own energy axis (omega, column 1):
  E_maxderiv  energy of the steepest rise of mu (columns: omega e k mu mu0 chi), on a
              5-point boxcar-smoothed mu;
  E_half      the energy where mu first reaches half-way between the pre-edge baseline
              (mean of the first 10 points) and the post-edge level (mean of mu over
              E_maxderiv + 20 .. + 40 eV).
FEFF's absolute edge energy carries a method offset (its muffin-tin zero and
core-hole treatment), so ONLY differences between FEFF runs at the same settings mean
anything; do not compare E to a measured edge.
"""

from __future__ import annotations

import sys
from pathlib import Path


def read(path: Path) -> tuple[list[float], list[float]]:
    e, mu = [], []
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        v = line.split()
        e.append(float(v[0]))
        mu.append(float(v[3]))
    return e, mu


def position(e: list[float], mu: list[float]) -> dict:
    n = len(e)
    sm = [sum(mu[max(0, i - 2): i + 3]) / len(mu[max(0, i - 2): i + 3]) for i in range(n)]
    d = [(sm[i + 1] - sm[i - 1]) / (e[i + 1] - e[i - 1]) for i in range(1, n - 1)]
    i0 = max(range(len(d)), key=lambda i: d[i]) + 1
    base = sum(mu[:10]) / 10
    post = [m for x, m in zip(e, mu) if e[i0] + 20 <= x <= e[i0] + 40]
    level = sum(post) / len(post) if post else max(mu)
    half = base + 0.5 * (level - base)
    e_half = next((e[i] for i in range(n) if sm[i] >= half), None)
    return {"E_maxderiv": e[i0], "E_half": e_half, "points": n}


def files(arg: str) -> list[Path]:
    p = Path(arg)
    if p.is_file():
        return [p]
    found = sorted(p.glob("site-*/xmu.dat")) or sorted(p.glob("xmu.dat"))
    return found


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    for arg in argv[1:]:
        for f in files(arg):
            r = position(*read(f))
            print(f"{f}\tE_maxderiv {r['E_maxderiv']:.2f}\tE_half {r['E_half']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
