#!/usr/bin/env python3
"""The defects files for 'spec sample --technique xps --dopant-line X' (PR #73): the
NFPP tier-1 dopant states only (X_Fe_*), each with its tier-1 concentration and
potential alignment, its XPS directory as an absolute path into the tier-1 folder
(read-only), written into this folder's results/. 'spec sample' refuses a defect
whose cell has no X atom, so the v_Na states of tier-1's files are left out.

    python make_dopant_defects.py [--tier1 DIR] [--limit oxidising|reducing] [--out results]

Reads tier-1's defects_<X>_<limit>.yaml; writes results/dopant_defects_<X>_<limit>.yaml.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

import refcommon as rc

TIER1 = Path("/rds/projects/s/scanlodo-nexgenna/doped-spectra-nfpp/claude_runs/2026-10-23_nfpp_tier1")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tier1", type=Path, default=TIER1)
    parser.add_argument("--limit", nargs="+", default=["oxidising", "reducing"])
    parser.add_argument("--out", type=Path, default=rc.HERE / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for dopant in ("Ti", "Nb", "Mo"):
        for limit in args.limit:
            src = args.tier1 / f"defects_{dopant}_{limit}.yaml"
            data = yaml.safe_load(src.read_text())
            kept = {}
            for name, entry in data["defects"].items():
                if not name.startswith(f"{dopant}_Fe"):
                    continue
                entry = dict(entry)
                entry["dirs"] = {"xps": {q: str((args.tier1 / rel).resolve()) for q, rel in entry["dirs"]["xps"].items()}}
                kept[name] = entry
            out = {**{k: v for k, v in data.items() if k != "defects"}, "defects": kept}
            dest = args.out / f"dopant_defects_{dopant}_{limit}.yaml"
            dest.write_text(yaml.safe_dump(out, sort_keys=False))
            print(f"{dest.name}: {len(kept)} {dopant} states: {', '.join(kept)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
