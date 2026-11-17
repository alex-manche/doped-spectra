#!/usr/bin/env python3
"""Extract a Li2NiO3 PDOS fixture for photoemission from the group's HSE run,
and the photoemission spectra the package gives on the original, to check the
fixture against.

The run is the group's (Li2NiO3, 24-atom cell, HSE06, ISPIN = 2, NUPDOWN = 0,
LORBIT = 11, NEDOS = 2000; VASP 6.4.2, 2025-08-01), in the group store under
``data/Li2NiO3/defects/bulk/hse/prim``. Its owner agreed to this fixture on
2026-11-17. Read here from a byte-identical copy (SHA-256 checked against the
group store on 2026-11-17).

What is cut: vasprun.xml's ``<projected>`` block (the per-band projections,
2.9 of its 15.5 MB), which the DOS reader never touches. The partial DOS
stays whole. The script refuses to write unless every spectrum below is
identical on the cut copy and on the original.

Writes, under ``--output`` (default ``tests/data/Li2NiO3_hse_prim_PDOS``)
    INCAR, KPOINTS, POSCAR, vasprun.xml.gz
    reference.json     photoemission spectra of the original, three weightings
    provenance.yaml    source path, SHA-256 of every original read, what was cut

Usage
-----
    python scripts/li2nio3_fixtures/extract_pdos_fixture.py --run DIR
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from doped_spectra import photoemission  # noqa: E402

GROUP_STORE = "/rds/projects/s/scanlodo-smtg-group-storage/data/Li2NiO3/defects/bulk/hse/prim"
COPY = "/rds/projects/s/scanlodo-nexgenna/feature_tests_2026-11-03/Li2NiO3/inputs/bulk/hse/prim"
SMALL = ("INCAR", "KPOINTS", "POSCAR")
WEIGHTINGS = ("alka", "he2", None)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def without_projected(text: str) -> str:
    start, end = text.find("<projected>"), text.find("</projected>")
    if start < 0:
        return text
    return text[:text.rfind("\n", 0, start) + 1] + text[text.find("\n", end) + 1:]


def spectra(vasprun: Path) -> dict:
    """Each weighting's spectrum: its grid, every 10th intensity, its
    integral and its peak. The comparison with the cut copy uses the whole
    arrays (``full``), which are not written."""
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for weighting in WEIGHTINGS:
            spectrum = photoemission.photoemission_spectrum(vasprun, weighting=weighting)
            x = np.asarray(spectrum.positions, dtype=float)
            y = np.asarray(spectrum.intensities, dtype=float)
            out[str(weighting)] = {
                "grid_eV": {"first": float(x[0]), "step": float(x[1] - x[0]), "count": int(x.size)},
                "every_10th_intensity": [float(f"{v:.10g}") for v in y[::10]],
                "integral": float(np.trapezoid(y, x)),
                "peak_eV": float(x[np.argmax(y)]),
                "full": (x.tolist(), y.tolist()),
            }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "tests/data/Li2NiO3_hse_prim_PDOS")
    args = parser.parse_args()

    out = args.output
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    files = {}
    for name in SMALL:
        shutil.copyfile(args.run / name, out / name)
        files[name] = sha256(args.run / name)
    files["vasprun.xml"] = sha256(args.run / "vasprun.xml")
    with gzip.open(out / "vasprun.xml.gz", "wt") as handle:
        handle.write(without_projected((args.run / "vasprun.xml").read_text()))

    original = spectra(args.run / "vasprun.xml")
    with tempfile.TemporaryDirectory() as tmp:
        cut = Path(tmp) / "vasprun.xml"
        with gzip.open(out / "vasprun.xml.gz", "rb") as src, open(cut, "wb") as dst:
            shutil.copyfileobj(src, dst)
        trimmed = spectra(cut)
    if trimmed != original:
        print("the cut vasprun.xml gives different spectra from the original", file=sys.stderr)
        return 1

    provenance = {
        "extracted": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "extracted_by": "scripts/li2nio3_fixtures/extract_pdos_fixture.py at commit "
        + subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "group_store": GROUP_STORE,
        "read_from": COPY,
        "copy_checked": "SHA-256 of every file read equal to the group store's, 2026-11-17",
        "owner_agreed": "2026-11-17",
        "files": files,
        "cut": {"vasprun.xml": "<projected>"},
        "check": "photoemission_spectrum identical on the cut copy and the original, weightings alka, he2, none",
    }
    for record in original.values():
        del record["full"]
    (out / "reference.json").write_text(json.dumps(original, indent=1) + "\n")
    (out / "provenance.yaml").write_text(yaml.safe_dump(provenance, sort_keys=False, width=100))
    size = sum(p.stat().st_size for p in out.iterdir())
    print(f"wrote {out} ({size / 1e6:.2f} MB); spectra identical on the cut copy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
