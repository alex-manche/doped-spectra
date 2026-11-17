#!/usr/bin/env python3
"""Extract one Li2NiO3 doped entry, v_Li_C2_O1.99_0, as a fixture for setting
every technique up from a doped entry, and check the cut changes nothing.

The source is the group's doped JSON of 41 HSE defect entries
(``data/Li2NiO3/defects/Li2NiO3_defect_dict_vasp_std.json.gz``; owner agreed
2026-11-17). This entry is the dataset's NUPDOWN = 1 kind: neutral Li vacancy,
ISPIN 2, HSE06, NELECT 677.

What is cut, from the entry as stored (no doped round trip): the other 40
entries, ``calculation_metadata["eigenvalue_data"]``, and ``run_metadata``'s
``bulk_vasprun_dict`` and ``defect_vasprun_dict``. doped_spectra reads
``defect_incar``, ``defect_kpoints`` and ``defect_potcar_symbols`` from
``run_metadata`` and nothing from the rest. The check: every setup in
``WRITTEN`` writes byte-identical files from the cut entry and from the whole
one, apart from the source path and checksum in ``doped_provenance.yaml``.

Writes, under ``--output`` (default ``tests/data/Li2NiO3_v_Li_entry``)
    v_Li_C2_O1.99_0.json.gz   the cut entry, as ``{name: entry}``
    provenance.yaml           source, SHA-256, what was cut, the check

Usage
-----
    python scripts/li2nio3_fixtures/extract_entry_fixture.py --source Li2NiO3_defect_dict_vasp_std.json.gz
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import filecmp
import gzip
import hashlib
import io
import json
import shlex
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from doped_spectra.cli import main as spec  # noqa: E402

GROUP_STORE = "/rds/projects/s/scanlodo-smtg-group-storage/data/Li2NiO3/defects/Li2NiO3_defect_dict_vasp_std.json.gz"
NAME = "v_Li_C2_O1.99_0"
FAKE_POTCAR = (
    "  PAW_PBE Li_sv 10Sep2004\n   POMASS =    7.010; ZVAL   =    3.000    mass and valenz\n End of Dataset\n"
    "  PAW_PBE Ni 06Sep2000\n   POMASS =   58.690; ZVAL   =   10.000    mass and valenz\n End of Dataset\n"
    "  PAW_PBE O 08Apr2002\n   POMASS =   16.000; ZVAL   =    6.000    mass and valenz\n End of Dataset\n"
)
# The setups that write files, with the flags each needs (tests/test_li2nio3_entry.py).
WRITTEN = [
    "ir --allow-mixed-theory --displace-within 4",
    "nmr --calc-type efg",
    "nmr --calc-type hyperfine --magnetic-order FM --ngyromag 16.5471 -3.8113 -5.7743",
    "xps --potcar {potcar}",
    "xas --backend feff --absorber-species Ni --max-radius 5",
    "xas --backend vasp --absorber-species Ni --potcar {potcar} --max-radius 5 --incar NUPDOWN=2",
    "optical --kpoints '2 2 2' --potcar {potcar}",
    "photoemission --kpoints '2 2 2' --potcar {potcar}",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cut(entry: dict) -> dict:
    entry = copy.deepcopy(entry)
    del entry["calculation_metadata"]["eigenvalue_data"]
    for key in ("bulk_vasprun_dict", "defect_vasprun_dict"):
        del entry["calculation_metadata"]["run_metadata"][key]
    return entry


def set_up(json_path: Path, out: Path, potcar: Path) -> None:
    for i, flags in enumerate(WRITTEN):
        technique, *rest = shlex.split(flags.format(potcar=potcar))
        argv = [technique, "setup", "--from-json", str(json_path), "--defect-entry", NAME,
                "--output-dir", str(out / f"{i}_{technique}"), *rest]
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            code = spec(argv)
        if code:
            raise SystemExit(f"setup failed ({code}): spec {' '.join(argv)}")


def differing(a: Path, b: Path, a_json: Path, b_json: Path) -> list[str]:
    bad = []
    for path in sorted(p for p in a.rglob("*") if p.is_file()):
        other = b / path.relative_to(a)
        if not other.exists():
            bad.append(f"{path.relative_to(a)} missing")
        elif path.name == "doped_provenance.yaml":
            text_a = path.read_text().replace(str(a_json), "SOURCE").replace(sha256(a_json), "SHA")
            text_b = other.read_text().replace(str(b_json), "SOURCE").replace(sha256(b_json), "SHA")
            if text_a != text_b:
                bad.append(str(path.relative_to(a)))
        elif not filecmp.cmp(path, other, shallow=False):
            bad.append(str(path.relative_to(a)))
    bad += [f"{p.relative_to(b)} extra" for p in b.rglob("*") if p.is_file() and not (a / p.relative_to(b)).exists()]
    return bad


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "tests/data/Li2NiO3_v_Li_entry")
    args = parser.parse_args()
    warnings.simplefilter("ignore")

    with gzip.open(args.source, "rt") as handle:
        whole = json.load(handle)[NAME]
    args.output.mkdir(parents=True, exist_ok=True)
    fixture = args.output / f"{NAME}.json.gz"
    with gzip.open(fixture, "wt") as handle:
        json.dump({NAME: cut(whole)}, handle)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        potcar = tmp / "POTCAR"
        potcar.write_text(FAKE_POTCAR)
        whole_json = tmp / "whole.json"
        whole_json.write_text(json.dumps({NAME: whole}))
        set_up(whole_json, tmp / "from_whole", potcar)
        set_up(fixture, tmp / "from_cut", potcar)
        bad = differing(tmp / "from_whole", tmp / "from_cut", whole_json, fixture)
        files = sum(1 for p in (tmp / "from_cut").rglob("*") if p.is_file())
    if bad:
        print("the cut entry sets up differently:", bad[:10], file=sys.stderr)
        return 1

    provenance = {
        "extracted": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "extracted_by": "scripts/li2nio3_fixtures/extract_entry_fixture.py at commit "
        + subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "group_store": GROUP_STORE,
        "source_sha256": sha256(args.source),
        "entry": NAME,
        "owner_agreed": "2026-11-17",
        "cut": ["the other 40 entries", "calculation_metadata.eigenvalue_data",
                "calculation_metadata.run_metadata.bulk_vasprun_dict",
                "calculation_metadata.run_metadata.defect_vasprun_dict"],
        "check": f"{len(WRITTEN)} setups write {files} byte-identical files from the cut entry and the whole one",
        "potcars": ["PAW_PBE Li_sv 10Sep2004 (ZVAL 3)", "PAW_PBE Ni 06Sep2000 (ZVAL 10)", "PAW_PBE O 08Apr2002 (ZVAL 6)"],
    }
    (args.output / "provenance.yaml").write_text(yaml.safe_dump(provenance, sort_keys=False, width=100))
    print(f"wrote {fixture} ({fixture.stat().st_size / 1e3:.0f} kB); {provenance['check']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
