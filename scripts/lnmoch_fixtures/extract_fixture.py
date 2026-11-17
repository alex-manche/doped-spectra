#!/usr/bin/env python3
"""Extract compact La2Ti2Se2O5 ("latiose", Ln-M-O-Ch) fixtures from the
group's runs, and what the package's readers return on the originals, to
check the fixtures against.

The runs are the group's (PBEsol, 11-atom body-centred tetragonal cell,
point symmetry D4h, VASP 5.4.4, 2023), in the group store under
``data/Ln-M-O-Ch/data-for-spoon/latiose/``. Their owner agreed to these
fixtures on 2026-11-17. Read here from a byte-identical copy (SHA-256
checked against the group store on 2026-11-17). Four are used:

    ibrion8/     DFPT (IBRION = 8, LEPSILON): Born charges, eps_inf, eps_ion, Hessian
    ibrion6/     finite differences with strain (IBRION = 6, ISIF = 3): elastic tensor
    optics/      LOPTICS, NEDOS = 2000, CSHIFT = 0, ICORELEVEL = 1
    phonons/331  a phonopy setup whose displacement outputs were archived away

What is cut: every OUTCAR's band-energy tables (a "k-point" line, "band No."
and its rows, after each SCF: 6.0 of ibrion8's 7.2 MB and 18.7 of
ibrion6's 21.7 MB) and vasprun.xml's ``<projected>`` block (LORBIT = 11;
12.7 of ibrion8's 14.6 MB). No reader used here takes either, and the check
below shows it: every reader gives the same result on the trimmed copies as
on the originals, or the script stops. optics/OUTCAR is only gzipped.

Writes, under ``--output`` (default ``tests/data/La2Ti2Se2O5_latiose``)
-----------------------------------------------------------------------
    dfpt_IBRION8/{INCAR,KPOINTS,POSCAR,OSZICAR,OUTCAR.gz,vasprun.xml.gz}
    elastic_IBRION6/{INCAR,KPOINTS,POSCAR,OSZICAR,OUTCAR.gz}
    loptics/{INCAR,KPOINTS,POSCAR,OSZICAR,OUTCAR.gz}
    phonopy_setup/{INCAR,KPOINTS,POSCAR,SPOSCAR}
    reference.json     what the readers return on the originals
    provenance.yaml    source paths, SHA-256 of every original read, VASP
                       version, what was cut, and the check's result

Usage
-----
    python scripts/lnmoch_fixtures/extract_fixture.py --runs DIR
where DIR holds ibrion8/, ibrion6/, optics/ and phonons_331/ as copied from
the group store (POTCARs not needed).
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import re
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

from doped_spectra import ir, optical, xrd  # noqa: E402

GROUP_STORE = "/rds/projects/s/scanlodo-smtg-group-storage/data/Ln-M-O-Ch/data-for-spoon/latiose"
COPY = "/rds/projects/s/scanlodo-nexgenna/feature_tests_2026-11-03/LnMOCh/inputs/latiose"
SMALL = ("INCAR", "KPOINTS", "POSCAR", "OSZICAR")
RUNS = {
    "dfpt_IBRION8": ("ibrion8", ("OUTCAR", "vasprun.xml")),
    "elastic_IBRION6": ("ibrion6", ("OUTCAR",)),
    "loptics": ("optics", ("OUTCAR",)),
}

_KPOINT_LINE = re.compile(r"^ k-point\s+\d+ :\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s*$")
_BAND_ROW = re.compile(r"^\s+\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s*$")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def outcar_without_band_tables(text: str) -> tuple[str, int]:
    """The OUTCAR with every band-energy table cut: a " k-point N : kx ky kz"
    line, the "band No." header after it, and the rows of band index,
    energy and occupation, up to the blank line. Returns the text and the
    number of tables cut."""
    lines = text.splitlines(keepends=True)
    kept, cut, i = [], 0, 0
    while i < len(lines):
        if (_KPOINT_LINE.match(lines[i]) and i + 1 < len(lines)
                and lines[i + 1].strip().startswith("band No.")):
            i += 2
            while i < len(lines) and _BAND_ROW.match(lines[i]):
                i += 1
            if i < len(lines) and not lines[i].strip():
                i += 1
            cut += 1
            continue
        kept.append(lines[i])
        i += 1
    return "".join(kept), cut


def vasprun_without_projected(text: str) -> str:
    start, end = text.find("<projected>"), text.find("</projected>")
    if start < 0:
        return text
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end) + 1
    return text[:line_start] + text[line_end:]


def write_run(source: Path, dest: Path, big: tuple[str, ...]) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    record = {"files": {}, "cut": {}}
    for name in SMALL:
        shutil.copyfile(source / name, dest / name)
        record["files"][name] = sha256(source / name)
    for name in big:
        text = (source / name).read_text(errors="strict")
        record["files"][name] = sha256(source / name)
        if name == "OUTCAR" and source.name != "optics":
            text, tables = outcar_without_band_tables(text)
            record["cut"][name] = f"{tables} band-energy tables"
        elif name == "vasprun.xml":
            text = vasprun_without_projected(text)
            record["cut"][name] = "<projected>"
        with gzip.open(dest / f"{name}.gz", "wt") as handle:
            handle.write(text)
    return record


def unpacked(run_dir: Path, into: Path, keep: tuple[str, ...] | None = None) -> Path:
    """A copy of a fixture run with its .gz files unpacked, as the readers
    want them by name; ``keep`` limits which big files go in."""
    into.mkdir(parents=True)
    for path in run_dir.iterdir():
        name = path.name[:-3] if path.suffix == ".gz" else path.name
        if keep is not None and path.suffix == ".gz" and name not in keep:
            continue
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as src, open(into / name, "wb") as out:
                shutil.copyfileobj(src, out)
        else:
            shutil.copyfile(path, into / name)
    return into


def outcar_only(source: Path, into: Path) -> Path:
    """The DFPT run without its vasprun.xml, so the readers fall back to the
    OUTCAR for the Hessian and the Born charges."""
    into.mkdir(parents=True)
    for name in (*SMALL, "OUTCAR"):
        shutil.copyfile(source / name, into / name)
    return into


def read_everything(dfpt: Path, dfpt_outcar_only: Path, elastic: Path, loptics: Path) -> dict:
    """Every number the fixture's tests pin, from one set of run folders."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = {}
        for label, run in (("ir_dfpt", dfpt), ("ir_dfpt_outcar_only", dfpt_outcar_only)):
            spectrum = ir.gamma_point_ir_spectrum(run)
            born, eps_inf = ir._read_lepsilon(run)
            result[label] = {
                "frequencies_cm1": np.asarray(spectrum.positions).tolist(),
                "intensities": np.asarray(spectrum.intensities).tolist(),
                "eps_ion_check": {k: v for k, v in spectrum.metadata["eps_ion_check"].items() if k != "source"},
                "born_charges": np.asarray(born).tolist(),
                "eps_inf": np.asarray(eps_inf).tolist(),
            }
        result["elastic_GPa"] = np.asarray(xrd.read_elastic_moduli(elastic / "OUTCAR")).tolist()
        diel = optical.parse_optical_calculation(loptics)
        eps = np.asarray(diel.eps)
        result["loptics"] = {
            "points": int(eps.shape[0]),
            "energies_eV": [float(diel.energies_eV[0]), float(diel.energies_eV[-1])],
            "eps_imag_diag_max": [float(np.nanmax(eps[:, k, k].imag)) for k in range(3)],
            "eps_real_diag_first": [float(eps[0, k, k].real) for k in range(3)],
            "absorption_isotropic_max": float(np.max(optical.absorption_coefficient(diel).intensities)),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "tests/data/La2Ti2Se2O5_latiose")
    args = parser.parse_args()

    out = args.output
    if out.exists():
        shutil.rmtree(out)
    provenance = {
        "extracted": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "extracted_by": "scripts/lnmoch_fixtures/extract_fixture.py at commit "
        + subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "group_store": GROUP_STORE,
        "read_from": COPY,
        "copy_checked": "SHA-256 of every file read equal to the group store's, 2026-11-17",
        "owner_agreed": "2026-11-17",
        "runs": {},
    }
    for fixture, (source, big) in RUNS.items():
        record = write_run(args.runs / source, out / fixture, big)
        record["source"] = f"{GROUP_STORE}/{source}"
        provenance["runs"][fixture] = record
    head = (args.runs / "ibrion8" / "OUTCAR").read_text(errors="replace").splitlines()[0].strip()
    provenance["vasp"] = head

    setup = out / "phonopy_setup"
    setup.mkdir()
    provenance["runs"]["phonopy_setup"] = {"source": f"{GROUP_STORE}/phonons/331", "files": {}}
    for name in ("INCAR", "KPOINTS", "POSCAR", "SPOSCAR"):
        shutil.copyfile(args.runs / "phonons_331" / name, setup / name)
        provenance["runs"]["phonopy_setup"]["files"][name] = sha256(args.runs / "phonons_331" / name)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        original = read_everything(
            args.runs / "ibrion8",
            outcar_only(args.runs / "ibrion8", tmp / "orig_outcar_only"),
            args.runs / "ibrion6",
            args.runs / "optics",
        )
        trimmed = read_everything(
            unpacked(out / "dfpt_IBRION8", tmp / "dfpt"),
            unpacked(out / "dfpt_IBRION8", tmp / "dfpt_outcar_only", keep=("OUTCAR",)),
            unpacked(out / "elastic_IBRION6", tmp / "elastic"),
            unpacked(out / "loptics", tmp / "loptics"),
        )
    if trimmed != original:
        differing = [key for key in original if original[key] != trimmed[key]]
        print(f"trimmed copies read differently from the originals: {differing}", file=sys.stderr)
        return 1
    provenance["check"] = "every reader gives identical results on the trimmed copies and on the originals"

    (out / "reference.json").write_text(json.dumps(original, indent=1) + "\n")
    (out / "provenance.yaml").write_text(yaml.safe_dump(provenance, sort_keys=False, width=100))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"wrote {out} ({size / 1e6:.2f} MB); trimmed == original for every reader")
    return 0


if __name__ == "__main__":
    sys.exit(main())
