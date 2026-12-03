#!/usr/bin/env python3
"""The dry run (README.md): everything that can be checked without VASP, into a
scratch directory, never into this folder.

    python dryrun.py SCRATCH --library ~/Documents/Bham/MY_PSP/POT_GGA_PAW_PBE_54 \
        --python PYTHON_WITH_DOPED_SPECTRA --repo REPO

Checks: INCAR syntax (every line TAG = value, known tags only), MAGMOM and LDAU
list lengths against the POSCAR, POTCAR order and TITELs against the explicit map
and NFPP's, the XPS INCARs against the NFPP tier-1 XPS INCARs frozen in
nfpp_tier1_incars/ (tag for tag), KPOINTS, array index -> folder, and the
FEFF setup. Prints one line per check and exits 1 on the first failure.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import refcommon as rc

KNOWN_TAGS = {
    "SYSTEM", "GGA", "PREC", "ENCUT", "ISPIN", "LASPH", "LMAXMIX", "LREAL", "ADDGRID", "MAGMOM", "NUPDOWN",
    "LDAU", "LDAUTYPE", "LDAUL", "LDAUU", "LDAUJ", "LDAUPRINT", "ALGO", "EDIFF", "NELM", "ISMEAR", "SIGMA",
    "IBRION", "ISIF", "NSW", "EDIFFG", "LWAVE", "LCHARG", "KPAR", "ICORELEVEL", "NELMDL",
}
SYSTEM_TAGS = {"MAGMOM", "NUPDOWN", "LDAUL", "LDAUU", "LDAUJ", "NELECT"}  # differ by cell, by construction


def ok(msg: str) -> None:
    print(f"ok   {msg}")


def fail(msg: str) -> None:
    print(f"FAIL {msg}")
    sys.exit(1)


def expand(text: str) -> list[float]:
    out: list[float] = []
    for tok in text.split():
        if "*" in tok:
            n, v = tok.split("*")
            out += [float(v)] * int(n)
        else:
            out.append(float(tok))
    return out


def check_incar(path: Path, info: dict, label: str, nfpp: dict[str, str]) -> None:
    text = path.read_text()
    tags = {}
    for i, ln in enumerate(text.splitlines(), 1):
        if not ln.strip():
            continue
        if ln.count("=") != 1 or "[" in ln or "," in ln:
            fail(f"{label}: line {i} is not 'TAG = value' without brackets/commas: {ln!r}")
        k, v = (x.strip() for x in ln.split("="))
        if k.upper() not in KNOWN_TAGS:
            fail(f"{label}: unknown tag {k}")
        if k.upper() in tags:
            fail(f"{label}: {k} twice")
        tags[k.upper()] = v
    if len(expand(tags["MAGMOM"])) != info["natoms"]:
        fail(f"{label}: MAGMOM has {len(expand(tags['MAGMOM']))} values for {info['natoms']} atoms")
    for t in ("LDAUL", "LDAUU", "LDAUJ"):
        if len(tags[t].split()) != len(info["species"]):
            fail(f"{label}: {t} has {len(tags[t].split())} values for {len(info['species'])} species")
    if "ISPIN = 2" not in text:
        fail(f"{label}: not ISPIN = 2")
    ok(f"{label}: syntax, MAGMOM ({info['natoms']} atoms) and LDAU lists ({len(info['species'])} species)")
    # physics tags against NFPP, tag for tag
    for k, v in nfpp.items():
        if k in SYSTEM_TAGS:
            continue
        if k not in tags:
            fail(f"{label}: NFPP has {k} = {v}; here it is missing")
        a, b = v.replace("True", "T").upper(), tags[k].replace("True", "T").upper()
        try:
            same = float(a) == float(b)
        except ValueError:
            same = a == b
        if not same:
            fail(f"{label}: {k} = {tags[k]} here, {v} in NFPP")
    extra = set(tags) - set(nfpp)
    ok(f"{label}: every NFPP XPS tag present and equal (system tags aside); extra here: {sorted(extra)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    if args.scratch.resolve() == rc.HERE or rc.HERE in args.scratch.resolve().parents:
        fail("scratch must be outside this folder")
    if args.scratch.exists():
        shutil.rmtree(args.scratch)
    args.scratch.mkdir(parents=True)
    run = lambda *c: subprocess.run(c, capture_output=True, text=True, cwd=rc.HERE)  # noqa: E731

    done = run(sys.executable, "prepare.py", "--root", str(args.scratch), "--library", str(args.library), "--no-production")
    if done.returncode:
        fail(f"prepare.py: {done.stdout}{done.stderr}")
    comps = rc.compounds()
    dirs = (args.scratch / "dirs.txt").read_text().split()
    nfpp_xps = rc.incar_dict((rc.HERE / "nfpp_tier1_incars" / "xps_Mo_Fe_C1_O2.04_+1.INCAR").read_text())
    nfpp_xps_ti = rc.incar_dict((rc.HERE / "nfpp_tier1_incars" / "xps_Ti_Fe_C1_O2.04_+1.INCAR").read_text())
    if {k: v for k, v in nfpp_xps.items() if k not in SYSTEM_TAGS | {"NELM"}} != \
            {k: v for k, v in nfpp_xps_ti.items() if k not in SYSTEM_TAGS | {"NELM"}}:
        fail("the frozen NFPP Mo and Ti XPS INCARs differ in physics")
    nfpp_xps["NELM"] = "500"  # the recipe's value; Mo's rerun has it, Ti's older run 300
    for task, (name, comp) in enumerate(comps.items(), start=1):
        if dirs[task - 1] != f"runs/{name}":
            fail(f"array index {task} -> {dirs[task - 1]}, expected runs/{name}")
        r = args.scratch / "runs" / name
        info = rc.read_poscar(r / "relax" / "POSCAR")
        # POTCAR
        t = rc.titels((r / "POTCAR").read_text())
        want = [rc.EXPECTED_TITELS[rc.POTCAR_VARIANTS[el]] for el in info["species"]]
        if t != want:
            fail(f"{name}: POTCAR TITELs {t} != {want} for species order {info['species']}")
        if any("Fe_pv" in x for x in t):
            fail(f"{name}: Fe_pv in the POTCAR")
        ok(f"{name}: POTCAR order {info['species']} = TITELs {[x.split()[1] + ' ' + x.split()[2] for x in t]}")
        # relax INCAR: physics against the NFPP XPS INCAR minus the technique tags
        nfpp_phys = {k: v for k, v in nfpp_xps.items() if k not in ("ICORELEVEL", "IBRION", "NSW", "LCHARG", "LWAVE")}
        check_incar(r / "relax" / "INCAR", info, f"{name}/relax", nfpp_phys)
        # relaxed CONTCAR stand-in -> the XPS static
        shutil.copyfile(r / "relax" / "POSCAR", r / "relax" / "CONTCAR")
        done = run(sys.executable, "make_xps.py", str(r), "--python", args.python, "--repo", str(args.repo))
        if done.returncode:
            fail(f"make_xps.py {name}: {done.stdout}{done.stderr}")
        check_incar(r / "xps" / "INCAR", info, f"{name}/xps", nfpp_xps)
        xi = rc.incar_dict((r / "xps" / "INCAR").read_text())
        if xi.get("ICORELEVEL") != "1" or xi.get("IBRION") != "-1" or xi.get("NSW") != "0":
            fail(f"{name}/xps: not a static ICORELEVEL = 1 run")
        for tag, v in (("ENCUT", 400.0), ("SIGMA", 0.05), ("EDIFF", 1e-6)):
            if float(xi[tag]) != v:
                fail(f"{name}/xps: {tag} = {xi[tag]}")
        ldauu = [float(x) for x in xi["LDAUU"].split()]
        for el, u in zip(info["species"], ldauu):
            if u != rc.HUBBARD_U.get(el, 0.0):
                fail(f"{name}/xps: U({el}) = {u}")
        k1 = (r / "relax" / "KPOINTS").read_text().split()[-3:]
        k2 = (r / "xps" / "KPOINTS").read_text().split()[-3:]
        ok(f"{name}: k-mesh {'x'.join(k1)} (relax) {'x'.join(k2)} (xps); LDAUU {ldauu}; manifest {'xps_manifest.yaml' in [p.name for p in (r / 'xps').iterdir()]}")
        if not (r / "xps" / "xps_manifest.yaml").exists() or not (r / "xps" / "POTCAR").exists():
            fail(f"{name}/xps: no manifest or POTCAR")
        # FEFF
        for el in comp["feff"]:
            if el not in info["species"]:
                fail(f"{name}: FEFF absorber {el} not in the cell")
        (r / "relax" / ".relax_done").touch()
    done = run(sys.executable, "make_feff.py", "--root", str(args.scratch), "--python", args.python, "--repo", str(args.repo))
    if done.returncode:
        fail(f"make_feff.py: {done.stdout}{done.stderr}")
    print(done.stdout.strip())
    ok("make_feff.py wrote the FEFF folders")
    for script in ("job.sh", "job_feff.sh", "run.sh", "parse.sh", "sample_dopant_line.sh"):
        if (rc.HERE / script).exists() and run("bash", "-n", script).returncode:
            fail(f"bash -n {script}")
    ok("bash -n on every script")
    print("DRY RUN PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
