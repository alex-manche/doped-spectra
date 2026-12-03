#!/usr/bin/env python3
"""The checks of README.md's pass criterion, from VASP's own files (stdlib
only, so job.sh and parse.sh can call it anywhere). Reads, never writes
except its own JSON.

    refcheck.py relax  runs/<name>/relax     # exit 1 unless ionic + SCF converged
    refcheck.py static runs/<name>/xps       # exit 1 unless SCF converged, density exact
    refcheck.py summary runs/<name> OUT.json # everything, for the pass table

A run that reaches NELM exits 0 from VASP's side and 1 from job.sh's, so the
state of the Slurm job is not the check; these are.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import refcommon as rc

FORCE_TOL = 0.02  # eV/A, twice EDIFFG's magnitude: a looser reading than the relaxation's own stop


def incar_value(directory: Path, tag: str, default: str | None = None) -> str | None:
    return rc.incar_dict((directory / "INCAR").read_text()).get(tag, default)


def finished(directory: Path) -> bool:
    out = directory / "OUTCAR"
    return out.exists() and "General timing" in out.read_text(errors="replace")


def scf_steps(directory: Path) -> list[int]:
    """The SCF step count of every ionic step, from OSZICAR (the step's own
    number: ALGO = All writes some steps with no label, so counting lines
    undercounts; tier-1 job.sh)."""
    steps, n = [], 0
    pat = re.compile(r"^\s*([A-Za-z]{2,4}):?\s+(\d+)\s")
    for line in (directory / "OSZICAR").read_text(errors="replace").splitlines():
        if "F=" in line:
            steps.append(n)
            n = 0
            continue
        m = pat.match(line)
        if m:
            n = int(m.group(2))
    return steps


def scf_ok(directory: Path) -> tuple[bool, dict]:
    nelm = int(float(incar_value(directory, "NELM", "60")))
    steps = scf_steps(directory)
    outcar = (directory / "OUTCAR").read_text(errors="replace")
    not_reached = "EDIFF was not reached" in outcar
    ok = bool(steps) and max(steps) < nelm and not not_reached
    return ok, {"nelm": nelm, "scf_steps_max": max(steps) if steps else None, "scf_steps_last": steps[-1] if steps else None,
                "ionic_steps": len(steps), "ediff_not_reached": not_reached}


def last_density(directory: Path) -> tuple[float | None, float | None]:
    last = None
    for line in (directory / "OUTCAR").read_text(errors="replace").splitlines():
        if "number of electron" in line:
            last = line
    if last is None:
        return None, None
    nums = re.findall(r"-?\d+\.\d+", last)
    return (float(nums[0]), float(nums[1])) if len(nums) >= 2 else (None, None)


def nelect(directory: Path) -> float | None:
    for line in (directory / "OUTCAR").read_text(errors="replace").splitlines():
        if "total number of electrons" in line:
            return float(re.findall(r"-?\d+\.\d+", line)[0])
    return None


def density_ok(directory: Path) -> tuple[bool, dict]:
    ne, mu = last_density(directory)
    want_ne = nelect(directory)
    nupdown = incar_value(directory, "NUPDOWN")
    ok = ne is not None and want_ne is not None and abs(ne - want_ne) < 1e-3
    if nupdown is not None:
        ok = ok and mu is not None and abs(mu - float(nupdown)) < 1e-2
    return ok, {"final_electrons": ne, "nelect": want_ne, "final_moment": mu, "nupdown": nupdown}


def last_forces_and_pressure(directory: Path) -> dict:
    text = (directory / "OUTCAR").read_text(errors="replace").splitlines()
    forces, pressure, start = None, None, None
    for i, line in enumerate(text):
        if "TOTAL-FORCE" in line:
            start = i
        if "external pressure" in line:
            pressure = float(re.findall(r"-?\d+\.\d+", line)[0])
    if start is not None:
        fmax = 0.0
        for line in text[start + 2:]:
            if line.startswith(" ---"):
                break
            vals = line.split()
            if len(vals) >= 6:
                fmax = max(fmax, sum(float(x) ** 2 for x in vals[3:6]) ** 0.5)
        forces = fmax
    return {"max_force_eV_A": forces, "external_pressure_kB": pressure}


def moments(directory: Path, structure: Path) -> dict:
    """Per-ion tot moment of the last 'magnetization (x)' block, averaged by species."""
    text = (directory / "OUTCAR").read_text(errors="replace").splitlines()
    starts = [i for i, ln in enumerate(text) if "magnetization (x)" in ln]
    if not starts:
        return {}
    info = rc.read_poscar(structure)
    labels = [el for el, n in zip(info["species"], info["counts"]) for _ in range(n)]
    tot = []
    for ln in text[starts[-1] + 4:]:
        parts = ln.split()
        if not parts or not parts[0].isdigit():
            break
        tot.append(float(parts[-1]))
    by: dict[str, list[float]] = {}
    for el, m in zip(labels, tot):
        by.setdefault(el, []).append(m)
    return {el: {"mean": sum(v) / len(v), "min": min(v), "max": max(v), "n": len(v)} for el, v in by.items()}


def titels_in_outcar(directory: Path) -> list[str]:
    out = []
    for i, line in enumerate((directory / "OUTCAR").read_text(errors="replace").splitlines()):
        if i > 400:
            break
        if "TITEL" in line and "=" in line:
            t = " ".join(line.split("=", 1)[1].split())
            if t not in out:
                out.append(t)
    return out


def cmd_relax(directory: Path) -> int:
    if not finished(directory):
        print(f"{directory}: did not finish")
        return 1
    ok, scf = scf_ok(directory)
    ionic = "reached required accuracy" in (directory / "OUTCAR").read_text(errors="replace")
    f = last_forces_and_pressure(directory)
    print(json.dumps({"dir": str(directory), "scf_converged": ok, "ionic_converged": ionic, **scf, **f}))
    return 0 if ok and ionic else 1


def cmd_static(directory: Path) -> int:
    if not finished(directory):
        print(f"{directory}: did not finish")
        return 1
    ok, scf = scf_ok(directory)
    dok, dens = density_ok(directory)
    print(json.dumps({"dir": str(directory), "scf_converged": ok, "density_ok": dok, **scf, **dens}))
    return 0 if ok and dok else 1


def cmd_summary(run: Path, out: Path) -> int:
    name = run.name
    comp = rc.compounds()[name]
    exp = comp["expect"]
    res: dict = {"compound": name, "oxidation": comp["oxidation"], "structure_source": comp["source"]}
    relax, xps = run / "relax", run / "xps"
    verdict: dict[str, bool | None] = {}
    if finished(relax):
        ok, scf = scf_ok(relax)
        ionic = "reached required accuracy" in (relax / "OUTCAR").read_text(errors="replace")
        res["relax"] = {"scf_converged": ok, "ionic_converged": ionic, **scf, **last_forces_and_pressure(relax),
                        "moments": moments(relax, relax / "CONTCAR")}
        verdict["relax_converged"] = bool(ok and ionic)
        f = res["relax"]["max_force_eV_A"]
        verdict["forces_below_tolerance"] = f is not None and f < FORCE_TOL
        a, b = rc.read_poscar(relax / "POSCAR"), rc.read_poscar(relax / "CONTCAR")
        res["relax"]["volume_change_percent"] = 100 * (vol(b["lattice"]) / vol(a["lattice"]) - 1)
    else:
        verdict["relax_converged"] = None
    if finished(xps):
        ok, scf = scf_ok(xps)
        dok, dens = density_ok(xps)
        res["xps_static"] = {"scf_converged": ok, "density_ok": dok, **scf, **dens, "moments": moments(xps, xps / "POSCAR"),
                             "titels": titels_in_outcar(xps)}
        verdict["xps_converged"] = bool(ok and dok)
        titels = res["xps_static"]["titels"]
        want = [rc.EXPECTED_TITELS[rc.POTCAR_VARIANTS[el]] for el in rc.read_poscar(xps / "POSCAR")["species"]]
        verdict["titels_as_expected"] = titels == want
        m = res["xps_static"]["moments"].get(exp["element"], {})
        mean = m.get("mean")
        res["moment_per_cation_muB"] = mean
        if mean is not None:
            inside = exp["lo"] <= mean <= exp["hi"]
            res["moment_class"] = ("as expected" if inside else
                                   "collapsed (<0.5 of nominal)" if abs(mean) < 0.5 * abs(exp["nominal"]) else "reduced or enhanced")
            verdict["moment_as_expected"] = inside if exp["kind"] == "strict" else None
            res["moment_kind"] = exp["kind"]
    else:
        verdict["xps_converged"] = None
    res["verdict"] = verdict
    res["pass"] = all(v for v in verdict.values() if v is not None) and verdict.get("xps_converged") is not None
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"{name}: pass={res['pass']} {verdict}")
    return 0


def vol(a):
    return abs(a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
               + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))


def main(argv: list[str]) -> int:
    if len(argv) >= 3 and argv[1] == "relax":
        return cmd_relax(Path(argv[2]))
    if len(argv) >= 3 and argv[1] == "static":
        return cmd_static(Path(argv[2]))
    if len(argv) >= 4 and argv[1] == "summary":
        return cmd_summary(Path(argv[2]), Path(argv[3]))
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
