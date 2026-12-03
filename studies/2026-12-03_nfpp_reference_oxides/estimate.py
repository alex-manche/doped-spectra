#!/usr/bin/env python3
"""The cost estimate in README.md, reproducible: core-hours per compound from the
cell and k-mesh, scaled from the one measured NFPP XPS run. An ESTIMATE, to be
replaced by the pilot's measured cost (README.md, "Cost").

Scaling. One SCF step costs ~ nspin * nk * NB^2 * NPW (the orthogonalisation
term). Measured anchor (../2026-10-23_nfpp_tier1 README, "Cost"): the NFPP bulk
XPS static, 208 atoms, Gamma only, vasp_gam, ISPIN 2, ALGO = All, 130 SCF steps
= 33 core-h, i.e. 914 core-s per step, with NB ~ 768 and NPW ~ 18 V (V in A^3 at
ENCUT 400 eV). vasp_gam halves both the plane waves and the work (real
wavefunctions) of vasp_std, so a vasp_std k-point costs about 4x per unit; the
anchor is rescaled accordingly. A 0.6 parallel efficiency is applied for 32
ranks on cells this small.

SCF steps per compound: relaxation pass 1 = 40 + 6 per ionic step (30 steps),
pass 2 = 40 + 6 per ionic step (4 steps); XPS static = 130 (tier-1's ALGO = All
from scratch took 123-130). Total 414.

    python estimate.py          # needs pymatgen
"""

from __future__ import annotations

import yaml
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

import refcommon as rc

ANCHOR_CORE_S = 914.0
ANCHOR_UNIT = 2 * 768**2 * (18 * 2477) / 2          # nspin * NB^2 * NPW (Gamma-only half)
SPEC_PER_UNIT = ANCHOR_CORE_S / ANCHOR_UNIT * 4      # vasp_std k-point, 4x vasp_gam
EFFICIENCY = 0.6
STEPS = 40 + 6 * 30 + 40 + 6 * 4 + 130
NTASKS = 32
VAL = {"Li_sv": 3, "Na_pv": 7, "Ti_sv": 12, "Nb_sv": 13, "Mo_sv": 14, "Fe": 8, "P": 5, "O": 6}


def main() -> None:
    total = 0.0
    rows = []
    for task, (name, comp) in enumerate(rc.compounds().items(), start=1):
        s = Structure.from_file(rc.HERE / comp["structure"])
        info = rc.read_poscar(rc.HERE / comp["structure"])
        mesh = rc.kmesh(info["lattice"])
        nk = len(SpacegroupAnalyzer(s, symprec=0.01).get_ir_reciprocal_mesh(mesh, is_shift=(0, 0, 0)))
        nelect = sum(VAL[rc.POTCAR_VARIANTS[el]] * n for el, n in zip(info["species"], info["counts"]))
        nb = int(nelect / 2 + info["natoms"] / 2 + 8)
        npw = 18 * s.volume
        unit = 2 * nb**2 * npw
        core_s = STEPS * nk * unit * SPEC_PER_UNIT / EFFICIENCY
        ch = core_s / 3600
        rows.append((task, name, info["natoms"], "x".join(map(str, mesh)), nk, nelect, nb, round(s.volume, 1), ch, ch / NTASKS))
        total += ch
    print("task  compound      atoms  k-mesh   nk_irr  electrons  NB   V(A^3)  core-h  wall-h(32 ranks)")
    for r in rows:
        print(f"{r[0]:>4}  {r[1]:<12}  {r[2]:>5}  {r[3]:<7}  {r[4]:>6}  {r[5]:>9}  {r[6]:>3}  {r[7]:>6}  {r[8]:>6.1f}  {r[9]:>6.2f}")
    print(f"total {total:.0f} core-h")


if __name__ == "__main__":
    main()
