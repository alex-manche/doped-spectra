#!/usr/bin/env python3
"""Charge-state concentrations of the NFPP dopants at the samples'
conditions, from the doped thermodynamics in michael_archive (README.md).

The conditions and the chemical potentials are doped_figs.py's, unchanged:
anneal at 873 K, quench to 300 K, the most reducing and the most oxidising
limit (by mu_O), the intrinsic vacancies with one dopant at a time,
equilibrium (no concentration fixed). Writes one CSV per dopant and limit,
per charge state, and prints each dopant's charge-state fractions and its
total against the samples' x = 0.05 per formula unit.

    python concentrations.py           # equilibrium, as doped_figs.py
    python concentrations.py --fixed   # each dopant's total fixed at x = 0.05
    python concentrations.py --fixed-anneal   # ... and present during the anneal too

With --fixed, each dopant's total is fixed at x = 0.05 (doped's
fixed_defects, through py-sc-fermi), split over the three Fe sites by
their shares at equilibrium at the same limit (Boltzmann weights at the
annealing temperature); its charge states, the vacancies and E_F then
follow. doped 3.2.1 applies fixed_defects after the anneal only, so the
vacancies are frozen as if the dopant were absent at 873 K. --fixed-anneal
is doped's own anneal-then-quench (FermiSolver._generate_annealed_defect_system)
with that one change: the dopant totals are fixed at 873 K as well, the
vacancies' totals frozen there, and at 300 K the dopants' charge states
re-equilibrate with their totals fixed. Run on a compute node: the files
need ~10 GB.
"""

from __future__ import annotations

import inspect
import warnings
from pathlib import Path

warnings.simplefilter("ignore")

import sys  # noqa: E402

from monty.serialization import loadfn  # noqa: E402
from pymatgen.core import Structure  # noqa: E402
from doped.thermodynamics import DefectThermodynamics, FermiSolver  # noqa: E402

P = Path("/rds/projects/s/scanlodo-nexgenna/michael_archive/pyrophosphate")
A = P / "analysis_v66"
DOP, DOS = ["Ti", "Nb", "Mo"], P / "Host/bulk_ebs/dos/vasprun.xml"
T_ANN, T_Q, X_FU = 873, 300, 0.05  # doped_figs.py
OUT = Path(__file__).resolve().parent / "out"


def kw(f, **k):
    p = inspect.signature(f).parameters
    return {a: b for a, b in k.items() if a in p}


def chempots():
    """doped_figs.py's chempots(): the host's limits with each dopant's
    chemical potential at the matching facet."""
    host = loadfn(A / "cpa_host.json.gz").chempots
    cp = {X: loadfn(A / f"cpa_{X}.json.gz").chempots for X in DOP}
    m = {"elemental_refs": dict(host["elemental_refs"]), "limits": {}, "limits_wrt_el_refs": {}}
    for X in DOP:
        m["elemental_refs"][X] = cp[X]["elemental_refs"][X]
    for facet, rel0 in host["limits_wrt_el_refs"].items():
        rel = dict(rel0)
        for X in DOP:
            k = next(k for k in cp[X]["limits_wrt_el_refs"] if k.rsplit("-", 1)[0] == facet)
            rel[X] = cp[X]["limits_wrt_el_refs"][k][X]
        m["limits_wrt_el_refs"][facet] = rel
        m["limits"][facet] = {el: rel[el] + m["elemental_refs"][el] for el in rel}
    return m


ROUNDED: list[float] = []


def tolerate_round_off() -> None:
    """doped scales each degeneracy it hands py-sc-fermi to be >= 1, but the
    ratio can land at 1 - 1e-16, which py-sc-fermi 2.2.2 refuses. Round a
    degeneracy within 1e-6 of 1 up to 1 and record it; refuse anything
    genuinely below 1."""
    from py_sc_fermi.defect_charge_state import DefectChargeState

    original = DefectChargeState.__init__

    def init(self, charge, degeneracy=1, *args, **kwargs):
        if degeneracy < 1 and degeneracy > 1 - 1e-6:
            ROUNDED.append(float(degeneracy))
            degeneracy = 1.0
        elif degeneracy < 1:
            raise ValueError(f"degeneracy {degeneracy!r} of a charge-{charge} state is below 1, not round-off")
        original(self, charge, degeneracy, *args, **kwargs)

    DefectChargeState.__init__ = init


def anneal_with_dopant(solver, single, el_refs, pinned, dopant):
    """doped's anneal-then-quench, the dopant totals fixed at both
    temperatures. Returns (E_F, {name: {charge: cm^-3}}) at the quench."""
    hot = solver._generate_defect_system(single_chempot_dict=single, el_refs=el_refs,
                                         temperature=T_ANN, fixed_defects=pinned)
    frozen = {name: conc for name, conc in hot.concentration_dict().items()
              if name not in ("Fermi Energy", "n0", "p0", "Dopant") and not name.startswith(f"{dopant}_Fe")}
    cold = solver._generate_defect_system(single_chempot_dict=single, el_refs=el_refs, temperature=T_ANN)
    for species in cold.defect_species:
        if species.name in frozen:
            species.fix_concentration(frozen[species.name] / 1e24 * cold.volume)
    solver._fix_defect_concentrations(cold, pinned)
    cold.temperature = T_Q
    result = cold.concentration_dict(decomposed=True)
    return float(cold.concentration_dict()["Fermi Energy"]), result


def site(name) -> str:
    """A defect entry's name without its charge state."""
    return str(name).rsplit("_", 1)[0] if str(name).rsplit("_", 1)[-1].lstrip("+-").isdigit() else str(name)


def main() -> None:
    anneal = "--fixed-anneal" in sys.argv[1:]
    fixed = anneal or "--fixed" in sys.argv[1:]
    OUT.mkdir(exist_ok=True)
    m = chempots()
    lims, ER = m["limits_wrt_el_refs"], m["elemental_refs"]
    red = min(lims, key=lambda k: lims[k]["O"])
    ox = max(lims, key=lambda k: lims[k]["O"])
    ents, th0 = {}, None
    for X in DOP:
        th0 = loadfn(A / X / f"{X}_thermo.json.gz")
        for e in (th0.defect_entries.values() if isinstance(th0.defect_entries, dict) else th0.defect_entries):
            ents[e.name] = e
    intr = [e for n, e in ents.items() if n.startswith("v_")]
    dop = {X: [e for n, e in ents.items() if n.startswith(f"{X}_Fe")] for X in DOP}
    vbm, gap = th0.vbm, th0.band_gap
    bulk = Structure.from_file(P / "Host/bulk_supercell_v66/CONTCAR")
    nfe = sum(s.specie.symbol == "Fe" for s in bulk) / (bulk.volume * 1e-24)
    target = X_FU / 3 * nfe
    print(f"Fe sites {nfe:.3e} cm^-3; x = {X_FU} per formula unit -> {target:.3e} cm^-3; gap {gap:.3f} eV")
    print(f"limits: reducing {red} (mu_O {lims[red]['O']:.3f}), oxidising {ox} (mu_O {lims[ox]['O']:.3f})")

    for X in DOP:
        td = DefectThermodynamics(intr + dop[X], chempots=m, vbm=vbm, band_gap=gap)
        fs = FermiSolver(**kw(FermiSolver.__init__, defect_thermodynamics=td, bulk_dos=str(DOS), chempots=m, el_refs=ER))
        if fixed:
            if "fixed_defects" not in inspect.signature(fs.scan_temperature).parameters:
                sys.exit("this doped's scan_temperature takes no fixed_defects: refusing to fall back to equilibrium")
            tolerate_round_off()
            fixed_solver = FermiSolver(**kw(FermiSolver.__init__, defect_thermodynamics=td, bulk_dos=str(DOS),
                                            chempots=m, el_refs=ER, backend="py-sc-fermi"))
        for tag, lim in (("reducing", red), ("oxidising", ox)):
            settings = dict(annealing_temperature_range=[T_ANN], quenched_temperature_range=[T_Q],
                            chempots=lims[lim], el_refs=ER, per_charge=True)
            df = fs.scan_temperature(**kw(fs.scan_temperature, **settings)).reset_index()
            dcol = next(c for c in df.columns if "defect" in str(c).lower())
            ccol = next(c for c in df.columns if "concentration" in str(c).lower())
            if fixed:
                mine = df[df[dcol].astype(str).str.startswith(f"{X}_Fe")]
                shares = mine.groupby(mine[dcol].map(site))[ccol].sum()
                shares = shares / shares.sum()
                pinned = {name: float(target * share) for name, share in shares.items()}
                print(f"\n{X}, {tag}: fixing " + ", ".join(f"{k} {v:.3e}" for k, v in pinned.items()))
                if anneal:
                    e_f, decomposed = anneal_with_dopant(fixed_solver, lims[lim], ER, pinned, X)
                    import pandas as pd

                    df = pd.DataFrame([{"Defect": name, "Charge": q, "Concentration (cm^-3)": c, "Fermi Level": e_f}
                                       for name, charges in decomposed.items() if isinstance(charges, dict)
                                       for q, c in charges.items()])
                else:
                    df = fixed_solver.scan_temperature(**settings, fixed_defects=pinned).reset_index()
                dcol = next(c for c in df.columns if "defect" in str(c).lower())
                ccol = next(c for c in df.columns if "concentration" in str(c).lower())
            prefix = "fixed_anneal_" if anneal else "fixed_" if fixed else ""
            df.to_csv(OUT / f"{prefix}{X}_{tag}.csv", index=False)
            qcol = next((c for c in df.columns if "charge" in str(c).lower()), None)
            fcol = next(c for c in df.columns if "fermi" in str(c).lower())
            mine = df[df[dcol].astype(str).str.startswith(f"{X}_Fe")]
            total = float(mine[ccol].sum())
            print(f"\n== {X}, {tag}: E_F {float(df[fcol].iloc[0]):.3f} eV; {X}_Fe total {total:.3e} cm^-3 "
                  f"({total / target:.3g} of x = {X_FU})")
            for _, row in mine.sort_values(ccol, ascending=False).iterrows():
                share = float(row[ccol]) / total if total else 0.0
                if share >= 1e-4:
                    q = row[qcol] if qcol else ""
                    print(f"   {row[dcol]!s:32s} {q!s:>4}  {float(row[ccol]):.3e}  {share:7.2%}")
            vac = df[df[dcol].astype(str).str.startswith("v_")]
            for name, conc in vac.groupby(vac[dcol].astype(str).str.replace(r"_C\d.*$", "", regex=True))[ccol].sum().items():
                print(f"   {name:32s}       {conc:.3e}")


if __name__ == "__main__":
    main()
    if ROUNDED:
        print(f"\n{len(ROUNDED)} degeneracies within 1e-6 below 1 rounded up to 1 "
              f"(smallest {min(ROUNDED)!r})")
