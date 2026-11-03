# NFPP dopant concentrations at the samples' conditions (run 2026-10-19)

## What

One read-only Python job on a compute node: the doped thermodynamics in
`michael_archive/pyrophosphate/analysis_v66/{Ti,Nb,Mo}/*_thermo.json.gz`,
solved at `doped_figs.py`'s conditions, unchanged:

- annealing at 873 K, quenched to 300 K;
- the most reducing and the most oxidising chemical-potential limit, by μ_O;
- the intrinsic vacancies with one dopant at a time, at equilibrium (no
  concentration fixed);
- `doped_figs.py`'s chemical potentials, built the same way.

It prints and writes (`out/`) each dopant's charge-state concentrations and
fractions, and its total against the samples' x = 0.05 per formula unit.

## Why

Spectra at real concentrations (`spec sample`) need each defect's
charge-state fractions. The NFPP single-defect spectra cover the +1 state
of each metal dopant only (and XPS of Mo +4), so these fractions decide
which sums can be made. The files are too large for a login node: loading
them there was killed by its memory limit.

## Run it (on BlueBEAR)

The job reads nothing but michael_archive and writes only `out/` here.

```bash
sbatch job.sh
```

## Cost

One core, under an hour.

## Result (job 58005942, 2026-10-19)

Fe sites 9.69 × 10²¹ cm⁻³, so x = 0.05 is 1.62 × 10²⁰ cm⁻³; band gap 3.194 eV.
The limits are the reducing Na4Fe3P4O15–NaFePO4–Na4P2O7–P (μ_O −3.293 eV)
and the oxidising Na4Fe3P4O15–NaFePO4–Na9Fe3P8O29–Na3Fe3(PO4)4 (μ_O
−1.421 eV).

| dopant | limit | E_F (eV) | dopant total (cm⁻³) | of x = 0.05 | charge states (share) |
|---|---|---|---|---|---|
| Ti | reducing | 0.755 | 5.5 × 10¹⁸ | 3.4% | +1 on all three sites (61 / 29 / 10%) |
| Ti | oxidising | 0.220 | 6.7 × 10¹² | 4 × 10⁻⁸ | +2 on O2.04 72%, +1 elsewhere |
| Nb | reducing | 0.345 | 3.4 × 10¹⁵ | 2 × 10⁻⁵ | +2: O2.04 92%, O2.05O2.18 7% |
| Nb | oxidising | 0.220 | 5.8 × 10⁴ | 4 × 10⁻¹⁶ | +2: O2.04 96% |
| Mo | reducing | 0.353 | 8.5 × 10¹⁵ | 5 × 10⁻⁵ | +1 on all three sites (38 / 37 / 25%) |
| Mo | oxidising | 0.283 | 2.1 × 10¹⁸ | 1.3% | +1 on all three sites (38 / 37 / 25%) |

At equilibrium with these chemical potentials, no dopant reaches the
samples' x = 0.05: the most soluble, Ti at the reducing limit, reaches
3.4% of it. v_Na is 2.8 × 10²⁰ cm⁻³ at the oxidising limit. The CSVs are in
`out/` on BlueBEAR.

## Result with each dopant fixed at x = 0.05 (2026-10-19)

The samples are made at x = 0.05, far beyond the equilibrium solubility
above. Each dopant's total is fixed at 1.615 × 10²⁰ cm⁻³ (doped's
`fixed_defects`, through py-sc-fermi 2.2.2), split over the three Fe sites
by their equilibrium shares at the same limit. py-sc-fermi refused
degeneracies of 0.9999999999999999 that doped had scaled to 1, so the
script rounds those up and refuses anything genuinely below 1 (12 and 24
rounded, none refused).

**`--fixed`, as doped 3.2.1 does it (job 58018273)**: the dopant is fixed
after the anneal only. The vacancies are then frozen as if it were absent
at 873 K, nothing compensates it, and at the reducing limit every dopant
comes out neutral with E_F at 2.4–2.6 eV. That is an artefact of where the
dopant enters.

**`--fixed-anneal`, the dopant present at 873 K too (job 58019882)**:

| dopant | limit | E_F (eV) | dominant state (share) | v_Na (cm⁻³) |
|---|---|---|---|---|
| Ti | reducing | 1.89 | +1 on all three sites (61 / 29 / 10%) | 1.6 × 10²⁰ |
| Ti | oxidising | 0.49 | +1 (73 / 20 / 7%) | 4.4 × 10²⁰ |
| Nb | reducing | 1.27 | +1 on O2.04 90%, O2.05O2.18 7%; +2 on O2.04 2% | 1.7 × 10²⁰ |
| Nb | oxidising | 0.52 | +2 on O2.04 96%, O2.05O2.18 4% | 5.9 × 10²⁰ |
| Mo | reducing | 1.88 | +1 on all three sites (38 / 37 / 25%) | 1.6 × 10²⁰ |
| Mo | oxidising | 0.50 | +1 (38 / 37 / 25%) | 4.3 × 10²⁰ |

Na vacancies compensate the dopants: at the reducing limit one per
dopant. This is doped's procedure with one change, written in
`concentrations.py`; it uses doped's private `_generate_defect_system` and
`_fix_defect_concentrations`, so a doped upgrade may need it updated.
