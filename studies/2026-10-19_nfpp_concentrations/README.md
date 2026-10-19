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
