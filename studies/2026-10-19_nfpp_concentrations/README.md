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
