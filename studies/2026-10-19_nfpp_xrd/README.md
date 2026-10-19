# The XRD lattice shift of doped NFPP at x = 0.05 (run 2026-10-19)

## What

`spec xrd sample` for Ti-, Nb- and Mo-doped NFPP at the reducing and the
oxidising limit: six samples. No new DFT. One compute-node job reads:

- the concentrations of `../2026-10-19_nfpp_concentrations` (`--fixed-anneal`:
  each dopant at x = 0.05, present during the 873 K anneal);
- each (defect, charge) state's fixed-cell relaxation, as doped recorded it;
- the bulk supercell, `Host/bulk_supercell_v66`;
- the elastic tensor of `../2026-10-19_nfpp_elastic`.

`make_defects.py` writes one `--defects` file per sample: every
(configuration, charge) above 10¹⁵ cm⁻³ as its own entry, the dopant's and
the Na, Fe and O vacancies'. It refuses a state with no recorded relaxation.

## Two caveats, before any number

- **Charged cells** (`--allow-charged`). The dopants are +1 or +2 and most
  Na vacancies −1. A charged periodic cell's pressure is not uniquely
  defined (Bruneval et al., PRB 91, 024107 (2015)), so neither is its
  elastic dipole. The neutral states, such as much of v_Na at the oxidising
  limit, carry no such caveat.
- **The elastic tensor is for another cell.** The defects' host is
  18.00 × 10.61 × 6.49 Å (`bulk_cell.vasp`, folded out of the bulk
  supercell; it prints +11 to +15 kB at 400 eV). The tensor was measured on
  the DFPT run's cell, 18.39 × 10.77 × 6.60 Å, which prints −46 kB. About
  6 GPa apart, the defects' host is likely stiffer, so these shifts are
  likely too large. By how much is not measured: perhaps 25–40% from a
  typical pressure derivative of the bulk modulus, which NFPP's is not
  known to be.

## Run it (on BlueBEAR)

```bash
sbatch job.sh
```

## Cost

One core, minutes.
