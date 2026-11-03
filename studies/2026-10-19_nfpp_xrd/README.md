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

## Result (job 58024085, 2026-10-19)

The host cell folds to Na16 O60 P16 Fe12, 18.0002 × 10.6062 × 6.4875 Å,
point group mm2 (symprec 0.1). Each relaxation volume is averaged over its
4 rotations (`xrd.orientation_average`); before that fix (job 58022465)
the supercells' single orientations gave shear strains near 10⁻³ and
split (6 2 0) from (6 −2 0) by up to 0.06°. The defects files are kept
here (`defects_*.yaml`).

Mean strain along a, b, c (×10⁻⁴), and the shifts of the strongest
reflections (Cu Kα):

| sample | ε_a | ε_b | ε_c | ΔV/V | (0 4 0), 33.81° | (6 2 0), 34.34° | (0 2 2), 32.35° |
|---|---|---|---|---|---|---|---|
| Ti, reducing | −10.5 | +3.8 | +1.4 | −5.3 | −0.013° | +0.025° | −0.007° |
| Ti, oxidising | −13.2 | −3.5 | −5.7 | −22.4 | +0.012° | +0.039° | +0.017° |
| Nb, reducing | −3.9 | +4.1 | +7.0 | +7.1 | −0.014° | +0.007° | −0.021° |
| Nb, oxidising | −29.0 | +10.4 | −8.6 | −27.1 | −0.036° | +0.069° | +0.011° |
| Mo, reducing | −5.5 | +3.5 | +6.7 | +4.7 | −0.012° | +0.012° | −0.019° |
| Mo, oxidising | −9.3 | −2.8 | +0.2 | −11.9 | +0.010° | +0.027° | +0.002° |

Relaxation volumes of the single defects (Å³, before averaging, which
keeps the trace):

| defect | 0 | +1 | +2 | −1 |
|---|---|---|---|---|
| Ti_Fe (three sites) | +4.5 | −19 to −23 | −40 | |
| Nb_Fe | | −11 to −15 | −31 to −42 | |
| Mo_Fe | +13.9 | −12 to −18 | | |
| v_Na (four configurations) | −0.6 to −6.0 | | | +17 to +24 |

- Every defect's relaxation volume moves by about 20–30 Å³ per unit of
  charge, in the direction of its charge. Whether that is physics or the
  charged-cell ambiguity is not known. If it is a per-charge artefact the
  same for every defect, it cancels in these charge-balanced samples to
  first order; that is not tested.
- No resolution was given, so nothing is called visible. For scale: the
  largest shift is 0.07°.
- The caveats above stand: charged cells, and an elastic tensor from a
  cell 6 GPa away (the shifts likely too large, by an unmeasured amount).
- Not included: the excess amplitudes' orientation average, diffuse
  scattering, and anything beyond first order in N.
