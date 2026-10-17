# Does the hybrid Hessian reproduce v_Cd(0)'s dimer stretch?

The validation target for `--fill` (`doped_spectra/hessian.py`), on a real
defect. **No new VASP runs**: it reuses the full finite-displacement IR run
of neutral v_Cd in CdTe that already exists on BlueBEAR.

## The question

In the 63-atom v_Cd(0) cell the two Te next to the vacancy pair up. Their
stretch sits at 153.6 cm⁻¹, with 89% of the mode's weight on the two
dimer atoms (`docs/design.md`). The full finite-displacement run behind
that number is 378 statics: every atom ±0.01 Å along x, y and z.

It is `/rds/projects/s/scanlodo-nexgenna/cdte_ir/pbe/v_Cd_0/_IR` on
BlueBEAR (`phonopy_disp.yaml`, `phonon_displacements/disp-001` to
`disp-378`, `born_charges/`), with the bulk at `pbe/bulk/_IR`. Each of
those statics holds the forces on every atom. So the statics of
the atoms within R of the vacancy are exactly what `spec ir setup
--displace-within R` would have run, and the hybrid Hessian can be built
from them without a single new calculation. How close does it get to the
full result as R grows, for each filler?

| R (Å) | atoms displaced, in the relaxed cell | statics |
|---|---|---|
| 3 | 4 (the four Te next to the vacancy) | 24 |
| 5.1 | 16 (+ the 12 second-shell Cd, 4.46–5.08 Å) | 96 |
| 5.5 | 26 (+ 10 Te, 5.29–5.46 Å) | 156 |
| 6 | 28 (+ 2 Te at 5.63 and 5.66 Å) | 168 |
| full | 63 | 378 |

The relaxation moved two of the second-shell Cd 0.51 and 0.57 Å from their
bulk sites, out to 5.00 and 5.08 Å (`tests/data/CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR`).
Below 5.1 Å they sit outside R, and the bulk filler refuses the cell, as
it should; `convergence.py` records the refusal and goes on.

## Run it

```bash
# 1. The compact fixture: the statics within 6 A, trimmed to forces and
#    positions (~1.4 kB each, gzipped), the Born charges, and the full
#    result computed from all 378. Read-only on --fd-dir. Run it where
#    the run is, or on a copy of phonopy_disp.yaml, phonon_displacements/
#    and born_charges/.
python extract_fixture.py --fd-dir /rds/projects/s/scanlodo-nexgenna/cdte_ir/pbe/v_Cd_0/_IR --radius 6.0

# 2. The convergence table and figure, from the fixture alone.
python convergence.py --radii 3 5.1 5.5 6 --markdown table.md --figure convergence.png
```

`extract_fixture.py` finds the vacancy with doped
(`get_defect_type_site_idxs_and_unrelaxed_structure`, against the 64-atom
`tests/data/CdTe_bulk_IR`); `--defect-frac-coords` overrides it. It
refuses a run whose displacements are not ±d along Cartesian x, y and z,
and one that lacks any static of an atom within the radius. It writes
`provenance.yaml` with the SHA-256 of every original file it used, the
VASP version and build, the INCAR and k-mesh, and the timings it can find,
following `tests/data/README.md`.

`tests/test_vcd0_hybrid_scripts.py` runs both scripts end to end on a
synthetic 378-static run whose answer is known.

## The pass criterion

Written down before the numbers are seen:

- **bulk filler, R = 6 Å**: the dimer stretch within 1 cm⁻¹ of the full
  result, its weight on the two dimer atoms within 0.02 of the full 0.891,
  and the IR spectrum within 10% of the full one (L1 distance of the two,
  each broadened with a 3 cm⁻¹ Gaussian, over the full one's L1 norm);
- the rigid translations within 1 cm⁻¹ of zero at every R.

1 cm⁻¹ is a few times the finite-displacement noise of EDIFF = 1e-8
forces, and well inside what tells the dimer stretch apart from its
neighbours in the spectrum. The clamped filler is expected to be stiffer
and to miss the host's spectrum; it is reported, not judged.

The bulk force constants are `tests/data/CdTe_bulk_IR`, which is the
right supercell only if the v_Cd(0) cell was built from it, at the same
lattice parameter (13.087 Å). The bulk filler refuses a lattice that
differs by more than about 0.5%.

## If it fails

Read `dft_rows_against_bulk` and the sum-rule record in the hybrid's
metadata before changing anything:

- the outermost displaced atom's DFT row far from the bulk row means the
  two calculations do not describe the same crystal (settings, lattice);
- a large antisymmetric remainder means the vacancy changed a pair that
  reaches outside R, and R must grow.

## Cost

None in VASP. The extraction reads 378 vasprun.xml files once; the
convergence table takes about a minute on a laptop.
