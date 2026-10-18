# Is 0.01 Å enough to difference eps? (prepared, not submitted)

## What

20 dielectric statics of the 64-atom CdTe cell of `tests/data/CdTe_bulk_IR`
(Γ-only, VASP 6.6.0, ISPIN = 2 with zero moments), with one Cd atom moved
±u along x:

| method | EDIFF | u (Å) | runs |
|---|---|---|---|
| LEPSILON | 1e-8 | 0.005, 0.01, 0.02, 0.04 | 8 |
| LEPSILON | 1e-6 | 0.005, 0.01, 0.02, 0.04 | 8 |
| LCALCEPS | 1e-8 | 0.01, 0.02 | 4 |

The INCARs are the package's own (`inputs.raman_dielectric_incar`, NCORE =
1, PREC = Accurate), so this measures what `spec ir setup --with-epsilon`
will write, with ENCUT = 450 eV set explicitly: the fixtures' value, read
from `tests/data/CdTe_bulk_IR`. The package's INCARs set no ENCUT, and
VASP would take the POTCARs' largest ENMAX, 274 eV.

## Why

`--with-epsilon` differences eps between ±u displacements of one atom
(`atomic_raman.py`). In a supercell that difference is small: eps is a
cell average, and one atom of 64 moves. 0.01 Å is Phonopy's default,
chosen for forces. Whether eps differences at that size stand far enough
above the SCF noise has to be measured on real output, and the default
displacement and EDIFF set from the measurement, not from habit.

The measurement is clean because of symmetry. In ideal zinc blende, moving
a Cd along x changes only eps_yz (= eps_zy) to first order. The other
eight components of (eps(+u) − eps(−u))/2u must vanish, and even orders
cancel in the difference, so what they hold is noise.

## Pass criterion (`analyse.py`)

- **Default displacement**: the smallest u whose d eps_yz/du_x is within 2%
  of the value at the next larger u (no noise or curvature bias), with a
  signal-to-noise of at least 30: ten times the level below which
  `atomic_raman.py` warns.
- **EDIFF**: 1e-6 if, at that u, it gives d eps_yz/du_x within 1% of
  1e-8's; otherwise 1e-8.
- **LCALCEPS**: reported against LEPSILON at the same u.

If no u passes, the `--with-epsilon` route cannot difference eps at these
sizes and must not be used as it stands. `analyse.py` exits 1.

## Cost

About 150–200 core-h, *an estimate*. A 64-atom CdTe LEPSILON at EDIFF =
1e-8 took 5.2 core-h at ISPIN = 1 (`tests/data/CdTe_bulk_IR/born_charges/OUTCAR`,
1,560 s on 12 cores). ISPIN = 2 is taken to double that, about 10 core-h,
for the 8 tight runs; the 8 at 1e-6 take fewer SCF steps, about 7 each; the
4 LCALCEPS runs, several SCF cycles in a field, about 5 each.

## Run it (on BlueBEAR)

```bash
# the inputs: runs/ and dirs.txt, regenerated exactly from tests/data
python generate.py
sbatch --array=1-$(wc -l < dirs.txt) job.sh
# afterwards
python analyse.py
```

`job.sh` runs VASP 6.6.0 from the project's container
(`fornax_oneapi_6.6.0.sif`; `CONTAINER_PATH` overrides it). It refuses to run
outside a `studies/` directory and refuses an INCAR without ISPIN = 2.
It builds the POTCAR on BlueBEAR, where it stays, from
`/rds/homes/m/manchea/POT/PBE/potpaw_PBE.54`. `POTCAR_SOURCE` overrides
that, as a library or one file; pass it with
`sbatch --export=ALL,POTCAR_SOURCE=...`, as sbatch may not pass on the login
shell's variables. Any POTCAR but the fixtures' (PAW_PBE Cd 06Sep2000, Te
08Apr2002) is refused. `runs/` and `dirs.txt` are not in git: `generate.py`
writes them.

## Afterwards

Set the `--with-epsilon` default distance and EDIFF from the verdict
(`ir.generate_ir_calculation`, `docs/techniques.md`), and keep the twenty
eps tensors as a small fixture under `tests/data/` with their provenance.

## Result (run 2026-10-18 on BlueBEAR, jobs 57850494 and resubmission)

`analyse.py`: LEPSILON at EDIFF = 1e-8 gives dε_yz/du_x = 0.04123 Å⁻¹ at
every u, with signal-to-noise 550 at 0.005 Å, 2,420 at 0.01 Å, 1,130 at
0.02 Å and 4,330 at 0.04 Å. EDIFF = 1e-6 agrees to 1% at 0.005 Å
(signal-to-noise 84). LCALCEPS is 7% lower and noisy: signal-to-noise 1.1
at 0.01 Å and 3.4 at 0.02 Å. The first LEPSILON submission failed:
`vasp_gam` refuses LEPSILON (`docs/pitfalls.md`). The LCALCEPS runs used
`vasp_gam`, the LEPSILON reruns `vasp_std`.

The package default stays 0.01 Å at EDIFF = 1e-8. The eps tensors are not
yet kept as a fixture.
