# Is 0.01 Å enough to difference eps? (run 2026-10-18)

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

At that reading the package default stayed 0.01 Å at EDIFF = 1e-8 and the
eps tensors were not kept as a fixture. Both changed on 2026-11-15: see the
next section.

## Reading the runs again (2026-11-15): the default becomes EDIFF = 1e-6

The twenty `vasprun.xml` were read again, with the OUTCARs' forces and
timings, to decide the `--with-epsilon` default. Signal dε_yz/du_x (Å⁻¹),
noise (rms of the seven forbidden components, Å⁻¹), and their ratio:

| method | EDIFF | u (Å) | signal | noise | signal-to-noise |
|---|---|---|---|---|---|
| LEPSILON | 1e-8 | 0.005 | 0.041227 | 7.5e-5 | 550 |
| LEPSILON | 1e-8 | 0.01 | 0.041230 | 1.7e-5 | 2,420 |
| LEPSILON | 1e-8 | 0.02 | 0.041216 | 3.7e-5 | 1,130 |
| LEPSILON | 1e-8 | 0.04 | 0.041161 | 9.5e-6 | 4,330 |
| LEPSILON | 1e-6 | 0.005 | 0.041231 | 4.9e-4 | 84 |
| LEPSILON | 1e-6 | 0.01 | 0.041231 | 6.1e-4 | 68 |
| LEPSILON | 1e-6 | 0.02 | 0.041219 | 8.4e-4 | 49 |
| LEPSILON | 1e-6 | 0.04 | 0.041164 | 2.6e-4 | 157 |
| LCALCEPS | 1e-8 | 0.01 | 0.038376 | 0.034 | 1.1 |
| LCALCEPS | 1e-8 | 0.02 | 0.038308 | 0.012 | 3.4 |

Against the criterion above, at 0.01 Å: EDIFF = 1e-6 gives the signal of
1e-8 to five figures (within 1%: pass) at a signal-to-noise of 68 (at
least 30: pass). It is 68 and not 2,420: the looser SCF leaves the value
alone and raises the noise on each component from 2e-5 to 6e-4 Å⁻¹.

- Forces, which the same statics give for the force constants: the
  largest difference between EDIFF 1e-6 and 1e-8 is 2e-6 eV/Å at 0.005 to
  0.02 Å (the OUTCAR prints 1e-6) and 6e-6 at 0.04 Å. The moved Cd's
  force-constant column differs by at most 1.5e-4 eV/Å² at 0.01 Å, 3e-5
  of its 4.608 eV/Å² self term (3.0e-4 at 0.005 Å).
- Cost, eight runs each on 24 ranks: 104.0 core-h at EDIFF 1e-6 against
  180.5 at 1e-8 (0.58), from 81 to 90 SCF steps against 103 to 110.

So `spec ir setup --with-epsilon` now writes EDIFF = 1e-6 on the
displacement statics (`ir.WITH_EPSILON_EDIFF`; `--incar EDIFF=1e-8` puts
the tighter value back, and the manifest records which), at the same
0.01 Å, and warns for LCALCEPS below 0.02 Å
(`ir.LCALCEPS_MIN_DISTANCE_ANG`). The tensors are kept as
`tests/data/CdTe_eps_displacement_noise.json`, with the SHA-256 of each
`vasprun.xml`, and `tests/test_atomic_raman.py` recomputes the table.
Not measured: a magnetic or +U cell, LCALCEPS above 0.02 Å, and LCALCEPS
on `vasp_std`.
