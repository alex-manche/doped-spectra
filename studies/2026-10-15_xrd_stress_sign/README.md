# Which way does VASP print stress, and what is v_Cd(0)'s elastic dipole? (run 2026-10-17)

## What

Stage 1, required (6 runs):

- `runs/sign_a0.99`, `sign_a1.00`, `sign_a1.01`: primitive CdTe at 0.99, 1.00
  and 1.01 times the fixtures' lattice parameter (6.5434 Å), statics on a
  Γ-centred 8×8×8 mesh.
- `runs/elastic`: primitive CdTe, IBRION = 6, ISIF = 3 (NFREE = 2, POTIM =
  0.015), the same mesh: the elastic constants.
- `runs/vCd0_gamma`, `runs/bulk_gamma`: the relaxed v_Cd(0) cell
  (`tests/data/CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR`, the atomic-Raman runs'
  cell) and the 64-atom bulk at the same 13.087 Å, statics at Γ only, as
  the relaxation was run.

Stage 2, optional (2 runs): `runs/vCd0_k222`, `runs/bulk_k222`, the same pair
on a Γ-centred 2×2×2 mesh.

All at ISPIN = 2 with zero moments and ENCUT = 450 eV, the fixtures' value;
the package's static INCAR otherwise.

## Why

`spec xrd sample` turns a fixed-cell relaxation's residual stress into an
elastic dipole, P = −V (σ_defect − σ_bulk), and the lattice shift follows.
Which way VASP prints stress decides the sign of everything, and the brief
asks for it measured, not read. None of the outputs here can measure it:
every ISPIN = 1 run of this VASP 6.6.0 build prints a wrong stress (2,144 kB
on 64-atom CdTe, `docs/pitfalls.md`), and the one ISPIN = 2 output, NFPP,
has no strain to compare. Until this runs, `xrd.VASP_STRESS_SIGN` stays
`None` and `spec xrd sample` needs `--vasp-stress-sign`.

The measurement needs no reading: pressure rises on compression (a positive
bulk modulus), so the cell at 0.99 a0 must print the larger mean if VASP
prints pressure. The energies check it independently.

## Pass criterion (`analyse.py`)

Written before any number:

- **the sign**: the compressed cell's printed mean stress against the
  expanded one's decides it (`xrd.measure_stress_sign`); −dE/dV at a0, from a
  quadratic through the three energies, must have the sign that convention
  gives the printed pressure, and be within 20% (or 2 kB) of it;
- **the elastic constants**: (C11 + 2 C12)/3 from "TOTAL ELASTIC MODULI"
  within 10% of the bulk modulus from E(V);
- **v_Cd(0)**: the dipole, its relaxation volume and δa/a at 10¹⁷ cm⁻³ are
  reported, not judged; with stage 2, how far Γ-only is from 2×2×2.

Then: set `xrd.VASP_STRESS_SIGN` to the measured sign, add a test that reads
these OUTCARs, and quote the elastic constants and the dipole in
`docs/techniques.md`.

`analyse.py` was dry-run on synthetic OUTCARs with a known E(V) and a known
convention: it recovered the sign and the bulk modulus.

## Run it (on BlueBEAR)

```bash
python generate.py                       # done; writes runs/ and dirs.txt
sbatch --array=1-6 job.sh                # stage 1; --array=7-8 for stage 2
python analyse.py                        # exits 1 on a fail
```

`job.sh` runs VASP 6.6.0 from the project's container
(`fornax_oneapi_6.6.0.sif`; `CONTAINER_PATH` overrides it). It refuses to run
outside `studies/` and refuses an INCAR that is not ISPIN = 2.
It builds the POTCAR on BlueBEAR, where it stays, from
`/rds/homes/m/manchea/POT/PBE/potpaw_PBE.54`. `POTCAR_SOURCE` overrides
that, as a library or one file; pass it with
`sbatch --export=ALL,POTCAR_SOURCE=...`, as sbatch may not pass on the login
shell's variables. Any POTCAR but the fixtures' (PAW_PBE Cd 06Sep2000, Te
08Apr2002) is refused.

## Cost

| stage | runs | core-h |
|---|---|---|
| 1: three 2-atom statics, one 2-atom IBRION = 6, two 63/64-atom Γ statics | 6 | 2–4 |
| 2: the 63/64-atom pair on 2×2×2 | 2 | 13–26 |

*Estimates.* The 63/64-atom statics as `docs/techniques.md` costs them,
0.82–1.64 core-h each at Γ (0.82 measured at ISPIN = 1, ISPIN = 2 taken to
double it); 2×2×2 taken as eight times that. The 2-atom runs are minutes
each; IBRION = 6 on 2 atoms is about 25 such calculations. Stage 1 is a
tenth of one 208-atom NFPP static.

## Result (stage 1, run 2026-10-17 on BlueBEAR)

VASP 6.6.0 at ISPIN = 2 prints pressure: the cell at 0.99 a0 prints the
larger mean. At a0 the print, +13.27 kB, agrees with −dE/dV from the three
energies, +14.58 kB, inside the pass criterion. So `xrd.VASP_STRESS_SIGN` is
−1, and `tests/test_xrd.py` reads the 0.99 and 1.01 a0 OUTCARs and the
IBRION = 6 one, kept as fixtures (`tests/data/README.md`).

- C11, C12, C44 = 52.5, 35.8, 19.2 GPa: (C11 + 2 C12)/3 = 41.4 GPa against
  41.8 from E(V), inside 10%.
- v_Cd(0) at Γ: Tr P = −14.79 eV, relaxation volume −19.11 Å³, δa/a =
  −6.4 × 10⁻⁷ at 10¹⁷ cm⁻³. Its OUTCARs are not fixtures.

Stage 2 (the 2×2×2 pair) is not run. `docs/techniques.md` ("XRD: the
average crystal, not the supercell") has what it means.
