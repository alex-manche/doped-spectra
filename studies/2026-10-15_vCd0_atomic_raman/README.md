# Do atomic Raman tensors reproduce v_Cd(0)'s per-mode Raman? (prepared, not submitted)

## What

- `runs/vCd0_eps`: `spec ir setup --displace-within 6 --with-epsilon` on the
  relaxed neutral Cd vacancy in 63-atom CdTe: the 28 atoms within 6 Å of
  the vacancy, each ±0.01 Å along x, y and z, as LEPSILON statics. 168 runs.
- `runs/bulk_eps`: `spec ir setup --with-epsilon` on the 64-atom bulk cell of
  `tests/data/CdTe_bulk_IR`: Phonopy's symmetry-reduced displacements, 2
  LEPSILON runs. The bulk Raman tensors of the atoms outside R, Γ-only like
  the defect cell, in the same cell.

All at ISPIN = 2 with zero moments, VASP 6.6.0, the package's own INCARs
with ENCUT = 450 eV set explicitly: the value of the CdTe fixtures and of
the full IR run, read from `tests/data/CdTe_bulk_IR`. The package's INCARs
set no ENCUT, and VASP would take the POTCARs' largest ENMAX, 274 eV.
`--check-against` refuses a full run whose INCAR has another.

The v_Cd(0) cell is the one in `tests/data/CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR`:
PBE-relaxed, 13.0868 Å cube, Te–Te dimer 2.829 Å (atoms 37 and 55).
**Check first** that it is the full IR run's cell, atom for atom:

```bash
python generate.py --check-against /rds/projects/s/scanlodo-nexgenna/cdte_ir/pbe/v_Cd_0/_IR/phonopy_disp.yaml
```

It refuses a cell with another atom order or positions more than 10⁻³ Å
apart; then pass that run's own POSCAR with `--structure`. (The walkthrough
names the dimer atoms 37 and 44, the presentation 55 and 37: this check is
what settles which cell the full run used.)

## Why

The project's 9 dimer-selected v_Cd(0) Raman lines took 18 LEPSILON runs,
each cell displaced along one mode. `atomic_raman.py` gets the Raman
tensor of every mode from the ±u statics of the atoms near the defect
instead, with bulk tensors for the rest. This checks that route on the
real defect, with the same modes, those of the full 378-static run
(`--modes-from`), so only the tensors differ.

## Why R = 6 Å, in stages

Two second-shell Cd moved 0.51 and 0.57 Å from their bulk sites in the
relaxation, out to 5.00 and 5.08 Å. Inside 5.1 Å the bulk tensors refuse
the cell, as they should. On a bond-polarisability model of this exact
geometry the route converged slowly past that:

| R (Å) | atoms | runs | model: sum rule | worst line (>1% of the strongest) | median line |
|---|---|---|---|---|---|
| 5.1 | 16 | 96 | 17.4% | 30% | 1.7% |
| 5.5 | 26 | 156 | 14.8% | 26% | 1.1% |
| 6.0 | 28 | 168 | 8.4% | 13% | 0.6% |

The strong lines, the dimer's above all, were right from 5.1 Å; the weak
ones and the sum rule lagged. `dirs.txt` lists the 2 bulk runs, then the
defect's nearest first, so the job can stop at a stage: lines 1–98 reach
5.1 Å, 1–158 reach 5.5 Å, 1–170 reach 6.0 Å.

## Pass criterion (`compare.py`)

At the largest finished R of 5.1, 5.5 and 6.0 Å (6.0 once every run is in):

- the dimer line's intensity over the strongest of the other eight within
  10% of the per-mode reference's: 2334 / 242.8 = 9.6
  (`examples/CdTe/cdte_figures/vCd0_raman.npz`);
- the three strongest of the nine lines in the same order.

Also printed: each line against the reference, the sum rule at every
finished R, and the projection's captured weight for each of the nine (the
dimer's should be near zero). The script was run end to end on this
geometry with model data, against a reference made from the model.

## Cost

*Estimates*, from the 5.2 core-h a 64-atom CdTe LEPSILON took at ISPIN = 1
(`tests/data/CdTe_bulk_IR/born_charges/OUTCAR`), taken to double at ISPIN = 2:

| stage | runs | core-h |
|---|---|---|
| bulk + R ≤ 5.1 Å | 98 | 510–1,020 |
| to 5.5 Å | +60 | +310–620 |
| to 6.0 Å | +12 | +60–125 |
| all | 170 | 880–1,770 |

## Run it (on BlueBEAR)

```bash
python generate.py --check-against /rds/projects/s/scanlodo-nexgenna/cdte_ir/pbe/v_Cd_0/_IR/phonopy_disp.yaml   # writes runs/ and dirs.txt
sbatch --array=1-98 job.sh            # stage 1; then --array=99-158, then 159-170
python compare.py --full-fd /rds/projects/s/scanlodo-nexgenna/cdte_ir/pbe/v_Cd_0/_IR
```

`job.sh` is `../2026-10-15_eps_displacement_noise/job.sh` (copied here):
it refuses to run outside `studies/` and refuses an INCAR without
ISPIN = 2. It builds the POTCAR on BlueBEAR, where it stays, from
`/rds/homes/m/manchea/POT/PBE/potpaw_PBE.54`. `POTCAR_SOURCE` overrides
that, as a library or one file; pass it with
`sbatch --export=ALL,POTCAR_SOURCE=...`, as sbatch may not pass on the login
shell's variables. Any POTCAR but the fixtures' (PAW_PBE Cd 06Sep2000, Te
08Apr2002) is refused. Nothing
is written into the full run's directory: `compare.py` reads it through
symlinks. `runs/` and `dirs.txt` are not in git: `generate.py` writes
them. The `born_charges/` directories `generate.py` also writes are not in
`dirs.txt`: Raman does not need them.

## Result (run 2026-10-18 on BlueBEAR)

`compare.py` at R = 5.1 Å: **FAIL**. The dimer over the strongest other
line is 6.11, against the reference's 9.61; the top three lines are in
the same order. The dimer line is 0.805 of its per-mode intensity, and
the sum rule misses by 50.3%. Line by line, and what it means, is in
`docs/techniques.md` ("On real v_Cd(0) output"). R = 3 Å is refused, as
expected.

Stages 2 and 3 (lines 99–170), run after: R = 5.5 Å fails (dimer over the
strongest other line 10.86, top three in another order; sum rule 86%).
**R = 6 Å passes**: 10.03 against 9.61, top three the same, the dimer at
0.955 of its per-mode intensity. The sum rule still misses by 47%, and
the weak lines are off by factors.

The first submission (job 57850579) failed in 20 s: `vasp_gam` refuses
LEPSILON. The rerun used `vasp_std`.

`sum_rule.py` (run 2026-10-18) found why the sum rule fails. The bulk
tensors are right: 0.85% over their own cell, and their norm (0.101 Å⁻¹)
matches the noise study's independent measurement. But every DFT atom's
tensor differs from its site's bulk tensor by 1.4–2.6 times the bulk's,
out to 5.66 Å, without decaying. In this 63-atom cell no atom is
bulk-like, so the bulk tensors outside R are wrong at any R
(`docs/techniques.md`).
