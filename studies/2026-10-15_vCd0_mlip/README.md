# Does a fine-tuned potential reproduce v_Cd(0)'s modes? (prepared, not submitted)

## What

- `runs/rattled`: 50 statics of the relaxed neutral Cd vacancy in 63-atom
  CdTe, every atom moved uniformly within 0.04 Å (Zhou et al.,
  arXiv:2509.00498). Plain force statics, Γ-only, the package's own INCAR,
  at ISPIN = 2 with zero moments and ENCUT = 450 eV, the CdTe fixtures'
  value. 40 train the potential and 10 are held out.
- `finetune.sh`: MACE-MPA-0 (MIT weights) fine-tuned on the 40, on one
  GPU, with the command `spec ir mlip-data` prints.
- `check.py`: the validation gate and the modes, against DFT the
  potential has not seen.

The cell is the atomic-Raman folder's (`generate.py` reads it from there
and refuses another): the same atoms, in the same order, as the runs it
is validated against.

## Why

`--fill mlip` has only been tested on exact harmonic calculators: there is
no MACE and no GPU where it was written. This is its first test with a
real potential, on the defect whose answer is known: the Te–Te dimer
stretch at 153.6 cm⁻¹, 89% of its weight on the two dimer atoms
(`docs/design.md`).

It is also where a potential pays. Below R = 5.1 Å the bulk filler
refuses this cell, as it should: the relaxation moved two second-shell Cd
0.51 and 0.57 Å. A potential has no such limit.

## What it uses that is not here

- **The validation runs**: the displacement statics of
  `../2026-10-15_vCd0_atomic_raman` (LEPSILON, otherwise the same INCAR,
  ISPIN = 2, ENCUT = 450 eV). Lines 3–26 of its `dirs.txt` reach R = 3 Å,
  lines 1–98 reach 5.1 Å. They are not in the training data: only the
  rattled statics are, and `check.py` checks that by hash.
- **The reference**: `reference_full_fd.json` of the hybrid-Hessian
  fixture, which `scripts/vCd0_hybrid_hessian/extract_fixture.py` writes
  from the full 378-static run on BlueBEAR,
  `/rds/projects/s/scanlodo-nexgenna/cdte_ir/pbe/v_Cd_0/_IR`.
- **The relaxation**, optionally: v_Cd(0)'s own relaxation vasprun.xml can
  go in with `--relaxation`. If it is an ISPIN = 1 run of VASP 6.6.0, or
  at another ENCUT, `spec ir mlip-data` refuses it, as it should.

## Run it

```bash
python generate.py                     # done; rerun on BlueBEAR after the atomic-Raman generate.py
sbatch --array=1-50 job.sh
spec ir mlip-data --output data --rattled runs/rattled/rattle-*/vasprun.xml --hold-out 0.2

# once, on a login node: compute nodes may have no internet
python -c "from mace.calculators.foundations_models import download_mace_mp_checkpoint as d; print(d('medium-mpa-0'))"
sbatch finetune.sh                     # MACE_ENV and FOUNDATION_MODEL set; writes vCd0_0.model

# the full run's reference, once (doped needed; tests/data/CdTe_vCd0_IR_near is in git since 2026-10-18)
python ../../scripts/vCd0_hybrid_hessian/extract_fixture.py --fd-dir /rds/projects/s/scanlodo-nexgenna/cdte_ir/pbe/v_Cd_0/_IR

# on a GPU node: a model trained on a GPU loads only there
srun --qos=bbgpu --gres=gpu:a100_80:1 --ntasks=1 --cpus-per-task=8 --time=01:00:00 \
    python check.py --model vCd0_0.model --fixture ../../tests/data/CdTe_vCd0_IR_near --also mace-mpa-0 --device cuda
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
**Three runs diverged** in the first submission (2026-10-17, job 57850663):
`rattle-016`, `rattle-041` and `rattle-046` failed after about 30 min with
"BRMIX: very serious problems" and then "Call to ZHEGV failed". They are
rerun with `ALGO = All` added to their INCAR, which changes the SCF
minimiser and not the converged state. ALGO is not among the settings
`spec ir mlip-data` compares, so the 50 runs stay one training set.

`finetune.sh` refuses outside `studies/` too. Its header asks for one
of BlueBEAR's A100-80GB GPUs (`--qos=bbgpu`, `--gres=gpu:a100_80:1`); set
`--account` to a project with GPU access. It copies the training manifest next to the model
as `vCd0_0.model.training.yaml`, which carries the charge state and the
hashes of the training runs.

## Pass criterion (`check.py`)

Written before any number:

- the fine-tuned model passes the gate at its defaults, against the
  displacement runs within the largest finished R of 5.1, 5.5 and 6 Å, with
  the 10 held-out statics (force RMSE ≤ 20 meV/Å; partial-Hessian
  frequencies within 2 cm⁻¹ on average and 5 cm⁻¹ at worst; mode overlaps
  median ≥ 0.95, lowest ≥ 0.8; no validation run in its training set; the
  same settings as its training data);
- with `--fill mlip`, at R = 3 Å and at that largest R: the dimer stretch
  within 1 cm⁻¹ of the full result, its weight on the two dimer atoms
  within 0.02 of the full result's, and the three rigid translations
  within 1 cm⁻¹ of zero.

Reported, not judged: MACE-MPA-0 without fine-tuning, through the same
checks; `--fill bulk` where it accepts the cell; how far the potential's
own minimum is from the DFT geometry (the relaxation diagnostic).

**Why R = 3 Å.** At 6 Å the DFT rows decide the dimer stretch nearly
alone. `check.py` was dry-run end to end on harmonic forces of this cell:
a potential 10% too stiff moved the dimer stretch by 0.04 cm⁻¹ at 6 Å, and
by 0.85 cm⁻¹, with its weight 0.066 lower, at 3 Å. It failed the gate and
the weight at 3 Å; the exact potential passed every check.

## Cost

| step | count | cost |
|---|---|---|
| rattled statics | 50 | 41–82 core-h |
| fine-tuning | 1 | under 1 GPU-h, *an estimate* |
| `check.py` | 2 models | minutes on a GPU, *an estimate* |

- 0.82–1.64 core-h per 63-atom static, as `docs/techniques.md` costs it:
  0.82 measured on a 64-atom CdTe static at ENCUT = 450 eV
  (`tests/data/CdTe_bulk_ICORELEVEL1_OUTCAR`, 123 s on 24 cores, ISPIN = 1),
  and ISPIN = 2 *estimated* to double it.
- Turiansky et al. (arXiv:2508.09113) fine-tuned MACE in under an hour on
  one NVIDIA A100, on relaxation datasets of 10–60 configurations (cells
  of 96–240 atoms in their benchmarks), plus 10–30 more. Forty frames of
  63 atoms is less. `finetune.sh` asks for 4 h, for margin.
- Per model, `check.py` makes 355 force calls at R = 3 Å (1 + 6 per atom
  outside R), 211 at 6 Å, 13 for each guard, 168 for the gate's partial
  Hessian and 10 for its held-out frames, and a relaxation: under a
  thousand calls on 63 atoms.
- The validation runs and the reference cost nothing more here: they are
  the atomic-Raman folder's runs and an existing run.

## If it fails

- **The gate fails on the force RMSE**: read `finetune.log` for the
  training curve. More data comes cheapest from the relaxation, as
  Turiansky et al. trained on relaxations alone.
- **The gate passes, the dimer at 3 Å misses**: the potential gets the
  displaced atoms right and the far field wrong. Compare with MACE-MPA-0
  and with `--fill bulk` at 5.1 Å, and read the residual forces and
  `force_constant_asymmetry` in `check.json`.
- **Large residual forces at the DFT geometry**: the potential's minimum
  is elsewhere. The relaxation diagnostic says how far.

## Result (run 2026-10-18 on BlueBEAR)

Fine-tuning on one A100: force RMSE 0.6 meV/Å on the training set, 0.7 on
validation and on the 10 held-out statics. `check.py` (`check.json`, at
R = 5.1 Å, the largest stage run): **FAIL**.

- The fine-tuned model passes the gate. MACE-MPA-0 fails it (frequency
  mean and largest error, lowest overlap, force RMSE).
- Dimer stretch: 153.56 cm⁻¹ at 3 Å and 153.57 at 5.1 Å, against the full
  153.58. Translations at zero.
- Dimer weight: 0.771 at 3 Å and 0.864 at 5.1 Å, against the full 0.891;
  the tolerance was 0.02. MACE-MPA-0 gives 0.630 and 0.859, the bulk
  filler 0.895 at 5.1 Å.

`docs/techniques.md` ("Fine-tuned on v_Cd(0)") has what it means. Three
rattled statics diverged first and were rerun with ALGO = All (above).
MACE-MPA-0 was downloaded into the project space, not `~/.cache`: the
home quota on BlueBEAR is too small for it next to pip's cache.
