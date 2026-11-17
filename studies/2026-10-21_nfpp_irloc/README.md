# NFPP IR local modes for Ti, Nb and Mo (run 2026-10-22 to 24: nothing usable; redone)

## Result

Submitted as job 58424556. It cost 13,703 core-h and gave nothing usable:

- **123 of the 126 displacement statics stopped at NELM = 200,
  unconverged.** Only Nb's disp-029, -038 and -042 converged. Slurm said
  COMPLETED, because VASP exits normally at NELM. They ran VASP's default
  algorithm at SIGMA 0.01, which does not converge these cells from
  scratch, and LWAVE was off, so none can be continued.
- **The three Born-charge donors stopped in 25 s**: `vasp_gam` refuses
  LEPSILON. They had also kept the +1 cell's NUPDOWN after adding an
  electron.
- **Redone** in `studies/2026-10-24_nfpp_irloc_rerun`, on the
  `feat/nfpp-spectra` branch, not on `main`: a reference run with
  ALGO = All, and each displacement from its wavefunctions. That gave the
  three dopants' local-mode frequencies. No donor has a gap at PBE+U, so
  there are no Born charges and no intensities.
- **Measured cost there**: 9.2 core-h for a displacement that starts from
  the reference (median of 104), 76 for one from scratch with ALGO = All
  (22), 4,213 for the 126 with failed attempts, against the 2,900–4,400
  estimated below. The donors' ground states alone cost 98–315 core-h
  each, against ~500 for a finished LEPSILON.

The rest of this file is as written before the run, with one correction
to the moments and electron counts under "What".

## What

The 42 displacement statics of each doped NFPP cell, plus one Born-charge
donor run per dopant: 129 runs, which give the three dopants' IR local
modes and the DFT reference the NEP backend's doped case is validated
against.

`prepare.py` makes the existing setups submittable; `job.sh` is a Slurm
array over them.

| dopant | defect | source relaxation (matched, see below) | dopant POTCAR |
|---|---|---|---|
| Ti | `Ti_Fe_C1_O2.04_+1` | `Ti/Ti/SnB/Defect_calcs_nupfm` | `Ti_sv 26Sep2005` |
| Nb | `Nb_Fe_C1_O2.05O2.18_+1` | `Nb/Nb/SnB/Defects/Defect_calcs_final` | `Nb_sv 25May2007` |
| Mo | `Mo_Fe_C1_O2.04_+1` | `Mo/Mo/SnB/Defect_calcs_final` | `Mo_sv 02Feb2006` |

All PBE+U, ENCUT 400, U(Fe) = 4.0, U(dopant) = 2.0, ISPIN = 2,
Gamma-only, with each +1 cell's own moment and electron count: NUPDOWN 91,
90, 89 and NELECT 1299, 1300, 1301 for Ti, Nb, Mo (this line used to say
NUPDOWN 90 and NELECT 1300 for all three). These are the production
relaxations' settings, as `spec ir setup` propagated them. The INCARs are copied
unchanged: they already carry LDAUPRINT = 0 and the propagated NELECT, so
there is nothing to rewrite and VASP's input stays byte-identical to what
the package wrote.

## Why these runs do not exist yet

`spec ir setup` wrote them on 2026-10-12 into
`michael_archive/pyrophosphate/spectra/irloc_*`. They have never run, and
could not have:

1. **The job was cancelled in the queue.** Job 57249975 (`.submitted` in
   every displacement directory) shows `State CANCELLED`, `Start None`,
   `Elapsed 00:00:00`, cancelled 2026-10-15T13:37. Nothing ran, which is
   why there is not a single `OUTCAR` or `vasprun.xml` in any of them.
2. **There is no POTCAR, and no way for the job to make one.** The
   directories hold `INCAR`, `KPOINTS`, `POSCAR` and `job` only. That
   `job` script's POTCAR branch looks for `potcar_cmd.sh` or
   `POTCAR_COMMANDS.sh` in the run directory, finds neither, and — having
   no `else` — falls through silently, so VASP would have died on a
   missing POTCAR even if the job had started.
3. **The Born-charge run is set up on the charged cell.**
   `born_charges/INCAR` is `LEPSILON` + `LPEAD` at `NELECT = 1300`, the
   +1 count. That is exactly the jellium problem `ir.py` and
   `from_doped.CHARGED_CELL_UNSUPPORTED` refuse: in a charged cell the
   dielectric response answers a field problem the compensating background
   makes ill-posed, and no post-hoc correction repairs it. Running it as
   prepared would produce Born charges that are not the physical ones, and
   the acoustic-sum-rule check would then complain about it after the fact.

`prepare.py` fixes 2 and 3 and leaves 1 to a resubmission.

## What `prepare.py` does

- **Copies the displacement inputs and the manifests into this folder's
  `runs/`.** `michael_archive` stays strictly read-only; every file this
  work produces lands here, which is where the rest of `studies/` puts
  its output too. The manifests travel too, and `partial_hessian.yaml` is
  the one that matters: without it `ir.is_partial_hessian_directory` does
  not recognise the copy as an IR calculation at all and `spec ir parse`
  refuses it. It names its displacement directories relatively, so it
  needs no rewriting.

  Re-running is safe against a live Slurm array: an input file that is
  already there is left alone, since VASP reads its INCAR and POSCAR from
  the directory it is running in and the content would be identical
  anyway.
- **Writes a Born-charge donor at the neutral electron count**, per
  `ir.py`'s own recipe for a charged cell: this cell's POSCAR, single
  point, no relaxation, NELECT at the neutral count — then
  `gamma_point_ir_spectrum(born_from=...)` takes the modes from the charged
  cell and Z\* from the donor, records both POSCAR hashes, and warns that
  it is an approximation. The neutral count comes from
  `vasp_electrons.neutral_nelect` against the source relaxation's own
  POTCAR, not from arithmetic on the charge.
- **Identifies each source relaxation by geometry *and* magnetic state.**
  `doped_provenance.yaml` records the tag *values* `spec ir setup`
  propagated but no source path, and each defect has 3–6 candidate
  relaxations (`Defect_calcs`, `_final`, `_fm`, `_nupfm`, `_nupup`,
  `_vasp544_backup`). So a candidate must match the undisplaced cell within
  0.01 Å **and** agree on NELECT, ENCUT, ISPIN and NUPDOWN.

  Geometry alone would have been wrong, and measurably so: Nb's
  `Defect_calcs_nupup` sits **0.0119 Å** from the IR cell — inside any
  tolerance loose enough to absorb a POSCAR round trip — but runs at
  NUPDOWN 94 against 90. It is a different magnetic state of the same
  defect, and the brief's own rule is one magnetic configuration per model,
  with a moment check on every frame. This is that rule applied where the
  input is chosen rather than after the labels are collected.

  Where several candidates still match on everything *and* have a
  byte-identical POTCAR they are one calculation under two names
  (`Defect_calcs_final` is a promoted copy of `_nupfm` for Nb and Mo); the
  tie is resolved by a fixed preference order and every alternative is
  recorded in `sources.yaml`. Differing POTCARs among matches is an error,
  not a choice.

Dry-run read-only on BlueBEAR on 2026-10-21: all three resolve uniquely, Ti
to `_nupfm` (it has no `_final`), Nb and Mo to `_final` with `_nupfm`
recorded alongside, and every `_nupup`/`_fm`/`_vasp544_backup` candidate
rejected with its reason.

Then run end to end into a scratch directory on BlueBEAR the same day:
129 runs in `dirs.txt`, three POTCARs built and checked, and the donor
INCARs differing from the originals by exactly one line. The displacement
NELECT differs per dopant (Ti 1299, Nb 1300, Mo 1301) because `Ti_sv`,
`Nb_sv` and `Mo_sv` have different valences from the `Fe` they replace; all
three donors come out one electron higher, i.e. charge +1, as the defect
names say.

One bug that pass caught, worth recording because it would have failed
silently at submission: writing the donor INCAR by parsing the original
through `pymatgen`'s `Incar` and emitting the dict back expands
`MAGMOM = 32*0.0 1*0.6 23*4.0 152*0.0` into a 208-element Python list and
writes `MAGMOM = [0.0, 0.0, ...]`. pymatgen reads that back without
complaint; **VASP does not parse brackets and commas**. `prepare.py` now
edits the single NELECT line textually instead, so everything `spec ir
setup` wrote stays byte-identical.

## The POTCAR, and the family it belongs to

`prepare.py` builds one POTCAR per dopant from
`/rds/homes/m/manchea/POT/PBE/potpaw_PBE.54`, the library the rest of
`studies/` uses, and then **checks it variant by variant against the
matched production relaxation's own POTCAR**. Building from the library is
the convention; checking against production is what makes the convention
safe here, because the two could agree on variant names and differ on
revision. The 129 runs share those three files, which `job.sh` copies in
and deletes when the run finishes. They stay on BlueBEAR —
`studies/.gitignore` ignores `*/runs/`.

The variant map is explicit (`Na→Na_pv`, `Ti→Ti_sv`, `Nb→Nb_sv`,
`Mo→Mo_sv`, `Fe→Fe`, `P→P`, `O→O`) rather than taken from POSCAR line 6 the
way the other job scripts here do it, and that is deliberate: line 6 holds
bare element names, the library is keyed by variant, so a bare lookup would
quietly take `Na` and `Nb` instead of `Na_pv` and `Nb_sv` — and the usual
TITEL check strips the `_pv`/`_sv` suffix before comparing, so it would not
notice. Expected TITELs include the dates, since a different revision of
the same variant is a different pseudopotential.

The map gets an independent check for free: `neutral_nelect` sums the
built POTCAR's ZVALs, and the charge it implies comes out at exactly +1 for
all three dopants. A wrong variant would have a different ZVAL and the
charge would not land on an integer, let alone the right one.

This matters more than usual here, because **the project holds two
incompatible POTCAR families**:

- the **defect family**, `Fe 06Sep2000`: the 1,336 relaxation trajectories,
  `opt_{bulk,Ti,Nb,Mo}`, and these runs;
- the **bulk/DFPT family**, `Fe_pv 02Aug2007`: `Dielectric/ionic` (the
  104-atom DFPT run) and `raman_bulk_eps0`.

`Fe_pv` carries the 3p semicore as valence and `Fe` does not, so forces and
energies are not comparable at the accuracy a potential needs — and
`mlip_training_data`'s own POTCAR check would refuse the mixture. The
bulk DFPT run is therefore a qualitative mode sanity check only, never a
label source. `job.sh`'s TITEL check is what stops the two families
meeting by accident.

## Pass criterion

Written before the runs:

- all 126 displacement statics and all 3 donors reach "General timing"
  (`job.sh` exits non-zero otherwise, and skips a finished run rather than
  overwriting it);
- each donor's Born charges satisfy the acoustic sum rule to the tolerance
  `ir.born_charge_sum` already applies — an integer-scale violation is the
  signal that LEPSILON ran on a charged cell, which is the thing the donor
  exists to avoid;
- `spec ir parse --dir ... --born-from ...` returns a partial-Hessian
  spectrum with three near-zero modes and no imaginary mode outside the
  warning `ir._warn_if_imaginary` already issues.

Reported, not judged: the local-mode frequencies and their localisation on
the dopant, per dopant; how far the donor's eps_inf sits from
`opt_{Ti,Nb,Mo}`'s LOPTICS value for the same cell (an independent check of
both, in the same POTCAR family).

## Run it

```bash
cd /rds/projects/s/scanlodo-nexgenna/doped-spectra
git checkout feat/nep-backend && git pull
cd studies/2026-10-21_nfpp_irloc
python prepare.py                       # writes runs/, dirs.txt, sources.yaml
sbatch --array=1-$(wc -l < dirs.txt) job.sh
```

Stay on this branch while the array is queued or running: `job.sh` and this
README are tracked here and nowhere else, so switching away deletes them
from the working tree. Slurm spools the batch script at submission, so a
running array survives it, but a resubmission needs the file back.

Then, per dopant -- `--dir` is the run directory itself, the one holding
`phonon_displacements/` and `partial_hessian.yaml`, not the
`phonon_displacements/` folder inside it:

```bash
spec ir parse --dir runs/Nb --born-from runs/Nb/born_from --output nb_ir.json
```

It warns that borrowed Born charges are an approximation. That is correct
for a +1 cell and is the donor doing its job, not a problem with the run.

`prepare.py` needs the `toolbox` env (pymatgen, and `doped_spectra` for
`neutral_nelect`). It is read-only against `michael_archive`.

## Cost

129 runs on 208-atom cells, Gamma-only, at ENCUT 400:

| | count | core-h |
|---|---|---|
| displacement statics | 126 | 2,900–4,400 |
| Born-charge donors (LEPSILON) | 3 | ~500, *an estimate* |

23–35 core-h per 208-atom static is `docs/techniques.md`'s cost plan. The
LEPSILON estimate scales that by the 6.3x a LEPSILON run cost over a static
on 64-atom CdTe (5.2 against 0.82 core-h, same page); it is an
extrapolation across both cell size and species, so treat it as an order of
magnitude. `job.sh` asks for 24 h on 56 cores per task, which is generous
for a single Gamma-only static of this size.

## What this unblocks

Nothing in the package: it is a DFT reference. It is what the doped case's
NEP validation is measured against, since `irloc_*` is the only NFPP
vibrational reference that can exist in the defect POTCAR family — there is
no finished NFPP IR or defect Raman anywhere else, and the bulk DFPT run is
in the other family.
