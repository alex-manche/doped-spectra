# Cookbook: every workflow, stage by stage

One page per question "which commands, in which order, with which flags".
The *why* lives in [`techniques.md`](techniques.md); the pitfalls in
[`pitfalls.md`](pitfalls.md). Every `spec` line on this page is parsed by
`tests/test_cookbook.py` against the real argument parser, so a renamed or
removed flag fails the test suite rather than this page.

Conventions on this page:

- Stages are separate: **setup** writes inputs, **you run the engine**
  (VASP, FEFF, GPAW -- never this package), **parse** reads its outputs into
  a Spectrum JSON, **plot** draws it. `--dry-run` on any setup prints the
  file tree instead of writing it.
- Values marked `# material-specific` (k-meshes, ENCUT, radii, linewidths,
  model names, concentrations) are examples for CdTe-like cells. None is a
  converged or recommended value for your system; converge them.
- `spec info` first: it says which Python extras are present and, for IR and
  Raman, which route can run here and what evidence exists for it.

Dependencies: core install for everything; `phonons` (phonopy) for IR and
Raman; `photoemission` (Galore) for photoemission; `mlip` (mace-torch) or
`nep` (calorine) only for the model routes. The engines are external.
MACE models are evaluated by TurboMACE (installed separately, from
`SMTG-Bham/TurboMACE`). mace-torch exports each model once to a cached
`.tmace` (`$TURBOMACE_CACHE`, default `~/.cache/turbomace`). `MACE_BACKEND=torch`
evaluates with mace-torch instead. Without TurboMACE, a MACE route stops and
names that switch. The record's `engine` says which one ran.

## IR

Conventional (finite displacements of every atom + one LEPSILON run):

```bash
spec ir setup --structure CONTCAR --output-dir ir --kpoints "2 2 2" --encut 450   # material-specific
# run VASP in ir/phonon_displacements/disp-*/ and ir/born_charges/
spec ir parse --dir ir --output ir/ir_spectrum.json
spec ir plot --input ir/ir_spectrum.json --output ir.png
```

A finished VASP IBRION=5-8 run with LEPSILON parses directly:
`spec ir parse --dir dfpt_run`.

Local modes only (partial Hessian: the atoms within R displaced, the rest
clamped), then completed with bulk force constants or a potential (hybrid
Hessian):

```bash
spec ir setup --structure CONTCAR --output-dir vcd/ir --displace-within 4.0 --defect-frac-coords 0.5 0.5 0.5   # R material-specific
# run VASP
spec ir parse --dir vcd/ir                                              # clamped partial Hessian
spec ir parse --dir vcd/ir --fill bulk --bulk-fc bulk/ir                # bulk filler
spec ir parse --dir vcd/ir --fill bulk --bulk-fc bulk_prim/ir --cutoff 6.0   # smaller bulk cell: cutoff required
spec ir parse --dir vcd/ir --fill mlip --model mace-mpa-0               # MLIP filler, model material-specific
```

Whole-cell model modes (every atom from a force model; Born charges still
DFT). `--backend nep` takes any model `--model` takes:

```bash
spec ir parse --dir vcd/ir --backend nep --model nep.txt
spec ir parse --dir vcd/ir --backend nep --model mace-mpa-0 --mlip-validation vcd/ir/mlip_validation.json
```

Validating a model on DFT it was not trained on (the only way to a
`validated: true` spectrum, and only for the same weights, by hash):

```bash
spec ir setup --structure CONTCAR --output-dir vcd/ir --displace-within 4.0 --defect-frac-coords 0.5 0.5 0.5 --rattled 40
# run VASP
spec ir mlip-data --output train --ir-dir vcd/ir --hold-out 0.1
# train outside this package (the manifest prints the MACE command)
spec ir mlip-validate --dir vcd_check/ir --model vcd.model --held-out train/test.xyz
```

Charged IR with a neutral Born-charge donor: the modes from the charged
cell, Z* and eps_inf from the same cell at the neutral electron count.
The donor is checked (same atoms, order, lattice; geometry differences
warned; a donor known to be charged refused), and its electron count and
the neutral-response approximation are recorded:

```bash
spec ir setup --from-json vcd.json --defect-entry v_Cd_-2 --output-dir vcd-2/ir --allow-charged
spec ir setup --from-json vcd.json --defect-entry v_Cd_-2 --output-dir vcd-2/donor --allow-charged --born-incar NELECT=576   # neutral count, material-specific
# run VASP (only the donor's born_charges/ is needed)
spec ir parse --dir vcd-2/ir --born-from vcd-2/donor
```

`--allow-charged` is an acknowledgement, not a correction: forces of a
charged periodic cell carry the compensating background, and the donor's
neutral response is an approximation, not the charged defect's own.

## Raman

Conventional (two eps runs per selected mode). The modes come from any IR
route above; `raman setup` takes the same `--fill`/`--backend`/`--model`
flags, and checks that `--structure` is the cell of `--ir-dir` (atoms,
order, lattice, positions):

```bash
spec raman setup --structure CONTCAR --ir-dir ir --output-dir raman --freq-min 100 --freq-max 200   # window material-specific
spec raman setup --structure CONTCAR --ir-dir vcd/ir --fill bulk --bulk-fc bulk/ir --output-dir raman --defect-frac-coords 0.5 0.5 0.5 --min-weight 0.3
spec raman setup --structure CONTCAR --ir-dir vcd/ir --backend nep --model nep.txt --output-dir raman
# run VASP in raman/mode-*/disp-*/
spec raman parse --dir raman --structure CONTCAR
spec raman plot --input raman/raman_spectrum.json --output raman.png
```

Every mode from atomic Raman tensors (the IR displacement runs computed eps
too). The outer atoms of a hybrid Hessian move, and their d(eps)/du is not
in the runs: they come from the bulk's tensors, or the parse refuses:

```bash
spec ir setup --structure CONTCAR --output-dir vcd/ir --displace-within 4.0 --defect-frac-coords 0.5 0.5 0.5 --with-epsilon
spec ir setup --structure bulk/CONTCAR --output-dir bulk/ir --with-epsilon
# run VASP
spec raman parse --ir-dir vcd/ir --fill bulk --bulk-fc bulk/ir --bulk-tensors bulk/ir
spec raman parse --ir-dir vcd/ir --projection --bulk-tensors bulk/ir --projection-threshold 0.8
```

A force-only IR calculation (no `--with-epsilon`) is refused for Raman: it
has no response data. The projection lists the modes it cannot describe and
leaves them out.

Tensor-model Raman: eps at +/-Q from a rank-2 TNEP model. Mode source and
response source are separate choices -- DFT modes (default), whole-cell
model modes (`--model`), or a hybrid (`--fill`). A force model or a rank-1
dipole model is refused as `--tensor-model`:

```bash
spec raman parse --backend nep --ir-dir vcd/ir --tensor-model chi.txt --freq-min 100
spec raman parse --backend nep --ir-dir vcd/ir --tensor-model chi.txt --model nep.txt
spec raman parse --backend nep --ir-dir vcd/ir --tensor-model chi.txt --fill bulk --bulk-fc bulk/ir
```

No route gives an absolute Raman cross-section (no laser frequency, no
resonance): activities only.

## NMR, and the partial Mössbauer observable

```bash
spec nmr setup --structure CONTCAR --output-dir nmr --calc-type shielding
spec nmr setup --structure CONTCAR --output-dir nmr_efg --calc-type efg --quad-efg 160 -0.69 82   # Q per species (mb), material-specific
# run VASP
spec nmr parse --dir nmr --reference bulk/nmr --output nmr.json --rows-output nmr_rows.json
spec nmr plot --input nmr.json --output nmr.png
```

With an EFG run on Fe, the rows carry the ⁵⁷Fe quadrupole splitting |ΔE_Q|:
one Mössbauer observable, not a Mössbauer spectrum (no isomer shift, no
magnetic hyperfine field). Paramagnetic shifts: `spec nmr parse
--paramagnetic` ([`paramagnetic.md`](paramagnetic.md)).

## XPS

Core-level **shifts**. `ICORELEVEL=1` eigenvalues are initial-state; they are
not absolute ΔSCF binding energies:

```bash
spec xps setup --structure CONTCAR --output-dir xps --method initial_state
# run VASP
spec xps parse --dir xps --reference bulk/xps --levels 3d --output xps.json
spec xps plot --input xps.json --output xps.png
```

A charged cell needs an alignment (`--alignment-from-entry`, from doped's
correction metadata). Potential alignment is not the full FNV/eFNV
formation-energy correction, and a spectral shift does not correct the
charged cell's forces.

## XAS, XANES, EXAFS

```bash
spec xas setup --backend vasp --structure CONTCAR --absorber-species Te --edge K --output-dir xas
spec xanes setup --backend feff --structure CONTCAR --absorber-species Te --edge K --output-dir xanes --cluster-radius 8.0   # material-specific
spec exafs setup --backend feff --structure CONTCAR --absorber-species Te --edge K --output-dir exafs
spec xanes setup --backend gpaw --structure relaxed.cif --absorber-species O --output-dir oxygen-xas
# run VASP / FEFF / GPAW
spec xas parse --dir xas --output xas.json
spec exafs plot --input exafs/exafs.json --output exafs.png --k-weight 2
# a FEFF site whose SCF gave up on bad counts: the same setup again, with a card for that site
spec xanes setup --backend feff --structure CONTCAR --absorber-species Te --edge K --output-dir xanes --cluster-radius 8.0 --feff-site-scf site-071=linear
```

FEFF is a neutral real-space cluster: it does not carry an imported charged
electronic state. GPAW here is closed shell, neutral, K edge only; a GPAW
XAS without DKS energies (`--gpaw-dks-energies`) is not aligned and is not a
usable physical line shape. The VASP XAS fixture's spectrum is empty, and
not from `NBANDS` alone ([`xas-diagnosis.md`](xas-diagnosis.md)).

## UV-Vis / EELS, and the per-defect cross-section

```bash
spec optical setup --structure CONTCAR --output-dir optical --kpoints "4 4 4" --nbands 400   # material-specific
# run VASP (or --backend gpaw)
spec optical parse --dir optical --quantity absorption --output optical.json
spec optical das --defect vcd/optical --bulk bulk/optical --concentration 1e17 --output das.json
```

Independent-particle response: no BSE, no excitons.

## Photoemission

```bash
spec photoemission setup --structure CONTCAR --output-dir pes --kpoints "4 4 4"   # material-specific
# run VASP with LORBIT=11
spec photoemission parse --dir pes --weighting alka --gaussian 0.3 --output pes.json
```

A spin-polarised PDOS is summed over its two channels, which is what a
measurement without spin resolution sees; the spectrum's metadata says so
(`spin_channels`, `spin_treatment`). Add `--spin-resolved` to keep each
channel as well, in `intensities_by_spin` (`up`, `down`), next to the
unchanged total. In an antiferromagnet the two labels are the cell's, not
a sublattice's.

## PL (1D configuration coordinate)

```bash
spec pl setup --ground-structure ground/CONTCAR --excited-structure excited/CONTCAR --output-dir pl --n-points 9
# run VASP on every point of both branches
spec pl parse --dir pl --e-zpl 1.2 --temperature 10 --output pl.json   # E_ZPL material-specific
```

Two endpoint geometries do not prepare the excited electronic state: the
excited branch must be run in it (occupations, NELECT, spin), and the right
NELECT does not prove the run converged to the intended spin state. One
mode, harmonic, no nonradiative capture coefficients (`nonrad` is a
cross-check only). Needs doped >= 3.2.1.

## TAS

```bash
spec tas setup --structure CONTCAR --output-dir tas --kpoints "4 4 4" --nbands 400 --cshift 0.1   # material-specific
# run VASP LOPTICS (WAVEDER)
spec tas parse --dir tas --carrier-density 1e18 --temperature 300 --output tas.json
spec tas defect --host tas --defects defects.yaml --carrier-density 1e18 --output tas_defects.json
spec tas kinetics --host tas --defects defects.yaml --carrier-density 1e18 --delays 1e-12 1e-6 --n-delays 25 --output tas_map.json
```

Pump-generated carriers and their time-dependent occupations are TAS's own
model; TAS is not a `spec sample` mixture.

## XRD

```bash
spec xrd pattern --structure bulk/CONTCAR --output xrd.json
spec xrd sample --bulk-structure bulk/CONTCAR --bulk-supercell bulk_sc --defects defects.yaml --elastic-outcar bulk/elastic/OUTCAR --resolution 0.01 --output-dir xrd
```

`--bulk-supercell` is the pristine supercell's run directory (its OUTCAR
is read). `--elastic-tensor tensor.json` takes a 6×6 instead of the
IBRION = 6 OUTCAR; if the file does not say which cell it was measured on,
add `--elastic-cell` with that run's OUTCAR, so that the cell is compared
with the host supercell's and the mismatch recorded.

## Spectra at real concentrations: `spec sample`

The defects file gives per defect a concentration (cm^-3, all charge
states) or a doped block, and its directories. Concentrations stay in cm^-3:
no ppm or atomic-percent input, since those need a reference-site basis.

Thermodynamic populations (doped solves the Fermi level from charge
neutrality, here frozen in at an annealing temperature):

```yaml
doped:
  thermodynamics: CdTe_thermo.json
  chempot_limit: CdTe-Te
  annealing_temperature: 873
defects:
  v_Cd:
    dirs: {0: vcd0/ir, -1: vcd-1/ir, -2: vcd-2/ir}
```

A measured total with neutrality solved at it (a dopant, say): name it
under the doped block. It is held during the anneal and after the quench,
the Fermi level is solved with it there, and the defect takes that
concentration (`neutrality: solved at the fixed totals`):

```yaml
doped:
  thermodynamics: CdTe_thermo.json
  chempot_limit: CdTe-Te
  annealing_temperature: 873
  fixed_concentrations: {v_Cd: 1.0e17}   # doped's defect names, cm^-3, all charge states together
defects:
  v_Cd:
    dirs: {0: vcd0/ir, -1: vcd-1/ir, -2: vcd-2/ir}
```

Externally imposed populations (a measured total, and fractions at a given
Fermi level): recorded as `neutrality: not checked`. Giving a
`concentration` *with* a doped-solved Fermi level replaces doped's total
without re-solving: it is warned about and recorded as
`externally_imposed`, never as charge neutral.

```yaml
dark_fermi_level: 0.45
defects:
  X:
    concentration: 1.0e17
    transition_levels: {0: 0.3, -1: 0.6}
    dirs: {0: x0/ir, -1: x-1/ir, -2: x-2/ir}
    born_from: {-1: x-1/donor, -2: x-2/donor}
```

`born_from: {q: DIR}` (IR only, new) gives each charged state its own
neutral Born-charge donor, relative to the file; each defect and charge
state can have a different cell. A charged state without one warns that it
uses its own LEPSILON. Several techniques in one file name them:
`dirs: {ir: {...}}`, `born_from: {ir: {...}}`.

```bash
spec sample --technique ir --bulk bulk/ir --defects defects.yaml --linewidth 5 --fill bulk --bulk-fc bulk/ir --output-dir sample   # linewidth material-specific
spec sample --technique ir --bulk bulk/ir --defects defects.yaml --linewidth 5 --fill bulk --bulk-fc bulk/ir --scan annealing_temperature 700 800 900 --output-dir scan
spec sample --technique xps --bulk bulk/xps --defects defects.yaml --linewidth 0.4 --species Te --level 3d --scan concentration_scale 0.2 1 2 --scale-defects v_Cd --scan-labels "x=0.01" "x=0.05" "x=0.10" --output-dir series   # fixed totals scaled, neutrality re-solved
spec sample --technique xps --bulk bulk/xps --defects defects.yaml --linewidth 0.4 --species Te --level 3d --radius 6 --output-dir sample
spec report --defect ir=vcd/ir --bulk ir=bulk/ir --defects defects.yaml --sample-option ir.linewidth=5 --output-dir report
```

Outputs: `sample_<t>.json`, `bulk_<t>.json`, `contributions_<t>/`,
`visibility_<t>.md`, `sample_<t>.png`; a scan writes
`scan_<t>_<condition>.json` (one row per point, in order, with its
`spectrum` file and `label`), `sample_<t>_<condition>_<value>.json` and
`scan_<t>_<condition>.png`. A concentration above the supercell's own
(N V_cell > 1) is refused; in a `concentration_scale` series that point is
a row with `refused` and no spectrum. The overlap probability is a
warning, not a limit. `--backend nep` is refused here (one model per charge
state); `--fill mlip --model M` fills a `--displace-within` defect's outer
atoms. `pl` and `tas` are not sample mixtures.

## Python-only routes

- Tensor-model normalisation check against a real TNEP model:
  `backends.nep.measure_susceptibility_scaling(model, atoms)`.
- Sample spectra from precomputed spectra: `sample.raman_excess_from_spectra`,
  `sample.pdos_excess_from_spectra`, `sample.site_excess_from_rows`.
- Charge provenance of any run: `_model_checks.run_charge_info(path)`.
- Potential alignment from a doped entry: `charge.potential_alignment_from_entry`.

## What no route here provides

Experimental Raman cross-sections, BSE/excitonic absorption, nonradiative
capture coefficients, finite-temperature MD spectra, full Mössbauer spectra,
and isolated-defect accuracy from periodic charge compensation.

## Compatibility notes (2026-10-27)

Options that used to be accepted and ignored are now forwarded or refused;
nothing was renamed.

- `spec raman setup --backend nep --model M` now uses the model's modes (it
  silently used DFT modes before). `--structure` must be the `--ir-dir`
  cell: same species order, lattice and positions, not only the same count.
- `spec raman parse --backend nep` forwards `--fill`, `--bulk-fc`,
  `--cutoff`, `--mlip-validation` and `--no-conservative-check` to the mode
  source, refuses `--model` with `--fill bulk`, `--structure` and
  `--projection-threshold`, and refuses a `--tensor-model` that gives no
  susceptibility. The DFT Raman routes refuse the tensor route's `--step`,
  `--freq-min/--freq-max` and localisation flags.
- `--localization-radius`/`--min-weight` need `--defect-frac-coords`;
  `--device` needs `--model`; `--mlip-validation` and
  `--no-conservative-check` now also apply to `--backend nep`.
- `--backend nep` now refuses a model fitted to another functional or
  Hubbard U than the directory's DFT runs, as `--fill mlip` does (it
  used to compute the modes without comparing). `--allow-level-mismatch`
  accepts the difference on either route and records it.
- `spec sample` refuses `--backend nep`, model flags without `--fill mlip`,
  `--perturbed-radius` for NMR/XPS/XAS, and a `--fill` that no defect
  directory can use. `pl`/`tas` remain accepted only to be refused with
  their explanation.
- Whole-cell model force constants are refused when not reciprocal (as the
  hybrid route always was); `--no-conservative-check` overrides, recorded.
- A validation matched by model name only (no weights hash on both sides)
  is `identity_unverifiable`, not validated.
- Displacement runs at different charge states are refused; a run without
  NELECT/ZVAL makes the charge `unknown`, recorded.
- A Born-charge donor known to be charged is refused.
- New: `born_from` in defects files; `population` and `born_charges`
  metadata; `pydefect>=0.10.1` declared.
