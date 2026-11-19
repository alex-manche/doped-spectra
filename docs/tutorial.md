# Tutorial: CdTe from zero to a defect spectrum

Written for someone who has never touched this package. It assumes some
comfort with VASP and the command line, but nothing about
`doped-spectra` itself.

## 1. Install, then check what actually works in your environment

```bash
pip install -e ".[all]"
spec info
```

`spec info` prints, for each optional dependency this package needs for
some (not all) techniques, whether it's importable right now and — if
not — *why*, with the fix. The last entry is the odd one out: **FEFF is
not a Python package**, so `pip` cannot fix a missing one — see
[section 4](#4-xas-the-feff-backend-and-why-its-worth-installing).

```
doped-spectra <installed version>

[OK]      phonopy 2.34.1
[MISSING] galore (not installed) -- Galore is required for valence-band photoemission simulation but was not found. Install it with:
            pip install "doped-spectra[photoemission]"
          Note: Galore is GPL v3 (not MIT, unlike doped-spectra itself) -- see photoemission.py's module docstring, part 1, before installing if that matters for your project.
[MISSING] FEFF binary (not on PATH) -- not a pip dependency: an external Fortran code.
          Source: github.com/times-software/feff10 (check its licence yourself before
          use -- see docs/backends.md), or a container image (see
          examples/feff_bluebear_submit.sh for a working Apptainer invocation).
          Only needed to *run* the FEFF backend: 'spec xanes/exafs setup' and 'parse'
          need no FEFF binary at all.

Techniques needing phonopy ('phonons' extra): ir, raman
Techniques needing galore ('photoemission' extra): photoemission
Core dependencies only: nmr, xps, xas/xanes/exafs, optical, tas, pl (pl needs doped>=3.2.1)
  ... but the XAS family's FEFF backend needs the external FEFF binary above
      to *run* (setup and parse do not); its VASP backend needs no extra code,
      and is currently problematic -- see docs/xas-diagnosis.md.

The Python extras this checks:  pip install -e ".[all]"  (phonons, photoemission, magres,
  notebooks, tests). Not included: mlip (mace-torch), nep (calorine), MatterSim, and the
  external engines -- VASP, FEFF, GPAW -- which are installed and licensed separately.
```

(Abridged: `spec info` also lists every IR/Raman route -- where its modes
and response come from, what it needs, and what evidence exists for it.)

Run this first whenever something doesn't work. It's the fastest way to
tell "my environment is missing a dependency" from "something is
actually broken" — and it catches the subtle case too: Galore can be
*installed* and still fail to `import` (a real bug in Galore itself, see
`photoemission.py`'s module docstring) — `spec info` reports that as
`[BROKEN]`, with Galore's own error message, not a silent `[OK]` that
only fails later when you actually try to use it.

## 2. The mental model, in three sentences

You start from **relaxed structures** — a bulk supercell and a defect
supercell, both already relaxed with VASP, typically produced by
[`doped`](https://github.com/SMTG-Bham/doped). For each technique you
care about, this package **generates the VASP inputs** for the follow-up
calculation the technique needs (phonons for IR/Raman, LCHIMAG for NMR,
core-hole calculations for XPS/XAS, LOPTICS for UV-Vis, LORBIT=11 for
photoemission) — **you run those on your own cluster**, this package
never runs VASP itself. Once they're done, this package **parses the
output and plots it** — bulk vs. defect, so the defect's own signature
stands out.

Every technique follows the same three-stage shape, both as a Python
call and as a CLI command:

```
spec <technique> setup   # write VASP inputs, from a relaxed structure
                          # (you run VASP yourself here)
spec <technique> parse   # VASP output -> a Spectrum (JSON)
spec <technique> plot    # Spectrum JSON -> a figure
```

## 3. A complete CdTe walkthrough

This follows the actual v_Cd(0) (neutral cadmium vacancy) results this
package's own test suite and README are built around — the numbers below
are real, not placeholders.

### 3.1 Bulk IR: validate the whole Phonopy chain first

Before looking at anything defect-related, run IR on the **pristine**
CdTe supercell. Zinc-blende CdTe has exactly one triply-degenerate,
IR-active phonon mode (a T2-symmetry optical mode) — a cheap, sharp
sanity check that the whole Phonopy → LEPSILON chain is set up correctly
before spending compute on a defect supercell.

```bash
spec ir setup --structure CdTe_bulk_CONTCAR --output-dir bulk/ir \
    --potcar POTCAR --kpoints gamma
# -> writes bulk/ir/phonon_displacements/disp-*/{POSCAR,INCAR,KPOINTS}
#    and bulk/ir/born_charges/{POSCAR,INCAR,KPOINTS}, plus
#    bulk/ir/phonopy_disp.yaml and bulk/ir/ir_manifest.yaml

# ... run every phonon_displacements/disp-*/ and born_charges/ with VASP ...

spec ir parse --dir bulk/ir --nac --output bulk/ir/spectrum.json
spec ir plot --input bulk/ir/spectrum.json --output bulk/ir.png
```

The result: **Z\*(Cd) = +2.335** (isotropic Born effective charge),
**eps_inf = 8.72** (electronic dielectric constant), and exactly one
IR-active mode at **139.3 cm⁻¹** with the other 186 modes exactly
IR-silent — the zinc-blende T2 selection rule, holding to machine
precision. If your own numbers are wildly different, something upstream
(the relaxation, the POTCAR, `ENCUT`) needs fixing before you go anywhere
near a defect supercell.

### 3.2 v_Cd(0): the defect signature, technique by technique

Now the same techniques on a **relaxed** neutral cadmium-vacancy
supercell (e.g. from `doped`). The physical picture: removing a Cd atom
leaves two under-coordinated Te atoms, which relax towards each other and
form a **Te-Te dimer** — this one structural motif is what every
technique below is actually detecting, from a different angle.

**Raman — the dimer's own vibration, directly.** The Te-Te dimer stretch
mode sits at **153.6 cm⁻¹**, dominates the Raman spectrum (89% of the
mode's own weight sits on the two dimer atoms — see `phonons.
mode_character`), and is **completely silent in IR** (the dimer's
stretch has no net dipole moment by symmetry — a real, useful
cross-check: the same mode showing up strongly in one technique and not
at all in the other is exactly what a *localised, symmetric* defect
motif should do).

```bash
spec raman setup --structure vCd0_CONTCAR --ir-dir vCd0/ir \
    --output-dir vCd0/raman --potcar POTCAR \
    --freq-min 50 --freq-max 600 \
    --defect-frac-coords 0.0 0.0 0.0 --localization-radius 5.0 --min-weight 0.3
# (needs a completed `spec ir setup`+VASP run on the same structure first
#  -- Raman reuses its Gamma-point force constants, see raman.py)

# ... run every mode-*/disp-*/ with VASP ...

spec raman parse --dir vCd0/raman --structure vCd0_CONTCAR
spec raman plot --input vCd0/raman/raman_spectrum.json \
    --bulk bulk/raman/raman_spectrum.json --output vCd0_raman.png
```

**XPS — a chemical shift, not a new peak.** The dimer's Te atoms sit in a
different local bonding environment than bulk Te, which shows up as
**Te 3d shoulders roughly ±0.5 eV either side of the bulk line**, not a
whole new spectral feature — exactly the kind of subtle shift `spec xps
plot` is meant to make visible without you having to already know where
to zoom.

```bash
spec xps setup --structure vCd0_CONTCAR --output-dir vCd0/xps \
    --defect-frac-coords 0.0 0.0 0.0
# ... run VASP (one cheap ICORELEVEL=1 calculation) ...
spec xps parse --dir vCd0/xps --structure vCd0_CONTCAR \
    --defect-frac-coords 0.0 0.0 0.0 --rows-output vCd0/xps/rows.json
spec xps plot --mode distance --input vCd0/xps/rows.json --output vCd0_xps.png
```

**NMR — the dimer sites as clear outliers.** Both dimer Te sites shift
far from every other, bulk-like site in the supercell — a combined shift
**contrast of roughly 42,000 ppm** between the two dimer sites, against
every far-from-defect site sitting within a few hundred ppm of zero. This
is exactly the shape `windows.interesting_windows`'s outlier-detection
method (used automatically by `spec report`, part 3.4) is built to catch
with no threshold tuning: two points enormously far from the rest, no
separate bulk calculation needed at all (NMR's own internal referencing
already produces a shift spectrum, see `nmr.nmr_shifts`'s docstring).

```bash
spec nmr setup --structure vCd0_CONTCAR --output-dir vCd0/nmr \
    --calc-type shielding
# ... run VASP (one LCHIMAG calculation) ...
spec nmr parse --dir vCd0/nmr --structure vCd0_CONTCAR \
    --defect-frac-coords 0.0 0.0 0.0 --rows-output vCd0/nmr/rows.json
spec nmr plot --mode distance --input vCd0/nmr/rows.json --output vCd0_nmr.png
```

**Photoemission — the defect state directly in the gap.** The dimer's
own dangling-bond-derived state sits inside the band gap, occupied,
visible directly as extra spectral weight the bulk PDOS has none of at
that energy — the actual reason a photovoltaic-absorber defect like this
one matters (a recombination-active in-gap state), not an abstraction.

```bash
spec photoemission setup --structure vCd0_CONTCAR --output-dir vCd0/pdos \
    --potcar POTCAR --kpoints "4 4 4"
# ... run VASP (one LORBIT=11 calculation, converged k-mesh) ...
spec photoemission parse --dir vCd0/pdos --weighting alka
spec photoemission plot --input vCd0/pdos/photoemission_spectrum.json \
    --bulk bulk/pdos/photoemission_spectrum.json --output vCd0_pdos.png
```

### 3.2b A large defect cell: displace only the atoms near the defect

A full finite-displacement set is 6 statics per atom: 378 for v_Cd(0),
1,248 for a 208-atom NFPP defect. `--displace-within R` displaces only the
atoms within R Å of the defect. Each of those runs still gives the forces
on every atom, so the parse can complete the rest of the cell from the
bulk's force constants instead of holding it fixed:

```bash
spec ir setup --structure vCd0_CONTCAR --output-dir vCd0/ir_near \
    --displace-within 6 --defect-frac-coords 0.0 0.0 0.0
# ... run every phonon_displacements/disp-*/ and born_charges/ with VASP ...

spec ir parse --dir vCd0/ir_near                                # clamped: a partial Hessian
spec ir parse --dir vCd0/ir_near --fill bulk --bulk-fc bulk/ir  # the whole cell
```

`--bulk-fc` is a finished `spec ir setup` of the bulk supercell doped
built the defect from (section 3.1), or a VASP IBRION=5-8 run. The parse
prints what the frequencies now are, how much the acoustic sum rule had
to be corrected, and how far the outermost displaced atom's DFT row is
from the bulk row of its site: a few per cent there means R is large
enough. Grow R until the lines you care about stop moving. The same
`--fill`/`--bulk-fc` flags work on `spec raman setup --ir-dir`.
[`techniques.md`](techniques.md#a-hybrid-hessian-dft-near-the-defect-bulk-or-a-potential-elsewhere)
has the costs and what is refused.

**Raman for every mode from the same runs.** Add `--with-epsilon` to the
setup, and each displacement static computes the dielectric tensor too.
The atoms outside R then need bulk Raman tensors, from the same setup on a
bulk cell (2 runs for CdTe by symmetry):

```bash
spec ir setup --structure vCd0_CONTCAR --output-dir vCd0/ir_near \
    --displace-within 6 --defect-frac-coords 0.0 0.0 0.0 --with-epsilon
spec ir setup --structure CdTe_bulk_CONTCAR --output-dir bulk/eps --with-epsilon --symprec 0.01
# ... run them ...
spec raman parse --ir-dir vCd0/ir_near --fill bulk --bulk-fc bulk/ir --bulk-tensors bulk/eps
# no eps in the defect runs at all: project onto the bulk's Gamma modes instead
spec raman parse --ir-dir vCd0/ir_near --fill bulk --bulk-fc bulk/ir --bulk-tensors bulk/eps --projection
```

The projection prints the modes it cannot describe, the dimer stretch
among them, and leaves them out of the spectrum.
[`techniques.md`](techniques.md#raman-for-every-mode-from-the-ir-displacement-runs)
says when each route pays.

**An interatomic potential for the far field.** With no bulk force
constants, or a bulk cell too small for them, `--fill mlip` takes the
atoms outside R from a potential. A foundation model needs no training,
only a check against DFT it has not seen. A fine-tuned one needs about
50 statics more per charge state:

```bash
pip install "doped-spectra[mlip]"
# the setup above, with 50 rattled statics as well
spec ir setup --structure vCd0_CONTCAR --output-dir vCd0/ir_near \
    --displace-within 6 --defect-frac-coords 0.0 0.0 0.0 --rattled 50 --force-ispin2
# ... run them all with VASP ...
spec ir mlip-data --output vCd0_0_data --relaxation vCd0/relax/vasprun.xml \
    --rattled vCd0/ir_near/rattled_statics/rattle-*/vasprun.xml --hold-out 0.2
# ... fine-tune on a GPU with the command the manifest prints ...
cp vCd0_0_data/mlip_data_manifest.yaml vCd0_0.model.training.yaml
spec ir mlip-validate --dir vCd0/ir_near --model vCd0_0.model --held-out vCd0_0_data/test.xyz
spec ir parse --dir vCd0/ir_near --fill mlip --model vCd0_0.model \
    --mlip-validation vCd0/ir_near/mlip_validation.json
```

`mlip-validate` must see runs the model was not trained on: here the
displacements, kept out of `mlip-data`. With the training manifest next
to the model, it checks that by hash. Only a model that passes every
check gives a spectrum marked `validated: true`. A foundation model
(`--model mace-mpa-0`) skips the training: `spec ir mlip-data
--rattled ... --hold-out 1` writes every static as held-out frames.
[`techniques.md`](techniques.md#the-mlip-filler-a-potential-for-the-far-field)
has the checks, the licences of the models and the cost.

### 3.3 v_Cd(−2): IR on a charged cell

`spec ir setup --from-json` **refuses** a charged entry, and that refusal
is right: DFPT on a charged supercell leans on a compensating jellium
background, and the Born charges it returns are not the physical ones.

But the refusal is about the *dielectric* half of the calculation. The
eigenvectors come from force constants — derivatives of forces — which a
net charge does not compromise at all. So run the displacements on the
charged cell and take the Born charges from somewhere honest:

```bash
# 1. displacements on the charged cell (the guard is deliberate; override it)
spec ir setup --from-json defects.json --defect-entry v_Cd_-2 \
    --output-dir vCd-2/ir --potcar POTCAR --allow-charged
# ... run only vCd-2/ir/phonon_displacements/disp-*/ with VASP ...

# 2. the Z* donor: THIS cell's geometry, neutral electron count, no relaxation
spec ir setup --structure vCd-2_CONTCAR --output-dir vCd-2/ir_neutral_Z \
    --potcar POTCAR --born-incar NELECT=<neutral count>
# ... run only vCd-2/ir_neutral_Z/born_charges/ with VASP ...

# 3. modes from one, Z* from the other
spec ir parse --dir vCd-2/ir --born-from vCd-2/ir_neutral_Z \
    --output vCd-2/ir/spectrum.json
```

Step 2 is the part worth getting right. Z\* depends on the geometry *and*
on the occupation; the occupation is what you cannot have, so keep the
geometry — a single point at the charged cell's own coordinates, not an
independently relaxed neutral defect. That is one approximation instead of
two, and it makes the donor/receiver cells match exactly.

What you get: **frequencies that are right everywhere**, host-like lines
whose intensities are sound (they sample bulk Z\*, the same in either
charge state), and defect lines whose intensities are the weak point — the
Z\* error and the mode weight sit on the same atoms and multiply. Use it
to say which modes appear and which are active, not to quote intensity
ratios between defect lines. `spec ir parse` warns in these terms every
time, and records the donor path, both POSCAR hashes and the warning text
in the Spectrum JSON's metadata.

Two things it checks for you: it **refuses** a donor whose atom count,
species sequence or lattice differs (Born charges are applied per atom by
index — a silent mismatch is plausible and wrong), and it reports
`born_charge_sum`, the acoustic sum rule, which lands near the cell's net
charge instead of zero when LEPSILON ran on a charged cell. That check
runs on every parse, `--born-from` or not. See
[`pitfalls.md`](pitfalls.md#charged-cell-ir-what-you-can-still-do).

### 3.4 Or: skip the manual `--fwhm`/`--xlim` tuning entirely

Once you have bulk and defect calculations for whichever techniques
you've actually run, `spec report` parses all of them, works out on its
own where the interesting differences are, and writes one set of figures
plus a `summary.md`:

```bash
spec report \
    --defect xps=vCd0/xps --defect nmr=vCd0/nmr --defect raman=vCd0/raman \
    --defect-frac-coords 0.0 0.0 0.0 --structure vCd0_CONTCAR \
    --bulk raman=bulk/raman \
    --output-dir vCd0/report --verbose
```

This is the tool for "I don't yet know where to look" — the individual
`spec <technique> plot` commands above are for when you already do (or
want to reproduce a specific figure). Any subset of techniques works —
`spec report --defect xps=vCd0/xps --defect-frac-coords 0 0 0
--structure vCd0_CONTCAR --output-dir out` on XPS alone is exactly as
valid as running all seven at once.

### 3.5 What a real sample would show

A 63-atom cell holds one vacancy in 2,241 Å³: 4.5×10²⁰ cm⁻³. A grown crystal has far
fewer. `spec sample` takes each defect's calculations, one per charge
state, and its concentration, and adds them to the bulk:

```yaml
# defects.yaml: paths are relative to this file
doped:
  thermodynamics: CdTe_thermo.json.gz
  chempot_limit: CdTe-Te
  annealing_temperature: 873
defects:
  v_Cd:
    dirs: {0: vCd0/ir, -1: vCd-1/ir, -2: vCd-2/ir}
```

```bash
spec sample --technique ir --bulk bulk/ir --defects defects.yaml --linewidth 4 \
    --detection-limit 0.01 --output-dir vCd/sample
spec sample --technique ir --bulk bulk/ir --defects defects.yaml --linewidth 4 \
    --scan annealing_temperature 600 700 800 900 --output-dir vCd/sample
```

It prints each defect's concentration and charge-state fractions, the
chance that two defects' perturbed regions overlap, and, for each window
where the defects change the spectrum, how much relative to the bulk.
Whether that is visible is your measurement's to say: give its detection
limit, or nothing is called visible. `spec report --defects defects.yaml`
adds the same to the report, with `dirs: {ir: {0: ...}, xps: {0: ...}}`
naming each technique.
[`techniques.md`](techniques.md#spectra-at-real-defect-concentrations)
has what each technique's excess is, the IR formula and its limits.

### 3.6 Diffraction: does the lattice move?

```bash
spec xrd pattern --structure CdTe_conventional.cif --wavelength CuKa --two-theta 10 90
```

draws bulk CdTe's powder pattern (`--probe neutron` for neutrons). For the
defects, each charge state's directory in the defects file is its
fixed-cell relaxation (CONTCAR and OUTCAR), and `--bulk-supercell` the
pristine supercell run with the same settings:

```bash
spec xrd sample --bulk-structure CdTe_conventional.cif --bulk-supercell bulk/relax \
    --defects defects.yaml --elastic-outcar elastic/OUTCAR \
    --resolution 0.005 --output-dir vCd/xrd
spec xrd plot --input vCd/xrd/sample_xrd.json
```

It prints δa/a and the shift of the strongest reflections. `--resolution`
is your diffractometer's; nothing is called visible without it.
`elastic/OUTCAR` is an IBRION = 6, ISIF = 3 run of the primitive cell
(`--elastic C11 C12 C44` takes cubic constants instead). Its cell is
compared with the supercell's, and a warning says so if they are more than
0.5% apart, since the constants are then not the host's. Two things to
know first: VASP prints stress as pressure, measured in
`studies/2026-10-15_xrd_stress_sign/` and built in (`--vasp-stress-sign`
overrides it), and charged states are refused unless `--allow-charged`, because a charged cell's pressure is
not uniquely defined.
[`techniques.md`](techniques.md#xrd-the-average-crystal-not-the-supercell)
has the formulas and what is left out.

### 3.7 Photoluminescence: a band with its phonons

A defect's luminescence band needs two electronic states of the same
defect, not a bulk reference. For v_Cd the natural case is a transition
between two charge states that doped has already relaxed: an electron
from the conduction band captured by v_Cd(0), leaving v_Cd(−1).
`--defect-entry` is the state after the emission.

```bash
spec pl setup --transition charge --from-json CdTe_thermo.json \
    --defect-entry v_Cd_-1 --excited-entry v_Cd_0 --ispin 2 --potcar POTCAR \
    --phonons defect --output-dir vCd/pl
# -> vCd/pl/Ag_star, vCd/pl/Ae: the two cross statics
#    vCd/pl/phonons/phonon_displacements/disp-*: the final state's phonons
# ... run them ...

spec pl parse --dir vCd/pl                     # four points, 1D model
spec pl parse --dir vCd/pl --model multid --zpl-width 0.001 --broadening 0.006 --temperature 10 300
spec pl plot --what lineshapes --dir vCd/pl --output vCd_pl.png
```

Setup prints the zero-phonon line it took from doped: ε(0/−1) is 0.483 eV
above the VBM in doped's CdTe example, so the line is at 1.016 eV in a
1.499 eV gap (the gap in that example's data). It also tells you that the two entries
had to be put in the same atom order, and refuses until `--ispin 2` is
given, because the neutral entry ran with ISPIN = 1 and the charged one
did not say.

The first parse gives the four-point table: E_ZPL, the two Franck-Condon
shifts, ΔQ, the effective frequencies and S. The second shares the
relaxation among every phonon mode of the final state and draws the band
at each temperature. It needs a width for the zero-phonon line and has no
default. To check the cell size, give bulk phonons and several targets:

```bash
spec pl parse --dir vCd/pl --model multid --zpl-width 0.001 \
    --bulk-phonons bulk/ir --embed-atoms 500 1700 --radii 3.0 6.0 --spin-settings-equivalent
```

`--spin-settings-equivalent` is needed here only because the bulk IR runs
of section 3.1 are ISPIN = 1 and the statics ISPIN = 2; give it after
checking that the two give the same forces, not before.

Two warnings specific to this defect. v_Cd(0) relaxes into a Te dimer,
20.8 amu^½ Å from v_Cd(−1): with such a displacement the relaxation energy
can exceed the transition energy, and the parse then refuses to draw a
band, which is the right answer for a strongly anharmonic centre (see
`photoluminescence.py`, part 4). And nothing in this section has been run
on VASP output yet.

An internal transition of one charge state (NV⁻ in diamond is the
standard example) goes through ΔSCF: `spec pl setup --transition dscf`,
in `--stage ground`, `excited`, `statics`.
[`examples/05_photoluminescence.ipynb`](../examples/05_photoluminescence.ipynb)
walks through the whole method on a model with exact answers;
[`techniques.md`](techniques.md#pl-from-four-points-lumabis-method-on-vasp)
has the equations, and
[`pitfalls.md`](pitfalls.md#photoluminescence-a-run-that-finishes-in-the-wrong-state)
what goes wrong without an error.

## 4. XAS: the FEFF backend, and why it's worth installing

XAS is the one technique here with **two backends**, and they are not two
accuracy levels of the same calculation:

| | `--backend vasp` | `--backend feff` |
|---|---|---|
| Model | periodic supercell, explicit core hole (`ICORELEVEL=2`) | finite real-space cluster, multiple scattering |
| Core hole | has periodic images, which have to be converged away | no periodic image at all |
| Needs | POTCAR, NBANDS, a k-mesh | a cluster radius |
| Energy grid from | how many empty bands converged | FEFF's own `XANES`/`EXAFS` card |
| Status here | **currently problematic** ([`xas-diagnosis.md`](xas-diagnosis.md)) | the recommended route |
| EXAFS | not available at all | the only route |

And *within* FEFF there are two spectral **regions**, which are also not
two accuracy levels — they run different FEFF modules, so each has its
own subcommand:

```bash
spec xanes setup ...   # near the edge: full multiple scattering (FMS), mu(E)
spec exafs setup ...   # far above it:  path expansion (RPATH), chi(k) -> chi(R)
spec xas   setup ...   # the generic entry point over both (--feff-spectrum)
```

`spec xanes --help` and `spec exafs --help` both print the full
distinction; [`exafs.md`](exafs.md) has the physics, and
[`backends.md`](backends.md) the backend comparison in detail.

### 4.1 FEFF is not a pip dependency

`pip install -e ".[all]"` does **not** get you FEFF. It is an external
Fortran code with its own build and its own licence question, so it has
to be installed separately:

- Source: [`github.com/times-software/feff10`
  ](https://github.com/times-software/feff10) — the TIMES group at
  SLAC/Stanford, a FEFF-project-affiliated organisation, not a random
  fork.
- **Check the licence yourself before using it.** The FEFF project's own
  download page frames FEFF9/FEFF10 as commercially licensed software
  (with only the EXAFS-only `FEFF6-lite`/`FEFF8-lite` free outright),
  while the GitHub repository above carries a permissive BSD-style
  `LICENSE` file. That discrepancy is real and is *not* resolved by this
  package — see [`backends.md`, "Licence and availability"
  ](backends.md#licence-and-availability) for what was actually checked
  and what still needs confirming. Many academic HPC clusters also have
  a centrally licensed FEFF module already installed, which sidesteps the
  question; check that first.
- Nothing in this package redistributes FEFF, links against it, or needs
  it to build.

`spec info` reports whether a FEFF binary is on `PATH`, and says as much:

```
[MISSING] FEFF binary (not on PATH) -- not a pip dependency: an external Fortran code.
```

### 4.2 Running it from a container (Apptainer/Singularity)

On a shared cluster a container is usually the least painful option: one
image, no compiler modules to keep straight, and the same binary on your
laptop as in the batch job. This is the recipe shape behind the image
[`examples/feff_bluebear_submit.sh`](../examples/feff_bluebear_submit.sh)
expects — it installs the binaries at `/opt/feff10/bin`, which is that
script's `FEFF_BIN` default:

```singularity
# feff10.def -- build with:  apptainer build feff10.sif feff10.def
Bootstrap: docker
From: ubuntu:22.04

%post
    apt-get update
    apt-get install -y --no-install-recommends \
        gfortran make git ca-certificates libopenmpi-dev
    git clone --depth 1 https://github.com/times-software/feff10.git /opt/feff10-src
    cd /opt/feff10-src
    # Build per the distribution's own instructions (its Makefile/compiler
    # configuration is the part that varies between releases -- read the
    # source tree's README rather than trusting this line), then put the
    # binaries where FEFF_BIN expects them:
    make
    mkdir -p /opt/feff10/bin
    cp bin/* /opt/feff10/bin/

%environment
    export PATH=/opt/feff10/bin:$PATH
```

Then, on BlueBEAR (adapt `FEFF_SIF`/`FEFF_BIN` and the SBATCH header for
another site — that is why this is a readable script and not a generated
submission file):

```bash
module load bear-apps/2022b        # or whatever provides apptainer locally
export FEFF_SIF=/path/to/feff10.sif

./examples/feff_bluebear_submit.sh vCd0/xanes     # interactively, or
sbatch  examples/feff_bluebear_submit.sh vCd0/xanes
```

The script loops over the `site-*/` directories `setup` wrote, runs

```bash
apptainer exec --bind "$PWD:/work" "$FEFF_SIF" bash -c "cd /work && $FEFF_BIN"
```

inside each one (FEFF reads `feff.inp` from the working directory and
writes `xmu.dat` beside it), skips sites that already have output, and
checks for `xmu.dat` rather than trusting FEFF's exit status — FEFF can
exit 0 having written no spectrum at all (a self-consistent potential that
stops on "Bad counts found repeatedly" does exactly that). Once every site
has been tried, it exits 1 naming the sites still without `xmu.dat`, so a
batch or array task with a hole in it shows as FAILED rather than COMPLETED.
It keeps FEFF's output in each site's `feff.log`, which `spec xas parse`
reads: a site whose SCF ran out of iterations still has an `xmu.dat`, and is
refused unless `--allow-unconverged` ([backends.md](backends.md)).

### 4.3 Why it's worth the trouble: the CdTe test case

The same v_Cd(0) supercell as section 3, Te K edge, both backends:

**The VASP route gives an empty spectrum.** On the real
`tests/data/CdTe_bulk_XAS_TeK_OUTCAR` fixture, 998 of the 1000 grid
points are *exactly* zero and the other two are ~10⁻⁹ — numerical noise.
This is not a bug in the parser: the grid spans the whole computed
eigenvalue range (~3.19 eV per point, so at most ~16 points across the
entire near-edge window), and `NBANDS` reaches only ~19 eV above the
edge onset instead of the ~50 eV a XANES comparison needs. Full
diagnosis, with the wiki sources and the convergence matrix it implies:
[`xas-diagnosis.md`](xas-diagnosis.md).

**FEFF gives a full spectrum on the same structure.** XANES shows real
near-edge structure at **31900 and 31950 eV** (the Te K edge sits at
~31.81 keV, so this is ~90–140 eV above it — the window the VASP run
never reached), and the EXAFS run is usable as an EXAFS measurement
would be: a **first-shell |χ(R)| peak at 2.55 Å**, which is the Te–Cd
first shell sitting the expected few tenths of an Ångström below its
crystallographic 2.81 Å because the scattering phase shift is not removed
(see [`exafs.md`, "Peaks are not bond lengths"](exafs.md)). Its
**amplitude scales with the coordination number** — the standard EXAFS
amplitude relation — so a Te absorber that has lost one of its four Cd
neighbours to the vacancy shows a directly reduced first-shell peak.
**That is the vacancy, read straight off the observable**, with no
alignment step and no supercell-size extrapolation in between.

(Provenance: these FEFF numbers come from runs made outside the test
suite. `tests/data/` ships no FEFF output, and the FEFF tests run on
synthetic `xmu.dat`/`chi.dat` files, so the values above are not
regression-checked the way the VASP fixtures are.)

```bash
# XANES, defect and bulk, then the comparison
spec xanes setup --structure vCd0_CONTCAR --absorber-species Te \
    --cluster-radius 8.0 --output-dir vCd0/xanes \
    --defect-frac-coords 0 0 0 --max-radius 6.0
spec xanes setup --structure bulk_CONTCAR --absorber-species Te \
    --cluster-radius 8.0 --output-dir bulk/xanes
#  ... examples/feff_bluebear_submit.sh on each ...
spec xanes parse --dir vCd0/xanes --output vCd0_mu.json
spec xanes parse --dir bulk/xanes --output bulk_mu.json
spec xanes plot --input vCd0_mu.json --bulk bulk_mu.json --output xanes.png \
    --label 'v$_{Cd}^0$' --bulk-label 'CdTe bulk'

# EXAFS: a separate calculation, not a different view of the one above
spec exafs setup --structure vCd0_CONTCAR --absorber-species Te \
    --cluster-radius 8.0 --output-dir vCd0/exafs \
    --defect-frac-coords 0 0 0 --max-radius 6.0
#  ... run FEFF ...
spec exafs parse --dir vCd0/exafs --output vCd0_chi.json
spec exafs plot --mode exafs-r --input vCd0_chi.json --bulk bulk_chi.json \
    --output chi_r.png --shells-structure vCd0_CONTCAR --shells-site 35
```

Note the two separate output directories. There is no "both at once"
run: `FMS` and `RPATH` are different calculations, and a directory set up
for one region is refused by the other's `parse` rather than quietly
handing back the wrong quantity.

### 4.4 What still works without FEFF

Most of the module, in fact — the FEFF binary is only needed for the
middle step:

- `spec xanes setup` / `spec exafs setup` write `feff.inp` and its
  companion files through `pymatgen.io.feff`. **Pure Python, no FEFF
  binary.** So preparing inputs on a laptop and running them on a cluster
  that has FEFF is the normal split, not a workaround.
- `spec xanes parse` / `spec exafs parse` read `xmu.dat`/`chi.dat`.
  Also pure Python — anyone's FEFF output parses here.
- Everything downstream (the Fourier transform, both plot modes,
  `spec report`) operates on the parsed `Spectrum`.
- `--backend vasp` needs no FEFF at all, and is still what
  `spec xas setup` defaults to.

What you *cannot* do without a FEFF binary somewhere is produce a new
FEFF spectrum — which, given section 4.3, currently means: no usable
XANES on this system, and no EXAFS at all. So the XAS module without FEFF
is real but limited, and `spec info` says so up front rather than letting
you find out at the point of plotting nothing.

## 4b. `--u-sweep`: the same spectrum at several Hubbard U values

`+U` changes the electronic structure outright, and for a transition-metal
oxide it changes the spectrum with it. `--u-sweep` runs the same
calculation at several U values so the answer's sensitivity is visible
rather than assumed — available on **every** technique's setup and parse.

```bash
spec xps setup --structure NiO_CONTCAR --output-dir sweep --u-sweep Ni:0,2,4,6
# -> sweep/U_0/, sweep/U_2/, sweep/U_4/, sweep/U_6/, each a complete
#    ordinary input directory, plus sweep/u_sweep_manifest.yaml

# ... run each sweep/U_*/ with VASP ...

spec xps parse --dir sweep --u-sweep --structure NiO_CONTCAR --defect-frac-coords 0 0 0
# -> each point's own xps_spectrum.json, plus sweep/u_sweep_spectra.json,
#    a {label: Spectrum} map ready for plot_comparison
```

The syntax is `ELEMENT:U1,U2,...`, and the element is required rather than
inferred: `LDAUU` is one value **per species in POTCAR order**, so there is
no way to guess which one a bare list of numbers is for — and putting the
value in the wrong slot applies `U` to the wrong element without changing
anything visible. The lists are built from `Poscar(structure).site_symbols`,
the same order pymatgen writes the POSCAR and POTCAR in.

Refused rather than silently accepted: an element that is not in the
structure, and an element outside the d- and f-blocks, where there is no
localised shell for a Hubbard term to correct. Your own `--incar` still
outranks the sweep on everything except the swept `LDAUU` itself.

One element per sweep. Two would be a cross product, which is a different
and much more expensive thing to ask for and should be asked for as such.

## 5. Pitfalls actually hit while developing this package

Moved to its own page, [`pitfalls.md`](pitfalls.md), so it can be linked
directly without pulling in the whole tutorial.

Read [**"Which VASP binary to run is not a property of the k-mesh"**
](pitfalls.md#which-vasp-binary-to-run-is-not-a-property-of-the-k-mesh)
before writing a submission script: a Gamma-only NMR calculation on Cd,
Te or anything else with Z ≥ 37 needs `vasp_std`, not `vasp_gam`, because
`LZORA` requires it — and the manifest's `vasp_binary`/
`vasp_binary_reason` fields, not the KPOINTS file, are what say so.

Then ["What surprises people in production"](pitfalls.md#what-surprises-people-in-production):
`NCORE` for LEPSILON/PEAD, over-parallelisation causing SCF divergence,
under-converged `NBANDS` silently emptying a spectrum, semi-core POTCARs
dominating a photoemission spectrum, and Phonopy's THz-vs-cm⁻¹
convention.

## 6. Adapting this to your own material

Everything above is CdTe-specific in its *numbers*, not its *shape*.
What to actually change:

- **INCAR settings from your own relaxation.** `ENCUT`, the exchange-
  correlation functional, `LDAU`/`LDAUU`/`LDAUJ` (`+U`), and any
  dispersion correction should generally match whatever you used to
  relax the structure in the first place — pass them via `--incar
  KEY=VALUE` (repeatable) on every `setup` command, or `--encut`/
  `--ispin` for the two most common ones. This package's own INCAR
  defaults (`inputs.py`) are deliberately generic VASP defaults, not
  tuned to any one material.
- **Magnetism.** `--ispin 2` (or `--incar ISPIN=2 --incar MAGMOM="..."`)
  wherever your material is magnetic — none of the defaults here assume
  a non-magnetic ground state, but none of them turn on spin polarisation
  automatically either, since that's a materials-specific decision.
- **k-mesh convergence is technique-dependent, not a single number.**
  UV-Vis/EELS (`optical`) and photoemission (`photoemission`) need a
  genuinely converged, usually non-Gamma-only mesh, so `--kpoints "N N N"`
  is **required** for those two `setup` commands — there is deliberately no
  default, because DOS/optical-transition convergence is far more
  k-point-sensitive than a total-energy calculation and a silently
  inherited Gamma-only mesh produces a junk spectrum. `--kpoints gamma` is
  still accepted if you really want it; both warn when given a single
  Gamma point. IR/Raman/NMR/XPS/XAS default to Gamma-only, appropriate
  for the large supercells these techniques typically target — but check
  this assumption for your own supercell size.
- **The `--defect-frac-coords`** you give NMR/XPS/Raman/`spec report`
  should be the defect's own site in fractional coordinates of the
  *defect supercell you're analysing* — not the pristine unit cell's.
  For a vacancy this is simply where the removed atom used to sit; for a
  substitution or interstitial, the site of the substituted/inserted
  atom.
- **Read the module docstring before trusting a technique on a
  genuinely different kind of defect.** Several techniques document
  specific, real limits worth knowing about up front:
  `photoluminescence.py`'s 1D harmonic configuration-coordinate model is
  explicitly known to fail for strongly anharmonic/multi-mode-coupled
  defects (with a cited, published counter-example on this exact CdTe
  system); `xas.py`/`xps.py` need an explicit energy-alignment step
  before comparing two supercells, never a raw position comparison.
