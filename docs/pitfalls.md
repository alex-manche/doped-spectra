# Pitfalls actually hit while developing this package

Moved here from `docs/tutorial.md` so it can be linked directly from the
README without pulling in the whole tutorial. Real problems.

## Known issues

### ISPIN=1 total energies are wrong on one VASP 6.6.0 build

Measured on the VASP 6.6.0 build on BlueBEAR (the build that wrote the
6.6.0 fixtures under `tests/data/`): **every `ISPIN=1` run returns a wrong
total energy, and a wrong stress.** The offset is not a constant; it
depends on the settings:

| Calculation | Error in the ISPIN=1 total energy |
|---|---|
| 64-atom CdTe cell, PBE | +8.76 eV/atom |
| LOPTICS with many empty bands | +64 eV/atom |
| Na metal | −22 eV/atom |

Everything else checked is **identical** to `ISPIN=2`: forces (largest
difference < 1e-4 eV/Å), Born charges (Z\* = ±2.335 either way),
eigenvalues and band gaps, and NMR shieldings (difference < 0.01 ppm).
Rerunning with `ISPIN = 2` and `MAGMOM = N*0.0` gives the right energy.

So what is at risk is anything built from **total energies**: the
configuration-coordinate energies of `spec pl`, a ΔSCF core-level binding
energy taken from final-state (`ICORELEVEL=2`) runs, and defect formation
energies. `spec pl setup` and `spec xps setup --method final_state` warn
when they are about to write `ISPIN=1`. (`spec xps parse` itself reads
the absorber's core *eigenvalue* from those runs, not a ΔSCF energy.)

**The workaround, opt-in:** `--force-ispin2` on any `spec ... setup`, or
`DOPED_SPECTRA_FORCE_ISPIN2=1` in the environment to apply it to every
setup without typing it. From Python, wrap the `generate_*_calculation`
call in `with inputs.force_ispin2(structure): ...`. Every INCAR that would
otherwise run at `ISPIN=1` is written with `ISPIN = 2` and
`MAGMOM = <natoms>*0.0`, except that:

- a `MAGMOM` you set (with `--incar`, or inherited through `--from-json`)
  is kept;
- a structure that carries non-zero site moments gets `ISPIN = 2` but no
  zeroed `MAGMOM`, and a warning to set one (this package does not copy
  site moments into `MAGMOM`);
- an INCAR that is already spin-polarised (hyperfine runs, or an explicit
  `ISPIN=2`) or non-collinear is left alone;
- an explicit `ISPIN=1` is overridden, with a warning;
- an `LCHIMAG` (NMR shielding) INCAR stays at `ISPIN=1`, with a warning:
  `nmr_shielding_incar` refuses `ISPIN=2` for a physics reason (see
  [`nmr_validity.md`](nmr_validity.md)), and the shielding is unaffected.

Several of the 6.6.0 fixtures under `tests/data/` are `ISPIN=1` runs on
this build. For the charged alignment pair and the IR Born-charge run,
`tests/data/README.md` records why what the tests take from them is
unaffected.

## Which VASP binary to run is not a property of the k-mesh

**`vasp_gam` is not the right binary merely because the k-mesh is
Gamma-only.** That inference is the natural one, it is what a submission
script tends to encode, and it is wrong for heavy elements.

`LZORA` — VASP 6.6.0's scalar-relativistic chemical shieldings, which
`spec nmr setup` turns on automatically for any species with **Z ≥ 37**
(`inputs.HEAVY_ELEMENT_Z_THRESHOLD`) — **requires `vasp_std` even at a
single Gamma point.** VASP's own `LZORA` page states the requirement
flatly: *"The tag requires use of vasp_std."* (The usual explanation is
that `vasp_gam` is the build specialised to real wavefunctions at Gamma
while ZORA needs complex arithmetic; the wiki states the requirement
without giving the reason, so treat the mechanism as the likely one and
the requirement as the fact.) Either way it is **a VASP constraint, not
a choice this package makes** — nothing here can relax it.

Which elements: Z ≥ 37 is Rb and heavier, so **Cd (48), Te (52), Nb
(41)** — and this package's own CdTe target — are affected. **Iron is
not**: Z = 26, comfortably below, so an Fe calculation still gets
`vasp_gam` at Gamma. Worth stating because "heavy element" invites the
wrong mental list, and NFPP (Na, Fe, P, O) contains nothing above the
threshold.

**The manifest is the source of truth, not the KPOINTS file.** Every
`spec nmr setup` writes both:

```yaml
provenance:
  vasp_binary: vasp_std
  vasp_binary_reason: "LZORA is set, which 'requires use of vasp_std'
    (VASP wiki), so a single Gamma point does not qualify for vasp_gam here"
```

Read those two fields in a submission script rather than deriving the
binary from the k-mesh. `vasp_binary_reason` exists precisely so that an
unexpected `vasp_std` on a Gamma-only cell can be explained where it is
found, at submission time, instead of being re-derived from the tag
table on a Friday afternoon. (`LSOSHIFT`, the spin-orbit contribution to
a shielding, similarly requires `vasp_ncl`.)

**`LEPSILON` also needs `vasp_std`.** VASP 6.6.0's `vasp_gam` refuses it:
"some linear response routines require a complex shift to obtain stable
convergence" (its error message). Until 2026-10-17 this package sent
Γ-only Born-charge and dielectric runs to `vasp_gam`; 98 prepared
atomic-Raman runs and 16 dielectric runs failed in 20 s on BlueBEAR (job
57850579). It now sends them to `vasp_std`. `vasp_gam` does run `LCALCEPS`.

**The trade-off, if `vasp_gam` really is wanted:**
`nmr_shielding_incar(relativistic="none")` (or `--incar LZORA=False`)
restores exactly the pre-6.6.0 inputs, and with them the `vasp_gam`
dispatch — at the cost of the scalar-relativistic corrections. For light
elements that is a fair trade. **For Cd and Te it is not**: the NMR
shielding of a heavy nucleus depends on those corrections, which is the
whole reason the threshold exists. Use it to reproduce an
already-published calculation that predates 6.6.0, not to make a job
script simpler.

## Warnings you can act on, and warnings you cannot

The CLI hides `FutureWarning`/`DeprecationWarning` raised **outside**
this package — a dependency's migration timetable (monty's `gcd` is
scheduled for 2028) is not something a user of this tool can act on, and
on a real command it appeared several times before the guard message
that actually mattered. Hidden warnings are **counted and reported**:

```
(3 dependency deprecation warnings hidden; --show-all-warnings to see them)
```

Hiding without saying so would be worse than the noise. `--show-all-warnings`
brings them all back and works wherever it is typed, before or after the
subcommand.

Also hidden: a dependency's deprecation notice that was **not raised in
a deprecation category**. setuptools announces `pkg_resources is
deprecated as an API` as a `UserWarning`, deliberately, so that it
survives the interpreter's own default filter on the deprecation family
— which meant the one kind of migration notice most likely to reach you
was the one kind a category-only rule did not catch (it arrived via
galore on every `spec info`). That one is matched on its text, because
the category is precisely what is wrong with it, and only for
`UserWarning`: a `RuntimeWarning` that happens to mention a deprecated
code path is still a runtime problem and is still shown. A dependency's
`UserWarning` that is *not* a deprecation notice — a real complaint
about your data — is shown too.

Kept, always: anything this package raises itself, and any deprecation
attributed to **this** package — that one means *we* are calling
something deprecated, which is ours to fix.

**This is a CLI behaviour only.** `import doped_spectra` installs no
filters and rewrites nothing; a library that edits its consumer's
`warnings` state on import cannot be trusted in a pipeline.

> **Why not `filterwarnings(module="monty.*")`?** Because it does not
> work, and does so silently. `module` matches the file a warning is
> *attributed* to, and `stacklevel` deliberately points that at the
> **caller** — monty's `gcd` FutureWarning arrives labelled with
> whatever called `gcd`, never with a monty path. The filter here is on
> (category, originating file) instead, and
> `tests/test_cli_output.py::test_module_name_filtering_would_not_have_worked`
> pins the reason.

The package's own messages are marked: refusals are framed between rules
under `doped-spectra: refusing to proceed`, warnings are prefixed
`doped-spectra: warning —`, in red and yellow when standard error is a
terminal. Colour is off automatically for a pipe or a redirect, for
`TERM=dumb`, and whenever `NO_COLOR` is set. The message text itself is
reproduced verbatim — never re-wrapped or reworded.

## A guard that runs at parse time cannot save you at setup time

`nmr_validity` refuses `LCHIMAG` on a magnetic system — but it works by
reading occupations and local moments out of a **finished OUTCAR**, so it
can say nothing at all before the calculation runs, which is exactly when
it would save the hours.

Worse, the setup side had a hole of its own. `inputs._BASE` sets **no
`ISPIN`, no `MAGMOM`, no `LDAU*` and no `ENCUT`** — it carries only what a
*technique* needs plus a numerics base, because until `doped` integration
nothing here could know anything about the system's electronic structure.
So `spec nmr setup` on Na₄Fe₃(PO₄)₂(P₂O₇) — 24 high-spin Fe(II), 4
unpaired electrons each (96 μB per 208-atom cell; 3.76 μB projected per Fe
in `tests/data/NFPP_bulk_LEFG_OUTCAR`) — wrote an INCAR with no `ISPIN` line. **VASP defaults to `ISPIN=1`.**
The run completes without error and returns shieldings for a
non-spin-polarised electronic structure that does not exist. That is a
silent wrong answer, not a validity question, and no amount of parse-time
checking prevents it.

The information was never missing, only dropped in transit: the source
calculation's INCAR had `ISPIN = 2` and
`MAGMOM = 32*0.0 24*4.0 32*0.0 120*0.0`, and `doped` keeps it at
`DefectEntry.calculation_metadata["run_metadata"]["defect_incar"]`.

Both halves are now closed on the `doped` route
([`doped_integration.md`](doped_integration.md)):

- **Propagation.** The functional (`GGA`, `METAGGA`), `ISPIN`, `MAGMOM`,
  `NUPDOWN`, `ENCUT`, the `LDAU*` block and `LMAXMIX` are carried over
  from the source calculation,
  below any `--incar` override. Relaxation control, per-technique
  numerics, smearing, output flags and parallelisation are deliberately
  not, each recorded with its reason in a `doped_provenance.yaml`
  sidecar. `NELECT` is resolved from the charge state instead — see
  [below](#electron-count-and-fixed-moment). Hybrid-functional tags **warn** rather
  than being carried or dropped: `LCHIMAG`'s GIPAW response is a
  semilocal implementation and `LEPSILON` refuses hybrids outright, so
  inheriting them silently would misrepresent the level of theory.
- **The guard.** If the source INCAR says `ISPIN=2` with non-zero
  `MAGMOM`, the system is magnetic *on the source calculation's own
  authority* and `spec nmr setup` refuses — no element list, no guessing.
  Only the shielding route: the EFG is a charge-density property and is
  fine on a magnet, hyperfine requires one.

**On the plain `--structure` route none of this is knowable**, and the
guard degrades to a warning that names what it cannot determine. It will
mention d/f-block elements present (group 12 excepted: Zn/Cd/Hg's d10
shell is closed), but explicitly as *not* a determination — low-spin
Fe(II) is diamagnetic, and only the calculation can say. Set
`ISPIN`/`MAGMOM` deliberately there; an explicit `ISPIN` silences it.
(Before this change the warning existed on the `doped` route only, and
the `--structure` route said nothing at all.)

## "The job finished" is not evidence that the job converged

A diverged SCF writes a complete OUTCAR. Every block is there, down to the
`General timing and accounting informations for this job:` footer, and the
total energies look unremarkable. Nine core-hole calculations of one cell
— the same cell, the core hole moved from site to site — came back with
three densities integrating to **2498.4, 1900.6 and 1948.0 electrons
against a nominal `NELECT` of 1668**, and total magnetisations of 0.000,
+2.000, −1.726 and −1.904 μB scattered across the rest. One of the three
diverged runs carried the full timing footer.

Nothing downstream notices. A core-level shift is a difference of two
eigenvalues, and every systematic error it relies on cancelling — the
arbitrary energy zero of a periodic cell, the frozen-core reconstruction,
the functional — only cancels between two calculations describing the
*same electronic state of the same cell*. A shift taken between two
different electronic solutions is not a noisy number; it is a meaningless
one. The same is true of a multiplicity-weighted XAS total, which averages
site spectra on the assumption that they are one system seen from
different absorbers.

`parse_xps_calculation` and `parse_xas_calculation` (VASP directories
only) therefore **refuse** rather than warn, before reading a single
eigenvalue, on two counts:

- **Per calculation.** Does the final density integrate to the `NELECT`
  that run was handed? The reference is in the file's own header, so this
  needs no second calculation to compare with — it covers a single
  `initial_state` directory and a one-site set, and it is the only one of
  the two checks that can see a set where *every* member drifted the same
  way. That set agrees with itself perfectly and is just as wrong.
- **Across a set.** Do the sites agree with each other about that count,
  and about the magnetisation they converged to? An empty `magnetization`
  field is `ISPIN=1`, i.e. *not spin polarised* — not a zero moment — and
  is never compared against one. Three components is a non-collinear run,
  compared as a vector so that a moment which merely rotates is caught too.

The tolerances differ because the quantities do. The electron count is
constrained, and its only honest variation is FFT-grid integration noise:
across every real OUTCAR in `tests/data` that is 2.2e-6 electrons out of
576, 8e-7 out of 564, 1.1e-5 out of 1296, and exactly zero on the
one- and two-electron cells. The default of 1e-2 is three orders of
magnitude looser than the worst of those. The magnetisation is a *result*,
the core hole sits somewhere different in each calculation, and a few
hundredths of a μB of genuine site-to-site variation is evidence of
nothing — so 5e-2 μB, still far below the ≥ 1.7 μB gaps that separated the
real solutions above.

The refusal prints one row per calculation, marks the rows that sit away
from the median when there are enough rows for a median to mean anything,
and names every site sharing a truncated-out representative's directory
rather than whichever one the manifest happened to list first.

If a spread really is physical, say so deliberately:
`electron_count_tol_e` / `magnetisation_tol_mu_b` on either parse
function, or `--electron-count-tol` / `--magnetisation-tol` on
`spec xps parse` and `spec xas parse`. FEFF and GPAW directories have no
OUTCAR and are unaffected.

## VASP exits 0 at NELM

VASP stops at NELM electronic steps whether or not the SCF met EDIFF. It
then writes its outputs and exits normally. Slurm says COMPLETED. The
forces, dielectric tensors, Born charges, EFGs, hyperfine tensors, core
levels and optical data in those outputs belong to an unfinished density.

This happened. The NFPP IR local-mode array (BlueBEAR job 58424556,
`studies/2026-10-21_nfpp_irloc` on BlueBEAR) ran 126 displacement statics. 123 of
them ended at NELM = 200, with a last energy change of 1e-6 to 5e-3 eV
against EDIFF 1e-8. A Hessian built from those forces is noise. Nothing
said so: the only hint would have been an imaginary mode, after the fact.

So every parser now checks each VASP run before it reads it, and refuses
one whose SCF stopped at NELM:

- `spec ir parse`, `spec ir mlip-data`, `spec ir mlip-validate`
- `spec raman setup` (the IR modes it reads) and `spec raman parse`
- `spec nmr parse`, `spec xps parse`, `spec xas parse`
- `spec optical parse` and `spec optical das`, `spec tas parse`
- `spec xrd sample`, `spec sample` and `spec report`
- `--alignment-from-outcars`

The refusal names each run, its steps and NELM, and its last energy
change against EDIFF.

How it decides, in `doped_spectra/_convergence.py`:

- VASP stops a loop before NELM only when it has converged. So fewer steps
  than NELM is converged.
- A loop that ran all NELM steps is converged only if its last step met
  EDIFF anyway: |dE| and |d eps| below EDIFF.
- The steps come from `OSZICAR`, judged against NELM and EDIFF in the
  `INCAR` beside it. Without an OSZICAR, from `vasprun.xml`, then from the
  `OUTCAR`, each judged against its own recorded settings.
- Every loop counts: each ionic step of an IBRION = 5/6 run, and each
  linear-response loop of a LEPSILON run.
- A directory with none of these files cannot be checked, and is read as
  before.

Two cases are not refused:

- **NELM = 1.** One step was asked for, so it is not an SCF. This is the
  second stage of a two-stage optical run (ISTART = 1, ALGO = Exact,
  NELM = 1). It is also a hyperfine run set up with `post_scf=True`
  (ISTART = 1, NELM = 1). Such a step is only as good as the ground state
  it read. When
  that ground state ran in the same directory and was kept as
  `OSZICAR.stage1` (with `INCAR.stage1`), it is checked like any run.
- **The earlier ionic steps of a relaxation**, where only the last is
  read: the stresses `spec xrd sample` takes from fixed-cell relaxations.
  For training data, `spec ir mlip-data` drops a relaxation's ionic steps
  that hit NELM and counts them in the manifest
  (`dropped_unconverged_scf`). The steps after them are kept.

To read unconverged runs anyway, pass `--allow-unconverged`
(`allow_unconverged=True` in Python). It warns, and lists every run it let
through under `scf_convergence` in the output's metadata.

FEFF has the same trap: it writes `xmu.dat` after an SCF that ran out of
iterations and exits 0. `spec xas parse` reads each FEFF site's log and
refuses such a site the same way, under the same flag
([backends.md](backends.md), "Parsing reads each site's FEFF log").

Better: check OSZICAR as the first runs of an array finish, before the
rest run. A job script can exit 1 when a run reaches NELM, so that Slurm
says FAILED. For a cell that will not converge, find an SCF recipe on one
run first. The NFPP defect cells converged from scratch only with
ALGO = All.

## DFPT Born charges on a charged supercell

`LEPSILON` with a charged defect supercell relies on a compensating
jellium background whose interaction with the lattice response is not
well defined, so the Born effective charges it returns are **not the
physical ones** — and they look perfectly reasonable. Compute IR/Raman
intensities on the neutral defect (or the pristine cell) and state the
approximation.

This was documented and unenforceable for most of the package's life,
because nothing here knew a supercell's charge state. Driving setup from
a `doped` `DefectEntry` supplies it, and `spec ir setup --from-json ...`
now **refuses** a charged entry (`--allow-charged` overrides) — see
[`docs/doped_integration.md`](doped_integration.md). On the plain
`--structure` route the charge is still unknown at setup.

At **parse** time it is no longer uncheckable, on any route. `Σ_a Z*_a = 0`
follows from translational invariance — translating every ion rigidly
creates no dipole. In a charged cell that argument fails, because the
jellium does not translate with the ions: the total force on
ions+electrons in a uniform field is `q·E`, so the sum lands near the
cell's net charge instead of zero. It is an integer-scale signal, not a
precision one, and `gamma_point_ir_spectrum` records it as
`metadata["born_charge_sum"]` on every path and warns past 0.25 e. On a
neutral cell it is noise (this repo's real CdTe fixture gives 1.3 × 10⁻¹⁴).

## Charged-cell IR: what you can still do

The two ingredients of an IR spectrum do not have the same standing.
Eigenvectors come from **force constants** — derivatives of forces, which
are perfectly well defined in a charged periodic cell. Born charges come
from the **dielectric response**, which is not. Nothing physical requires
both to come from the same calculation:

```bash
# modes from the charged cell, Z* and eps_inf from a neutral reference
spec ir parse --dir vCd-2/ir --born-from vCd-2/ir_neutral_Z
```

**The donor to use is not an independently relaxed neutral defect.** Z\*
depends on the geometry *and* on the occupation. The occupation is what
you cannot have; the geometry you can keep. So run the donor as a
**single-point LEPSILON on the charged cell's own POSCAR**, with `NELECT`
set to the neutral electron count and no relaxation — one error instead of
two. As a side effect the cells then match exactly, and the compatibility
check below never has to exercise its tolerance.

`--born-from` **refuses** a donor whose atom count, species sequence or
lattice differs, because Born charges are applied per atom by index and a
silent ordering mismatch gives plausible, wrong intensities. The lattice
is compared component by component, not on a/b/c/angles: Z\* tensors are
Cartesian, so a merely rotated donor cell would hand over correctly
indexed but wrongly oriented tensors. Displaced atoms only warn — two
charge states must differ there — and the warning names a candidate
permutation if one looks likely.

What the result is good for: **identifying modes** — which lines appear,
at what frequency, which are IR-active. Intensity is `|Σ_a Z*_a · X_j,a|²`,
so a delocalised host-like mode samples bulk Z\* that are the same in
either charge state and comes out sound, while a mode localised on the
defect puts the Z\* error and the mode weight on the same atoms, where
they multiply. Do not quote intensity ratios between defect lines. With
`--nac`, the borrowed `eps_inf` means any LO-TO splitting taken from the
Phonopy object downstream inherits the approximation too — it is not only
an intensity question.

One thing to check in the donor's own OUTCAR: at a relaxed *charged*
geometry, the neutral system sits in a diabatic configuration. It can
converge poorly, or to fractional occupations. That is visible in the
output and is not something this package can guess at — look.

## A hybrid Hessian is only as good as the seam between its sources

`--fill bulk` puts DFT force constants next to bulk ones
([`techniques.md`](techniques.md#a-hybrid-hessian-dft-near-the-defect-bulk-or-a-potential-elsewhere)).
Where the two meet, they have to describe the same crystal.

- **Run the bulk with the defect's settings.** Functional, U, ENCUT,
  PREC and the lattice parameter must match the displacement runs. A
  mismatch does not fail anything; it shows up as a large sum-rule
  correction on the atoms outside R, and as DFT rows far from the bulk
  rows at the edge of R. `spec ir parse` prints the outermost displaced
  atom's difference. It should be a few per cent. A lattice that differs
  by more than about 0.5% is refused outright.
- **A smaller bulk cell aliases.** A periodic cell's force constant is
  summed over the periodic images of the pair, so it describes one pair
  only below half the cell's smallest width. Past that, it is refused.
  For NFPP's 104-atom cell (6.49 × 10.61 × 18.0 Å) that leaves pairs
  within 3.24 Å, about the first shell.
- **Symmetry decides what the bulk costs.** At the default `--symprec
  1e-5` the relaxed 208-atom NFPP bulk keeps 2 of its 8 symmetry
  operations, and Phonopy writes 624 displacements instead of 156. For a
  bulk cell, `spec ir setup --symprec 0.01` finds them. For a defect
  cell keep the default: a looser tolerance imposes symmetries the relaxed
  defect only nearly has.
- **doped's "Wigner-Seitz radius" is half the *largest* width.**
  `doped.utils.parsing.get_wigner_seitz_radius` is documented as "the
  maximum radius of a sphere fitting inside the cell" but returns
  `max(widths) / 2`: 10 Å for a 5 × 10 × 20 Å cell, where the largest
  sphere that fits has radius 2.5 Å. A cubic cell is unaffected. The
  aliasing rule above needs the smallest width, so `hessian.py` computes
  it itself (`perpendicular_widths`). doped's own
  `check_atom_mapping_far_from_defect`, which the bulk filler also runs,
  uses that radius to decide which atoms are far from the defect, and so
  looks at fewer of them in a non-cubic cell.

## Raman from atomic tensors: what can go quietly wrong

`spec raman parse --ir-dir` builds every mode's Raman tensor from
d(eps)/du ([`techniques.md`](techniques.md#raman-for-every-mode-from-the-ir-displacement-runs)).

- **A displacement too small for eps.** Moving one atom of a 64-atom cell
  by 0.01 Å changes a cell-averaged eps by little. If that change is not
  well above the SCF noise, the tensors are noise and the spectrum still
  looks like one. The parse bounds the noise from the runs' own ± pairs
  and warns below a signal-to-noise of 3. The defaults, 0.01 Å and
  EDIFF = 1e-6 on these statics, come from a measurement on 64-atom CdTe
  (`docs/techniques.md`): LEPSILON's dε/du stands 68 times above the
  noise there, and 2,420 times at `--incar EDIFF=1e-8`, at 1.7 times the
  compute. LCALCEPS below 0.02 Å warns at setup.
- **Bulk tensors from other settings or another k-sampling.** The bulk
  tensors and the defect runs meet at the edge of R, like the bulk and
  DFT force constants. A primitive cell on a dense mesh against a Γ-only
  defect cell is a mismatch of this kind. It shows in the sum rule; the
  cleanest bulk tensors for a Γ-only defect cell are the same supercell's,
  also Γ-only, which costs 2 runs for CdTe by symmetry.
- **The projection only sees what the bulk has.** A dimer, a defect site
  or a newly active zone-boundary mode has no weight in the bulk's Γ
  modes, and those are exactly the lines that identify a defect. They are
  listed as not described, and left out, rather than drawn small. Where
  the bulk's Γ optical modes are close in frequency to its folded ones, a
  defect mixes them, and in a small cell little or nothing may be
  described at all.
- **Per-mode Raman is still cheaper for a few modes.** Six dielectric runs
  per displaced atom against two per mode: for fewer than 3 × (displaced
  atoms) modes, select them and run per mode.

## An interatomic potential that looks fine and is not

`--fill mlip` takes the far field from a potential
([`techniques.md`](techniques.md#the-mlip-filler-a-potential-for-the-far-field)).
Most of what goes wrong gives a spectrum that looks normal.

- **Forces that are not the energy's gradient.** Some universal models
  predict forces directly. Their force constants are not symmetric, and
  their phonons are poor, often imaginary (Loew et al.,
  arXiv:2412.16551). The guard measures that symmetry and refuses them. It
  does not compare forces with −dE/dx: float32 energies round enough to
  fail such a test on a 216-atom cell while the float32 force constants
  are right to 0.015 cm⁻¹ (MACE-MPA-0 on CdTe).
- **A universal potential need not know the defect.** Relaxed with
  MACE-MPA-0, v_Cd(0)'s Te–Te dimer opens from 2.83 Å to 4.10 Å, the
  vacancy's bulk-like shape. Its force constants away from the defect are
  close to DFT's (1.5 cm⁻¹ on average, bulk CdTe); keep the defect itself
  inside R, where the DFT rows are, or fine-tune.
- **The DFT geometry is not the potential's minimum.** Its force
  constants are taken there anyway, to match the DFT rows. The parse
  warns above 0.05 eV/Å of residual force. `--mlip-relax` says how far
  the potential's minimum is.
- **Validating on the training data.** Fine-tuning on the
  `--displace-within` statics and then validating on them proves nothing.
  Keep the validation runs out of `spec ir mlip-data`. With
  `<model>.training.yaml` next to the model, `mlip-validate` checks this by
  hash and fails the gate on any overlap.
- **One charge state per potential.** A potential cannot tell v_Cd(0)
  from v_Cd(−2) with the same atoms. Training data mixing charge states
  is refused, and a model with its training record is refused on another
  charge state. A foundation model has no record, so nothing checks it.
- **ISPIN = 1 energies of VASP 6.6.0.** On one build they are wrong
  (Known issues, above): the 64-atom CdTe statics in `tests/data` report a
  total energy of +409.1 eV. A potential trained on them learns the
  error, so `spec ir mlip-data` refuses them. The forces are right, but
  the training uses energies too.
- **The licence travels with the weights.** A model fine-tuned from
  MACE-OMAT-0 or a multihead MACE model is under the Academic Software
  License, not MIT ([`licence.md`](licence.md)). The model record keeps
  the licence; a file it does not know is `unknown`.

## A sample spectrum is a sum of independent defects

`spec sample` adds each defect's excess at its concentration
([`techniques.md`](techniques.md#spectra-at-real-defect-concentrations)).
What it cannot see:

- **A supercell result past its own concentration.** Above one defect per
  supercell volume the sample is denser than the calculation; that is
  refused. Below it, the excess is the dilute-limit slope only if the
  supercell is in the linear regime, which two supercell sizes
  (`larger_dirs`) test. IR at Γ is the hard case: two cells sample the
  host's dispersion at different wavevectors.
- **Defects that meet.** The sum treats each defect as alone. When the
  perturbed regions overlap (probability above 0.05) it warns; pairs and
  complexes are other defects, with calculations of their own.
- **The wrong configuration.** doped may hold a metastable configuration
  of a charge state within a few kT of the ground state. The file must say
  which one each spectrum is; doped's configurations listed as separate
  defects (CdTe's `Te_i_Td_Te2.83_a` and `_b`) are not caught, and each
  needs its own entry.
- **The host absorbing everything.** Inside the reststrahlen band bulk
  CdTe absorbs 4.6×10⁴ cm⁻¹ at the TO line; a dilute defect's change there is
  not a transmission measurement at all. The visibility table reports the
  ratio; whether it can be measured is the detection limit's to say, and
  none is assumed.
- **A concentration given twice.** A `concentration` in the file beats
  doped's for that defect; both are recorded.
- **NMR shifts between two cells.** Each cell adds its own G=0 constant to
  every shielding. Against a separate bulk the two need not agree: 369 ppm
  apart for bulk CdTe and v_Cd(0) here. `nmr_shifts` warns with the
  offset and the sample records it; shifts within one cell (internal
  referencing) do not carry it.

## Diffraction from a defect supercell, and the stress of a charged one

- **A defect supercell's pattern is not a sample's.** Its superlattice
  reflections come from a periodic array of defects at 10²⁰ cm⁻³; a real
  sample has neither the order nor the density. `spec xrd pattern` refuses
  one when `--bulk-structure` shows it is one; without that it cannot
  tell, so give it.
- **The stress of a charged cell is not a pressure.** It depends on the
  compensating background (Bruneval et al., PRB 91, 024107 (2015)), so the
  elastic dipole of a charged defect is refused by default. doped often
  puts most of a defect in a charged state, so `--allow-charged` is needed
  more often than it is safe; the record says so.
- **An ISPIN = 1 stress of the VASP 6.6.0 build is wrong.** Every CdTe
  fixture here prints about 2,144 kB at ISPIN = 1. The elastic dipole
  refuses such runs; the difference of two of them is not to be trusted
  either.
- **Which way VASP prints stress** decides the sign of every lattice shift.
  It is measured, not read (`xrd.measure_stress_sign`): VASP 6.6.0 prints
  pressure, compressive positive, so the standard stress is −1 times the
  print (`xrd.VASP_STRESS_SIGN`).

## Potential alignment on a charged supercell

Every VASP calculation fixes its own electrostatic zero. Two supercells
therefore put their eigenvalues on two different scales, and anything
built by subtracting one calculation's one-electron energy from
another's — an XAS edge position, a cross-supercell core-level shift —
carries that offset on top of the physics.

**The number you want is not the number the correction schemes report.**
FNV and Kumagai both posit, far from the defect:

    V_def(r) − V_bulk(r) = V_model(r) + V_short(r) + C ,   V_short → 0

and read `C` off as a far-field average. `C` is the alignment constant:
the displacement of the charged cell's energy zero. The finite-size
*energy* correction is `E_Madelung + q·C`, and it repairs a formation
energy. A spectrum wants `C`, in eV, subtracted from one-electron
energies. It never wants `q·C`.

So `doped_spectra.charge` never reads `DefectEntry.corrections` — a flat
dict of scalar energies that sums the two together and cannot be
un-summed. It reads `corrections_metadata`, which keeps them apart
(`mean_alignments` for FNV, `average_potential_diff` for Kumagai's eFNV).

### The charge chooses the method; you do not

Averaging raw `V_def − V_bulk` out of two OUTCARs gives `C + ⟨V_model⟩`,
not `C`. The extra term is the image-charge potential: not small, and
dependent on the size and shape of the supercell. At `q = 0` it vanishes
identically and the two coincide.

| | route | why |
|---|---|---|
| `q = 0` | far field of two OUTCARs | exact there, and the only one available — `doped` skips finite-size corrections for neutral defects |
| `q ≠ 0` | `corrections_metadata`, or a value you supply | the OUTCAR route **refuses**, naming the decomposition |

```bash
# neutral: compute C from a run of each cell that is not the core-level run
spec xps parse --dir vCd0/xps --reference bulk/xps \
    --alignment-from-outcars vCd0/efg/OUTCAR bulk/efg/OUTCAR \
    --defect-frac-coords 0 0 0 --structure vCd0_CONTCAR

# charged: from a charge-corrected doped entry, or by hand
spec xps parse --dir vCd-2/xps --reference bulk/xps \
    --alignment-from-entry defects.json v_Cd_-2
spec xps parse --dir vCd-2/xps --reference bulk/xps --alignment -0.31
```

This package will not re-implement the Ewald sum that computing
`V_model` would need. On a charged cell with no `corrections_metadata`,
it refuses and asks for the number. (The eFNV plateau check below calls
pydefect's own Ewald sum at a few dozen sites of an entry that already
has its correction, and checks it against the values pydefect stored
before using it.)

The two OUTCARs are not the XPS or XAS runs' own. VASP leaves the
"average (electrostatic) potential at core" block out of an `ICORELEVEL`
run, complete or not, in every version seen (5.3.5 to 6.6.0; 261 core-level
OUTCARs in the group's store and none has it), so the route reads another run of each cell at the
same geometry: its EFG (`LEFG`) or NMR run, or a plain static. Handed a
core-level OUTCAR it refuses and says so. NFPP's tier 1 took every
neutral alignment from the cells' EFG runs for this reason.

### Two alignments are never additive

Both are the same quantity by different routes, so applying both doubles
it. `xas.align_spectra` and the CLI both **refuse** a spectrum that
already records `alignment_shift_eV`, rather than documenting the hazard.
And `require_aligned` stops warning and starts **raising** when the
spectrum records a non-zero `cell_charge`: the artefact is of order a
volt while the shifts being compared are of order 0.1 eV, so that overlay
is not noisy, it is wrong.

### How far to trust the number

`C` comes with **two** error bars, and which one you read matters:

| key | what it is | on the charged pair |
|---|---|---|
| `alignment_spread_sem_eV` | standard error of the mean | 3.0 meV (20% of `C`) |
| `alignment_spread_sd_eV` | scatter of the individual estimates | 17.1 meV (116% of `C`) |
| `alignment_spread_basis` | what that scatter is *over* | "33 individual site potentials…" |

**The two standard deviations are not comparable between schemes**, which
is why the basis is recorded next to them. FNV disperses over planar
averages, each already smoothed over a whole grid plane; eFNV disperses
over individual site potentials, which keep the atomic-scale fluctuation
the planar average has absorbed. The archived FNV entry reads 5.6 meV and
this pair 17.1 meV, and that is a difference of *population*, not of cell
quality. Giving both numbers the same name and the same unit makes that
easy to miss, so the basis says it outright. The standard **errors** are
comparable — each is an uncertainty on `C` — which is why the warning
runs on those.

The standard error assumes the far-field sites are independent samples.
They are not: the residual varies systematically with distance from the
defect, because the model potential does not follow the real one exactly
— across this pair's far field the site potential climbs from 0.118 to
0.209 V between 7.1 and 11.3 Å. Thirty-three correlated sites are not
thirty-three measurements, so the standard error is **optimistic** and
the standard deviation **pessimistic**. The honest answer is between
them, which is why the ~10 meV quoted below is right and neither bar says
it alone.

(`doped` records one estimate per scheme, but not the same statistic — a
standard deviation for FNV, a standard error for eFNV. Each branch here
derives the missing one from metadata that is already present.)

That is the check worth reading, because it compares the number against
its own uncertainty rather than against a guessed range: `C` is a constant
offset by construction, so a scatter comparable to `C` itself means the
far field is not flat — the supercell is too small, or the sampling region
reaches into the defect. The real neutral v_Cd/bulk pair shipped here
scatters by 53% of its own `C`, and says so: a 2×2×2 CdTe cell is small
enough that the vacancy's potential has not decayed by the cell boundary.

A **small** `C` is not a warning sign. It is the residual left after the
model potential is subtracted, so it shrinks as the correction scheme
works better — the real v_Cd(−2) fixture gives 27 meV. Only a value
indistinguishable from exactly zero is flagged, and that means a field
that was never computed. The magnitude bounds that remain are upper ones.

### No plateau at all (eFNV)

Both error bars measure how far the far-field sites disagree with one
another. Neither sees sites that agree with one another on a potential
that never flattens. Y2Ti2O5S2's S interstitial at q = +6
(`tests/data/Y2Ti2O5S2_efnv`, 199 atoms, HSE) is one: doped averages the
11 sites beyond its 11.42 Å defect region, with a standard error of 11%
of `C`, and the correction is +0.67 eV at a 5 Å region, −2.13 eV at
11.42 Å, moving steadily in between. Neither is a measurement. The 2023
analysis of the same runs, which doped reproduces with a 5 Å region,
differs from doped 3.2.1's default by up to 2.6 eV for that reason.

So the eFNV route also computes `C` with the defect region 1.5 Å smaller
and records the move as `alignment_plateau_shift_eV`. It warns when the
correction (`q·C`) moves by more than 0.1 eV and by more than three
standard errors of `C`:

| | correction move | standard errors | |
|---|---|---|---|
| Y2Ti2O5S2 S_i, q = +6 | +1.07 eV | 3.1 | warns |
| Y2Ti2O5S2 S_i, q = +2 | +0.011 eV | 0.6 | |
| Y2Ti2O5S2 V_S, q = +2 | −0.013 eV | 2.4 | |
| CdTe v_Cd, q = −2 | +0.011 eV | 1.9 | |

Across the 61 charged Y2Ti2O5S2 entries (doped's own recomputes at 10 Å,
BlueBEAR job 62029364) the rule fires on 11 of the 18 S interstitials at
q = +4…+6 and on none of the 30 other S interstitial states or the 13
vacancies. The margin in standard errors is thin on the q = +6 case,
because doped's standard error grows with the scatter a missing plateau
produces.

The sites a smaller region adds need their point-charge potential, which
pydefect stores only for the sites it averaged. It comes from pydefect's
own Ewald sum on the entry's supercells and dielectric, called as doped
calls it. Before it is used, every site must pair with pydefect's by
distance and the stored far-field values must come back to 1e-4 V (the
real records give 4e-7 V). Short of that — an entry without its
structures, another dielectric, a cell that is not the one doped used —
the check does not run and the key is `null`. It takes about 3 s on 199
atoms.

### How well a 64-atom cell knows its own alignment: about 10 meV

This is a supercell-size criterion, and it binds harder than energy
convergence does. Three independent diagnostics on the CdTe fixtures here
all land in the same place:

| diagnostic | value |
|---|---|
| far-field site scatter, neutral v_Cd/bulk pair | 53% of its own `C` |
| eFNV standard error, charged pair | 20% of `C` (3.0 meV on 14.8) |
| eFNV site standard deviation, same pair | 116% of `C` (17.1 meV) — no plateau at the atomic scale |
| eFNV against FNV, same charged pair | 7.2 meV apart |

A standard deviation exceeding `C` says the far-field residual has no
plateau at the atomic scale in a cell this size. The honest bar is
between the two, because the sites are correlated — what is wanted is an
effective *N*, neither 33 nor 1 — and that is where the number below
comes from.

So in a 64-atom supercell the potential alignment is known to **roughly
ten meV**, and no amount of SCF convergence improves that — the limit is
that the defect's potential has not decayed by the cell boundary, not
that the electronic structure is under-converged.

What that means in practice: 10 meV is comfortably below an XPS chemical
shift of a few tenths of an eV, so cross-supercell core-level shifts on a
cell this size are fine. It is *not* below a line you intend to quote at
meV resolution. If you need that, the supercell has to grow — and grow for
this reason, which is a different and usually more demanding criterion
than the one you converged `ENCUT` and the k-mesh against.

### Signs: the two libraries disagree, and it matters

`doped` negates VASP's core potentials
(`doped.utils.parsing.get_core_potentials_from_outcar`), which is why
pydefect's eFNV energy term is `−average_potential_diff · q` while
pymatgen's FNV is `+mean_alignments · q`. Both energies are right, so the
two potential quantities have opposite signs. `charge.py` puts everything
back in VASP's own un-negated convention — the one
`xas.core_level_shift_from_outcar` already reads — and a test pins that
against a real OUTCAR, because a sign error here moves every spectrum by
twice the right amount in the wrong direction without breaking anything
visible.

### Photoemission is immune, except under `--no-align`

`photoemission parse` subtracts each calculation's own `E_F`, and the DOS
grid and `E_F` come from the same vasprun and carry the same offset — so
`E − E_F` is invariant under it and there is deliberately no
`--alignment` flag there. Under `--no-align` nothing subtracts anything
and the caveat above applies in full.

A separate caveat, not an alignment problem and not fixed by any of this:
in a charged supercell VASP's `E_F` sits in the partly occupied defect
level, so a Fermi-referenced spectrum of a charged cell is on a
well-defined scale that is **not** the bulk's. Look at where `E_F` landed
before reading such a spectrum against a bulk one.

## A hybrid structure probed by a semilocal route

`spec ... setup --from-json` **refuses** `nmr` (shielding), `ir` and
`raman` when the entry was parsed from a hybrid calculation.
`--allow-mixed-theory` overrides it.

The reason is not bookkeeping. A structure relaxed with a hybrid is not
the same structure a semilocal functional would have produced, and for a
polaron the distortion that localises the carrier is precisely what the
functional decides. Probing that geometry with a semilocal route gives a
spectrum of a state *neither* functional predicts — and it comes back
looking entirely normal, which is what makes it worth a refusal rather
than a warning.

**Which routes have no hybrid implementation**, each checked against VASP's
own restrictions rather than assumed:

| technique | why |
|---|---|
| NMR **shielding** | `LCHIMAG`'s GIPAW linear response is a semilocal implementation; `inputs.nmr_shielding_incar` rejects `LHFCALC` for the same reason |
| IR | Born charges need `LEPSILON`, and DFPT does not support HF or hybrid functionals |
| Raman | the same `LEPSILON` response, on 6N displacements instead of one cell |

**And which are deliberately not guarded.** NMR **hyperfine** *allows*
hybrids on purpose — they are the usual choice in the paramagnetic-NMR
literature and the functional changes the answer, so `nmr_hyperfine_incar`
accepts `LHFCALC`. NMR **EFG** is a ground-state charge-density property
with no linear response involved. XPS, XAS, optical, photoemission and PL
have no hybrid restriction at all. For those, the existing warning that
the hybrid tags were not carried over is the right response: the route is
valid, only the level of theory differs.

**What to do instead** is in the refusal itself. `LCALCEPS` (finite field)
is the hybrid-compatible route to the Born charges: several times the cost
of one DFPT run, which is affordable for IR's single `born_charges/`
calculation — the displacements need no dielectric response at all — and
usually prohibitive for Raman's 6N of them. **For Raman, LCALCEPS at
small displacements is mostly noise**: on 64-atom CdTe at 0.01 and 0.02 Å
its dε/du had a signal-to-noise of 1.1 and 3.4, against 2,400 for
LEPSILON, and came out 7% lower (`docs/techniques.md`). Otherwise re-relax with the
functional you intend to probe with, and report both.

**The reverse direction — a hybrid probe on a semilocal structure — is not
refused**, and the asymmetry is deliberate. There, the structure is a
fixed input and nothing silently re-decides it; "hybrid property at a
semilocal geometry" is standard, visible practice. Where the *route* has
no hybrid implementation it is an error for a different reason, and one
VASP itself would raise: `nmr_shielding_incar` and `born_charges_incar`
both reject `LHFCALC` in `user_incar_settings`.

**Detection has the same blind spot as the charge guard.** It reads the
source calculation's INCAR, which `doped` stores only for entries **parsed
from finished output**. A generated entry carries no INCAR, and the
`--structure` route has no entry at all — on either, a hybrid source is
invisible and nothing fires.

## Electron count and fixed moment

**A charged cell is `NELECT`, nothing else.** VASP is told the charge
state by the electron count alone; leave `NELECT` out and the run is the
*neutral* defect, which converges without complaint. Before this change
the `doped` route never wrote it — `NELECT` sat in the "not propagated"
table and nothing else computed it — so every calculation set up from a
charged entry ran neutral. It is now resolved per calculation
([`doped_integration.md`](doped_integration.md) has the order); a charged
entry with neither a source `NELECT` nor `--potcar` is **refused**, and a
source `NELECT` that disagrees with neutral(POTCAR) − q is refused too:
that source ran at another charge state than its entry claims, so its
structure and energy belong to another defect.

**`NUPDOWN` has to fit `NELECT`.** With a fixed moment VASP puts
(NELECT ± NUPDOWN)/2 electrons in the two spin channels; with different
parities those are half-integers and VASP runs anyway, half-filling a
band in each channel. Such a combination is now refused, wherever it
comes from — typically a `NUPDOWN` inherited from a calculation with
another electron count. Separately, `doped`'s own INCARs set
`NUPDOWN` = 0 or 1 from the electron-count parity. On a non-magnetic host
that is harmless; on a ferromagnet it pins the total moment near zero and
can quench the local moments, so the *source* calculation describes a
collapsed magnetic state and every spectrum set up from it inherits that.
An inherited `NUPDOWN` far from the inherited `MAGMOM` total now warns;
check the source's converged moments (`magnetization (x)` in its OUTCAR).

**Core holes change the count.** `ICORELEVEL=2` raises the absorber's
`ZVAL` by `CLZ`, and VASP's *default* `NELECT` is the sum over those raised
`ZVAL`s — visible in `tests/data/CdTe_bulk_XAS_TeK_OUTCAR` (VASP 6.6.0, no
`NELECT` in its INCAR): `ZVAL = 12.00 6.00 7.00`, `NELECT = 577` for a
576-electron cell. That is the XCH state (excited electron in the
conduction band). Two consequences:

- **An explicit `NELECT` replaces that default, `CLZ` included** — VASP
  staff, on the VASP forum ("Core-level calculation in charged
  supercell", 18 June 2026): "NELECT in the INCAR takes precedence over
  this automatic adjustment […] VASP will not add the +1 on top of your
  manual value". So a charged cell's XCH run is written as
  `NELECT = ground + CLZ`, and FCH (excited electron removed, background
  compensates) as `NELECT = ground`, "the value as it was used without
  ICORELEVEL=2" (VASP wiki, *Supercell core-hole calculations*). On these
  routes a `NELECT` you pass is read as the **ground-state** count and the
  core-hole count is derived from it. Earlier versions wrote FCH as
  `neutral − CLZ`: one electron short, a core hole *and* a valence hole.
- **XCH flips the parity**, so a ground-state `NUPDOWN` cannot be met.
  Which spin channel the excited electron enters is a physical choice
  (the two final states differ), so it is asked for: `--incar
  NUPDOWN=m+1` or `NUPDOWN=m-1`. FCH keeps the ground count, and the
  ground `NUPDOWN` with it.

## Per-species and per-atom INCAR tags under a core-hole split

`xps setup --method final_state` (and `xas setup`, which it reuses) writes
a POSCAR where the absorbing atom is **split out into its own species
block** — `Nb Nb O Li / 63 1 160 1` for what came in as `Nb O Li / 64 160
1`. That is what lets VASP put the core hole on one atom, and it has two
consequences for anything you passed with `--incar`:

- **Per-species tags** (`LDAUL`, `LDAUU`, `LDAUJ`, `ROPT`) need one value
  per species, and there is now one more species. Written unchanged,
  `LDAUU = 4.0 0.0 0.0` leaves the absorber's own block with **no Hubbard
  U** — on the very atom the calculation exists to describe.
- **Per-atom tags** (`MAGMOM`, `M_CONSTR`) are in POSCAR order, and the
  split reorders the atoms. Written unchanged, the moments land on
  different atoms, differently in every site directory.

Both are rewritten for you: the absorbed species' entry is duplicated,
and per-atom values are permuted through the same reordering the POSCAR
got. A list-valued tag that is neither — or whose kind cannot be told
from its length, which happens when a cell has as many species as atoms —
**raises, naming the tag**, rather than being written as-is. A tag
describing a cell that no longer exists is exactly the kind of plausible,
wrong input this package refuses to produce.

Scalars are untouched, so `--incar ENCUT=520` needs no thought.

## Photoluminescence: a run that finishes in the wrong state

`spec pl` combines several calculations into one lineshape
([`techniques.md`](techniques.md#pl-from-four-points-lumabis-method-on-vasp)).
Most of what can go wrong produces no error from VASP. What is enforced,
and with which flag it can be overridden, is said for each.

### ΔSCF converges, exits 0, and is in another state

Constrained occupations (`ISMEAR = -2`, `FERWE`/`FERDO`) fix how many
electrons each band *slot* holds. They do not fix which orbital sits in
the slot. If the orbitals reorder, the run converges to another state with
the occupations it was given.

- **Versions.** The VASP wiki says `LDIAG = .FALSE.` did not preserve the
  order between ionic steps from 5.4.1 to 6.4. Xiong & Hautier
  (arXiv:2505.04748, HSE06) found 6.2.1 dropping the constraint during a
  relaxation, and 6.4.2/6.4.3 not converging. **6.6.0, this project's
  build, has not been tested**: run the NV⁻ pilot before any series.
- **Enforced at parse** (`dscf.parse_dscf_calculation`), and already
  before the statics are written: the occupations VASP printed equal the
  ones asked for at every ionic step; a static and the relaxation agree
  within 2 meV at the same geometry; the constrained orbitals keep their
  atomic character between A_g* and A_e* (cosine similarity ≥ 0.8, a
  provisional threshold). `--allow-state-mismatch` reads on and records
  what failed.
- **Reported, not refused:** eigenvalues out of index order near the
  changed bands, and any occupied level above an empty one that the
  excitation did not make. The excitation itself always makes one such
  pair; that one is expected.
- **A degenerate level.** "HOMO → LUMO" is refused when either level is
  degenerate (the e levels of NV⁻): which orbital is emptied is your
  choice, and the excited state will be Jahn-Teller active, so run it
  without symmetry.
- **The optional check** (`--stage check`): sort the orbitals by
  eigenvalue, give the occupations in that order, restart with
  `LDIAG = .TRUE.`. A run already converged at its first step confirms
  the state. Its WAVECAR reordering has never seen a WAVECAR from VASP.

### NBANDS changed under FERWE/FERDO

VASP may raise NBANDS to suit the parallel layout. With fixed occupations
the count of FERWE entries then no longer matches and VASP stops, printing
the NBANDS it used. Run on a number of MPI ranks (and NPAR) that divides
the NBANDS in the INCAR; the manifest says which. The parse compares the
NBANDS VASP used with the one written and refuses a difference, since the
occupations were written band by band.

### ISTART = 1 with no WAVECAR starts from scratch, silently

Every constrained run restarts from a WAVECAR. Without it VASP begins from
random orbitals and says nothing, and the occupations then land on
whatever orbitals come out. Setup copies the WAVECAR when it is there and
writes `NOT PRESENT` into the manifest when it is not; the job script must
test for a non-empty WAVECAR before it starts VASP. The copy is a copy,
not a link: these runs write their own WAVECAR, and through a link they
would overwrite the ground state's.

### Hybrid-functional ΔSCF

Allowed, recorded, never defaulted. A hybrid in the ground-state INCAR is
inherited by the constrained runs, with a warning: Xiong & Hautier found
wrong states with HSE06 on every VASP 6 version they tried, and reliable
ones only on a patched 5.4.4 restarted from PBE orbitals. Converge the
constrained state with PBE first, restart the hybrid from that WAVECAR,
and run the reordering check.

### Magnetic hosts

`--transition dscf` is refused when the ground state has a d or f moment
of 0.5 μB or more on any atom (from the OUTCAR's magnetization table, else
the INCAR's MAGMOM). Among dozens of open d shells, usually with +U, the
constrained orbital has near-degenerate neighbours of the same character,
and the state checks cannot tell them apart. This is not a validated case;
`--allow-magnetic` goes ahead and records it. NFPP is such a host. A
paramagnetic defect in a closed-shell host (NV⁻) is not: its moment is in
p orbitals.

### Mixing calculations at different settings

The four points, the defect phonons and the bulk phonons must lie on one
potential-energy surface. `spec pl parse` reads each run's settings and
refuses, before computing anything:

- another functional, or another U on an element both runs contain;
- another ENCUT. **A missing ENCUT is not assumed equal to anything**: it
  is the POTCARs' default. This project's own prepared displacement runs
  once carried no ENCUT and ran at 274 eV beside fixtures at 450;
- another POTCAR for an element both contain, when both runs have a POTCAR
  file (otherwise recorded as not compared);
- another ISPIN, or a moment set in one and not the other. Two such runs
  can still give the same forces (a closed shell does), but that has to be
  shown: rerun one ± displacement pair with the other setting and compare
  the forces. Then `--spin-settings-equivalent` goes ahead and records the
  difference. On the VASP 6.6.0 build of "Known issues" above, ISPIN = 1
  total energies are wrong while forces looked right on bulk CdTe; do not
  extend that to a defect cell without the check.

The excited-state statics are exempt from the spin comparison: they are
another electronic state by design.

At setup of a charge-state transition the two entries' inherited INCARs
are compared the same way, apart from the electron count and the moment.
On doped's CdTe example this fires at once: the neutral v_Cd ran with
ISPIN = 1, the charged one did not record ISPIN.

### Two relaxations of one defect are not in the same order

doped's entries for two charge states of a defect need not list their
atoms in the same order, or keep the defect at the same place. In doped's
CdTe example the vacancy is at the origin in v_Cd(−1) and at the cell
centre in v_Cd(0): taken atom by atom the two are 11.2 Å apart, ΔQ = 229.
Setup re-indexes the excited cell onto the ground one with doped's
`orient_s2_like_s1`, after which the largest displacement is 0.78 Å and
ΔQ = 20.8 amu^½ Å, and writes every static from the result. The manifest
records both numbers. A largest displacement of several Å after
re-indexing means the two are different configurations, not one relaxing
into the other; the 1D harmonic model does not describe that.

### Doped's relaxation energy is not your static's

By default a charge-state transition runs only the two cross statics and
takes the two relaxed points' energies from doped's entries. E_FC is then
a difference between a new static and an old relaxation. That is right
only if both ran with the same code version, settings and POTCARs. If the
old runs are ISPIN = 1 on the build with the energy anomaly, or come from
another VASP version, use `--all-four`: two more statics, and no such
assumption.

### The defect cell's S is not the defect's S

A Huang-Rhys factor from the phonons of the defect cell alone samples the
bulk phonons at that cell's Γ point only. Couplings to long-wavelength
acoustic modes, and in a polar host to LO modes, converge slowly with cell
size (Alkauskas *et al.* 2014 needed thousands of atoms for NV⁻). `spec pl
parse --model multid` says so when it is given no bulk phonons. With
`--bulk-phonons DIR --embed-atoms N1 N2 ...` it reports S for each target
size; judge the trend, not one step.

In a larger cell only the **forces** are used. The displacement field of a
small cell is cut by its periodic images, while the forces die out within
a few Å; `--displacement-route` is refused there.

### Embedding: a cutoff at the seam

The embedding joins two force-constant sets
(`techniques.md`, "Embedding into a larger cell"). Two things beyond the
settings:

- **The radii are limited by the defect cell.** Two atoms within R_d of
  the defect can be 2 R_d apart, and a periodic cell's force constant for
  a pair farther apart than half its width is that of a nearer image. So
  R_d must be below a quarter of the width, or R_b below half of it. Lumabi's
  automatic radius (the inscribed sphere, no second radius) is refused.
- **A hard R_b can destabilise the seam.** On a test joining a spring
  model near a vacancy to the real CdTe force constants, R_b = 6 Å in a
  128-atom target gave eight imaginary modes, down to 70i cm⁻¹; pristine
  CdTe with the same cutoff, and the same defect with no cutoff, were both
  stable. The two models there were unrelated, so this says nothing about
  real data, except that it can happen and how it shows: imaginary modes,
  which the lineshape refuses, naming the seam. Check the frequencies of
  an embedded cell before using it.

### A relaxation energy above the transition energy

If Σ S_ν ħω_ν exceeds E_ZPL, the harmonic ground-state surface crosses the
excited one below its minimum and the emission band would sit at negative
photon energy. `spec pl parse` refuses a band with less than half its
weight at positive energy instead of returning an empty spectrum. With
real data this means strong anharmonicity or a non-radiative crossing
(v_Cd(0) in CdTe, with its Te dimer, is a candidate), not a spectrum.

### The band's position is not a prediction

E_ZPL is a total-energy difference between two self-consistent
calculations, or a transition level against a band edge. With a semilocal
functional the gap is too small and the level's position against the edge
is uncertain by tenths of an eV. The parse prints the functional and says
so. What the calculation gives is the shape: S, the sideband, its
temperature dependence.

### What is not modelled

Excitonic effects beyond ΔSCF, Herzberg-Teller terms, different modes in
the two states (Duschinsky rotation), Jahn-Teller dynamics, anharmonicity.
The harmonic identity (Σ S_ν ħω_ν against the four-point E_FC, same cell,
displacement route) and the four-point frequency against a sampled path
(`--cc-dir`) are the two numbers that show how much the harmonic model is
leaving out.

## What surprises people in production

In roughly the order they tend to bite:

- **`NCORE` must be `1` for LEPSILON/PEAD calculations** (IR's Born
  charges, Raman's dielectric finite differences). VASP's linear-response
  machinery for these specific calculation types doesn't support VASP's
  usual band/orbital parallelisation the normal way — leave `NCORE`
  (or `NPAR`) at VASP's default there, and only add it back for
  everything else via `--incar NCORE=4` (or whatever suits your
  machine).
- **Over-parallelising makes the SCF diverge, not just run out of
  memory.** Too many MPI ranks per k-point/band for a given cell size is
  a real, observed failure mode that looks like a physics problem
  (oscillating/non-converging electronic steps) but is a parallelisation
  one — if a calculation that should be routine refuses to converge, try
  fewer cores before touching `EDIFF`/`ALGO`/mixing parameters.
- **Under-converged `NBANDS` silently empties a spectrum, not just makes
  it noisier.** A real, observed case: an XAS (ICORELEVEL=2) calculation
  left at VASP's ground-state-default `NBANDS` produced a spectrum that
  was 998/1000 exactly zero — an absorption spectrum literally *is* the
  matrix element into empty conduction-band states, so too few of them
  means almost no spectrum at all, not a "close enough" approximation of
  the right one. `spec xas setup`/`spec optical setup`/`spec
  photoemission setup` all default `NBANDS` generously for exactly this
  reason (`vasp_electrons.resolve_nbands`) — check the value with
  `--verbose` rather than assuming VASP's own default is fine here.
  For that XAS case more bands were not enough: rerun at `NBANDS` 864 on
  a 2×2×2 mesh, the spectrum was still empty. `CH_NEDOS`, left at 1,000
  points over 3,185 eV, and `CH_AMPLIFICATION` are the open suspects
  ([`xas-diagnosis.md`](xas-diagnosis.md)).
- **Semi-core POTCARs can silently dominate a photoemission spectrum.**
  A `_pv`/`_sv` POTCAR's semi-core states (e.g. Fe 3p) can have an
  enormous photoionisation cross-section and swamp the whole spectrum
  even though they're occupied and physically uninteresting for a
  valence-band comparison — `occupied_only=True` (the default) doesn't
  catch this (they *are* occupied, just implausibly deep). If the
  dominant peak in a photoemission spectrum looks suspiciously deep and
  narrow, check `--include-unoccupied`/an explicit `--xmin`/`--xmax`
  before trusting it (`spec photoemission parse --xmin ...`).
- **Phonopy's native unit is THz, not cm⁻¹.** Every function in this
  package that returns frequencies converts to cm⁻¹ before handing them
  back (`phonons.THZ_TO_CM1`) — but if you're working with Phonopy
  objects directly (outside this package's own API), a frequency array
  that looks suspiciously small for a solid's phonon spectrum is very
  likely still in THz. `phonons._warn_if_looks_like_thz`'s docstring has
  the full reasoning and a real, previously-hit failure mode from mixing
  the two.
- **A species at NGYROMAG = 0 makes VASP print NaN.** `spec nmr setup`
  writes 0 for a species with no sourced gyromagnetic ratio (NFPP's Ti,
  Nb and Mo dopants). Every coupling on those sites is then 0, and the
  diagonalised table's asymmetry, (A_yy − A_xx)/A_zz, is printed as
  `NaN`. pymatgen's `read_fermi_contact_shift` reads the three tables as
  one, so that row emptied all three, and every finished dopant run read
  as having no contact table (found on 10 NFPP cells, 2026-10-27). The
  parser now reads each table on its own, takes `NaN` in that column
  only, and refuses a table that is there but reads short.

See [`tutorial.md`](tutorial.md) section 5 ("Adapting this to your own
material") for what else changes when moving off CdTe, and
[`design.md`](design.md)/[`techniques.md`](techniques.md) for the
architectural reasoning behind several of the fixes above (e.g. why
`resolve_nbands` exists, why a Gamma-only k-mesh is rejected outright for
`optical`/`photoemission`).
