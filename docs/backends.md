# External-code backends: what's worth integrating, and where

Status: **the FEFF/XAS recommendation below is now implemented**
(`xas.generate_xas_calculation`/`parse_xas_calculation`'s
``backend="feff"``, the mechanics in `_feff.py`, `spec xanes`/`spec exafs`
and `spec xas setup --backend feff`,
`examples/feff_bluebear_submit.sh`, `tests/test_xas_feff.py`).
**GPAW K-edge XAS is also implemented** via `backend="gpaw"` and
`spec xanes setup --backend gpaw`: see [the GPAW workflow and its
current limits](gpaw.md). The remaining proposals here are research only.
The EXAFS
side of that backend has its own page: [`exafs.md`](exafs.md).

End to end, comparing a defect against a bulk reference:

```bash
spec xanes setup --structure vCd0_CONTCAR --absorber-species Te \
    --cluster-radius 8.0 --output-dir vCd0/xas \
    --defect-frac-coords 0 0 0 --max-radius 6.0
spec xanes setup --structure bulk_CONTCAR --absorber-species Te \
    --cluster-radius 8.0 --output-dir bulk/xas
#  ... examples/feff_bluebear_submit.sh on each ...
spec xanes parse --dir vCd0/xas --output vCd0.json  # backend read from the manifest
spec xanes parse --dir bulk/xas --output bulk.json
spec xanes plot --input vCd0.json --bulk bulk.json --output cmp.png \
    --label 'v$_{Cd}^0$' --bulk-label 'CdTe bulk'   # both optional
```

`spec xanes` is the near-edge region's own subcommand: it defaults to
`--backend feff` (the route this page recommends) and fixes the region, so
the `--backend feff --feff-spectrum XANES` pair above is implied rather
than typed. The generic form still works unchanged, with `--backend vasp`
as its default:

```bash
spec xas setup --structure vCd0_CONTCAR --absorber-species Te \
    --backend feff --feff-spectrum XANES --cluster-radius 8.0 \
    --output-dir vCd0/xas --defect-frac-coords 0 0 0 --max-radius 6.0
```

Installing FEFF itself (not a pip dependency -- source, the licence
question below, and a container recipe) is [tutorial section 4
](tutorial.md#4-xas-the-feff-backend-and-why-its-worth-installing).

`--label`/`--bulk-label` exist because the legend's default is derived
rather than assumed: `parse_xas_calculation` records whether the manifest
actually had a defect position/truncation radius
(`metadata["is_defect_calculation"]`), and `spec xas plot` labels a trace
`"defect"` only when it did -- a bulk reference plotted on its own falls
back to what the manifest does know (`"Te K"`) rather than being labelled
`"defect"` into a figure caption.

Two things changed against the plan in section 3 while implementing it,
both deliberate:

- **No `schema_version` bump.** `backend` was added to the manifest as a
  purely *additive* field, read back with `.get("backend", "vasp")`.
  `_manifest.read_manifest` checks `schema_version` for strict equality,
  so bumping it would have made every existing directory unreadable --
  including this repo's own real `tests/data/CdTe_bulk_XAS_manifest.yaml`
  fixture -- to express a change that costs old readers nothing (a
  manifest without the field is unambiguously VASP-backed, since FEFF
  support did not exist when any such manifest was written).
- **The alignment follow-on turned out to be simpler than feared.**
  Section 3 flagged that `align_spectra`'s shift-computing helper
  (`core_level_shift_from_outcar`) is VASP-specific and would need a FEFF
  equivalent. It doesn't: FEFF's `xmu.dat` energies are already absolute,
  so there is no shift to compute -- `parse_xas_calculation` stamps FEFF
  spectra `aligned=True`/`alignment_method="feff_absolute"` and
  `require_aligned` (unchanged) simply stops warning. What *would* still
  need work is the opposite direction: `report._adapt_xas` deliberately
  never diffs XAS against a bulk directory *because* VASP spectra are
  unaligned, and that conservatism is now unnecessarily strict for the
  FEFF backend -- a real follow-up, left alone here since this round was
  scoped to "change nothing downstream". This surveys specialised
codes that could complement VASP for the techniques in this package,
with FEFF (XAS) assessed in depth since it's the most immediately
actionable. See `docs/xas-diagnosis.md` for the parallel VASP-side
diagnosis of the empty SCH spectrum -- **read that first**: its
conclusion is that the SCH route is not structurally broken (VASP's own
2026 tutorial still recommends it), the empty spectrum looks like a
`CH_NEDOS`/`NBANDS` parametrisation bug specific to a deep (31.6 keV) K
-edge, not yet confirmed on real hardware. FEFF below is therefore framed
as a genuinely valuable **complement** (an independent method every real
XAS study cross-checks against, and a workflow VASP's own supercell
approach makes awkward for isolated defects regardless of parametrisation)
rather than "VASP is broken, replace it" -- both can be true at once:
fix `xas_sch_incar`'s defaults *and* add a FEFF backend.

## 1. FEFF

### What it is

A real-space, full multiple-scattering (Green's-function) XAS/XES code
from the University of Washington/SLAC (TIMES) group -- decades-mature,
the field's most widely used XANES/EXAFS code, and (unlike VASP's SCH
method) built around a **finite atomic cluster**, not a periodic
supercell: no core-hole-periodic-image problem to converge away in the
first place, which is exactly the concern a defect calculation has to
manage carefully in VASP.

### `pymatgen.io.feff` -- read directly, not assumed

Installed pymatgen (current release) into a scratch environment and read
`pymatgen/io/feff/{inputs,sets,outputs}.py` directly rather than
recalling from memory. What's actually there:

**Input generation (`inputs.py`, `sets.py`)**:
- `Header(struct, source, comment)` -- writes the `feff.inp` TITLE block
  (formula, space group via `SpacegroupAnalyzer`, site list). Purely
  descriptive; space group on a low-symmetry defect supercell just comes
  out `P1`, which is fine -- it isn't used for anything beyond the
  comment.
- `Atoms(struct, absorbing_atom, radius)` -- **this is the key class for
  the defect-supercell question below**. `_set_cluster()` calls
  `struct.get_neighbors(struct[center_index], radius)` on whatever
  `Structure` it's given and builds a non-periodic `pymatgen.core.
  Molecule` (the absorbing atom at the origin, every periodic image
  within `radius` as an explicit atom). It does **not** care whether
  `struct` came from a primitive cell, a conventional cell, or a full
  defect supercell -- it just needs one, real, already-relaxed geometry
  to search neighbours in.
- `Potential(struct, absorbing_atom, radius)` -- same cluster-building
  logic, assigns FEFF's `ipot` (unique-potential) index per element.
- `Tags(dict)` -- thin wrapper around FEFF's INCAR-equivalent
  (`PARAMETERS`/`feff.inp` control cards), with a **non-exhaustive but
  large** `VALID_FEFF_TAGS` list (CONTROL, EDGE, COREHOLE, EXCHANGE, SCF,
  FMS, XANES, EXAFS, RPATH, S02, ELNES/EXELFS, RECIPROCAL/KMESH for
  reciprocal-space FEFF, ...) and a `warnings.warn` (not an error) on an
  unrecognised tag -- so a typo doesn't silently vanish, but doesn't hard
  -fail either.
- `FEFFDictSet(absorbing_atom, structure, radius, config_dict, edge, spectrum, ...)`
  -- the `xas_sch_incar`-equivalent: ties `Header`/`Atoms`/`Potential`/
  `Tags` together, `write_input(output_dir)` writes `feff.inp` +
  `HEADER`/`PARAMETERS`/`POTENTIALS`/`ATOMS` in one call. `MPXANESSet`/
  `MPEXAFSSet` subclass it with the Materials Project's own tuned
  defaults (below) -- both are also the reference `radius=10.0` Å
  default and `edge="K"` default.
- **>=14 atoms forces real-space mode** (`self.small_system = len(structure) < 14`):
  below that FEFF can optionally run in a k-space/`RECIPROCAL` mode
  (`nkpts`, `KMESH` auto-sized from cell volume); every defect supercell
  this package targets (63+ atoms) is always in the ordinary real-space
  cluster branch, so `RECIPROCAL` is irrelevant here.

**Materials Project's own default `config_dict`s** (`MPXANESSet.yaml`/
`MPEXAFSSet.yaml`, read directly):

```
# XANES
CONTROL: 1 1 1 1 1 1        # run every FEFF module (potentials, cross-section, FMS, paths, genfmt, ff2chi)
COREHOLE: FSR                 # Final-State Rule core hole (see below)
S02: 0.0                      # amplitude reduction factor -- 0.0 = let FEFF estimate it (ab initio), not a fixed literature value
EXCHANGE: 0 0.0 0.0 2         # Hedin-Lundqvist self-energy (ixc=0), no real/imaginary shift, both output potentials
SCF: 4.5 0 30 .2 1            # 4.5 Angstrom self-consistency radius, 30 iterations, 0.2 mixing
FMS: 7.5 0                    # 7.5 Angstrom full-multiple-scattering radius for XANES
LDOS: -30. 15. .1
XANES: 3.7 .04 .1             # k_max=3.7, grid=0.04, core-hole lifetime broadening=0.1

# EXAFS (same COREHOLE/S02/SCF, different tail)
RPATH: 10                     # 10 Angstrom scattering-path cutoff
EXAFS: 20                     # k_max=20 for the EXAFS oscillation fit
```

None of these are FEFF-internal implementation details -- they are
exactly the kind of physical choice `xas_sch_incar`'s own docstring
already treats `method`/`cl_z`/`nbands` as (real trade-offs, not
defaults to hide): **cluster `radius`** (bigger = more converged, much
more expensive -- MP's XANES default 10 Å is deliberately smaller than
the EXAFS `RPATH`-implied radius, since XANES is a near-edge, short
-range-order-dominated feature and EXAFS needs the longer-range shell
structure); **`COREHOLE`** (`FSR` final-state-rule full core hole, the
default and closest analogue to VASP's XCH; `RPA`, a screened core hole
"similar to... BSE", closer to VASP's FCH in spirit; `NOHOLE`, initial
-state/no core hole at all -- three choices where `xas_sch_incar` only
exposes two); **`EXCHANGE`** (Hedin-Lundqvist self-energy by default,
FEFF's documented "best choice for most applications" -- VASP's SCH
route has no equivalent knob at all, it's whatever the ground-state
XC functional gives); **`SCF` radius/iterations** (self-consistency
convergence, analogous to needing a converged supercell in VASP, but a
much cheaper knob to sweep here); **`S02`** (amplitude reduction factor,
no VASP SCH equivalent).

**Output parsing (`outputs.py`)**: `Xmu.from_file("xmu.dat", "feff.inp")`
-- a clean `np.loadtxt` over 6 columns (absolute energy, `E - E_fermi`,
wavenumber `k`, `mu` (total absorption), `mu0` (embedded-atom background),
`chi` (normalised fine structure)), plus `LDos.from_file` (ldosNN.dat ->
`pymatgen.electronic_structure.dos.CompleteDos`) and `Eels.from_file`
(eels.dat). This is materially **simpler** than what `xas.py` currently
does with VASP's OUTCAR dielectric-function block (no isotropic-averaging
convention to pin down, no `CH_AMPLIFICATION` ambiguity, no NBANDS
-dependent energy grid at all -- FEFF's own energy grid is set by
`XANES`'s own `k_max`/grid-spacing tag, not by how many empty bands a
DFT calculation happened to converge).

### Licence and availability

**More permissive than the official website suggests -- flagged as
needing independent confirmation, not taken at face value.** The FEFF
project's own site (`feffproject-feff-download.html`) frames FEFF9/
FEFF10 as commercially licensed, registration-and-payment software
(separate academic/non-profit vs. corporate pricing), with only
`FEFF6-lite`/`FEFF8-lite` (EXAFS-only, no XANES/core-hole SCF) free
outright. **However**, `https://github.com/times-software/feff10` is a
public GitHub repository (times-software = the TIMES group at
SLAC/Stanford, a legitimate FEFF-project-affiliated org, not a random
fork -- 33 stars, 14 forks, actively pushed to as of mid-2026) containing
the full Fortran source (`src/`) under a **permissive BSD-style licence**
(`LICENSE`, fetched directly): redistribution and modification are
explicitly permitted provided attribution is retained, with the standard
"AS IS" disclaimer -- no payment or registration clause anywhere in that
licence text itself. This is a real discrepancy between the official
distribution channel's framing and what's openly mirrored on GitHub that
I cannot resolve from documentation alone -- **before depending on this
for real work, someone should**: (a) confirm the GitHub source actually
builds and reproduces known FEFF results, (b) check whether it lags the
"official" paid distribution in features/bug fixes, and (c) consider
emailing the FEFF project directly to ask whether the GitHub mirror is
sanctioned for the exact use case here (an academic, non-commercial
defect-spectroscopy package). None of this blocks writing input
files/parsing output (that's pure pymatgen, MIT-equivalent, no FEFF
binary needed at all) -- it only matters for who can *run* FEFF.
Academic HPC clusters (BlueBEAR included, typically) often already have
a licensed FEFF module installed centrally, which would sidestep this
question entirely -- worth checking before assuming a licence needs
sorting out.

### Workflow: relaxed VASP structure -> FEFF -> XANES/EXAFS

1. Read the relaxed (defect) supercell CONTCAR with `pymatgen.core.
   Structure.from_file` -- **exactly** what this package already does
   for every VASP technique, no new structure-handling code needed.
2. `FEFFDictSet`/`MPXANESSet`/`MPEXAFSSet(absorbing_atom=<site index>,
   structure=<relaxed defect supercell>, radius=<cluster radius>, edge=
   "K", user_tag_settings={...})`, then `.write_input(output_dir)`.
   `absorbing_atom` is a **site index into the full periodic structure**,
   not a species-block trick the way VASP's SCH `CLNT` needs
   (`write_absorber_poscar` and its whole species-splitting machinery in
   `xas.py` would have **no FEFF equivalent to write at all** -- pymatgen
   handles the "isolate this one atom" step internally via the cluster
   cut, which is a real simplification over the current VASP path).
3. Run the FEFF binary in `output_dir` (produces `xmu.dat` among others).
4. `Xmu.from_file(f"{output_dir}/xmu.dat", f"{output_dir}/feff.inp")` ->
   `.mu`/`.energies` -- directly comparable in shape to what `xas.py`'s
   `parse_xas_calculation` currently extracts from VASP, modulo the
   "what is *this* code's absolute energy zero" alignment question (see
   architecture section -- `align_spectra`'s contract doesn't change,
   only what feeds it).

### Defect supercells: cluster, not periodic images

Directly answers the brief's question: **FEFF via pymatgen does not need
"a defect supercell" as a concept at all -- it needs a cluster, cut from
whatever structure you hand it.** Feed it the relaxed defect supercell
(not the pristine primitive cell) so the cluster captures the *actual*,
relaxed local geometry around the defect (bond length changes,
distortions, the works) exactly the way VASP's SCH route needs the
relaxed supercell too -- the only new parameter is `radius` (how far out
the cluster extends), which trades cost for how much of the real lattice
's scattering environment is captured, similar in spirit to but *cheaper
to converge* than VASP's supercell-size convergence (no periodic images
of the core hole to worry about, since there are none). A large enough
`radius` on a large enough defect supercell will eventually start
re-including the *defect's own* periodic images if the supercell is too
small for that radius -- exactly the same convergence check `xas.py`'s
module docstring already describes for VASP (grow the cell until the
spectrum stops changing), just applied to a real-space radius instead of
a reciprocal-space k-mesh.

## 2. Inventory of other candidate codes

For each: what it adds over VASP, integration cost, licence, academic
availability. Ordered roughly by how directly it addresses a limitation
already documented somewhere in this package.

### FDMNES (XAS/XANES)

A real-space XAS code from the Néel Institute (CNRS Grenoble, Yves
Joly), notable for offering **two independent theoretical methods in one
code**: full multiple scattering (like FEFF) *and* a genuine real-space
finite-difference solution of the Kohn-Sham/Schrodinger equation on a
grid (FDM, the code's namesake) -- the latter is a materially different
approximation from either FEFF's multiple scattering or VASP's plane
-wave supercell, useful as a third independent cross-check for a
contentious spectrum. Freely downloadable (precompiled Windows/Linux/
macOS binaries plus an MPI-parallel Linux build) from
`fdmnes.neel.cnrs.fr` -- **not confirmed**: whether full source is
distributed (the download page as fetched only mentions binaries+
examples+manuals, not a source repository) or the exact licence text (no
explicit licence file was found in what could be fetched here, only "can
be freely downloaded" marketing copy -- treat as gratis-but-unclear
redistribution rights until someone reads the actual licence inside the
download). **No pymatgen or ASE support found** -- integration would mean
hand-writing an input-file generator and output parser from scratch
(FDMNES's own input format is a plain crystallographic cell + radius,
not dissimilar to FEFF's, but nothing here has read that format's exact
grammar the way `pymatgen.io.feff` was read above). **Verdict**: a real
capability (independent method, actively maintained, free), but strictly
higher integration cost than FEFF for the same core deliverable (XANES) 
since there is no existing Python tooling to build on -- worth it only if
FEFF's multiple-scattering approximation itself turns out to be the
limiting factor for a specific system (e.g. very covalent/molecular local
environments where MS convergence is notoriously slow), not a first move.

### OCEAN (XAS/XES/NIXS)

A many-body-perturbation-theory (BSE-based, not multiple-scattering)
core-level spectroscopy code, built on a plane-wave DFT ground state
(via Quantum ESPRESSO or ABINIT, not VASP) -- conceptually the "XAS
equivalent of BerkeleyGW/YAMBO" mentioned below for optics: this is the
most *rigorous* (excitonic core-hole electron-hole interaction, not
FEFF's muffin-tin/multiple-scattering approximation or VASP's SCH mean
-field core hole) of the XAS codes surveyed here. Licensed under the
**Academic Free License 3.0** (a real OSI-approved permissive licence,
free and open regardless of academic/commercial use). **Integration
cost is the highest of any XAS option surveyed**: no pymatgen/ASE
support found, and -- unlike FEFF/FDMNES, which both take a relaxed
structure more or less directly -- OCEAN needs its *own* ground-state DFT
calculation (QE or ABINIT) as an explicit prerequisite step, meaning a
VASP-relaxed structure would need re-relaxing/re-converging in a second
DFT code before OCEAN can even start, a materially bigger workflow change
than "write different input files from the same relaxed CONTCAR."
**Verdict**: highest physical rigour, not a proportionate first move
given this package's whole architecture is built around VASP being the
one DFT engine every technique shares.

### XSpectra (Quantum ESPRESSO)

QE's own core-hole XAS module (K-edge dipole+quadrupole matrix elements,
core hole via a modified PAW pseudopotential for the absorber) --
conceptually the QE equivalent of VASP's own SCH route, not a
fundamentally different method. **Would not resolve the specific
`CH_NEDOS`/window problem this package is diagnosing** (that's a VASP
-side parametrisation issue with no XSpectra-specific fix), and needs the
same "re-relax in a second DFT code" cost as OCEAN above (QE, not VASP).
GPL-licensed, fully free, `pymatgen-io-espresso` exists as a **third
-party addon** (`Griffin-Group/pymatgen-io-espresso` on GitHub, not
mainline pymatgen the way `pymatgen.io.feff` is) so there is *some*
Python tooling, just not built-in the way FEFF's is. **Verdict**: no
compelling reason to add this specifically for XAS over FEFF (FEFF is
purpose-built for exactly this and needs no second DFT engine); worth
knowing about if this project ever adds a QE backend for other reasons
(unlikely, see GIPAW below, but if it did, XSpectra would come along
"for free" via the same QE dependency).

### Quantum ESPRESSO GIPAW (NMR)

**CORRECTION (this section previously said the opposite, and it was
wrong in a way that could cost weeks).** An earlier version of this page
claimed QE-GIPAW "does support collinear magnetism" for NMR shieldings,
and concluded it closed a real capability gap VASP cannot. That was
inferred from a documentation sentence about the code as a whole
("Currently the code is limited to collinear magnetism...") and does not
survive reading the source. **QE-GIPAW does not solve paramagnetic NMR,
and it does not refuse it either** -- in
[`gipaw_main.f90`](https://github.com/dceresoli/qe-gipaw/blob/master/src/gipaw_main.f90),
`job='nmr'` calls `suscept_crystal` with **no `nspin` test at all**,
while `job='g_tensor'` and `job='hyperfine'` each carry an explicit
`if (nspin /= 2) call errore(...)`; `compute_sigma_bare` in
`nmr_routines.f90` then sums the induced field over
`do ispin = 1, nspin`. So on a spin-polarised ground state QE-GIPAW
returns an **orbital-only** shielding, quite happily and with no
warning: the *same trap* as VASP's `LCHIMAG`, not an escape from it. The
Fermi contact term that dominates a paramagnetic shift is absent from
both. Nor is there a metals route: `knight_shift.f90` is an empty stub
(`SUBROUTINE knight_shift` ... `END SUBROUTINE`, no body). This is why
the guard lives in this package instead
([`nmr_validity.py`](../doped_spectra/nmr_validity.py),
[`nmr_validity.md`](nmr_validity.md)), keyed by backend so a future
engine must state its own capabilities rather than inherit a guarantee
that does not exist.

What QE-GIPAW would actually add, then, is the **EPR g-tensor** (absent
from VASP) and **Mossbauer** parameters, plus independent cross-checks of
shieldings and EFGs -- worth having, but not the paramagnetic-NMR
capability this page previously advertised. QE's GIPAW module computes
NMR shieldings via the gauge-including projector-augmented-wave method
(the same PAW-reconstruction idea VASP's LCHIMAG uses). GPL-licensed,
free. Same
integration cost profile as XSpectra: needs a QE ground-state calculation
(not VASP), and Python tooling exists only via the third-party
`pymatgen-io-espresso` addon, not mainline pymatgen or a NMR-specific
input/output helper -- **materially more integration work than FEFF**
(an entirely new DFT engine in the loop, not just a different
input-writer for the same relaxed structure). **Verdict, revised: not
queued.** With the correction above, the scientific case collapses --
the paramagnetic-NMR need is served by VASP's own `LHYPERFINE` + `LEFG`
(see [`nmr_validity.md`](nmr_validity.md)), and what remains is a
g-tensor this project does not currently need. The cost, meanwhile, is
higher than "a second DFT code": QE-GIPAW also needs pseudopotentials
carrying **GIPAW reconstruction data**, i.e. a separate per-species set
to find or generate, which is the most consistently underestimated part
of the bill. **Reopening conditions**, explicitly: a real need for the
EPR g-tensor or Mossbauer parameters; or an independent cross-check of a
VASP shielding/EFG becoming worth a second engine.

### YAMBO / BerkeleyGW (optical excitons) -- likely not needed as an external code at all

The brief's framing ("our LOPTICS treatment is independent-particle")
undersells what's already available: **VASP itself implements `ALGO=GW`
and `ALGO=BSE` natively** (confirmed already in this repo --
`optical.py`'s own module docstring part 6, checked against the VASP
wiki while that module was written) -- the real Bethe-Salpeter equation,
with bound excitons and the electron-hole interaction properly screened
in the RPA, on the **same** VASP calculation stack this whole package
already depends on. It is genuinely expensive (needs a prior GW
quasiparticle band structure, writes to `vasprun.xml` via a different
tag set than the OUTCAR dielectric-function block `optical.py`/`xas.py`
currently share) and is explicitly flagged there as "future work, not a
missing feature of this module's current scope" -- but it is **not an
external-code integration question**, it's an unimplemented feature of
`optical.py` itself. `pyGWBSE` (open-source, built on `pymatgen`+
`FireWorks`+`atomate`, MIT-family licensing typical of that ecosystem)
exists specifically to automate VASP GW-BSE workflows and would be worth
looking at directly for the *workflow orchestration* pattern (not as a
dependency) when this is actually implemented. YAMBO (GPL, needs a
Quantum ESPRESSO ground state via its own `p2y` interface, not VASP) and
BerkeleyGW (needs its own VASP-wavefunction converter) would only become
relevant if VASP's own `ALGO=BSE` proves inadequate for a specific system
once actually tried -- **the honest first move here is "implement
`ALGO=GW`+`ALGO=BSE` in `optical.py`", not "integrate an external MBPT
code"**, which is a materially smaller, VASP-native piece of work than
everything else in this document.

### Everything else (briefly, for completeness)

- **IR/Raman**: already VASP+Phonopy (`ir.py`/`raman.py`), the standard
  approach for this exact class of calculation; no external code
  surveyed here offers something VASP+Phonopy notably lacks for a solid
  -state defect phonon problem.
- **XPS/Photoemission**: `xps.py` (core-level shifts) and
  `photoemission.py` (Galore-weighted PDOS) are both already
  purpose-built, lightweight post-processing over standard VASP output
  -- no external DFT/spectroscopy code changes what's fundamentally
  achievable here; Galore itself already *is* the "specialised external
  code" for the photoemission weighting step.
- **Photoluminescence**: `photoluminescence.py`'s own module docstring
  already names `CarrierCapture.jl` as the appropriate tool once the 1D
  harmonic approximation breaks down (multi-mode/anharmonic coupling) --
  already identified, not a new finding here, and out of scope for this
  survey's "XAS-first" brief.

## 3. Proposed architecture: backends without breaking the existing API

The principle from the brief -- **add an external code only where VASP
fails or is notably weak, and let a technique support more than one
backend without duplicating the manifest/parse/plot machinery** -- maps
onto what's already a consistent shape across every technique module:

```
inputs.py         -> INCAR tag dicts (VASP-specific, stays exactly as is)
<technique>.py    -> generate_*_calculation / parse_*_calculation, manifest, Spectrum
plotting.py       -> pristine-vs-doped comparison plots (backend-agnostic already)
```

The `generate_*_calculation`/`parse_*_calculation` pair is where a
backend choice would actually live -- everything downstream (`core.
Spectrum`, `windows.interesting_windows`, `report.analyse_defect`,
`plotting.*`) already only ever sees a `Spectrum` + a `manifest.yaml`
-shaped provenance record, never VASP-specific state. Concretely, for
`xas.py` specifically:

- **Keep `xas.py`'s public API surface identical** (`generate_xas_
  calculation`, `parse_xas_calculation`, `align_spectra`, ...) --
  existing callers (`report.py`'s `_ADAPTERS`, `spec xas setup/parse`
  in the CLI, every test) do not need to know a second backend exists
  unless they ask for one.
- **A `backend: str = "vasp"` parameter**, threaded through `generate_
  xas_calculation`/`parse_xas_calculation` (not a separate `xas_feff.py`
  module with its own entry points -- that would immediately duplicate
  the distance-truncation/inequivalent-site-enumeration logic that has
  nothing to do with which code produces the spectrum). Internally,
  `generate_xas_calculation` would dispatch to a small
  `_generate_vasp(...)`/`_generate_feff(...)` pair (mirroring the
  existing `method="xch"|"fch"` branch already inside the VASP path);
  same for parsing.
- **`xas_manifest.yaml` gains a `backend` field** (schema version bump,
  same pattern `_manifest.py`'s `read_manifest(..., schema_version)`
  already enforces for every other technique's manifest evolution) so a
  directory unambiguously records which code it came from and
  `parse_xas_calculation` doesn't need to guess from file names present.
- **`align_spectra`'s contract doesn't change at all**: it already just
  takes `{label: Spectrum}` + externally-supplied shifts and stamps
  `metadata["aligned"]` -- a FEFF-backed and a VASP-backed `Spectrum` are
  equally valid inputs to it, *provided* whatever computes the shifts
  (currently `core_level_shift_from_outcar`, VASP-OUTCAR-specific) gets a
  FEFF-appropriate equivalent too -- worth flagging as a real follow-on
  question (FEFF's `xmu.dat` doesn't carry an equivalent to VASP's mean
  -electrostatic-potential, so this alignment step needs its own
  backend-specific answer, not just a `Spectrum` in either case).
- **The CLI**: `spec xas setup --backend feff|vasp` (default `vasp`,
  fully backwards compatible), same `--dry-run`/`--incar KEY=VALUE`
  ergonomics reused where they still make sense (`--incar` clearly
  wouldn't apply to a FEFF backend -- a `--feff-tag KEY=VALUE` analogue
  would be the natural equivalent, following the same "escape hatch for
  anything not exposed as its own flag" pattern already established).

This same shape (`backend` parameter, shared manifest/`Spectrum`
contract, technique module keeps its public API) would generalise
directly to `nmr.py` gaining a `backend="qe-gipaw"` option later, without
needing a different pattern invented per technique.

## 4. Recommendation

**Do FEFF for XAS first**, for three concrete reasons, all established
above rather than assumed:

1. Lowest integration cost by a wide margin -- `pymatgen.io.feff` already
   exists, is mainline (no third-party addon), and already has both
   input-generation (`FEFFDictSet`/`MPXANESSet`) and output-parsing
   (`Xmu`) covering almost exactly the same shape `xas.py` needs.
2. It needs no second DFT ground-state calculation -- unlike every other
   candidate surveyed (OCEAN, XSpectra, GIPAW all need Quantum ESPRESSO
   or ABINIT), FEFF consumes the same relaxed VASP CONTCAR this package
   already produces, via a real-space cluster cut directly from it.
3. It is genuinely complementary, not a tacit admission the VASP route
   is unfixable: per `docs/xas-diagnosis.md`, the empty SCH spectrum
   looks like a fixable parametrisation bug, and having FEFF available
   as an independent cross-check is valuable *either way* -- exactly the
   kind of two-source validation any real XAS study would want before
   trusting a single calculated spectrum.

**Before writing any FEFF integration code**: confirm a FEFF binary is
actually available and licensed for use (BlueBEAR module, or resolve the
GitHub-mirror licence question above), and get one real `xmu.dat` by
hand on the primitive 2-atom CdTe test case already being used for the
VASP-side diagnostic -- the cheapest possible validation that the
`FEFFDictSet`/`Xmu` shapes read above actually match what a current FEFF
binary produces, before any of the `backend=` architecture work above.

**Everything else stays a documented "not now"**: QE-GIPAW is *not*
the magnetic-NMR answer this page once called it (see the correction in
section 1 -- its shielding path returns an orbital-only response on a
spin-polarised cell, exactly like VASP's, and its Knight-shift routine is
an empty stub); the paramagnetic route is VASP's own `LHYPERFINE`+`LEFG`,
and QE-GIPAW's residual value is the g-tensor, Mossbauer and
cross-validation -- revisit on those, not on magnetism.
Optical excitons should go to VASP's own `ALGO=GW`/`ALGO=BSE` first (no
external code needed at all); YAMBO/BerkeleyGW only if that specifically
proves inadequate. FDMNES/OCEAN/XSpectra are noted for completeness, not
queued.
