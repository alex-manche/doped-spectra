# External-code backends: what's worth integrating, and where

Status: **the FEFF/XAS recommendation below is now implemented**
(`xas.generate_xas_calculation`/`parse_xas_calculation`'s
``backend="feff"``, the mechanics in `backends/feff.py`, `spec xanes`/`spec exafs`
and `spec xas setup --backend feff`,
`examples/feff_bluebear_submit.sh`, `tests/test_xas_feff.py`).
**GPAW K-edge XAS is also implemented** via `backend="gpaw"` and
`spec xanes setup --backend gpaw`: see [the GPAW workflow and its
current limits](gpaw.md). **GPAW optical absorption and q=0 EELS are also
implemented** through `spec optical setup --backend gpaw`: see
[the dielectric-response workflow](gpaw-optical.md). The remaining proposals
here are research only.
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

With `--from-json`/`--defect-entry` the defect position comes from the
entry. `--max-radius` is filled in when the absorber is the dopant on the
defect site and the only atom of its species in the cell (the radius then
holds just that atom); otherwise it is a choice about how far the defect's
perturbation reaches, and the setup asks for it. A charged entry's net
charge is dropped from the FEFF input, with a warning, because a cluster
of neutral-atom potentials has no counterpart for it; the manifest
records it as `net_charge_dropped`.

FEFF is run **without spin**, whatever the source calculation did. Its
spin-dependent mode takes a `SPIN` card and a spin amplitude for each
potential (the `spinph` column of `POTENTIALS`); this backend writes no
`SPIN` card, and pymatgen's `POTENTIALS` has `spinph = 0` on every row.
Every FEFF manifest therefore records `spin_treatment: none`, beside what
is known of the source: `source_magnetism` is `magnetic`, `non_magnetic`
or `unknown`, read from a doped entry's source INCAR (ISPIN and MAGMOM)
or from `magmom` site properties on the structure, never guessed from the
composition. A magnetic source gets a warning at setup, since whatever in
the spectrum depends on the exchange splitting of the valence states is
then that of a spin-averaged calculation. A bare `--structure` file
carries neither, so it is recorded as `unknown` and not warned about.
`--feff-tag SPIN=...` is passed through and recorded, but the spin
amplitudes stay zero. The parsed spectra carry `spin_treatment` in their
metadata.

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
LDOS: -30. 15. .1             # l-projected DOS -- left out by this package (below)
XANES: 3.7 .04 .1             # k_max=3.7, grid=0.04, core-hole lifetime broadening=0.1

# EXAFS (same COREHOLE/S02/SCF, different tail)
RPATH: 10                     # 10 Angstrom scattering-path cutoff
EXAFS: 20                     # k_max=20 for the EXAFS oscillation fit
```

One departure from these defaults: a **transition-metal absorber** gets
`SCF 4.5 0 100 0.05 3` (100 iterations, 0.05 mixing). With `0 30 .2 1`,
Ti and Mo K edges in an Fe-rich phosphate (NFPP) failed to converge,
with "bad counts" and "corval: reduce ca1"; the gentler mixing converged.
`--scf-radius` still sets the first field, `--feff-tag SCF=...` replaces
the whole card for every site of the folder, and each entry of the
manifest records the card its `feff.inp` carries as `scf`.

**One site can be given a card of its own** with
`--feff-site-scf SITE=CARD` (Python: `feff_site_scf={site_index: card}`),
repeatable. Every other site keeps the folder's card, and nothing changes
unless you ask.

```bash
spec xanes setup --backend feff --structure CONTCAR --absorber-species Na --edge K --output-dir xanes --feff-site-scf site-071=linear
```

- `SITE` is the site's folder or its index (`site-071` or `71`), as the
  parse's refusal prints it. `CARD` is the fields after `SCF`, or `linear`.
- `linear` keeps the folder's first two fields and sets the rest to
  `100 0.1 20`: twenty iterations of linear mixing before Broyden
  (`SCF 4.5 0 100 0.1 20` by default). That card converged all 22 NFPP
  sites whose SCF had given up on bad counts (BlueBEAR jobs 61388083 and
  61551513).
- It is neither the default nor a folder-wide switch, because it is not
  free. It took about 9 minutes a site more in a 208-atom cell. On one
  Na K EXAFS site that had converged without it, it moved χ(k) by 3.4% of
  its maximum, all below k = 2 Å⁻¹ (three XANES sites moved by at most
  0.0002 in μ).
- The site's manifest entry records the card as `scf` and where it came
  from as `scf_why`. A site farther than `--max-radius` from the defect
  reads another site's folder, so setup refuses a card for it and names
  the sites that have a calculation of their own.
- On a folder that has already run, run setup again with the same flags
  plus the card: only the named site's `feff.inp` changes, and the spectra
  already there are kept. `examples/feff_bluebear_submit.sh` then runs the
  sites that have no `xmu.dat`. A site that ran out of iterations has one:
  delete it first.
- `parse` records the card each site's `feff.inp` carries as `scf_card` in
  the spectrum's metadata, and the total lists the folders by card when
  they differ. A `feff.inp` whose card is not the manifest's (edited by
  hand after setup) warns once, and the input's card is the one recorded.

A second departure: a **XANES setup leaves out `LDOS`**.
- The card makes FEFF compute the l-projected density of states, one FMS pass per potential type, and nothing in this package reads it.
- In a 208-atom NFPP cell, it took 33.5 of a Na K-edge site's 53 minutes.
- `xmu.dat` came out identical without it (max |Δμ| 0.0000).

`--feff-tag LDOS='-30. 15. .1'` puts it back. The manifest lists what was left out as `dropped_cards`.

**Parsing reads each site's FEFF log, not only `xmu.dat`.** FEFF ends its
SCF in one of three ways and exits 0 after each (FEFF10
`src/POT/potsub.f90`):

| Log line | What FEFF did | `spec xas parse` |
|---|---|---|
| `Convergence reached in N iterations.` | spectrum from self-consistent potentials | reads it, `feff_scf = "converged"` |
| `:WARNING Convergence not reached; ran out of iterations.` | spectrum anyway, from the last iteration's potentials | **refuses it**, unless `--allow-unconverged` |
| `Bad counts found repeatedly - pot will exit now.` | gave up: no `pot.bin`, no spectrum | the missing-`xmu.dat` error quotes this line |

- The log is `feff.log` (what `examples/feff_bluebear_submit.sh` captures),
  else `log1.dat` (FEFF's own log of its potentials module). The last SCF
  line in it decides, since FEFF can run the SCF more than once.
- The check runs over every site before any spectrum is read, and goes
  through the same gate as VASP's NELM check (`_convergence.py`).
  `--allow-unconverged` (`allow_unconverged=True`) reads the sites anyway,
  warns, and lists each under `scf_convergence` in the spectra's metadata,
  with FEFF's line and the last charge distance. `spec sample` and
  `spec report` inherit both.
- A site with no log, or no SCF line in it, cannot be checked. It is read
  as before (hand-made folders and test fixtures have none) and marked
  `feff_scf = "not_checked"`. The total's `feff_scf` is one outcome when
  every site shares it, and otherwise lists the site directories by outcome.
- A spectrum beside a log that says "Bad counts" is left from another run
  and is refused like an unconverged one.

Seen in the NFPP campaign (1,114 sites): one site,
`Ti_Fe_C1_O2.04_+1/P/site-071`, ran out of iterations (30 of 30, charge
distance <= 0.0008 over the last six) and was parsed and summed before
this check existed; 22 gave up on bad counts.

#### When a site gives up on bad counts

FEFF ends a site with "Bad counts found repeatedly", and no spectrum,
when its SCF keeps counting more electrons in one angular-momentum channel
than the channel can hold.

- **The cause in NFPP.** The first Broyden step overshoots: the charge
  distance jumps from 0.17–0.84 to 1.55–1.94. In the next iteration the
  4p level of a Mo or Nb in the cluster drops out of the valence window,
  and FEFF's retry moves the window's floor to where Fe 3p and Na 2s are
  counted inconsistently. The same event hit 280 of the 1,114 sites; 258
  recovered on their own.
- **The fix: linear mixing before Broyden**, `SCF 4.5 0 100 0.1 20`. It
  converged all 22 sites (11 XANES and the same 11 as EXAFS, jobs 61388083
  and 61551513), each to a physical configuration. On three sites that
  had converged without it, it moved the XANES by at most 0.0002 in μ,
  with no edge shift. It adds about 9 minutes a site (25 against 16).
- **What did not work**: fixing the window's floor at −87 eV failed all
  11 sites and one that had converged before.
- **Checked for XANES only.** On one Na K EXAFS site that had converged
  without it, the card moved χ(k) by 3.4% of its maximum, all below
  k = 2 Å⁻¹, against a 1% criterion; on a Nb K site, by 0.03%. Rerun a
  whole EXAFS edge with one card if its sites are to be summed.
- **Setting it.** `--feff-site-scf SITE=linear` sets it for the named sites
  only, and their manifest entries record it (above, "One site can be given
  a card of its own"); `--feff-tag SCF='4.5 0 100 0.1 20'` sets it for a
  whole folder. The NFPP campaign predates the per-site option: it changed
  only the failed sites' `feff.inp` by hand and recorded each change in a
  `scf_override.yaml` beside it.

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

## 3. Implemented architecture

XAS input writing and output parsing now live in `backends/vasp.py`,
`backends/feff.py` and `backends/gpaw.py`. `xas.py` owns the shared site
selection, manifest, caching and multiplicity weighting. All engines return
the same `Spectrum` type to plotting and comparison functions.

The capability registry supplies the CLI's backend choices and the support
summary in `spec info`. It records current package support explicitly;
GPAW supports K-edge XAS/XANES and plane-wave RPA optical absorption/EELS
at q=0. Optical input/output is also separated from shared dielectric
analysis; see [the optical adapter contract](design.md#optical-adapters). Other techniques retain their
existing VASP workflows. See [the adapter contract and capability table](design.md#module-contract)
for extension instructions and compatibility guarantees.

The public XAS API and schema 1 manifests remain compatible, including legacy
manifests without a backend field, which continue to select VASP. Energy
references remain backend-specific metadata consumed by shared analysis.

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
