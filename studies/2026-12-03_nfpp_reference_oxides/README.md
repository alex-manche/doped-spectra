# Reference oxides and phosphates at NFPP's defect settings, for core-level and K-edge calibration (prepared 2026-12-03, NOT submitted)

## What

Relaxed bulk reference compounds of Mo, Ti, Nb and Fe in known oxidation states,
computed at **exactly the settings of the NFPP tier-1 XPS runs** (PBE+U, ENCUT 400,
U(Fe) = 4.0, U(dopant) = 2.0 on d, ISPIN 2, ICORELEVEL = 1 initial state, same POTCARs):

1. each compound is relaxed (ISIF 3, twice, the second pass from the first's CONTCAR);
2. an XPS static (`spec xps setup --method initial_state`) is run on the relaxed cell;
3. FEFF10 XANES gives the cation's K edge on the relaxed cell, with the package's defaults,
   as the NFPP campaign (`../2026-10-23_nfpp_xas`, in the nfpp clone) did.

## Why

The talk (6 Jan 2027) claims (a) Mo in Mo-doped NFPP never exceeds Mo4+ (the +1 cells carry
a Mo moment of ~2.6 mu_B, S = 3/2), against experiment, which assigns Mo6+ from Mo 3d5/2 =
232.41 eV (Chen et al., Materials 2024); (b) Fe 2p shifts distinguish Fe3+ hole states.
An oxidation state is read off a core level or an edge only against references. PR #73
(`spec sample --technique xps --dopant-line X --reference-compound DIR
--reference-alignment C --reference-be E`) puts a dopant's core level on a shift scale against a
reference compound computed at identical settings, and refuses a different functional, U, ENCUT,
POTCAR TITEL or XPS method. These are those references. For the K edges, FEFF on each relaxed
reference gives edge positions to compare with the NFPP dopant edges.

## Compounds

Structures: Materials Project (CC BY 4.0; Jain et al., APL Mater. 1, 011002 (2013),
DOI 10.1063/1.4812323; the API key already configured in `~/.pmgrc.yaml`, never printed or copied), each the ICSD-derived experimental structure as MP relaxed it, reduced to its
primitive cell and written to `structures/*.vasp` (committed). They are starting points: every
one is relaxed here at the NFPP settings. `structures/` is the source of record; no structure
was written by hand, and nothing was found on BlueBEAR first because the gateway cannot read
group storage (see "What was not done").

| task | compound | oxidation state | atoms | MP id / source | XPS level | K edge | magnetism |
|---|---|---|---|---|---|---|---|
| 1 (pilot) | MoO2, monoclinic P2_1/c (Mo-Mo pairs) | Mo4+ d2 | 12 | mp-559140 (ICSD 152316, 644064) | Mo 3d | Mo | FM start 2.0 mu_B/Mo; experiment is non-magnetic, see below |
| 2 | alpha-MoO3, Pnma (layered) | Mo6+ d0 | 16 | mp-20589 (19 ICSD entries) | Mo 3d | Mo | seed 0.6, expect 0 |
| 3 | Mo2(PO4)3, C2, NASICON-type | Mo3+ d3 | 34 | mp-32077, **hypothetical** (no ICSD entry, 0.009 eV/atom above hull) | Mo 3d | Mo | FM 3.0 mu_B/Mo |
| 4 | TiO2 rutile, P4_2/mnm | Ti4+ d0 | 6 | mp-2657 (ICSD 85495 +110) | Ti 2p | Ti | seed 0.6, expect 0 |
| 5 | Ti2O3 corundum, R-3c | Ti3+ d1 | 10 | mp-458 (ICSD 29286 +19) | Ti 2p | Ti | FM 1.0 mu_B/Ti; experiment is non-magnetic/narrow-gap |
| 6 | NbO2 rutile-type, P4_2/mnm (high-T phase) | Nb4+ d1 | 6 | mp-2533 (ICSD 645142, 75198, 645141, 27487) | Nb 3d | Nb | FM 1.0 mu_B/Nb |
| 7 | B-Nb2O5, C2/c | Nb5+ d0 | 14 | mp-604 (ICSD 16802, 71317, 188460, 188461) | Nb 3d | Nb | seed 0.6, expect 0 |
| 8 | LiFePO4 triphylite, olivine Pnma | Fe2+ d6 hs | 28 | mp-19017 (ICSD 155635 +41) | Fe 2p | Fe | FM, NUPDOWN 16 (4 Fe x 4) |
| 9 | FePO4 heterosite, olivine-type Pnma | Fe3+ d5 hs | 24 | mp-20361 (ICSD 184654, 154120, 92199, 99861, 290338) | Fe 2p | Fe | FM, NUPDOWN 20 (4 Fe x 5) |
| 10 | LiMoO2, layered R-3m (ideal cell) | Mo3+ d3 | 4 | mp-19338 (ICSD 165327, 68009, 63270; 0.048 eV/atom above hull) | Mo 3d | Mo | FM 3.0 mu_B/Mo |
| 11 (optional) | NbO2 low-T I4_1/a (Nb-Nb pairs) | Nb4+ d1 | 48 | mp-821 (ICSD 8244, 34425, 28500, 75197, 96, 88879) | Nb 3d | Nb | FM 1.0 mu_B/Nb |

Choices, and where I departed from the brief:

- **Nb2O5: B-Nb2O5** (14-atom primitive cell, real, ICSD). Every Nb sits in a distorted NbO6
  octahedron, as the Fe, Ti, Nb and Mo of NFPP do; H-Nb2O5 has 28 Nb in 140 atoms, T-Nb2O5 is
  partially occupied/disordered. B is the smallest fully ordered real polymorph.
- **NbO2: the rutile-type cell (6 atoms) is the default, I4_1/a (48 atoms) is optional task 11.**
  The real low-temperature structure has Nb-Nb pairs. At 48 atoms it costs ~600 core-h of the
  ~945 the whole set would (estimate.py), so it is not in the default batch; rutile NbO2 is the
  high-temperature phase and an acceptable Nb4+ d1 environment for the shift scale, but not the
  experimental one. Run task 11 if the Nb4+ reference matters for the talk.
- **Fe: two phosphates, no FeO / Fe2O3**, as the brief prefers: LiFePO4 / FePO4 share the
  olivine skeleton, Fe site and PO4 groups, so only the oxidation state differs. Fe in NFPP is
  FM in all runs (MAGMOM 4.0), so both are FM here; the real compounds order antiferromagnetically
  below ~50-100 K, which a core-level shift does not see.
- **Mo3+: two references, because neither is ideal.** *LiMoO2 (task 10)* is a real, ICSD-derived
  layered Mo3+ d3 oxide (4-atom ideal R-3m cell), but the real material trimerises into Mo3
  clusters, which this cell does not have, and it is a metal. *Mo2(PO4)3 (task 3)* is a NASICON-type
  Mo3+ phosphate in MoO6 octahedra, the closest chemistry to NFPP, but it is **hypothetical**: MP has no
  ICSD entry for any of its eight Mo2(PO4)3 polymorphs (checked), and it is 0.009 eV/atom above the hull.
  No experimentally known small-cell Mo3+ phosphate is in MP; MoCl3 is excluded by the brief. Both
  calibrate the Mo d3 position on *this calculation's* shift scale, which is what the claim needs, and neither
  can be tied to a measured spectrum. MP's own moment for Mo2(PO4)3 is 1.5 mu_B/Mo, not 3: the free
  moment here may not be d3 either; that is reported, not assumed.
- **Li: `Li_sv`** (10Sep2004, 1s semicore as valence), the Materials Project's choice, since
  NFPP has no Li to match. It is not a shared element, so no TITEL comparison with NFPP applies.
- **MoO2, Ti2O3, NbO2 are metals or Peierls-dimerised d-electron systems with a non-magnetic
  experimental ground state.** At U = 2 and an FM start the moment may stay near the nominal
  d count or collapse. Both are valid outcomes for a calibration at *NFPP's settings* (the NFPP
  Mo has a moment), so the criterion below reports the moment and its class instead of failing it.

## Settings, copied from the NFPP runs (not from memory)

Read 2026-12-03 through the gateway (`bluebear.sh` with `BB_REPO` pointing at the nfpp clone; read-only)
from `doped-spectra-nfpp/claude_runs/2026-10-23_nfpp_tier1/runs/xps/{bulk,Mo_Fe_C1_O2.04_+1,Nb_Fe_C1_O2.04_+1,Ti_Fe_C1_O2.04_+1}/INCAR`.
Frozen copies are in `nfpp_tier1_incars/`, and `dryrun.py` compares every tag of them with this
folder's INCARs.

| tag | NFPP tier-1 XPS INCAR | here (XPS static) | here (relaxation) |
|---|---|---|---|
| GGA | not written (POTCAR default, PBE) | `GGA = PE`, written explicitly; same functional | same |
| ENCUT / PREC | 400.0 / Accurate | same | same |
| ISPIN | 2 | 2 | 2 |
| LDAU, LDAUTYPE | True, 2 (Dudarev) | same | same |
| LDAUL / LDAUU / LDAUJ | d (2) on Fe and the dopant, -1 elsewhere; U(Fe) = 4.0, U(dopant) = 2.0, J = 0 | same, in each POSCAR's species order | same |
| LMAXMIX, LASPH, LREAL, ADDGRID | 4, True, False, True | same | same |
| ISMEAR, SIGMA | 0, 0.05 | same | same |
| ALGO, EDIFF, NELM | All, 1e-06, 500 (the campaign's recipe) | same | same |
| ICORELEVEL, IBRION, NSW | 1 (initial state), -1, 0 | same | n/a: IBRION 2, ISIF 3, NSW 300, EDIFFG -0.01 (my choice, see below) |
| LWAVE, LCHARG | False | False | False |
| MAGMOM, NUPDOWN | per cell | FM seeds (table above); NUPDOWN only for the two Fe phosphates | same |
| added here | | KPAR = 8 (performance only) | KPAR = 8 |
| POTCAR | Na_pv 19Sep2006, Fe 06Sep2000, P 06Sep2000, O 08Apr2002, Ti_sv 26Sep2005, Nb_sv 25May2007, Mo_sv 02Feb2006 | built from `/rds/homes/m/manchea/POT/PBE/potpaw_PBE.54` with an explicit element -> variant map (`refcommon.POTCAR_VARIANTS`): Li_sv, Na_pv, Ti_sv, Nb_sv, Mo_sv, **Fe (not Fe_pv)**, P, O | same file |

- **POTCAR TITELs, cross-checked three ways.** (i) The 73 tier-1 Slurm logs list the TITELs the
  production runs used (Na_pv 19Sep2006, Fe 06Sep2000, P 06Sep2000, O 08Apr2002, Ti_sv 26Sep2005,
  Nb_sv 25May2007, Mo_sv 02Feb2006): they equal `EXPECTED_TITELS`. (ii) The local PBE.54 library
  carries the same TITELs. (iii) `prepare.py` on BlueBEAR compares every shared element's dataset
  **line for line**, apart from the SHA256/COPYR header lines (which the PBE.54 library adds,
  the older production copies lack, and VASP does not read), with the production relaxations' POTCARs in `michael_archive`
  (`refcommon.PRODUCTION_POTCARS`, read-only) and stops if any differs. Checked on BlueBEAR 2026-12-03: all seven shared datasets
  (Na_pv, Ti_sv, Nb_sv, Mo_sv, Fe, P, O) are identical apart from those four header lines. Fe_pv 02Aug2007 (the bulk/DFPT family) cannot
  enter: `job.sh` accepts only the listed TITELs and refuses any other.
- **XPS method** is what `xps_manifest.yaml` of the tier-1 runs records: `initial_state`
  (ICORELEVEL = 1). PR #73's settings check refuses a final-state run against it.
- **k-points.** Gamma-centred, N_i = max(1, int(L |b_i| + 0.5)) with L = 25 A, which is VASP's
  automatic length mode. NFPP is Gamma-only on an 18 x 10.6 x 13 A cell (N a = 13-18 A), so this is
  1.4-1.9 x denser, which the metallic and narrow-gap references need. It is a chosen density,
  **not a convergence study**; the meshes are in the dry-run output below. The static uses the
  same rule on the relaxed cell. A Mo 3d k-convergence check on the pilot (L = 35) is the first thing
  to add if the Mo shift is argued to 0.1 eV.
- **Relaxation settings** (IBRION 2, ISIF 3, NSW 300, EDIFFG -0.01, two passes) are *my choice*: the
  source relaxations' INCARs in `michael_archive` were not readable through the gateway
  (below), and those are fixed-cell defect relaxations anyway. Two passes because ENCUT 400 is
  NFPP's, not a cell-relaxation cutoff: the second pass restarts the basis set on the relaxed cell
  (Pulay stress). ALGO = All is the NFPP recipe; the tier-1 retry on "EDWAV: internal error"
  (NELMDL) is in `job.sh`.
- **vasp_std**, not vasp_gam (these have k-meshes).
- INCARs are written textually; no pymatgen `Incar` round trip (it would turn MAGMOM into a
  bracketed list VASP cannot read).

## Pass criterion (written before any run)

A compound counts only if all of these hold, as `refcheck.py summary` reads them from VASP's own
files (not from the Slurm state: a run that reaches NELM exits 0 in VASP and 1 in `job.sh`):

1. **Relaxation converged.** At every ionic step of both passes the SCF stopped before NELM
   (the step's own number from OSZICAR, and no "EDIFF was not reached" in OUTCAR), VASP
   printed "reached required accuracy", and the last max force is below 0.02 eV/A.
2. **XPS static converged.** SCF below NELM = 500, no "EDIFF was not reached", and the final
   density holds NELECT electrons (to 1e-3) and, where NUPDOWN is fixed, its moment (to 1e-2).
3. **Settings identical to NFPP.** `dryrun.py` passes (every NFPP XPS tag present and equal),
   the OUTCAR's TITELs equal the expected list, and `prepare.py`'s byte comparison with the
   production POTCARs passed. PR #73's own check (`reference_settings_check`) then runs in
   `sample_dopant_line.sh` and must not refuse.
4. **Moments and oxidation states** (PAW-projected moments of the XPS static, mu_B per cation;
   windows in `compounds.yaml`, with the nominal count they come from):

   | compound | nominal | window | kind |
   |---|---|---|---|
   | MoO3, TiO2, Nb2O5 (d0) | 0 | -0.1 to 0.1 | **strict** |
   | LiFePO4 Fe2+ (NFPP bulk Fe2+ is 3.76) | 4 | 3.5 to 4.1 | **strict** |
   | FePO4 Fe3+ | 5 | 4.0 to 4.6 | **strict** |
   | MoO2 Mo4+ d2 (the brief: ~2 mu_B per Mo in FM MoO2) | 2 | 1.2 to 2.2 | reported |
   | Mo2(PO4)3, LiMoO2 Mo3+ d3 (NFPP's +1 cells: ~2.6, S = 3/2) | 3 | 2.2 to 3.2 | reported |
   | Ti2O3 Ti3+ d1, NbO2 Nb4+ d1 | 1 | 0.5 to 1.1 | reported |

   "Reported" compounds are metals or Peierls-dimerised, where the experimental ground state is
   non-magnetic: a collapsed moment is recorded with its class (`as expected`, `collapsed`,
   `reduced or enhanced`) and does not fail the compound, but it must be named in the talk.
   A strict compound outside its window fails, and its XPS number is not used.
5. **Pilot (task 1) specifically:** MoO2 passes 1, 2 and 3; its moment class is read; its measured
   core-h replace the estimate below before tasks 2-10 are asked for.
6. **FEFF:** every site writes `xmu.dat` with the SCF converged (`feff.log`: no "Bad counts
   found repeatedly", which `job_feff.sh` answers once with the campaign's fix and records).

Reported, not judged: the cell-volume change of each relaxation (PBE, no dispersion, so alpha-MoO3's
layer spacing is expected to grow); the spread of each reference's own core-level over its
inequivalent sites; each FEFF edge position (`edge_position.py`).

## Cost

An estimate from cell size, to be replaced by the pilot's measurement. `estimate.py` scales
the one measured NFPP XPS run (208 atoms, Gamma, vasp_gam, 130 SCF steps = 33 core-h, from
`../2026-10-23_nfpp_tier1` README "Cost") by nspin x nk(irreducible) x NB^2 x NPW, x4 for vasp_std
against vasp_gam, /0.6 parallel efficiency on 32 ranks, with 414 SCF steps a compound (relaxation
pass 1: 40 + 6 per ionic step for 30; pass 2: 40 + 6 x 4; static 130):

| task | compound | atoms | k-mesh (irreducible) | electrons | core-h | wall, 32 ranks |
|---|---|---|---|---|---|---|
| 1 | MoO2 (pilot) | 12 | 5x5x5 (39) | 104 | 21 | 0.7 h |
| 2 | MoO3 | 16 | 7x6x2 (32) | 128 | 40 | 1.3 h |
| 3 | Mo2(PO4)3 | 34 | 3x3x3 (10) | 230 | 94 | 2.9 h |
| 4 | TiO2 | 6 | 8x5x5 (30) | 48 | 2 | 0.1 h |
| 5 | Ti2O3 | 10 | 6x6x5 (55) | 84 | 17 | 0.5 h |
| 6 | NbO2 rutile | 6 | 9x5x5 (30) | 50 | 3 | 0.1 h |
| 7 | Nb2O5 B | 14 | 5x5x4 (51) | 112 | 43 | 1.3 h |
| 8 | LiFePO4 | 28 | 5x4x2 (18) | 160 | 51 | 1.6 h |
| 9 | FePO4 | 24 | 5x4x3 (18) | 148 | 43 | 1.4 h |
| 10 | LiMoO2 | 4 | 11x11x5 (168) | 29 | 3 | 0.1 h |
| | **tasks 1-10, VASP** | | | | **317** | |
| | FEFF, 11 absorber sites at 16-23 min (NFPP campaign) | | | | ~4 | |
| | parse and sums | | | | ~1 | |
| | **default batch** | | | | **~325 core-h** | longest task ~3 h |
| 11 | NbO2 I4_1/a (optional) | 48 | 5x3x3 (21) | 400 | 628 | 72 ranks: ~9 h |

Treat the VASP numbers as good to a factor of 3 (100-1,000 core-h for the batch): the anchor is a
208-atom Gamma-only run and the step counts are tier-1's. `job.sh` asks for 24 h on 32 cores per
task, which is far more than any default task needs; the optional task 11 asks 72 ranks.
For scale, the NFPP tier-1 runs cost 4,960 core-h.

## Run it

All submissions go through the gateway, from the repo root, one approval per call. The folder
must be on BlueBEAR's clone first (merged to its branch and pushed; the gateway pulls
fast-forward only and never switches branch), and that clone must contain PR #73 for the
`--reference-compound` route (main 907b4d0 or later).

```bash
# 1. the pilot: prepare.py (POTCARs + production check), then array task 1 = MoO2
bash bluebear.sh submit 2026-12-03_nfpp_reference_oxides
bash bluebear.sh log 2026-12-03_nfpp_reference_oxides

# read the pilot: pass criterion 1-3 and 5, and its cost (sacct -j JOB --format=JobID,Elapsed,CPUTime)
bash bluebear.sh sbatch 2026-12-03_nfpp_reference_oxides parse.sh
bash bluebear.sh fetch 2026-12-03_nfpp_reference_oxides

# 2. the rest of the default batch, tasks 2-10 (refuses until the pilot has converged)
bash bluebear.sh submit 2026-12-03_nfpp_reference_oxides

# 3. FEFF K edges, tasks 1-10 (refuses until all ten have relaxed)
bash bluebear.sh submit 2026-12-03_nfpp_reference_oxides

# optional: NbO2 in its real I4_1/a structure, 72 ranks (job_big.sh = array 11)
bash bluebear.sh sbatch 2026-12-03_nfpp_reference_oxides job_big.sh
```

`run.sh` is the same thing on the login node (`bash run.sh`, three calls); it keeps its stage in
`runs/.stage` and says what it submitted. The equivalent raw commands are
`sbatch --array=1 job.sh`, `sbatch --array=2-10 job.sh`, `sbatch --array=1-10 job_feff.sh`.
Stay on this branch while the arrays are queued: `job.sh` is tracked here and nowhere else.

## Parse

On a compute node only. After the batch (or after the pilot, which parses only MoO2):

```bash
bash bluebear.sh sbatch 2026-12-03_nfpp_reference_oxides parse.sh
```

`parse.sh` writes, in `results/`: `<name>.json` (`refcheck.py summary`: convergence, forces, moments
per species, TITELs, verdict per criterion), `<name>_xps.json` (`spec xps parse --dir
runs/<name>/xps --levels <level>`), `<name>_<El>_xanes.json` (`spec xanes parse --dir
feff/<name>/<El>`), and `summary.yaml`.

**PR #73's route** (each NFPP dopant's level against each reference compound):

```bash
bash bluebear.sh sbatch 2026-12-03_nfpp_reference_oxides sample_dopant_line.sh
# C_REF=<eV> sbatch sample_dopant_line.sh   to take another reference alignment
```

which runs, for Mo (3d: MoO2, MoO3, Mo2(PO4)3, LiMoO2), Ti (2p: TiO2, Ti2O3) and Nb (3d: NbO2, Nb2O5, and
NbO2 I4_1/a if it ran), for the oxidising and reducing tier-1 limits:

```bash
spec sample --technique xps --dopant-line Mo --level 3d --linewidth 1.0 --radius 6 \
    --reference-compound runs/MoO2/xps --reference-alignment 0 \
    --bulk $TIER1/runs/xps/bulk --defects results/dopant_defects_Mo_oxidising.yaml \
    --output-dir results/dopant_line/Mo_3d_vs_MoO2_oxidising
```

`results/dopant_defects_<X>_<limit>.yaml` is `make_dopant_defects.py`'s: tier-1's `X_Fe_*` states only
(`spec sample` refuses a cell without X atoms), with their concentrations, alignments and absolute paths
into tier-1 (read-only). `--reference-be` takes a measured binding energy for a reference
(`REF_BE_MoO3=<eV>`); none is assumed.

**Fe 2p (claim b)** has no `--dopant-line` route: Fe is a host species of NFPP, so its line is a host line.
Compare the references' `<name>_xps.json` Fe 2p to NFPP's tier-1 Fe 2p parses
(`../2026-10-23_nfpp_tier1/parsed/xps/*.json`), after the alignment below.

**FEFF edge positions**, the same number for references and NFPP dopant sites:

```bash
python edge_position.py feff/MoO2/Mo feff/MoO3/Mo feff/Mo2PO43/Mo \
    /rds/projects/s/scanlodo-nexgenna/doped-spectra-nfpp/claude_runs/2026-10-23_nfpp_xas/runs/xanes/Mo_Fe_C1_O2.04_+1/Mo
```

FEFF's absolute edge energy carries a method offset, so only differences between FEFF runs at the same settings
mean anything. The NFPP dopant site is the one at distance 0 from the defect in its folder.

### What this does not settle (read before the talk)

- **`--reference-alignment` is not computable between two crystals.** Two compounds share no far
  field, so the shift scale rests on C_ref, which is an input. `C_ref = 0` takes each cell's own
  average electrostatic potential as its zero, and the package says so: it is an approximation of the
  order of the difference of the two compounds' mean potentials, which can be as large as the
  Mo4+ -> Mo6+ shift (~3 eV) the claim is about. Do not quote a shift against `C = 0` as an oxidation-state
  result. Two honest options: (a) anchor on a species both cells have, e.g. P 2p of Mo2(PO4)3 /
  LiFePO4 / FePO4 against NFPP's bulk P 2p (the same PO4 group), and set C_ref so the anchors agree;
  (b) show the shift scale for several C_ref and say which conclusions survive all of them (the
  *ordering* Mo3+ < Mo4+ < Mo6+ in one scale, and the NFPP Mo against it, is robust to the choice only
  if the references share an anchor). This needs a decision, not more compute.
- **PBE+U at U = 2 eV on Mo d is the same approximation that produced the +1 cells' Mo state**; a
  reference at the same level calibrates the DFT scale, it does not test whether U = 2 is right for
  Mo. If the talk says "against experiment", the experiment's Mo6+ is MoO3-like in a phosphate
  matrix and the DFT scale can only be tied to it through MoO3's computed-vs-measured level (supply `REF_BE_MoO3`).
- Initial-state core levels, no final-state screening: shifts between different oxidation states
  are underestimated by the screening, which is largest for localised d electrons.

## Dry run (done locally, 2026-12-03; nothing submitted)

`dryrun.py` writes everything into a scratch directory (never into this folder), using the local PBE.54
copy of the POTCARs (`--no-production`) and the package of main 907b4d0. It checks: INCAR syntax
(`TAG = value`, no brackets or commas, known tags only); MAGMOM and LDAU list lengths against each
POSCAR; POTCAR order and TITELs against the expected map; each XPS INCAR tag for tag against the
frozen NFPP INCARs; array index -> folder (`dirs.txt` line N = `runs/<compound N>`); the XPS setup with its
manifest; the FEFF setups; `bash -n` of every script. Result: **DRY RUN PASSED**, all 11 compounds. The
XPS INCARs equal NFPP's tag for tag (extra here: `GGA = PE` and `KPAR = 8` only).

```bash
python dryrun.py $SCRATCH --library ~/Documents/Bham/MY_PSP/POT_GGA_PAW_PBE_54 \
    --python ~/miniconda3/envs/doped/bin/python --repo <repo>
```

Not testable without BlueBEAR and VASP: the production POTCAR byte comparison (`prepare.py`),
`refcheck.py` on a finished run (its OUTCAR readers were tested on `tests/data/NFPP_bulk_LEFG_OUTCAR`:
NELECT, density, forces, pressure, per-species moments, TITELs), FEFF itself, and `job.sh` end to end.

## Files

- `compounds.yaml`: the table above, as data. `structures/`: the starting cells (MP ids in the POSCAR comment line).
- `refcommon.py`: the settings, POTCAR map, k-mesh rule, INCAR writer. `prepare.py`: relaxation inputs and POTCARs (login node).
- `make_xps.py`: the XPS static from the relaxed CONTCAR, via `spec xps setup`. `make_feff.py`: FEFF folders. Both run inside the jobs.
- `job.sh` (array: relaxation then XPS), `job_big.sh` (task 11), `job_feff.sh` (array), `run.sh`, `parse.sh`, `sample_dopant_line.sh`.
- `refcheck.py`, `summarise.py`, `edge_position.py`, `make_dopant_defects.py`, `estimate.py`, `dryrun.py`.
- `nfpp_tier1_incars/`: the NFPP XPS INCARs this was copied from.
