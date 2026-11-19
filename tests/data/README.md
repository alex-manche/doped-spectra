# tests/data/ — real VASP output provenance

Everything under this directory is **real VASP output** — VASP 6.6.0 (build `06Mar2026`,
`vasp.6.6.0 06Mar2026 (build Mar 23 2026 15:18:43) complex`) unless its row
below says otherwise (`CdTe_vCd-2_dNELECT_head_OUTCAR` is VASP 5.4.4) — not
hand-written/synthetic text — used to pin each module's parser against
actual output rather than only against fixtures built to match a parser's
own assumed format (see each module's docstring, "TODO(first real
OUTCARs)"/"What's confirmed vs not", for what depended on this and what
still doesn't).

**Default system** (everything in the first table below): bulk CdTe (no
defect), 2x2x2 supercell of the conventional 8-atom zinc-blende cubic cell →
64 atoms, POSCAR/POTCAR order **32 Cd then 32 Te** (ions 1-32 Cd, 33-64 Te).
Shared calculation settings (`PREC=Accurate`, `ENCUT=450 eV`, `EDIFF=1e-8`,
`ISMEAR=0`/`SIGMA=0.01`) — this project's `inputs.py` `_BASE` INCAR block.
The **second** table lists the fixtures that are deliberately *not* that
system, each because bulk CdTe cannot exhibit the thing being pinned.

| File(s) | Technique | Module | INCAR tags of note | k-mesh |
|---|---|---|---|---|
| `CdTe_bulk_LCHIMAG_OUTCAR` | NMR shielding | `nmr.py` | `LCHIMAG=T ICHIBARE=1 DQ=0.001 NLSPLINE=T LNMR_SYM_RED=T` | Gamma-only (1x1x1) |
| `CdTe_bulk_ICORELEVEL1_OUTCAR` | XPS initial-state | `xps.py` | `ICORELEVEL=1` | Gamma-only (1x1x1) |
| `CdTe_bulk_XAS_TeK_OUTCAR` + `CdTe_bulk_XAS_manifest.yaml` | XAS (Te K edge, SCH) | `xas.py` | `ICORELEVEL=2 CLNT=3 CLN=1 CLL=0 CLZ=1.0 CH_LSPEC=T CH_SIGMA=0.3 CH_NEDOS=1000`, **`NBANDS=346` (VASP's own ground-state default, NOT overridden — see below)** | Gamma-only (1x1x1) |
| `CdTe_bulk_IR/` (`phonopy_disp.yaml`, `phonon_displacements/disp-{001,002}/vasprun.xml`, `born_charges/OUTCAR`) | IR (Phonopy force sets + Born charges) | `ir.py` | displacements: `IBRION=-1` (forces only, Phonopy drives the displacement); `born_charges/`: `LEPSILON=T LPEAD=T NCORE=1` | Gamma-only (1x1x1) |

Generated: **2026-08-12** (per each OUTCAR's own `executed on` timestamp).

### Fixtures that are deliberately not bulk CdTe

| File(s) | System | Technique | Why not bulk CdTe |
|---|---|---|---|
| `CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR` | CdTe with a **neutral Cd vacancy**, Cd31Te32 (63 atoms), `ISPIN=1`, `LZORA=T` | NMR shielding | Bulk CdTe is cubic: **span = skew = 0 on every site**, so it can distinguish neither the two summary columns nor a mislabelled Haeberlen axis. Generated 2026-09-11. |
| `H_one_atom_LHYPERFINE_OUTCAR`, `H_two_atom_LHYPERFINE_OUTCAR` | one / two isolated H atoms in a 10 Å box, `ISPIN=2`, `LHYPERFINE=T` | NMR hyperfine | CdTe is diamagnetic and has no hyperfine coupling at all. Generated 2026-09-11. |
| `NFPP_bulk_LEFG_OUTCAR` | **NFPP** — Na4Fe3(PO4)2(P2O7), Na32Fe24P32O120 (208 atoms), PBE+U (U=4 on Fe), `ISPIN=2`, static | NMR EFG | Cd and Te are both I=1/2: a perfect CdTe site has **no EFG signal to parse at all**. Generated 2026-09-11. |
| `CdTe_vCd-2_dNELECT_head_OUTCAR`, `CdTe_vCd-2_fnv_parsed.json` | CdTe with a **−2 Cd vacancy**, Cd31Te32 (63 atoms), `NELECT=566` (neutral 564), `LSORBIT=T`, `NSW=0`/`IBRION=-1`, `LVHAR=T`, `LORBIT=11`, ENCUT 450 eV, single point with SOC | Potential alignment (`charge.py`) | Every other fixture here is **neutral**, and the two bugs this one caught fire only on charged cells. VASP **5.4.4.18Apr17**, executed **2020-05-09**. See below. |
| `La2Ti2Se2O5_latiose/` (`dfpt_IBRION8/`, `elastic_IBRION6/`, `loptics/`, `phonopy_setup/`, `reference.json`, `provenance.yaml`) | **La2Ti2Se2O5** ("latiose", Ln-M-O-Ch), 11 atoms, body-centred tetragonal with c along z, point symmetry D4h; PBEsol, ENCUT 620; IBRION 8 and IBRION 6 (ISIF 3) on a Γ-centred 11×11×11 mesh, LOPTICS (`NEDOS=2000 CSHIFT=0 ICORELEVEL=1`) on 7×7×7 | IR from DFPT (both the vasprun.xml and the OUTCAR route), elastic moduli, optics, the IR parse's refusal of a phonopy setup without outputs (`tests/test_lnmoch_fixture.py`) | CdTe is cubic: its three shear constants are equal, so a wrong Voigt reordering of VASP's XY YZ ZX columns cannot show, and its DFPT runs are 6.6.0 only. These are **VASP 5.4.4** (2023), whose OUTCAR prints every NEDOS point. Their Born tensors are symmetric by site symmetry, so they cannot test the tensors' orientation. The group's runs, owner agreed 2026-11-17; extracted by `scripts/lnmoch_fixtures/extract_fixture.py`, which cuts the OUTCARs' band-energy tables and vasprun.xml's `<projected>` and refuses to write unless every reader gives the same result on the cut copies as on the originals. Sources and SHA-256 in `provenance.yaml`. |
| `TNb2O5_Li_polaron/` (`INCAR_relax`, `CONTCAR`, `KPOINTS`, `xps_final/site-*/INCAR`, `provenance.yaml`) | **Li1Nb64O160** (T-Nb2O5 with one Li), a Nb 3d small polaron on Nb 62, PBE+U (U = 4 on Nb d), `ISPIN=2 NUPDOWN=1`, MAGMOM 1.0 on the polaron | Final-state XPS setup: the absorber split on a real magnetic cell (`tests/test_xps.py::test_the_absorber_split_on_a_real_nupdown_1_polaron_cell_writes_the_hand_corrected_inputs`) | The split's per-species (LDAUL/U/J) and per-atom (MAGMOM) rewrite was only tested on synthetic cells. These nine INCARs were corrected by hand before ce6f274 made the package do it, so they are an independent answer. Inputs only, no output; POTCARs not included (Nb_pv, O, Li_sv). The user's own run (`nb2o5/doped-spectra-test` on BlueBEAR), SHA-256 in `provenance.yaml`. |
| `Li2NiO3_hse_prim_PDOS/` (`vasprun.xml.gz`, `INCAR`, `KPOINTS`, `POSCAR`, `reference.json`, `provenance.yaml`) | **Li2NiO3**, 24-atom cell, HSE06, `ISPIN=2 NUPDOWN=0 LORBIT=11 NEDOS=2000` | Photoemission (`tests/test_photoemission.py::test_pin_against_real_pdos_vasprun`) | No CdTe fixture has a partial DOS, and this one is magnetic-capable (ISPIN 2) and hybrid. **VASP 6.4.2** (2025-08-01). The group's run (`data/Li2NiO3/defects/bulk/hse/prim`), owner agreed 2026-11-17; extracted by `scripts/li2nio3_fixtures/extract_pdos_fixture.py`, which cuts vasprun.xml's `<projected>` and refuses to write unless the spectra are the same on the cut copy as on the original. Sources and SHA-256 in `provenance.yaml`. |
| `Li2NiO3_v_Li_entry/` (`v_Li_C2_O1.99_0.json.gz`, `provenance.yaml`) | **Li2NiO3** neutral Li vacancy, 119 atoms, HSE06, `ISPIN=2 NUPDOWN=1`, NELECT 677: one entry of the group's doped JSON | Setting every technique up from a real doped entry (`tests/test_li2nio3_entry.py`) | The only doped-native group dataset, and its NUPDOWN = 1 kind: hybrid, magnetic and odd-electron at once, so every guard on a doped source fires. The other 40 entries, `eigenvalue_data` and the two vasprun dicts are cut (44 kB); `scripts/li2nio3_fixtures/extract_entry_fixture.py` refuses to write unless eight setups write the same 733 files from the cut entry as from the whole one. Owner agreed 2026-11-17. |
| `Y2Ti2O5S2_efnv/` (`efnv_records.json`, the four runs' `CONTCAR`s under `host/`, `inter_16_S_6/`, `inter_16_S_2/`, `vac_3_S_2/`, `provenance.yaml`) | **Y2Ti2O5S2** HSE defect cells (199 atoms): the eFNV records of S_i at q = +6 and +2 and V_S at q = +2, rebuilt from their site potentials, with doped's correction at defect-region radii of 5-10 A and its default | Potential alignment from a doped entry and its plateau check (`tests/test_efnv_plateau.py`) | The one real charged case where the far-field potential has no plateau: the q = +6 correction moves 2.8 eV across radii, and the 2023 and doped 3.2.1 analyses differ by that. Pins what the package reads from it beside two controls, and that it warns on the q = +6 record only. The CONTCARs give the plateau check the inner sites' positions; from them pydefect's Ewald sum returns the stored far-field values to 4e-7 V. The group's runs, owner agreed 2026-11-17. |
| `CdTe_vCd-2_charged_pair/` (`bulk/` and `defect/`, each `OUTCAR`+`POSCAR`+`INCAR`+`KPOINTS`, plus `parsed_entry.json`) | CdTe 64 atoms + v_Cd(−2), Cd31Te32, `NELECT=566`, static PBE SCF, ENCUT 450, Γ-centred 2×2×2, **`LVHAR=.TRUE.`** | Potential alignment, eFNV branch + two-route cross-check | The archived charged run has no core-potential block, so `doped` could only take the FNV route. This pair was **recomputed so both schemes run on the same potentials**. VASP **6.6.0**, executed **2026-09-18**. See below. |
| `CdTe_vCd0_IR_near/` | the relaxed neutral Cd vacancy, Cd31Te32 (63 atoms): the 168 statics of the 28 atoms within 6 Å (±0.01 Å along x, y, z), trimmed and gzipped; the Born charges; the full 378-static result (`reference_full_fd.json`); `provenance.yaml` with the SHA-256 of every source file | Hybrid Hessian on a real defect (`tests/test_vcd0_hybrid_scripts.py`, `scripts/vCd0_hybrid_hessian/`, `studies/2026-10-15_vCd0_mlip/check.py`) | The Te–Te dimer and two Cd moved 0.5 Å are what the fillers must get right; bulk has neither. `ISPIN=2`, ENCUT 450, Γ only. VASP **6.6.0**, run **2026-08-12**; extracted **2026-10-18** by `scripts/vCd0_hybrid_hessian/extract_fixture.py` at 2f32dff from `cdte_ir/pbe/v_Cd_0/_IR` on BlueBEAR. |
| `CdTe_eps_displacement_noise.json` | bulk CdTe 64 atoms with one Cd moved ±0.005, 0.01, 0.02 and 0.04 Å along x: the electronic dielectric tensor of 20 statics (LEPSILON at EDIFF 1e-8 and 1e-6, LCALCEPS at 1e-8), `ISPIN=2` with zero moments, ENCUT 450, Γ only | The `--with-epsilon` defaults (`ir.WITH_EPSILON_EDIFF`, `ir.LCALCEPS_MIN_DISTANCE_ANG`; `tests/test_atomic_raman.py`) | Undisplaced bulk has no dε/du to stand above the noise. The nine numbers of each tensor as `vasprun.xml` prints them, with the SHA-256 of each source file. VASP **6.6.0**, run **2026-10-18** (BlueBEAR job 57850494 and its resubmission; inputs from `studies/2026-10-15_eps_displacement_noise/generate.py`), extracted **2026-11-15**. |
| `CdTe_sign_a0.99_ISPIN2_OUTCAR`, `CdTe_sign_a1.01_ISPIN2_OUTCAR`, `CdTe_elastic_IBRION6_ISPIN2_OUTCAR.gz` | primitive CdTe (2 atoms) at 0.99 and 1.01 of a0 = 6.5434 Å, statics; and at a0, `IBRION=6`, `ISIF=3`; `ISPIN=2`, ENCUT 450, Γ-centred 8×8×8 | XRD: the sign of VASP's printed stress (`xrd.VASP_STRESS_SIGN`), the elastic-moduli reader | Bulk, but strained: no other fixture has two volumes, and ISPIN = 1 stresses of this build are wrong. VASP **6.6.0**, executed **2026-10-17** (BlueBEAR job 57845878; inputs from `studies/2026-10-15_xrd_stress_sign/generate.py`). |
| `CdTe_doped_thermo/CdTe_LZ_thermo_wout_meta.json.gz` | CdTe intrinsic defects (v_Cd, v_Te, Cd_Te, Te_Cd, Cd_i, Te_i), band gap 1.499 eV, chemical potential limits `Cd-CdTe` and `CdTe-Te`, bulk DOS included | Dark defect state for TAS (`from_doped.dark_defect_state`) | Not VASP output at all: a doped `DefectThermodynamics`, parsed by doped from its authors' CdTe runs. **doped's own example**, so doped's numbers are the reference. See below. |
| `CdTe_prim_LOPTICS/lvel_isym0/`, `CdTe_prim_LOPTICS/no_lvel_symmetry_on/` (each `vasprun.xml.gz` + `WAVEDER`) | CdTe **primitive cell** (2 atoms), PBE, Γ-centred 4×4×4, `LOPTICS=T NBANDS=24 NEDOS=2000 ISMEAR=0 SIGMA=0.05`. `lvel_isym0` adds `LVEL=T ISYM=0` (36 k-points); `no_lvel_symmetry_on` has neither (8 irreducible k-points) | Transient absorption (`tas.py`) | TAS needs a WAVEDER on a dense mesh, which the Γ-only 64-atom cells cannot give. These are **PyTASER's own fixtures**, so they are also the reference for its numbers. VASP **6.3.0**, not 6.6.0. See below. |

### The one exception: `scf_convergence/` is synthetic

`scf_convergence/` holds the only hand-written files here. They pin
`_convergence.py`, which refuses a run whose SCF stopped at NELM. Every
real fixture above converged, so none of them can show a refusal. Each
file is cut down to the lines the check reads, in VASP 6.6.0's own
formats:

| Directory | What it is | Expected |
|---|---|---|
| `nelm_reached/` | `INCAR` (NELM = 12, EDIFF = 1E-06) and an `OSZICAR` of 12 steps, last dE -1.3E-04. The step lines are those of a real ALGO = All run that reached NELM = 200 (T-Nb2O5, `CGA:` prefix), renumbered | refused |
| `converged/` | the same, converged in 9 steps, last dE -4.1E-07 | passes |
| `two_stage_optical/` | the NFPP tier-1 optical layout: `INCAR.stage1`/`OSZICAR.stage1` (ALGO = All, converged), then `INCAR` (ISTART = 1, ALGO = Exact, NELM = 1, LOPTICS) and a one-step `OSZICAR`. Its `DIA:` prefix is not confirmed against a real Exact run; the check does not read it | passes |
| `vasprun_nelm/` | a `vasprun.xml` with NELM = 4 in `<parameters>` and four `<scstep>`s, in the layout of `CdTe_bulk_IR/`'s | refused |
| `outcar_nelm/` | an `OUTCAR` with the INCAR echo, the parameter block (NELM = 4), four `Iteration` blocks and VASP 6's "aborting loop EDIFF was not reached (unconverged)" | refused |

`tests/test_convergence.py` uses them, and checks that the real fixtures
above all pass.

## What each fixture pins, and why

### `CdTe_doped_thermo/` (dark defect states: doped's own CdTe example)

**Provenance.** Copied unchanged from
[doped](https://github.com/SMTG-Bham/doped)'s
`examples/CdTe/CdTe_LZ_thermo_wout_meta.json.gz` (MIT; the 3.2.1 era source
tree), the file doped's thermodynamics tutorial loads. Its licence text is
alongside, as `CdTe_doped_thermo/LICENSE`.

What it pins (`tests/test_doped_dark_state.py`):

- The Fermi level, equilibrium and quenched, and the concentrations, are
  doped's own: Te-rich, annealed at 873 K and measured at 300 K, E_F =
  0.329 eV and 2.85e15 cm^-3 of v_Cd.
- The charge-state fractions match doped's concentrations to 1e-9, with
  the degeneracy factors (6, 8, 1 for v_Cd 0, -1, -2) inside the ratios.
  At 100 K they keep the Boltzmann ratio where doped's per-site floor
  sets in.
- The single-electron levels match doped's metastable (0/-1*) and
  (-1*/-2) to its 1 meV rounding: v_Cd is negative-U.
- Its gap is HSE-level, the TAS host fixture's PBE. So the host is
  refused, which is the point of the gap check; the tests that need both
  move the host's conduction bands up to doped's gap.

### `CdTe_prim_LOPTICS/` (transient absorption: PyTASER's own CdTe runs)

**Provenance.** Copied from [PyTASER](https://github.com/WMD-group/PyTASER)
(MIT; v2.3.1 source tree). Its licence text is alongside, as
`CdTe_prim_LOPTICS/LICENSE`. The method citation is in `tas.py`'s module
docstring and `docs/licence.md`.

- `lvel_isym0/` is PyTASER's `examples/CdTe/k666_Optics/`. The directory
  name says 6×6×6, but its `vasprun.xml` records a Γ-centred **4×4×4** mesh.
- `no_lvel_symmetry_on/` is PyTASER's
  `tests/data_cdte/error_testing/CdTe_symmetry_on_{vasprun.xml,WAVEDER}`,
  renamed to `vasprun.xml`/`WAVEDER`.

Both `vasprun.xml` files are gzipped here, which pymatgen reads as-is. The
`WAVEDER`s are byte-for-byte copies. VASP **6.3.0** (`20Jan22` build).
SHA-256 of the originals, before gzipping:

| File | SHA-256 |
|---|---|
| `k666_Optics/vasprun.xml` | `383b79761d25cc3f745a0960ca835104fc420d358c9c3b597ed822b13f9ddbf3` |
| `k666_Optics/WAVEDER` | `ff1167497d131e1153929852233b8e4ea02f772d2a8fca353c1a2e1d99935728` |
| `CdTe_symmetry_on_vasprun.xml` | `a622297cce74cb72675f5630d856edfa68f69ddb322aef5007b757ebb2f57bd6` |
| `CdTe_symmetry_on_WAVEDER` | `8f2c710156ac8d78030437a17b6c1575ca895d7854d09d524666c003d7c483cf` |

**What it pins.**

* **The WAVEDER reader, against VASP itself.** The ground-state eps2
  rebuilt from `lvel_isym0`'s matrix elements, with the run's own
  occupations, SIGMA and CSHIFT, reproduces VASP's LOPTICS eps2 in the same
  `vasprun.xml` to 4.7e-4 of its maximum (eps1 to 8e-4). This is the
  comparison `parse_tas_calculation` repeats on every calculation.
* **Symmetry and LVEL don't matter for the isotropic response.**
  `no_lvel_symmetry_on` holds 8 irreducible k-points and an NBANDS × NELECT
  (24 × 18) WAVEDER. Its TAS agrees with `lvel_isym0`'s (36 k-points, a
  24 × 24 WAVEDER) to 5e-5 of the peak. The test allows 1e-3, because
  these are two separate VASP runs.
* **PyTASER as the reference.** Its occupations are reproduced exactly.
  Its pump-off absorption, and its pump-on absorption once its 0.01
  occupation cut is lowered to 1e-10, agree to 1.1e-7. That is the ratio of
  the two codes' hc constants: PyTASER's 1.23984212e-4 eV cm against
  CODATA's 1.239841984e-4.
* **Where the two are meant to differ** (`tas.py`, module docstring part 2):
  - PyTASER's DOS-route quasi-Fermi level sits 0.158 eV *below* the CBM.
    For a requested 1e19 cm⁻³ at 300 K, its k-point occupations then hold
    only 0.0995× the electrons and 0.0500× the holes.
  - Its 0.01 occupation cut drops about 2% of the peak signal, all of it
    photoinduced absorption.
  - Its separate absorption/emission conversion differs from the net one
    by 0.2% at 1e19 cm⁻³ and 1.8% at 1e20.

### `CdTe_vCd-2_charged_pair/` (potential alignment: eFNV, and the sign settled by measurement)

**Provenance.** Geometries from the same `V_Cd_Zenodo.tar.gz` as the fixture
above (see there — no DOI is recorded, and none should be guessed at). The
calculations themselves are **new**: a static PBE SCF pair run on
**2026-09-18** with VASP 6.6.0, ENCUT 450, Γ-centred 2×2×2, `NSW=0`/`IBRION=-1`,
and — the point of redoing them — **`LVHAR=.TRUE.`**, so that both OUTCARs carry
the "average (electrostatic) potential at core" block. The archived run does
not, which is why `doped` had no site potentials there and fell back to
Freysoldt. `parsed_entry.json` is the `DefectsParser` output for the pair
(`dielectric=9.13`), which takes the eFNV route.

**What it pins.**

* **The eFNV/Kumagai branch of `charge.potential_alignment_from_entry`**, until
  now covered only by a synthetic `ExtendedFnvCorrection`:
  `C = −14.754826648457880 meV` (= −`average_potential_diff`),
  `spread_sem_eV = 2.979 meV` against a site-to-site `spread_sd_eV` of
  17.1 meV, point-charge term `0.6838856430390526 eV`, total
  `0.7133952963359684 eV`.
* **That the far-field OUTCAR route refuses here anyway.** Both OUTCARs *do*
  carry core potentials, so the route could compute a number — it declines
  because at `q ≠ 0` that number is `C + ⟨V_model⟩`, not `C`. The refusal is
  about validity, not about missing data, and the test asserts the message says
  which.
* **The sign convention, by redundancy rather than by reading.** eFNV and FNV
  arrive at `C` by genuinely different routes — site potentials beyond a
  Wigner-Seitz radius against planar averages in a window, negated potentials
  against un-negated ones — and give **−14.755 meV** and **−7.530 meV**: the
  same sign. Under the opposite reading of doped's negation
  (`get_core_potentials_from_outcar`, `parsing.py:221`) eFNV would land at
  +14.755 meV, and every spectrum aligned through that branch would move the
  wrong way.

**One arm is pinned, not replayed — and how to redo it.** FNV needs the two
`LOCPOT`s (48 MB each), which are not shippable, so its `C` lives in
`tests/test_charge.py` as the constant `_PAIR_FNV_DELTA_V_EV`. Both numbers were
produced once from the same potentials. To reproduce: rerun this pair keeping
the `LOCPOT`s (`LVHAR=.TRUE.` already writes them), then call
`doped.corrections.get_freysoldt_correction` with `defect_locpot`/`bulk_locpot`
passed **by hand** — parsing does not load them when it takes the eFNV route.
Recorded FNV values: `mean_alignments = −0.007529786113336999 eV` (axes
−0.0075300 / −0.0075128 / −0.0075466), `electrostatic = 0.683515 eV`, total
≈ 0.699 eV.

**ISPIN=1 on the affected build: the total energies are invalid, nothing
the tests read is.** Both OUTCARs were run with `ISPIN=1` on the VASP 6.6.0
build whose `ISPIN=1` total energies are wrong (`docs/pitfalls.md`, "Known
issues"). So their total energies are invalid, and so are the `sc_entry`
and `bulk_entry` energies `parsed_entry.json` copied from them, along with
any formation energy built on those. What the tests use is unaffected,
as `ISPIN=2` reruns confirmed: the core electrostatic potentials and the
alignment derived from them, and the charge read from the header. No test
reads a total energy from this pair.

**Why the agreement is stated as a tolerance and not an equality.** The two
differ by **7.2 meV**, against a site-to-site scatter of **17 meV** across the
33 far-field sites and a standard error of **3.0 meV**. That is what "the same
number, measured two ways, in a 64-atom cell" looks like; demanding tighter
agreement would be demanding that the cell know its own alignment better than it
does. See `docs/pitfalls.md` — this is a supercell-size criterion, and a more
demanding one than energy convergence.

### `CdTe_vCd-2_dNELECT_head_OUTCAR` + `CdTe_vCd-2_fnv_parsed.json` (potential alignment)

**Provenance.** A local copy of `V_Cd_Zenodo.tar.gz` held in the group's RDS
project. The archive ships **no README, DOI or citation file**, so no DOI is
recorded here — and none should be guessed at.

Internal evidence of origin: the matching bulk calculation carries

```
originofCHGCAR = /rds/general/user/sk5419/home/Scratch/CdTe/
                 perfect_supercell_a0.345/singlepointE450/SOCsinglepointE450
```

— Imperial College HPC, user `sk5419` (S. Kavanagh), i.e. the CdTe v_Cd dataset
used by the `doped`/`ShakeNBreak` tutorials.

The OUTCAR fixture is the **first 400 lines** of `vac_1_Cd_-2/vasp_ncl/OUTCAR`:
everything up to but not including the first ionic step, which is where all
three fields `charge.charge_from_outcar` reads live. The JSON is the **complete
`DefectsParser` output** (`dielectric=9.13`, `subfolder="vasp_ncl"`) exactly as
`doped` wrote it, `plot_data` included.

**What they pin.** Two bugs in `charge.charge_from_outcar`, both of which fired
*only* on charged cells and so slipped past seven neutral fixtures:

1. **The POSCAR title.** `doped`/`ShakeNBreak` name a charged defect
   `vac_1_Cd[0. 0. 0.]_KV=-dNELECT=-2`, and that string appears at lines **189**
   and **332** of the full file, both before the real `NELECT` at **388**. A
   substring match on `"NELECT"` read the charge state as the electron count and
   returned 564 − (−2) = **566** in place of −2. A second naming shape,
   `..._-dNELECT=0__num_neighbours=...`, comes from ShakeNBreak's *distorted*
   structures and is covered by an assembled fixture in `tests/test_charge.py`,
   since this extract carries only the first form.
2. **A pruned header.** An archived copy stripped of its POTCAR block left the
   `ZVAL` summary line empty; an empty list passed every check and the function
   returned `-NELECT`. `ions per type` (line 327) and the `ZVAL` summary (383)
   are both in this extract, so removing either reproduces the failure.

The JSON pins the charged alignment route: `corrections` holds the **total**
0.737646 eV = Madelung 0.683515 + alignment 0.054131, a scalar energy that
cannot be un-summed and is never read. `corrections_metadata`'s
`mean_alignments` = **−0.027065515891402225 eV** is `C` itself, before the
multiplication by `q` — and `C × q` reproduces the metadata's own `potential`
term exactly, which is what proves the potential and not the energy is being
read. The three axes agree to **1.4 × 10⁻⁶ eV**.

**Why FNV and not eFNV.** This run's OUTCAR has **no "average (electrostatic)
potential at core" block**, while the bulk reference does at identical INCAR
settings, so `doped` had no site potentials to build an eFNV correction from and
fell back to Freysoldt. The `kumagai_efnv` branch of
`charge.potential_alignment_from_entry` therefore remains covered only by a
synthetic `ExtendedFnvCorrection`, and the two-route cross-check (an alignment
term against a far-field average of the same pair) is still not constructible —
it needs core potentials in *both* OUTCARs. See `docs/roadmap.md`.

### `CdTe_bulk_LCHIMAG_OUTCAR` (NMR shielding)

Drove a full rewrite of the shielding parser: `pymatgen.io.vasp.outputs.
Outcar.read_chemical_shielding()` raises `IndexError` against this file (it
expects a "valence only" sub-table that isn't there), so `nmr.py` now parses
VASP's own `"CSA tensor (J. Mason...)"` OUTCAR block directly as text — see
`nmr.py`'s module docstring for the full story (both G=0 conventions, the
`iso_shield`-not-`ISO_SHIFT` sign correction, etc.) and
`tests/test_nmr.py::test_parse_real_lchimag_outcar_shielding`/
`test_parse_real_lchimag_outcar_g0_diagnostics`. Confirmed values: every Cd
atom `sigma_iso = 2691.8453 ppm` (excluding G=0) / `3513.6763 ppm`
(including G=0), every Te atom `-36206.7127`/`-35384.8817 ppm`, isotropic
tensor (`span=skew=0`) throughout.

### `CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR` (NMR shielding, anisotropic)

The package's **first real fixture with an anisotropic shielding**, and the
one that closed two open questions at once. Bulk CdTe is cubic, so every
site there has `span = skew = 0.0` exactly — which makes it blind to both
(a) which column of VASP's parenthesised summary line is the span and which
the skew, and (b) a mislabelled Haeberlen axis, since `eta = 0` under either
labelling. See `nmr_tensors.py`'s module docstring for both.

**`ISPIN=1` is deliberate, not an oversight.** The neutral Cd vacancy in
CdTe relaxes to a closed-shell Te-Te dimer, so there is no moment to
converge; and this package's own `nmr_validity` guard *refuses* `LCHIMAG`
on a magnetic system (correctly — `LCHIMAG` computes the orbital response
only, which is the wrong quantity for a paramagnet), so a spin-polarised
cell could not have served as a shielding fixture at all. `LZORA=T` is on
because Cd (Z=48) and Te (Z=52) are both above
`inputs.HEAVY_ELEMENT_Z_THRESHOLD`, which also forces `vasp_std` — see
[`docs/pitfalls.md`](../../docs/pitfalls.md).

Confirmed (`tests/test_nmr.py`, the "which column is span and which is
skew — SETTLED" section): ion 1's summary line is
`(2603.0867, 359.2449, 0.0313)` excluding G=0 and
`(3055.7581, 481.1793, 0.2652)` including it; all 63 sites have both
eigenvalue gaps open (spans 161 → 40787 ppm, skews spanning −0.95 → +0.93),
`0 <= eta <= 1` on every one of them, and recomputing `(iso, span, skew)`
from the raw 3x3 tensor via `nmr_tensors` reproduces VASP's printed numbers
everywhere — which is what pins the column order without trusting a label.

**The trap this fixture also pins.** VASP stacks two sub-headers, `ion BDIR
X Y Z` (labelling the three tensor rows) and `( iso_shield span skew )`
(labelling the parenthesised line *below* them). The caption sits closest
to the BDIR=1 row, whose numbers for ion 1 are `(2604.9476, 179.7286,
-0.3744)` — an isotropic shielding within 2 ppm of the right one, a
positive span-sized number, a skew inside `[-1, 1]`. Plausible, and wrong:
they are sigma_xx, sigma_xy, sigma_xz. The rows' trace/3 is `2603.0867`,
which is how the two readings are told apart.
`test_summary_line_is_not_the_bdir_row` asserts the rejection.

### `NFPP_bulk_LEFG_OUTCAR` (NMR electric field gradient)

Converged: `E = -1393.0193 eV`, `mag = 95.9957` (≈4 μB × 24 Fe). The first
real `LEFG` output in the project, and the file that closes the EFG half of
`nmr.py`'s "unverified against real output" note — `read_nmr_efg` /
`read_nmr_efg_tensor` turn out **not** to have the table-layout bug that
forced the shielding rewrite.

**`QUAD_EFG` is set**, `QUAD_EFG = 104.1 160.0 0.0 -25.58` (Na, Fe, P, O),
so the file carries all three blocks — raw `Electric field gradients
(V/A^2)`, `Electric field gradients after diagonalization`, and `NMR
quadrupolar parameters` — rather than only the first two. That is more than
was expected of it and is what makes two real cross-checks possible: our
diagonalisation against VASP's, and `cq_from_vzz` against VASP's own `C_Q`.
The **no-`QUAD_EFG`** case (blocks 1–2, no block 3) is therefore *not*
exercised by this file and remains the one unverified EFG path; the test
suite covers it with a fixture derived from this file by stripping block 3,
which tests the code path but not VASP's real output in that case.

**The axis-label trap this fixture pins.** Block 2 declares its own
convention in its header — `(convention: |V_zz| > |V_xx| > |V_yy|)` — so
VASP's `V_xx` is the *middle* eigenvalue and its `V_yy` the *smallest*, the
reverse of the NMR-literature labelling (`|V_zz| >= |V_yy| >= |V_xx|`), and
it prints its asymmetry as `(V_yy - V_xx)/V_zz` to match. The two are the
same computation — (smallest − middle)/largest by magnitude — but applying
one formula to the other's labels flips η's sign, and on this file it does
so on **all 208 sites**. `efg_parameters` re-sorts by |λ| and never reads a
label, so the trap cannot fire; both directions are asserted.

Confirmed (`tests/test_nmr.py`, the EFG section): ion 1's raw row
`(-3.536, 3.672, -0.136, 3.387, 7.707, -3.037)`, diagonalised
`(6.110, 5.014, -11.124)` with η `0.098`, and `Cq = -2.800 MHz` at
`Q = 104.100 mb`; the parsed tensor reproduces the raw block exactly on all
208 sites, our eigenvalues and η reproduce block 2 to its 3-decimal
printing precision, `cq_from_vzz` reproduces VASP's `C_Q` to 1e-3 relative
on the 176 sites with a non-zero moment, all tensors are traceless, and
`0 <= eta <= 1` everywhere (0.067 → 0.784). `nmr_validity` classifies it
`magnetic_insulator` and **allows** the EFG there — the table row that makes
the paramagnetic route work at all.

**Two disagreements with the INCAR's `QUAD_EFG`, both kept deliberately.**
Checked against P. Pyykkö, *Year-2017 nuclear quadrupole moments*, Mol.
Phys. **116**, 1328 (2018), Table 2 — read from the table, not recalled.

- **Fe `160.0`** is a real sourced number, but it is the moment of the
  **14.41 keV I=3/2 excited state** of ⁵⁷Fe. Pyykkö says so in as many
  words (§"Iron"): *"The '2001' value of the ⁵⁷Fe 14.41 keV I = 3/2
  Mössbauer state Q is 160 mb"*, and Table 2 marks Mössbauer states by
  underlining them. The ⁵⁷Fe *ground* state is I=1/2 and every other stable
  Fe isotope is I=0, so iron has no quadrupolar NMR isotope at all: the Fe
  rows of that `C_Q` table are a Mössbauer quadrupole splitting, a real
  observable but not an NMR one. `QUAD_EFG_MOMENTS["Fe"] is None` is
  correct here and is pinned with the reasoning, so it cannot be
  "corrected" by copying a working INCAR. (P is `0.0` for the simpler
  reason that ³¹P is I=1/2 — and those 32 sites correctly get `C_Q = 0.0`
  exactly.)
- **Na `104.1`** has no primary source. Pyykkö Table 2 prints **`104(1)`** —
  104 mb, uncertainty 1 mb — and the underlying molecular determination
  (Pyykkö & Sadlej, *Chem. Phys. Lett.* **227**, 221 (1994), from the EFG in
  NaF/NaCl) gives 104 mb to about 1%. `104.1` is that uncertainty digit read
  as a decimal point. This package keeps `104.0`, which *is* Pyykkö's value
  at Pyykkö's precision.

Oxygen, by contrast, was a genuine rounding gap and is now closed: Pyykkö
gives **`-25.58(22)`**, so `QUAD_EFG_MOMENTS["O"]` is `-25.58` rather than
the EasySpin-derived `-25.6` (that database carries only three significant
figures in barn). The INCAR's `-25.58` agrees exactly.

### `H_one_atom_LHYPERFINE_OUTCAR`, `H_two_atom_LHYPERFINE_OUTCAR` (NMR hyperfine)

One and two isolated hydrogen atoms in the same 10 Å cubic box (`ISPIN=2`,
`LHYPERFINE=T`, `NUPDOWN=1` and `2` respectively, `ENCUT=500`). A
deliberately minimal pair whose only purpose is to settle **how VASP
normalises the hyperfine coupling it prints**, by making the same physical
atom appear at two different cell magnetisations.

Confirmed: `A_tot = 1456.186 MHz` at `<S_z> = 1/2` and `728.116 MHz` at
`<S_z> = 1` — an exact halving between two cells whose atoms are physically
identical. So VASP divides by the *whole cell's* `<S_z>`, and the per-ion
coupling is `A_VASP * <S_z>/S` (a **multiplication**; dividing by `2<S_z>`
gives the same answer for one_h and a 4x-wrong one for two_h, which is why
the one-atom cell alone cannot settle this). Recovered per-ion: 1456.19 and
1456.23 MHz, 2.5% from the free-hydrogen 21 cm splitting (~1420 MHz) — a
normal PAW/GGA error on the contact density. `A_1c = 0.000` for hydrogen,
which has no core shell, independently pins the five contact columns'
order. See `paramagnetic.HYDROGEN_SZ_EXPERIMENT` and
`scripts/nmr_sz_convention/`.

### `CdTe_bulk_ICORELEVEL1_OUTCAR` (XPS initial-state)

Non-regression pin for the `"the core state eigenenergies are"` OUTCAR
block (`Outcar.read_core_state_eigen`, unmodified — this block's real
format matched what was already assumed). Confirmed: identical core-level
energies across every site of the same species — Cd 3d = `387.5652 eV`,
Te 3d = `551.7828 eV` — see
`tests/test_xps.py::test_pin_against_real_outcar_initial_state`.
ICORELEVEL=2 (final-state XPS) is **not** separately pinned yet — see that
file's `test_pin_against_real_outcar_final_state` (skipped) for why
`CdTe_bulk_XAS_TeK_OUTCAR` below is actually a real option for it (its core
-level-eigenvalue block is unaffected by the NBANDS issue described next).

### `CdTe_bulk_XAS_TeK_OUTCAR` + `CdTe_bulk_XAS_manifest.yaml` (XAS)

**This is the fixture that surfaced the NBANDS default this task fixed.**
It was run at VASP's ground-state-default `NBANDS=346` for `NELECT=577`
(only ~57 unoccupied bands) — an X-ray absorption spectrum is the matrix
element into *empty* conduction-band states, so this starves it: the parsed
spectrum is 998/1000 exactly zero, the other 2 points ~1e-9 (numerical
noise). `vasp_electrons.py`'s `resolve_nbands` (used by `xas.py`'s
`generate_xas_calculation`, shared with `optical.py`/`photoemission.py`)
now defaults `NBANDS` to a generous `ceil(3 * NELECT / 2)` specifically so
future real runs don't repeat this — see `vasp_electrons.py`'s
`NBANDS_MULTIPLIER` comment.

**`NBANDS` is not the whole cause.** The spectrum stayed 998/1000 zero
after a rerun at `NBANDS=864` on a 2x2x2 k-mesh
([`docs/xas-diagnosis.md`](../../docs/xas-diagnosis.md)). In this fixture
the 1,000 points of VASP's default `CH_NEDOS` span 28459-31645 eV, 3.19 eV
apart, so the ~50 eV near-edge window gets about 16 of them, and more
bands widen the span further. `CH_AMPLIFICATION` is never set either.
VASP's own XAS tutorial uses `CH_NEDOS=5000` and scales
`CH_AMPLIFICATION` with the number of cells. The 2-atom variants in
`scripts/xas_diagnostics/` test each suspect; they have not been run.

Because this specific fixture's
spectrum is not physically meaningful, `tests/test_xas.py::
test_parse_real_outcar_smoke` deliberately only checks that the parser
reads it without error and produces a well-formed `Spectrum` (right shape,
finite values, energies in the Te K-edge range) — **not** any spectrum
*value* — see `test_pin_against_real_outcar_spectrum_values` (skipped) for
the still-open value-level pin-down once a properly NBANDS/k-mesh-converged
real OUTCAR exists.

### `CdTe_bulk_IR/` (IR: Phonopy force sets + Born charges)

Two independent things pinned:

- **Force sets**: 2 real `phonon_displacements/disp-*/vasprun.xml` (forces
  only, `IBRION=-1`) plus the `phonopy_disp.yaml` dataset they belong to —
  `parse_force_sets` round-trips these into force constants with no
  imaginary-mode warning (a clean, well-converged real dataset).
- **Born charges / dielectric tensor**: `born_charges/OUTCAR` — note this
  is an **`OUTCAR`, not a `vasprun.xml`** (unlike the displacement steps),
  which `parse_born_charges` could not previously read at all (it only
  understood Phonopy's `VasprunxmlExpat` vasprun.xml parser). Fixed by
  adding an OUTCAR fallback via `pymatgen.io.vasp.outputs.Outcar.
  read_lepsilon()` — see `ir.py::parse_born_charges`'s docstring. Also
  confirms the `LPEAD`/`NCORE=1` constraint from `inputs.
  born_charges_incar` was actually applied (`NCORE = 1` in the OUTCAR).
  **Run with `ISPIN=1` on the affected VASP 6.6.0 build** (`docs/pitfalls.md`,
  "Known issues"), so its total energy is invalid. The Born charges and
  `eps_inf`, which are all the tests read from it, are unaffected, as
  `ISPIN=2` reruns confirmed (Z\* = ±2.335 either way). No test reads its
  total energy.

Confirmed values (`tests/test_ir.py::test_pin_against_real_outcar`):
Z*(Cd) = `+2.335` (diagonal, isotropic; Z*(Te) = `-2.335` by charge
neutrality), `eps_inf = 8.72` (diagonal, isotropic), and the Gamma-point IR
spectrum of this 64-atom (2x2x2-folded) supercell has exactly **one**
triply-degenerate IR-active mode at `139.3 cm^-1` (intensity `2.92`) — the
zinc-blende T2 selection rule — with all 189 reported modes (192 total
minus 3 acoustic) accounted for, 186 of them exactly IR-silent.
