# Validation protocols not yet executed

Three kinds of evidence are kept apart in this repository:

1. **unit / analytical** tests: exact models with known answers (spring
   networks, bond-polarisability tensors, harmonic "potentials");
2. **integration** tests on authentic stored outputs (`tests/data/`);
3. **real-engine execution and convergence/benchmarking**: VASP, FEFF,
   GPAW or a trained model run on a real system and compared with a
   reference.

Most routes have (1); several have (2); few have (3). Each protocol below
is what (3) would take for one gap. **Status: written, not executed,
except part of P4** (below). Writing one does not validate anything. Only
that part of P4 runs in the test suite; every other part would need
separate authorisation for its compute.

Every protocol records, with its result: the commands run, the
doped-spectra commit, the engine and version, input hashes (POSCAR, POTCAR
titles, model weights SHA-256), and the `spec info` output.

## P1. GPAW XAS line shape, after the occupation guard

- **Gap.** GPAW K-edge XAS is checked for setup, parse and the closed-shell
  occupation guard; no real spectrum with delta-Kohn-Sham (DKS) energies has
  been compared with experiment or another code.
- **Inputs.** A small closed-shell oxide (e.g. MgO, rock salt, 64-atom
  supercell); one O K-edge absorber; DKS ground and core-excited total
  energies for that site (`--gpaw-dks-energies`).
- **Run.** `spec xanes setup --backend gpaw ...`; GPAW's
  `generate_setup.py` then `run_gpaw.py`; `spec xanes parse`.
- **Checks.** Edge onset within 1 eV of the experimental O K edge after
  DKS alignment; the first three features' relative positions within
  0.5 eV of a published FEFF or experimental spectrum; total GPAW energy
  converged to 10 meV against grid spacing.
- **Cost.** Tens of core-hours (estimate).

## P2. TNEP tensor normalisation and response

- **Gap.** `TNEPTensorProvider` assumes calorine's single-structure
  `get_polarizability` returns the extensive N chi (the training
  convention); this is untested on a real rank-2 model, and the Raman
  response of any TNEP model is unvalidated.
- **Inputs.** A rank-2 TNEP model trained on the cell's own eps (from
  `--with-epsilon` runs), with a held-out set of displaced cells.
- **Run.** `backends.nep.measure_susceptibility_scaling(model, atoms,
  repeat=(2, 1, 1))`; then `spec raman parse --backend nep --ir-dir ...
  --tensor-model ...` against `spec raman parse --ir-dir ...` (DFT atomic
  tensors) on the same modes.
- **Checks.** Scaling ratio 2.00 +/- 0.02 (extensive) or 1.00 +/- 0.02
  (intensive), and `extensive=` set to match; held-out chi RMSE below 2 % of
  chi; per-mode Raman activities within 10 % for the five strongest lines;
  line order unchanged.
- **Cost.** Model evaluation seconds on a CPU; the DFT reference is the
  expensive part (two LEPSILON runs per displaced cell).

## P3. Held-out charged-defect model accuracy

- **Gap.** Charge compatibility is enforced only when the training charge
  is recorded; no model has been shown accurate on a charged defect it was
  trained for.
- **Inputs.** One charged defect (e.g. v_Cd^-2 in 64-atom CdTe): a
  `--displace-within 4` calculation, 40 rattled statics, a relaxation, all at
  that charge state; a second, independent `--displace-within` calculation
  held out.
- **Run.** `spec ir mlip-data --ir-dir ... --hold-out 0.1`; fine-tune;
  `spec ir mlip-validate --dir held_out ... --held-out test.xyz`.
- **Checks.** The gate's own thresholds (force RMSE <= 20 meV/A, frequency
  MAE <= 2 cm^-1, max <= 5 cm^-1, overlap median >= 0.95, min >= 0.8), and
  the training record's `charge_state` equal to the cell's; the same model
  refused on the neutral cell.
- **Cost.** DFT tens to hundreds of core-hours; training a GPU-hour.

## P4. Hybrid Hessian convergence

- **Gap.** The hybrid Hessian is exact on analytical models; its
  convergence in R, the bulk cutoff, the displacement size and the supercell
  size has not been measured on a real defect.
- **Inputs.** One defect (v_Cd^0 in CdTe) at 64 and 216 atoms; R = 3, 4, 5,
  6 A; displacement 0.005, 0.01, 0.02 A; bulk cutoff at half the smallest
  cell width and 1 A less.
- **Checks.** Defect-localised mode frequencies (localisation ratio > 0.3)
  converged to 2 cm^-1 between successive R; the full 64-atom DFT Hessian as
  the reference at that size; displacement-size dependence below 1 cm^-1
  between 0.005 and 0.01 A.
- **Cost.** Each R step adds 6 statics per new atom; a few hundred
  core-hours in total at 64 atoms.
- **Status: partly executed** (2026-10-18), at no new cost: the 64-atom
  R series, from the full 378-static v_Cd^0 run (ISPIN = 2, 0.01 A) that
  already existed, with the bulk filler at R = 5.1, 5.5 and 6 A against
  the full Hessian (`docs/techniques.md`, "On the real v_Cd(0)"; 5.1 and
  6 A pinned by `tests/test_vcd0_hybrid_scripts.py`). The Te-Te dimer
  stretch is within 0.05 cm^-1 of the full result from 5.1 A, and moves by
  at most 0.02 cm^-1 between successive R; below 5.1 A the bulk filler
  refuses the cell, as two Cd sit over 0.5 A off their bulk sites. The IR
  spectrum is not converged by 6 A (L1 difference 0.31 against the full
  run). Not done: the 216-atom cell and the displacement sizes; the bulk
  cutoff's effect is not recorded here.

## P5. Projected-DOS photoemission on a real fixture

- **Gap.** No LORBIT=11 vasprun.xml small enough to ship is pinned
  (`tests/test_photoemission.py` skips the real-PDOS test).
- **Inputs.** Primitive CdTe, LORBIT=11, 8x8x8 mesh; its vasprun.xml
  compressed into `tests/data/`.
- **Checks.** The Cd 4d peak position against the DOS's own maximum to
  0.05 eV; Galore's weighted total equal to the hand-weighted sum of the
  orbital PDOS to 1e-6; occupied-only cut at E_F.
- **Cost.** Minutes.

## P6. Real configuration-coordinate PL

- **Gap.** `photoluminescence.py` is checked against nonrad's formulas and
  synthetic curves; no real CC calculation is pinned
  (`tests/test_photoluminescence.py` skips that test).
- **Inputs.** One defect with a known PL band, ground and excited states
  relaxed, the excited state *prepared* (constrained occupations, spin
  state checked from the OUTCAR magnetisation), 9 points per branch.
- **Checks.** Delta Q, the Huang-Rhys factor and the effective frequencies
  against an independent calculation (e.g. the Kavanagh notebooks the skip
  names) to 2 %; both branches harmonic within the anharmonicity threshold;
  ISPIN = 2 throughout.
- **Cost.** 18 statics; tens of core-hours at 64 atoms.

## P7. Meaningful XAS spectral data (VASP)

- **Gap.** The VASP XAS fixture's spectrum is empty (998 of its 1,000
  points exactly zero): it confirms parsing, not a spectrum. `NBANDS` alone
  does not explain it: the spectrum stayed empty at `NBANDS` 864 on a 2×2×2
  mesh. The suspects are the grid, since `CH_NEDOS` (left at VASP's 1,000)
  puts its points 3.19 eV apart over 3,185 eV, and `CH_AMPLIFICATION`,
  which is never set ([`xas-diagnosis.md`](xas-diagnosis.md)).
- **Inputs.** First the nine 2-atom variants of `scripts/xas_diagnostics/`
  (seconds each; not run yet), which change `CH_NEDOS`, `NBANDS`,
  `CH_SIGMA` and the k-mesh one at a time. Then the same Te K-edge cell
  rerun with what they single out, `resolve_nbands`' default and a
  converged k-mesh.
- **Checks.** Fewer than 10 % of points exactly zero; the edge onset aligned
  between bulk and defect via the core-level shift; the spectrum stable to
  5 % in its first 20 eV against a 1.5x NBANDS increase and against a
  doubled `CH_NEDOS`.
- **Cost.** Tens of core-hours.
