# Roadmap

Moved here from the README so the README itself stays a one-page overview.

1. **IR on pristine CdTe supercell** — validates the whole Phonopy chain
   (2 TO/LO modes, trivially checkable against literature).
2. **IR on v_Cd / Te_Cd neutral** — first "influence of the defect" result:
   activated modes, local vibrational modes.
3. **Raman** — same phonons, + dielectric finite differences via the
   vendored Phonopy-Spectroscopy maths; mode filtering by defect
   localisation.
4. **XAS** — Te and Cd K edges on CdTe bulk + v_Cd; the site loop,
   distance-to-defect truncation and energy alignment scheme are wired
   (`xas.py`) and need running against a real VASP 6.6.0 build next.
5. **NMR** — ¹¹³Cd/¹²⁵Te shielding shifts vs distance-to-defect for the host
   lattice; ³⁵Cl EFG (Cq, eta) for the CdTe:Cl A-center (V_Cd-Cl_Te) once
   that defect exists in this project.
6. **XPS** — Cd 3d / Te 3d,4d core-level shifts vs distance-to-defect
   around v_Cd, cheap initial-state (`ICORELEVEL=1`) first, final-state
   (`ICORELEVEL=2`, reusing `xas.py`'s core-hole machinery) where
   screening/relaxation turns out to matter.
7. **UV-Vis/EELS** — bulk CdTe absorption edge as a sanity check
   (converge `NBANDS`/k-mesh first), then v_Cd sub-gap absorption from the
   defect's in-gap states (`optical.py`).
8. **Valence-band photoemission (UPS/XPS/HAXPES)** — bulk CdTe PDOS as a
   sanity check (dense k-mesh convergence, same caveat as UV-Vis/EELS),
   then v_Cd bulk-vs-defect in-gap states and the Te-Te dimer's own
   atom-subset contribution (`photoemission.py`, via Galore).
9. **Photoluminescence (1D configuration-coordinate model)** — v_Cd
   ground/excited-state PES branches, effective-mode frequency fit,
   Huang-Rhys factor, and the emission lineshape (`photoluminescence.py`),
   cross-checked against `nonrad.ccd`'s formulas; pin against Kavanagh et
   al.'s published CC-diagram data once the (4.8 GB) Zenodo archive is
   fetched.
10. Charged defects (jellium caveats), configurational averaging, and a
    `doped` `DefectEntry`-native API once the file-level API is stable.
    IR is partly there: `ir.gamma_point_ir_spectrum`'s `born_from=` takes
    the modes from the charged cell and the Born charges from a neutral
    reference, and `born_charge_sum` flags a charged-cell LEPSILON on
    every parse. Two deliberate non-goals of that work, kept here:
    - **Per-atom Z\* sources** — bulk Z\* for host atoms, neutral-defect
      Z\* for the defect's neighbours. Better physics, but it needs a
      site-to-site map between two differently sized cells, i.e. exactly
      the atom-index guessing `born_from` refuses to do.
    - **The Raman analogue** — modes from the charged cell, deps/dQ from a
      neutral cell displaced along those same eigenvectors. Not a parse
      flag: Raman intensities come from `collect_dielectric_tensors`
      /`_read_epsilon` (deps/dQ), never from Born charges, so which cell
      gets displaced is decided when `generate_raman_calculation` writes
      the directories.
    Potential alignment is wired for spectroscopy (`charge.py`,
    `--alignment*` on `xps`/`xas parse`) and both routes now run against
    real output: the `q = 0` far-field average on the v_Cd(0)/bulk OUTCAR
    pair, and the `q ≠ 0` FNV read on a real `DefectsParser` entry for
    v_Cd(−2) (`tests/data/CdTe_vCd-2_fnv_parsed.json`). Two gaps remain,
    and both need a calculation rather than code:
    - **The eFNV/Kumagai branch**, covered only by a synthetic
      `ExtendedFnvCorrection`. The charged run in `tests/data/` has no
      "average (electrostatic) potential at core" block — its bulk
      reference does, at identical INCAR settings — so `doped` fell back
      to FNV and there is no eFNV metadata to read.
    - **The two-route cross-check**, comparing an alignment term against a
      far-field average of the same pair, which needs core potentials in
      *both* OUTCARs. What it would take: a charged defect plus its bulk,
      both with `LVHAR`-style core-potential output, parsed with a
      dielectric. Until then the sign convention is pinned by redundancy
      at `q = 0` only, and `charge.py`'s plausibility bounds stay
      asserted rather than calibrated.

11. **Automated bulk-vs-defect analysis** (`report.analyse_defect` +
    `windows.interesting_windows`/`default_broadening_fwhm`) — run on
    whatever technique directories are actually available with no manual
    `fwhm`/`xlim` tuning; validated against the same v_Cd(0)/CdTe results
    (Te 3d XPS shoulders, NMR dimer shifts, 153.6 cm⁻¹ Raman mode) used
    throughout this project. Next: pin the outlier-detection threshold/IQR
    multiplier defaults against a wider set of real (not just synthetic)
    bulk/defect pairs once more of items 1-9 above have real fixtures.
12. **CLI + tutorial + notebooks** (done) — a single `spec` executable
    (`docs/tutorial.md`) and `examples/*.ipynb`. Next: extend `spec report`
    and the notebooks as more real fixtures land from items 1-9.
