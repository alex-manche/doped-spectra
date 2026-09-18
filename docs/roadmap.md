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
    real output, on all three routes: the `q = 0` far-field average on the
    v_Cd(0)/bulk OUTCAR pair, the `q ≠ 0` FNV read on an archived
    `DefectsParser` entry, and the `q ≠ 0` eFNV read on a pair recomputed
    with `LVHAR=.TRUE.` (`tests/data/CdTe_vCd-2_charged_pair/`) so both
    schemes could run on the same potentials. The two schemes agree in
    sign, which settles the negation convention by measurement rather
    than by reading doped's source. One arm of that comparison is a
    recorded constant rather than a replay, because FNV needs the two
    48 MB LOCPOTs; `tests/data/README.md` records how to reproduce it.
    What is left is a *physical* limit rather than a coverage gap: in a
    64-atom cell the alignment is known to about 10 meV (see
    `docs/pitfalls.md`), so `charge.py`'s upper plausibility bounds stay
    judgement calls — nothing here measures how large `C` can legitimately
    get, only how well it is known once computed.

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
