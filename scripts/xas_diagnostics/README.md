# XAS diagnostics: why the SCH spectrum is empty

Nine cheap (2-atom primitive CdTe) VASP input sets, one per hypothesis
for why `xas.py`'s real 64-atom Te K-edge spectrum comes out 998/1000
exactly zero. See [`../../docs/xas-diagnosis.md`](../../docs/xas-diagnosis.md)
for the VASP-wiki/tutorial research this is built from — read that first,
this file is just "what to run and what to look for".

## Generate the inputs

Needs a real POTCAR (Cd and Te blocks, either order) — never fabricated
by this script, since POTCARs are licensed VASP data:

```bash
python generate_variants.py --potcar /path/to/POTCAR --output-dir xas_diagnostics_out
```

Writes 9 directories under `xas_diagnostics_out/`, each with a
`NOTES.md` stating exactly which hypothesis it tests and which INCAR tags
differ from the production default. Every VASP run here is a 2-atom cell
— seconds each, not the tens of minutes the real 64-atom calculation
takes, so **run all nine, not just the ones that seem most likely**; the
whole point of this matrix is to distinguish hypotheses cheaply rather
than guess-and-check on the expensive supercell.

## Run

Each directory has its own `INCAR`/`POSCAR`/`KPOINTS` (`00_.../`) or
`site-*/INCAR` etc. (every other variant — `xas.generate_xas_calculation`'s
usual per-absorber-site layout, here just one site since there's only one
Te atom). Check each variant's own manifest (`optical_manifest.yaml` for
`00`, `xas_manifest.yaml` for the rest) for its recommended `vasp_binary`
— all of these are Gamma-only except `07_kmesh_dense`, so `vasp_gam`
should be correct for everything except that one.

```bash
# from inside e.g. xas_diagnostics_out/02_baseline_reproduction/site-001/
vasp_std   # or vasp_gam -- check the manifest
```

## What to check in each OUTCAR

For every variant except `00`, grep for the spectrum block and count how
many of its lines have a non-negligible imaginary part:

```bash
awk '/frequency dependent IMAGINARY DIELECTRIC FUNCTION/{flag=1; next}
     /^ *$/{if (flag) exit}
     flag' OUTCAR | tail -n +3 > spectrum.txt
wc -l spectrum.txt                                    # should be close to CH_NEDOS
awk '{if ($3+$4+$5 > 1e-6) print}' spectrum.txt | wc -l   # non-negligible rows (X+Y+Z columns)
head -3 spectrum.txt; tail -3 spectrum.txt             # first/last E(eV) -- the grid's actual span
```

Report back, for **every** variant: the `wc -l` count, the non-negligible
-row count, and the first/last `E(eV)` values (the grid span). That last
number is the one piece of information the wiki text doesn't state
explicitly (see `docs/xas-diagnosis.md`'s "Not confirmed" section) and
which distinguishes the hypotheses below most directly.

| Variant | Tests | A useful result looks like |
|---|---|---|
| `00_control_loptics_no_corehole` | Does this VASP build/environment write and let us parse *any* non-trivial dielectric function at all? | Mostly non-zero rows, spanning a normal 0-30ish eV optical range. If this is *also* empty, the problem is generic to this environment/build, not core-hole-specific — stop here and report that first, the rest of the matrix won't tell us anything more. |
| `01_control_icorelevel1_chlspec` | Is the problem specific to ICORELEVEL=2 (XCH final-state), or already present with the simpler ICORELEVEL=1? | Compare its non-negligible-row count and grid span directly against `02`. |
| `02_baseline_reproduction` | Does the real bug reproduce at 2 atoms at all? | If this is **not** empty (unlike the real 64-atom run), the bug is likely specific to the supercell (POTCAR order, NELECT, absorber-splitting) — see "If nothing here reproduces the bug" below. |
| `03_ch_nedos_5000` | Does more grid resolution alone help? | Compare non-negligible-row count against `02`. A big jump supports the resolution hypothesis directly. |
| `04_ch_nedos_20000` | Dose-response on `03` | Keeps improving -> resolution really is the limiter, and the real fix needs an even bigger `CH_NEDOS` for the 31.6 keV edge specifically (proportionally more than 5000, given the LiCl tutorial's 5000 was for an ~11x shallower edge). Plateaus or unchanged from `03` -> resolution alone isn't the whole story, look elsewhere. |
| `05_narrow_nbands` | Does a narrowly-targeted (not "generous") NBANDS give a *cleaner* result than `03` at the *same* CH_NEDOS? | If `05`'s non-negligible-row count/spectrum shape is visibly better resolved than `03`'s despite fewer NBANDS, that confirms `resolve_nbands`'s "generous" heuristic is the wrong model for XAS (see `docs/xas-diagnosis.md`). |
| `06_ch_sigma_tiny` | Wiki's literal CH_SIGMA guidance vs. every tutorial's actual value | Compare against `03` (same CH_NEDOS, only CH_SIGMA differs). |
| `07_kmesh_dense` | Does k-point sampling matter here at all? | Compare against `03` (same CH_NEDOS, only k-mesh differs). |
| `08_fch_method` | Does the excited-electron treatment matter? | Compare against `03`. Not expected to change the zero/non-zero pattern, only intensities. |

## If nothing here reproduces the bug

If `02_baseline_reproduction` comes back with a normal, mostly-non-zero
spectrum (i.e. the bug does **not** show up on the 2-atom cell with the
exact same tags as production), that is itself the most important
result: it means the cause is something specific to the real 64-atom
setup (a POTCAR-block-order issue in the absorber splitting, an
`NELECT`/`CLZ` interaction, a k-mesh-vs-supercell-size effect not
reproducible at this tiny scale) rather than a generic `CH_NEDOS`/`NBANDS`
resolution problem. Report that explicitly rather than trying to force a
match — the next step then is a primitive-cell run that's as close as
possible to the *real* 64-atom INCAR (same NBANDS-to-NELECT ratio,
scaled `CH_AMPLIFICATION`, etc.) rather than more tag sweeps.

## Reporting back

For each variant: the `wc -l`/non-negligible-row numbers and grid span
above, plus the OUTCAR's own reported `E-fermi`, `NELECT`, and any VASP
warnings printed during the SCF run (`grep -i warn OUTCAR`). Paste
`spectrum.txt`'s first ~20 and last ~20 lines if anything looks
ambiguous. No need to run VASP-to-completion timing/converged-supercell
checks here — the whole point of the 2-atom cell is that correctness of
the *output mechanism*, not physical convergence, is what's being tested.
