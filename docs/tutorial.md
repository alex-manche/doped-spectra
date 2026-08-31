# Tutorial: CdTe from zero to a defect spectrum

Written for someone who has never touched this package. It assumes some
comfort with VASP and the command line, but nothing about
`doped-spectroscopy` itself.

## 1. Install, then check what actually works in your environment

```bash
pip install -e ".[all]"
spec info
```

`spec info` prints, for each optional dependency this package needs for
some (not all) techniques, whether it's importable right now and — if
not — *why*, with the fix:

```
doped-spectroscopy 0.0.1

[OK]      phonopy 2.34.1
[MISSING] galore (not installed) -- Galore is required for valence-band photoemission simulation but was not found. Install it with:
            pip install "doped-spectroscopy[photoemission]"
          Note: Galore is GPL v3 (not MIT, unlike doped-spectroscopy itself) -- see photoemission.py's module docstring, part 1, before installing if that matters for your project.

Techniques needing phonopy ('phonons' extra): ir, raman
Techniques needing galore ('photoemission' extra): photoemission
Always available (core dependencies only): nmr, xps, xas, optical, pl

Install everything with:  pip install -e ".[all]"
```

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
method (used automatically by `spec report`, part 3.3) is built to catch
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

### 3.3 Or: skip the manual `--fwhm`/`--xlim` tuning entirely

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

## 4. Pitfalls actually hit while developing this package

Real problems, in the order they tend to bite:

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
- **Semi-core POTCARs can silently dominate a photoemission spectrum.**
  A `_pv`/`_sv` POTCAR's semi-core states (e.g. Fe 3p) can have an
  enormous photoionisation cross-section and swamp the whole spectrum
  even though they're occupied and physically uninteresting for a
  valence-band comparison — `occupied_only=True` (the default) doesn't
  catch this (they *are* occupied, just implausibly deep). If the
  dominant peak in a photoemission spectrum looks suspiciously deep and
  narrow, check `--include-unoccupied`/an explicit `--xlim` before
  trusting it.
- **Phonopy's native unit is THz, not cm⁻¹.** Every function in this
  package that returns frequencies converts to cm⁻¹ before handing them
  back (`phonons.THZ_TO_CM1`) — but if you're working with Phonopy
  objects directly (outside this package's own API), a frequency array
  that looks suspiciously small for a solid's phonon spectrum is very
  likely still in THz. `phonons._warn_if_looks_like_thz`'s docstring has
  the full reasoning and a real, previously-hit failure mode from mixing
  the two.

## 5. Adapting this to your own material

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
