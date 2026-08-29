# tests/data/ — real VASP output provenance

Everything under this directory is **real VASP 6.6.0 output** (build `06Mar2026`,
`vasp.6.6.0 06Mar2026 (build Mar 23 2026 15:18:43) complex`), not
hand-written/synthetic text — used to pin each module's parser against
actual output rather than only against fixtures built to match a parser's
own assumed format (see each module's docstring, "TODO(first real
OUTCARs)"/"What's confirmed vs not", for what depended on this and what
still doesn't).

**System, every file below**: bulk CdTe (no defect), 2x2x2 supercell of the
conventional 8-atom zinc-blende cubic cell → 64 atoms, POSCAR/POTCAR order
**32 Cd then 32 Te** (ions 1-32 Cd, 33-64 Te). Shared calculation settings
(`PREC=Accurate`, `ENCUT=450 eV`, `EDIFF=1e-8`, `ISMEAR=0`/`SIGMA=0.01`) —
this project's `inputs.py` `_BASE` INCAR block.

| File(s) | Technique | Module | INCAR tags of note | k-mesh |
|---|---|---|---|---|
| `CdTe_bulk_LCHIMAG_OUTCAR` | NMR shielding | `nmr.py` | `LCHIMAG=T ICHIBARE=1 DQ=0.001 NLSPLINE=T LNMR_SYM_RED=T` | Gamma-only (1x1x1) |
| `CdTe_bulk_ICORELEVEL1_OUTCAR` | XPS initial-state | `xps.py` | `ICORELEVEL=1` | Gamma-only (1x1x1) |
| `CdTe_bulk_XAS_TeK_OUTCAR` + `CdTe_bulk_XAS_manifest.yaml` | XAS (Te K edge, SCH) | `xas.py` | `ICORELEVEL=2 CLNT=3 CLN=1 CLL=0 CLZ=1.0 CH_LSPEC=T CH_SIGMA=0.3 CH_NEDOS=1000`, **`NBANDS=346` (VASP's own ground-state default, NOT overridden — see below)** | Gamma-only (1x1x1) |
| `CdTe_bulk_IR/` (`phonopy_disp.yaml`, `phonon_displacements/disp-{001,002}/vasprun.xml`, `born_charges/OUTCAR`) | IR (Phonopy force sets + Born charges) | `ir.py` | displacements: `IBRION=-1` (forces only, Phonopy drives the displacement); `born_charges/`: `LEPSILON=T LPEAD=T NCORE=1` | Gamma-only (1x1x1) |

Generated: **2026-08-12** (per each OUTCAR's own `executed on` timestamp).

## What each fixture pins, and why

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

**This is the fixture that surfaced the NBANDS bug this task fixed.** It
was run at VASP's ground-state-default `NBANDS=346` for `NELECT=577` (only
~57 unoccupied bands) — an X-ray absorption spectrum is the matrix element
into *empty* conduction-band states, so this starves it: the parsed
spectrum is 998/1000 exactly zero, the other 2 points ~1e-9 (numerical
noise). `vasp_electrons.py`'s `resolve_nbands` (used by `xas.py`'s
`generate_xas_calculation`, shared with `optical.py`/`photoemission.py`)
now defaults `NBANDS` to a generous `ceil(3 * NELECT / 2)` specifically so
future real runs don't repeat this — see `vasp_electrons.py`'s
`NBANDS_MULTIPLIER` comment. Because this specific fixture's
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

Confirmed values (`tests/test_ir.py::test_pin_against_real_outcar`):
Z*(Cd) = `+2.335` (diagonal, isotropic; Z*(Te) = `-2.335` by charge
neutrality), `eps_inf = 8.72` (diagonal, isotropic), and the Gamma-point IR
spectrum of this 64-atom (2x2x2-folded) supercell has exactly **one**
triply-degenerate IR-active mode at `139.3 cm^-1` (intensity `2.92`) — the
zinc-blende T2 selection rule — with all 189 reported modes (192 total
minus 3 acoustic) accounted for, 186 of them exactly IR-silent.
