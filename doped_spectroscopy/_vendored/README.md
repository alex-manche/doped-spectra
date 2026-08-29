# Vendored: Phonopy-Spectroscopy

`spectroscopy/` in this directory is a partial, vendored copy of
[Phonopy-Spectroscopy](https://github.com/skelton-group/Phonopy-Spectroscopy)
(Skelton group), included under the terms of its MIT licence (see `LICENSE`
in this directory — verbatim upstream copyright/licence text). Both that
project and `doped-spectroscopy` are MIT, so vendoring keeps this whole repo
MIT throughout; nothing here imposes a stricter licence on the rest of the
package.

- **Origin**: https://github.com/skelton-group/Phonopy-Spectroscopy
- **Vendored from commit**: `316fbf4f45e2f8d134acf67374de905c705d7db7`
  (2024-03-08, "Bug fix (again)")
- **Vendored on**: 2026-08-09

## What's vendored, and why

Only the pieces `doped_spectroscopy.raman` actually wraps, per the
dependency graph below (checked with `check_deps.py` against
`lib/spectroscopy` before vendoring — `constants`/`ir`/`units` have no
internal dependencies; `utilities` depends only on `constants`; `raman`'s
only "internal" dependency was `from spectroscopy import constants,
utilities`, i.e. sibling submodules pulled in through the package, not a
real dependency on package-level code — `spectroscopy/__init__.py` upstream
is empty):

| File | Vendored? | Reason |
|------|-----------|--------|
| `constants.py` | yes | Leaf module (`ZERO_TOLERANCE`, unit-conversion factors, irrep activity tables); `raman.py` and `utilities.py` both need it. |
| `units.py` | yes | Leaf module; frequency-unit conversion helpers. Not currently imported by the vendored `raman.py`/`ir.py`, but small, self-contained, and explicitly in scope — kept for parity with upstream and for future use (e.g. reporting Raman shifts in non-cm⁻¹ units). |
| `utilities.py` | yes | Structure/eigenvector helpers (`eigenvectors_to_eigendisplacements`, `rotate_tensors`, fractional/Cartesian conversions, ...) that `raman.py` needs. |
| `ir.py` | yes | Explicitly in scope (`calculate_ir_intensity`). Not currently called by `doped_spectroscopy.raman` or `doped_spectroscopy.ir` (the latter has its own NumPy `einsum` implementation, `ir_spectrum_from_arrays`) — vendored for completeness/parity per the vendoring brief, not because anything wires to it yet. |

**Explicit decision on `units.py`/`ir.py` (revisited during the architectural
audit that also produced `geometry.py`/`vasp_electrons.py`/`_manifest.py`):
kept, not deleted.** Both are unused by any *other* module in this package
today (`units.py`: no importer at all; `ir.py`: exercised only by its own
`tests/test_vendored_spectroscopy.py::test_ir_calculate_ir_intensity_
translation_is_silent`, not by `doped_spectroscopy.ir`/`doped_spectroscopy.
raman`) — that's dead code by the usual standard, and worth calling out
explicitly rather than leaving the reader to wonder whether it was noticed.
The reason it stays anyway: both are leaf modules with no internal
dependency on anything else vendored here, both are tiny (157 and 92 lines),
both are correctly licensed/attributed (this file + `LICENSE`), and both are
already under real test coverage that would catch a broken re-copy on a
future update (see "Updating this vendored copy" below) -- so the ongoing
cost of keeping them is close to zero, while deleting them would mean
re-vendoring from scratch (re-checking the dependency graph, re-applying the
import adaptations, re-attributing) if `ir.py`'s `calculate_ir_intensity`
or `units.py`'s conversions are ever wanted later (e.g. cross-checking
`doped_spectroscopy.ir.ir_spectrum_from_arrays`'s own NumPy implementation
against upstream's, or reporting Raman shifts in non-cm⁻¹ units). If that
balance changes -- upstream diverges enough that re-vendoring later would be
its own project anyway, or the unused-code cost stops feeling negligible --
delete both files (and their test cases) and note that reversal here rather
than re-opening this question from scratch.
| `raman.py` | yes | Core of what `doped_spectroscopy.raman` wraps: `generate_displaced_structures`, `calculate_raman_activity_tensor`, `scalar_average_raman_activity_tensor`. |
| `spectrum.py` | **no** | Compared against `doped_spectroscopy.core.Spectrum` before deciding (see below) and deliberately left out. |
| `interfaces/vasp_interface.py` | **no** | Considered for its LEPSILON-parsing logic (`parse_outcar`'s `epsilon_static` branch) and deliberately left out. |
| `cli/`, `plotting.py`, `text_export.py`, `yaml_export.py` | **no** | Runtime/CLI/plotting/export layer (`cli/runtime.py` pulls in the rest of `cli/`); `doped_spectroscopy` has its own plotting (`plotting.py`) and doesn't need a second one, and nothing here consumes text/YAML export. |

### Why not `spectrum.py`

`spectrum.py` (`gaussian`, `lorentzian`, `simulate_spectrum`) and
`doped_spectroscopy.core.Spectrum.broadened` both turn a stick spectrum into
a broadened curve, but they're not equivalent:

- `simulate_spectrum` supports **per-mode linewidths** (a list, one per
  peak) and a genuine **two-stage physical broadening** — each mode's own
  (Lorentzian, natural/homogeneous) linewidth convolved with a separate,
  fixed-width instrument-response kernel (Gaussian or Lorentzian). It also
  auto-derives a sensible grid range/resolution.
- `Spectrum.broadened` applies **one** `fwhm`/shape to every peak and has no
  separate instrument-convolution stage.

So `core.py` does *not* fully cover `spectrum.py` — but nothing in the
vendored `raman.py`/`ir.py` (nor `doped_spectroscopy.raman`, per the
`raman_spectrum` design here) actually calls `simulate_spectrum`:
`raman_spectrum` returns a stick `core.Spectrum` (positions/intensities +
full tensors in `metadata`), and broadening is left to the caller via
`Spectrum.broadened`, same as IR. Vendoring `spectrum.py` today would add a
second, unused, parallel way to broaden a spectrum next to the one
`doped_spectroscopy.core.Spectrum` already provides and that the rest of the
package is built around — the same reasoning that excludes `plotting.py`.
If per-mode linewidths / instrument convolution turn out to be needed,
extending `core.Spectrum.broadened` directly (not importing a second
implementation) is the better fix; `simulate_spectrum` is a good reference
for exactly what to add.

### Why not `interfaces/vasp_interface.py`

The question was whether its `parse_outcar(..., extract_list=['epsilon_static'])`
branch (OUTCAR LEPSILON parsing, ~lines 366-422 of that file) is worth
porting, or whether it's already covered elsewhere. It parses two cases:

1. The standard `MACROSCOPIC STATIC DIELECTRIC TENSOR` block (excluding the
   `IONIC CONTRIBUTION` variant) — the normal LEPSILON output.
2. A fallback: the ω→0 limit of the `REAL DIELECTRIC FUNCTION` /
   "density-density" block, for setups where (1) isn't printed.

Checked against real `pymatgen` (`pymatgen.io.vasp.outputs.Outcar.
read_lepsilon`, installed in a scratch environment for this check):
its `dielectric_tensor` covers case (1) with an equally permissive regex
(`MACROSCOPIC STATIC DIELECTRIC TENSOR \(`, which likewise skips the
`IONIC CONTRIBUTION` block since that header has no `(` right after
`TENSOR`), but it does **not** implement case (2) — no `REAL DIELECTRIC
FUNCTION`/density-density handling anywhere in `Outcar`.

That said, this codebase doesn't actually need either the vendored parser
or `pymatgen.Outcar` here: `doped_spectroscopy.ir.parse_born_charges`
already parses the LEPSILON `epsilon` tensor from `vasprun.xml` (not
OUTCAR) via `phonopy.interface.vasp.VasprunxmlExpat`, and that's the
convention this package uses everywhere else for VASP outputs (pymatgen is
only used here for *inputs* — `Structure`, `Incar`, `Kpoints`). `doped_
spectroscopy.raman.collect_dielectric_tensors` reuses that same, already-
tested parser rather than introducing a second output-parsing path (OUTCAR
via a vendored or pymatgen parser) alongside it.

**Consequence**: the density-density (`LOPTICS`) fallback is not supported
by `collect_dielectric_tensors` — only calculations that write the standard
`epsilon` varray to `vasprun.xml` (i.e. `LEPSILON=.TRUE.`, matching
`raman_dielectric_incar` in `doped_spectroscopy/inputs.py`) are. This is
noted in `collect_dielectric_tensors`'s docstring.

## Modifications from upstream

Only internal imports were changed, to make the vendored copy a proper
relative-import subpackage (no other logic touched):

- `utilities.py`: `from spectroscopy.constants import (...)` ->
  `from .constants import (...)`
- `raman.py`: `from spectroscopy import constants, utilities` ->
  `from . import constants, utilities`
- `constants.py`, `units.py`, `ir.py`: unchanged (no internal imports).

Each vendored file also carries an attribution header (origin, commit,
licence, pointer to this file) above its original content.

## Updating this vendored copy

If Phonopy-Spectroscopy gets a relevant fix upstream: re-run
`check_deps.py` against the new commit to confirm the dependency graph
hasn't changed, re-copy the affected file(s), reapply the import
adaptations above, update the commit hash/date at the top of this file, and
re-run the tests that exercise the vendored path
(`tests/test_vendored_spectroscopy.py`, `tests/test_raman.py`).
