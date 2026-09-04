# doped-spectra

![doped-spectra logo](assets/logo.png)

Simulated spectroscopy (IR, Raman, NMR, XAS, XPS, UV-Vis/EELS, valence-band
photoemission, photoluminescence) of doped/defective solids from VASP
(≥ 6.6.1), designed to interoperate with
[doped](https://github.com/SMTG-Bham/doped): take the relaxed bulk and
defect supercells that `doped` produces, generate the spectroscopy inputs,
parse the outputs, and compare pristine vs. doped spectra. Each technique
is its own module with the same `setup` -> `parse` -> `plot` shape, wired
identically whether called from Python, the `spec` CLI, or a notebook.

Four of those techniques on the same real result — neutral v$_{Cd}^0$ in
CdTe, a cadmium vacancy whose two under-coordinated Te neighbours relax
into a **Te-Te dimer** (see the box below for all five):

<table>
<tr>
<td width="50%">
<img src="examples/CdTe/cdte_figures/vCd0_mode_character.png" width="100%">
<sub>Mode character: the Te-Te dimer stretch (153.6 cm⁻¹, 89% of the mode's weight on the two dimer atoms) stands out from ~186 other Gamma-point modes.</sub>
</td>
<td width="50%">
<img src="examples/CdTe/cdte_figures/vCd0_xps_shifts.png" width="100%">
<sub>XPS core-level shift vs. distance to the vacancy: the two dimer Te atoms sit roughly ±0.5 eV either side of the bulk line.</sub>
</td>
</tr>
<tr>
<td width="50%">
<img src="examples/CdTe/cdte_figures/vCd0_nmr_shifts.png" width="100%">
<sub>NMR shift vs. distance: the dimer sites are ~42,000 ppm outliers against an otherwise flat, bulk-like background.</sub>
</td>
<td width="50%">
<img src="examples/CdTe/cdte_figures/vCd0_raman.png" width="100%">
<sub>Raman: the same 153.6 cm⁻¹ mode that's almost silent in IR dominates here — IR/Raman complementarity for a homopolar bond.</sub>
</td>
</tr>
</table>

### What this actually gives you: v$_{Cd}^0$, one defect, five spectroscopies

- **IR**: no new peak — bulk's one triply-degenerate active mode (total
  intensity 8.76) redistributes onto ~180 defect modes (8.08 total,
  conserved to ~8%), a symmetry-breaking signature, not a new line.
- **Raman**: the Te-Te dimer stretch at **153.6 cm⁻¹** dominates (89% of
  that mode's weight on the two dimer atoms) and is IR-silent.
- **XPS**: the two dimer Te atoms shift **+0.53 / -0.47 eV** off the bulk
  3d line — a chemical shift, not a whole new peak.
- **NMR**: the dimer sites diverge by a combined **~42,000 ppm** shift
  contrast, against every far site sitting within a few hundred ppm of
  zero.
- **Photoemission**: the dimer's dangling-bond state sits occupied
  **inside the band gap** — invisible in the bulk PDOS at that energy.

## Install

```bash
pip install -e ".[all]"
spec info   # what's installed, what's usable -- run this first
```

## Quickstart

From a relaxed structure to a spectrum, no Python required:

```bash
spec ir setup --structure CONTCAR --output-dir ir/   # write VASP inputs
#  ... run VASP yourself ...
spec ir parse --dir ir/ --output ir/spectrum.json     # VASP output -> Spectrum JSON
spec ir plot --input ir/spectrum.json --output ir.png
```

`spec <technique> --help` (`ir`/`raman`/`nmr`/`xps`/`xas`/`xanes`/`exafs`/
`optical`/`photoemission`/`pl`) lists every stage and flag; `--incar
KEY=VALUE` (repeatable) forwards any INCAR tag the CLI doesn't have its own
flag for; `--dry-run` shows exactly what `setup` would write without writing
it.

`xanes` and `exafs` are the two X-ray absorption **regions** as their own
subcommands — different calculations (full multiple scattering vs. a path
expansion), not two accuracy levels — each with that region's own defaults
and flags; `xas` remains the generic entry point over both. Running FEFF
needs the external FEFF binary, which is **not** a pip dependency
([tutorial section 4](docs/tutorial.md#4-xas-the-feff-backend-and-why-its-worth-installing)).

## Technique status

| Technique | VASP route | Status |
|---|---|---|
| IR | Phonopy phonons + LEPSILON Born charges | Pinned against real VASP 6.6.0 (Z\*=+2.335, eps_inf=8.72, one 139.3 cm⁻¹ T2 mode) |
| Raman | Finite-diff d(eps)/dQ, vendored Phonopy-Spectroscopy maths | Wired end-to-end incl. mode-character targeting; not yet pinned against real output |
| NMR | LCHIMAG shielding, LEFG quadrupolar | Shielding pinned against real VASP 6.6.0; EFG (LEFG) still unverified |
| XAS / EXAFS | Supercell core-hole (ICORELEVEL=2), **or FEFF** real-space clusters (`--backend feff`), XANES or EXAFS | Both backends wired to one `Spectrum`/manifest contract; `spec xanes`/`spec exafs` give each region its own defaults; EXAFS gives chi(k) plus a k->R transform ([`docs/exafs.md`](docs/exafs.md)); the VASP fixture's own spectrum is NBANDS-starved ([`docs/xas-diagnosis.md`](docs/xas-diagnosis.md)) |
| XPS | Core-level shifts (ICORELEVEL=1/2) | Initial-state pinned against a real OUTCAR; final-state untested |
| UV-Vis / EELS | Frequency-dependent dielectric function (LOPTICS) | Written and tested against VASP 6.6.0 |
| Photoemission (UPS/XPS/HAXPES) | Projected DOS (LORBIT=11) via Galore | Wired for all three regimes; no real PDOS fixture yet |
| Automated bulk-vs-defect analysis | Post-processing layer over every technique above | Validated on synthetic + real-matching (v$_{Cd}^0$) scenarios |
| Photoluminescence | 1D configuration-coordinate model | Wired; 1D/single-mode/harmonic limits stated explicitly |

Full per-technique detail (what's pinned, what's open, why each design
choice): [`docs/techniques.md`](docs/techniques.md).

## Where to go next

- **Full tutorial**, with a complete real-numbers CdTe walkthrough:
  [`docs/tutorial.md`](docs/tutorial.md).
- **Interactive notebooks** (run on test fixtures, no VASP needed):
  [`examples/`](examples/) — start with
  [`00_quickstart.ipynb`](examples/00_quickstart.ipynb).
- **VASP pitfalls** hit while developing this package (`NCORE`, `NBANDS`,
  semi-core POTCARs, THz vs. cm⁻¹): [`docs/pitfalls.md`](docs/pitfalls.md).
- **Architecture and design decisions** (module contract, plotting/style
  mechanism): [`docs/design.md`](docs/design.md).
- **Licence details** (this package is MIT; Galore, an optional dependency,
  is GPL v3): [`docs/licence.md`](docs/licence.md).
- **EXAFS** (chi(k), the Fourier transform and its conventions, why peaks
  are not bond lengths): [`docs/exafs.md`](docs/exafs.md).
- **Installing FEFF** (not a pip dependency: source, licence caveat, an
  Apptainer recipe, and what the CdTe test case actually gains from it):
  [tutorial section 4
  ](docs/tutorial.md#4-xas-the-feff-backend-and-why-its-worth-installing).
- **Roadmap**: [`docs/roadmap.md`](docs/roadmap.md).
- **Development/testing setup** (dependency policy, lock file, CI):
  [`docs/dev.md`](docs/dev.md).
- **Test-data provenance** (real VASP output fixtures under `tests/data/`):
  [`tests/data/README.md`](tests/data/README.md).
