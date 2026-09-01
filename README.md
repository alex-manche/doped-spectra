# doped-spectroscopy

Simulated spectroscopy (IR, Raman, NMR, XAS, XPS, UV-Vis/EELS, valence-band
photoemission, photoluminescence) of doped/defective solids from VASP
(≥ 6.6.1), designed to interoperate with
[doped](https://github.com/SMTG-Bham/doped): take the relaxed bulk and
defect supercells that `doped` produces, generate the spectroscopy inputs,
parse the outputs, and compare pristine vs. doped spectra. Each technique
is its own module with the same `setup` -> `parse` -> `plot` shape, wired
identically whether called from Python, the `spec` CLI, or a notebook.
Below: the Te-Te dimer of neutral v_Cd in CdTe, picked out of ~186
Gamma-point modes by projecting each one onto the dimer's own bond axis
(`plot_mode_character`, `docs/design.md`).

![v_Cd(0) mode character: frequency vs. stretch/bend character on the Te-Te dimer, point size proportional to IR intensity](examples/CdTe/cdte_figures/vCd0_mode_character.png)

**Status: private prototype.** First test system: CdTe (the doped tutorial
material — v_Cd, Te_Cd, Cd_i, ...).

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

`spec <technique> --help` (`ir`/`raman`/`nmr`/`xps`/`xas`/`optical`/
`photoemission`/`pl`) lists every stage and flag; `--incar KEY=VALUE`
(repeatable) forwards any INCAR tag the CLI doesn't have its own flag for;
`--dry-run` shows exactly what `setup` would write without writing it.

## Where to go next

- **Full tutorial**, with a complete real-numbers CdTe walkthrough:
  [`docs/tutorial.md`](docs/tutorial.md).
- **Interactive notebooks** (run on test fixtures, no VASP needed):
  [`examples/`](examples/) — start with
  [`00_quickstart.ipynb`](examples/00_quickstart.ipynb).
- **Per-technique status** (what's wired up, what's pinned against real
  VASP output, what's still open): [`docs/techniques.md`](docs/techniques.md).
- **VASP pitfalls** hit while developing this package (`NCORE`, `NBANDS`,
  semi-core POTCARs, THz vs. cm⁻¹): [`docs/pitfalls.md`](docs/pitfalls.md).
- **Architecture and design decisions** (module contract, plotting/style
  mechanism): [`docs/design.md`](docs/design.md).
- **Licence details** (this package is MIT; Galore, an optional dependency,
  is GPL v3): [`docs/licence.md`](docs/licence.md).
- **Roadmap**: [`docs/roadmap.md`](docs/roadmap.md).
- **Development/testing setup** (dependency policy, lock file, CI):
  [`docs/dev.md`](docs/dev.md).
- **Test-data provenance** (real VASP output fixtures under `tests/data/`):
  [`tests/data/README.md`](tests/data/README.md).
