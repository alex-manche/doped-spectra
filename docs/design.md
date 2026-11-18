# Architecture and design decisions

Moved here from the README so the README itself stays a one-page overview.
See [`techniques.md`](techniques.md) for the per-technique status/notes
this general architecture supports.

## Module contract

XAS and optical response separate engine I/O from shared analysis:

```text
backends/vasp.py   ┐
backends/feff.py   ├─ input writers + output readers → arrays and physical metadata
backends/gpaw.py   ┘
xas.py            → site selection, manifests, caching, weighting → Spectrum
optical.py        → shared dielectric analysis → absorption / EELS / reflectivity
core.py           → shared Spectrum operations and serialization
plotting.py       → shared figures and comparisons
```

The public `generate_xas_calculation` and `parse_xas_calculation` signatures
are unchanged. VASP helper imports from `xas` and the old `_feff`/`_gpaw`
modules remain available as compatibility imports. Schema 1 manifests
without a backend field still select VASP.

### Capabilities

`doped_spectra.backends` is the source of implemented backend capabilities:

```python
from doped_spectra.backends import available_backends, get_capabilities

available_backends("xas")      # ("vasp", "feff", "gpaw")
available_backends("exafs")    # ("feff",)
available_backends("optical")  # ("vasp", "gpaw")
available_backends("eels")     # ("vasp", "gpaw")
get_capabilities("gpaw").require("xas", edge="K")
```

The immutable records describe supported techniques, XAS edge restrictions,
external runtime requirements and physical limitations. `supports`/`require`
refer to setup and parsing implemented in this package, not whether an engine
is installed or whether every structure is valid. Adapter validation still
checks the actual physical settings. The CLI backend choices and `spec info`
use the same registry.

| Backend | Implemented techniques | XAS constraints |
| --- | --- | --- |
| VASP | IR, Raman, NMR, XAS/XANES, XPS, optical, photoemission, PL | Alignment needed across calculations; existing technique validity checks apply |
| FEFF | XAS/XANES, EXAFS | Finite clusters; EXAFS returns chi(k) in inverse angstroms |
| GPAW | XAS/XANES, optical/EELS | XAS: K edge, closed shell, finite differences; optical/EELS: 3D periodic PW RPA at q=0. Both: neutral, nonmagnetic, PBE/LDA |

Other technique workflows retain their existing VASP implementations; GPAW
phonon, NMR, XPS and PL support remains future work.

### Adding an XAS backend

The adapter contract is defined in `backends/_base.py`:

1. `prepare_xas(structure, edge, options, calculated_sites)` validates inputs
   and returns `XASSetup`: a per-site writer, engine provenance, optional
   result fields, and fields shared with a far-site representative.
2. `xas_parser(root, manifest, outcar_name)` returns `XASParser`: a per-site
   reader producing `XASCurve` arrays, quantity/units, alignment metadata,
   grid/extrapolation policies, and a total-provenance aggregator.
3. Register the capability record and add the adapter module. Keep engine
   parameter handling at the API/CLI boundary. Add numerical and physical
   validation tests for the adapter, then exercise the common workflow.

Backends never construct `Spectrum` or import plotting. The shared workflow
reads each calculation directory once, copies its curve for each represented
site, and computes the multiplicity-weighted average. VASP and FEFF keep the
first site's grid and their existing interpolation behavior; GPAW uses the
union of site grids and zero extension to preserve DKS-shifted energy ranges.
An adapter supplies the alignment convention: VASP requires alignment, FEFF
XANES uses its absolute energy scale, FEFF EXAFS needs no energy alignment,
and GPAW requires supplied per-site DKS energies for an aligned average.

`REQUIRE_PAIRED_REGION` preserves the existing input contract: VASP and FEFF
require defect coordinates and a truncation radius together, while GPAW also
allows coordinates alone as provenance. A radius always requires coordinates.

The setup → external calculation → parse → plot sequence and the shared
`Spectrum` JSON format remain the same for all engines. The generated compute
scripts use GPAW; setup and parsing do not require it.

### Optical adapters

`prepare_optical(structure, options)` returns `OpticalSetup` with the writer
and provenance. `read_optical(root, manifest, outcar_name, local_field_effects)`
returns `OpticalData` arrays, structure and physical metadata. `optical.py`
creates the shared `DielectricFunction` and derives the same `Spectrum`
quantities for either engine. VASP optical I/O resides in `backends/vasp.py`;
GPAW delegates to `backends/_gpaw_optical.py`. The GPAW output contains both
local-field choices; only diagonal Cartesian components are computed.
See [the GPAW optical guide](gpaw-optical.md) for the model and data contract.
Legacy optical manifests and bare OUTCAR directories still select VASP.

## Figures

**See [`plotting.md`](plotting.md) for the figure style itself** -- the
palette, the presets (`paper`/`presentation`/`dark`/`publication`), the
spectroscopy conventions, and the public entry points
(`set_doped_spectra_style`, `doped_spectra_style`, `spectra_palette`).
This section covers how that style interoperates with `doped`'s own.

`plotting.py` keeps Montserrat and the single-column figure geometry
`doped` uses, and reuses `doped`'s label/colour utilities, so a `doped`
transition-level diagram and one of this package's spectra still read as
coming from the same toolchain rather than a third-party tool bolted on
next to it (see `_doped_style.py`'s module docstring for the full
mechanism):

- A single decorator (`_doped_style.styled_plot`) applies the style
  around every `plot_*` function, rather than the logic being duplicated
  into each one. Every function takes `style_file=None` (an explicit
  mplstyle path, which always wins) and `filename=None` (saves the figure
  there if given). This originally reproduced `doped`'s own
  `plt.style.use(style_file)`-then-`with plt.style.context(style_file):`
  double call verbatim, including the permanent global mutation in its
  first half; it now applies the house style through
  `matplotlib.rc_context` instead, so a plot call leaves rcParams exactly
  as it found them (see `plotting.md`, "Global state").
- Two figure families, matching which of `doped`'s own two mplstyle files
  a plot is conceptually closest to: compact single-column spectra
  (IR/Raman/NMR/XAS comparisons, sub-gap absorption, mode character) and
  the wider multi-panel shift-vs-distance-to-defect plots. Under the house
  style these differ only in figure size; `set_default_preset(
  use_house_style=False)` maps them back to `doped.mplstyle` and
  `displacement.mplstyle` exactly as before.
- `doped.utils.plotting`'s own `get_colormap`/`get_linestyles`/
  `get_legend_font_size`/`format_defect_name` are reused as-is (not
  reimplemented) — `format_defect_name` in particular for every
  defect-labelled legend entry (`"v_Cd_0"` → `$V_{Cd}^{0}$`), and the same
  bulk-vs-defect colour convention (bulk black/dashed, defect(s) from
  `get_colormap`) is used across every technique's comparison plot.
- Everything degrades cleanly to plain `matplotlib` defaults if `doped`
  isn't importable — the style (and the label/colour utilities) is a
  visual nicety, never a hard requirement for a plot to be produced.

**`plot_mode_character`** — frequency (x) vs. character on a chosen
atomic motif (y), point size proportional to IR intensity. This is the
figure that would have immediately shown neutral v_Cd's Te-Te dimer
stretch mode at 153.6 cm⁻¹ (89% of the mode's weight on the two dimer
atoms) among its ~186 other Gamma-point modes, instead of requiring a
console table scan (`phonons.rank_modes_by_character`, which builds the
table this plots) — see also `examples/02_mode_character.ipynb` for the
interactive version:

```python
from doped_spectra.geometry import find_shortest_pair
from doped_spectra.phonons import gamma_eigendisplacements, rank_modes_by_character
from doped_spectra.plotting import plot_mode_character

# gamma_eigendisplacements does the Phonopy raw-eigenvector -> mass-weighted
# real eigendisplacement conversion AND the THz -> cm^-1 unit conversion in
# one place -- both used to be hand-rolled per caller, and a skipped
# THz -> cm^-1 step is a real, silent failure mode (character_filter/
# generate_raman_displacements/generate_raman_calculation's frequency-window
# checks all silently retain zero modes if fed THz instead of cm^-1; a
# warning now fires if a frequency array looks suspiciously THz-scale).
freqs_cm1, eigendisplacements = gamma_eigendisplacements(phonon)

dimer_i, dimer_j, _ = find_shortest_pair(structure, species="Te")
table = rank_modes_by_character(freqs_cm1, eigendisplacements, structure, [dimer_i, dimer_j])

# Full per-mode IR intensities (not just the ones ir.gamma_point_ir_spectrum
# keeps after its drop_below_cm1 cut) -- see ir.ir_spectrum_from_arrays.
ir_intensities = ir_spectrum_from_arrays(
    freqs_cm1, eigendisplacements, born_charges, drop_below_cm1=-1e9
).intensities

ax = plot_mode_character(table, ir_intensities=ir_intensities, filename="mode_character.png")
```

`plot_comparison` (IR/Raman/NMR), `plot_shifts_vs_distance`/`plot_core_
level_shifts` (NMR/XPS shift-vs-distance — two thin technique-specific
wrappers around one shared implementation, not two near-duplicate ones),
`plot_xas_comparison`/`plot_xas_vs_distance` and `plot_subgap_absorption`
(optical) all follow the same contract: `ax=`/`axes=` to compose into an
existing multi-panel figure, a returned `Axes`/array of `Axes`, no default
title, axis labels always carrying units.
