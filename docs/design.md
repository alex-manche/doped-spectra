# Architecture and design decisions

Moved here from the README so the README itself stays a one-page overview.
See [`techniques.md`](techniques.md) for the per-technique status/notes
this general architecture supports.

## Module contract

Each technique lives in its own module and follows the same contract:

```
inputs.py     ->  INCAR sets per technique (doped-style overridable defaults)
<technique>.py ->  workflow helpers + parse to a common `Spectrum` object
plotting.py   ->  pristine-vs-doped stacked/overlaid comparisons
```

Every technique also follows the same three-stage shape end to end (both
as a direct Python call and as the `spec` CLI, see `docs/tutorial.md`):
`setup` (write VASP inputs) -> `parse` (VASP output -> `core.Spectrum`
JSON) -> `plot` (Spectrum JSON -> a figure).

## Figures

`plotting.py` is styled to match `doped`'s own figures, so a `doped`
transition-level diagram and one of this package's spectra read as coming
from the same package, not a third-party tool bolted on next to it (see
`_doped_style.py`'s module docstring for the full mechanism):

- The exact style-application pattern `doped` itself uses (identical in
  `thermodynamics.py`/`corrections.py`/`utils/displacements.py`/`utils/
  eigenvalues.py`) — `plt.style.use(style_file)` followed by `with plt.
  style.context(style_file):`, a deliberate double call that's `doped`'s
  own documented Jupyter workaround, reproduced as-is rather than "fixed"
  — applied via a single decorator (`_doped_style.styled_plot`), not
  duplicated into every `plot_*` function. Every function takes
  `style_file=None` (same docstring as `doped`: *"Path to a mplstyle file
  to use for the plot. If None (default), uses the default doped style"*)
  and `filename=None` (saves the figure there if given).
- Two style families, matching which of `doped`'s own two mplstyle files a
  plot is conceptually closest to: `doped.mplstyle` (compact 3.5x3.5in
  spectra — IR/Raman/NMR/XAS comparisons, sub-gap absorption, mode
  character) and `displacement.mplstyle` (`doped`'s own displacement
  -analysis style, used here for the shift-vs-distance-to-defect panels).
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
from doped_spectroscopy.geometry import find_shortest_pair
from doped_spectroscopy.phonons import gamma_eigendisplacements, rank_modes_by_character
from doped_spectroscopy.plotting import plot_mode_character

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
