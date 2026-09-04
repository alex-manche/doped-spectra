# Figure style

Every `plot_*` function in `doped_spectra.plotting` draws in this
package's own style: white ground, charcoal ink, a colour-blind-safe
palette, Montserrat with fallbacks. Nothing needs to be switched on --
this is the default -- and nothing global changes just because you
imported the package.

```python
from doped_spectra.plotting import (
    set_doped_spectra_style,   # apply globally, for a session
    doped_spectra_style,       # apply for one block, self-restoring
    spectra_palette,           # the colour-blind-safe series colours
    set_default_preset,        # which preset this package's own plots use
)
```

## Presets

| Preset | For | Typography | Lines | Figure |
|---|---|---|---|---|
| `paper` (default) | Journal figures | 9 pt, single column | 1.6 pt | 3.5 × 3.1 in, 400 dpi |
| `presentation` | Slides | 14 pt | 2.6 pt | 7.0 × 4.4 in |
| `dark` | Dark slides | 14 pt, light ink on `#16191C` | 2.6 pt | 7.0 × 4.4 in |

The presets differ only in typography, line weight, figure size and (for
`dark`) which end of the value scale the ink sits on. **The semantic
colours are identical in all three**, so a figure keeps its meaning when
it moves from a paper to a slide.

```python
set_doped_spectra_style("presentation")        # global: also affects your own plt calls
with doped_spectra_style("dark"):              # scoped: restores rcParams afterwards
    ...
set_default_preset("dark")                     # what this package's plot_* calls use
```

## Palette

```python
>>> spectra_palette(3)
['#0072B2', '#D55E00', '#009E73']
```

| Role | Colour | |
|---|---|---|
| Calculated series 1–6 | `#0072B2` `#D55E00` `#009E73` `#CC79A7` `#E69F00` `#56B4E9` | blue, vermilion, green, purple, orange, sky |
| Reference / experimental | `#343A40` | charcoal, dashed (`BULK_COLOR`/`BULK_LINESTYLE`) |
| Supporting ink, annotations | `#7A8288` | grey |
| Grid, hairlines | `#D9DEE5` | |

The series colours are Okabe & Ito's, distinguishable under deuteranopia,
protanopia and tritanopia. Two honest limits, both recorded rather than
glossed:

- Okabe & Ito's yellow (`#F0E442`) is **excluded** from the cycle: it is
  CVD-safe but too low-contrast against white to read as a thin line.
- Only the **first four** are also separated in greyscale (luminance
  0.37 / 0.44 / 0.48 / 0.56). The fifth and sixth (orange, sky blue) are
  far apart in hue but nearly identical in luminance (0.638 vs 0.643), so
  a figure that needs more than four traces *and* must print in greyscale
  wants offsets and direct labels, not more colours.

![palette](../examples/style_figures/00_palette.png)

## Spectroscopy conventions

- **Broadened spectra are the primary object** -- solid, full-weight
  curves. Underlying discrete transitions are drawn *under* them as thin
  translucent sticks (`plot_comparison(..., sticks=True)`), never
  competing with the curve they belong to.
- **Experimental data in charcoal, calculated data in colour.** Route a
  reference trace to the charcoal/dashed styling with `bulk_label=`.
- **Reference positions** (band-gap edges, alignment markers) are
  restrained dashed grey verticals; **region fills** are the same grey at
  0.10 opacity, so they mark a region without competing with the data.
- **Many spectra**: use vertical offsets plus direct labels rather than a
  six-entry legend --
  `plot_comparison(spectra, offset=1.15, direct_labels=True)` annotates
  each trace at its own right-hand end and drops the legend entirely.
- **Legends** are frameless, and move outside the axes automatically once
  there are more than four entries (where matplotlib's `loc="best"` stops
  finding a genuinely free spot).
- **Energy shifts are annotated, not hidden.** `plot_xas_comparison`
  reports any shift `xas.align_spectra` applied, read back from
  `Spectrum.metadata["shift_applied"]` -- a rigid shift moves where a
  peak *appears* without changing the data, so a figure that hides it
  invites the wrong reading.
- **No default titles.** Axis labels always carry units; context belongs
  in the caption.

## Examples

`python examples/style_gallery.py` regenerates
[`examples/style_figures/`](../examples/style_figures) from real data in
this repository (the bulk CdTe IR fixture, `tests/data/CdTe_bulk_IR/`):

| | |
|---|---|
| ![single](../examples/style_figures/01_single_spectrum.png) | ![experiment vs calculated](../examples/style_figures/02_experiment_vs_calculated.png) |
| A single spectrum | Experimental (charcoal) vs calculated (colour) |
| ![sticks](../examples/style_figures/03_transition_sticks.png) | ![offset stack](../examples/style_figures/04_offset_stack.png) |
| Broadened curve over its own transition sticks | Offset stack, directly labelled |

Before and after, same real data:

| Before (`doped` mplstyle) | After (house style) |
|---|---|
| ![before](../examples/style_figures/05a_before_doped_style.png) | ![after](../examples/style_figures/05b_after_house_style.png) |

## Overriding

Everything here is a default, not a policy -- in precedence order:

1. **An explicit `style_file=`** on any `plot_*` call wins whole: it is
   applied via `plt.style.context` and the house style is not merged in.
2. **Explicit arguments** win over the palette: `colormap=` restores
   continuous-colormap sampling, `color=`/`ax=` are honoured as before.
3. **rcParams overrides** can be passed to either entry point:
   `set_doped_spectra_style("paper", **{"figure.figsize": (7, 3)})`.
4. **`set_default_preset(use_house_style=False)`** falls back to `doped`'s
   own mplstyle files entirely -- the exact pre-house-style behaviour.

## Global state

Importing `doped_spectra` does **not** touch matplotlib's rcParams, and
neither does calling a plotting function: the style is applied inside a
`matplotlib.rc_context` and unwound afterwards, so a figure you draw next
with plain matplotlib looks exactly as it would have. `set_doped_spectra_
style` is the one function that changes global state, because that is
what calling it means.

(This was not previously true. `styled_plot` used to reproduce `doped`'s
own `plt.style.use(...)`-then-`style.context(...)` double call, whose
first half permanently restyled the process on every plot call.)

## Fonts

Montserrat first, then Helvetica Neue / Helvetica / Arial / Liberation
Sans / DejaVu Sans. The last entry ships with matplotlib, so the stack
always resolves: a machine without Montserrat renders in the next
available face silently, with no `findfont` warnings and no failure. Ask
for something else with `set_doped_spectra_style(font="Fira Sans")` --
your choice goes to the front, the fallbacks stay behind it.
