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
| `publication` | Journal submission | 7 pt (6.5 pt ticks and legend), Arial/Helvetica | 1.0 pt | 3.35 × 2.5 in, 600 dpi, opaque |

The presets differ only in typography, line weight, figure size and (for
`dark`) which end of the value scale the ink sits on. **The semantic
colours are identical in all of them**, so a figure keeps its meaning when
it moves from a paper to a slide.

`publication` is the file a journal asks for rather than a figure to look
at on screen: one 85 mm column at its printed size, so 7 pt text is
7 pt in print with no rescaling, 0.6 pt spines and ticks, 600 dpi for
line art, and an **opaque white background**, so the figure does not
depend on what a journal's production system puts behind it. Its font
stack puts Arial and Helvetica first, then Liberation Sans (Arial's
metrics, the usual stand-in on Linux), then the package's own; PDFs embed
the face as TrueType, so the text stays editable. **Its width is final**:
a stacked comparison, which every other preset draws twice as wide, is
fitted to the column with its proportions kept (its height halved with
its width), with the legend kept inside the column when it moves beside
the axes; a per-species panel plot puts its panels side by side in the
one column, under a single shared x label. `--dpi`, `--transparent` and
the other flags still override it, as with any preset (`spec ir plot ...
--style-preset publication`, or `set_default_preset("publication")` from
Python), and `--figsize` then sets that final width.

```python
set_doped_spectra_style("presentation")        # global: also affects your own plt calls
with doped_spectra_style("dark"):              # scoped: restores rcParams afterwards
    ...
set_default_preset("dark")                     # what this package's plot_* calls use
```

## Transparent backgrounds, and the trade-off

**Every figure this package saves has a transparent background by
default** (the `publication` preset excepted) — `savefig(...,
transparent=True)`, applied once in `_doped_style.styled_plot` (the
decorator every `plot_*` function wears) rather than function by
function. The file is written while the style is still in force, so a
preset's fonts, PDF font type and dpi reach it too. A figure therefore drops into a slide
or a poster with no white rectangle around it.

That is not free, and the cost is worth stating plainly: **a transparent
background means the ink has to suit whatever the figure lands on.** The
default ink is charcoal (`#343A40`) — correct on white paper, and very
nearly invisible on a dark slide. One file cannot satisfy both. So:

| Background | Use |
|---|---|
| light (paper, white slides) | the default: `paper` preset, transparent |
| dark slides | `--style-preset dark`, which inverts text, axes, ticks and labels to `#E8EAED` — and which is only *useful* transparent, since its own dark ground would otherwise be baked into the file |
| anything else | `--no-transparent`, plus `--facecolor` to choose the colour |

The rcParam `savefig.transparent` is set to `True` (`False` for
`publication`) to match, so
inspecting rcParams cannot contradict the files that get written — and a
`plt.savefig()` of your own, after `set_doped_spectra_style()`, behaves
the same way as `spec`'s.

## Customising a figure from the CLI

Every `plot` subcommand — and `spec report`, which also writes figures —
carries one shared group of flags (defined once in
`cli._add_figure_style_args`, never per technique):

```bash
spec raman plot --input raman.json --output raman.pdf     --style-preset presentation --font-size 16     --colors '#0072B2' '#D55E00' --grid --verbose
```

| Flag | Effect |
|---|---|
| `--transparent` / `--no-transparent` | background transparency (default: transparent) |
| `--dpi` | `figure.dpi` and `savefig.dpi` |
| `--figsize W H` | **base** figure size in inches (see the note below) |
| `--font-family` / `--font-size` | `font.family`; `--font-size` scales the whole type scale |
| `--colors C1 C2 …` | the series colour cycle (`axes.prop_cycle`) |
| `--facecolor` / `--edgecolor` | background and border, when not transparent |
| `--grid` / `--no-grid` | `axes.grid` |
| `--format {png,pdf,svg}` | inferred from `--output`'s extension when omitted |
| `--style-preset {paper,presentation,dark,publication}` | one of the presets above |

Two behaviours worth knowing:

- **`--font-size` scales, it does not flatten.** The presets set label,
  tick and legend sizes independently, so `--font-size 18` on the
  `paper` preset multiplies all of them by 18/9 rather than setting every
  text size to 18 — the typography's ratios survive. `--verbose` prints
  the factor used.
- **`--figsize` is a base, not a final size.** A few plots derive their
  geometry from `figure.figsize` rather than using it verbatim (a stacked
  comparison doubles the width and grows the height with the number of
  traces; a per-species panel plot widens per panel), and
  `bbox_inches="tight"` then trims to the drawn content — so the saved
  file's pixel size is not simply `figsize × dpi`. Under `publication`
  the width is final instead: those plots fit themselves to it.

### Priority

```
style_file  <  --style-preset  <  individual flags
```

An explicit flag always wins. Each layer is a nested context, so a flag
overrides one rcParam rather than replacing the whole layer beneath it:
`--font-size 21` on top of a `.mplstyle` keeps everything else that file
set. A `style_file` with no preset and no flags still behaves exactly as
it always did — whole and unmodified — so no existing Python caller
changes behaviour.

`--verbose` reports what was resolved and where each setting came from,
in the order applied:

```
(figure style, in the order applied -- later wins:)
    style_preset = 'dark'                        <- --style-preset
    dpi = 150.0                                  <- --dpi
    transparent = False                          <- --no-transparent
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

Everything here is a default, not a policy -- in precedence order (see
[Priority](#priority) above for how the CLI's flags fit in):

1. **An explicit `style_file=`** on any `plot_*` call wins whole: it is
   applied via `plt.style.context` and the house style is not merged in
   -- unless a preset or an individual setting is *also* requested
   (`FigureOverrides`), which then layers on top of it.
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
