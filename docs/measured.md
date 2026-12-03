# Measured spectra

`doped_spectra.measured` reads a measured spectrum with its units, its
source and a checksum, so that a comparison with a computed spectrum can
say exactly which data it used, and compares the two by stated rules, so
that disagreement shows.

Measured data are not kept in this repository. Digitised literature data
stay with the run that uses them (`studies/`), cited, and are never
redrawn as ours.

## The sidecar

A measured spectrum is a CSV and a YAML sidecar that names it:

```yaml
file: fe_k_xanes.csv
technique: xas                  # a Spectrum kind: ir, raman, nmr, xas, xps, optical,
                                # photoemission, pl, exafs, tas, xrd
x: {column: energy, units: eV}
y: {column: mu, units: arb, quantity: normalised absorption}
source:
  reference: A. Author et al., J. Mater. Chem. A 12, 345 (2024)
  doi: 10.1039/d4ta00000a       # null for unpublished data
  figure: Fig. 3b               # null if not read from a figure
  digitised: true
conditions: {temperature_K: 300, mode: fluorescence}
reference_file: fe_k_xanes_undoped.csv   # optional: the undoped sample
```

```python
from doped_spectra.measured import read_measured

doped = read_measured("fe_k_xanes.yaml")
undoped = read_measured("fe_k_xanes.yaml", reference=True)
```

The result is a `Spectrum` (`is_stick=False`). Its metadata record the
source, the conditions, the columns, the units, any conversion, and the
SHA-256 of each file.

What is refused, rather than guessed:

- a missing key (every key but `reference_file`; `conditions` may be `{}`),
  and an unknown one;
- digitised data that do not name their figure;
- a technique that is not a `Spectrum` kind (there is no Mössbauer kind yet);
- a column the file does not have, a column named in a file without a
  header (give a 0-based index), or a first row that mixes numbers and text;
- an empty, non-numeric or non-finite cell, and a repeated x: nothing is
  averaged or dropped. Rows are sorted by x; lines starting with `#` are
  skipped.

## Units

x and y each need a unit the module knows. A missing or unknown one is
refused, and so is an x unit that does not fit the technique (an XAS in
ppm).

| Dimension | Units |
|---|---|
| energy | `eV`, `meV`, `keV` |
| wavenumber | `cm-1` |
| length | `nm`, `A`, `um` |
| inverse length | `A^-1`, `nm^-1` |
| chemical shift | `ppm` |
| velocity | `mm/s` |
| angle | `deg` |
| frequency | `Hz`, `kHz`, `MHz` |
| y (never converted) | `arb`, `counts`, `counts/s`, `1`, `%`, `cm-1`, `cm^2` |

`read_measured(..., x_units="eV")` converts x by exact factors only:

- within a dimension;
- between energy and wavenumber, by hc/e (exact in SI since 2019);
- on a photon axis only (IR, UV-Vis, PL, TAS), between wavelength and
  energy or wavenumber, E = hc/(eλ). Elsewhere a length is a distance
  (EXAFS R), or a Raman spectrum would need its laser line, so it is
  refused.

A conversion needs `y.per_x` stated in the sidecar. `true` means y is a
density per unit x (a PL spectrum per nm): it takes the exact Jacobian
|dx_file/dx|, which keeps its area. `false` means y is a value at each x
(absorbance, absorption coefficient), which is kept. Without `per_x` the
conversion is refused: a band read per nm and drawn per eV without the
Jacobian moves and changes shape.

## Comparing with a computed spectrum

`agreement(computed, measured, ...)` moves the computed spectrum onto the
measured axis by one stated rule, scales each side by one stated rule, and
records numbers. Nothing is fitted (no optimised shift, scale or
broadening: a fitted shift makes a wrong spectrum agree), and nothing is
graded: a checker reads the numbers against its own criterion.

```python
from doped_spectra.measured import EdgeWindows, agreement, read_measured

measured = read_measured("fe_k_xanes.yaml")
result = agreement(computed, measured, tolerance=0.5,
                   alignment="edge_half_step", normalisation="edge_step",
                   edge_windows=EdgeWindows(pre=(-40, -20), post=(20, 50)))
result.as_dict()   # JSON: the rules, the shift, the scales, the metrics
```

| Alignment | Rule |
|---|---|
| `none` | no shift |
| `shift` | a constant you give (`shift=`) |
| `edge_half_step` | the edges meet where each crosses half its own edge step. The edge is the steepest rise; the step is the post-edge mean minus the pre-edge mean, over windows given as offsets from it (`edge_windows=`). The upward crossing nearest the steepest rise, linearly interpolated |
| `reference_peak` | the highest point in a window (`peak_window=`, and `computed_peak_window=` if the computed line is elsewhere on its own axis) meets its partner. A highest point at the window's edge is refused |

| Normalisation | Rule |
|---|---|
| `none` | as given |
| `max`, `area` | each side by its own largest magnitude, or area, over the compared range |
| `edge_step` | each side less its pre-edge mean, over its edge step (`edge_windows=`) |
| `host_peak` | each side over the height of its host's peak in a window on the measured axis (`host_window=`): the defect-to-bulk ratio is kept |

Each side is scaled once, at the stated alignment. A computed stick
spectrum is refused: broaden it with a stated width first. A parameter the
chosen rules do not use is refused, not ignored. Spectra in different
units or of different kinds are refused (read the measured one with
`x_units=`).

On the measured points the computed spectrum covers, each `Metrics`
records:

- `pearson_r`;
- `nrms` and `max_deviation`: the RMS and the largest |computed − measured|,
  each over the measured range (max − min), and `max_deviation_at`. An RMS
  over a wide range dilutes a disagreement in one place: a defect line
  three times too strong can leave it under 0.05, while the largest
  deviation and the heights show it;
- peaks from `scipy.signal.find_peaks` at a stated `prominence` (a
  fraction of each side's own range, default 0.05), matched one to one
  within `tolerance` (required, in x units), same sign, closest pairs
  first, with each side's normalised height; unmatched peaks on both sides;
- `coverage`: the fraction of the measured points compared, so a
  comparison over a sliver of the data shows as one.

`result.aligned` holds them at the stated alignment and `result.zero_shift`
at zero shift, always. Where a metric cannot be computed (no overlap at
zero shift, a constant curve) it is `None`, with a `note`.

### The defect signal

`mode="difference"` compares the measured doped-minus-undoped spectrum
with the computed defect signal, sample minus bulk:

```python
undoped = read_measured("fe_k_xanes.yaml", reference=True)
agreement(sample_spectrum, measured, measured_reference=undoped, mode="difference",
          tolerance=0.5, normalisation="host_peak", host_window=(7125, 7135))
```

`sample_spectrum` is a `sample.SampleSpectrum` (or give the sample as a
`Spectrum` and `computed_bulk=`). The undoped spectrum is interpolated
onto the doped one's points, and points outside its range are dropped and
counted. Alignment comes from the bulk and the undoped spectrum, and
normalisation from the host (`host_peak`, `edge_step` or `none`). `max`
and `area` are refused here: scaling a difference by itself erases its
size, which is what it says about the defects. Troughs (intensity a
defect takes away) are matched as well as peaks.

## Published parameters

`compare_parameters(computed, measured, computed_units=, measured_units=)`
sets computed values beside a published fit table, for instance a
Mössbauer quadrupole splitting per site. Pairs are by name only (`pairs=
{computed: measured}`, one to one; by default the names both share),
never by closeness. Values convert exactly or are refused. `magnitude=True`
compares |values|, since a powder doublet does not give the sign of its
splitting. Each row has the difference and, with an uncertainty, the
difference over it; unpaired names are listed on both sides.

## The overlay figure

```python
from doped_spectra.plotting import plot_measured_overlay

plot_measured_overlay(computed, measured, tolerance=0.5, alignment="shift", shift=1.2,
                      filename="compare.png")
# or, with an Agreement already made from the same two: result=result
```

- **Above**: the measured spectrum in the ink colour (open markers, or a
  thin line past 200 points) and the computed one after the stated
  alignment and normalisation. With a non-zero shift, the computed curve
  at zero shift as well, dotted.
- **Below**: the residual, measured − computed, on the measured points
  the metrics used (`measured.residual`), at the shift and, dashed, at
  zero shift. Its y range is symmetric and at least 5% of the measured
  spread, so rounding noise is drawn flat.
- **Above the axes**: r, nRMS, the largest deviation and the matched
  peaks at the stated shift **and** at zero shift, always both, so a
  shift cannot hide a disagreement.
- **Under the figure**: `measured.caption(result)`, which gives the source, DOI, figure,
  whether digitised, the computed axis, and the alignment and
  normalisation rules.

The x range is the measured one (or `x_range`). XPS and NMR run with x
decreasing to the right. The computed curve takes its defects' kind colour
when they are all of one kind (a dopant line or edge is extrinsic,
`kind_color`), else the first series colour. The figure works with every
preset; under `publication` the column width stays 3.35 in.

## `spec compare` and `spec sample --measured`

```bash
spec compare --computed out/sample_raman.json --measured raman_exp.yaml \
    --align reference_peak --peak-window 95 105 --tolerance 2 --output figs
spec compare --computed ir_q0.json --measured ir_exp.yaml --fwhm 4 --tolerance 4   # a per-state parse: sticks
spec sample --technique xps --bulk bulk/xps --defects defects.yaml --linewidth 0.4 --level 3d \
    --dopant-line Mo --reference-compound moo2/xps --reference-alignment 0 --reference-be 229.0 \
    --measured mo3d.yaml --tolerance 0.2 --output-dir sample
```

`--computed` is any spectrum JSON the package writes: `sample_<technique>.json`, a scan point
(`sample_<technique>_<parameter>_<value>.json`) or a per-state parse. A
stick spectrum needs `--fwhm` (and `--lineshape`, Lorentzian by default):
each stick becomes a line of that width with area equal to its intensity, on a grid of
FWHM/20 that reaches 10 FWHM past both the sticks and the measured range
(`measured.broaden`). A curve given `--fwhm` is refused, since broadening it again would
smear it twice.

The rules are `agreement`'s: `--align`, `--shift`, `--edge-windows PRE_START
PRE_END POST_START POST_END`, `--peak-window`, `--computed-peak-window`,
`--normalise` (default `max`), `--host-window`, `--tolerance` (required:
it is the measurement's resolution, so the package sets no default), `--prominence`, `--troughs`, `--x-range`.
No new rule is added and nothing is fitted.

Written: `compare_<name>.png` and `compare_<name>.json`, `<name>` being
`<computed stem>_vs_<measured stem>` unless `--name` is given. The JSON holds
`agreement` (`Agreement.as_dict()`: rules, shift, scales, metrics at the
shift and at zero shift), the residual at both, the caption, and the
provenance of both files: the computed file's path, SHA-256, kind, units,
quantity and any broadening; the measured sidecar, file, SHA-256, source,
conditions and unit conversion; and the running code (`code_identity`).

`spec sample --measured SIDECAR` takes the same rule flags and writes
`compare_sample_<technique>_vs_<measured stem>.png` and `.json` beside
`sample_<technique>.png`. The rule flags without `--measured` are refused, and so is
`--measured` with `--scan` (compare a point's JSON with `spec compare`).

**Units.** The measured file is read in the computed spectrum's units,
by the exact conversions above (`read_measured(..., x_units=)`): an IR
spectrum measured in eV is compared in cm⁻¹ by hc/e. A conversion with no
exact rule is refused: a Raman shift in nm, ppm against cm⁻¹, or any conversion
without `y.per_x` in the sidecar. A measured spectrum of
another kind is refused too.

**An XPS dopant line on absolute binding energy.** `spec sample
--dopant-line X --reference-be E` keeps the sample's own axis as ΔE, the
shift from the reference compound. Its JSON, figure, visibility table and
scans are unchanged. `agreement` puts it on E + ΔE before any alignment
(`measured.absolute_axis`, recorded as `computed_axis`), so a measured
Mo 3d overlays directly, and zero shift means no alignment at all. Without
`--reference-be` the line stays on ΔE, and a comparison with `--align
none` is refused, because a shift is not a binding energy. A stated `shift` or
`reference_peak` (with `--computed-peak-window` on the ΔE axis) may still
align it, and the zero-shift metrics then show no overlap.

Tests: `tests/test_measured_overlay.py`.
