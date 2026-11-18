# Measured spectra

`doped_spectra.measured` reads a measured spectrum with its units, its
source and a checksum, so that a comparison with a computed spectrum can
say exactly which data it used.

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
