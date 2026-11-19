# Examples

Interactive notebooks. Every notebook directly under this directory runs
end to end against `tests/data/` fixtures only — no VASP calculation, no
network, no data outside this repository (enforced in CI, see
`tests/test_notebooks.py`) — so open any of them and "Run All" just
works.

**Opening these**: `pip install -e ".[notebooks]"` (or `".[all]"`) gets
the interactivity (`ipywidgets`) every notebook's sliders/dropdowns need,
with a graceful static-plot fallback if it's missing — but it does not
include a way to actually *open* a `.ipynb` file. If you don't already
have one, `pip install jupyterlab` (deliberately not bundled into either
extra above — see `pyproject.toml`'s own comment on `notebooks`); VS
Code's built-in notebook support or an existing Jupyter install work just
as well.

- **[`00_quickstart.ipynb`](00_quickstart.ipynb)** — the minimal path
  (`setup` -> `parse` -> `plot`), start here. Ends with a preview of what
  the other three below produce.
- **[`01_explore_spectrum.ipynb`](01_explore_spectrum.ipynb)** —
  interactive sliders for broadening (fwhm), energy window, and
  photoemission weighting regime (UPS/XPS/HAXPES), redrawing live; a
  side-by-side normalised UPS/XPS/HAXPES comparison; a stick-vs-broadened
  toggle on a real IR spectrum.
- **[`02_mode_character.ipynb`](02_mode_character.ipynb)** — interactively
  pick a pair of atoms and a view (weight/stretch/bend) and see which
  phonon modes are dominated by their relative motion, sorted table +
  figure + a 2D arrow plot of the top mode's own atomic displacement.
- **[`03_automated_report.ipynb`](03_automated_report.ipynb)** — run
  `report.analyse_defect`, browse the detected windows with a selector
  (figure + dominant-lines table, updating live), and see `--threshold`'s
  actual effect on how many windows get flagged.
- **[`04_your_material.ipynb`](04_your_material.ipynb)** — copy this one
  into your own project: a config cell (structure path, defect
  coordinates, species, calculation directory) with an aggregated,
  actionable validation cell right after it, pre-filled with a small
  example so it runs before you touch anything.

- **[`05_photoluminescence.ipynb`](05_photoluminescence.ipynb)** — a
  defect's luminescence band from four energies and its phonons, on a
  spring model with exact answers (no fixture, no VASP): the four-point 1D
  model, Huang-Rhys factors from displacements and from forces, the band
  at several temperatures, and the same defect embedded in a 511-atom
  cell. Ends with the `spec pl` commands for real calculations.

## Scripts

- **[`feff_bluebear_submit.sh`](feff_bluebear_submit.sh)** — runs FEFF10
  (Apptainer container) once per `site-*/` directory written by
  `spec xanes setup`/`spec exafs setup` (or `spec xas setup --backend
  feff`), then tells you the `parse` command to read the results back.
  Exits 1, naming them, if any site is left without `xmu.dat`, so a failed
  site fails the job. Asks Slurm for 4 GB a core: a Na K EXAFS site of a
  208-atom cell was killed by the kernel with 1 GB, and used 1.4 GB when
  it ran. Guards against being pointed at a VASP
  (`ICORELEVEL=2`) directory by mistake. See
  [`../docs/backends.md`](../docs/backends.md) for what the FEFF backend
  does and why it exists alongside the VASP one.

- **[`readme_gallery.py`](readme_gallery.py)** — regenerates
  [`../assets/spectra/`](../assets/spectra), the **spectrum** gallery at
  the top of the project README (IR/Raman on v$_{Cd}^0$, valence-band
  photoemission of Na$_4$Fe$_3$(PO$_4$)$_2$(P$_2$O$_7$), and XANES/EXAFS
  once a FEFF output directory is passed in). Real calculation output
  only: a figure whose source data is absent is skipped with a message,
  never synthesised — see
  [`../assets/spectra/README.md`](../assets/spectra/README.md) for each
  figure's provenance and which data this repository does not ship.

- **[`style_gallery.py`](style_gallery.py)** — regenerates
  [`style_figures/`](style_figures): the palette card, a single spectrum,
  experimental-vs-calculated, transition sticks, an offset stack with
  direct labels, a before/after style comparison, and the three presets.
  All from real data already in this repository. See
  [`../docs/plotting.md`](../docs/plotting.md).

## `CdTe/`

[`CdTe/walkthrough.ipynb`](CdTe/walkthrough.ipynb) is the deeper,
narrative reference: the full real v$_{Cd}^0$ defect results (a real,
completed VASP calculation not shipped in this repository, code shown but
not re-executed for that reason), their limits, and exact reproducibility
details. The five notebooks above are the quicker, fixture-only tour;
this one is where the real numbers and the full story live. See also
[`../docs/tutorial.md`](../docs/tutorial.md) for the same walkthrough as
prose with CLI commands.
