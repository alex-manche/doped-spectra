# Examples

Interactive notebooks. Every notebook directly under this directory runs
end to end against `tests/data/` fixtures only — no VASP calculation, no
network, no data outside this repository (enforced in CI, see
`tests/test_notebooks.py`) — so open any of them and "Run All" just
works.

- **[`00_quickstart.ipynb`](00_quickstart.ipynb)** — the minimal path
  (`setup` -> `parse` -> `plot`), start here.
- **[`01_explore_spectrum.ipynb`](01_explore_spectrum.ipynb)** —
  interactive sliders for broadening (fwhm), energy window, and
  photoemission weighting regime (UPS/XPS/HAXPES), redrawing live.
- **[`02_mode_character.ipynb`](02_mode_character.ipynb)** — interactively
  pick a pair of atoms and see which phonon modes are dominated by their
  relative motion, sorted table + figure.
- **[`03_automated_report.ipynb`](03_automated_report.ipynb)** — run
  `report.analyse_defect` and browse the windows it found, figures shown
  inline.

Notebooks 01/02's sliders need the optional `notebooks` extra
(`pip install -e ".[notebooks]"`, or just `".[all]"`) — without it, each
one falls back to a single static plot with sensible default parameters
rather than failing.

## `CdTe/`

[`CdTe/walkthrough.ipynb`](CdTe/walkthrough.ipynb) is the deeper,
narrative reference: the full real v$_{Cd}^0$ defect results (a real,
completed VASP calculation not shipped in this repository, code shown but
not re-executed for that reason), their limits, and exact reproducibility
details. The four notebooks above are the quicker, fixture-only tour;
this one is where the real numbers and the full story live. See also
[`../docs/tutorial.md`](../docs/tutorial.md) for the same walkthrough as
prose with CLI commands.
