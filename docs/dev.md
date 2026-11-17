# Development / testing

Moved here from the README so the README itself stays a one-page overview.

```bash
pip install -e ".[all]"
pytest
```

`"[all]"` is the lightweight Python set the test suite needs (`phonons` +
`photoemission` + `magres` + `notebooks` + `tests` -- Phonopy, Galore, ASE,
`ipywidgets`, `nonrad`, `pytaser`, `pytest`/`pytest-cov`, ...), so the suite
runs rather than silently skipping a missing extra. It is not literally
everything: `mlip` (mace-torch, PyTorch) and `nep` (calorine) are left out
on purpose, and their tests skip without them; VASP, FEFF and GPAW are
external engines. Real-engine tests are opt-in (`DOPED_SPECTRA_RUN_GPAW_TEST=1`,
...), and `pytest`'s header says when an installed package is below a
declared floor (doped, pydefect), so such a run reads as an unsupported
environment rather than as package bugs.
Every dependency (core and optional) has an explicit version floor in
`pyproject.toml`, each with its own comment explaining why that specific
floor -- some (`pymatgen`, `doped`, `galore`) because an older version is
known not to have an API this package needs; others (`numpy`, `matplotlib`,
`scipy`, `pyyaml`, `pytest`) a reasonable, Python-3.10-compatible floor
without a specific verified requirement behind it. `pymatgen` and
`galore[vasp]` deliberately have **no upper bound**: pinning one is a
losing game against packages whose own eager/broken code (not this
package's) can break on the *next* release either way -- see
`doped_spectra/_outcar.py`'s and `photoemission.py`'s module
docstrings for two real examples, and how this package routes around each
instead of chasing a moving version target.

**Reproducing an exact, known-good environment** (e.g. matching CI on a
different machine, or a fresh HPC environment): `requirements-lock.txt`
pins every package (direct and transitive) that the full test suite
(`"[all]"`) was last verified against -- see that file's own header for
the exact commands to install from it or regenerate it. `pyproject.toml`'s
bounds stay flexible (this is a library, meant to install alongside other
packages' own requirements) -- the lock file is the complementary,
CI/dev-only tool for "does this environment actually match the one the
tests were last verified in", not a replacement for those bounds.

**For CI**: set `DOPED_SPEC_REQUIRE_ALL_EXTRAS=1` to make the whole test
session fail immediately (before a single test runs) if any optional
dependency isn't actually importable, rather than letting the affected
tests quietly skip -- see `tests/conftest.py`. The symptom this avoids: a
test run reporting "6 skipped" here and "32 skipped" there, from two
environments that silently drifted apart, with no record of *which*
modules either run actually exercised.

```bash
DOPED_SPEC_REQUIRE_ALL_EXTRAS=1 pytest
```

**GitHub Actions** (`.github/workflows/tests.yml`) runs the suite this way on
every pull request and every push to `main`, in two jobs on Python 3.12: one
installs `requirements-lock.txt` as above, the other installs `".[all]"`
under `constraints-floors.txt` (the declared floors of pymatgen, doped and
pydefect, with phonopy 4.1.0, galore 0.9.2, and the pymatgen-core and
pymatgen-analysis-defects that pymatgen 2025.10.7 still works with; that file
says why). The
floors job reinstalls pymatgen 2025.10.7 last, because pydefect 0.10.1
brings in pymatgen-core, which installs many of the same files at its own
2026 versions; `.github/pymatgen_files.py` then checks that pymatgen's own
copies are the ones on disk. Neither job runs VASP, FEFF or GPAW.

**Notebooks** (`examples/*.ipynb`) are executed in CI too --
`tests/test_notebooks.py` registers a throwaway Jupyter kernelspec and
runs each one end to end with `nbclient`, failing loudly on the first
cell that raises. Each notebook must run against `tests/data/` fixtures
only, with no VASP calls, so they can't silently drift from the library's
actual behaviour the way a plain markdown code sample can. See
`examples/README.md`.
