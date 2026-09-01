# Development / testing

Moved here from the README so the README itself stays a one-page overview.

```bash
pip install -e ".[all]"
pytest
```

`"[all]"` is the canonical "everything" extra (`phonons` + `photoemission`
+ `notebooks` + `tests` -- Phonopy, Galore, `ipywidgets`, `nonrad`,
`pytest`/`pytest-cov`, ...), so the full test suite actually runs, not a
partial subset that silently skips whatever extra happens to be missing.
Every dependency (core and optional) has an explicit version floor in
`pyproject.toml`, each with its own comment explaining why that specific
floor -- some (`pymatgen`, `doped`, `galore`) because an older version is
known not to have an API this package needs; others (`numpy`, `matplotlib`,
`scipy`, `pyyaml`, `pytest`) a reasonable, Python-3.10-compatible floor
without a specific verified requirement behind it. `pymatgen` and
`galore[vasp]` deliberately have **no upper bound**: pinning one is a
losing game against packages whose own eager/broken code (not this
package's) can break on the *next* release either way -- see
`doped_spectroscopy/_outcar.py`'s and `photoemission.py`'s module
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

**Notebooks** (`examples/*.ipynb`) are executed in CI too --
`tests/test_notebooks.py` registers a throwaway Jupyter kernelspec and
runs each one end to end with `nbclient`, failing loudly on the first
cell that raises. Each notebook must run against `tests/data/` fixtures
only, with no VASP calls, so they can't silently drift from the library's
actual behaviour the way a plain markdown code sample can. See
`examples/README.md`.
