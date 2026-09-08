"""Root test-suite configuration.

``DOPED_SPEC_REQUIRE_ALL_EXTRAS`` -- for CI
--------------------------------------------
By default, a missing optional dependency (Phonopy, the ``phonons``
extra; Galore, the ``photoemission`` extra; ASE, the ``magres`` extra; ``nonrad``, a test-only
cross-check dependency -- see ``photoluminescence.py``'s module docstring
part 0; ``ipywidgets`` -- the ``notebooks`` extra used by
``examples/*.ipynb`` -- and ``nbformat``/``nbclient``/``ipykernel``,
test-only dependencies that execute those notebooks, see
``tests/test_notebooks.py``) makes just the tests that need it skip
(``pytest.importorskip``/``pytest.mark.skipif``, scattered across the
affected test files), so the suite is still useful in a partial
environment (e.g. a laptop with no ``phonons``/``photoemission`` extras
installed). The real cost of that: a CI run can report "6 skipped" one day
and "32 skipped" another, from two environments that silently drifted
apart, with no single place recording *which* modules that run actually
exercised -- so a whole technique can go unvalidated for a long time
without anyone noticing, since a growing skip count doesn't fail anything
by itself.

Set ``DOPED_SPEC_REQUIRE_ALL_EXTRAS=1`` (any value other than empty/``0``/
``false``/``no``, case-insensitive) to turn that silent gap into a loud,
immediate failure instead: the whole session aborts before a single test
is collected if any optional dependency isn't actually importable, naming
exactly which one(s) and how to install them -- rather than converting
each of the (many, individually-defined) existing skip conditions into a
failure one by one, which would be as fragile to keep in sync as the skip
conditions themselves. Intended for CI, where "the full test matrix ran"
should be a fact you can trust, not an assumption.
"""

from __future__ import annotations

import importlib.util
import os

import pytest


def _require_all_extras_requested() -> bool:
    return os.environ.get("DOPED_SPEC_REQUIRE_ALL_EXTRAS", "").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
    )


def pytest_configure(config: pytest.Config) -> None:
    if not _require_all_extras_requested():
        return

    missing: list[str] = []

    if importlib.util.find_spec("phonopy") is None:
        missing.append("phonopy (the 'phonons' extra)")

    # Deliberately a real `import galore`, not find_spec -- galore can be
    # present on disk but fail to actually import (e.g. its own
    # pkg_resources bug, see photoemission.py's _require_galore); a find_
    # spec-only check would miss exactly that case, the same gap that
    # motivated photoemission_available()'s own fix.
    try:
        import galore  # noqa: F401
    except ImportError as exc:
        missing.append(f"galore (the 'photoemission' extra) -- {exc}")

    if importlib.util.find_spec("nonrad") is None:
        missing.append(
            "nonrad (test-only cross-check dependency for "
            "photoluminescence.py, see its module docstring part 0)"
        )

    if importlib.util.find_spec("ase.io.magres") is None:
        missing.append(
            "ase (the 'magres' extra, reads VASP 6.6.0's NMRCAR.magres -- "
            "see _magres.py)"
        )

    if importlib.util.find_spec("ipywidgets") is None:
        missing.append("ipywidgets (the 'notebooks' extra, examples/*.ipynb)")

    for module_name in ("nbformat", "nbclient", "ipykernel"):
        if importlib.util.find_spec(module_name) is None:
            missing.append(f"{module_name} (test-only, executes examples/*.ipynb -- see tests/test_notebooks.py)")

    if missing:
        pytest.exit(
            "DOPED_SPEC_REQUIRE_ALL_EXTRAS was set but the following "
            "optional dependencies are not importable:\n  - "
            + "\n  - ".join(missing)
            + '\nInstall everything with:\n  pip install -e ".[all]"\n'
            "(or unset DOPED_SPEC_REQUIRE_ALL_EXTRAS to let the affected "
            "tests skip instead of failing the whole session).",
            returncode=1,
        )
