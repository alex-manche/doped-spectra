"""Executes every top-level ``examples/*.ipynb`` end to end (not just its
syntax) so they cannot silently drift from the library's actual behaviour
the way a plain markdown code sample can -- see ``docs/dev.md``.

Deliberately not ``pytest --nbval`` (nbval's default mode diffs *outputs*
cell-by-cell, which is brittle here: matplotlib figure PNGs and floating
-point reprs would need exact byte/text matches across machines/library
versions) -- this only asserts each notebook runs without raising, via
``nbclient`` directly, mirroring what ``nbval --nbval-lax`` itself does
under the hood.

Every notebook under ``examples/`` (not ``examples/CdTe/walkthrough.ipynb``,
see below) must execute against ``tests/data/`` fixtures only -- no VASP,
no network, no data outside this repository -- so this test doubles as
that constraint's enforcement.
"""

from __future__ import annotations

from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
pytest.importorskip("nbclient")
pytest.importorskip("ipykernel")

from nbclient import NotebookClient  # noqa: E402

_EXAMPLES_DIR = Path(__file__).parent.parent / "examples"
_KERNEL_NAME = "doped-spectroscopy-nbtest"

# examples/CdTe/walkthrough.ipynb is deliberately excluded: per its own
# Section 3 ("Why the rest of this section shows code without executing
# it"), most of its code lives in *markdown* fenced blocks precisely
# because it depends on a real, ~378-calculation v_Cd(0) VASP run not
# shipped in this repository -- there is nothing for nbclient to execute
# there beyond the few cells it already runs for real (bulk validation,
# the shipped Raman .npz data), and those are exercised more directly by
# the rest of this test suite (test_ir.py, test_raman.py, ...).
_NOTEBOOKS = sorted(_EXAMPLES_DIR.glob("*.ipynb"))


@pytest.fixture(scope="session")
def _nbtest_kernel():
    """Registers a throwaway Jupyter kernelspec pointing at *this*
    interpreter (so it sees whatever's on ``sys.path``/installed in this
    environment), rather than assuming one named ``python3`` is already
    registered -- CI/dev machines running this suite for the first time
    generally don't have one. ``user=True`` (writes under
    ``~/.local/share/jupyter/kernels/``) needs no elevated permissions and
    mirrors what ``python -m ipykernel install --user`` does by hand.
    """
    from ipykernel.kernelspec import install

    install(user=True, kernel_name=_KERNEL_NAME, display_name=_KERNEL_NAME)
    return _KERNEL_NAME


def _execute(notebook_path: Path, kernel_name: str) -> None:
    nb = nbformat.read(notebook_path, as_version=4)
    client = NotebookClient(
        nb,
        kernel_name=kernel_name,
        timeout=300,
        resources={"metadata": {"path": str(notebook_path.parent)}},
    )
    # Raises nbclient.exceptions.CellExecutionError (with the real
    # traceback) on the first cell that errors -- exactly the "diverged
    # from the code" signal this test exists to catch, so no extra
    # assertions are needed beyond letting that propagate.
    client.execute()


@pytest.mark.parametrize("notebook_path", _NOTEBOOKS, ids=[p.name for p in _NOTEBOOKS])
def test_example_notebook_runs_end_to_end(notebook_path, _nbtest_kernel):
    _execute(notebook_path, _nbtest_kernel)


def test_at_least_one_notebook_was_found():
    # A glob that silently matched nothing (e.g. examples/ moved, or every
    # notebook accidentally renamed off *.ipynb) would otherwise make this
    # whole file report "0 passed" -- indistinguishable from "everything
    # skipped for a good reason" in a CI summary.
    assert _NOTEBOOKS, f"no notebooks found under {_EXAMPLES_DIR}"
