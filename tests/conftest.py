"""Root test-suite configuration.

``DOPED_SPEC_REQUIRE_ALL_EXTRAS`` -- for CI
--------------------------------------------
By default, a missing optional dependency (Phonopy, the ``phonons``
extra; Galore, the ``photoemission`` extra; ASE, the ``magres`` extra; ``nonrad``, a test-only
cross-check dependency -- see ``photoluminescence.py``'s module docstring
part 0; ``pytaser``, the same for ``tas.py``; ``ipywidgets`` -- the ``notebooks`` extra used by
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
from pymatgen.io.vasp.inputs import Incar


def _require_all_extras_requested() -> bool:
    return os.environ.get("DOPED_SPEC_REQUIRE_ALL_EXTRAS", "").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
    )


#: Declared floors (pyproject.toml) that some tests need and that an older
#: environment can violate. Below a floor the affected tests fail with the
#: package's own diagnostic; this header says so up front, so such a run is
#: read as an unsupported environment rather than as package bugs.
_DECLARED_FLOORS = {"doped": "3.2.1", "pydefect": "0.10.1"}


def _below_floor() -> list[str]:
    from importlib.metadata import PackageNotFoundError, version

    from packaging.version import Version

    lines = []
    for package, floor in _DECLARED_FLOORS.items():
        try:
            installed = version(package)
        except PackageNotFoundError:
            continue
        if Version(installed) < Version(floor):
            lines.append(f"{package} {installed} < declared {floor}")
    return lines


def pytest_report_header(config: pytest.Config) -> list[str]:
    below = _below_floor()
    if not below:
        return []
    return ["UNSUPPORTED ENVIRONMENT -- installed below doped-spectra's declared floors: " + "; ".join(below)
            + ". Tests that need these (PL configuration coordinates, eFNV fixtures) fail with that diagnosis."]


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

    if importlib.util.find_spec("pytaser") is None:
        missing.append(
            "pytaser (test-only reference implementation for tas.py, see its "
            "module docstring part 2)"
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
            + '\nInstall the test extras with:\n  pip install -e ".[all]"\n'
            "(or unset DOPED_SPEC_REQUIRE_ALL_EXTRAS to let the affected "
            "tests skip instead of failing the whole session).",
            returncode=1,
        )


@pytest.fixture(autouse=True, scope="session")
def _no_incar_is_written_with_brackets_or_commas():
    """Every INCAR a test writes through pymatgen is one VASP reads as meant.

    pymatgen writes a list-valued tag the way VASP reads it and anything
    else through ``str``, so a tuple or an array reaches the file as
    ``MAGMOM = (5.0, 5.0, 0.6)`` or ``LDAUL = [ 2 -1]``. ``inputs._merge``
    turns both into lists, and every builder goes through it; this is the
    check that no writer, present or future, goes round it.
    """
    write_file = Incar.write_file

    def checked(self, filename):
        for line in str(self).splitlines():
            tag, _, value = line.partition("=")
            if tag.strip() != "SYSTEM" and set("[](),") & set(value):
                raise AssertionError(
                    f"{filename} would hold {line.strip()!r}: a bracket or a comma in an INCAR value, which "
                    "VASP does not read as the numbers meant. Give pymatgen's Incar a list (inputs._merge does)."
                )
        write_file(self, filename)

    patch = pytest.MonkeyPatch()
    patch.setattr(Incar, "write_file", checked)
    yield
    patch.undo()


@pytest.fixture
def magnetic_json(tmp_path):
    """A doped JSON with one magnetic entry (ISPIN=2 + non-zero MAGMOM in
    the source INCAR) and one charged one -- the two refusals the CLI
    demonstrates."""
    pytest.importorskip("doped")
    from doped.core import Defect, DefectEntry
    from monty.serialization import dumpfn
    from pymatgen.analysis.defects.core import Vacancy
    from pymatgen.core import Lattice, Structure
    from pymatgen.core.entries import ComputedStructureEntry

    bulk = Structure(
        Lattice.cubic(8.0), ["Na"] * 3 + ["Fe"] * 3 + ["O"] * 2,
        [[i / 8, 0, 0] for i in range(8)],
    )
    defective = bulk.copy()
    defective.remove_sites([0])
    pmg_defect = Vacancy(structure=bulk, site=bulk[0])

    def _entry(name, charge, incar=None):
        entry = DefectEntry(
            defect=(
                Defect.from_pmg_defect(pmg_defect)
                if hasattr(Defect, "from_pmg_defect")
                else pmg_defect
            ),
            charge_state=charge,
            sc_entry=ComputedStructureEntry(defective, energy=-1.0),
            sc_defect_frac_coords=(0.0, 0.0, 0.0),
            name=name,
        )
        entry.defect_supercell = defective
        entry.bulk_supercell = bulk
        if incar:
            entry.calculation_metadata = {"run_metadata": {"defect_incar": incar}}
        return entry

    entries = {
        "Nb_Fe_0": _entry(
            "Nb_Fe_0", 0,
            {"ISPIN": 2, "MAGMOM": [0.0, 0.0, 4.0, 4.0, 4.0, 0.0, 0.0], "ENCUT": 520.0},
        ),
        "v_Na_-2": _entry("v_Na_-2", -2),
    }
    path = tmp_path / "magnetic.json"
    dumpfn(entries, str(path))
    return path
