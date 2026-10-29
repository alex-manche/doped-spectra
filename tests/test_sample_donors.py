"""Charged IR states with neutral Born-charge donors in a defects file, and
what a sample's concentrations and populations mean.

``born_from: {q: DIR}`` (new in this version) gives each charged state of
each defect its own donor; the analytical check is that a donor whose Born
charges are s times the cell's own scales that state's oscillator strength
by s^2 and no other state's."""

from __future__ import annotations

import json
import shutil
import warnings

import numpy as np
import pytest

pytest.importorskip("phonopy")

from _harmonic import with_charge_header  # noqa: E402
from test_ir import _fake_lepsilon_vasprun  # noqa: E402
from test_sample import THERMO, _bulk, _excess, _network_ir, _state  # noqa: E402

from doped_spectra import sample  # noqa: E402
from doped_spectra.defects_file import DefectsFileError, read_defects_file, restrict_populations  # noqa: E402
from doped_spectra.hessian import BulkFiller  # noqa: E402
from doped_spectra.ir import mode_cell  # noqa: E402


def _signs(structure):
    return np.array([(-1) ** int(round(sum(site.frac_coords * 4))) for site in structure])


def _donor(root, defect, scale, *, nelect=None, swap=False):
    """An IR-calculation root holding only born_charges/: the defect cell's
    POSCAR and a LEPSILON run whose Z* are ``scale`` times the cell's."""
    structure = mode_cell(defect)
    (root / "born_charges").mkdir(parents=True)
    poscar = (defect / "born_charges" / "POSCAR").read_text()
    if swap:
        lines = poscar.splitlines()
        lines[5] = lines[5].replace("Si", "Ge")
        poscar = "\n".join(lines) + "\n"
    (root / "born_charges" / "POSCAR").write_text(poscar)
    text = _fake_lepsilon_vasprun(scale * _signs(structure)[:, None, None] * np.eye(3), 7.0 * np.eye(3))
    if nelect is not None:
        text = with_charge_header(text, nelect, [(len(structure), "Si", 4.0)])
    (root / "born_charges" / "vasprun.xml").write_text(text)
    return root


@pytest.fixture
def ir_runs(tmp_path):
    bulk, defect = _network_ir(tmp_path)
    return bulk, defect


def _file(tmp_path, defects, **top):
    folder = tmp_path / "config"
    folder.mkdir(exist_ok=True)
    path = folder / "defects.yaml"
    path.write_text(json.dumps({**top, "defects": defects}))
    return read_defects_file(path, defect_keys=sample.SAMPLE_DEFECT_KEYS, top_level_keys=sample.SAMPLE_TOP_LEVEL_KEYS)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_each_charge_state_and_defect_gets_its_own_donor(ir_runs, tmp_path):
    bulk, defect = ir_runs
    n = len(mode_cell(defect))
    _donor(tmp_path / "donor_x1", defect, 2.0, nelect=4.0 * n)  # neutral count, checked
    _donor(tmp_path / "donor_x2", defect, 3.0)  # no NELECT: unknown, recorded
    _donor(tmp_path / "donor_y1", defect, 2.0)
    # Paths relative to the file, which sits in config/.
    file = _file(tmp_path, {
        "X": {"concentration": 1e17, "transition_levels": {0: 0.3, -1: 0.6},
              "dirs": {0: "../defect", -1: "../defect", -2: "../defect"},
              "born_from": {-1: "../donor_x1", -2: "../donor_x2"}},
        "Y": {"concentration": 1e17, "transition_levels": {0: 0.5}, "dirs": {0: "../defect", -1: "../defect"},
              "born_from": {"ir": {-1: "../donor_y1"}}},  # the technique-keyed form a report file uses
    }, dark_fermi_level=0.45)
    result = sample.sample_from_file("ir", bulk, file, options={"linewidth_cm1": 5.0, "fill": BulkFiller(bulk)})

    def born(label):
        return result.excess[label].metadata["born_charges"]

    assert born("X, q = 0")["from"] == str(tmp_path / "config" / "../defect")
    assert born("X, q = -1")["from"] == str((tmp_path / "donor_x1").resolve())
    assert born("X, q = -1")["born_from_charge"]["status"] == "neutral"
    assert born("X, q = -2")["born_from_charge"]["status"] == "unknown"
    assert born("X, q = -2")["born_response"].startswith("neutral-donor response")
    assert born("Y, q = -1")["from"] == str((tmp_path / "donor_y1").resolve())

    # Same modes, Z* scaled by s: the defect cell's cross-section goes as
    # s^2, the bulk subtraction does not, so (e3 - e2) / (e2 - e0) = 5/3.
    e0, e2, e3 = (result.excess[f"X, q = {q}"].intensities for q in ("0", "-1", "-2"))
    peak = np.argmax(np.abs(e2 - e0))
    assert (e3 - e2)[peak] / (e2 - e0)[peak] == pytest.approx(5.0 / 3.0, rel=1e-6)
    assert result.excess["Y, q = -1"].intensities == pytest.approx(e2, rel=1e-9)


def test_an_incompatible_or_charged_donor_is_refused(ir_runs, tmp_path):
    bulk, defect = ir_runs
    n = len(mode_cell(defect))
    for name, donor, message in (
        ("swap", _donor(tmp_path / "swap", defect, 2.0, swap=True), "same species sequence"),
        ("charged", _donor(tmp_path / "charged", defect, 2.0, nelect=4.0 * n + 1), "is itself charged"),
    ):
        with pytest.raises(ValueError, match=message):
            sample.ir_excess(defect, bulk, linewidth_cm1=5.0, fill=BulkFiller(bulk), born_from=donor)


def test_the_donor_schema_is_checked(ir_runs, tmp_path):
    _, defect = ir_runs
    base = {"concentration": 1e17, "dark_charge": -1, "dirs": {0: "../defect", -1: "../defect"}}
    for born_from, message in (
        ({"x": "../d"}, "has no 'ir' entry"),  # not a charge, not a technique
        ({0: "../d"}, "for q = 0"),
        ({-2: "../d"}, "no IR directory"),
    ):
        file = _file(tmp_path, {"X": {**base, "born_from": born_from}})
        with pytest.raises(DefectsFileError, match=message):
            sample.born_donors(file, "X", "ir", sample.technique_dirs(file, "X", "ir"))
    file = _file(tmp_path, {"X": {**base, "born_from": {-1: "../d"}}})
    with pytest.raises(DefectsFileError, match="does not apply to nmr"):
        sample.born_donors(file, "X", "nmr", {0: None, -1: None})
    file = _file(tmp_path, {"X": {**base, "born_from": {-1: "../d"}, "larger_dirs": {-1: "../d"}}})
    with pytest.raises(DefectsFileError, match="larger_dirs"):
        sample.born_donors(file, "X", "ir", {0: None, -1: None})
    with pytest.raises(DefectsFileError, match="unknown key"):
        _file(tmp_path, {"X": {**base, "born_frm": {-1: "../d"}}})


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_spec_sample_ir_with_donors_end_to_end(ir_runs, tmp_path, capsys):
    from doped_spectra import cli

    bulk, defect = ir_runs
    _donor(tmp_path / "donor", defect, 2.0)
    path = tmp_path / "defects.yaml"
    path.write_text(json.dumps({"defects": {"X": {"concentration": 1e17, "dark_charge": -1,
                                                  "dirs": {-1: "defect"}, "born_from": {-1: "donor"}}}}))
    out = tmp_path / "out"
    assert cli.main(["sample", "--technique", "ir", "--bulk", str(bulk), "--defects", str(path), "--linewidth", "5",
                     "--fill", "bulk", "--bulk-fc", str(bulk), "--output-dir", str(out)]) == 0
    part = json.loads((out / "contributions_ir" / "X_qm1.json").read_text())["metadata"]
    assert part["born_charges"]["from"] == str((tmp_path / "donor").resolve())


def test_a_charged_state_without_a_donor_says_so(ir_runs, tmp_path):
    bulk, defect = ir_runs
    file = _file(tmp_path, {"X": {"concentration": 1e17, "dark_charge": -1, "dirs": {-1: "../defect"}}})
    with pytest.warns(UserWarning, match="its own LEPSILON run"):
        sample.build_excesses("ir", bulk, file, options={"linewidth_cm1": 5.0, "fill": BulkFiller(bulk)})


# ---------------------------------------------------------------------------
# Concentrations and populations
# ---------------------------------------------------------------------------


def _doped(tmp_path, defect, **doped):
    path = tmp_path / "d.yaml"
    path.write_text(json.dumps({"doped": {"thermodynamics": str(THERMO), "chempot_limit": "CdTe-Te", **doped},
                                "defects": {"v_Cd": {"dirs": {0: "a", -1: "b", -2: "c"}, **defect}}}))
    return read_defects_file(path, defect_keys={"dirs"})


def test_an_override_of_a_solved_state_is_recorded_as_imposed_not_neutral(tmp_path):
    pytest.importorskip("doped")
    solved = _doped(tmp_path, {}, annealing_temperature=873).dark_state("v_Cd", temperature=300.0, keep={0, -1, -2})
    assert solved.population["neutrality"] == "solved by doped"
    assert solved.population["totals"] == "frozen in at the annealing temperature"
    assert solved.population["annealing_temperature_K"] == 873 and solved.population["measurement_temperature_K"] == 300

    file = _doped(tmp_path, {"concentration": 1e16}, annealing_temperature=873)
    with pytest.warns(UserWarning, match="NOT re-solved"):
        imposed = file.dark_state("v_Cd", temperature=300.0, keep={0, -1, -2})
    assert imposed.population["neutrality"].startswith("externally_imposed")
    assert imposed.population["concentration_source"] == "file: externally imposed"
    assert imposed.population["doped_concentration_cm-3"] == pytest.approx(solved.concentration_cm3)
    # The fractions are doped's, unchanged: nothing was re-solved.
    assert imposed.fractions() == pytest.approx(solved.fractions())
    fractions = np.array(list(imposed.fractions().values()))
    assert np.all(fractions >= 0) and fractions.sum() == pytest.approx(1.0)

    given = _doped(tmp_path, {"concentration": 1e16}).dark_state(
        "v_Cd", temperature=300.0, keep={0, -1, -2}, max_dropped=1.0, overrides={"dark_fermi_level": 0.5})
    assert given.population["neutrality"] == "not checked: the Fermi level was given"


def test_the_population_metadata_reaches_the_sample_spectrum():
    population = {"neutrality": "not checked: one charge state given", "concentration_units": "cm^-3"}
    from doped_spectra.defects_file import DarkState

    one = sample.sample_spectrum(_bulk(), {"A": {0: _excess(5.0)}},
                                 {"A": DarkState("A", 1e17, 0, "dark_charge", population=population)})
    record = one.checks["defects"]["A"]
    assert record["population"] == population and record["reference_cell_volume_A3"] == 1000.0
    assert one.checks["concentration_units"] == "cm^-3" and "not a restriction" in one.checks["overlap_note"]


def test_mixture_invariants_at_the_mathematical_layer():
    excess = {"A": {0: _excess(5.0)}, "B": {0: _excess(7.0, height=1e-15)}}
    # A zero contribution leaves the host unchanged (the file layer still
    # requires positive concentrations; the sum itself does not care).
    zero = sample.sample_spectrum(_bulk(), {"A": excess["A"]}, {"A": _state("A", 0.0, {0: 1.0})})
    assert np.array_equal(zero.sample.intensities, _bulk().intensities)
    # Each species keeps its own scale: no per-species normalisation.
    both = sample.sample_spectrum(_bulk(), excess, {"A": _state("A", 1e17, {0: 1.0}), "B": _state("B", 1e17, {0: 1.0})})
    a, b = (both.contributions[f"{n}, q = 0"].intensities.max() for n in "AB")
    assert b / a == pytest.approx(10.0, rel=1e-9)
    # Doubling one concentration doubles its excess, not the host.
    double = sample.sample_spectrum(_bulk(), excess, {"A": _state("A", 2e17, {0: 1.0}), "B": _state("B", 1e17, {0: 1.0})})
    scale = float(both.contributions["A, q = 0"].intensities.max())
    assert (double.sample.intensities - both.sample.intensities) == pytest.approx(
        both.contributions["A, q = 0"].intensities, abs=1e-9 * scale)
    # A component off the shared grid is refused.
    off = _excess(5.0)
    off = off.__class__(positions=off.positions + 0.01, intensities=off.intensities, kind=off.kind, units=off.units,
                        is_stick=False, metadata=off.metadata)
    with pytest.raises(ValueError, match="not on the bulk's grid"):
        sample.sample_spectrum(_bulk(), {"A": {0: off}}, {"A": _state("A", 1e17, {0: 1.0})})


def test_the_dropped_tolerance_applies_to_the_total_not_each_state():
    populations = {0: 0.9988, -1: 0.0006, -2: 0.0006}
    with pytest.raises(ValueError, match="more than max_dropped"):
        restrict_populations(populations, {0}, 1e-3, "X")  # each below 1e-3, together above
    kept, dropped = restrict_populations(populations, {0, -1}, 1e-3, "X")
    assert kept[0] + kept[-1] == pytest.approx(1.0) and list(dropped) == ["-2"]


def test_quiet_without_donors_for_a_neutral_file(ir_runs, tmp_path):
    """A file with no born_from reads exactly as before, and a neutral
    state needs no donor."""
    bulk, defect = ir_runs
    file = _file(tmp_path, {"X": {"concentration": 1e17, "dark_charge": 0, "dirs": {0: "../defect"}}})
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*own LEPSILON run.*")
        warnings.filterwarnings("ignore", category=UserWarning, message="^(?!.*own LEPSILON run).*")
        sample.build_excesses("ir", bulk, file, options={"linewidth_cm1": 5.0, "fill": BulkFiller(bulk)})
    shutil.rmtree(tmp_path / "config")
