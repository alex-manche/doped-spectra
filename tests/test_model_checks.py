"""The checks the two force-model routes share (doped_spectra/_model_checks.py):
charge provenance read from every displacement run, one charge policy for
the hybrid (--fill mlip) and whole-cell (--backend nep) routes, raw
numerical diagnostics kept before any correction, and validation status
that tells "not run" from "other weights" from "identity unverifiable"."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("phonopy")

import _harmonic  # noqa: E402
from _harmonic import HarmonicCalculator, NonConservativeCalculator, with_charge_header  # noqa: E402
from test_hessian import _cubic, _rows, _springs  # noqa: E402

from doped_spectra import _model_checks as checks  # noqa: E402
from doped_spectra import ir  # noqa: E402
from doped_spectra.backends._providers import AseForceProvider  # noqa: E402
from doped_spectra.hessian import MLIPFiller  # noqa: E402

DATA = Path(__file__).parent / "data"
REAL_RUN = DATA / "CdTe_bulk_IR" / "phonon_displacements" / "disp-001" / "vasprun.xml"


# ---------------------------------------------------------------------------
# Charge provenance of DFT runs
# ---------------------------------------------------------------------------


def test_the_reader_tells_neutral_charged_unknown_and_unreadable_apart(tmp_path):
    neutral = checks.run_charge_info(REAL_RUN)
    assert neutral["status"] == "neutral" and neutral["charge"] == 0 and "vasprun" in neutral["source"]
    charged = checks.run_charge_info(DATA / "CdTe_vCd-2_charged_pair" / "defect" / "OUTCAR")
    assert charged["status"] == "charged" and charged["charge"] == -2

    trimmed = tmp_path / "trimmed.xml"
    trimmed.write_text(_harmonic.fake_forces_vasprun(np.zeros((2, 3)), np.zeros((2, 3))))
    absent = checks.run_charge_info(trimmed)
    assert absent["status"] == "unknown" and absent["charge"] is None  # never read as neutral

    bad = tmp_path / "bad.xml"
    bad.write_text(with_charge_header(trimmed.read_text(), "abc", [(1, "Cd", 12.0), (1, "Te", 6.0)]))
    assert checks.run_charge_info(bad)["status"] == "unreadable"
    fractional = tmp_path / "fractional.xml"
    fractional.write_text(with_charge_header(trimmed.read_text(), 18.4, [(1, "Cd", 12.0), (1, "Te", 6.0)]))
    assert checks.run_charge_info(fractional)["status"] == "unreadable"
    broken = tmp_path / "broken.xml"
    broken.write_text("<modeling><parameters><i name='NELECT'>18</i>")
    assert checks.run_charge_info(broken)["status"] == "unreadable"
    assert checks.run_charge_info(tmp_path / "missing.xml")["status"] == "unknown"


def test_every_run_is_checked_and_conflicting_runs_are_refused(tmp_path):
    def run(name, nelect):
        path = tmp_path / name
        path.write_text(with_charge_header(_harmonic.fake_forces_vasprun(np.zeros((2, 3)), np.zeros((2, 3))),
                                           nelect, [(1, "Cd", 12.0), (1, "Te", 6.0)]))
        return path

    trimmed = tmp_path / "t.xml"
    trimmed.write_text(_harmonic.fake_forces_vasprun(np.zeros((2, 3)), np.zeros((2, 3))))
    mixed = checks.runs_charge_info([run("a", 18), trimmed, run("b", 18)])
    assert mixed["status"] == "neutral" and mixed["runs_without_charge"] == 1 and "1 of 3" in mixed["detail"]
    # The first run is neutral; the third is not -- the state of one run is
    # not the state of all.
    conflict = checks.runs_charge_info([run("c", 18), run("d", 18), run("e", 19)])
    assert conflict["status"] == "conflicting" and conflict["charges"] == [-1, 0]
    with pytest.raises(ValueError, match="different charge states"):
        checks.require_consistent(conflict)


def test_nupdown_is_read_with_its_spin_channels_and_one_force_set_holds_one_magnetic_state(tmp_path):
    """A donor or a model is valid for one charge and magnetic state, and
    nothing read NUPDOWN. It is read beside NELECT. A fixed NUPDOWN of the
    other parity from NELECT gives half-integer spin channels: the first
    NFPP donors ran NELECT + 1 at the charged state's NUPDOWN. Runs of one
    force set at different NUPDOWN are refused, as different charges are."""
    def run(name, nelect, **spin):
        path = tmp_path / name
        path.write_text(with_charge_header(_harmonic.fake_forces_vasprun(np.zeros((2, 3)), np.zeros((2, 3))),
                                           nelect, [(1, "Cd", 12.0), (1, "Te", 6.0)], **spin))
        return path

    charged = checks.run_charge_info(run("q", 17, ispin=2, nupdown=1))
    assert (charged["charge"], charged["nelect"], charged["nupdown"], charged["spin_channels"]) == (1, 17, 1, [9, 8])
    donor = checks.run_charge_info(run("d", 18, ispin=2, nupdown=1))
    assert donor["status"] == "neutral" and donor["spin_channels"] == [9.5, 8.5]
    free = checks.run_charge_info(run("f", 18, ispin=2, nupdown=-1))
    assert free["nupdown"] == -1 and free["spin_channels"] is None
    assert checks.run_charge_info(run("n", 18))["nupdown"] is None  # not in the header: unknown, not free

    same = checks.runs_charge_info([run("a", 17, ispin=2, nupdown=1), run("b", 17, ispin=2, nupdown=1)])
    assert same["status"] == "charged" and same["nupdown"] == [1] and same["spin_channels"] == [[9, 8]]
    mixed = checks.runs_charge_info([run("c", 17, ispin=2, nupdown=1), run("e", 17, ispin=2, nupdown=3)])
    assert mixed["status"] == "conflicting" and mixed["nupdown"] == [1, 3]
    with pytest.raises(ValueError, match=r"different NUPDOWN \[1, 3\].*same NELECT and NUPDOWN"):
        checks.require_consistent(mixed)

    # An OUTCAR's header gives the same: one hydrogen electron, NUPDOWN 1.
    outcar = tmp_path / "OUTCAR"
    outcar.write_text((Path(__file__).parent / "data" / "H_one_atom_LHYPERFINE_OUTCAR").read_text())
    h = checks.run_charge_info(outcar)
    assert (h["ispin"], h["nelect"], h["nupdown"], h["spin_channels"]) == (2, 1, 1, [1, 0])


def test_a_partial_hessian_with_one_run_at_another_charge_state_is_refused(tmp_path):
    from _harmonic import write_harmonic_displacements

    structure = _cubic(3)
    fc = _springs(structure)
    out = tmp_path / "ir"
    write_harmonic_displacements(structure, fc, out, 3.1, structure[0].frac_coords)
    counts = [(len(structure), structure[0].specie.symbol, 1.0)]
    runs = sorted(out.glob("phonon_displacements/disp-*/vasprun.xml"))
    for path in runs:
        path.write_text(with_charge_header(path.read_text(), len(structure), counts))
    rows = ir._partial_hessian_rows(out)
    assert rows.charge == 0 and rows.charge_info["runs_with_charge"] == len(runs)

    runs[-1].write_text(runs[-1].read_text().replace(f"> {len(structure)} <", f"> {len(structure) + 1} <"))
    with pytest.raises(ValueError, match="different charge states"):
        ir.gamma_modes(out)


# ---------------------------------------------------------------------------
# One charge policy, both routes
# ---------------------------------------------------------------------------


def test_the_capability_describes_the_provider_rather_than_assuming_it_charge_blind():
    class Spring(HarmonicCalculator):
        charge_capability = "charge_independent"

    structure = _cubic(2)
    fc = _springs(structure)
    assert checks.model_charge_capability({}, Spring(structure, fc))["kind"] == "charge_independent"
    trained = checks.model_charge_capability({"training": {"charge_state": -1}})
    assert trained["kind"] == "fixed_state" and trained["training_charge"] == -1
    qnep = checks.model_charge_capability({"charge_mode": 1})
    assert qnep["kind"] == "unknown" and "not conditioning" in qnep["notes"][0]
    claimed = checks.model_charge_capability({"charge_conditioned": True})
    assert claimed["kind"] == "unknown" and "no adapter" in claimed["notes"][0]


@pytest.mark.parametrize("route", ["hybrid", "whole_cell"])
def test_both_model_routes_refuse_a_known_mismatch_and_record_what_they_could_not_check(tmp_path, route):
    from _harmonic import write_harmonic_displacements

    structure = _cubic(3)
    fc = _springs(structure)
    out = tmp_path / "ir"
    write_harmonic_displacements(structure, fc, out, 3.1, structure[0].frac_coords)
    for path in out.glob("phonon_displacements/disp-*/vasprun.xml"):
        path.write_text(with_charge_header(path.read_text(), len(structure), [(len(structure), "Cd", 1.0)]))

    def modes(model):
        calculator = HarmonicCalculator(structure, fc)
        if route == "hybrid":
            return ir.gamma_modes(out, fill=MLIPFiller(calculator, model=model))[2]["hybrid_hessian"]["mlip"]
        provider = AseForceProvider(calculator)
        provider.record = model
        return ir.gamma_modes(out, backend="nep", provider=provider)[2]["nep"]

    with pytest.raises(ValueError, match=r"trained on charge state -2, and this cell is \+0"):
        modes({"name": "m", "training": {"charge_state": -2}})
    assert modes({"name": "m", "training": {"charge_state": 0}})["charge_check"]["status"] == "compatible"
    with pytest.warns(UserWarning, match="NOT checked"):
        unknown = modes({"name": "m"})
    assert unknown["charge_check"]["checked"] is False
    assert unknown["charge_check"]["status"] == "unchecked: model training charge unknown"


def test_unknown_calculation_charge_is_not_a_pass_for_a_fixed_state_model():
    structure = _cubic(3)
    fc = _springs(structure)
    rows = _rows(structure, fc, structure[0].frac_coords, 3.1)  # trimmed runs: no NELECT
    with pytest.warns(UserWarning, match="NOT checked"):
        _, record, _ = MLIPFiller(HarmonicCalculator(structure, fc),
                                  model={"training": {"charge_state": 0}}).force_constants(rows)
    assert record["charge_check"]["status"].startswith("unchecked: calculation charge")
    # Rows made by hand with a known charge still use it.
    known = dataclasses.replace(rows, charge=0, charge_info=None)
    _, record, _ = MLIPFiller(HarmonicCalculator(structure, fc),
                              model={"training": {"charge_state": 0}}).force_constants(known)
    assert record["charge_check"]["status"] == "compatible"


# ---------------------------------------------------------------------------
# Raw diagnostics before corrections (whole-cell route)
# ---------------------------------------------------------------------------


def test_the_whole_cell_route_refuses_a_non_reciprocal_model_and_keeps_raw_numbers():
    from doped_spectra.backends.nep import whole_cell_force_constants

    structure = _cubic(2)
    fc = _springs(structure)
    curl = fc.copy()
    for i in range(len(structure)):
        curl[i, i] += np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0]])
    provider = AseForceProvider(NonConservativeCalculator(structure, fc, curl))
    with pytest.raises(ValueError, match="not reciprocal"):
        whole_cell_force_constants(provider, structure)
    corrected, record = whole_cell_force_constants(provider, structure, check=False)
    assert record["reciprocity_check"]["status"].startswith("failed, used anyway")
    assert "necessary, not sufficient" in record["reciprocity_check"]["proves"]
    # The raw asymmetry survives the symmetrisation that removed it.
    assert record["raw"]["largest_asymmetry_ev_per_ang2"] == pytest.approx(2.0)
    assert np.abs(corrected - corrected.transpose(1, 0, 3, 2)).max() < 1e-12
    assert record["corrections"][0].startswith("symmetrised")


def test_the_raw_sum_rule_and_residual_forces_are_measured_before_correction():
    from doped_spectra.backends.nep import whole_cell_force_constants

    structure = _cubic(2)
    fc = _springs(structure)
    broken = fc.copy()
    broken[0, 0] += 0.5 * np.eye(3)  # self-term off: a sum-rule violation, still symmetric
    moved = structure.copy()
    moved.translate_sites([0], [0.03, 0.0, 0.0], frac_coords=False)
    provider = AseForceProvider(HarmonicCalculator(moved, broken))
    with pytest.warns(UserWarning, match="not its minimum"):
        restored, record = whole_cell_force_constants(provider, structure)
    assert record["raw"]["acoustic_sum_rule_residual_ev_per_ang2"] == pytest.approx(0.5 * np.sqrt(3), rel=1e-6)
    assert np.linalg.norm(restored.sum(axis=1), axis=(1, 2)).max() < 1e-9
    assert record["residual_force_max_ev_per_ang"] > 0.05
    assert record["n_force_calls"] == 6 * len(structure) and record["n_force_calls_total"] == 6 * len(structure) + 1


# ---------------------------------------------------------------------------
# Validation status
# ---------------------------------------------------------------------------


def test_validation_status_tells_each_case_apart():
    digest = "a" * 64
    model = {"name": "m", "weights_sha256": digest}
    passing = {"validated": True, "model": model,
               "scope": {"charge": {"charge": 0}, "species": ["Cd", "Te"], "task": "partial Hessian"}}

    def status(validation, model=model, **kw):
        return checks.validation_status(validation, model, **kw)["validation_status"]

    assert status(None) == "not_run"
    assert status(passing, charge={"charge": 0}, species=["Cd", "Te"]) == "passed"
    assert status({**passing, "validated": False}) == "failed"
    assert status(passing, model={"name": "m", "weights_sha256": "b" * 64}) == "different_weights"
    assert status({**passing, "model": {"name": "m"}}, model={"name": "m"}) == "identity_unverifiable"
    assert status(passing, charge={"charge": -1}) == "out_of_scope"
    assert status(passing, species=["Cd", "Te", "Zn"]) == "out_of_scope"
    old = checks.validation_status({"validated": True, "model": model}, model)
    assert old["validated"] is True and "predates scope" in old["scope_note"]


def test_a_validation_at_one_nupdown_does_not_cover_another():
    """NUPDOWN names the magnetic state as NELECT names the charge: a model
    validated on NFPP's 90-electron moment says nothing about the 91 one."""
    model = {"name": "m", "weights_sha256": "a" * 64}
    passing = {"validated": True, "model": model,
               "scope": {"charge": {"charge": 0, "nupdown": [90]}, "species": ["Fe", "O"]}}

    same = checks.validation_status(passing, model, charge={"charge": 0, "nupdown": [90]})
    assert same["validation_status"] == "passed" and "scope_note" not in same

    other = checks.validation_status(passing, model, charge={"charge": 0, "nupdown": [91]})
    assert other["validated"] is False and other["validation_status"] == "out_of_scope"
    assert "validated at NUPDOWN = 90, used at NUPDOWN = 91" in other["validation"]["note"]

    # A moment VASP was left to find (-1) cannot be compared with a fixed
    # one: said, not called out of scope and not called the same.
    free = checks.validation_status(passing, model, charge={"charge": 0, "nupdown": [-1]})
    assert free["validation_status"] == "passed"
    assert "NUPDOWN" in free["scope_note"] and "not compared" in free["scope_note"]

    # Runs that record no NUPDOWN leave the check as it was.
    unrecorded = checks.validation_status(passing, model, charge={"charge": 0, "nupdown": []})
    assert unrecorded["validation_status"] == "passed" and "scope_note" not in unrecorded


def test_the_whole_cell_route_takes_a_validation_record_and_states_its_identity(tmp_path):
    from _harmonic import write_harmonic_displacements

    from doped_spectra.backends.mlip import validate_model

    structure = _cubic(3)
    fc = _springs(structure)
    out = tmp_path / "ir"
    write_harmonic_displacements(structure, fc, out, 3.1, structure[0].frac_coords)
    calculator = HarmonicCalculator(structure, fc)
    calculator.charge_capability = "charge_independent"
    model = {"name": "spring", "weights_sha256": "c" * 64}
    record = validate_model(calculator, out, model=model)  # no held-out frames: not validated
    provider = AseForceProvider(calculator)
    provider.record = model
    nep = ir.gamma_modes(out, backend="nep", provider=provider,
                         backend_options={"validation": record})[2]["nep"]
    assert nep["validation_status"] == "failed" and nep["validated"] is False and nep["identity"] == "sha256"
    assert nep["charge_check"]["status"] == "not_applicable"
    with pytest.raises(ValueError, match="backend_options"):
        ir.gamma_modes(out, backend_options={"validation": record})
