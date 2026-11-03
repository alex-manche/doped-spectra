"""The mlip force engine (backends/mlip.py) and the mlip filler of a hybrid
Hessian.

The potential is an ASE calculator with exact force constants
(``_harmonic.HarmonicCalculator``), so no model is needed in CI; a
non-conservative one stands in for what the guard must refuse, and one
with float32-like energies for what it must not. Training data comes from copies of a real VASP 6.6.0
force run (``tests/data/CdTe_bulk_IR``), edited where a test needs another
setting.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("phonopy")
pytest.importorskip("ase")

import _harmonic  # noqa: E402
from _harmonic import (  # noqa: E402
    HarmonicCalculator,
    NonConservativeCalculator,
    RoundedEnergyCalculator,
    displacement_from,
    write_harmonic_displacements,
)
from test_hessian import K1, K2, _cubic, _neighbour, _rows, _springs  # noqa: E402
from test_ir import _fake_lepsilon_vasprun  # noqa: E402

from doped_spectra import cli, ir  # noqa: E402
from doped_spectra.backends.mlip import (  # noqa: E402
    VALIDATION_THRESHOLDS,
    check_conservative,
    load_model,
    mlip_training_data,
    rattled_structures,
    run_charge,
    validate_model,
)
from doped_spectra.hessian import MLIPFiller  # noqa: E402

REAL_RUNS = Path(__file__).parent / "data" / "CdTe_bulk_IR" / "phonon_displacements"


def _network(tmp_path, radius=3.1, stiff_factor=3.0):
    """A 4x4x4 spring network with one stiff bond, displaced within
    ``radius`` of atom 0: the DFT runs, and its exact force constants."""
    structure = _cubic(4)
    stiff = (0, _neighbour(structure, 0, [1, 0, 0]))
    fc = _springs(structure, stiff, stiff_factor)
    out = tmp_path / "network"
    write_harmonic_displacements(structure, fc, out, radius, structure[0].frac_coords)
    return out, structure, fc


# ---------------------------------------------------------------------------
# The guard (part 2) and the geometry (part 3)
# ---------------------------------------------------------------------------


def test_the_guard_passes_a_conservative_model_and_refuses_the_rest():
    structure = _cubic(3)
    fc = _springs(structure)
    record = check_conservative(HarmonicCalculator(structure, fc), structure)
    assert record["largest_asymmetry_ev_per_ang2"] < 1e-8 and len(record["pairs"]) == 6
    assert {pair["atoms"][0] == pair["atoms"][1] for pair in record["pairs"]} == {True, False}

    # A force that circulates in the xy plane is no energy's gradient: the
    # failure of a model that predicts forces directly. Its force constant
    # between x and y of one atom is K - 1 one way round and K + 1 the other.
    curl = fc.copy()
    for i in range(len(structure)):
        curl[i, i] += 1.0 * np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0]])
    with pytest.raises(ValueError, match="have a curl"):
        check_conservative(NonConservativeCalculator(structure, fc, curl), structure)
    # Energies are not used: rounding them, as float32 does, changes nothing.
    rounded = check_conservative(RoundedEnergyCalculator(structure, fc), structure)
    assert rounded["largest_asymmetry_ev_per_ang2"] < 1e-8


def test_the_filler_records_residuals_asymmetry_and_the_relaxation(tmp_path):
    """The potential's minimum 0.03 A away from the DFT geometry for one
    atom: a residual force of 0.03 A times its self-term, 2 K1 + 4 K2.
    Inside R it is recorded and not warned about, since the DFT rows are
    used there; outside R it is warned about. The relaxation diagnostic
    finds the 0.03 A, less the 0.03/27 A by which the whole cell drifts, to
    within the few mA its fmax of 0.01 eV/A leaves on the softest springs.
    A non-conservative model, let through on purpose, leaves its mark as an
    asymmetric force-constant block."""
    import warnings

    structure = _cubic(3)
    fc = _springs(structure)
    rows = _rows(structure, fc, structure[0].frac_coords, 3.1)
    far = _neighbour(structure, 0, [1, 1, 1])
    assert far not in rows.displaced

    inside = structure.copy()
    inside.translate_sites([0], [0.03, 0.0, 0.0], frac_coords=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, record, _ = MLIPFiller(HarmonicCalculator(inside, fc)).force_constants(rows)
    assert not [w for w in caught if "not its minimum" in str(w.message)]
    assert record["residual_force_max_ev_per_ang"] == pytest.approx(0.03 * (2 * K1 + 4 * K2), rel=1e-6)
    # Outside R, only the next-nearest springs feel it: K2 times the 0.03 A
    # along a [110] bond.
    assert record["residual_force_max_outside_ev_per_ang"] == pytest.approx(K2 * 0.03 / np.sqrt(2), rel=1e-6)

    outside = structure.copy()
    outside.translate_sites([far], [0.03, 0.0, 0.0], frac_coords=False)
    with pytest.warns(UserWarning, match=rf"outside R \(atom {far}\)"):
        _, record, _ = MLIPFiller(HarmonicCalculator(outside, fc), relax=True).force_constants(rows)
    assert record["residual_force_max_outside_ev_per_ang"] == pytest.approx(0.03 * (2 * K1 + 4 * K2), rel=1e-6)
    assert record["relaxation_diagnostic"]["largest_move_ang"] == pytest.approx(0.03 * 26 / 27, abs=5e-3)
    assert record["conservative_check"]["largest_asymmetry_ev_per_ang2"] < 1e-8
    assert record["force_constant_asymmetry"] < 1e-8
    assert record["validated"] is False

    curl = fc.copy()
    for i in range(len(structure)):
        curl[i, i] += np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0]])
    _, record, _ = MLIPFiller(NonConservativeCalculator(structure, fc, curl), check=False).force_constants(rows)
    assert record["force_constant_asymmetry"] > 0.01
    assert record["conservative_check"]["status"].startswith("skipped")


def test_a_potential_is_refused_on_another_charge_state():
    structure = _cubic(3)
    fc = _springs(structure)
    rows = _rows(structure, fc, structure[0].frac_coords, 3.1)
    charged = dataclasses.replace(rows, charge=0)
    model = {"name": "fine-tuned", "training": {"charge_state": -2}}
    with pytest.raises(ValueError, match=r"trained on charge state -2, and this cell is \+0"):
        MLIPFiller(HarmonicCalculator(structure, fc), model=model).force_constants(charged)
    MLIPFiller(HarmonicCalculator(structure, fc), model={"training": {"charge_state": 0}}).force_constants(charged)


# ---------------------------------------------------------------------------
# The validation gate (part 6)
# ---------------------------------------------------------------------------


def _held_out(structure, fc, count=4):
    from pymatgen.io.ase import AseAtomsAdaptor

    frames = []
    for moved in rattled_structures(structure, count, 0.04, seed=7):
        atoms = AseAtomsAdaptor.get_atoms(moved)
        atoms.arrays["REF_forces"] = _harmonic.harmonic_forces(fc, displacement_from(structure, moved))
        frames.append(atoms)
    return frames


def test_the_gate_passes_the_exact_model_and_fails_a_stiffer_one(tmp_path):
    out, structure, fc = _network(tmp_path)
    held_out = _held_out(structure, fc)

    exact = validate_model(HarmonicCalculator(structure, fc), out, held_out=held_out)
    assert exact["validated"] is True
    assert exact["frequency_max_cm1"] < 1e-3 and exact["overlap_min"] > 0.999
    assert exact["force_rmse_ev_per_ang"] < 1e-8
    assert exact["thresholds"] == VALIDATION_THRESHOLDS

    stiffer = _springs(structure, (0, _neighbour(structure, 0, [1, 0, 0])), 3.0) * 1.2
    wrong = validate_model(HarmonicCalculator(structure, stiffer), out, held_out=held_out)
    assert wrong["validated"] is False
    assert wrong["checks"]["frequency_max_cm1"] is False and wrong["frequency_max_cm1"] > 5

    unchecked = validate_model(HarmonicCalculator(structure, fc), out)
    assert unchecked["validated"] is False and "not validated" in unchecked["note"]
    assert unchecked["training_overlap"].startswith("not checked")

    # A model whose training record holds one of these runs is not
    # validated on them, however well it does.
    import hashlib

    run = out / "phonon_displacements" / "disp-001" / "vasprun.xml"
    trained = {"name": "fine-tuned", "training": {"sources": [{"sha256": hashlib.sha256(run.read_bytes()).hexdigest()}]}}
    seen = validate_model(HarmonicCalculator(structure, fc), out, held_out=held_out, model=trained)
    assert seen["validated"] is False and seen["training_overlap"]["in_training"] == 1
    assert seen["checks"]["runs_not_in_training"] is False
    trained["training"]["sources"][0]["sha256"] = "0" * 64
    assert validate_model(HarmonicCalculator(structure, fc), out, held_out=held_out, model=trained)["validated"]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_only_a_passing_validation_of_the_same_weights_marks_a_spectrum_validated(tmp_path):
    out, structure, fc = _network(tmp_path)
    _harmonic.FACTORY_MODEL.update(structure=structure, force_constants=fc)
    calculator, model = load_model("_harmonic:harmonic_factory")
    assert model["licence"] == "unknown" and "factory" in model["weights_sha256"]
    record = validate_model(calculator, out, held_out=_held_out(structure, fc), model=model)

    # Matched by name only (a factory has no weights hash): not validated,
    # and the record says why.
    _, _, provenance = ir.gamma_modes(out, fill=MLIPFiller(calculator, model=model, validation=record))
    mlip = provenance["hybrid_hessian"]["mlip"]
    assert mlip["validated"] is False and mlip["validation_status"] == "identity_unverifiable"
    assert mlip["identity"] == "name_only"

    # The same bytes on both sides: validated, for the record's scope.
    hashed = {**model, "weights_sha256": "a" * 64}
    record = validate_model(calculator, out, held_out=_held_out(structure, fc), model=hashed)
    assert record["scope"]["species"] == sorted({s.specie.symbol for s in structure})
    _, _, provenance = ir.gamma_modes(out, fill=MLIPFiller(calculator, model=hashed, validation=record))
    mlip = provenance["hybrid_hessian"]["mlip"]
    assert mlip["validated"] is True and mlip["validation_status"] == "passed" and mlip["identity"] == "sha256"

    other = {**model, "weights_sha256": "0" * 64}
    _, _, provenance = ir.gamma_modes(out, fill=MLIPFiller(calculator, model=other, validation=record))
    mlip = provenance["hybrid_hessian"]["mlip"]
    assert mlip["validated"] is False and "other weights" in mlip["validation"]["note"]
    assert mlip["validation_status"] == "different_weights"


# ---------------------------------------------------------------------------
# Training data (parts 4 and 5)
# ---------------------------------------------------------------------------


def _edited_run(tmp_path: Path, name: str, source: str = "disp-001", **edits) -> Path:
    """A copy of a real 6.6.0 force run, edited: ISPIN=2 always (the
    original is ISPIN=1, refused), plus any ``tag=value`` in its
    parameters."""
    text = (REAL_RUNS / source / "vasprun.xml").read_text()
    text = text.replace('<i type="int" name="ISPIN">     1</i>', '<i type="int" name="ISPIN">     2</i>')
    for tag, value in edits.items():
        text, n = re.subn(rf'(<i name="{tag}">)\s*[-\d.]+(</i>)', rf"\g<1>    {value}\g<2>", text, count=1)
        assert n == 1, tag
    path = tmp_path / name / "vasprun.xml"
    path.parent.mkdir(parents=True)
    path.write_text(text)
    return path


def test_training_data_refuses_the_ispin1_energies_of_vasp_660(tmp_path):
    with pytest.raises(ValueError, match=r"ISPIN = 1 run of VASP 6.6.0.*\+409 eV"):
        mlip_training_data(tmp_path / "out", rattled=[REAL_RUNS / "disp-001" / "vasprun.xml"])


def test_training_data_writes_frames_and_refuses_mixtures(tmp_path):
    from ase.io import read

    one = _edited_run(tmp_path, "a")
    two = _edited_run(tmp_path, "b", source="disp-002")
    manifest = mlip_training_data(tmp_path / "out", rattled=[one, two], hold_out=0.5)
    assert manifest["charge_state"] == 0 and run_charge(one) == 0
    with open(one, "rb") as plain, gzip.open(f"{one}.gz", "wb") as packed:
        packed.write(plain.read())
    assert run_charge(f"{one}.gz") == 0
    assert manifest["frames"] == {"train": 1, "test": 1, "dropped_above_max_force": 0, "dropped_unconverged_scf": 0}
    assert manifest["keys"]["forces"] == "REF_forces" and "--forces_key=REF_forces" in manifest["train_with"]
    assert len(manifest["sources"]) == 2 and all(len(s["sha256"]) == 64 for s in manifest["sources"])
    frame = read(str(tmp_path / "out" / "train.xyz"), index=0)
    assert frame.arrays["REF_forces"].shape == (64, 3) and "REF_energy" in frame.info

    for edits, name in (({"ENMAX": "500.00000000"}, "ENMAX"), ({"NELECT": "574.00000000"}, "NELECT")):
        other = _edited_run(tmp_path, f"x_{name}", **edits)
        with pytest.raises(ValueError, match=rf"does not describe the same physics.*{name}"):
            mlip_training_data(tmp_path / f"bad_{name}", rattled=[one, other])


def test_validation_runs_must_share_the_training_physics(tmp_path):
    """The gate compares the displacement runs' settings with the model's
    training record; a difference fails it unless named as harmless."""
    from doped_spectra.backends.mlip import _settings_against_training

    manifest = mlip_training_data(tmp_path / "data", rattled=[_edited_run(tmp_path, "a")])
    model = {"name": "fine-tuned", "training": manifest}
    ir_dir = tmp_path / "ir"
    run = _edited_run(tmp_path, "b", ENMAX="500.00000000")
    (ir_dir / "phonon_displacements" / "disp-001").mkdir(parents=True)
    shutil.copy(run, ir_dir / "phonon_displacements" / "disp-001" / "vasprun.xml")
    record = _settings_against_training(model, ir_dir)
    assert list(record["differ"]) == ["ENMAX"] and record["differ"]["ENMAX"]["here"] == 500.0
    assert _settings_against_training(model, ir_dir, ignore=("ENMAX",))["differ"] == {}
    assert _settings_against_training({"name": "foundation"}, ir_dir) is None

    # Runs with no INCAR parameters (the harmonic network's) are not checked.
    out, structure, fc = _network(tmp_path)
    record = validate_model(HarmonicCalculator(structure, fc), out, held_out=_held_out(structure, fc), model=model)
    assert record["settings_against_training"]["status"].startswith("not checked")
    assert "same_settings_as_training" not in record["checks"] and record["validated"] is True


def test_relaxation_frames_with_a_large_force_are_dropped(tmp_path):
    """Every ionic step of a relaxation is a frame, except one with a force
    above 2 eV/A, as Turiansky et al. did: three steps, the last with 5
    eV/A on atom 0."""
    run = _edited_run(tmp_path, "relax")
    text = run.read_text()
    start = text.index("<calculation>")
    end = text.index("</calculation>") + len("</calculation>")
    step = text[start:end]
    head, forces = step.split('<varray name="forces" >\n', 1)
    large = head + '<varray name="forces" >\n   <v>       5.00000000       0.00000000       0.00000000 </v>\n'
    large += forces.split("\n", 1)[1]
    run.write_text(text[:end] + "\n " + step + "\n " + large + text[end:])
    manifest = mlip_training_data(tmp_path / "out", relaxations=[run])
    assert manifest["frames"]["train"] == 2 and manifest["frames"]["dropped_above_max_force"] == 1
    assert manifest["sources"][0]["frames"] == 2 and manifest["sources"][0]["kind"] == "relaxation"


def test_setup_writes_rattled_statics_for_training(tmp_path):
    structure = _cubic(3)
    info = ir.generate_ir_calculation(structure, tmp_path / "ir", rattled=5, rattle_amplitude=0.04, with_epsilon=True)
    assert len(info["rattled_dirs"]) == 5
    from pymatgen.core import Structure

    for directory in info["rattled_dirs"]:
        moved = Structure.from_file(directory / "POSCAR")
        assert np.linalg.norm(displacement_from(structure, moved), axis=1).max() <= 0.04 + 1e-9
        assert "LEPSILON" not in (directory / "INCAR").read_text()  # a force static
    provenance = ir.read_ir_manifest(tmp_path / "ir")
    assert provenance["rattled_statics"]["count"] == 5 and provenance["rattled_statics"]["amplitude_ang"] == 0.04

    # Alone, for a potential whose validation runs exist already: the same
    # cells for the same seed.
    alone, record = ir.write_rattled_statics(structure, tmp_path / "alone", 5, 0.04)
    assert record["count"] == 5 and [d.name for d in alone] == [d.name for d in info["rattled_dirs"]]
    assert (alone[2] / "POSCAR").read_text() == (info["rattled_dirs"][2] / "POSCAR").read_text()
    with pytest.raises(ValueError, match="must be positive"):
        ir.write_rattled_statics(structure, tmp_path / "none", 3, amplitude=0.0)


# ---------------------------------------------------------------------------
# The CLI
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_cli_parses_validates_and_writes_training_data(tmp_path, capsys):
    out, structure, fc = _network(tmp_path)
    _harmonic.FACTORY_MODEL.update(structure=structure, force_constants=fc)
    model = ["--model", "_harmonic:harmonic_factory"]

    spectrum = tmp_path / "ir.json"
    (out / "born_charges" / "vasprun.xml").write_text(
        _fake_lepsilon_vasprun(np.zeros((len(structure), 3, 3)), 7.0 * np.eye(3))
    )
    assert cli.main(["ir", "parse", "--dir", str(out), "--fill", "mlip", *model, "--output", str(spectrum)]) == 0
    printed = capsys.readouterr().out
    assert "Hybrid Hessian (mlip filler" in printed and "validated: False" in printed
    assert json.loads(spectrum.read_text())["metadata"]["hybrid_hessian"]["filler"] == "mlip"

    held_out = tmp_path / "test.xyz"
    from ase.io import write

    write(str(held_out), _held_out(structure, fc), format="extxyz")
    record = tmp_path / "validation.json"
    assert cli.main(["ir", "mlip-validate", "--dir", str(out), *model, "--held-out", str(held_out),
                     "--output", str(record)]) == 0
    assert "validated = True" in capsys.readouterr().out
    assert cli.main(["ir", "parse", "--dir", str(out), "--fill", "mlip", *model, "--mlip-validation",
                     str(record), "--output", str(spectrum)]) == 0
    # A module:function factory has no weights file to hash, so the passing
    # record can only be matched to it by name: not called validated.
    mlip = json.loads(spectrum.read_text())["metadata"]["hybrid_hessian"]["mlip"]
    assert mlip["validated"] is False and mlip["validation_status"] == "identity_unverifiable"

    assert cli.main(["ir", "parse", "--dir", str(out), "--fill", "mlip"]) == 2
    assert "--fill mlip needs --model" in capsys.readouterr().err
    assert cli.main(["ir", "parse", "--dir", str(out), *model]) == 2
    # --model alone is still refused; its message now names both flags it can
    # belong to, since --backend nep takes a model too (backends/nep.py).
    assert "--model belongs to --fill mlip or --backend nep" in capsys.readouterr().err
    assert cli.main(["ir", "parse", "--dir", str(out), "--mlip-relax"]) == 2
    assert "--mlip-relax belongs to --fill mlip" in capsys.readouterr().err

    runs = tmp_path / "runs"
    for name in ("disp-001", "disp-002"):
        shutil.copytree(_edited_run(tmp_path, f"copy-{name}", source=name).parent, runs / "phonon_displacements" / name)
    assert cli.main(["ir", "mlip-data", "--output", str(tmp_path / "data"), "--ir-dir", str(runs)]) == 0
    assert "charge state +0" in capsys.readouterr().out
    files = [str(runs / "phonon_displacements" / name / "vasprun.xml") for name in ("disp-001", "disp-002")]
    assert cli.main(["ir", "mlip-data", "--output", str(tmp_path / "data2"), "--rattled", *files,
                     "--hold-out", "0.5"]) == 0
    assert "train.xyz (1 frames) and test.xyz (1 frames)" in capsys.readouterr().out
    assert cli.main(["ir", "mlip-data", "--output", str(tmp_path / "data3"), "--rattled", *files,
                     "--hold-out", "1"]) == 0
    assert "data3/test.xyz (2 frames);" in capsys.readouterr().out
    assert not (tmp_path / "data3" / "train.xyz").exists()

    assert cli.main(["info"]) == 0
    assert "Interatomic potentials for '--fill mlip'" in capsys.readouterr().out


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_raman_from_mlip_modes_uses_the_atomic_tensors(tmp_path):
    """A hybrid Hessian filled by a potential is just another mode source
    for atomic_raman.py: with the exact potential, the spectrum is the bulk
    filler's."""
    from test_atomic_raman import _bulk, _defect_run, _model, _primitive, _springs as cdte_springs, _vacancy_dimer

    from doped_spectra.atomic_raman import atomic_raman_spectrum
    from doped_spectra.hessian import BulkFiller

    prim = _primitive()
    info = ir.generate_ir_calculation(prim, tmp_path / "prim", with_epsilon=True)
    _harmonic.finish_runs(info["displacement_dirs"], prim, cdte_springs(prim), _model(prim))
    structure, dimer = _vacancy_dimer()
    out, _ = _defect_run(tmp_path, structure, dimer, 5.1)
    bulk = _bulk()
    by_bulk = atomic_raman_spectrum(out, fill=BulkFiller(ir._phonon_with_force_constants(bulk, cdte_springs(bulk))),
                                    bulk_tensors=tmp_path / "prim")
    # The model springs give the Cd 4.68 A from a dimer Te a next-nearest
    # spring whose constant depends on which atom comes first: not a
    # potential. Symmetrised, they are one; the hybrid takes the pairs with
    # displaced atoms from the DFT rows either way.
    springs = cdte_springs(structure, dimer)
    potential = HarmonicCalculator(structure, 0.5 * (springs + springs.transpose(1, 0, 3, 2)))
    by_mlip = atomic_raman_spectrum(out, fill=MLIPFiller(potential), bulk_tensors=tmp_path / "prim")
    assert by_mlip.metadata["hybrid_hessian"]["filler"] == "mlip"
    assert by_mlip.intensities == pytest.approx(by_bulk.intensities, rel=1e-4, abs=1e-6)
