"""Which model, which head, and which level of theory (backends/mlip.py,
parts 1 and 1b).

The hybrid Hessian joins a potential's force constants to DFT rows at R,
so a model fitted to another level of theory than the DFT is refused
unless the difference is accepted, and then recorded. The whole-cell
route (--backend nep) has no seam, but takes its cell and its Born
charges from the DFT, so it refuses the same way. No MACE is needed: the
refusals come before anything is imported, and both routes run on an
exact harmonic calculator.
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import pytest

pytest.importorskip("phonopy")
pytest.importorskip("ase")

from _harmonic import HarmonicCalculator  # noqa: E402
from pymatgen.core import Lattice, Structure  # noqa: E402
from test_hessian import _cubic, _rows, _springs  # noqa: E402

from doped_spectra import cli, ir  # noqa: E402
from doped_spectra.backends._providers import AseForceProvider  # noqa: E402
from doped_spectra.backends.mlip import (  # noqa: E402
    KNOWN_MODELS,
    compare_levels,
    describe_level,
    load_model,
    run_level,
)
from doped_spectra.hessian import MLIPFiller, _validation_record  # noqa: E402

REAL_RUN = Path(__file__).parent / "data" / "CdTe_bulk_IR" / "phonon_displacements" / "disp-001"
NFPP_ELEMENTS = ["Fe", "Na", "O", "P"]


def _run(tmp_path: Path, name: str, incar: str) -> Path:
    """A run directory with an INCAR and a POSCAR in NFPP's species order."""
    directory = tmp_path / name
    directory.mkdir()
    cell = Structure(Lattice.orthorhombic(18.0, 10.6, 6.5), ["Na", "O", "P", "Fe"],
                     [[0, 0, 0], [0.25, 0.25, 0.25], [0.5, 0.5, 0.5], [0.75, 0.75, 0.75]])
    cell.to(filename=str(directory / "POSCAR"), fmt="poscar")
    (directory / "INCAR").write_text(incar)
    return directory


def test_the_level_of_a_run_is_read_from_its_incar_or_its_vasprun(tmp_path):
    nfpp = _run(tmp_path, "pbe_u", "GGA = Pe\nLDAU = .TRUE.\nLDAUTYPE = 2\nLDAUL = -1 -1 -1 2\nLDAUU = 0 0 0 4.0\n")
    assert run_level(nfpp) == {"functional": "PBE", "hubbard_u": {"Fe": 4.0}}
    r2scan = _run(tmp_path, "r2scan", "METAGGA = R2SCAN\nLDAU = .FALSE.\n")
    assert run_level(r2scan) == {"functional": "r2SCAN", "hubbard_u": {}}
    # The real CdTe run keeps no INCAR beside it: vasprun.xml's echo is read.
    assert run_level(REAL_RUN / "vasprun.xml") == {"functional": "PBE", "hubbard_u": {}}


def test_what_differs_between_a_model_and_the_dft():
    nfpp = {"functional": "PBE", "hubbard_u": {"Fe": 4.0}}
    omat = compare_levels({"training_level": KNOWN_MODELS["mace-omat-0"]["level"]}, nfpp, NFPP_ELEMENTS)
    assert omat["status"] == "differ" and omat["differ"] == {"U(Fe)": {"model": 5.3, "dft": 4.0}}
    assert omat["model"]["hubbard_u_from"].startswith("Materials Project")

    r2scan = compare_levels({"training_level": KNOWN_MODELS["mace-mh-1"]["heads"]["matpes_r2scan"]}, nfpp,
                            NFPP_ELEMENTS)
    assert r2scan["differ"]["functional"] == {"model": "r2SCAN", "dft": "PBE"}
    assert r2scan["differ"]["U(Fe)"] == {"model": 0.0, "dft": 4.0}

    # CdTe: neither element takes a Materials Project U, so MPtrj's PBE+U is plain PBE here.
    cdte = compare_levels({"training_level": KNOWN_MODELS["mace-mpa-0"]["level"]},
                          {"functional": "PBE", "hubbard_u": {}}, ["Cd", "Te"])
    assert cdte["status"] == "same"
    assert compare_levels({"training_level": None}, nfpp, NFPP_ELEMENTS)["status"].startswith("not checked")
    assert describe_level(KNOWN_MODELS["mace-matpes-r2scan-0"]["level"]) == "r2SCAN, no U"


def test_a_multi_head_model_needs_its_head_and_a_one_head_model_refuses_one():
    with pytest.raises(ValueError, match="multi-head model: pick a head"):
        load_model("mace-mh-1")
    with pytest.raises(ValueError, match="multi-head model: pick a head"):
        load_model("mace-mh-1", head="not_a_head")
    with pytest.raises(ValueError, match="has one head"):
        load_model("mace-mpa-0", head="omat_pbe")
    with pytest.raises(ValueError, match="applies to a named multi-head model"):
        load_model("_harmonic:harmonic_factory", head="omat_pbe")


def test_a_downloaded_file_keeps_its_models_heads(tmp_path):
    """On a cluster the weights are downloaded by hand; a file under the
    published name is that model, and a multi-head one still needs its head
    (refused before MACE is imported)."""
    weights = tmp_path / "mace-mh-1.model"
    weights.write_bytes(b"not a real model")
    with pytest.raises(ValueError, match="mace-mh-1's file, a multi-head model"):
        load_model(str(weights))
    from doped_spectra.backends.mlip import _known_by_file_name

    assert _known_by_file_name(Path("mace-mpa-0-medium.model")) == "mace-mpa-0"  # named by mace_mp's short name
    assert _known_by_file_name(Path("MACE-matpes-r2scan-omat-ft.model")) == "mace-matpes-r2scan-0"
    assert _known_by_file_name(Path("my-fine-tuned.model")) is None


def test_the_filler_refuses_another_level_unless_the_difference_is_accepted():
    structure = _cubic(3)
    fc = _springs(structure)
    rows = dataclasses.replace(_rows(structure, fc, structure[0].frac_coords, 3.1),
                               level={"functional": "PBE", "hubbard_u": {}})
    calculator = HarmonicCalculator(structure, fc)
    r2scan = {"name": "mace-mh-1", "head": "matpes_r2scan", "training_level": {"functional": "r2SCAN", "hubbard_u": {}}}
    with pytest.raises(ValueError, match=r"functional: r2SCAN in the model, PBE in the DFT"):
        MLIPFiller(calculator, model=r2scan).force_constants(rows)
    _, record, _ = MLIPFiller(calculator, model=r2scan, allow_level_mismatch=True).force_constants(rows)
    assert record["training_level"]["status"] == "differ"
    assert record["training_level"]["accepted"] == "allow_level_mismatch=True"

    pbe = {"name": "mace-matpes-pbe-0", "training_level": {"functional": "PBE", "hubbard_u": {}}}
    _, record, _ = MLIPFiller(calculator, model=pbe).force_constants(rows)
    assert record["training_level"]["status"] == "same"
    _, record, _ = MLIPFiller(calculator, model=pbe).force_constants(dataclasses.replace(rows, level=None))
    assert record["training_level"]["status"].startswith("not checked")


def test_a_validation_applies_to_its_own_head_only():
    """The heads of a multi-head model share their weights, so a validation
    of one must not mark another validated."""
    weights = "a" * 64
    validation = {"validated": True, "model": {"name": "mace-mh-1", "head": "omat_pbe", "weights_sha256": weights}}
    same = {"name": "mace-mh-1", "head": "omat_pbe", "weights_sha256": weights}
    other = {**same, "head": "matpes_r2scan"}
    assert _validation_record(validation, same)["validated"] is True
    assert _validation_record(validation, other)["validated"] is False


def test_the_head_and_the_level_flags_belong_to_fill_mlip():
    args = argparse.Namespace(fill="clamped", bulk_fc=None, cutoff=None, model=None, mlip_validation=None,
                              mlip_relax=False, no_conservative_check=False, model_head="omat_pbe",
                              allow_level_mismatch=False)
    with pytest.raises(cli.CLIError, match="--model-head"):
        cli._filler_from_args(args)
    args.model_head, args.allow_level_mismatch = None, True
    with pytest.raises(cli.CLIError, match="--allow-level-mismatch"):
        cli._filler_from_args(args)


def test_the_whole_cell_backend_passes_the_head_and_the_level_flag_on(monkeypatch):
    """Every model option is passed on or refused. --backend nep loads its
    model through load_model too, so a multi-head model's head goes with
    it, and it checks the level as the hybrid Hessian does, so
    --allow-level-mismatch reaches it. With neither route the flag is
    refused."""
    seen = {}

    def fake_load(spec, device="cpu", dtype="float64", head=None):
        seen.update(spec=spec, head=head)
        return object(), {"name": spec, "head": head}

    monkeypatch.setattr("doped_spectra.backends.mlip.load_model", fake_load)
    args = argparse.Namespace(fill="clamped", backend="nep", bulk_fc=None, cutoff=None, model="mace-mh-1",
                              device=None, mlip_validation=None, mlip_relax=False, no_conservative_check=False,
                              model_head="omat_pbe", allow_level_mismatch=False)
    cli._check_model_options(args, fill="clamped", backend="nep")
    assert cli._provider_from_args(args).record["head"] == "omat_pbe" and seen["head"] == "omat_pbe"
    assert cli._mode_source_from_args(args, None)["backend_options"]["allow_level_mismatch"] is False
    args.allow_level_mismatch = True
    assert cli._mode_source_from_args(args, None)["backend_options"]["allow_level_mismatch"] is True
    args.backend, args.model, args.model_head = "vasp", None, None
    with pytest.raises(cli.CLIError, match="--allow-level-mismatch belongs to --fill mlip or --backend nep"):
        cli._check_model_options(args, fill="clamped", backend="vasp")


def test_the_whole_cell_backend_refuses_another_level_unless_the_difference_is_accepted(tmp_path):
    """A PBE+U calculation with a model fitted to plain PBE (MatPES): the
    cell and the Born charges are the DFT's and every force constant the
    model's, so the modes would be of another energy surface than the one
    the cell was relaxed on. Refused before the model is called."""
    from _harmonic import write_harmonic_displacements

    structure = _cubic(3)
    fc = _springs(structure)
    out = tmp_path / "ir"
    write_harmonic_displacements(structure, fc, out, 3.1, structure[0].frac_coords)
    for incar in out.glob("phonon_displacements/disp-*/INCAR"):
        incar.write_text(incar.read_text() + "LDAU = .TRUE.\nLDAUTYPE = 2\nLDAUL = 1\nLDAUU = 4.0\n")

    class Uncalled(HarmonicCalculator):
        def calculate(self, *args, **kwargs):
            raise AssertionError("the level is checked before any force is asked for")

    def modes(model, calculator=HarmonicCalculator, **options):
        provider = AseForceProvider(calculator(structure, fc))
        provider.record = model
        return ir.gamma_modes(out, backend="nep", provider=provider, backend_options=options)[2]["nep"]

    matpes = {"name": "mace-matpes-pbe-0", "training": {"charge_state": 0},
              "training_level": KNOWN_MODELS["mace-matpes-pbe-0"]["level"]}
    with pytest.warns(UserWarning, match="NOT checked"), \
            pytest.raises(ValueError, match=r"U\(Si\): 0.0 in the model, 4.0 in the DFT") as refused:
        modes(matpes, calculator=Uncalled)
    assert "--allow-level-mismatch" in str(refused.value) and "seam" not in str(refused.value)

    with pytest.warns(UserWarning, match="NOT checked"):
        accepted = modes(matpes, allow_level_mismatch=True)
    assert accepted["training_level"]["status"] == "differ"
    assert accepted["training_level"]["accepted"] == "allow_level_mismatch=True"

    with pytest.warns(UserWarning, match="NOT checked"):
        same = modes({**matpes, "training_level": {"functional": "PBE", "hubbard_u": {"Si": 4.0}}})
    assert same["training_level"]["status"] == "same"
    with pytest.warns(UserWarning, match="NOT checked"):
        unknown = modes({"name": "m", "training": {"charge_state": 0}})
    assert unknown["training_level"]["status"].startswith("not checked")


def test_spec_info_lists_the_models_with_their_levels(capsys):
    assert cli.main(["info"]) == 0
    printed = capsys.readouterr().out
    assert "mace-mh-1: heads omat_pbe (PBE+U, Materials Project U), matpes_r2scan (r2SCAN, no U)" in printed
    assert "mace-matpes-r2scan-0: r2SCAN, no U" in printed
