"""Every mode-source and response-source option the CLI accepts reaches the
calculation, or is refused before anything is loaded or computed.

Handler-level tests (cli.main), with analytical providers whose answers
differ, so each test shows which route produced the result: the DFT
displacement runs of a spring network, a harmonic "model" 1.5 times
stiffer (whole cell), the bulk filler, and a susceptibility that depends on
the positions."""

from __future__ import annotations

import json

import numpy as np
import pytest
import yaml

pytest.importorskip("ase")
pytest.importorskip("phonopy")

import _harmonic  # noqa: E402
from test_hessian import _springs  # noqa: E402
from test_sample import _network_ir  # noqa: E402

from doped_spectra import cli, ir  # noqa: E402
from doped_spectra.backends._providers import AseForceProvider  # noqa: E402

FACTORY = ["--model", "_harmonic:harmonic_factory"]
EXPLODING = ["--model", "_harmonic:exploding_factory"]


@pytest.fixture
def network(tmp_path):
    bulk, defect = _network_ir(tmp_path)
    structure = ir.mode_cell(defect)
    poscar = tmp_path / "POSCAR"
    structure.to(filename=str(poscar), fmt="poscar")
    # The "model": the same springs, 1.5 times stiffer, so its modes are
    # not the DFT ones and the manifest shows which were used.
    _harmonic.FACTORY_MODEL.update(structure=structure, force_constants=1.5 * _springs(structure))
    return bulk, defect, structure, poscar


def _manifest(root):
    return yaml.safe_load((root / "raman_manifest.yaml").read_text())


def _err(capsys):
    return capsys.readouterr().err


# ---------------------------------------------------------------------------
# spec raman setup
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_raman_setup_uses_the_requested_mode_source(network, tmp_path, capsys):
    bulk, defect, structure, poscar = network
    base = ["raman", "setup", "--structure", str(poscar), "--ir-dir", str(defect), "--freq-min", "1"]

    # Default: DFT modes of the --displace-within run, unchanged.
    assert cli.main([*base, "--output-dir", str(tmp_path / "dft")]) == 0
    dft = _manifest(tmp_path / "dft")
    assert dft["provenance"]["mode_source"]["mode_source"] == "partial_hessian"

    # --backend nep --model: the whole cell from the model, not DFT.
    assert cli.main([*base, "--backend", "nep", *FACTORY, "--output-dir", str(tmp_path / "model")]) == 0
    model = _manifest(tmp_path / "model")
    assert model["provenance"]["mode_source"]["mode_source"] == "nep"
    provider = AseForceProvider(_harmonic.harmonic_factory())
    expected, _, _ = ir.gamma_modes(defect, backend="nep", provider=provider)
    got = [row["freq_cm1"] for row in model["mode_selection"]]
    assert np.allclose(got, expected)
    assert len(got) == 3 * len(structure) != len(dft["mode_selection"])
    assert "Whole-cell model modes" in capsys.readouterr().out

    # --fill bulk: the hybrid Hessian.
    assert cli.main([*base, "--fill", "bulk", "--bulk-fc", str(bulk), "--output-dir", str(tmp_path / "hyb")]) == 0
    assert _manifest(tmp_path / "hyb")["provenance"]["mode_source"]["mode_source"] == "hybrid_hessian"


def test_raman_setup_refuses_bad_combinations_before_loading_a_model(network, tmp_path, capsys):
    bulk, defect, structure, poscar = network
    base = ["raman", "setup", "--structure", str(poscar), "--ir-dir", str(defect), "--output-dir", str(tmp_path / "o")]
    for extra, message in (
        (["--backend", "nep", "--fill", "bulk", "--bulk-fc", str(bulk), *EXPLODING], "two mode sources"),
        (["--fill", "bulk", "--bulk-fc", str(bulk), *EXPLODING], "--model belongs to"),
        (["--device", "cuda"], "--device is where --model runs"),
        (["--mlip-validation", "v.json"], "belong to --fill mlip or --backend nep"),
        (["--backend", "nep"], "needs --model"),
        (["--min-weight", "0.5"], "needs --defect-frac-coords"),
    ):
        assert cli.main([*base, *extra]) == 2, extra
        assert message in _err(capsys), extra


@pytest.mark.parametrize("change", ["order", "lattice", "position"])
def test_raman_setup_needs_the_same_cell_not_just_the_same_count(network, tmp_path, capsys, change):
    _, defect, structure, _ = network
    other = structure.copy()
    if change == "order":
        other.replace(0, "Ge")
    elif change == "lattice":
        other = other.__class__(other.lattice.matrix * 1.01, other.species, other.frac_coords)
    else:
        other.translate_sites([5], [0.2, 0.0, 0.0], frac_coords=False)
    poscar = tmp_path / "other" / "POSCAR"
    poscar.parent.mkdir()
    other.to(filename=str(poscar), fmt="poscar")
    assert cli.main(["raman", "setup", "--structure", str(poscar), "--ir-dir", str(defect), *EXPLODING,
                     "--backend", "nep", "--output-dir", str(tmp_path / "o")]) == 2
    assert {"order": "species order", "lattice": "different lattices", "position": "different geometry"}[change] \
        in _err(capsys)


# ---------------------------------------------------------------------------
# spec raman parse --backend nep: modes and response chosen separately
# ---------------------------------------------------------------------------


class _Chi:
    """A susceptibility that depends on the positions, so dchi/dQ is not zero."""

    provides = ("susceptibility",)

    def susceptibility(self, atoms):
        return np.eye(3) * (2.0 + 1e-3 * float(np.linalg.norm(atoms.get_positions(), axis=1).sum()))


class _ForcesOnly:
    provides = ()


@pytest.fixture
def tensor_model(monkeypatch, tmp_path):
    chosen = {"provider": _Chi()}

    def load(path, training_record=True):
        provider = chosen["provider"]
        return provider, {"name": "chi.txt", "model_type": "polarizability" if provider.provides else "potential",
                          "weights_sha256": "d" * 64}

    monkeypatch.setattr("doped_spectra.backends.nep.load_nep_model", load)
    (tmp_path / "chi.txt").write_text("nep4_polarizability\n")
    return chosen, ["--backend", "nep", "--tensor-model", str(tmp_path / "chi.txt")]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_tensor_raman_takes_dft_whole_cell_or_hybrid_modes(network, tensor_model, tmp_path, capsys):
    bulk, defect, structure, _ = network
    _, chi = tensor_model
    base = ["raman", "parse", "--ir-dir", str(defect), *chi, "--freq-min", "1"]

    def run(*extra):
        out = tmp_path / f"r{len(list(tmp_path.glob('r*.json')))}.json"
        assert cli.main([*base, *extra, "--output", str(out)]) == 0
        capsys.readouterr()
        return json.loads(out.read_text())["metadata"]

    dft = run()
    assert dft["mode_source"] == "partial_hessian" and dft["response_source"] == "tensor_model"
    whole = run(*FACTORY)
    assert whole["mode_source"] == "nep" and whole["nep"]["model"]["name"] == "_harmonic:harmonic_factory"
    hybrid = run("--fill", "bulk", "--bulk-fc", str(bulk))
    assert hybrid["mode_source"] == "hybrid_hessian" and hybrid["hybrid_hessian"]["filler"] == "bulk"
    mlip = run("--fill", "mlip", *FACTORY)
    assert mlip["mode_source"] == "hybrid_hessian" and mlip["hybrid_hessian"]["filler"] == "mlip"
    # Different mode sources, different frequencies: nothing fell back to DFT.
    assert len(whole["mode_indices"]) != len(dft["mode_indices"])


def test_tensor_raman_refuses_what_it_would_not_use(network, tensor_model, tmp_path, capsys):
    bulk, defect, _, poscar = network
    chosen, chi = tensor_model
    base = ["raman", "parse", "--ir-dir", str(defect), *chi]
    for extra, message in (
        (["--fill", "bulk", "--bulk-fc", str(bulk), *EXPLODING], "two sources for the atoms outside R"),
        (["--structure", str(poscar)], "POSCAR-hash check"),
        (["--projection-threshold", "0.5"], "goes with --projection"),
        (["--cutoff", "3"], "--bulk-fc and --cutoff belong to --fill bulk"),
        (["--mlip-relax"], "--mlip-relax belongs to --fill mlip"),
    ):
        assert cli.main([*base, *extra]) == 2, extra
        assert message in _err(capsys), extra
    chosen["provider"] = _ForcesOnly()
    assert cli.main(base) == 2
    assert "A force model is not a susceptibility provider" in _err(capsys)


def test_dft_raman_routes_refuse_tensor_route_flags(network, tmp_path, capsys):
    _, defect, _, poscar = network
    for argv, message in (
        (["raman", "parse", "--ir-dir", str(defect), "--freq-min", "100"], "belong to --backend nep"),
        (["raman", "parse", "--ir-dir", str(defect), "--step", "0.02"], "belong to --backend nep"),
        (["raman", "parse", "--ir-dir", str(defect), "--structure", str(poscar)], "POSCAR-hash check"),
        (["raman", "parse", "--dir", str(tmp_path), *FACTORY], "do not apply to --dir"),
    ):
        assert cli.main(argv) == 2, argv
        assert message in _err(capsys), argv


# ---------------------------------------------------------------------------
# spec ir parse --backend nep: validation and the conservativity bypass reach it
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_ir_parse_whole_cell_forwards_validation_bypass_and_device(network, tmp_path, capsys):
    _, defect, _, _ = network
    record = tmp_path / "v.json"
    record.write_text(json.dumps({"validated": True, "model": {"name": "_harmonic:harmonic_factory"}}))
    out = tmp_path / "ir.json"
    assert cli.main(["ir", "parse", "--dir", str(defect), "--backend", "nep", *FACTORY, "--device", "cuda",
                     "--mlip-validation", str(record), "--no-conservative-check", "--output", str(out)]) == 0
    nep = json.loads(out.read_text())["metadata"]["nep"]
    assert nep["validation_status"] == "identity_unverifiable" and nep["validated"] is False
    assert nep["reciprocity_check"]["status"].startswith("passed (check=False")
    assert nep["model"]["device_requested"] == "cuda"


# ---------------------------------------------------------------------------
# spec sample
# ---------------------------------------------------------------------------


def test_sample_refuses_options_it_would_not_use(network, tmp_path, capsys):
    bulk, defect, _, _ = network
    path = tmp_path / "defects.yaml"
    path.write_text(json.dumps({"defects": {"X": {"concentration": 1e18, "dark_charge": 0, "dirs": {0: str(defect)}}}}))
    run = ["sample", "--bulk", str(bulk), "--defects", str(path), "--output-dir", str(tmp_path / "o")]
    for extra, message in (
        (["--technique", "ir", "--linewidth", "5", "--backend", "nep", *EXPLODING], "does not take --backend nep"),
        (["--technique", "ir", "--linewidth", "5", *EXPLODING], "--model belongs to --fill mlip"),
        (["--technique", "nmr", "--linewidth", "5", "--species", "Si", *FACTORY], "do not apply to --technique nmr"),
        (["--technique", "nmr", "--linewidth", "5", "--species", "Si", "--perturbed-radius", "4"], "give --radius"),
        (["--technique", "pl"], "PL is not a sum over defects"),
        (["--technique", "tas"], "spec tas defect"),
    ):
        assert cli.main([*run, *extra]) == 2, extra
        assert message in _err(capsys), extra


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_sample_refuses_a_filler_that_would_apply_to_no_directory(network, tmp_path, capsys):
    bulk, _, _, _ = network
    path = tmp_path / "defects.yaml"
    # The bulk's full finite-displacement calculation as the "defect": not a
    # --displace-within run, so --fill has nothing to complete.
    path.write_text(json.dumps({"defects": {"X": {"concentration": 1e18, "dark_charge": 0, "dirs": {0: str(bulk)}}}}))
    assert cli.main(["sample", "--technique", "ir", "--bulk", str(bulk), "--defects", str(path), "--linewidth", "5",
                     "--fill", "bulk", "--bulk-fc", str(bulk), "--output-dir", str(tmp_path / "o")]) == 1
    assert "it would apply to nothing" in _err(capsys)


def test_sample_help_does_not_list_pl_or_tas_as_mixtures(capsys):
    with pytest.raises(SystemExit):
        cli.main(["sample", "--help"])
    out = " ".join(capsys.readouterr().out.split())  # help wraps with the metavar's length
    from doped_spectra.sample import TECHNIQUES

    assert TECHNIQUES[:7] == ("optical", "ir", "raman", "photoemission", "nmr", "xps", "xas")
    assert "{" + ",".join(TECHNIQUES) + "}" in out and "pl" not in TECHNIQUES and "tas" not in TECHNIQUES and "Not 'pl' or 'tas'" in out
