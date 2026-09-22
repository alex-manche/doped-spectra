"""Portable GPAW optical workflow, shared physics, and an optional real run."""

import hashlib
import json
import os
import runpy
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import yaml
from pymatgen.core import Lattice, Structure

from doped_spectra import optical
from doped_spectra.cli import main


@pytest.fixture
def silicon():
    a = 5.43 / 2
    return Structure(Lattice([[0, a, a], [a, 0, a], [a, a, 0]]),
                     ["Si", "Si"], [[0, 0, 0], [.25, .25, .25]])


def setup(structure, directory, **kwargs):
    kwargs.setdefault("gpaw_settings", {"kpts": [2, 2, 2], "nbands": 12})
    return optical.generate_optical_calculation(structure, directory, backend="gpaw", **kwargs)


def export(directory, **changes):
    energy = np.array([1., 2., 3.])
    eps = np.array([[2 + 1j, 1 + 2j, -2 + .5j],
                    [3 + 2j, 2 + 3j, -1 + 1j],
                    [4 + 3j, 3 + 4j, -.5 + 2j]])
    data = dict(schema_version=1, energy_eV=energy, eps_lfe_xyz=eps, eps_no_lfe_xyz=eps * 2,
                input_sha256=hashlib.sha256((directory / "gpaw_optical_input.json").read_bytes()).hexdigest(),
                gpaw_version="synthetic-test")
    data.update(changes)
    np.savez(directory / "dielectric.npz", **data)
    return data


def test_setup_and_shared_optical_quantities(silicon, tmp_path):
    settings = {"kpts": [3, 3, 3], "nbands": 18, "mode": {"name": "pw", "ecut": 350}}
    response = {"frequencies": [1., 2., 3.], "ecut": 60}
    result = setup(silicon, tmp_path, gpaw_settings=settings, gpaw_response_settings=response)
    assert settings == {"kpts": [3, 3, 3], "nbands": 18, "mode": {"name": "pw", "ecut": 350}}
    assert response == {"frequencies": [1., 2., 3.], "ecut": 60}
    manifest = yaml.safe_load(result["manifest_path"].read_text())
    assert manifest["provenance"]["backend"] == "gpaw"
    assert manifest["schema_version"] == 1
    assert not (tmp_path / "INCAR").exists()
    assert not (tmp_path / "POTCAR").exists()
    data = export(tmp_path)
    diel = optical.parse_optical_calculation(tmp_path)
    np.testing.assert_allclose(diel.structure.cart_coords, silicon.cart_coords)
    assert np.isnan(diel.eps[:, 0, 1]).all()  # uncomputed, not claimed to be zero
    assert diel.metadata["available_components"] == ["xx", "yy", "zz"]
    for axis, component in enumerate(["xx", "yy", "zz", "isotropic"]):
        eps = data["eps_lfe_xyz"][axis] if axis < 3 else data["eps_lfe_xyz"].mean(axis=0)
        # Independent formulas: complex refractive index and complex inversion.
        expected_alpha = 4 * np.pi * np.sqrt(eps).imag * data["energy_eV"] / 1.239841984e-4
        alpha = optical.absorption_coefficient(diel, component)
        loss = optical.energy_loss_function(diel, component)
        np.testing.assert_allclose(alpha.intensities, expected_alpha)
        np.testing.assert_allclose(loss.intensities, (-1 / eps).imag)
        for spectrum in [alpha, loss, optical.reflectivity(diel, component)]:
            assert spectrum.metadata["backend"] == "gpaw"
            assert spectrum.metadata["local_field_effects"] is True
            assert spectrum.metadata["response_approximation"] == "RPA"
            assert spectrum.metadata["q_c"] == [0, 0, 0]
    without = optical.parse_optical_calculation(tmp_path, local_field_effects=False)
    np.testing.assert_allclose(without.eps[:, 1, 1], data["eps_no_lfe_xyz"][1])
    assert without.metadata["local_field_effects"] is False


@pytest.mark.parametrize("kwargs,match", [
    ({"gpaw_settings": {}}, "explicit kpts"),
    ({"gpaw_settings": {"kpts": [0, 2, 2]}}, "positive mesh"),
    ({"gpaw_settings": {"kpts": [2, 2, 2], "mode": "fd"}}, "requires mode"),
    ({"gpaw_settings": {"kpts": [2, 2, 2], "spinpol": True}}, "spinpol=False"),
    ({"gpaw_settings": {"kpts": [2, 2, 2], "charge": 1}}, "charge=0"),
    ({"gpaw_settings": {"kpts": [2, 2, 2], "xc": "HSE06"}}, "PBE or LDA"),
    ({"gpaw_settings": {"kpts": [2, 2, 2], "setups": {"Si": "hch1s"}}}, "Unsupported"),
    ({"gpaw_settings": {"kpts": [2, 2, 2], "parallel": {"domain": 2}}}, "diagonalization"),
    ({"gpaw_settings": {"kpts": [2, 2, 2], "nbands": 0}}, "nbands"),
    ({"gpaw_response_settings": {"q_c": [.5, 0, 0]}}, "q=0"),
    ({"gpaw_response_settings": {"truncation": "2D"}}, "q=0"),
    ({"gpaw_response_settings": {"xc": "ALDA"}}, "q=0"),
    ({"gpaw_response_settings": {"eta": float("nan")}}, "finite"),
    ({"gpaw_response_settings": {"eta": 0}}, "positive"),
    ({"gpaw_response_settings": {"nbands": 100}}, "exceeds"),
    ({"gpaw_response_settings": {"frequencies": [2., 1.]}}, "increasing"),
    ({"gpaw_response_settings": {"frequencies": [1., 2.], "hilbert": True}}, "non-linear"),
    ({"gpaw_response_settings": {"frequencies": {"type": "linear"}}}, "non-linear"),
    ({"potcar_path": "POTCAR"}, "does not use potcar_path"),
    ({"nbands": 20}, "does not use nbands"),
    ({"nedos": 100}, "does not use nedos"),
    ({"incar_settings": {"ENCUT": 400}}, "does not use incar_settings"),
])
def test_reject_unsupported_before_writing(silicon, tmp_path, kwargs, match):
    directory = tmp_path / "out"
    with pytest.raises(ValueError, match=match):
        setup(silicon, directory, **kwargs)
    assert not directory.exists()


def test_reject_invalid_hosts(silicon, tmp_path):
    silicon.set_charge(1)
    with pytest.raises(ValueError, match="neutral"):
        setup(silicon, tmp_path)
    silicon.set_charge(0)
    silicon.add_site_property("magmom", [1., -1.])
    with pytest.raises(ValueError, match="non-magnetic"):
        setup(silicon, tmp_path)
    slab = Structure(Lattice.cubic(10, pbc=(True, True, False)), ["Si"], [[0, 0, 0]])
    with pytest.raises(ValueError, match="3D periodic"):
        setup(slab, tmp_path)


@pytest.mark.parametrize("changes,match", [
    ({"input_sha256": "old"}, "stale"),
    ({"schema_version": 2}, "schema_version"),
    ({"energy_eV": [1., 1., 3.]}, "increasing"),
    ({"energy_eV": [-1., 1., 3.]}, "non-negative"),
    ({"energy_eV": [1., float("nan"), 3.]}, "finite"),
    ({"eps_lfe_xyz": np.ones((2, 3))}, "shaped"),
    ({"eps_no_lfe_xyz": np.full((3, 3), np.inf)}, "finite"),
])
def test_reject_invalid_exports(silicon, tmp_path, changes, match):
    setup(silicon, tmp_path)
    export(tmp_path, **changes)
    with pytest.raises(ValueError, match=match):
        optical.parse_optical_calculation(tmp_path)


def test_missing_and_changed_inputs(silicon, tmp_path):
    setup(silicon, tmp_path)
    with pytest.raises(FileNotFoundError, match="run_gpaw_optical.py"):
        optical.parse_optical_calculation(tmp_path)
    export(tmp_path)
    path = tmp_path / "gpaw_optical_input.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="differ from the manifest"):
        optical.parse_optical_calculation(tmp_path)


def test_backend_settings_cannot_be_silently_ignored(silicon, tmp_path):
    with pytest.raises(ValueError, match="does not use gpaw"):
        optical.generate_optical_calculation(silicon, tmp_path, gpaw_settings={"kpts": [2, 2, 2]})
    with pytest.raises(ValueError, match="does not support 'optical'"):
        optical.generate_optical_calculation(silicon, tmp_path, backend="feff")


@pytest.mark.parametrize("charge,magnetism", [(1, "nonmagnetic"), (0, "magnetic")])
def test_cli_checks_doped_charge_and_magnetism(silicon, tmp_path, monkeypatch, charge, magnetism):
    from doped_spectra import cli

    def structure_from_context(args, technique):
        args._defect_context = SimpleNamespace(charge_state=charge, magnetism=(magnetism, "test"))
        return silicon

    monkeypatch.setattr(cli, "_setup_structure", structure_from_context)
    output = tmp_path / "out"
    assert main(["optical", "setup", "--backend", "gpaw", "--output-dir", str(output)]) == 2
    assert not output.exists()


def test_cli_setup_parse_plot_and_rejections(silicon, tmp_path, capsys):
    structure = tmp_path / "POSCAR"
    silicon.to(filename=structure, fmt="poscar")
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"kpts": [2, 2, 2], "nbands": 12}))
    directory = tmp_path / "optical"
    args = ["optical", "setup", "--backend", "gpaw", "--structure", str(structure),
            "--gpaw-settings", str(settings), "--output-dir", str(directory)]
    assert main([*args, "--dry-run"]) == 0
    assert "run_gpaw_optical.py" in capsys.readouterr().out
    assert not directory.exists()
    assert main([*args, "--u-sweep", "Si:0,1"]) == 2
    assert not directory.exists()
    assert main(args) == 0
    export(directory)
    for quantity in ("absorption", "eels"):
        assert main(["optical", "parse", "--dir", str(directory), "--quantity", quantity,
                     "--component", "xx", "--no-local-field-effects"]) == 0
        spectrum = directory / f"optical_{quantity}.json"
        data = json.loads(spectrum.read_text())
        assert data["metadata"]["local_field_effects"] is False
        assert data["metadata"]["backend"] == "gpaw"
        output = tmp_path / f"{quantity}.png"
        assert main(["optical", "plot", "--input", str(spectrum), "--output", str(output)]) == 0
        assert output.stat().st_size > 1000
    assert main([*args, "--kpoints", "gamma"]) == 2
    assert main([*args, "--incar", "ENCUT=400"]) == 1
    assert main(["optical", "setup", "--structure", str(structure)]) == 2


def test_generated_runner_uses_diagonalized_wavefunctions(silicon, tmp_path, monkeypatch):
    setup(silicon, tmp_path, gpaw_response_settings={"frequencies": [1., 2., 3.]})
    events = []

    class Calc:
        def __init__(self, **kwargs):
            assert kwargs["mode"]["name"] == "pw"
            assert kwargs["legacy_gpaw"] is True
        def get_number_of_spins(self): return 1
        def get_number_of_bands(self): return 12
        def get_number_of_electrons(self): return 8
        def diagonalize_full_hamiltonian(self, nbands):
            assert nbands == 12
            events.append("diagonalize")
        def write(self, filename, mode):
            assert events[-1] == "diagonalize" and mode == "all"
            events.append("write")

    class Atoms:
        def __init__(self, **kwargs):
            assert kwargs["symbols"] == ["Si", "Si"]
        def get_potential_energy(self): events.append("scf")

    class DF:
        def __init__(self, **kwargs):
            assert events[-1] == "write" and kwargs["calc"] == "optical.gpw"
            assert kwargs["frequencies"] == [1., 2., 3.]
        def get_dielectric_function(self, direction, q_c, xc, filename):
            assert q_c == [0, 0, 0] and xc == "RPA" and filename is None
            events.append(direction)
            return np.full(3, 4 + 2j), np.full(3, 2 + 1j)
        def get_frequencies(self): return np.array([1., 2., 3.])

    gpaw = ModuleType("gpaw")
    gpaw.GPAW, gpaw.__version__ = Calc, "api-double"
    monkeypatch.setitem(sys.modules, "gpaw", gpaw)
    monkeypatch.setitem(sys.modules, "ase", SimpleNamespace(Atoms=Atoms))
    monkeypatch.setitem(sys.modules, "gpaw.mpi", SimpleNamespace(world=SimpleNamespace(rank=0, barrier=lambda: None)))
    monkeypatch.setitem(sys.modules, "gpaw.response", ModuleType("gpaw.response"))
    monkeypatch.setitem(sys.modules, "gpaw.response.df", SimpleNamespace(DielectricFunction=DF))
    monkeypatch.chdir(tmp_path.parent)
    runpy.run_path(str(tmp_path / "run_gpaw_optical.py"), run_name="__main__")
    assert events == ["scf", "diagonalize", "write", "x", "y", "z"]
    diel = optical.parse_optical_calculation(tmp_path)
    np.testing.assert_allclose(optical.energy_loss_function(diel).intensities, [.2] * 3)


@pytest.mark.skipif(os.environ.get("DOPED_SPECTRA_RUN_GPAW_TEST") != "1", reason="opt-in real GPAW run")
@pytest.mark.parametrize("material", ["Si", "Al"])
def test_real_gpaw_optical_and_eels(silicon, tmp_path, material):
    pytest.importorskip("gpaw")
    if material == "Al":
        a = 4.05 / 2
        silicon = Structure(Lattice([[0, a, a], [a, 0, a], [a, a, 0]]), ["Al"], [[0, 0, 0]])
    setup(silicon, tmp_path,
          gpaw_settings={"kpts": [2, 2, 2], "nbands": 12, "xc": "LDA",
                         "mode": {"name": "pw", "ecut": 120}},
          gpaw_response_settings={"frequencies": [.5, 1., 2., 3., 4., 5., 6., 8., 10., 15., 20.],
                                  "ecut": 20, "eta": .2})
    result = subprocess.run([sys.executable, str(tmp_path / "run_gpaw_optical.py")],
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    # Compare the shared inverse-epsilon analysis with GPAW's own EELS API.
    from gpaw.response.df import DielectricFunction
    config = json.loads((tmp_path / "gpaw_optical_input.json").read_text())
    df = DielectricFunction(calc=str(tmp_path / "optical.gpw"), **config["response"], txt=None)
    eels0, eels = df.get_eels_spectrum(direction="x", q_c=[0, 0, 0], xc="RPA", filename=None)
    for local_fields, reference in [(True, eels), (False, eels0)]:
        diel = optical.parse_optical_calculation(tmp_path, local_field_effects=local_fields)
        loss = optical.energy_loss_function(diel, "xx")
        np.testing.assert_allclose(loss.intensities, reference, atol=1e-10)
        alpha = optical.absorption_coefficient(diel, "xx")
        assert np.isfinite(alpha.intensities).all() and alpha.intensities.max() > 0
