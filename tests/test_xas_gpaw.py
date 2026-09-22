"""GPAW workflow contracts. Synthetic spectra and API doubles, not DFT benchmarks."""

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

from doped_spectra.cli import main
from doped_spectra.xas import generate_xas_calculation, parse_xas_calculation


@pytest.fixture
def carbon():
    # Deliberately inequivalent C sites, with a non-carbon atom first: GPAW
    # must target the original index rather than a VASP-style reordered cell.
    return Structure(Lattice.cubic(8), ["Si", "C", "C"],
                     [[0, 0, 0], [0.25, 0.25, 0.25], [0.61, 0.65, 0.67]])


def setup(carbon, tmp_path, **kwargs):
    return generate_xas_calculation(carbon, None, "C", tmp_path, backend="gpaw", **kwargs)


def export(directory, energy=None, xyz=None, **kwargs):
    if energy is None:
        energy = np.array([-1., 0., 1., 2.])
    if xyz is None:
        xyz = np.tile([0., 1., 2., 0.], (3, 1)) * np.array([1., 2., 3.])[:, None]
    np.savez(directory / "xas.npz", energy_eV=energy, intensity_xyz=xyz,
             input_sha256=kwargs.get("fingerprint", hashlib.sha256((directory / "gpaw_input.json").read_bytes()).hexdigest()),
             gpaw_version="synthetic-test")


def test_setup_preserves_indices_cell_and_parameters(carbon, tmp_path):
    settings = {"h": 0.18, "nbands": -80, "kpts": [2, 2, 2], "convergence": {"energy": 1.e-6}}
    result = setup(carbon, tmp_path, gpaw_settings=settings, gpaw_core_hole=1., gpaw_fwhm=0.8)
    manifest = yaml.safe_load(result["manifest_path"].read_text())
    assert manifest["schema_version"] == 1
    assert manifest["provenance"]["backend"] == "gpaw"
    assert settings["convergence"] == {"energy": 1.e-6}  # input dict not mutated
    for entry in result["entries"]:
        directory = tmp_path / entry["dir"]
        config = json.loads((directory / "gpaw_input.json").read_text())
        assert config["site_index"] == entry["site_index"]
        assert config["atoms"]["symbols"] == ["Si", "C", "C"]
        np.testing.assert_allclose(config["atoms"]["positions"], carbon.cart_coords)
        np.testing.assert_allclose(config["atoms"]["cell"], carbon.lattice.matrix)
        assert config["setup_name"] == "fch1s"
        assert config["calculator"]["convergence"] == {"energy": 1.e-6, "bands": "all"}
        assert config["calculator"]["legacy_gpaw"] is True
        assert config["fwhm_eV"] == 0.8
        assert not (directory / "POTCAR").exists()
        for script in ("generate_setup.py", "run_gpaw.py"):
            compile((directory / script).read_text(), script, "exec")


def test_relative_spectrum_averages_xyz_and_sites(carbon, tmp_path):
    result = setup(carbon, tmp_path)
    for entry in result["entries"]:
        export(tmp_path / entry["dir"])
    with pytest.warns(UserWarning, match="independent relative thresholds"):
        parsed = parse_xas_calculation(tmp_path)
    total = parsed["total"]
    np.testing.assert_allclose(total.intensities, [0, 2, 4, 0])
    assert total.kind == "xas" and total.units == "eV" and not total.is_stick
    assert total.metadata["aligned"] is False
    assert total.metadata["gpaw_versions"] == ["synthetic-test"]


def test_aligned_weighting_uses_union_grid_without_extrapolation(carbon, tmp_path):
    result = setup(carbon, tmp_path, gpaw_dks_energies={1: 280., 2: 281.})
    manifest = yaml.safe_load(result["manifest_path"].read_text())
    manifest["entries"][0]["multiplicity"] = 3
    result["manifest_path"].write_text(yaml.safe_dump(manifest))
    export(tmp_path / "site-001", energy=[279., 280., 281.], xyz=np.ones((3, 3)))
    export(tmp_path / "site-002", energy=[280., 281., 282.], xyz=2*np.ones((3, 3)))
    total = parse_xas_calculation(tmp_path)["total"]
    np.testing.assert_allclose(total.positions, [279., 280., 281., 282.])
    np.testing.assert_allclose(total.intensities, [.75, 1.25, 1.25, .5])
    assert total.metadata["aligned"] is True
    assert total.metadata["alignment_method"] == "gpaw_dks"


def test_truncated_sites_share_calculation_and_dks(carbon, tmp_path):
    result = setup(carbon, tmp_path, defect_frac_coords=[0, 0, 0], max_radius=0.1,
                   gpaw_dks_energies={1: 280.})
    assert len({e["dir"] for e in result["entries"]}) == 1
    export(tmp_path / "site-001")
    parsed = parse_xas_calculation(tmp_path)
    assert set(parsed["sites"]) == {1, 2}
    assert parsed["sites"][2].metadata["shares_dir_with"] == 1
    assert parsed["sites"][2].metadata["dks_energy_eV"] == 280.


@pytest.mark.parametrize("kwargs,match", [
    ({"edge": "L3"}, "edge='K'"),
    ({"gpaw_core_hole": 0.2}, "gpaw_core_hole"),
    ({"gpaw_fwhm": float("nan")}, "gpaw_fwhm"),
    ({"gpaw_settings": {"mode": "lcao"}}, "mode='fd'"),
    ({"gpaw_settings": {"legacy_gpaw": False}}, "legacy_gpaw=True"),
    ({"gpaw_settings": {"spinpol": True}}, "spinpol=False"),
    ({"gpaw_settings": {"charge": 1}}, "charge=0"),
    ({"gpaw_settings": {"setups": {"C": "hch1s"}}}, "managed"),
    ({"gpaw_settings": {"nbands": 0}}, "nbands"),
    ({"gpaw_settings": {"parallel": {"kpt": 2}}}, "parallelisation"),
    ({"gpaw_settings": {"convergence": {"bands": "occupied"}}}, "bands='all'"),
    ({"gpaw_settings": {"hund": True}}, "hund"),
    ({"gpaw_dks_energies": {1: 280.}}, "every calculated site"),
    ({"gpaw_dks_energies": {1: 280., 2: float("nan")}}, "finite and positive"),
    ({"incar_settings": {"ENCUT": 400}}, "incar_settings"),
    ({"feff_spectrum": "EXAFS"}, "feff_spectrum"),
])
def test_reject_unsupported_settings(carbon, tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        setup(carbon, tmp_path, **kwargs)


@pytest.mark.parametrize("backend", ["vasp", "feff"])
def test_reject_gpaw_settings_on_other_backends(carbon, tmp_path, backend):
    with pytest.raises(ValueError, match="gpaw_settings"):
        generate_xas_calculation(carbon, None, "C", tmp_path, backend=backend, gpaw_settings={})


def test_reject_magnetic_and_charged_hosts(carbon, tmp_path):
    carbon.add_site_property("magmom", [0, 1, -1])
    with pytest.raises(ValueError, match="non-magnetic"):
        setup(carbon, tmp_path)
    carbon.remove_site_property("magmom")
    carbon.set_charge(1)
    with pytest.raises(ValueError, match="neutral"):
        setup(carbon, tmp_path)


def test_setup_generator_receives_correct_core_shell(carbon, tmp_path, monkeypatch):
    setup(carbon, tmp_path, gpaw_core_hole=1.)
    calls = {}

    class Generator:
        def __init__(self, symbol, **kwargs):
            calls.update(symbol=symbol, **kwargs)

        def run(self, **kwargs):
            calls["run"] = kwargs

    monkeypatch.setitem(sys.modules, "gpaw", ModuleType("gpaw"))
    monkeypatch.setitem(sys.modules, "gpaw.atom", ModuleType("gpaw.atom"))
    monkeypatch.setitem(sys.modules, "gpaw.atom.configurations", SimpleNamespace(parameters={"C": {"rcut": 1.2}}))
    monkeypatch.setitem(sys.modules, "gpaw.atom.generator", SimpleNamespace(Generator=Generator))
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(tmp_path / "site-001" / "generate_setup.py"), run_name="__main__")
    assert calls["symbol"] == "C"
    assert calls["corehole"] == (1, 0, 1.)
    assert calls["xcname"] == "PBE"
    assert calls["run"] == {"name": "fch1s", "rcut": 1.2}


def test_missing_stale_and_malformed_outputs(carbon, tmp_path):
    setup(carbon, tmp_path)
    with pytest.raises(FileNotFoundError, match="run_gpaw.py"):
        parse_xas_calculation(tmp_path)
    directory = tmp_path / "site-001"
    export(directory, fingerprint="old-run")
    with pytest.raises(ValueError, match="stale GPAW"):
        parse_xas_calculation(tmp_path)
    for energy, xyz in [([1., 0.], np.zeros((3, 2))), ([0., 1.], np.zeros((2, 2))),
                        ([0., 1.], np.full((3, 2), np.nan))]:
        export(directory, energy=energy, xyz=xyz)
        with pytest.raises(ValueError, match="three finite polarisation"):
            parse_xas_calculation(tmp_path)
    (directory / "gpaw_input.json").write_text("{}")
    with pytest.raises(ValueError, match="differs from the manifest"):
        parse_xas_calculation(tmp_path)


def test_generated_runner_calls_gpaw_and_exports_without_doped_spectra(carbon, tmp_path, monkeypatch):
    pytest.importorskip("ase")
    setup(carbon, tmp_path, gpaw_dks_energies={1: 280., 2: 281.})
    gpaw = ModuleType("gpaw")
    gpaw.__version__ = "api-double"
    gpaw.setup_paths = []
    calls = {}

    class Calculator:
        def __init__(self, **kwargs):
            calls["settings"] = kwargs
            self.wfs = SimpleNamespace(setups=SimpleNamespace(nvalence=8))

        def get_potential_energy(self, atoms, **kwargs):
            calls["symbols"] = atoms.get_chemical_symbols()
            return -10.

        def write(self, filename, mode):
            calls["restart"] = (filename, mode)

        def get_number_of_bands(self):
            return 40

        def get_number_of_electrons(self):
            # nvalence (8) minus the half core hole, which GPAW carries in
            # density.charge: not XAS's occupied-band cutoff.
            return 7.5

        def get_k_point_weights(self):
            return [0.25, 0.75]

        def get_occupation_numbers(self, kpt):
            # 7.5 electrons, so the highest occupied band holds the deficit.
            return np.r_[np.full(3, 2.), 1.5, np.zeros(36)] * self.get_k_point_weights()[kpt]

    class XAS:
        nocc = 4

        def __init__(self, calc, mode, center):
            calls["xas"] = (mode, center)

        def get_spectra(self, fwhm, dks):
            calls["spectrum"] = (fwhm, dks)
            return np.arange(4.) + dks, np.ones((3, 4))

    gpaw.GPAW = Calculator
    monkeypatch.setitem(sys.modules, "gpaw", gpaw)
    monkeypatch.setitem(sys.modules, "gpaw.mpi", SimpleNamespace(world=SimpleNamespace(rank=0, barrier=lambda: None)))
    monkeypatch.setitem(sys.modules, "gpaw.xas", SimpleNamespace(XAS=XAS))
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(tmp_path / "site-002" / "run_gpaw.py"), run_name="__main__")
    assert calls["settings"]["setups"] == {2: "hch1s"}
    assert calls["symbols"] == ["Si", "C", "C"]
    assert calls["xas"] == ("xas", 2)
    assert calls["spectrum"] == (.5, 281.)
    assert calls["restart"] == ("xas.gpw", "all")
    with np.load(tmp_path / "site-002" / "xas.npz", allow_pickle=False) as data:
        assert str(data["gpaw_version"]) == "api-double"
        np.testing.assert_array_equal(data["energy_eV"], [281., 282., 283., 284.])


@pytest.mark.parametrize("core_hole,electrons,occupied,match", [
    (.5, 7.5, [2., 2., 2., 1.5], None),          # the default half core hole
    (1., 7., [2., 2., 2., 1.], None),            # full core hole, same cell
    (.5, 7.5, [2., 2., 1.75, 1.75], None),       # degenerate VBM sharing the deficit
    (.5, 8., [2., 2., 2., 2.], "valence electrons"),          # core hole not applied
    (.5, 7.5, [2., 2., 2., 1.25, .25], "above XAS's band cutoff"),  # metallic
])
def test_runner_guard_follows_the_transition_potential_electron_count(
    carbon, tmp_path, monkeypatch, core_hole, electrons, occupied, match,
):
    """A core hole removes charge from the absorber's core and puts none back
    (GPAW: ``density.charge = charge + setups.core_charge``), so the cell holds
    ``nvalence - core_hole`` valence electrons and the highest occupied band is
    fractionally filled. Requiring 2.0 in every band below XAS's
    ``nvalence // 2`` cutoff would reject every core-hole calculation there is.
    What the cutoff does require is that nothing above it is occupied.
    """
    pytest.importorskip("ase")
    setup(carbon, tmp_path, gpaw_core_hole=core_hole)
    nbands = 40
    occupations = np.zeros(nbands)
    occupations[:len(occupied)] = occupied

    class Calculator:
        def __init__(self, **kwargs):
            self.wfs = SimpleNamespace(setups=SimpleNamespace(nvalence=8))

        def get_potential_energy(self, atoms, **kwargs):
            return -10.

        def write(self, filename, mode):
            pass

        def get_number_of_bands(self):
            return nbands

        def get_number_of_electrons(self):
            return electrons

        def get_k_point_weights(self):
            return [0.25, 0.75]

        def get_occupation_numbers(self, kpt):
            return occupations * self.get_k_point_weights()[kpt]

    gpaw = ModuleType("gpaw")
    gpaw.__version__, gpaw.setup_paths, gpaw.GPAW = "api-double", [], Calculator
    monkeypatch.setitem(sys.modules, "gpaw", gpaw)
    monkeypatch.setitem(sys.modules, "gpaw.mpi",
                        SimpleNamespace(world=SimpleNamespace(rank=0, barrier=lambda: None)))
    monkeypatch.setitem(sys.modules, "gpaw.xas", SimpleNamespace(XAS=type("XAS", (), {
        "__init__": lambda self, calc, mode, center: None,
        "get_spectra": lambda self, fwhm, dks: (np.arange(4.), np.ones((3, 4)))})))
    monkeypatch.chdir(tmp_path)
    script = str(tmp_path / "site-001" / "run_gpaw.py")
    if match is None:
        runpy.run_path(script, run_name="__main__")
        assert (tmp_path / "site-001" / "xas.npz").exists()
    else:
        with pytest.raises(ValueError, match=match):
            runpy.run_path(script, run_name="__main__")
        assert not (tmp_path / "site-001" / "xas.npz").exists()


def test_cli_round_trip_and_dry_run(carbon, tmp_path):
    structure = tmp_path / "structure.json"
    carbon.to(filename=structure)
    out = tmp_path / "xas"
    args = ["xanes", "setup", "--structure", str(structure), "--absorber-species", "C",
            "--backend", "gpaw", "--output-dir", str(out)]
    assert main([*args, "--dry-run"]) == 0
    assert not out.exists()
    assert main(args) == 0
    for directory in out.glob("site-*"):
        export(directory)
    with pytest.warns(UserWarning, match="relative thresholds"):
        assert main(["xanes", "parse", "--dir", str(out)]) == 0
    data = json.loads((out / "xas_spectrum.json").read_text())
    assert data["metadata"]["backend"] == "gpaw"
    assert main(["xanes", "plot", "--input", str(out / "xas_spectrum.json"),
                 "--output", str(tmp_path / "gpaw.png")]) == 0
    assert (tmp_path / "gpaw.png").stat().st_size > 0


@pytest.mark.parametrize("flags", [["--nbands", "60"], ["--corehole", "RPA"],
                                    ["--kpoints", "2 2 2"], ["--incar", "ISPIN=2"]])
def test_cli_rejects_other_backend_flags(carbon, tmp_path, flags):
    structure = tmp_path / "structure.json"
    carbon.to(filename=structure)
    assert main(["xas", "setup", "--structure", str(structure), "--absorber-species", "C",
                 "--backend", "gpaw", "--output-dir", str(tmp_path / "out"), *flags]) != 0


@pytest.mark.parametrize("entry", ["Nb_Fe_0", "v_Na_-2"])
def test_cli_rejects_unsupported_doped_entries(magnetic_json, tmp_path, capsys, entry):
    assert main(["xanes", "setup", "--from-json", str(magnetic_json), "--defect-entry", entry,
                 "--absorber-species", "O", "--backend", "gpaw",
                 "--output-dir", str(tmp_path / "out")]) != 0
    assert "neutral, non-magnetic" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_cli_settings_and_dks_json(carbon, tmp_path):
    structure = tmp_path / "structure.json"
    carbon.to(filename=structure)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"h": .18, "nbands": -80}))
    dks = tmp_path / "dks.json"
    dks.write_text(json.dumps({"1": 280., "2": 281.}))
    output = tmp_path / "out"
    assert main(["xanes", "setup", "--structure", str(structure), "--absorber-species", "C",
                 "--backend", "gpaw", "--gpaw-settings", str(settings), "--gpaw-dks-energies", str(dks),
                 "--defect-frac-coords", "0", "0", "0", "--output-dir", str(output)]) == 0
    config = json.loads((output / "site-002" / "gpaw_input.json").read_text())
    assert config["calculator"]["nbands"] == -80
    assert config["dks_energy_eV"] == 281.


@pytest.mark.skipif(os.environ.get("DOPED_SPECTRA_RUN_GPAW_TEST") != "1",
                    reason="opt-in real GPAW calculation: set DOPED_SPECTRA_RUN_GPAW_TEST=1")
@pytest.mark.parametrize("core_hole,dks", [(0.5, None), (1.0, 532.)])
def test_real_gpaw_oxygen_k_edge(tmp_path, core_hole, dks):
    """Small isolated H2O execution check, deliberately not a converged benchmark."""
    pytest.importorskip("gpaw")
    water = Structure(Lattice(np.eye(3) * 6, pbc=(False, False, False)),
                      ["O", "H", "H"], [[3, 3, 3], [3.9575, 3, 3], [2.7600, 3.9273, 3]],
                      coords_are_cartesian=True)
    result = generate_xas_calculation(
        water, None, "O", tmp_path, backend="gpaw",
        gpaw_core_hole=core_hole,
        gpaw_dks_energies=None if dks is None else {0: dks},
        gpaw_settings={"h": 0.3, "nbands": -6,
                       "occupations": {"name": "fermi-dirac", "width": 0.01}},
    )
    directory = tmp_path / result["entries"][0]["dir"]
    for script in ("generate_setup.py", "run_gpaw.py"):
        completed = subprocess.run([sys.executable, str(directory / script)],
                                   capture_output=True, text=True, timeout=180)
        assert completed.returncode == 0, completed.stdout + completed.stderr
    spectrum = parse_xas_calculation(tmp_path)["total"]
    assert len(spectrum.positions) > 100
    assert np.isfinite(spectrum.intensities).all()
    assert spectrum.intensities.max() > 0
    assert spectrum.metadata["aligned"] is (dks is not None)
    # 532 eV is an arbitrary supplied reference to exercise the interface,
    # not a DKS energy calculated with these intentionally coarse settings.
    assert spectrum.positions[0] == pytest.approx((dks or 0.) - 1.)
    assert (directory / "xas.gpw").stat().st_size > 0
