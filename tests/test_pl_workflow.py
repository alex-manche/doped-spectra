"""``spec pl`` end to end, without VASP: the charge-state route on doped's
own CdTe thermodynamics (v_Cd, 0 and -1), the Delta-SCF stages, the 1D and
multi-phonon parses, the plots and the report section.

The outputs VASP would leave are written here: OUTCARs in the format of
the real fixtures (``test_dscf._outcar_text``), and the displacement runs'
forces from a spring model, so that the two routes to the Huang-Rhys
factors and the harmonic identity have exact answers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Incar

yaml = pytest.importorskip("yaml")
pytest.importorskip("phonopy")
pytest.importorskip("doped")

sys.path.insert(0, str(Path(__file__).parent))
from _harmonic import finish_runs, spring_force_constants  # noqa: E402
from test_dscf import GROUND, NBANDS, _Fake, _outcar_text  # noqa: E402

from doped_spectra import cli, pl_workflow  # noqa: E402
from doped_spectra.from_doped import charge_transition  # noqa: E402
from doped_spectra.report import analyse_defect  # noqa: E402

THERMO = Path(__file__).parent / "data" / "CdTe_doped_thermo" / "CdTe_LZ_thermo_wout_meta.json.gz"


@pytest.fixture(autouse=True)
def semilocal_source(request, monkeypatch):
    """doped's CdTe example was computed with HSE, and a hybrid source
    refuses the default charge route (test_a_hybrid_source_...). The other
    tests are about everything else, so they see the entries as semilocal
    unless marked ``hybrid``."""
    if "hybrid" in request.keywords:
        return
    from doped_spectra.from_doped import DefectContext

    monkeypatch.setattr(DefectContext, "hybrid_tags", property(lambda self: ()))
CENTRE = ["0", "0", "0"]  # the vacancy in the -1 entry's cell (in the neutral entry's it is at 1/2 1/2 1/2)


def _potcar(tmp_path: Path) -> Path:
    """A POTCAR with the TITELs and ZVALs of the entries' own (12 and 6)."""
    text = ""
    for titel, zval in (("PAW_PBE Cd 06Sep2000", 12.0), ("PAW_PBE Te 08Apr2002", 6.0)):
        element = titel.split()[1]
        text += (f" {titel}\n   {zval:.10f}\n parameters from PSCTR are:\n   VRHFIN ={element}: fake\n"
                 f"   TITEL  = {titel}\n   POMASS =  100.000; ZVAL   =   {zval:.3f}    mass and valenz\n End of Dataset\n")
    path = tmp_path / "POTCAR"
    path.write_text(text)
    return path


def _setup_charge(tmp_path: Path, *extra: str) -> Path:
    root = tmp_path / "pl"
    assert cli.main([
        "pl", "setup", "--transition", "charge", "--from-json", str(THERMO), "--defect-entry", "v_Cd_-1",
        "--excited-entry", "v_Cd_0", "--ispin", "2", "--potcar", str(_potcar(tmp_path)),
        "--output-dir", str(root), *extra,
    ]) == 0
    return root


def _stiffness(i, j, distance):
    return 4.0 if distance < 3.3 else 0.6


def _finish_charge(root: Path, with_phonons: bool = False) -> dict:
    """Write what VASP would: the two cross statics on a spring model
    around the ground geometry, and the phonon displacement runs."""
    manifest = yaml.safe_load((root / "pl_manifest.yaml").read_text())
    ground = Structure.from_file(root / "POSCAR_ground")
    excited = Structure.from_file(root / "POSCAR_excited")
    from doped_spectra.photoluminescence import displacement_vectors

    delta_r = displacement_vectors(ground, excited)
    fc = spring_force_constants(ground, _stiffness, 5.0)
    stiffness = fc.transpose(0, 2, 1, 3).reshape(3 * len(ground), -1)
    e_fc_g = 0.5 * delta_r.ravel() @ stiffness @ delta_r.ravel()
    forces_ae = -(stiffness @ delta_r.ravel()).reshape(-1, 3)
    points = manifest["points"]
    energies = {"Ae": points["Ag"]["energy_eV"] + e_fc_g, "Ag_star": points["Ae_star"]["energy_eV"] + 0.25}
    occupations = {"Ae": ([1] * 6 + [0] * 6, [1] * 5 + [0] * 7), "Ag_star": ([1] * 5 + [0] * 7, [1] * 5 + [0] * 7)}
    for name in ("Ae", "Ag_star"):
        step = {"energy": energies[name], "eigenvalues": np.tile(np.linspace(-5, 6, NBANDS), (2, 1)),
                "occupations": np.array(occupations[name], dtype=float),
                "positions": (excited if name == "Ae" else ground).cart_coords,
                "forces": forces_ae if name == "Ae" else np.zeros((len(ground), 3))}
        (root / name / "OUTCAR").write_text(
            _outcar_text(ground, [step], nelect=points[name]["nelect"]))
    if with_phonons:
        finish_runs(sorted((root / "phonons" / "phonon_displacements").glob("disp-*")), ground, force_constants=fc)
    return {"e_fc_g": e_fc_g, "delta_r": delta_r, "fc": fc}


# ---------------------------------------------------------------------------
# The transition level from doped
# ---------------------------------------------------------------------------


def test_charge_transition_level_is_dopeds():
    """v_Cd in doped's CdTe example: eps(0/-1) and eps(-1/-2) average to
    doped's own eps(0/-2) = 0.350 eV (a negative-U centre), and the two
    emissions of one level add up to the gap."""
    capture = charge_transition(THERMO, "v_Cd_-1", "v_Cd_0")
    assert capture["band_edge"] == "CBM" and capture["level"] == "eps(0/-1)"
    assert capture["ground_charge"] == -1 and capture["excited_charge"] == 0
    lower = charge_transition(THERMO, "v_Cd_-2", "v_Cd_-1")
    assert 0.5 * (capture["level_above_vbm_eV"] + lower["level_above_vbm_eV"]) == pytest.approx(0.350, abs=1e-3)
    assert lower["level_above_vbm_eV"] < capture["level_above_vbm_eV"]
    hole = charge_transition(THERMO, "v_Cd_0", "v_Cd_-1")
    assert hole["band_edge"] == "VBM"
    assert hole["E_ZPL_eV"] + capture["E_ZPL_eV"] == pytest.approx(capture["band_gap_eV"])
    assert capture["charge_corrections_eV"]["v_Cd_-1"] and capture["is_lowest"] == {"v_Cd_0": True, "v_Cd_-1": True}
    assert "charge corrections included" in capture["zpl_source"]
    with pytest.raises(ValueError, match="differ by 2 electrons"):
        charge_transition(THERMO, "v_Cd_0", "v_Cd_-2")
    with pytest.raises(ValueError, match="different defects"):
        charge_transition(THERMO, "v_Cd_0", "v_Te_+1")
    with pytest.raises(ValueError, match="not in the DefectThermodynamics"):
        charge_transition(THERMO, "v_Cd_0", "v_Cd_+7")


# ---------------------------------------------------------------------------
# Setup of a charge transition
# ---------------------------------------------------------------------------


def test_charge_setup_writes_only_the_cross_statics(tmp_path, capsys):
    root = _setup_charge(tmp_path)
    out = capsys.readouterr().out
    assert "Zero-phonon line 1.016 eV: eps(0/-1) 0.483 eV above the VBM, carrier at the CBM" in out
    assert "--all-four runs them instead" in out
    assert sorted(p.name for p in root.iterdir() if p.is_dir()) == ["Ae", "Ag_star"]
    manifest = yaml.safe_load((root / "pl_manifest.yaml").read_text())
    provenance, points = manifest["provenance"], manifest["points"]
    assert provenance["labels"] == {"ground": "v_Cd_-1", "excited": "v_Cd_0"}
    assert provenance["zpl"]["E_ZPL_eV"] == pytest.approx(1.0157, abs=1e-4)
    # Ag_star is the excited (neutral) charge at the ground geometry; Ae the ground (-1) charge at the excited one.
    assert points["Ag_star"]["nelect"] == 564 and points["Ae"]["nelect"] == 565
    assert Incar.from_file(root / "Ag_star" / "INCAR")["NELECT"] == 564
    assert Incar.from_file(root / "Ae" / "INCAR")["NELECT"] == 565
    for name in ("Ag_star", "Ae"):
        incar = Incar.from_file(root / name / "INCAR")
        assert incar["ISPIN"] == 2 and incar["ENCUT"] == 450 and incar["NSW"] == 0 and incar["LORBIT"] == 11
    assert points["Ag"]["energy_eV"] == pytest.approx(-209.48229917) and "doped" in points["Ag"]["energy_source"]
    assert points["Ae_star"]["energy_eV"] == pytest.approx(-211.44626875)
    # doped's two relaxations list their atoms differently; the excited cell was re-indexed onto the ground one.
    assert provenance["excited_reoriented_onto_ground"] is True
    assert provenance["largest_displacement_ang"]["as_given"] > 10 > 1 > provenance["largest_displacement_ang"]["used"]
    np.testing.assert_allclose(Structure.from_file(root / "Ae" / "POSCAR").frac_coords,
                               Structure.from_file(root / "POSCAR_excited").frac_coords)
    assert (root / "doped_provenance.yaml").exists() or list(root.glob("*provenance*"))


def test_charge_setup_refusals_and_options(tmp_path, capsys):
    base = ["pl", "setup", "--transition", "charge", "--from-json", str(THERMO), "--output-dir", str(tmp_path / "x"),
            "--potcar", str(_potcar(tmp_path))]
    assert cli.main([*base, "--defect-entry", "v_Cd_-1"]) != 0
    assert "--excited-entry NAME (the state before it)" in capsys.readouterr().err
    # The neutral entry ran with ISPIN = 1 and the charged one did not say: the four energies would not be one calculation.
    assert cli.main([*base, "--defect-entry", "v_Cd_-1", "--excited-entry", "v_Cd_0"]) != 0
    assert "different settings (ISPIN" in capsys.readouterr().err
    assert cli.main([*base, "--defect-entry", "v_Cd_0", "--excited-entry", "v_Cd_-2", "--ispin", "2"]) != 0
    assert "differ by 2 electrons" in capsys.readouterr().err

    root = _setup_charge(tmp_path, "--all-four")
    assert sorted(p.name for p in root.iterdir() if p.is_dir()) == ["Ae", "Ae_star", "Ag", "Ag_star"]
    assert "energy_eV" not in yaml.safe_load((root / "pl_manifest.yaml").read_text())["points"]["Ag"]

    assert cli.main([*base[:-4], "--output-dir", str(tmp_path / "dry"), "--potcar", str(_potcar(tmp_path)),
                     "--defect-entry", "v_Cd_-1", "--excited-entry", "v_Cd_0", "--ispin", "2", "--dry-run"]) == 0
    assert "DRY RUN" in capsys.readouterr().out and not (tmp_path / "dry").exists()


# ---------------------------------------------------------------------------
# Parse: 1D
# ---------------------------------------------------------------------------


def test_charge_parse_1d_and_report(tmp_path, capsys):
    root = _setup_charge(tmp_path)
    known = _finish_charge(root)
    capsys.readouterr()
    # No --defect-frac-coords: the setup kept the entry's.
    assert cli.main(["pl", "parse", "--dir", str(root), "--temperature", "0", "300"]) == 0
    out = capsys.readouterr().out
    assert "E_ZPL 1.0157 eV" in out and "carrier at the CBM" in out
    summary = json.loads((root / "pl_summary.json").read_text())
    model = summary["four_point_model"]
    assert model["E_FC_g_eV"] == pytest.approx(known["e_fc_g"]) and model["E_FC_e_eV"] == pytest.approx(0.25)
    assert model["E_em_eV"] == pytest.approx(1.0157082 - known["e_fc_g"], abs=1e-6)
    assert model["transition"] == "charge" and model["delta_Q_amu_sqrt_angstrom"] == pytest.approx(20.817, abs=1e-2)
    assert summary["metadata"]["nelect"] == {"Ag": 565.0, "Ag_star": 564.0, "Ae_star": 564.0, "Ae": 565.0}
    assert summary["metadata"]["defect_frac_coords"] == [0.0, 0.0, 0.0]
    distances = np.array(summary["per_atom"]["distance_from_defect"])
    assert len(distances) == 63 and np.sum(distances < 3.2) == 4  # the four Te around the vacancy
    for name in ("pl_spectrum.json", "pl_spectrum_0K.json", "pl_spectrum_300K.json"):
        spectrum = json.loads((root / name).read_text())
        assert spectrum["kind"] == "pl" and spectrum["metadata"]["model"] == "1D, four points"
    assert not (root / "pl_huang_rhys.json").exists()

    for what, name in (("lineshapes", "l.png"), ("relaxation", "r.png"), ("diagram", "d.png")):
        assert cli.main(["pl", "plot", "--what", what, "--dir", str(root), "--output", str(tmp_path / name)]) == 0
        assert (tmp_path / name).stat().st_size > 1000
    assert cli.main(["pl", "plot", "--input", str(root / "pl_spectrum.json"), "--output", str(tmp_path / "s.png")]) == 0
    assert cli.main(["pl", "plot", "--what", "spectral-function", "--dir", str(root),
                     "--output", str(tmp_path / "h.png")]) != 0
    assert "--model multid" in capsys.readouterr().err

    result = analyse_defect(None, {"pl": root}, None, tmp_path / "report")
    assert result["skipped"] == {} and result["pl"]["kind"] == "charge"
    text = result["summary_path"].read_text()
    assert "## pl" in text and "transition between two charge states" in text and "| E_ZPL | 1.0157 eV |" in text
    assert "No multi-phonon result in this directory" in text and "not predictions" in text
    assert all(path.exists() for path in result["pl"]["figures"])
    assert cli.main(["report", "--defect", f"pl={root}", "--output-dir", str(tmp_path / "report2")]) == 0


def test_charge_parse_refusals(tmp_path, capsys):
    root = _setup_charge(tmp_path)
    _finish_charge(root)
    manifest = yaml.safe_load((root / "pl_manifest.yaml").read_text())
    capsys.readouterr()
    # The wrong charge state in a static.
    text = (root / "Ae" / "OUTCAR").read_text()
    (root / "Ae" / "OUTCAR").write_text(text.replace("565.0000    total number", "564.0000    total number"))
    assert cli.main(["pl", "parse", "--dir", str(root)]) != 0
    assert "Ae: VASP ran with NELECT = 564" in capsys.readouterr().err
    (root / "Ae" / "OUTCAR").write_text(text)
    # No zero-phonon line in the manifest: it must be given, and is recorded as given.
    manifest["provenance"]["zpl"] = None
    (root / "pl_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    assert cli.main(["pl", "parse", "--dir", str(root)]) != 0
    assert "--e-zpl EV" in capsys.readouterr().err
    assert cli.main(["pl", "parse", "--dir", str(root), "--e-zpl", "0.9"]) == 0
    summary = json.loads((root / "pl_summary.json").read_text())
    assert summary["four_point_model"]["zpl_source"] == "--e-zpl on the command line"
    assert cli.main(["pl", "parse", "--dir", str(root), "--model", "multid", "--e-zpl", "0.9", "--zpl-width", "0.01"]) != 0
    assert "'spec pl setup --phonons defect'" in capsys.readouterr().err
    assert cli.main(["pl", "parse", "--dir", str(tmp_path)]) != 0
    assert "holds no photoluminescence manifest" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Parse: multi-phonon
# ---------------------------------------------------------------------------


def _small_relaxation(tmp_path: Path) -> Path:
    """An excited geometry 0.02 A (rms) from the relaxed -1 cell, in place
    of the real neutral one, whose Te dimer is 20 amu^1/2 A away."""
    from doped_spectra.from_doped import defect_context, load_defect_entries

    structure = defect_context(load_defect_entries(THERMO)["v_Cd_-1"]).structure.copy()
    rng = np.random.default_rng(0)
    for i in range(len(structure)):
        structure.translate_sites([i], rng.normal(scale=0.02, size=3), frac_coords=False, to_unit_cell=False)
    path = tmp_path / "POSCAR_excited_small"
    structure.to(filename=str(path), fmt="poscar")
    return path


def test_a_band_below_zero_photon_energy_is_refused(tmp_path, capsys):
    """The real v_Cd(0) geometry on these springs: a relaxation energy far
    above the 1 eV transition. Not drawn as an empty spectrum."""
    root = _setup_charge(tmp_path, "--phonons", "defect")
    _finish_charge(root, with_phonons=True)
    capsys.readouterr()
    assert cli.main(["pl", "parse", "--dir", str(root), "--model", "multid", "--zpl-width", "0.01",
                     "--defect-frac-coords", *CENTRE]) != 0
    assert "of the band lies at positive photon energy" in capsys.readouterr().err


def test_charge_parse_multid_in_the_defect_cell(tmp_path, capsys):
    root = _setup_charge(tmp_path, "--phonons", "defect", "--excited-structure", str(_small_relaxation(tmp_path)))
    assert not (root / "phonons" / "born_charges").exists()  # a lineshape uses no Born charges
    assert Incar.from_file(next((root / "phonons" / "phonon_displacements").glob("disp-*")) / "INCAR")["NELECT"] == 565
    known = _finish_charge(root, with_phonons=True)
    capsys.readouterr()
    common = ["pl", "parse", "--dir", str(root), "--model", "multid", "--defect-frac-coords", *CENTRE]
    assert cli.main(common) != 0
    assert "none is assumed: --zpl-width EV" in capsys.readouterr().err
    assert cli.main([*common, "--zpl-width", "0.004", "--broadening", "0.004", "--temperature", "0", "300"]) == 0
    out = capsys.readouterr().out
    assert "displacements route" in out
    summary = json.loads((root / "pl_summary.json").read_text())
    multi = summary["multi_phonon"]
    # The statics and the phonons are one spring model: both routes agree and the harmonic identity is exact.
    assert multi["routes"]["S_total_forces"] == pytest.approx(multi["routes"]["S_total_displacements"], rel=1e-4)
    assert multi["harmonic_identity"]["sum_S_hbar_omega_eV"] == pytest.approx(known["e_fc_g"], rel=1e-4)
    assert abs(multi["harmonic_identity"]["difference_eV"]) < 1e-4 * known["e_fc_g"]
    assert multi["mode_record"]["translations_excluded"] == 3 and multi["process"] == "emission"
    assert summary["phonons"]["embedded"] is False and summary["phonons"]["phonon_atoms"] == 63
    hot, cold = (json.loads((root / f"pl_spectrum_{t}K.json").read_text()) for t in (300, 0))
    assert hot["metadata"]["temperature_K"] == 300 and cold["metadata"]["zpl_width_eV"] == 0.004
    assert cold["metadata"]["zpl_weight"] > hot["metadata"]["zpl_weight"] > 0

    def width(spectrum):
        x, y = np.array(spectrum["positions"]), np.array(spectrum["intensities"])
        mean = np.sum(x * y) / np.sum(y)
        return np.sqrt(np.sum((x - mean) ** 2 * y) / np.sum(y))

    assert width(hot) > width(cold)
    spectral = json.loads((root / "pl_huang_rhys.json").read_text())
    assert spectral["kind"] == "huang_rhys" and sum(spectral["intensities"]) == pytest.approx(multi["S_total"])

    assert cli.main([*common, "--zpl-width", "0.004", "--force-route"]) == 0
    assert json.loads((root / "pl_summary.json").read_text())["multi_phonon"]["route"] == "forces"
    assert cli.main([*common, "--zpl-width", "0.004", "--process", "absorption"]) != 0
    assert "--equal-mode-approximation" in capsys.readouterr().err
    for what, extra in (("spectral-function", ["--fwhm", "2"]), ("lineshapes", [])):
        figure = tmp_path / f"{what}.png"
        assert cli.main(["pl", "plot", "--what", what, "--dir", str(root), "--output", str(figure), *extra]) == 0
        assert figure.stat().st_size > 1000
    report = analyse_defect(None, {"pl": root}, None, tmp_path / "report")
    assert "Multi-phonon model (forces route" in report["summary_path"].read_text()


def test_embed_multiples():
    assert pl_workflow.embed_multiples(63, into=[2, 2, 3]) == (2, 2, 3)
    assert pl_workflow.embed_multiples(63, atoms=64) == (2, 2, 2)
    assert pl_workflow.embed_multiples(63, atoms=1700) == (3, 3, 3)
    assert pl_workflow.embed_multiples(63, atoms=10) == (1, 1, 1)
    for bad in (dict(), dict(into=[2, 2, 2], atoms=5), dict(into=[0, 1, 1])):
        with pytest.raises(ValueError):
            pl_workflow.embed_multiples(63, **bad)


# ---------------------------------------------------------------------------
# Delta-SCF through the CLI
# ---------------------------------------------------------------------------


def test_dscf_stages_through_the_cli(tmp_path, capsys):
    fake = _Fake(tmp_path)
    root = fake.root
    args = ["pl", "setup", "--transition", "dscf", "--output-dir", str(root)]
    assert cli.main(args) != 0
    assert "--stage ground, excited, statics or check" in capsys.readouterr().err
    # Stage ground: a spin-polarised static that keeps its WAVECAR.
    structure = tmp_path / "POSCAR"
    fake.ground_structure.to(filename=str(structure), fmt="poscar")
    assert cli.main([*args, "--stage", "ground", "--structure", str(structure), "--incar", "NELECT=11"]) == 0
    incar = Incar.from_file(root / "ground" / "INCAR")
    assert incar["ISPIN"] == 2 and incar["LWAVE"] is True and incar["NSW"] == 0 and incar["NELECT"] == 11
    assert cli.main([*args, "--stage", "ground", "--structure", str(structure), "--ispin", "1"]) != 0
    assert "must run with" in capsys.readouterr().err

    excited = [*args, "--stage", "excited", "--ground-dir", str(fake.ground_dir)]
    assert cli.main(excited) != 0
    assert "--excitation ... or --occupations FILE" in capsys.readouterr().err
    assert cli.main([*excited, "--excitation", "down", "5"]) != 0
    assert cli.main([*excited, "--excitation", "homo-lumo:down", "--dry-run"]) == 0
    assert "excited_relax/INCAR" in capsys.readouterr().out and not (root / "excited_relax").exists()
    assert cli.main([*excited, "--excitation", "down", "5", "6"]) == 0
    assert "FERDO = 4*1 1*0 1*1 6*0" in (root / "excited_relax" / "INCAR").read_text()

    # The relaxation lost its occupations: the statics are refused, in a dry run too.
    fake.run_excited(last_occupations=GROUND)
    for extra in ([], ["--dry-run"]):
        assert cli.main([*args, "--stage", "statics", *extra]) != 0
        assert "ionic step 2 of 2, band 5" in capsys.readouterr().err
    fake.run_excited()
    assert cli.main([*args, "--stage", "statics", "--dry-run"]) == 0
    assert "Ag_star/INCAR" in capsys.readouterr().out and not (root / "Ag_star").exists()
    assert cli.main([*args, "--stage", "statics"]) == 0
    fake.run_statics()
    capsys.readouterr()

    assert cli.main(["pl", "parse", "--dir", str(root), "--defect-frac-coords", "0", "0", "0", "--radius", "2.0"]) == 0
    assert f"E_ZPL {fake.e0:.4f} eV" in capsys.readouterr().out
    summary = json.loads((root / "pl_summary.json").read_text())
    assert summary["four_point_model"]["zpl_source"] == "E(A_e*) - E(A_g)"
    assert summary["checks"]["excited_relax"]["occupations_kept_at_every_step"] is True
    assert cli.main(["pl", "parse", "--dir", str(root), "--e-zpl", "1.0"]) != 0
    assert "leave --e-zpl out" in capsys.readouterr().err

    report = analyse_defect(None, {"pl": root}, [0, 0, 0], tmp_path / "report")
    text = report["summary_path"].read_text()
    assert "internal transition by Delta-SCF" in text and "occupations kept at every ionic step of the relaxation: yes" in text


def test_sampled_path_keeps_working_and_refuses_multid(tmp_path, capsys):
    structure = tmp_path / "POSCAR"
    fake = _Fake(tmp_path)
    fake.ground_structure.to(filename=str(structure), fmt="poscar")
    excited = tmp_path / "POSCAR_e"
    fake.excited_structure.to(filename=str(excited), fmt="poscar")
    root = tmp_path / "cc"
    assert cli.main(["pl", "setup", "--output-dir", str(root)]) != 0
    assert "needs --ground-structure and --excited-structure" in capsys.readouterr().err
    assert cli.main(["pl", "setup", "--ground-structure", str(structure), "--excited-structure", str(excited),
                     "--output-dir", str(root), "--ispin", "2"]) == 0
    assert (root / "cc_manifest.yaml").exists()
    assert cli.main(["pl", "parse", "--dir", str(root), "--model", "multid"]) != 0
    assert "sampled path, which gives the 1D model only" in capsys.readouterr().err


def test_charge_parse_multid_embedded_in_a_larger_cell(tmp_path, capsys):
    """The defect cell's force constants within 3 A of the vacancy, the
    repository's real bulk CdTe force constants elsewhere, in a cell twice
    as long: the plumbing of --bulk-phonons, --embed-into and --radii.
    (Springs near the defect and DFT elsewhere are not one physical
    system; the numbers mean nothing beyond being produced consistently.)"""
    bulk = Path(__file__).parent / "data" / "CdTe_bulk_IR"
    root = _setup_charge(tmp_path, "--phonons", "embedded", "--excited-structure", str(_small_relaxation(tmp_path)))
    _finish_charge(root, with_phonons=True)
    capsys.readouterr()
    common = ["pl", "parse", "--dir", str(root), "--model", "multid", "--zpl-width", "0.004",
              "--defect-frac-coords", *CENTRE, "--bulk-phonons", str(bulk), "--spin-settings-equivalent"]
    assert cli.main([*common, "--embed-into", "2", "1", "1"]) != 0
    assert "--radii R_d [R_b]" in capsys.readouterr().err
    assert cli.main([*common, "--embed-into", "2", "1", "1", "--radii", "3.0", "--displacement-route"]) != 0
    assert "only when the phonon cell is the Delta-SCF cell" in capsys.readouterr().err
    assert cli.main([*common, "--embed-into", "2", "1", "1", "--radii", "5.0"]) != 0
    assert "nearer periodic image" in capsys.readouterr().err
    assert cli.main([*common, "--embed-atoms", "4100", "--radii", "3.0"]) != 0
    assert "max_atoms" in capsys.readouterr().err
    # A hard cutoff at the seam of two unrelated models leaves imaginary modes, and that is said.
    assert cli.main([*common, "--embed-into", "2", "1", "1", "--radii", "3.0", "6.0"]) != 0
    assert "modes are imaginary" in capsys.readouterr().err

    assert cli.main([*common, "--embed-into", "2", "1", "1", "--radii", "3.0"]) == 0
    assert "forces route" in capsys.readouterr().out
    summary = json.loads((root / "pl_summary.json").read_text())
    phonons, multi = summary["phonons"], summary["multi_phonon"]
    assert phonons["embedded"] is True and phonons["phonon_atoms"] == 127 and phonons["defect_type"] == "vacancy"
    assert phonons["r_defect_ang"] == 3.0 and phonons["r_bulk_ang"] is None and phonons["pair_rule"] == "both"
    assert phonons["target_multiples"] == [[2, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert multi["route"] == "forces" and multi["same_cell"] is False and "routes" not in multi
    assert "note" in multi["harmonic_identity"] and multi["mapping_max_residual_ang"] < 0.3
    assert json.loads((root / "pl_spectrum.json").read_text())["metadata"]["phonons"]["embedded"] is True


# ---------------------------------------------------------------------------
# Guards across the runs that are combined (P2b)
# ---------------------------------------------------------------------------


def _run_dir(path: Path, structure: Structure, **tags) -> Path:
    from pymatgen.io.vasp.inputs import Poscar

    path.mkdir(parents=True)
    Poscar(structure).write_file(path / "POSCAR")
    Incar({"ENCUT": 450, "ISPIN": 2, **tags}).write_file(path / "INCAR")
    return path


def test_runs_at_different_levels_are_not_combined(tmp_path):
    from doped_spectra.from_doped import defect_context, load_defect_entries

    structure = defect_context(load_defect_entries(THERMO)["v_Cd_-1"]).structure
    reference = _run_dir(tmp_path / "Ae", structure)
    check = pl_workflow.check_consistent_settings

    same = check({"Ae": reference, "defect phonons": _run_dir(tmp_path / "same" / "disp-001", structure).parent})
    assert same["runs"]["defect phonons"]["read_from"].endswith("disp-001")  # a displacement run stands for its root
    assert same["runs"]["Ae"] | {"read_from": ""} == same["runs"]["defect phonons"] | {"read_from": ""}
    assert same["not_compared"] == ["POTCARs of Ae and defect phonons: no POTCAR file in one of them"]

    cases = {
        "functionals: PBE and PBEsol": dict(GGA="PS"),
        "functionals: PBE and hybrid": dict(LHFCALC=True, HFSCREEN=0.2),
        "different U on Cd: 0 and 3 eV": dict(LDAU=True, LDAUU=[3, 0], LDAUL=[2, -1], LDAUJ=[0, 0]),
        "different ENCUT: 450 and 400 eV": dict(ENCUT=400),
        "differ in spin treatment: ISPIN = 2 and ISPIN = 1": dict(ISPIN=1),
        "differ in spin treatment: ISPIN = 2 and ISPIN = 2 with a moment": dict(NUPDOWN=1),
    }
    for i, (message, tags) in enumerate(cases.items()):
        with pytest.raises(ValueError, match=message):
            check({"Ae": reference, "defect phonons": _run_dir(tmp_path / f"case{i}", structure, **tags)})

    # No ENCUT is the POTCARs' default, not 450 eV (this project's own displacement runs once ran at 274).
    bare = tmp_path / "bare"
    _run_dir(bare, structure)
    Incar({"ISPIN": 2}).write_file(bare / "INCAR")
    with pytest.raises(ValueError, match="defect phonons sets no ENCUT, so it ran at its POTCARs' default"):
        check({"Ae": reference, "defect phonons": bare})

    # Spin treatment: declared equivalent, and recorded; the excited statics are exempt by design.
    spin = _run_dir(tmp_path / "spin", structure, ISPIN=1)
    declared = check({"Ae": reference, "bulk phonons": spin}, spin_settings_equivalent=True)
    assert "ISPIN = 2 and ISPIN = 1" in declared["spin_differences_declared_equivalent"][0]
    check({"Ae": reference, "Ag_star": _run_dir(tmp_path / "Ag_star", structure, NUPDOWN=1)})

    # POTCARs, when both runs have one.
    for directory, titel in ((reference, "PAW_PBE Cd 06Sep2000"), (spin, "PAW_PBE Cd_sv_GW 05Dec2012")):
        (directory / "POTCAR").write_text(f"  TITEL  = {titel}\n End of Dataset\n  TITEL  = PAW_PBE Te 08Apr2002\n End of Dataset\n")
    with pytest.raises(ValueError, match="different POTCARs for Cd"):
        check({"Ae": reference, "bulk phonons": spin}, spin_settings_equivalent=True)
    with pytest.raises(FileNotFoundError, match="no INCAR or vasprun.xml"):
        check({"Ae": reference, "bulk phonons": tmp_path / "nowhere"})


def test_parse_checks_the_runs_it_combines_and_reports_s_against_size(tmp_path, capsys):
    """The real bulk CdTe runs were ISPIN = 1 and the transition's are
    ISPIN = 2: refused until declared. Then S for two target sizes."""
    bulk = Path(__file__).parent / "data" / "CdTe_bulk_IR"
    root = _setup_charge(tmp_path, "--phonons", "embedded", "--excited-structure", str(_small_relaxation(tmp_path)))
    _finish_charge(root, with_phonons=True)
    capsys.readouterr()
    # --e-zpl: springs near the defect and DFT elsewhere give a relaxation energy of about 1 eV in the
    # larger cells, above the real 1.02 eV line; the line is moved out of its way.
    common = ["pl", "parse", "--dir", str(root), "--model", "multid", "--zpl-width", "0.004", "--e-zpl", "5.0",
              "--bulk-phonons", str(bulk), "--radii", "3.0"]
    assert cli.main([*common, "--embed-atoms", "100"]) != 0
    assert "differ in spin treatment: ISPIN = 2 and ISPIN = 1" in capsys.readouterr().err
    assert cli.main([*common, "--embed-atoms", "60", "100", "--spin-settings-equivalent"]) == 0
    out = capsys.readouterr().out
    assert "Functional: PBE." in out and "not a prediction" in out and "declared equivalent" in out
    assert "S against the size of the phonon cell:" in out
    summary = json.loads((root / "pl_summary.json").read_text())
    sizes = summary["S_against_cell_size"]
    assert [row["atoms"] for row in sizes] == [63, 511] and [row["target"] for row in sizes] == [[1, 1, 1], [2, 2, 2]]
    assert summary["phonons"]["phonon_atoms"] == 511 and summary["multi_phonon"]["S_total"] == sizes[-1]["S_total"]
    assert set(summary["settings_of_the_runs_combined"]["runs"]) == {"Ae", "Ag_star", "defect phonons", "bulk phonons"}
    assert len(summary["settings_of_the_runs_combined"]["spin_differences_declared_equivalent"]) == 1

    # In the defect cell alone, the result says what it is.
    assert cli.main(["pl", "parse", "--dir", str(root), "--model", "multid", "--zpl-width", "0.004"]) == 0
    assert "note: S is that of the 63-atom defect cell alone" in capsys.readouterr().out
    # A phonon calculation at another cutoff than the statics is refused.
    disp = sorted((root / "phonons" / "phonon_displacements").glob("disp-*"))[0]  # the run the settings are read from
    incar = Incar.from_file(disp / "INCAR")
    incar["ENCUT"] = 300
    incar.write_file(disp / "INCAR")
    assert cli.main(["pl", "parse", "--dir", str(root), "--model", "multid", "--zpl-width", "0.004"]) != 0
    assert "different ENCUT: 450 and 300 eV" in capsys.readouterr().err


@pytest.mark.hybrid
def test_a_hybrid_source_does_not_mix_two_functionals(tmp_path, capsys):
    """doped's CdTe entries are HSE. doped drops hybrid tags from an INCAR,
    so the default route would subtract semilocal statics from HSE
    relaxation energies: refused, with the two ways out."""
    potcar = _potcar(tmp_path)
    base = ["pl", "setup", "--transition", "charge", "--from-json", str(THERMO), "--defect-entry", "v_Cd_-1",
            "--excited-entry", "v_Cd_0", "--ispin", "2", "--potcar", str(potcar)]
    assert cli.main([*base, "--output-dir", str(tmp_path / "a")]) != 0
    err = capsys.readouterr().err
    assert "hybrid functional" in err and "subtract energies of two functionals" in err and "--all-four" in err
    hybrid = ["--incar", "LHFCALC=True", "--incar", "HFSCREEN=0.2", "--incar", "AEXX=0.25"]
    assert cli.main([*base, *hybrid, "--output-dir", str(tmp_path / "b")]) != 0
    assert "Add --all-four" in capsys.readouterr().err

    assert cli.main([*base, *hybrid, "--all-four", "--output-dir", str(tmp_path / "c")]) == 0
    manifest = yaml.safe_load((tmp_path / "c" / "pl_manifest.yaml").read_text())
    assert "hybrid tags given by --incar" in manifest["provenance"]["level_of_theory"]
    for name in ("Ag", "Ag_star", "Ae_star", "Ae"):
        incar = Incar.from_file(tmp_path / "c" / name / "INCAR")
        assert incar["LHFCALC"] is True and incar["AEXX"] == 0.25

    assert cli.main([*base, "--all-four", "--allow-mixed-theory", "--output-dir", str(tmp_path / "d")]) == 0
    manifest = yaml.safe_load((tmp_path / "d" / "pl_manifest.yaml").read_text())
    assert "SEMILOCAL" in manifest["provenance"]["level_of_theory"]
    assert "LHFCALC" not in Incar.from_file(tmp_path / "d" / "Ag" / "INCAR")


def test_the_settings_of_an_ir_root_are_its_displacement_runs(tmp_path):
    """NFPP's irloc roots hold Born-charge donors at another NUPDOWN
    (born_from/) beside phonon_displacements/: the phonons' settings are the
    displacement runs', whatever sorts first (BlueBEAR, 2026-11-18)."""
    from doped_spectra.from_doped import defect_context, load_defect_entries

    structure = defect_context(load_defect_entries(THERMO)["v_Cd_-1"]).structure
    root = tmp_path / "irloc"
    _run_dir(root / "born_from", structure, ENCUT=300)
    _run_dir(root / "phonon_displacements" / "disp-001", structure)
    (root / "ir_manifest.yaml").write_text("schema_version: 1\n")
    assert pl_workflow.run_settings(root)["read_from"].endswith("disp-001")
    assert pl_workflow.run_settings(root)["encut_eV"] == 450
    empty = tmp_path / "empty"
    (empty / "phonon_displacements").mkdir(parents=True)
    (empty / "ir_manifest.yaml").write_text("schema_version: 1\n")
    _run_dir(empty / "born_from", structure)
    with pytest.raises(FileNotFoundError, match="none of its displacement runs"):
        pl_workflow.run_settings(empty)
