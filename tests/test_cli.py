"""Tests for doped_spectra.cli -- the single `spec` executable.

Deliberately does not shell out to the installed `spec` script (slow, and
depends on how the test environment was installed) -- every test calls
``cli.main(argv)`` directly, exactly what the installed console-script
entry point (``pyproject.toml``'s ``[project.scripts]``) does under the
hood.

Covers: argument parsing for every technique's setup/parse/plot
subcommands, --dry-run (never touches the real output directory -- the
whole point of the mechanism), --incar KEY=VALUE (including the --encut/
--ispin shortcuts), `spec info`, and non-zero exit codes for both
CLI-level errors (a bad flag combination) and errors from the underlying
Python API (a missing file) -- see cli.py's own docstring for why those
are deliberately two different exit codes.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

import pytest
from pymatgen.core import Lattice, Structure

from doped_spectra import cli

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cdte_contcar(tmp_path):
    structure = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    path = tmp_path / "CONTCAR"
    structure.to(filename=str(path), fmt="poscar")
    return path


@pytest.fixture
def vcd_contcar(tmp_path):
    """A defective (v_Cd) 2x2x2 supercell -- needed for nmr/xps's internal
    referencing, which (like tests/test_report.py's own fixture) needs
    more than one inequivalent site per species to have anything to
    reference against."""
    structure = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    structure.make_supercell([2, 2, 2])
    structure.remove_sites([0])
    path = tmp_path / "vCd_CONTCAR"
    structure.to(filename=str(path), fmt="poscar")
    return path


@pytest.fixture
def cdte_supercell_contcar(tmp_path):
    """The *pristine* 2x2x2 supercell matching ``vcd_contcar`` -- one site
    more (64 vs 63), so using one where the other belongs is detectable
    rather than silently plausible."""
    structure = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    structure.make_supercell([2, 2, 2])
    path = tmp_path / "bulk_CONTCAR"
    structure.to(filename=str(path), fmt="poscar")
    return path


def _assert_dir_empty_or_absent(path) -> None:
    assert not path.exists() or not any(path.iterdir())


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "technique",
    ["ir", "raman", "nmr", "xps", "xas", "xanes", "exafs", "optical", "photoemission", "tas", "pl"],
)
def test_every_technique_has_setup_parse_plot_stages(technique):
    parser = cli.build_parser()
    for stage in ("setup", "parse", "plot"):
        # --help exits 0 via SystemExit -- just checking the subcommand
        # exists and argparse doesn't choke building its help text.
        with pytest.raises(SystemExit) as excinfo:
            parser.parse_args([technique, stage, "--help"])
        assert excinfo.value.code == 0


def test_missing_technique_exits_nonzero():
    parser = cli.build_parser()
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["not-a-real-technique", "setup"])
    assert excinfo.value.code != 0


def test_missing_structure_flag_exits_nonzero(tmp_path):
    """``--structure`` stopped being ``required=True`` when
    ``--from-json`` became an alternative source for it, so the
    requirement moved from argparse into ``_setup_structure``.

    The user-visible contract is unchanged -- exit code 2 -- and this
    now tests that rather than which layer produced it. The message has
    to name both routes, since "structure is required" would be wrong
    advice for someone holding a doped JSON.
    """
    assert cli.main(["ir", "setup", "--output-dir", str(tmp_path)]) == 2


def test_missing_structure_message_names_both_routes(tmp_path, capsys):
    assert cli.main(["ir", "setup", "--output-dir", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "--structure" in err and "--from-json" in err


def test_report_requires_at_least_one_defect_flag():
    parser = cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["report", "--output-dir", "out"])  # no --defect at all


def test_report_parses_repeated_defect_and_bulk_flags():
    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "report",
            "--defect", "xps=defect/xps",
            "--defect", "nmr=defect/nmr",
            "--bulk", "xps=bulk/xps",
            "--output-dir", "out",
        ]
    )
    assert args.defect == ["xps=defect/xps", "nmr=defect/nmr"]
    assert args.bulk == ["xps=bulk/xps"]
    assert cli._parse_dir_map(args.defect, "--defect") == {"xps": "defect/xps", "nmr": "defect/nmr"}


# ---------------------------------------------------------------------------
# --incar KEY=VALUE / --encut / --ispin
# ---------------------------------------------------------------------------


def test_parse_incar_overrides_literal_eval():
    overrides = cli._parse_incar_overrides(["EDIFF=1e-6", "ISPIN=2", "LREAL=False", "SYSTEM=CdTe"])
    assert overrides == {"EDIFF": 1e-6, "ISPIN": 2, "LREAL": False, "SYSTEM": "CdTe"}


def test_parse_incar_overrides_uppercases_keys():
    assert cli._parse_incar_overrides(["ediff=1e-6"]) == {"EDIFF": 1e-6}


def test_parse_incar_overrides_rejects_missing_equals():
    with pytest.raises(cli.CLIError, match="KEY=VALUE"):
        cli._parse_incar_overrides(["EDIFF"])


def test_parse_incar_overrides_none_is_empty():
    assert cli._parse_incar_overrides(None) == {}


def test_incar_overrides_with_shortcuts_encut_ispin():
    parser = cli.build_parser()
    args = parser.parse_args(
        ["ir", "setup", "--structure", "x", "--encut", "500", "--ispin", "2", "--incar", "EDIFF=1e-6"]
    )
    overrides = cli._incar_overrides_with_shortcuts(args)
    assert overrides == {"EDIFF": 1e-6, "ENCUT": 500.0, "ISPIN": 2}


def test_explicit_incar_encut_wins_over_shortcut():
    parser = cli.build_parser()
    args = parser.parse_args(["ir", "setup", "--structure", "x", "--encut", "500", "--incar", "ENCUT=600"])
    assert cli._incar_overrides_with_shortcuts(args)["ENCUT"] == 600


# ---------------------------------------------------------------------------
# --kpoints
# ---------------------------------------------------------------------------


def test_parse_kpoints_gamma():
    kpoints = cli._parse_kpoints("gamma")
    assert kpoints.kpts == [(1, 1, 1)]


def test_parse_kpoints_mesh():
    kpoints = cli._parse_kpoints("4 4 4")
    assert kpoints.kpts == [(4, 4, 4)]


def test_parse_kpoints_rejects_garbage():
    with pytest.raises(cli.CLIError, match="--kpoints"):
        cli._parse_kpoints("not a kmesh")


# ---------------------------------------------------------------------------
# --dry-run -- one technique wired end-to-end (ir, the richest INCAR case:
# two distinct INCAR flavours, phonon vs. born_charges) plus a sweep over
# every technique's setup stage to check none of them ever touch the real
# output directory.
# ---------------------------------------------------------------------------


def test_ir_setup_dry_run_shows_both_incar_flavours_and_writes_nothing(cdte_contcar, tmp_path, capsys):
    output_dir = tmp_path / "ir_out"
    rc = cli.main(
        [
            "ir", "setup", "--structure", str(cdte_contcar), "--output-dir", str(output_dir),
            "--dry-run", "--incar", "EDIFF=1e-6", "--encut", "500",
        ]
    )
    assert rc == 0
    _assert_dir_empty_or_absent(output_dir)

    out = capsys.readouterr().out
    assert "DRY RUN" in out
    assert "phonon_displacements/disp-001/INCAR" in out
    assert "born_charges/INCAR" in out
    # The override must actually show up in the *phonon* INCAR shown, not
    # just be silently absent because the wrong INCAR flavour got printed
    # (see _print_dry_run_tree's own docstring for exactly this failure
    # mode with a single, first-found INCAR).
    assert "EDIFF = 1e-06" in out
    assert "ENCUT = 500.0" in out


def test_raman_setup_needs_a_completed_ir_dir_with_force_constants(cdte_contcar, tmp_path):
    # `spec ir setup` alone only writes *inputs* (no force constants
    # exist until VASP has actually run) -- raman setup needs frequencies/
    # eigendisplacements from ir.parse_force_sets, so this is expected to
    # fail with a specific, actionable message, not a CLI bug. A real
    # dry-run of raman's own setup would need a genuine completed force-
    # constant calculation, which needs real VASP vasprun.xml output this
    # test suite doesn't have a synthetic fixture for (see tests/test_ir.py
    # for the one place that does, via a real phonopy round trip).
    ir_dir = tmp_path / "ir"
    cli.main(["ir", "setup", "--structure", str(cdte_contcar), "--output-dir", str(ir_dir)])

    raman_out = tmp_path / "raman_out"
    rc = cli.main(
        [
            "raman", "setup", "--structure", str(cdte_contcar), "--ir-dir", str(ir_dir),
            "--output-dir", str(raman_out), "--dry-run",
        ]
    )
    assert rc == 1
    _assert_dir_empty_or_absent(raman_out)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_ir_parse_reads_a_dfpt_run(tmp_path, capsys):
    """A VASP IBRION=8 + LEPSILON directory, parsed directly: the eps_ion
    consistency check runs and is reported."""
    from test_ir import _dfpt_dir_from_real_fixture

    dfpt = _dfpt_dir_from_real_fixture(tmp_path)
    out = tmp_path / "ir.json"
    assert cli.main(["ir", "parse", "--dir", str(dfpt), "--output", str(out)]) == 0
    assert "eps_ion check (passed)" in capsys.readouterr().out
    assert json.loads(out.read_text())["metadata"]["mode_source"] == "dfpt"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_ir_parse_refuses_an_inconsistent_dfpt_run_unless_told(tmp_path, capsys):
    from test_ir import _dfpt_dir_from_real_fixture

    dfpt = _dfpt_dir_from_real_fixture(tmp_path, eps_ion_scale=1.5)
    args = ["ir", "parse", "--dir", str(dfpt), "--output", str(tmp_path / "ir.json")]
    assert cli.main(args) == 1
    assert "--no-eps-ion-check" in capsys.readouterr().err
    assert not (tmp_path / "ir.json").exists()
    assert cli.main([*args, "--no-eps-ion-check"]) == 0


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_raman_setup_takes_its_modes_from_a_dfpt_run(tmp_path, capsys):
    from test_ir import _dfpt_dir_from_real_fixture

    dfpt = _dfpt_dir_from_real_fixture(tmp_path)
    out = tmp_path / "raman"
    assert cli.main([
        "raman", "setup", "--structure", str(dfpt / "POSCAR"), "--ir-dir", str(dfpt),
        "--freq-min", "139", "--freq-max", "140", "--output-dir", str(out), "--dry-run", "--verbose",
    ]) == 0
    assert "Gamma-point modes available" in capsys.readouterr().out
    _assert_dir_empty_or_absent(out)


def test_ir_setup_displace_within_says_it_is_a_partial_hessian(cdte_supercell_contcar, tmp_path, capsys):
    out = tmp_path / "ir"
    assert cli.main([
        "ir", "setup", "--structure", str(cdte_supercell_contcar), "--displace-within", "3",
        "--defect-frac-coords", "0", "0", "0", "--output-dir", str(out),
    ]) == 0
    printed = capsys.readouterr().out
    assert "Partial Hessian: displacing the 5 atoms within 3 A" in printed
    assert "the other 59 stay fixed" in printed
    assert len(list((out / "phonon_displacements").iterdir())) == 30
    assert (out / "partial_hessian.yaml").exists()

    assert cli.main([
        "ir", "setup", "--structure", str(cdte_supercell_contcar), "--displace-within", "3",
        "--output-dir", str(tmp_path / "no_defect"),
    ]) == 2
    assert "--defect-frac-coords" in capsys.readouterr().err


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_ir_parse_and_raman_setup_from_a_partial_hessian(tmp_path, capsys):
    """Both say the frequencies are those of a partial Hessian, and the
    Raman manifest keeps where its modes came from."""
    from test_ir import _partial_dir

    out, _, _, real = _partial_dir(tmp_path, radius=3.0)
    spectrum_json = tmp_path / "ir.json"
    assert cli.main(["ir", "parse", "--dir", str(out), "--output", str(spectrum_json)]) == 0
    assert "Partial Hessian (5 atoms within 3 A displaced)" in capsys.readouterr().out
    assert json.loads(spectrum_json.read_text())["metadata"]["mode_source"] == "partial_hessian"

    raman = tmp_path / "raman"
    assert cli.main([
        "raman", "setup", "--structure", str(out / "born_charges" / "POSCAR"), "--ir-dir", str(out),
        "--freq-min", "50", "--output-dir", str(raman),
    ]) == 0
    assert "Modes from a partial Hessian" in capsys.readouterr().out
    manifest = yaml.safe_load((raman / "raman_manifest.yaml").read_text())
    assert manifest["provenance"]["mode_source"]["mode_source"] == "partial_hessian"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_ir_parse_and_raman_setup_with_a_bulk_filler(tmp_path, capsys):
    """--fill bulk --bulk-fc: a hybrid Hessian, said so on screen, in the
    spectrum's metadata and in the Raman manifest."""
    from test_ir import _partial_dir, _real_ir

    out, info, _, _ = _partial_dir(tmp_path, radius=3.0)
    bulk = _real_ir(tmp_path)
    spectrum_json = tmp_path / "ir.json"
    assert cli.main([
        "ir", "parse", "--dir", str(out), "--fill", "bulk", "--bulk-fc", str(bulk),
        "--output", str(spectrum_json),
    ]) == 0
    printed = capsys.readouterr().out
    assert "Hybrid Hessian (bulk filler, 5 atoms within 3 A displaced)" in printed
    assert "acoustic sum rule: self-terms corrected by up to" in printed
    assert "outermost displaced atom" in printed
    metadata = json.loads(spectrum_json.read_text())["metadata"]
    assert metadata["mode_source"] == "hybrid_hessian"
    assert metadata["hybrid_hessian"]["bulk"]["bulk_fc"] == str(bulk.resolve())

    raman = tmp_path / "raman"
    assert cli.main([
        "raman", "setup", "--structure", str(out / "born_charges" / "POSCAR"), "--ir-dir", str(out),
        "--fill", "bulk", "--bulk-fc", str(bulk), "--freq-min", "50", "--output-dir", str(raman),
    ]) == 0
    assert "Modes from a hybrid Hessian" in capsys.readouterr().out
    manifest = yaml.safe_load((raman / "raman_manifest.yaml").read_text())
    assert manifest["provenance"]["mode_source"]["mode_source"] == "hybrid_hessian"
    assert manifest["provenance"]["mode_source"]["hybrid_hessian"]["filler"] == "bulk"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_fill_flags_are_checked_before_any_parse(tmp_path, capsys):
    from test_ir import _partial_dir, _real_ir

    out, _, _, _ = _partial_dir(tmp_path, radius=3.0)
    bulk = _real_ir(tmp_path)
    parse = ["ir", "parse", "--dir", str(out), "--output", str(tmp_path / "ir.json")]
    assert cli.main([*parse, "--fill", "bulk"]) == 2
    assert "--fill bulk needs --bulk-fc DIR" in capsys.readouterr().err
    assert cli.main([*parse, "--bulk-fc", str(bulk)]) == 2
    assert "belong to --fill bulk" in capsys.readouterr().err
    assert cli.main([
        "ir", "parse", "--dir", str(bulk), "--fill", "bulk", "--bulk-fc", str(bulk),
        "--output", str(tmp_path / "bulk.json"),
    ]) == 2
    assert "is not one" in capsys.readouterr().err
    assert not (tmp_path / "ir.json").exists() and not (tmp_path / "bulk.json").exists()


def test_ir_setup_with_epsilon_writes_dielectric_statics(cdte_supercell_contcar, tmp_path, capsys):
    out = tmp_path / "ir"
    setup = ["ir", "setup", "--structure", str(cdte_supercell_contcar), "--displace-within", "3",
             "--defect-frac-coords", "0", "0", "0", "--with-epsilon"]
    # LCALCEPS at the default 0.01 A: written, with a warning that it was
    # 1.1 times the noise there (studies/2026-10-15_eps_displacement_noise)
    with pytest.warns(UserWarning, match="LCALCEPS at a displacement of 0.01 A"):
        assert cli.main([*setup, "--epsilon-method", "lcalceps", "--output-dir", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "also computes eps (lcalceps)" in printed and "EDIFF = 1e-06" in printed
    incar = (out / "phonon_displacements" / "disp-001" / "INCAR").read_text()
    assert "LCALCEPS = True" in incar and "NCORE = 1" in incar and "EDIFF = 1e-06" in incar
    assert "EDIFF = 1e-08" in (out / "born_charges" / "INCAR").read_text()
    provenance = yaml.safe_load((out / "partial_hessian.yaml").read_text())["provenance"]
    assert provenance["with_epsilon"] is True and provenance["epsilon_method"] == "lcalceps"
    assert provenance["ediff"] == pytest.approx(1e-6) and provenance["ediff_from"] == "the --with-epsilon default"

    # an EDIFF typed with --incar is the one written, on both steps
    tight = tmp_path / "tight"
    assert cli.main([*setup, "--incar", "EDIFF=1e-8", "--output-dir", str(tight)]) == 0
    assert "EDIFF = 1e-08" in capsys.readouterr().out
    assert "EDIFF = 1e-08" in (tight / "phonon_displacements" / "disp-001" / "INCAR").read_text()
    provenance = yaml.safe_load((tight / "partial_hessian.yaml").read_text())["provenance"]
    assert provenance["ediff"] == pytest.approx(1e-8) and provenance["ediff_from"] == "phonon_incar_settings"

    assert cli.main([
        "ir", "setup", "--structure", str(cdte_supercell_contcar), "--epsilon-method", "lcalceps",
        "--output-dir", str(tmp_path / "no"), "--dry-run",
    ]) == 2
    assert "give --with-epsilon too" in capsys.readouterr().err


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_raman_parse_from_the_ir_runs(tmp_path, capsys):
    """spec raman parse --ir-dir: every mode from atomic Raman tensors, or by
    projection, which lists what it cannot describe."""
    from _harmonic import finish_runs
    from test_atomic_raman import _bulk, _defect_run, _model, _primitive, _springs, _vacancy_dimer

    from doped_spectra import ir

    prim = _primitive()
    info = ir.generate_ir_calculation(prim, tmp_path / "prim", with_epsilon=True)
    finish_runs(info["displacement_dirs"], prim, _springs(prim), _model(prim))
    bulk = _bulk()
    info = ir.generate_ir_calculation(bulk, tmp_path / "bulk")
    finish_runs(info["displacement_dirs"], bulk, _springs(bulk))
    structure, dimer = _vacancy_dimer()
    defect, _ = _defect_run(tmp_path, structure, dimer, 5.0)
    common = ["raman", "parse", "--ir-dir", str(defect), "--fill", "bulk", "--bulk-fc", str(tmp_path / "bulk"),
              "--bulk-tensors", str(tmp_path / "prim")]

    out = tmp_path / "atomic.json"
    assert cli.main([*common, "--output", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "atomic Raman tensors" in printed and "Raman sum rule (passed)" in printed
    assert json.loads(out.read_text())["metadata"]["mode_source"] == "hybrid_hessian"

    out = tmp_path / "projected.json"
    assert cli.main([*common, "--projection", "--output", str(out)]) == 0
    assert "NOT DESCRIBED by the projection" in capsys.readouterr().out
    assert json.loads(out.read_text())["metadata"]["not_described"]

    assert cli.main(["raman", "parse", "--ir-dir", str(defect), "--projection"]) == 2
    assert "--projection needs --bulk-tensors" in capsys.readouterr().err
    assert cli.main(["raman", "parse", "--dir", str(defect), "--ir-dir", str(defect)]) == 2
    assert cli.main(["raman", "parse"]) == 2
    assert cli.main(["raman", "parse", "--dir", str(defect), "--projection"]) == 2
    assert "go with --ir-dir" in capsys.readouterr().err


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_raman_setup_epsilon_method_lcalceps(tmp_path, capsys):
    from test_ir import _dfpt_dir_from_real_fixture

    dfpt = _dfpt_dir_from_real_fixture(tmp_path)
    assert cli.main([
        "raman", "setup", "--structure", str(dfpt / "POSCAR"), "--ir-dir", str(dfpt),
        "--freq-min", "139", "--freq-max", "140", "--epsilon-method", "lcalceps",
        "--output-dir", str(tmp_path / "raman"), "--dry-run",
    ]) == 0
    out = capsys.readouterr().out
    assert "LCALCEPS = True" in out and "LEPSILON" not in out


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_raman_setup_refuses_modes_from_another_cell(cdte_contcar, tmp_path, capsys):
    from test_ir import _dfpt_dir_from_real_fixture

    dfpt = _dfpt_dir_from_real_fixture(tmp_path)
    assert cli.main([
        "raman", "setup", "--structure", str(cdte_contcar), "--ir-dir", str(dfpt),
        "--output-dir", str(tmp_path / "raman"), "--dry-run",
    ]) == 2
    assert "must be the same cell" in capsys.readouterr().err


def test_nmr_setup_dry_run(cdte_contcar, tmp_path, capsys):
    output_dir = tmp_path / "nmr_out"
    rc = cli.main(["nmr", "setup", "--structure", str(cdte_contcar), "--output-dir", str(output_dir), "--dry-run"])
    assert rc == 0
    _assert_dir_empty_or_absent(output_dir)
    assert "LCHIMAG" in capsys.readouterr().out


def test_xps_setup_dry_run(cdte_contcar, tmp_path):
    output_dir = tmp_path / "xps_out"
    rc = cli.main(
        [
            "xps", "setup", "--structure", str(cdte_contcar), "--output-dir", str(output_dir),
            "--defect-frac-coords", "0", "0", "0", "--dry-run",
        ]
    )
    assert rc == 0
    _assert_dir_empty_or_absent(output_dir)


def test_optical_setup_dry_run_with_explicit_gamma(cdte_contcar, tmp_path, capsys):
    # --nbands given explicitly: optical/photoemission's own resolve_
    # nbands needs either a --potcar (to estimate the neutral electron
    # count) or an explicit --nbands -- neither given is a real,
    # separately-tested error path (test_optical_setup_requires_nbands_
    # or_potcar below), not what this test is checking.
    #
    # --kpoints gamma given explicitly: it is required for this technique
    # (see test_optical_setup_requires_explicit_kpoints below). Gamma-only
    # is still permitted, it just has to be asked for.
    output_dir = tmp_path / "optical_out"
    with pytest.warns(UserWarning, match="single Gamma point"):
        rc = cli.main(
            [
                "optical", "setup", "--structure", str(cdte_contcar), "--output-dir", str(output_dir),
                "--kpoints", "gamma", "--nbands", "100", "--dry-run",
            ]
        )
    assert rc == 0
    _assert_dir_empty_or_absent(output_dir)
    assert "LOPTICS" in capsys.readouterr().out


def test_optical_setup_requires_nbands_or_potcar(cdte_contcar, tmp_path):
    rc = cli.main(
        [
            "optical", "setup", "--structure", str(cdte_contcar),
            "--output-dir", str(tmp_path / "out"), "--kpoints", "4 4 4", "--dry-run",
        ]
    )
    assert rc == 1


def test_photoemission_setup_dry_run(cdte_contcar, tmp_path):
    output_dir = tmp_path / "pdos_out"
    rc = cli.main(
        [
            "photoemission", "setup", "--structure", str(cdte_contcar), "--output-dir", str(output_dir),
            "--kpoints", "4 4 4", "--nbands", "100", "--dry-run",
        ]
    )
    assert rc == 0
    _assert_dir_empty_or_absent(output_dir)


def test_photoemission_parse_forwards_xmin_xmax_and_broadening(tmp_path, monkeypatch):
    """Regression: ``photoemission_spectrum`` accepts ``xmin``/``xmax``, and
    its own semi-core-DOS warning explicitly tells the user to "pass an
    explicit xmin ... to silence this warning" -- but `spec photoemission
    parse` never forwarded them, leaving that diagnostic actionable from
    the Python API but not from the CLI. Same check for ``gaussian``/
    ``lorentzian``, forwarded alongside them. Monkeypatches ``photoemission_
    spectrum`` itself rather than requiring a real vasprun.xml: this test is
    about argument *forwarding*, not photoemission's own parsing logic
    (covered by test_photoemission.py).
    """
    from doped_spectra import photoemission
    from doped_spectra.core import Spectrum

    captured = {}

    def _fake_spectrum(vasprun_path, **kwargs):
        captured["vasprun_path"] = vasprun_path
        captured.update(kwargs)
        return Spectrum(positions=[0.0], intensities=[1.0], kind="photoemission", units="eV", is_stick=False)

    monkeypatch.setattr(photoemission, "photoemission_spectrum", _fake_spectrum)

    rc = cli.main(
        [
            "photoemission", "parse", "--dir", str(tmp_path),
            "--xmin", "-8", "--xmax", "2", "--gaussian", "none", "--lorentzian", "0.15",
            "--output", str(tmp_path / "out.json"),
        ]
    )
    assert rc == 0
    assert captured["xmin"] == -8.0
    assert captured["xmax"] == 2.0
    assert captured["gaussian"] is None
    assert captured["lorentzian"] == 0.15
    assert captured["spin_resolved"] is False

    assert cli.main(["photoemission", "parse", "--dir", str(tmp_path), "--spin-resolved",
                     "--output", str(tmp_path / "out.json")]) == 0
    assert captured["spin_resolved"] is True


@pytest.mark.parametrize("technique", ["optical", "photoemission"])
def test_setup_requires_explicit_kpoints(technique, cdte_contcar, tmp_path):
    """``generate_optical_calculation``/``generate_pdos_calculation`` both
    make ``kpoints`` a required argument with **no Gamma-only default**,
    because a dielectric function/DOS converges far more slowly with
    k-point density than a total energy does -- their module docstrings call
    this package's usual Gamma-only default "wrong, not just imprecise" here.

    Regression: the CLI supplied ``--kpoints gamma`` as a default anyway, so
    ``spec optical setup --structure S --potcar P`` silently wrote a
    Gamma-only KPOINTS and produced a junk dielectric function, with the
    user never having chosen it.
    """
    args = [technique, "setup", "--structure", str(cdte_contcar),
            "--output-dir", str(tmp_path / "out"), "--nbands", "100", "--dry-run"]
    if technique == "optical":
        # Conditional on backend: GPAW supplies its mesh via calculator JSON.
        assert cli.main(args) == 2
        assert not (tmp_path / "out").exists()
        return
    with pytest.raises(SystemExit) as excinfo:
        cli.main(args)
    assert excinfo.value.code != 0


@pytest.mark.parametrize("technique", ["ir", "raman", "nmr", "xps", "xas", "pl"])
def test_other_techniques_keep_the_gamma_default(technique):
    """The requirement is deliberately scoped to the two techniques whose
    generators demand it -- IR/Raman/NMR/XPS/XAS default to Gamma-only on
    purpose (appropriate for the large supercells they target), so they must
    keep working without --kpoints."""
    parser = cli.build_parser()
    argv = [technique, "setup", "--structure", "S"]
    if technique == "xas":
        argv += ["--absorber-species", "Te"]
    if technique == "raman":
        argv += ["--ir-dir", "ir"]
    if technique == "pl":
        argv = ["pl", "setup", "--ground-structure", "S", "--excited-structure", "S"]
    args = parser.parse_args(argv)
    if technique != "pl":  # pl setup has no --kpoints flag of its own
        # Untyped until setup resolves it: Gamma-only on the file route, the
        # source calculation's mesh with --from-json (_resolve_kpoints).
        assert args.kpoints is None and args._kpoints_fallback == "gamma"
        cli._resolve_kpoints(args, None, technique)
        assert args.kpoints == "gamma"


def test_optical_gamma_only_warns_even_when_asked_for(cdte_contcar, tmp_path):
    """Requiring --kpoints stops Gamma-only being *inherited*; the warning
    covers it being *chosen*. generate_pdos_calculation already warned here;
    generate_optical_calculation -- the case its own docstring calls "wrong,
    not just imprecise" -- was silent.
    """
    with pytest.warns(UserWarning, match="Gamma-only LOPTICS dielectric"):
        rc = cli.main(
            [
                "optical", "setup", "--structure", str(cdte_contcar),
                "--output-dir", str(tmp_path / "out"), "--kpoints", "gamma",
                "--nbands", "100", "--dry-run",
            ]
        )
    assert rc == 0


def test_optical_real_mesh_does_not_warn(cdte_contcar, tmp_path, recwarn):
    rc = cli.main(
        [
            "optical", "setup", "--structure", str(cdte_contcar),
            "--output-dir", str(tmp_path / "out"), "--kpoints", "4 4 4",
            "--nbands", "100", "--dry-run",
        ]
    )
    assert rc == 0
    assert [w for w in recwarn.list if "Gamma point" in str(w.message)] == []


def test_xas_setup_dry_run_requires_potcar(cdte_contcar, tmp_path):
    rc = cli.main(
        [
            "xas", "setup", "--structure", str(cdte_contcar), "--absorber-species", "Te",
            "--output-dir", str(tmp_path / "xas_out"), "--dry-run",
        ]
    )
    assert rc == 2  # CLIError: xas needs --potcar even to dry-run (splits the absorber out of it)


def test_xas_setup_feff_backend_dry_run(cdte_contcar, tmp_path, capsys):
    """--backend feff needs no --potcar at all (FEFF builds its own
    potentials), and the dry run shows FEFF's own card block the way it
    shows an INCAR for the VASP backend."""
    output_dir = tmp_path / "feff_out"
    rc = cli.main(
        [
            "xas", "setup", "--structure", str(cdte_contcar), "--absorber-species", "Te",
            "--backend", "feff", "--cluster-radius", "5.0", "--corehole", "RPA",
            "--output-dir", str(output_dir), "--dry-run",
        ]
    )
    assert rc == 0
    _assert_dir_empty_or_absent(output_dir)

    out = capsys.readouterr().out
    assert "feff.inp" in out
    assert "COREHOLE RPA" in out  # the physical choice is visible in the dry run
    assert "INCAR" not in out  # ... and no VASP inputs are written at all


def test_xas_setup_feff_backend_rejects_vasp_only_flags(cdte_contcar, tmp_path):
    rc = cli.main(
        [
            "xas", "setup", "--structure", str(cdte_contcar), "--absorber-species", "Te",
            "--backend", "feff", "--potcar", str(cdte_contcar),
            "--output-dir", str(tmp_path / "out"), "--dry-run",
        ]
    )
    assert rc == 2  # CLIError, not a silently ignored flag


def test_xas_setup_vasp_backend_rejects_feff_only_flags(cdte_contcar, tmp_path):
    rc = cli.main(
        [
            "xas", "setup", "--structure", str(cdte_contcar), "--absorber-species", "Te",
            "--potcar", str(cdte_contcar), "--cluster-radius", "5.0",
            "--output-dir", str(tmp_path / "out"), "--dry-run",
        ]
    )
    assert rc == 2


def test_xas_parse_has_no_backend_flag(cdte_contcar):
    """The backend is recorded in the manifest, so `parse` reads it back
    rather than taking a flag that could contradict the directory."""
    parser = cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["xas", "parse", "--dir", "somewhere", "--backend", "feff"])


def test_pl_setup_dry_run(cdte_contcar, tmp_path):
    output_dir = tmp_path / "pl_out"
    rc = cli.main(
        [
            "pl", "setup", "--ground-structure", str(cdte_contcar), "--excited-structure", str(cdte_contcar),
            "--output-dir", str(output_dir), "--dry-run",
        ]
    )
    assert rc == 0
    _assert_dir_empty_or_absent(output_dir)


def test_pl_parse_forwards_n_max_xmin_xmax_and_broadening(tmp_path, monkeypatch):
    """Regression: ``pl_spectrum`` raises ``ValueError("Resolved xmin ...
    >= xmax ... -- check E_ZPL/effective_frequency_eV/n_max")`` when its
    auto-derived window collapses, but `spec pl parse` never exposed
    ``n_max``/``xmin``/``xmax`` (or ``gaussian_fwhm_eV``/``npoints``) to let
    a user actually act on that message. Monkeypatches ``parse_cc_
    calculation``/``pl_spectrum`` themselves rather than requiring a real
    completed calculation directory: this test is about argument
    *forwarding*, not the configuration-coordinate fitting logic (covered
    by test_photoluminescence.py).
    """
    from doped_spectra import photoluminescence as pl
    from doped_spectra.core import Spectrum

    fake_cc_result = {
        "ground": {"effective_frequency_eV": 0.02, "anharmonic": False},
        "excited": {"effective_frequency_eV": 0.02, "anharmonic": False},
        "delta_Q_amu_sqrt_angstrom": 1.0,
        "E_ZPL_from_PES_eV": 1.5,
    }
    captured = {}

    def _fake_pl_spectrum(e_zpl, huang_rhys, effective_frequency_eV, **kwargs):
        captured.update(kwargs)
        return Spectrum(positions=[0.0], intensities=[1.0], kind="pl", units="eV", is_stick=False)

    monkeypatch.setattr(pl, "parse_cc_calculation", lambda *a, **k: fake_cc_result)
    monkeypatch.setattr(pl, "pl_spectrum", _fake_pl_spectrum)
    (tmp_path / "cc_manifest.yaml").write_text("")  # what says this directory is a sampled path

    rc = cli.main(
        [
            "pl", "parse", "--dir", str(tmp_path),
            "--n-max", "50", "--xmin", "-1", "--xmax", "5", "--gaussian-fwhm", "0.05", "--npoints", "500",
            "--output", str(tmp_path / "out.json"),
        ]
    )
    assert rc == 0
    assert captured["n_max"] == 50
    assert captured["xmin"] == -1.0
    assert captured["xmax"] == 5.0
    assert captured["gaussian_fwhm_eV"] == 0.05
    assert captured["npoints"] == 500


# ---------------------------------------------------------------------------
# spec info
# ---------------------------------------------------------------------------


def test_info_command_exits_zero_and_names_every_extra(capsys):
    rc = cli.main(["info"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "doped-spectra" in out
    assert "phonopy" in out
    assert "galore" in out
    assert "pip install" in out


# ---------------------------------------------------------------------------
# Exit codes
# ---------------------------------------------------------------------------


def test_missing_structure_file_exits_one(tmp_path):
    rc = cli.main(["ir", "setup", "--structure", str(tmp_path / "does_not_exist.vasp")])
    assert rc == 1


def test_bad_kpoints_spec_exits_two(cdte_contcar):
    rc = cli.main(["ir", "setup", "--structure", str(cdte_contcar), "--kpoints", "garbage"])
    assert rc == 2


def test_nmr_parse_without_reference_or_defect_coords_exits_two(cdte_contcar, tmp_path, capsys):
    """A shielding calculation still needs one of the two, with the same
    message as before. The check now runs after parsing (only the parse
    can say whether there is a shielding at all -- see the EFG-only tests
    below), so the OUTCAR has to be a readable one for it to be reached."""
    output_dir = tmp_path / "nmr_out"
    cli.main(["nmr", "setup", "--structure", str(cdte_contcar), "--output-dir", str(output_dir)])
    _write_fake_lchimag_outcar(output_dir / "OUTCAR", len(Structure.from_file(cdte_contcar)))
    capsys.readouterr()
    rc = cli.main(["nmr", "parse", "--dir", str(output_dir)])  # no --defect-frac-coords, no --reference
    assert rc == 2
    assert (
        "nmr parse needs either --defect-frac-coords (internal referencing) or "
        "--reference (a bulk directory)"
    ) in capsys.readouterr().err
    assert not (output_dir / "nmr_spectrum.json").exists()


def test_argparse_usage_error_exits_via_system_exit():
    """argparse's own SystemExit contract, on a flag that is still
    argparse-required.

    Was ``ir setup`` without ``--structure``; that is no longer an
    argparse error (``--from-json`` can supply it instead), so this uses
    ``photoemission setup`` without ``--kpoints``, which genuinely has no
    default -- see _add_common_setup_args' kpoints_required.
    """
    with pytest.raises(SystemExit) as excinfo:
        cli.build_parser().parse_args(["photoemission", "setup", "--structure", "CONTCAR"])
    assert excinfo.value.code == 2


# ---------------------------------------------------------------------------
# End-to-end: xps setup -> (synthetic OUTCAR) -> parse -> plot, via the CLI
# only, mirroring tests/test_report.py's own synthetic-OUTCAR strategy.
# ---------------------------------------------------------------------------


def _write_fake_xps_outcar(path, natoms: int, eigenvalue: float = -11.9) -> None:
    header = (
        " vasp.6.4.0 complex\n\n executed on             LinuxIFC date 2024.01.01\n\n"
        " number of bands    NBANDS=     64\n\n total plane-waves  NPLWV =     100000\n\n"
        " IBRION =     -1\n\n"
        f"   number of dos      NEDOS =    301   number of ions     NIONS =      {natoms}\n"
    )
    lines = [" the core state eigenenergies are"]
    for i in range(1, natoms + 1):
        lines.append(f"      {i}- 3d   {eigenvalue:.4f}")
    lines.append(" E-fermi :   0.1302     XC(G=0):  -7.9677    alpha+bet : -5.0607")
    path.write_text(header + "\n".join(lines) + "\n")


def _charge_header(natoms: int, cd: int, te: int, nelect: float) -> str:
    """The OUTCAR header lines charge.charge_from_outcar reads."""
    return (
        f"   NELECT =     {nelect:.4f}    total number of electrons\n"
        f"   ions per type =              {cd}  {te}\n"
        "   ZVAL   =  12.00  6.00\n"
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_xps_parse_alignment_is_applied_and_recorded(vcd_contcar, tmp_path):
    output_dir = tmp_path / "xps_out"
    bulk_dir = tmp_path / "bulk_xps"
    structure = Structure.from_file(str(vcd_contcar))
    for d in (output_dir, bulk_dir):
        assert cli.main([
            "xps", "setup", "--structure", str(vcd_contcar), "--output-dir", str(d),
        ]) == 0
        _write_fake_xps_outcar(d / "OUTCAR", len(structure))

    plain = tmp_path / "plain.json"
    shifted = tmp_path / "shifted.json"
    common = ["xps", "parse", "--dir", str(output_dir), "--reference", str(bulk_dir)]
    assert cli.main([*common, "--output", str(plain)]) == 0
    assert cli.main([*common, "--alignment", "-0.25", "--output", str(shifted)]) == 0

    plain_data = json.loads(plain.read_text())
    shifted_data = json.loads(shifted.read_text())

    assert "alignment_shift_eV" not in plain_data["metadata"]
    assert shifted_data["metadata"]["alignment_shift_eV"] == pytest.approx(-0.25)
    assert shifted_data["metadata"]["alignment_method"] == "manual"
    assert shifted_data["metadata"]["aligned"] is True
    # The shift is applied to result's binding energies before referencing,
    # and the reference is a separate calculation -- so every shift moves.
    for before, after in zip(plain_data["positions"], shifted_data["positions"]):
        assert after == pytest.approx(before - 0.25)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_xps_rows_output_carries_the_alignment(vcd_contcar, tmp_path):
    """The distance table holds the spectrum's shifts, so an alignment
    moves both. Regression: the rows were built without it, and a charged
    cell's table sat C away from its own spectrum."""
    output_dir = tmp_path / "xps_out"
    bulk_dir = tmp_path / "bulk_xps"
    structure = Structure.from_file(str(vcd_contcar))
    for d in (output_dir, bulk_dir):
        assert cli.main([
            "xps", "setup", "--structure", str(vcd_contcar), "--output-dir", str(d),
        ]) == 0
        _write_fake_xps_outcar(d / "OUTCAR", len(structure))

    common = ["xps", "parse", "--dir", str(output_dir), "--reference", str(bulk_dir),
              "--structure", str(vcd_contcar), "--defect-frac-coords", "0", "0", "0"]
    tables, spectra = {}, {}
    for value in ("0", "-0.25"):
        spectra[value], tables[value] = tmp_path / f"spectrum_{value}.json", tmp_path / f"rows_{value}.json"
        assert cli.main([*common, "--alignment", value, "--output", str(spectra[value]),
                         "--rows-output", str(tables[value])]) == 0

    plain, shifted = (json.loads(tables[v].read_text()) for v in ("0", "-0.25"))
    assert len(plain) == len(shifted) > 0
    for before, after in zip(plain, shifted):
        assert after["site_index"] == before["site_index"]
        assert after["shift_eV"] == pytest.approx(before["shift_eV"] - 0.25)
    # And the table's shifts are the spectrum's.
    spectrum = json.loads(spectra["-0.25"].read_text())
    assert sorted(row["shift_eV"] for row in shifted) == pytest.approx(sorted(spectrum["positions"]))


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_xps_parse_skips_a_dopant_the_reference_lacks(cdte_supercell_contcar, tmp_path):
    """Zn_Cd against bulk CdTe: Zn has no reference, so it is left out and
    recorded, and the Cd and Te sites are referenced as usual."""
    bulk = Structure.from_file(str(cdte_supercell_contcar))
    doped = bulk.copy()
    doped.replace(0, "Zn")
    doped_contcar = tmp_path / "Zn_Cd_CONTCAR"
    doped.to(filename=str(doped_contcar), fmt="poscar")

    for contcar, d in ((doped_contcar, tmp_path / "doped"), (cdte_supercell_contcar, tmp_path / "bulk")):
        assert cli.main(["xps", "setup", "--structure", str(contcar), "--output-dir", str(d)]) == 0
        _write_fake_xps_outcar(d / "OUTCAR", len(bulk))

    out = tmp_path / "xps.json"
    assert cli.main([
        "xps", "parse", "--dir", str(tmp_path / "doped"), "--reference", str(tmp_path / "bulk"),
        "--alignment", "0", "--output", str(out),
    ]) == 0
    data = json.loads(out.read_text())
    assert data["metadata"]["unreferenced_species"] == {"3d": ["Zn"]}
    # One entry per inequivalent site, weighted by multiplicity: every
    # atom but the Zn.
    assert sum(data["intensities"]) == len(bulk) - 1


def _hand_built_xps_dir(contcar, d):
    """A calculation directory prepared outside 'spec xps setup': its own
    POSCAR and OUTCAR, no manifest."""
    structure = Structure.from_file(str(contcar))
    d.mkdir()
    structure.to(filename=str(d / "POSCAR"), fmt="poscar")
    (d / "INCAR").write_text("ICORELEVEL = 1\n")
    _write_fake_xps_outcar(d / "OUTCAR", len(structure))
    return d


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_manifest_stage_makes_a_hand_built_directory_parseable(vcd_contcar, tmp_path, capsys):
    d = _hand_built_xps_dir(vcd_contcar, tmp_path / "bulk_by_hand")
    args = ["xps", "parse", "--dir", str(d), "--defect-frac-coords", "0", "0", "0",
            "--output", str(tmp_path / "x.json")]
    assert cli.main(args) == 1
    assert "xps_manifest.yaml" in capsys.readouterr().err

    before = sorted(p.name for p in d.iterdir())
    assert cli.main(["xps", "manifest", "--dir", str(d)]) == 0
    # Only the manifest is added: the INCAR and the rest stay the user's.
    assert sorted(p.name for p in d.iterdir()) == sorted(before + ["xps_manifest.yaml"])
    assert (d / "INCAR").read_text() == "ICORELEVEL = 1\n"
    assert cli.main(args) == 0


def test_manifest_stage_records_setup_only_flags(cdte_contcar, tmp_path):
    """The paramagnetic parse needs the magnetic order, which only setup's
    manifest records."""
    d = tmp_path / "nmr_by_hand"
    d.mkdir()
    Structure.from_file(str(cdte_contcar)).to(filename=str(d / "POSCAR"), fmt="poscar")
    assert cli.main([
        "nmr", "manifest", "--dir", str(d), "--calc-type", "hyperfine", "--magnetic-order", "FM",
    ]) == 0
    provenance = yaml.safe_load((d / "nmr_manifest.yaml").read_text())["provenance"]
    assert provenance["calc_type"] == "hyperfine"
    assert provenance["magnetic_order"] == "FM"
    assert not (d / "INCAR").exists()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_manifest_stage_refusals(vcd_contcar, cdte_supercell_contcar, tmp_path, capsys):
    d = _hand_built_xps_dir(vcd_contcar, tmp_path / "by_hand")

    # A structure other than the POSCAR parse will check against.
    assert cli.main(["xps", "manifest", "--dir", str(d), "--structure", str(cdte_supercell_contcar)]) == 2
    assert "not the one in" in capsys.readouterr().err

    # An existing manifest is only replaced on request.
    assert cli.main(["xps", "manifest", "--dir", str(d)]) == 0
    assert cli.main(["xps", "manifest", "--dir", str(d)]) == 2
    assert "--force" in capsys.readouterr().err
    assert cli.main(["xps", "manifest", "--dir", str(d), "--force"]) == 0

    # Per-site layouts must exist under the names setup would use.
    feff = tmp_path / "feff_by_hand"
    feff.mkdir()
    Structure.from_file(str(vcd_contcar)).to(filename=str(feff / "POSCAR"), fmt="poscar")
    assert cli.main([
        "xanes", "manifest", "--dir", str(feff), "--absorber-species", "Te",
        "--defect-frac-coords", "0", "0", "0", "--max-radius", "6",
    ]) == 2
    assert "site-" in capsys.readouterr().err
    assert not (feff / "xas_manifest.yaml").exists()


def test_manifest_stage_dry_run_writes_nothing(vcd_contcar, tmp_path, capsys):
    d = _hand_built_xps_dir(vcd_contcar, tmp_path / "by_hand")
    assert cli.main(["xps", "manifest", "--dir", str(d), "--dry-run"]) == 0
    assert "poscar_sha256" in capsys.readouterr().out
    assert not (d / "xps_manifest.yaml").exists()


def test_setup_is_unchanged_by_the_manifest_stage():
    """The manifest parser is built from a copy of setup's: its changed
    --dry-run must not reach setup's."""
    args = cli.build_parser().parse_args(["xps", "setup", "--structure", "x", "--dry-run"])
    assert args.dry_run is True and args.func is cli._cmd_xps_setup


def _write_fake_levels_outcar(path, species: list[str], levels: dict[str, list[str]]) -> None:
    """A fake ICORELEVEL=1 OUTCAR whose atoms report different levels by
    species, one line per atom as VASP prints them."""
    header = (
        " vasp.6.4.0 complex\n\n executed on             LinuxIFC date 2024.01.01\n\n"
        " number of bands    NBANDS=     64\n\n total plane-waves  NPLWV =     100000\n\n"
        " IBRION =     -1\n\n"
        f"   number of dos      NEDOS =    301   number of ions     NIONS =      {len(species)}\n"
    )
    lines = [" the core state eigenenergies are"]
    for i, sp in enumerate(species, start=1):
        lines.append(f"      {i}- " + "  ".join(f"{level}  -11.9000" for level in levels[sp]))
    lines.append(" E-fermi :   0.1302     XC(G=0):  -7.9677    alpha+bet : -5.0607")
    path.write_text(header + "\n".join(lines) + "\n")


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_xps_parse_drops_a_level_only_the_dopant_has(cdte_supercell_contcar, tmp_path):
    """Nb_Cd with a 3d level no host atom reports: the parse used to stop
    with "No reference sites with level '3d' available"."""
    bulk = Structure.from_file(str(cdte_supercell_contcar))
    doped = bulk.copy()
    doped.replace(0, "Nb")
    doped_contcar = tmp_path / "Nb_Cd_CONTCAR"
    doped.to(filename=str(doped_contcar), fmt="poscar")
    levels = {"Cd": ["4d"], "Te": ["4d"], "Nb": ["3d"]}

    for contcar, d in ((doped_contcar, tmp_path / "doped"), (cdte_supercell_contcar, tmp_path / "bulk")):
        assert cli.main(["xps", "setup", "--structure", str(contcar), "--output-dir", str(d)]) == 0
        written = Structure.from_file(str(d / "POSCAR"))
        _write_fake_levels_outcar(d / "OUTCAR", [s.specie.symbol for s in written], levels)

    out = tmp_path / "xps.json"
    assert cli.main([
        "xps", "parse", "--dir", str(tmp_path / "doped"), "--reference", str(tmp_path / "bulk"),
        "--alignment", "0", "--output", str(out),
    ]) == 0
    data = json.loads(out.read_text())
    assert data["metadata"]["unreferenced_species"] == {"3d": ["Nb"]}
    assert sum(data["intensities"]) == len(bulk) - 1


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_xps_parse_keeps_a_dopant_with_its_binding_energy(cdte_supercell_contcar, tmp_path, capsys):
    """N10. Nb_Cd against bulk CdTe: Nb has no reference, so no shift, but
    its site survives the parse, in the spectrum's metadata and in the
    distance table, with its binding energy (minus the eigenvalue, 191.59
    eV as NFPP's Nb 3d), aligned by the cell's alignment too, and flagged
    unreferenced. The warning said they were kept; they were dropped."""
    bulk = Structure.from_file(str(cdte_supercell_contcar))
    doped = bulk.copy()
    doped.replace(0, "Nb")
    doped_contcar = tmp_path / "Nb_Cd_CONTCAR"
    doped.to(filename=str(doped_contcar), fmt="poscar")
    values = {"Cd": "4d  -11.9000", "Te": "4d  -40.0000", "Nb": "3d  -191.5900  4p  -30.1000"}
    for contcar, d in ((doped_contcar, tmp_path / "doped"), (cdte_supercell_contcar, tmp_path / "bulk")):
        assert cli.main(["xps", "setup", "--structure", str(contcar), "--output-dir", str(d)]) == 0
        written = Structure.from_file(str(d / "POSCAR"))
        header = (" vasp.6.4.0 complex\n\n executed on             LinuxIFC date 2024.01.01\n\n"
                  " number of bands    NBANDS=     64\n\n total plane-waves  NPLWV =     100000\n\n"
                  " IBRION =     -1\n\n"
                  f"   number of dos      NEDOS =    301   number of ions     NIONS =      {len(written)}\n")
        lines = [" the core state eigenenergies are"] + [
            f"      {i}- {values[s.specie.symbol]}" for i, s in enumerate(written, start=1)]
        lines.append(" E-fermi :   0.1302     XC(G=0):  -7.9677    alpha+bet : -5.0607")
        (d / "OUTCAR").write_text(header + "\n".join(lines) + "\n")
    nb = next(i for i, s in enumerate(Structure.from_file(str(tmp_path / "doped" / "POSCAR")))
              if s.specie.symbol == "Nb")
    frac = [float(x) for x in Structure.from_file(str(tmp_path / "doped" / "POSCAR"))[nb].frac_coords]

    out, rows_path = tmp_path / "xps.json", tmp_path / "rows.json"
    assert cli.main([
        "xps", "parse", "--dir", str(tmp_path / "doped"), "--reference", str(tmp_path / "bulk"),
        "--alignment", "0.1", "--output", str(out), "--rows-output", str(rows_path),
        "--defect-frac-coords", *map(str, frac),
    ]) == 0
    # One Nb site at two levels: one site, two (site, level) binding energies.
    printed = capsys.readouterr().out
    assert "; 1 unreferenced site(s) (Nb at 3d, 4p: 2 (site, level) binding energies) kept" in printed
    data = json.loads(out.read_text())
    assert data["metadata"]["unreferenced_species"] == {"3d": ["Nb"], "4p": ["Nb"]}
    kept = {site["level"]: site for site in data["metadata"]["unreferenced_sites"]}
    assert kept["3d"] == {"site_index": nb, "species": "Nb", "level": "3d", "multiplicity": 1,
                          "binding_energy_eV": pytest.approx(191.59), "referenced": False,
                          "aligned_binding_energy_eV": pytest.approx(191.69)}
    assert kept["4p"]["binding_energy_eV"] == pytest.approx(30.1)
    # The host's sites are referenced as before: every atom but the Nb.
    assert sum(data["intensities"]) == len(bulk) - 1

    rows = json.loads(rows_path.read_text())
    dopant = [row for row in rows if row["species"] == "Nb"]
    assert {row["level"] for row in dopant} == {"3d", "4p"}
    for row in dopant:
        assert row["referenced"] is False and row["shift_eV"] is None
        assert row["distance_ang"] == pytest.approx(0.0, abs=1e-6)
    assert next(r for r in dopant if r["level"] == "3d")["binding_energy_eV"] == pytest.approx(191.59)
    assert all("shift_eV" in row and row.get("referenced", True) for row in rows if row["species"] != "Nb")
    # The table still plots: the dopant has no shift to plot.
    figure = tmp_path / "distance.png"
    assert cli.main(["xps", "plot", "--mode", "distance", "--input", str(rows_path), "--output", str(figure)]) == 0


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_xps_parse_refuses_a_reference_with_none_of_the_species(cdte_supercell_contcar, tmp_path, capsys):
    """Skipping a dopant is fine; a reference sharing no species at all is
    the wrong reference, and an empty spectrum would hide that."""
    cdte = Structure.from_file(str(cdte_supercell_contcar))
    znse = cdte.copy()
    znse.replace_species({"Cd": "Zn", "Te": "Se"})
    znse_contcar = tmp_path / "ZnSe_CONTCAR"
    znse.to(filename=str(znse_contcar), fmt="poscar")
    for contcar, d in ((cdte_supercell_contcar, tmp_path / "cdte"), (znse_contcar, tmp_path / "znse")):
        assert cli.main(["xps", "setup", "--structure", str(contcar), "--output-dir", str(d)]) == 0
        _write_fake_xps_outcar(d / "OUTCAR", len(cdte))

    assert cli.main([
        "xps", "parse", "--dir", str(tmp_path / "cdte"), "--reference", str(tmp_path / "znse"),
        "--alignment", "0", "--output", str(tmp_path / "x.json"),
    ]) == 2
    assert "No site could be referenced" in capsys.readouterr().err
    assert not (tmp_path / "x.json").exists()


def test_xps_parse_refuses_a_charged_cell_without_an_alignment(vcd_contcar, tmp_path):
    """The refusal the charge unlocks at parse time: --reference compares
    two supercells, and on a charged one the offset is of order a volt."""
    output_dir = tmp_path / "xps_out"
    bulk_dir = tmp_path / "bulk_xps"
    structure = Structure.from_file(str(vcd_contcar))
    n_cd = sum(1 for s in structure if s.specie.symbol == "Cd")
    n_te = len(structure) - n_cd
    neutral = 12 * n_cd + 6 * n_te

    for d in (output_dir, bulk_dir):
        assert cli.main([
            "xps", "setup", "--structure", str(vcd_contcar), "--output-dir", str(d),
        ]) == 0
        _write_fake_xps_outcar(d / "OUTCAR", len(structure))

    # Two extra electrons: a q = -2 cell.
    outcar = output_dir / "OUTCAR"
    outcar.write_text(_charge_header(len(structure), n_cd, n_te, neutral + 2) + outcar.read_text())

    assert cli.main([
        "xps", "parse", "--dir", str(output_dir), "--reference", str(bulk_dir),
        "--output", str(tmp_path / "x.json"),
    ]) == 2

    # ...and the documented escape hatch gets through.
    assert cli.main([
        "xps", "parse", "--dir", str(output_dir), "--reference", str(bulk_dir),
        "--alignment", "-0.31", "--output", str(tmp_path / "y.json"),
    ]) == 0
    metadata = json.loads((tmp_path / "y.json").read_text())["metadata"]
    assert metadata["alignment_shift_eV"] == pytest.approx(-0.31)


def test_xps_charged_refusal_names_the_charge_and_the_way_out(
    vcd_contcar, tmp_path, capsys
):
    output_dir = tmp_path / "xps_out"
    bulk_dir = tmp_path / "bulk_xps"
    structure = Structure.from_file(str(vcd_contcar))
    n_cd = sum(1 for s in structure if s.specie.symbol == "Cd")
    n_te = len(structure) - n_cd
    for d in (output_dir, bulk_dir):
        cli.main(["xps", "setup", "--structure", str(vcd_contcar), "--output-dir", str(d)])
        _write_fake_xps_outcar(d / "OUTCAR", len(structure))
    outcar = output_dir / "OUTCAR"
    outcar.write_text(
        _charge_header(len(structure), n_cd, n_te, 12 * n_cd + 6 * n_te + 2)
        + outcar.read_text()
    )

    assert cli.main([
        "xps", "parse", "--dir", str(output_dir), "--reference", str(bulk_dir),
    ]) == 2
    err = capsys.readouterr().err
    assert "q = -2" in err
    assert "--alignment" in err
    assert "C + <V_model>" in err


def test_alignment_flags_are_mutually_exclusive(tmp_path):
    """Three ways to obtain one number, never three numbers to add up."""
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([
            "xps", "parse", "--dir", str(tmp_path),
            "--alignment", "-0.2", "--alignment-from-outcars", "a", "b",
        ])


def test_xps_end_to_end_via_cli_only(vcd_contcar, tmp_path):
    output_dir = tmp_path / "xps_out"
    rc = cli.main(
        [
            "xps", "setup", "--structure", str(vcd_contcar), "--output-dir", str(output_dir),
            "--defect-frac-coords", "0", "0", "0",
        ]
    )
    assert rc == 0
    assert (output_dir / "xps_manifest.yaml").exists()

    structure = Structure.from_file(vcd_contcar)
    _write_fake_xps_outcar(output_dir / "OUTCAR", len(structure))

    spectrum_path = output_dir / "xps_spectrum.json"
    rows_path = output_dir / "rows.json"
    rc = cli.main(
        [
            "xps", "parse", "--dir", str(output_dir), "--structure", str(vcd_contcar),
            "--defect-frac-coords", "0", "0", "0",
            "--output", str(spectrum_path), "--rows-output", str(rows_path),
        ]
    )
    assert rc == 0
    assert spectrum_path.exists()
    assert rows_path.exists()

    data = json.loads(spectrum_path.read_text())
    assert data["kind"] == "xps"
    assert data["is_stick"] is True
    assert len(data["positions"]) > 0

    figure_path = tmp_path / "xps.png"
    rc = cli.main(["xps", "plot", "--input", str(spectrum_path), "--output", str(figure_path)])
    assert rc == 0
    assert figure_path.exists()

    distance_figure_path = tmp_path / "xps_distance.png"
    rc = cli.main(["xps", "plot", "--mode", "distance", "--input", str(rows_path), "--output", str(distance_figure_path)])
    assert rc == 0
    assert distance_figure_path.exists()


# ---------------------------------------------------------------------------
# Spectrum JSON round trip (the format 'parse' writes and 'plot' reads)
# ---------------------------------------------------------------------------


def test_spectrum_json_round_trip(tmp_path):
    from doped_spectra.core import Spectrum

    spectrum = Spectrum(
        positions=[1.0, 2.0, 3.0], intensities=[0.1, 0.2, 0.3], kind="ir", units="cm-1",
        is_stick=True, labels=["a", "b", "c"], metadata={"technique": "IR", "n_modes": 3},
    )
    path = tmp_path / "spectrum.json"
    cli._write_spectrum_json(spectrum, path)
    restored = cli._read_spectrum_json(path)

    assert restored.kind == spectrum.kind
    assert restored.units == spectrum.units
    assert restored.is_stick == spectrum.is_stick
    assert restored.labels == spectrum.labels
    assert restored.metadata == spectrum.metadata
    assert list(restored.positions) == list(spectrum.positions)
    assert list(restored.intensities) == list(spectrum.intensities)


# ---------------------------------------------------------------------------
# Defect-vs-bulk referencing: which structure goes with which directory
# ---------------------------------------------------------------------------


def _write_fake_lchimag_outcar(path, natoms: int, constant_iso: float | None = None) -> None:
    """Minimal LCHIMAG OUTCAR: one isotropic CSA block per ion, in the real
    layout (mirrors tests/test_nmr.py's own builder, which is the version
    confirmed against tests/data/CdTe_bulk_LCHIMAG_OUTCAR)."""
    header = (
        # 6.6.0, not 6.4.0: this builder replicates the 6.6.0 CSA layout
        # (see tests/test_nmr.py's own builder), and nmr.py warns when a
        # shielding OUTCAR predates the release its parser is pinned to.
        " vasp.6.6.0 complex\n\n executed on             LinuxIFC date 2024.01.01\n\n"
        " number of bands    NBANDS=     64\n\n total plane-waves  NPLWV =     100000\n\n"
        " IBRION =     -1\n LCHIMAG   =      T\n"
        # Says out loud that this models a non-spin-polarised insulator:
        # nmr_validity.classify_calculation refuses to return a shielding
        # for an OUTCAR that leaves its magnetism undetermined.
        "   ISPIN  =      1    spin polarized calculation?\n"
        "   LNONCOLLINEAR =      F non collinear calculations\n"
        "   LSORBIT =      F    spin-orbit coupling\n\n"
        "  band No.  band energies     occupation\n"
        "      1      -5.0000      2.00000\n"
        "      2       5.0000      0.00000\n\n"
    )
    lines = [
        " --------------------------------------------------------------------------",
        "  CSA tensor (J. Mason, Solid State Nucl. Magn. Reson. 2, 285 (1993))",
        "  for chemical shielding  (including the isotropic core contribution)",
        " --------------------------------------------------------------------------",
        "                EXCLUDING G=0 CONTRIBUTION              INCLUDING G=0 CONTRIBUTION        ",
        " --------------------------------------------------------------------------",
        " ion  BDIR            X           Y           Z                X           Y           Z",
        "         (   iso_shield        span        skew ) (   iso_shield        span        skew )",
        " --------------------------------------------------------------------------",
    ]
    for i in range(1, natoms + 1):
        # Per-ion by default (so sites are distinguishable); a constant when
        # this OUTCAR stands in for a uniform bulk reference.
        iso = 100.0 + i if constant_iso is None else constant_iso
        lines.append(f"   {i}     1    {iso:.4f}      0.0000      0.0000        {iso:.4f}      0.0000      0.0000")
        lines.append(f"         2       0.0000   {iso:.4f}      0.0000          0.0000   {iso:.4f}      0.0000")
        lines.append(f"         3       0.0000      0.0000   {iso:.4f}           0.0000      0.0000   {iso:.4f}")
        lines.append(f"         (    {iso:.4f}      0.0000      0.0000 ) (    {iso:.4f}      0.0000      0.0000 )")
        lines.append("")
    lines += [
        " --------------------------------------------------------------------------",
        " IF SPAN.EQ.0, THEN SKEW IS ILL-DEFINED",
        " --------------------------------------------------------------------------",
    ]
    path.write_text(header + "\n".join(lines) + "\n")


def _fake_efg_block(natoms: int) -> str:
    """VASP's raw "Electric field gradients (V/A^2)" table, in the layout
    tests/test_nmr.py's builder (and pymatgen's reader) expect: a
    traceless tensor per ion, distinct per ion."""
    lines = [
        " Electric field gradients (V/A^2)",
        "-----------------------------------------------------",
        " ion      V_xx      V_yy      V_zz      V_xy      V_xz      V_yz",
        "-----------------------------------------------------",
    ]
    for i in range(1, natoms + 1):
        scale = 0.1 * i
        lines.append(
            f"    {i}     {scale:.4f}   {-2 * scale:.4f}   {scale:.4f}   0.0100   0.0200   0.0300"
        )
    lines.append("-----------------------------------------------------")
    return "\n".join(lines) + "\n"


def _write_fake_lefg_outcar(path, natoms: int) -> None:
    """An LEFG OUTCAR with no shielding: the same non-spin-polarised
    header as _write_fake_lchimag_outcar, minus LCHIMAG, plus the EFG
    table."""
    header = (
        " vasp.6.6.0 complex\n\n executed on             LinuxIFC date 2024.01.01\n\n"
        " number of bands    NBANDS=     64\n\n total plane-waves  NPLWV =     100000\n\n"
        " IBRION =     -1\n LEFG   =      T\n"
        "   ISPIN  =      1    spin polarized calculation?\n"
        "   LNONCOLLINEAR =      F non collinear calculations\n"
        "   LSORBIT =      F    spin-orbit coupling\n\n"
        "  band No.  band energies     occupation\n"
        "      1      -5.0000      2.00000\n"
        "      2       5.0000      0.00000\n\n"
    )
    path.write_text(header + _fake_efg_block(natoms))


# ---------------------------------------------------------------------------
# nmr parse on an EFG-only calculation: nothing to reference
# ---------------------------------------------------------------------------

_REAL_LEFG_OUTCAR = Path(__file__).parent / "data" / "NFPP_bulk_LEFG_OUTCAR"


@pytest.fixture
def real_efg_dir(tmp_path):
    """The real NFPP LEFG OUTCAR (VASP 6.6.0, ISPIN=2, 208 atoms, no
    LCHIMAG), alone in a directory: no manifest, no POSCAR."""
    if not _REAL_LEFG_OUTCAR.exists():
        pytest.skip(f"{_REAL_LEFG_OUTCAR} not present")
    directory = tmp_path / "efg"
    directory.mkdir()
    (directory / "OUTCAR").write_bytes(_REAL_LEFG_OUTCAR.read_bytes())
    return directory


def test_nmr_parse_efg_only_needs_no_referencing(real_efg_dir):
    """The first of the two failures this fixes: without
    --defect-frac-coords/--reference, parse used to refuse outright,
    though an EFG has nothing to reference."""
    rc = cli.main(["nmr", "parse", "--dir", str(real_efg_dir)])
    assert rc == 0
    assert not (real_efg_dir / "nmr_spectrum.json").exists()

    payload = json.loads((real_efg_dir / "nmr_quadrupolar.json").read_text())
    assert set(payload) == {"calc_type", "units", "sites", "species", "metadata"}
    assert payload["calc_type"] == "efg"
    assert payload["units"]["v_zz"] == "V/Angstrom^2"
    assert payload["units"]["c_q_mhz"] == "MHz"

    sites = payload["sites"]
    assert len(sites) == 208
    assert set(sites[0]) == {
        "index", "species", "v_zz", "eta_efg", "c_q_mhz", "quadrupole_moment_mb",
        "quadrupole_splitting_mm_s",
    }
    assert payload["units"]["quadrupole_splitting_mm_s"] == "mm/s"
    # The 57Fe Moessbauer splitting, Fe sites only: high-spin Fe(II) in NFPP.
    assert sites[0]["quadrupole_splitting_mm_s"] is None
    fe_splitting = payload["species"]["Fe"]["quadrupole_splitting_mm_s"]
    assert 2.9 < fe_splitting["min"] and fe_splitting["max"] < 3.3
    assert payload["species"]["Na"]["quadrupole_splitting_mm_s"] is None
    # Ion 1, as pinned in tests/test_nmr.py: Na, Cq = -2.800 MHz at Q = 104.1 mb.
    assert sites[0]["species"] == "Na"
    assert sites[0]["c_q_mhz"] == pytest.approx(-2.8)
    assert sites[0]["quadrupole_moment_mb"] == pytest.approx(104.1)

    summary = payload["species"]
    assert list(summary) == ["Na", "Fe", "P", "O"]  # POTCAR order
    assert {sp: entry["n_sites"] for sp, entry in summary.items()} == {
        "Na": 32, "Fe": 24, "P": 32, "O": 120,
    }
    na = summary["Na"]
    na_cq = [site["c_q_mhz"] for site in sites if site["species"] == "Na"]
    assert na["c_q_mhz"]["min"] == pytest.approx(min(na_cq))
    assert na["c_q_mhz"]["max"] == pytest.approx(max(na_cq))
    assert na["c_q_mhz"]["mean_abs"] == pytest.approx(sum(abs(c) for c in na_cq) / len(na_cq))
    assert 0.0 <= na["eta_efg"]["min"] <= na["eta_efg"]["mean"] <= na["eta_efg"]["max"] <= 1.0
    assert payload["metadata"]["technique"] == "NMR"


def test_nmr_parse_efg_only_ignores_reference_with_a_warning(real_efg_dir, tmp_path):
    """The second failure: --reference pointing at the same directory
    used to reach nmr_shifts and raise "No reference sites with
    sigma_iso_ppm available". Referencing is skipped, and said to be."""
    output = tmp_path / "quad.json"
    with pytest.warns(UserWarning, match="--reference ignored"):
        rc = cli.main([
            "nmr", "parse", "--dir", str(real_efg_dir), "--reference", str(real_efg_dir),
            "--output", str(output),
        ])
    assert rc == 0
    assert len(json.loads(output.read_text())["sites"]) == 208
    assert not (real_efg_dir / "nmr_quadrupolar.json").exists()


def test_nmr_parse_efg_only_without_moments_writes_null_cq(vcd_contcar, tmp_path):
    """A set-up EFG directory on CdTe: both species are I = 1/2, so every
    site gets V_zz and eta but a null C_Q, and the summary says so."""
    efg_dir = tmp_path / "efg"
    assert cli.main([
        "nmr", "setup", "--structure", str(vcd_contcar), "--calc-type", "efg",
        "--output-dir", str(efg_dir),
    ]) == 0
    _write_fake_lefg_outcar(efg_dir / "OUTCAR", len(Structure.from_file(vcd_contcar)))

    assert cli.main(["nmr", "parse", "--dir", str(efg_dir)]) == 0
    payload = json.loads((efg_dir / "nmr_quadrupolar.json").read_text())
    assert all(site["c_q_mhz"] is None for site in payload["sites"])
    assert {sp: entry["c_q_mhz"] for sp, entry in payload["species"].items()} == {"Cd": None, "Te": None}
    assert payload["species"]["Cd"]["quadrupole_moment_mb"] is None


def test_nmr_parse_efg_only_refuses_rows_output_before_writing(vcd_contcar, tmp_path):
    """--rows-output asks for a shift table an EFG cannot produce: refused,
    and nothing is left behind."""
    efg_dir = tmp_path / "efg"
    assert cli.main([
        "nmr", "setup", "--structure", str(vcd_contcar), "--calc-type", "efg",
        "--output-dir", str(efg_dir),
    ]) == 0
    _write_fake_lefg_outcar(efg_dir / "OUTCAR", len(Structure.from_file(vcd_contcar)))

    rows_path = tmp_path / "rows.json"
    rc = cli.main([
        "nmr", "parse", "--dir", str(efg_dir), "--structure", str(vcd_contcar),
        "--defect-frac-coords", "0", "0", "0", "--rows-output", str(rows_path),
    ])
    assert rc == 2
    assert not rows_path.exists()
    assert not (efg_dir / "nmr_quadrupolar.json").exists()
    assert not (efg_dir / "nmr_spectrum.json").exists()


def test_nmr_parse_with_shielding_and_efg_keeps_the_shielding_route(vcd_contcar, tmp_path, capsys):
    """An OUTCAR carrying both blocks is read as a shielding calculation
    exactly as before: referencing is still required, and the output is
    the shift spectrum. The EFG block in it is not parsed at all
    (parse_nmr_calculation infers calc_type="shielding" from the CSA
    block), so no quadrupolar file appears -- pinned here so that adding
    one is a decision, not a side effect."""
    natoms = len(Structure.from_file(vcd_contcar))
    nmr_dir = tmp_path / "both"
    assert cli.main(["nmr", "setup", "--structure", str(vcd_contcar), "--output-dir", str(nmr_dir)]) == 0
    # No manifest: what the OUTCAR contains is all there is to go on.
    (nmr_dir / "nmr_manifest.yaml").unlink()
    _write_fake_lchimag_outcar(nmr_dir / "OUTCAR", natoms)
    with open(nmr_dir / "OUTCAR", "a") as handle:
        handle.write(_fake_efg_block(natoms))

    capsys.readouterr()
    assert cli.main(["nmr", "parse", "--dir", str(nmr_dir)]) == 2
    assert "nmr parse needs either --defect-frac-coords" in capsys.readouterr().err

    rc = cli.main([
        "nmr", "parse", "--dir", str(nmr_dir), "--structure", str(vcd_contcar),
        "--defect-frac-coords", "0", "0", "0",
    ])
    assert rc == 0
    spectrum = json.loads((nmr_dir / "nmr_spectrum.json").read_text())
    assert len(spectrum["positions"]) == natoms
    assert not (nmr_dir / "nmr_quadrupolar.json").exists()


def test_nmr_parse_does_not_apply_defect_structure_to_bulk_reference(
    vcd_contcar, cdte_supercell_contcar, tmp_path
):
    """``--structure`` is the *defect* supercell (its own help says so), so
    it must not be forwarded to the separate bulk ``--reference`` parse,
    which has its own POSCAR.

    Regression: it used to be passed to both, overriding
    ``parse_nmr_calculation``'s ``root/POSCAR`` fallback with a cell of a
    different site count -- ``IndexError`` off the end of the defect cell's
    63-entry species list on the bulk's 64th ion here, and (worse, when the
    counts happen to match) silently mislabelled reference species, so
    ``nmr_shifts``' per-species means would average Cd against Te.
    """
    bulk_dir = tmp_path / "bulk_nmr"
    assert cli.main(["nmr", "setup", "--structure", str(cdte_supercell_contcar), "--output-dir", str(bulk_dir)]) == 0
    _write_fake_lchimag_outcar(bulk_dir / "OUTCAR", 64)

    defect_dir = tmp_path / "defect_nmr"
    assert cli.main(["nmr", "setup", "--structure", str(vcd_contcar), "--output-dir", str(defect_dir)]) == 0
    _write_fake_lchimag_outcar(defect_dir / "OUTCAR", 63)

    spectrum_path = tmp_path / "nmr_spectrum.json"
    rc = cli.main(
        [
            "nmr", "parse", "--dir", str(defect_dir), "--structure", str(vcd_contcar),
            "--reference", str(bulk_dir), "--output", str(spectrum_path),
        ]
    )
    assert rc == 0

    data = json.loads(spectrum_path.read_text())
    assert len(data["positions"]) == 63


def test_xps_rows_output_computes_distances_when_setup_had_none(vcd_contcar, tmp_path):
    """``--rows-output`` must build its distance table from the structure
    and defect position given at *parse* time, not from the manifest's
    per-entry ``distance_to_defect``.

    Regression: those manifest values are only populated when ``xps setup``
    itself was given ``--defect-frac-coords`` (as it is *not* here), so the
    rows were filtered down to nothing -- ``Wrote rows.json (0 rows)`` and
    exit 0, with the follow-up ``xps plot --mode distance`` then failing on
    ``No rows given``.
    """
    output_dir = tmp_path / "xps_out"
    # Deliberately no --defect-frac-coords: nothing records distances.
    assert cli.main(["xps", "setup", "--structure", str(vcd_contcar), "--output-dir", str(output_dir)]) == 0

    structure = Structure.from_file(vcd_contcar)
    _write_fake_xps_outcar(output_dir / "OUTCAR", len(structure))

    rows_path = output_dir / "rows.json"
    rc = cli.main(
        [
            "xps", "parse", "--dir", str(output_dir), "--structure", str(vcd_contcar),
            "--defect-frac-coords", "0", "0", "0", "--rows-output", str(rows_path),
        ]
    )
    assert rc == 0

    rows = json.loads(rows_path.read_text())
    assert len(rows) > 0
    assert all(row["distance_ang"] is not None for row in rows)
    assert set(rows[0]) >= {"site_index", "species", "level", "distance_ang", "shift_eV"}

    # The whole point of the table: it must actually plot.
    figure_path = tmp_path / "xps_distance.png"
    assert cli.main(["xps", "plot", "--mode", "distance", "--input", str(rows_path), "--output", str(figure_path)]) == 0
    assert figure_path.exists()


def test_xps_rows_output_without_a_defect_position_errors_before_writing(vcd_contcar, tmp_path):
    """When neither the parse flags nor the manifest carry a defect
    position, ``--rows-output`` is impossible -- it must say so and write
    nothing at all, rather than emitting an empty table (the old
    behaviour) or leaving the spectrum JSON behind and erroring afterwards.
    """
    output_dir = tmp_path / "xps_out"
    assert cli.main(["xps", "setup", "--structure", str(vcd_contcar), "--output-dir", str(output_dir)]) == 0

    structure = Structure.from_file(vcd_contcar)
    _write_fake_xps_outcar(output_dir / "OUTCAR", len(structure))

    bulk_dir = tmp_path / "bulk_xps"
    assert cli.main(["xps", "setup", "--structure", str(vcd_contcar), "--output-dir", str(bulk_dir)]) == 0
    _write_fake_xps_outcar(bulk_dir / "OUTCAR", len(structure))

    spectrum_path = output_dir / "xps_spectrum.json"
    rows_path = output_dir / "rows.json"
    rc = cli.main(
        [
            "xps", "parse", "--dir", str(output_dir), "--reference", str(bulk_dir),
            "--output", str(spectrum_path), "--rows-output", str(rows_path),
        ]
    )
    assert rc == 2
    assert not rows_path.exists()
    assert not spectrum_path.exists()  # fails before any output is written


def test_xps_rows_output_falls_back_to_the_manifest_defect_position(vcd_contcar, tmp_path):
    """The path the old manifest-based implementation did handle stays
    working: distances recorded at setup time are still usable when parse
    is given an external ``--reference`` and no ``--defect-frac-coords``.
    """
    output_dir = tmp_path / "xps_out"
    assert cli.main(
        [
            "xps", "setup", "--structure", str(vcd_contcar), "--output-dir", str(output_dir),
            "--defect-frac-coords", "0", "0", "0",
        ]
    ) == 0

    structure = Structure.from_file(vcd_contcar)
    _write_fake_xps_outcar(output_dir / "OUTCAR", len(structure))

    bulk_dir = tmp_path / "bulk_xps"
    assert cli.main(["xps", "setup", "--structure", str(vcd_contcar), "--output-dir", str(bulk_dir)]) == 0
    _write_fake_xps_outcar(bulk_dir / "OUTCAR", len(structure))

    rows_path = output_dir / "rows.json"
    rc = cli.main(
        [
            "xps", "parse", "--dir", str(output_dir), "--reference", str(bulk_dir),
            "--rows-output", str(rows_path),
        ]
    )
    assert rc == 0
    rows = json.loads(rows_path.read_text())
    assert len(rows) > 0
    assert all(row["distance_ang"] is not None for row in rows)


def test_xps_parse_does_not_apply_defect_structure_to_bulk_reference(
    vcd_contcar, cdte_supercell_contcar, tmp_path, recwarn
):
    """``--structure`` (the defect supercell) must not be forwarded to the
    ``--reference`` directory's parse.

    Regression: it was, which guaranteed a spurious "POSCAR hash ... does
    not match" warning on every external-reference run -- defeating the
    integrity check entirely, since it could then never indicate a real
    mismatch.
    """
    defect = Structure.from_file(vcd_contcar)
    pristine = Structure.from_file(cdte_supercell_contcar)

    defect_dir = tmp_path / "defect_xps"
    assert cli.main(["xps", "setup", "--structure", str(vcd_contcar), "--output-dir", str(defect_dir)]) == 0
    _write_fake_xps_outcar(defect_dir / "OUTCAR", len(defect))

    bulk_dir = tmp_path / "bulk_xps"
    assert cli.main(["xps", "setup", "--structure", str(cdte_supercell_contcar), "--output-dir", str(bulk_dir)]) == 0
    _write_fake_xps_outcar(bulk_dir / "OUTCAR", len(pristine))

    spectrum_path = tmp_path / "xps_spectrum.json"
    rc = cli.main(
        [
            "xps", "parse", "--dir", str(defect_dir), "--structure", str(vcd_contcar),
            "--reference", str(bulk_dir), "--output", str(spectrum_path),
        ]
    )
    assert rc == 0
    hash_warnings = [w for w in recwarn.list if "POSCAR hash" in str(w.message)]
    assert hash_warnings == []


def test_nmr_parse_uses_an_explicit_reference_even_with_defect_frac_coords(
    vcd_contcar, tmp_path
):
    """``--reference`` selects the referencing mode and must win when
    ``--defect-frac-coords`` is passed too.

    Regression: ``--defect-frac-coords`` used to decide unconditionally, so
    the bulk directory was never opened and the user silently got
    self-referenced shifts while believing they had referenced against a
    real bulk calculation. Pinned by value, not by absence of an error: the
    bulk OUTCAR here is a uniform 500 ppm, far from the defect cell's own
    101-163 ppm, so bulk-referenced and self-referenced shifts cannot be
    confused.
    """
    structure = Structure.from_file(vcd_contcar)

    defect_dir = tmp_path / "defect_nmr"
    assert cli.main(["nmr", "setup", "--structure", str(vcd_contcar), "--output-dir", str(defect_dir)]) == 0
    _write_fake_lchimag_outcar(defect_dir / "OUTCAR", len(structure))

    bulk_dir = tmp_path / "bulk_nmr"
    assert cli.main(["nmr", "setup", "--structure", str(vcd_contcar), "--output-dir", str(bulk_dir)]) == 0
    _write_fake_lchimag_outcar(bulk_dir / "OUTCAR", len(structure), constant_iso=500.0)

    external = tmp_path / "external.json"
    rc = cli.main(
        [
            "nmr", "parse", "--dir", str(defect_dir), "--structure", str(vcd_contcar),
            "--defect-frac-coords", "0", "0", "0", "--reference", str(bulk_dir),
            "--output", str(external),
        ]
    )
    assert rc == 0
    external_positions = json.loads(external.read_text())["positions"]
    # delta = sigma_ref - sigma_iso = 500 - (101..163), so every shift is large.
    assert min(external_positions) > 300

    # Same directory, no --reference: self-referencing, shifts near zero.
    internal = tmp_path / "internal.json"
    rc = cli.main(
        [
            "nmr", "parse", "--dir", str(defect_dir), "--structure", str(vcd_contcar),
            "--defect-frac-coords", "0", "0", "0", "--output", str(internal),
        ]
    )
    assert rc == 0
    internal_positions = json.loads(internal.read_text())["positions"]
    assert max(abs(p) for p in internal_positions) < 300


def test_xps_parse_uses_an_explicit_reference_even_with_defect_frac_coords(
    vcd_contcar, tmp_path
):
    """``--reference`` wins over ``--defect-frac-coords`` for xps too --
    pinned by value: the bulk OUTCAR's 20.0 eV binding energy against the
    defect cell's 11.9 eV gives a -8.1 eV shift on every site, where
    self-referencing (the old behaviour) gives exactly zero.
    """
    structure = Structure.from_file(vcd_contcar)

    defect_dir = tmp_path / "defect_xps"
    assert cli.main(["xps", "setup", "--structure", str(vcd_contcar), "--output-dir", str(defect_dir)]) == 0
    _write_fake_xps_outcar(defect_dir / "OUTCAR", len(structure))

    bulk_dir = tmp_path / "bulk_xps"
    assert cli.main(["xps", "setup", "--structure", str(vcd_contcar), "--output-dir", str(bulk_dir)]) == 0
    _write_fake_xps_outcar(bulk_dir / "OUTCAR", len(structure), eigenvalue=-20.0)

    spectrum_path = tmp_path / "xps_spectrum.json"
    rc = cli.main(
        [
            "xps", "parse", "--dir", str(defect_dir), "--structure", str(vcd_contcar),
            "--defect-frac-coords", "0", "0", "0", "--reference", str(bulk_dir),
            "--output", str(spectrum_path),
        ]
    )
    assert rc == 0
    positions = json.loads(spectrum_path.read_text())["positions"]
    assert positions
    assert all(abs(p - (-8.1)) < 1e-6 for p in positions)


def test_xps_external_reference_distance_table_is_reachable(vcd_contcar, tmp_path):
    """The combination finding 4 made impossible: an externally-referenced
    distance table. --reference now selects the referencing mode while
    --defect-frac-coords supplies the geometry, so both compose.
    """
    structure = Structure.from_file(vcd_contcar)

    defect_dir = tmp_path / "defect_xps"
    assert cli.main(["xps", "setup", "--structure", str(vcd_contcar), "--output-dir", str(defect_dir)]) == 0
    _write_fake_xps_outcar(defect_dir / "OUTCAR", len(structure))

    bulk_dir = tmp_path / "bulk_xps"
    assert cli.main(["xps", "setup", "--structure", str(vcd_contcar), "--output-dir", str(bulk_dir)]) == 0
    _write_fake_xps_outcar(bulk_dir / "OUTCAR", len(structure), eigenvalue=-20.0)

    rows_path = tmp_path / "rows.json"
    rc = cli.main(
        [
            "xps", "parse", "--dir", str(defect_dir), "--structure", str(vcd_contcar),
            "--defect-frac-coords", "0", "0", "0", "--reference", str(bulk_dir),
            "--rows-output", str(rows_path),
        ]
    )
    assert rc == 0
    rows = json.loads(rows_path.read_text())
    assert len(rows) > 0
    assert all(row["distance_ang"] is not None for row in rows)
    # Bulk-referenced, not self-referenced (which would be 0.0 throughout).
    assert all(abs(row["shift_eV"] - (-8.1)) < 1e-6 for row in rows)


# ---------------------------------------------------------------------------
# spec info: the actionable half of a dependency error
# ---------------------------------------------------------------------------


def test_dependency_status_keeps_every_line_of_the_message():
    """Regression: the status line used to be built from
    ``str(exc).splitlines()[0]``, dropping everything after the first line
    -- which is exactly where both dependency guards put the fix (the pip
    command; galore's two pkg_resources workarounds), so the BROKEN case
    ended on a bare "Two workarounds:" with nothing after it.
    """
    def _broken():
        raise ImportError(
            "Installed but failed to import. Two workarounds:\n"
            "  1. pin the thing\n"
            "  2. or install from git"
        )

    status = cli._dependency_status("thing", "no-such-distribution-at-all", _broken)
    lines = status.splitlines()
    assert len(lines) == 3
    assert "Two workarounds:" in lines[0]
    assert "1. pin the thing" in lines[1]
    assert "2. or install from git" in lines[2]
    # Continuation lines stay indented under the status prefix, and keep the
    # message's own relative indentation.
    assert lines[1].startswith(" ") and lines[2].startswith(" ")


def test_info_prints_the_extras_install_command_for_a_missing_dependency(monkeypatch, capsys):
    """The end-to-end version of the above, through the real guard: `spec
    info` must show the *whole* of _require_phonopy's message, whose second
    line is the only place the install command appears.

    Deliberately checks the extras command specifically, not a bare "pip
    install" -- _cmd_info always prints its own `pip install -e ".[all]"`
    footer, which is what made the pre-existing test pass straight through
    the truncation bug.
    """
    from doped_spectra import ir

    # Patched at the shared helper, which drives both phonopy_available()
    # and _require_phonopy() -- see ir._phonopy_import_error.
    monkeypatch.setattr(
        ir, "_phonopy_import_error",
        lambda: ModuleNotFoundError("No module named 'phonopy'", name="phonopy"),
    )
    assert cli.main(["info"]) == 0
    out = capsys.readouterr().out
    assert 'pip install "doped-spectra[phonons]"' in out


# ---------------------------------------------------------------------------
# xas plot: the alignment guard must not be bypassed
# ---------------------------------------------------------------------------


def _write_xas_spectrum_json(path, aligned: bool = False):
    """A dense (non-stick) XAS curve, as `spec xas parse` writes."""
    from doped_spectra.core import Spectrum

    energies = [5000.0 + 0.5 * i for i in range(200)]
    intensities = [float(i % 17) for i in range(200)]
    metadata = {"technique": "XAS"}
    if aligned:
        metadata["aligned"] = True
    cli._write_spectrum_json(
        Spectrum(
            positions=energies, intensities=intensities, kind="xas", units="eV",
            is_stick=False, metadata=metadata,
        ),
        path,
    )
    return path


def test_xas_plot_warns_about_unaligned_bulk_comparison(tmp_path):
    """``spec xas plot --bulk`` must go through plotting.plot_xas_comparison,
    which applies xas.require_aligned.

    Regression: xas plot was wired to the generic plot_comparison path,
    which has no alignment check, so the default `xas parse` -> `xas plot
    --bulk` run silently produced exactly the raw cross-supercell overlay
    that plot_xas_comparison/plot_xas_vs_distance refuse to make quietly
    and report._adapt_xas declines to plot at all -- with the only hint
    hidden behind `xas parse --verbose`.
    """
    defect = _write_xas_spectrum_json(tmp_path / "defect.json")
    bulk = _write_xas_spectrum_json(tmp_path / "bulk.json")
    figure = tmp_path / "xas.png"

    with pytest.warns(UserWarning, match="without a recorded energy alignment"):
        rc = cli.main(["xas", "plot", "--input", str(defect), "--bulk", str(bulk), "--output", str(figure)])
    assert rc == 0
    assert figure.exists()


def test_xas_plot_is_silent_for_aligned_spectra(tmp_path, recwarn):
    """The flip side: once alignment *is* recorded (xas.align_spectra), the
    same comparison plots without the warning -- so the guard is signal,
    not unconditional noise."""
    defect = _write_xas_spectrum_json(tmp_path / "defect.json", aligned=True)
    bulk = _write_xas_spectrum_json(tmp_path / "bulk.json", aligned=True)
    figure = tmp_path / "xas.png"

    rc = cli.main(["xas", "plot", "--input", str(defect), "--bulk", str(bulk), "--output", str(figure)])
    assert rc == 0
    assert [w for w in recwarn.list if "energy alignment" in str(w.message)] == []


def test_xas_plot_rejects_fwhm(tmp_path):
    """An ICORELEVEL=2 spectrum is already CH_SIGMA-broadened, so --fwhm
    would double-smear it -- rejected rather than silently applied."""
    defect = _write_xas_spectrum_json(tmp_path / "defect.json")
    rc = cli.main(
        ["xas", "plot", "--input", str(defect), "--output", str(tmp_path / "x.png"), "--fwhm", "0.5"]
    )
    assert rc == 2


def test_xas_plot_still_honours_xlim(tmp_path):
    """--xlim must keep working after the reroute (plot_xas_comparison
    gained the parameter for exactly this)."""
    import matplotlib.pyplot as plt

    defect = _write_xas_spectrum_json(tmp_path / "defect.json", aligned=True)
    figure = tmp_path / "xas.png"
    rc = cli.main(
        [
            "xas", "plot", "--input", str(defect), "--output", str(figure),
            "--xlim", "5010", "5040",
        ]
    )
    assert rc == 0
    assert figure.exists()
    plt.close("all")


# ---------------------------------------------------------------------------
# spec report: unusable flags and honest exit codes
# ---------------------------------------------------------------------------


def test_report_rejects_an_unrecognised_technique_key(tmp_path):
    """Regression: _parse_dir_map validated only the '=', and analyse_defect
    iterates its own adapter table -- so a typo produced neither an error nor
    a 'skipped' entry, just an empty summary and exit 0."""
    rc = cli.main(["report", "--defect", "xsp=some/dir", "--output-dir", str(tmp_path)])
    assert rc == 2


def test_report_rejects_a_technique_with_no_adapter(tmp_path, capsys):
    """`tas` is a real `spec` technique but report.py has no adapter for it,
    so it was silently dropped -- the error must name the usable set. (`pl`
    was this test's example until it got a report section of its own.)"""
    rc = cli.main(["report", "--defect", "tas=some/dir", "--output-dir", str(tmp_path)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "xps" in err and "nmr" in err and "pl" in err  # names what *is* analysable


def test_report_takes_pl_and_reports_a_directory_that_is_not_one(tmp_path, capsys):
    """A PL directory with no manifest is a skipped technique (exit 1), not
    a usage error: the flag was fine."""
    rc = cli.main(["report", "--defect", f"pl={tmp_path}", "--output-dir", str(tmp_path / "out")])
    assert rc == 1
    assert "holds no photoluminescence manifest" in capsys.readouterr().err


def test_report_rejects_a_bulk_without_a_matching_defect(tmp_path):
    """--bulk is only ever looked up for a technique that is also in
    --defect, so a lone --bulk could never be consulted."""
    rc = cli.main(
        [
            "report", "--defect", "xps=some/xps", "--bulk", "nmr=some/nmr",
            "--output-dir", str(tmp_path),
        ]
    )
    assert rc == 2


def test_report_exits_nonzero_when_every_technique_fails(tmp_path, capsys):
    """Regression: analyse_defect never raises (deliberately), so a run where
    every requested technique failed printed its reasons to stderr and still
    returned 0 -- a wrapper script or CI job saw success plus a summary.md
    with no analysis in it.
    """
    rc = cli.main(
        [
            "report", "--defect", f"xps={tmp_path / 'nonexistent'}",
            "--defect-frac-coords", "0", "0", "0",
            "--output-dir", str(tmp_path / "report"),
        ]
    )
    assert rc == 1
    captured = capsys.readouterr()
    # The analysis that *did* happen is still reported, and the summary is
    # still written -- only the exit code changes.
    assert "Summary:" in captured.out
    assert "xps: skipped" in captured.err
    assert "1 of 1 requested technique(s) produced no analysis" in captured.err


def test_report_exits_nonzero_on_partial_failure_but_keeps_what_worked(
    vcd_contcar, tmp_path, capsys
):
    """A technique the user explicitly asked for producing nothing is a
    failure of the request even when another one succeeded -- but everything
    that worked is still written."""
    structure = Structure.from_file(vcd_contcar)
    xps_dir = tmp_path / "xps"
    assert cli.main(
        [
            "xps", "setup", "--structure", str(vcd_contcar), "--output-dir", str(xps_dir),
            "--defect-frac-coords", "0", "0", "0",
        ]
    ) == 0
    _write_fake_xps_outcar(xps_dir / "OUTCAR", len(structure))

    output_dir = tmp_path / "report"
    rc = cli.main(
        [
            "report",
            "--defect", f"xps={xps_dir}",
            "--defect", f"nmr={tmp_path / 'nonexistent'}",
            "--defect-frac-coords", "0", "0", "0",
            "--structure", str(vcd_contcar),
            "--output-dir", str(output_dir),
        ]
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert "1 of 2 requested technique(s) produced no analysis" in captured.err
    assert "nmr: skipped" in captured.err
    # The xps half really did run.
    assert (output_dir / "summary.md").exists()
    assert list(output_dir.glob("xps_*.png"))


def test_report_exits_zero_when_everything_requested_succeeds(vcd_contcar, tmp_path):
    """The guard against over-strictness: a fully successful run must stay
    exit 0."""
    structure = Structure.from_file(vcd_contcar)
    xps_dir = tmp_path / "xps"
    assert cli.main(
        [
            "xps", "setup", "--structure", str(vcd_contcar), "--output-dir", str(xps_dir),
            "--defect-frac-coords", "0", "0", "0",
        ]
    ) == 0
    _write_fake_xps_outcar(xps_dir / "OUTCAR", len(structure))

    rc = cli.main(
        [
            "report", "--defect", f"xps={xps_dir}",
            "--defect-frac-coords", "0", "0", "0",
            "--structure", str(vcd_contcar),
            "--output-dir", str(tmp_path / "report"),
        ]
    )
    assert rc == 0


# ---------------------------------------------------------------------------
# nmr parse: --rows-output prerequisites are checked before any output
# ---------------------------------------------------------------------------


def test_nmr_rows_output_without_its_prerequisites_writes_nothing(vcd_contcar, tmp_path):
    """Regression: the ``--rows-output needs both --structure and
    --defect-frac-coords`` check sat *below* the spectrum write, so this
    invocation re-parsed every OUTCAR, wrote nmr_spectrum.json, printed
    "Wrote ...", and only then exited 2 -- leaving half the requested output
    behind, in direct contradiction of the fail-fast comment at the top of
    the handler.
    """
    structure = Structure.from_file(vcd_contcar)
    defect_dir = tmp_path / "defect_nmr"
    assert cli.main(["nmr", "setup", "--structure", str(vcd_contcar), "--output-dir", str(defect_dir)]) == 0
    _write_fake_lchimag_outcar(defect_dir / "OUTCAR", len(structure))

    spectrum_path = tmp_path / "nmr_spectrum.json"
    rows_path = tmp_path / "rows.json"
    # --defect-frac-coords satisfies the referencing check, so the handler
    # gets past it; --structure is what --rows-output is missing.
    rc = cli.main(
        [
            "nmr", "parse", "--dir", str(defect_dir),
            "--defect-frac-coords", "0", "0", "0",
            "--output", str(spectrum_path), "--rows-output", str(rows_path),
        ]
    )
    assert rc == 2
    assert not rows_path.exists()
    assert not spectrum_path.exists()
    # Not even the default-named spectrum next to the calculation.
    assert not (defect_dir / "nmr_spectrum.json").exists()


def test_nmr_rows_output_still_works_with_both_prerequisites(vcd_contcar, tmp_path):
    """The happy path the reordering must not disturb."""
    structure = Structure.from_file(vcd_contcar)
    defect_dir = tmp_path / "defect_nmr"
    assert cli.main(["nmr", "setup", "--structure", str(vcd_contcar), "--output-dir", str(defect_dir)]) == 0
    _write_fake_lchimag_outcar(defect_dir / "OUTCAR", len(structure))

    spectrum_path = tmp_path / "nmr_spectrum.json"
    rows_path = tmp_path / "rows.json"
    rc = cli.main(
        [
            "nmr", "parse", "--dir", str(defect_dir), "--structure", str(vcd_contcar),
            "--defect-frac-coords", "0", "0", "0",
            "--output", str(spectrum_path), "--rows-output", str(rows_path),
        ]
    )
    assert rc == 0
    assert spectrum_path.exists()
    rows = json.loads(rows_path.read_text())
    assert len(rows) > 0
    assert all(row["distance_ang"] is not None for row in rows)


# ---------------------------------------------------------------------------
# `spec xanes` / `spec exafs`: the two spectral regions as their own
# subcommands, over the same handlers as `spec xas`
# ---------------------------------------------------------------------------


def test_xanes_and_exafs_reuse_the_xas_handlers():
    """The whole point of _add_xas_region_parser: three front doors, one
    implementation. If a region ever grows its own handler, the physics can
    diverge between `spec xas --feff-spectrum EXAFS` and `spec exafs`."""
    parser = cli.build_parser()
    for name in ("xas", "xanes", "exafs"):
        assert parser.parse_args([name, "parse", "--dir", "d"]).func is cli._cmd_xas_parse
        assert parser.parse_args(
            [name, "plot", "--input", "a.json", "--output", "b.png"]
        ).func is cli._cmd_xas_plot
    setup_argv = ["setup", "--structure", "S", "--absorber-species", "Te"]
    for name in ("xanes", "exafs"):
        assert parser.parse_args([name, *setup_argv]).func is cli._cmd_xas_setup


def test_each_region_fixes_its_own_feff_spectrum():
    """`--feff-spectrum` is not offered by the region subcommands -- the
    subcommand *is* the region -- but the shared handler still reads it."""
    parser = cli.build_parser()
    argv = ["setup", "--structure", "S", "--absorber-species", "Te"]
    assert parser.parse_args(["xanes", *argv]).feff_spectrum == "XANES"
    assert parser.parse_args(["exafs", *argv]).feff_spectrum == "EXAFS"
    # ... and `spec xas` keeps the flag, and its old default.
    assert parser.parse_args(["xas", *argv]).feff_spectrum == "XANES"
    for name in ("xanes", "exafs"):
        with pytest.raises(SystemExit):
            parser.parse_args([name, *argv, "--feff-spectrum", "EXAFS"])


def test_region_default_backends():
    """`spec xanes` defaults to FEFF (the better route for the near-edge
    region, and the one that actually produces a spectrum here -- see
    docs/xas-diagnosis.md) while `spec xas` keeps its historical `vasp`
    default, so no existing command line changes meaning."""
    parser = cli.build_parser()
    argv = ["setup", "--structure", "S", "--absorber-species", "Te"]
    assert parser.parse_args(["xas", *argv]).backend == "vasp"
    assert parser.parse_args(["xanes", *argv]).backend == "feff"
    assert parser.parse_args(["xanes", *argv, "--backend", "vasp"]).backend == "vasp"
    assert parser.parse_args(["exafs", *argv]).backend == "feff"


def test_exafs_setup_has_no_vasp_backend_at_all():
    """Not a default that could be overridden: the supercell core-hole route
    computes no path expansion, so there is no EXAFS for it to produce."""
    parser = cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["exafs", "setup", "--structure", "S", "--absorber-species", "Te",
             "--backend", "vasp"]
        )


@pytest.mark.parametrize("flag", ["--potcar", "--nbands", "--cl-z", "--method", "--incar", "--kpoints"])
def test_exafs_setup_does_not_offer_vasp_only_flags(flag):
    """Shown-and-then-rejected is worse than not shown: `spec exafs setup`
    has no VASP backend to reach, so its help does not advertise VASP's
    flags. The shared handler still finds their values on the namespace."""
    parser = cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["exafs", "setup", "--structure", "S", "--absorber-species", "Te", flag, "X"]
        )
    args = parser.parse_args(["exafs", "setup", "--structure", "S", "--absorber-species", "Te"])
    assert args.potcar is None and args.nbands is None and args.incar is None
    assert args.cl_z == 1.0 and args.method == "xch"


def test_xanes_setup_dry_run_writes_feff_not_vasp_inputs(cdte_contcar, tmp_path, capsys):
    output_dir = tmp_path / "xanes_out"
    rc = cli.main(
        [
            "xanes", "setup", "--structure", str(cdte_contcar), "--absorber-species", "Te",
            "--cluster-radius", "5.0", "--output-dir", str(output_dir), "--dry-run",
        ]
    )
    assert rc == 0
    _assert_dir_empty_or_absent(output_dir)
    out = capsys.readouterr().out
    assert "feff.inp" in out
    assert "INCAR" not in out  # no VASP inputs, and no --potcar needed either
    # The region's own machinery, visible in the dry run: FMS, no RPATH.
    assert "FMS" in out
    assert "RPATH" not in out


def test_xanes_setup_leaves_ldos_out_unless_a_feff_tag_puts_it_back(cdte_contcar, tmp_path):
    def cards(*extra):
        output_dir = tmp_path / f"xanes_{len(extra)}"
        assert cli.main(["xanes", "setup", "--structure", str(cdte_contcar), "--absorber-species", "Te",
                         "--cluster-radius", "5.0", "--output-dir", str(output_dir), *extra]) == 0
        site = next(output_dir.glob("site-*"))
        return [line.split()[0] for line in (site / "feff.inp").read_text().splitlines() if line[:1].isupper()]

    assert "LDOS" not in cards() and "FMS" in cards()
    assert "LDOS" in cards("--feff-tag", "LDOS=-30. 15. .1")


def test_xanes_setup_gives_one_site_its_own_scf_card(cdte_contcar, tmp_path, capsys):
    import yaml

    def setup(name, *extra):
        output_dir = tmp_path / name
        code = cli.main(["xanes", "setup", "--structure", str(cdte_contcar), "--absorber-species", "Te",
                         "--cluster-radius", "5.0", "--output-dir", str(output_dir), *extra])
        return code, output_dir

    code, plain = setup("plain")
    assert code == 0
    capsys.readouterr()
    entry = yaml.safe_load((plain / "xas_manifest.yaml").read_text())["entries"][0]
    name, index = entry["dir"], entry["site_index"]

    def card(output_dir):
        return next(line.split()[1:] for line in (output_dir / name / "feff.inp").read_text().splitlines()
                    if line.startswith("SCF "))

    assert card(plain) == ["4.5", "0", "30", ".2", "1"]
    # By folder name, as the parse's refusal prints it, or by site index.
    for label, site in (("by_name", name), ("by_index", str(index))):
        code, own = setup(label, "--feff-site-scf", f"{site}=linear")
        assert code == 0
        out = capsys.readouterr().out
        assert card(own) == ["4.5", "0", "100", "0.1", "20"]
        assert f"{name}: SCF 4.5 0 100 0.1 20" in out and "linear mixing" in out
        entry = yaml.safe_load((own / "xas_manifest.yaml").read_text())["entries"][0]
        assert entry["scf"] == "4.5 0 100 0.1 20"
    code, own = setup("card", "--feff-site-scf", f"{name}=4.5 0 60 0.1 5")
    assert code == 0 and card(own) == ["4.5", "0", "60", "0.1", "5"]
    capsys.readouterr()

    # A site with no calculation of its own, and a flag that names no site.
    assert setup("nowhere", "--feff-site-scf", "999=linear")[0] == 1
    assert "no FEFF calculation of its own" in capsys.readouterr().err
    assert setup("malformed", "--feff-site-scf", "linear")[0] == 2
    assert "SITE=CARD" in capsys.readouterr().err
    # FEFF's card means nothing to the VASP backend.
    assert cli.main(["xas", "setup", "--structure", str(cdte_contcar), "--absorber-species", "Te",
                     "--potcar", str(tmp_path / "POTCAR"), "--output-dir", str(tmp_path / "vasp"),
                     "--feff-site-scf", f"{name}=linear"]) == 2
    assert "--feff-site-scf" in capsys.readouterr().err


def test_exafs_setup_dry_run_uses_the_path_expansion(cdte_contcar, tmp_path, capsys):
    """The mirror image, and the reason the two regions are separate
    commands at all: different cards, i.e. different FEFF modules."""
    output_dir = tmp_path / "exafs_out"
    rc = cli.main(
        [
            "exafs", "setup", "--structure", str(cdte_contcar), "--absorber-species", "Te",
            "--cluster-radius", "5.0", "--output-dir", str(output_dir), "--dry-run",
        ]
    )
    assert rc == 0
    _assert_dir_empty_or_absent(output_dir)
    out = capsys.readouterr().out
    assert "RPATH" in out
    assert "EXAFS 20" in out  # k_max, the region's own grid parameter
    assert "FMS" not in out


def test_xanes_setup_says_which_backend_default_is_in_force(cdte_contcar, tmp_path, capsys):
    """`--potcar` is required by `spec xas setup` and rejected by `spec xanes
    setup`, purely because their default backends differ -- so the error has
    to name the default rather than leave the user to infer it."""
    rc = cli.main(
        [
            "xanes", "setup", "--structure", str(cdte_contcar), "--absorber-species", "Te",
            "--potcar", str(cdte_contcar), "--output-dir", str(tmp_path / "out"), "--dry-run",
        ]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "--backend vasp" in err and "defaults to --backend feff" in err


def test_xanes_plot_offers_no_mode_or_fwhm():
    """mu(E) is a XANES spectrum's only view (no k axis to weight, nothing
    to transform), and it is already broadened."""
    parser = cli.build_parser()
    args = parser.parse_args(["xanes", "plot", "--input", "a.json", "--output", "b.png"])
    assert args.mode == "xas"
    assert args.fwhm is None
    for flag in (["--mode", "exafs-k"], ["--fwhm", "0.5"]):
        with pytest.raises(SystemExit):
            parser.parse_args(["xanes", "plot", "--input", "a.json", "--output", "b.png", *flag])


def test_exafs_plot_defaults_to_the_k_space_view():
    """`spec xas plot` defaults to mu(E), which an EXAFS spectrum does not
    have; the region command therefore defaults to what it does have."""
    parser = cli.build_parser()
    args = parser.parse_args(["exafs", "plot", "--input", "a.json", "--output", "b.png"])
    assert args.mode == "exafs-k"
    assert parser.parse_args(
        ["exafs", "plot", "--mode", "exafs-r", "--input", "a.json", "--output", "b.png"]
    ).mode == "exafs-r"
    with pytest.raises(SystemExit):  # mu(E) is not a view of chi(k)
        parser.parse_args(["exafs", "plot", "--mode", "xas", "--input", "a.json", "--output", "b.png"])


def test_xas_plot_keeps_every_flag_and_default_it_had():
    """The compatibility half of the change: `spec xas` is the generic entry
    point, so nothing about it moves."""
    parser = cli.build_parser()
    args = parser.parse_args(["xas", "plot", "--input", "a.json", "--output", "b.png"])
    assert args.mode == "xas"
    assert hasattr(args, "fwhm")  # still offered here, and still rejected with a reason
    for mode in ("xas", "exafs-k", "exafs-r"):
        assert parser.parse_args(
            ["xas", "plot", "--mode", mode, "--input", "a.json", "--output", "b.png"]
        ).mode == mode


def test_region_parse_refuses_the_other_regions_directory(cdte_contcar, tmp_path):
    """`parse` dispatches on the manifest, so it would happily hand back
    mu(E) to someone who typed `spec exafs parse`. The Spectrum JSON that
    produces is mislabelled everywhere downstream, so a named region
    asserts on what it was given."""
    import numpy as np
    from pymatgen.core import Structure

    from doped_spectra.xas import generate_xas_calculation

    structure = Structure.from_file(cdte_contcar)
    xanes_dir = tmp_path / "xanes_run"
    generate_xas_calculation(
        structure, None, "Te", xanes_dir, backend="feff", cluster_radius=5.0,
        feff_spectrum="XANES",
    )
    energies = np.linspace(31800.0, 31900.0, 21)
    for site_dir in sorted(p for p in xanes_dir.iterdir() if p.is_dir()):
        np.savetxt(
            site_dir / "xmu.dat",
            np.column_stack([
                energies, energies - 31810.0, np.sqrt(np.abs(energies - 31810.0) * 0.2625),
                np.ones_like(energies), np.ones_like(energies), np.zeros_like(energies),
            ]),
            fmt="%.6f",
        )

    # The region that matches, and the generic entry point, both work.
    assert cli.main(["xanes", "parse", "--dir", str(xanes_dir), "--output", str(tmp_path / "a.json")]) == 0
    assert cli.main(["xas", "parse", "--dir", str(xanes_dir), "--output", str(tmp_path / "b.json")]) == 0
    # The one that does not, refuses -- and writes nothing.
    mislabelled = tmp_path / "c.json"
    assert cli.main(["exafs", "parse", "--dir", str(xanes_dir), "--output", str(mislabelled)]) == 2
    assert not mislabelled.exists()


def test_info_reports_the_feff_binary_as_an_external_dependency(capsys):
    """FEFF is not pip-installable, so `spec info` -- the "what actually
    works here" command -- has to say where it comes from and that setup/
    parse work without it."""
    assert cli.main(["info"]) == 0
    out = capsys.readouterr().out
    assert "FEFF binary" in out
    assert "not a pip dependency" in out or "[OK]      FEFF binary" in out


# ---------------------------------------------------------------------------
# Legend labels: never assert "defect" about a spectrum that never said so
# ---------------------------------------------------------------------------
#
# A real bug that reached a talk: two Na4Fe3(PO4)2(P2O7) *host* figures
# (no defect anywhere in the calculation) were captioned "defect",
# because `spec ... plot` hardcoded that label for whatever --input it
# was given. `spec xas plot` had already been fixed to read the
# manifest; the generic path and the EXAFS path had not.


def _photoemission_like_spectrum(**metadata):
    """A spectrum shaped like one `photoemission_spectrum` returns from a
    bare vasprun.xml: no manifest, so nothing recording defect-ness."""
    import numpy as np

    from doped_spectra.core import Spectrum

    return Spectrum(
        positions=np.linspace(-2.0, 6.0, 32),
        intensities=np.ones(32),
        kind="photoemission",
        units="eV",
        is_stick=False,
        metadata={"technique": "photoemission", **metadata},
    )


def test_default_label_does_not_claim_defect_without_evidence():
    """The host-material case. Nothing in the metadata says "defect", so
    nothing in the legend may either."""
    label = cli._default_plot_label(_photoemission_like_spectrum())
    assert label != "defect"
    assert label == "photoemission"  # the spectrum's own kind: bland, true


def test_default_label_prefers_the_callers_fallback():
    """The CLI passes the input file's stem, which is whatever the user
    named the thing they are plotting -- more informative than the kind
    and still not an assertion about the physics."""
    spectrum = _photoemission_like_spectrum()
    assert cli._default_plot_label(spectrum, fallback="nfpp_host_alka") == "nfpp_host_alka"


def test_default_label_says_defect_when_the_manifest_recorded_one():
    """The other direction: a manifest that *did* record a defect still
    gets the short, useful label."""
    spectrum = _photoemission_like_spectrum(is_defect_calculation=True)
    assert cli._default_plot_label(spectrum) == "defect"
    # ...and it wins over a fallback, since it is the more specific fact.
    assert cli._default_plot_label(spectrum, fallback="whatever") == "defect"


def test_default_label_uses_what_the_metadata_does_know():
    """With no fallback, an XAS absorber/edge or a photoemission regime
    beats the generic kind."""
    import numpy as np

    from doped_spectra.core import Spectrum

    xas = Spectrum(
        positions=np.linspace(30000, 30100, 16), intensities=np.ones(16),
        kind="xas", units="eV", is_stick=False,
        metadata={"absorber_species": "Te", "edge": "K", "is_defect_calculation": False},
    )
    assert cli._default_plot_label(xas) == "Te K"
    assert cli._default_plot_label(_photoemission_like_spectrum(regime="alka")) == "alka"


def test_plot_generic_labels_a_host_spectrum_by_its_filename(tmp_path):
    """End to end through the CLI, which is where the bug actually bit."""
    spectrum = _photoemission_like_spectrum()
    path = tmp_path / "nfpp_host_alka.json"
    path.write_text(
        json.dumps(
            {
                "positions": list(spectrum.positions),
                "intensities": list(spectrum.intensities),
                "kind": spectrum.kind,
                "units": spectrum.units,
                "is_stick": spectrum.is_stick,
                "metadata": {"technique": "photoemission"},
            }
        )
    )
    out = tmp_path / "fig.png"
    assert cli.main(["photoemission", "plot", "--input", str(path), "--output", str(out)]) == 0
    assert out.exists()


# ---------------------------------------------------------------------------
# The doped route: --from-json / --defect-entry, and `spec list`
# ---------------------------------------------------------------------------
#
# The file route stays the default and must be unaffected; these check
# both halves of that.


@pytest.fixture
def doped_json(tmp_path):
    """A doped JSON holding one neutral and one charged v_Cd."""
    pytest.importorskip("doped")
    from doped.core import Defect, DefectEntry
    from monty.serialization import dumpfn
    from pymatgen.analysis.defects.core import Vacancy
    from pymatgen.core.entries import ComputedStructureEntry

    bulk = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    bulk.make_supercell([2, 2, 2])
    defective = bulk.copy()
    defective.remove_sites([0])
    pmg_defect = Vacancy(structure=bulk, site=bulk[0])

    entries = {}
    for charge in (0, -2):
        entry = DefectEntry(
            defect=(
                Defect.from_pmg_defect(pmg_defect)
                if hasattr(Defect, "from_pmg_defect")
                else pmg_defect
            ),
            charge_state=charge,
            sc_entry=ComputedStructureEntry(defective, energy=-1.0),
            sc_defect_frac_coords=(0.0, 0.0, 0.0),
            name=f"v_Cd_{charge}",
        )
        entry.defect_supercell = defective
        entry.bulk_supercell = bulk
        entries[entry.name] = entry

    path = tmp_path / "defects.json"
    dumpfn(entries, str(path))
    return path


def test_xanes_setup_from_a_magnetic_doped_entry_records_feff_ran_without_spin(doped_json, tmp_path):
    """The FEFF route takes no INCAR, so a magnetic source's spin is not
    inherited: the setup warns, and the manifest carries the record."""
    import yaml
    from monty.serialization import dumpfn, loadfn

    entries = loadfn(str(doped_json))
    entries["v_Cd_0"].calculation_metadata = {
        "run_metadata": {"defect_incar": {"ISPIN": 2, "MAGMOM": [0.0] * 31 + [1.0] * 32}}
    }
    dumpfn(entries, str(doped_json))

    out = tmp_path / "xanes"
    with pytest.warns(UserWarning, match="without spin"):
        assert cli.main([
            "xanes", "setup", "--from-json", str(doped_json), "--defect-entry", "v_Cd_0",
            "--absorber-species", "Te", "--cluster-radius", "4.0", "--max-radius", "3.0",
            "--output-dir", str(out),
        ]) == 0
    provenance = yaml.safe_load((out / "xas_manifest.yaml").read_text())["provenance"]
    assert provenance["spin_treatment"] == "none"
    assert provenance["source_magnetism"] == "magnetic"


def test_list_shows_the_names_to_pass_to_defect_entry(doped_json, capsys):
    assert cli.main(["list", "--from-json", str(doped_json)]) == 0
    out = capsys.readouterr().out
    assert "v_Cd_0" in out and "v_Cd_-2" in out
    # Not called "converged": a JSON cannot say that.
    assert "generated only (no output)" in out
    assert "--defect-entry" in out  # the copy-pasteable next command


def test_list_filters_by_charge(doped_json, capsys):
    assert cli.main(["list", "--from-json", str(doped_json), "--charge", "-2"]) == 0
    out = capsys.readouterr().out
    assert "v_Cd_-2" in out and "v_Cd_0 " not in out


def test_setup_from_json_matches_the_file_route_exactly(doped_json, tmp_path):
    """The CLI-level version of test_from_doped's round trip: the two
    routes must write the same directory."""
    import filecmp

    from doped_spectra.from_doped import defect_context, load_defect_entries

    via_doped = tmp_path / "a"
    assert cli.main([
        "nmr", "setup", "--from-json", str(doped_json),
        "--defect-entry", "v_Cd_0", "--output-dir", str(via_doped),
    ]) == 0

    contcar = tmp_path / "CONTCAR"
    entry = load_defect_entries(doped_json)["v_Cd_0"]
    defect_context(entry).structure.to(filename=str(contcar), fmt="poscar")
    via_files = tmp_path / "b"
    assert cli.main([
        "nmr", "setup", "--structure", str(contcar), "--output-dir", str(via_files),
    ]) == 0

    doped_names = sorted(p.name for p in via_doped.iterdir())
    file_names = sorted(p.name for p in via_files.iterdir())

    # The doped route writes exactly one extra file, by design: the
    # inherited-INCAR provenance sidecar, which the file route has
    # nothing to put in. Named explicitly so that a second unexpected
    # difference fails here instead of being absorbed.
    assert set(doped_names) - set(file_names) == {"doped_provenance.yaml"}
    assert set(file_names) - set(doped_names) == set()

    for name in file_names:
        assert filecmp.cmp(via_doped / name, via_files / name, shallow=False), name


# ---------------------------------------------------------------------------
# ir parse --born-from: the parse-side counterpart of the setup-side
# charged-cell guard below. See doped_spectra/ir.py's module docstring.
# ---------------------------------------------------------------------------


def _finish_ir_dir(structure_path, out, seed, with_born):
    """Run `spec ir setup` and fill the directory with fake but
    format-correct VASP output, reusing tests/test_ir.py's writers so
    there is one definition of what a fake vasprun.xml looks like."""
    import numpy as np
    from pymatgen.core import Structure

    from test_ir import _fake_forces_vasprun, _fake_lepsilon_vasprun

    assert cli.main([
        "ir", "setup", "--structure", str(structure_path), "--output-dir", str(out),
    ]) == 0

    structure = Structure.from_file(str(structure_path))
    rng = np.random.default_rng(seed)
    for d in sorted((out / "phonon_displacements").glob("disp-*")):
        forces = rng.normal(scale=0.02, size=(len(structure), 3))
        (d / "vasprun.xml").write_text(
            _fake_forces_vasprun(forces, structure.frac_coords)
        )
    if with_born:
        born = rng.normal(scale=0.5, size=(len(structure), 3, 3))
        born -= born.mean(axis=0, keepdims=True)
        (out / "born_charges" / "vasprun.xml").write_text(
            _fake_lepsilon_vasprun(born, np.eye(3) * 7.0)
        )
    return out


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_ir_parse_born_from_round_trip(cdte_contcar, tmp_path):
    pytest.importorskip("phonopy")
    receiver = _finish_ir_dir(cdte_contcar, tmp_path / "ir_charged", 5, with_born=False)
    donor = _finish_ir_dir(cdte_contcar, tmp_path / "ir_neutral", 6, with_born=True)

    spectrum_path = tmp_path / "spectrum.json"
    assert cli.main([
        "ir", "parse", "--dir", str(receiver), "--born-from", str(donor),
        "--output", str(spectrum_path),
    ]) == 0

    data = json.loads(spectrum_path.read_text())
    assert data["metadata"]["born_from"] == str(donor.resolve())
    assert data["metadata"]["epsilon_electronic_from"] == str(donor.resolve())
    assert "identify modes" in data["metadata"]["born_approximation"]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_ir_parse_without_born_from_writes_no_donor_metadata(cdte_contcar, tmp_path):
    pytest.importorskip("phonopy")
    out = _finish_ir_dir(cdte_contcar, tmp_path / "ir", 5, with_born=True)

    spectrum_path = tmp_path / "spectrum.json"
    assert cli.main([
        "ir", "parse", "--dir", str(out), "--output", str(spectrum_path),
    ]) == 0

    metadata = json.loads(spectrum_path.read_text())["metadata"]
    assert "born_from" not in metadata
    assert "born_approximation" not in metadata
    # The sum-rule diagnostic, by contrast, is written on every path.
    assert metadata["born_charge_sum"] == pytest.approx(0.0, abs=1e-7)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_ir_parse_born_from_refuses_an_incompatible_cell(
    cdte_contcar, cdte_supercell_contcar, tmp_path, capsys
):
    """Exit 1, not 2: a data/physics problem, the same status every other
    failure from the underlying Python API gets (see cli.main)."""
    pytest.importorskip("phonopy")
    receiver = _finish_ir_dir(cdte_contcar, tmp_path / "ir_charged", 5, with_born=False)
    donor = _finish_ir_dir(
        cdte_supercell_contcar, tmp_path / "ir_bulk", 6, with_born=True
    )

    assert cli.main([
        "ir", "parse", "--dir", str(receiver), "--born-from", str(donor),
    ]) == 1
    err = capsys.readouterr().err
    assert "has 64 atoms" in err
    assert "are for 8" in err


@pytest.fixture
def hybrid_json(tmp_path):
    """A doped JSON whose entry was parsed from a *hybrid* calculation."""
    pytest.importorskip("doped")
    from doped.core import Defect, DefectEntry
    from monty.serialization import dumpfn
    from pymatgen.analysis.defects.core import Vacancy
    from pymatgen.core.entries import ComputedStructureEntry

    bulk = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    bulk.make_supercell([2, 2, 2])
    defective = bulk.copy()
    defective.remove_sites([0])
    pmg_defect = Vacancy(structure=bulk, site=bulk[0])

    entry = DefectEntry(
        defect=(
            Defect.from_pmg_defect(pmg_defect)
            if hasattr(Defect, "from_pmg_defect")
            else pmg_defect
        ),
        charge_state=0,
        sc_entry=ComputedStructureEntry(defective, energy=-1.0),
        sc_defect_frac_coords=(0.0, 0.0, 0.0),
        name="v_Cd_0",
    )
    entry.defect_supercell = defective
    entry.bulk_supercell = bulk
    entry.calculation_metadata = {
        "run_metadata": {"defect_incar": {"LHFCALC": True, "AEXX": 0.25}}
    }
    path = tmp_path / "hybrid.json"
    dumpfn({"v_Cd_0": entry}, str(path))
    return path


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_setup_from_json_refuses_ir_on_a_hybrid_structure(hybrid_json, tmp_path, capsys):
    """A structure relaxed with a hybrid, probed by LEPSILON, which has no
    hybrid implementation. Refused rather than warned about: the geometry
    encodes the functional's decision."""
    assert cli.main([
        "ir", "setup", "--from-json", str(hybrid_json), "--defect-entry", "v_Cd_0",
        "--output-dir", str(tmp_path / "ir"),
    ]) == 2
    err = capsys.readouterr().err
    assert "LHFCALC, AEXX" in err
    assert "--allow-mixed-theory" in err

    assert cli.main([
        "ir", "setup", "--from-json", str(hybrid_json), "--defect-entry", "v_Cd_0",
        "--output-dir", str(tmp_path / "ir2"), "--allow-mixed-theory",
    ]) == 0


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_setup_from_json_allows_xps_on_a_hybrid_structure(hybrid_json, tmp_path):
    """XPS has no hybrid restriction, so it is not guarded. The existing
    "these tags are not carried over" warning still fires -- a warning is
    the right response where the route is valid and only the level of
    theory differs."""
    assert cli.main([
        "xps", "setup", "--from-json", str(hybrid_json), "--defect-entry", "v_Cd_0",
        "--output-dir", str(tmp_path / "xps"),
    ]) == 0


def test_setup_from_json_refuses_ir_on_a_charged_cell(doped_json, tmp_path):
    """The guard the charge state unlocks, through the CLI. Overriding it
    still needs the electron count: this generated entry carries no INCAR,
    so NELECT is given explicitly (Cd31Te32 is 564 electrons neutral)."""
    assert cli.main([
        "ir", "setup", "--from-json", str(doped_json),
        "--defect-entry", "v_Cd_-2", "--output-dir", str(tmp_path / "ir"),
    ]) == 2
    assert cli.main([
        "ir", "setup", "--from-json", str(doped_json), "--defect-entry", "v_Cd_-2",
        "--output-dir", str(tmp_path / "ir2"), "--allow-charged", "--incar", "NELECT=566",
    ]) == 0
    assert "NELECT = 566" in (tmp_path / "ir2" / "born_charges" / "INCAR").read_text()


# Minimal POTCAR text: what neutral_nelect reads (one block per species,
# the ZVAL line and the end-of-dataset marker), nothing else.
_FAKE_CDTE_POTCAR = (
    "  PAW_PBE Cd 06Sep2000\n   POMASS =  112.411; ZVAL   =   12.000    mass and valenz\n"
    " End of Dataset\n"
    "  PAW_PBE Te 08Apr2002\n   POMASS =  127.600; ZVAL   =    6.000    mass and valenz\n"
    " End of Dataset\n"
)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_charged_entry_never_reaches_vasp_without_its_electron_count(doped_json, tmp_path, capsys):
    """Regression: NELECT was neither inherited nor computed, so every
    calculation set up from a charged entry ran at the NEUTRAL electron
    count. A charged entry with no source NELECT and no POTCAR is now
    refused; with a POTCAR, NELECT = neutral - q is written."""
    assert cli.main([
        "xps", "setup", "--from-json", str(doped_json), "--defect-entry", "v_Cd_-2",
        "--output-dir", str(tmp_path / "refused"),
    ]) == 2
    assert "runs the NEUTRAL cell" in capsys.readouterr().err

    potcar = tmp_path / "POTCAR"
    potcar.write_text(_FAKE_CDTE_POTCAR)
    assert cli.main([
        "xps", "setup", "--from-json", str(doped_json), "--defect-entry", "v_Cd_-2",
        "--output-dir", str(tmp_path / "xps"), "--potcar", str(potcar),
    ]) == 0
    assert "NELECT = 566" in (tmp_path / "xps" / "INCAR").read_text()
    provenance = yaml.safe_load((tmp_path / "xps" / "doped_provenance.yaml").read_text())
    assert provenance["electron_count"]["value"] == 566
    assert "minus charge state -2" in provenance["electron_count"]["source"]

    # The neutral entry is untouched: VASP's own default count, no NELECT line.
    assert cli.main([
        "xps", "setup", "--from-json", str(doped_json), "--defect-entry", "v_Cd_0",
        "--output-dir", str(tmp_path / "neutral"),
    ]) == 0
    assert "NELECT" not in (tmp_path / "neutral" / "INCAR").read_text()


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(("method", "expected"), [("xch", 567), ("fch", 566)])
def test_a_charged_core_hole_cell_gets_the_core_hole_count(doped_json, tmp_path, method, expected):
    """v_Cd_-2 runs at 566 electrons in its ground state. With a core hole,
    XCH adds the excited electron (567) and FCH keeps 566 -- and because
    the count has to be written for a charged cell, VASP's own +CLZ (which
    only applies to its default count) cannot be relied on."""
    potcar = tmp_path / "POTCAR"
    potcar.write_text(_FAKE_CDTE_POTCAR)
    out = tmp_path / method
    assert cli.main([
        "xas", "setup", "--from-json", str(doped_json), "--defect-entry", "v_Cd_-2",
        "--absorber-species", "Te", "--potcar", str(potcar), "--method", method,
        "--max-radius", "3", "--output-dir", str(out),
    ]) == 0
    incars = sorted(out.glob("site-*/INCAR"))
    assert incars
    for incar in incars:
        assert f"NELECT = {float(expected)}" in incar.read_text()


@pytest.fixture
def charged_hybrid_json(tmp_path):
    """v_Cd_-2 parsed from a hybrid calculation: two independent reasons
    to refuse IR, each with its own flag."""
    pytest.importorskip("doped")
    from doped.core import Defect, DefectEntry
    from monty.serialization import dumpfn
    from pymatgen.analysis.defects.core import Vacancy
    from pymatgen.core.entries import ComputedStructureEntry

    bulk = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    bulk.make_supercell([2, 2, 2])
    defective = bulk.copy()
    defective.remove_sites([0])
    pmg_defect = Vacancy(structure=bulk, site=bulk[0])
    entry = DefectEntry(
        defect=(
            Defect.from_pmg_defect(pmg_defect)
            if hasattr(Defect, "from_pmg_defect")
            else pmg_defect
        ),
        charge_state=-2,
        sc_entry=ComputedStructureEntry(defective, energy=-1.0),
        sc_defect_frac_coords=(0.0, 0.0, 0.0),
        name="v_Cd_-2",
    )
    entry.defect_supercell = defective
    entry.bulk_supercell = bulk
    entry.calculation_metadata = {
        "run_metadata": {"defect_incar": {"LHFCALC": True, "AEXX": 0.25, "NELECT": 566}}
    }
    path = tmp_path / "charged_hybrid.json"
    dumpfn({"v_Cd_-2": entry}, str(path))
    return path


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_each_refusal_needs_its_own_flag_through_the_cli(charged_hybrid_json, tmp_path, capsys):
    """Regression: --allow-charged used to wave a charged *hybrid* entry
    straight through, because the CLI asked which single flag answered the
    first refusal raised. Both reasons now have to be waived by name."""
    base = [
        "ir", "setup", "--from-json", str(charged_hybrid_json), "--defect-entry", "v_Cd_-2",
    ]
    assert cli.main([*base, "--output-dir", str(tmp_path / "a"), "--allow-charged"]) == 2
    assert "no hybrid route" in capsys.readouterr().err
    assert cli.main([*base, "--output-dir", str(tmp_path / "b"), "--allow-mixed-theory"]) == 2
    assert "charge state -2" in capsys.readouterr().err
    _assert_dir_empty_or_absent(tmp_path / "a")
    assert cli.main([
        *base, "--output-dir", str(tmp_path / "c"), "--allow-charged", "--allow-mixed-theory",
    ]) == 0
    # The source's own NELECT reached both steps (same cell, same charge),
    # and the sidecar records each step's count, not just the last one.
    assert "NELECT = 566" in (tmp_path / "c" / "born_charges" / "INCAR").read_text()
    provenance = yaml.safe_load((tmp_path / "c" / "doped_provenance.yaml").read_text())
    counts = provenance["electron_count"]
    assert set(counts) == {"phonon_displacements", "born_charges"}
    assert all(step["value"] == 566 for step in counts.values())
    assert "NOT checked against a POTCAR" in counts["born_charges"]["source"]


def test_ir_incar_reaches_the_born_step_too(cdte_contcar, tmp_path):
    """Regression: --incar/--encut/--ispin reached the displacements only,
    so `--ispin 2` gave a spin-polarised force set and a non-spin-polarised
    LEPSILON. --born-incar still overrides on top, for that step alone."""
    from pymatgen.io.vasp.inputs import Incar

    out = tmp_path / "ir"
    assert cli.main([
        "ir", "setup", "--structure", str(cdte_contcar), "--output-dir", str(out),
        "--ispin", "2", "--incar", "ENCUT=520", "--born-incar", "ENCUT=600",
    ]) == 0
    born = Incar.from_file(out / "born_charges" / "INCAR")
    (first_disp,) = sorted(out.glob("phonon_displacements/disp-*/INCAR"))[:1]
    disp = Incar.from_file(first_disp)
    assert born["ISPIN"] == 2 and disp["ISPIN"] == 2
    assert disp["ENCUT"] == 520 and born["ENCUT"] == 600


def test_structure_route_nmr_shielding_warns_when_a_moment_is_possible(tmp_path, cdte_contcar):
    """The --structure route has no source INCAR to read, so it cannot
    refuse a magnetic cell; it now says when one is possible. Group 12 is
    left out (Cd's d10 shell), or every CdTe setup would warn."""
    fe = Structure(Lattice.cubic(4.0), ["Fe", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    fe_path = tmp_path / "FeO_CONTCAR"
    fe.to(filename=str(fe_path), fmt="poscar")
    with pytest.warns(UserWarning, match="containing Fe, which can carry a local moment"):
        assert cli.main([
            "nmr", "setup", "--structure", str(fe_path), "--output-dir", str(tmp_path / "fe"),
        ]) == 0

    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert cli.main([
            "nmr", "setup", "--structure", str(cdte_contcar), "--output-dir", str(tmp_path / "cdte"),
        ]) == 0
    assert not [w for w in caught if "local moment" in str(w.message)]
    # An explicit ISPIN is a decision, not an oversight: no warning either.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert cli.main([
            "nmr", "setup", "--structure", str(fe_path), "--output-dir", str(tmp_path / "fe1"),
            "--ispin", "1",
        ]) == 0
    assert not [w for w in caught if "local moment" in str(w.message)]


def test_from_json_without_defect_entry_is_an_error(doped_json, tmp_path):
    assert cli.main([
        "nmr", "setup", "--from-json", str(doped_json), "--output-dir", str(tmp_path / "x"),
    ]) == 2


def test_unknown_defect_entry_names_the_near_misses(doped_json, tmp_path, capsys):
    assert cli.main([
        "nmr", "setup", "--from-json", str(doped_json),
        "--defect-entry", "v_Cd_+9", "--output-dir", str(tmp_path / "y"),
    ]) == 2
    assert "v_Cd_0" in capsys.readouterr().err


def test_setup_still_requires_a_structure_when_no_json_is_given(tmp_path):
    """The regression that matters most: the file route is the default
    and is unchanged. --structure stopped being argparse-required so
    that --from-json could replace it, so the requirement has to be
    enforced (and reported) by hand."""
    assert cli.main(["nmr", "setup", "--output-dir", str(tmp_path / "z")]) == 2


def test_relaxed_structure_overrides_the_entrys_generated_supercell(doped_json, tmp_path):
    """--structure alongside --from-json substitutes a relaxed CONTCAR
    while keeping the entry's coordinates and charge."""
    from doped_spectra.from_doped import defect_context, load_defect_entries

    entry = load_defect_entries(doped_json)["v_Cd_0"]
    relaxed = defect_context(entry).structure.copy()
    relaxed.translate_sites([5], [0.02, 0.0, 0.0], frac_coords=True)
    contcar = tmp_path / "CONTCAR"
    relaxed.to(filename=str(contcar), fmt="poscar")

    out = tmp_path / "nmr"
    assert cli.main([
        "nmr", "setup", "--from-json", str(doped_json), "--defect-entry", "v_Cd_0",
        "--structure", str(contcar), "--output-dir", str(out),
    ]) == 0
    import numpy as np

    written = Structure.from_file(out / "POSCAR")
    assert np.allclose(written.frac_coords, relaxed.frac_coords, atol=1e-6)


@pytest.fixture
def magnetic_doped_json(tmp_path):
    """An entry whose *source calculation* declares the system magnetic --
    ISPIN=2 with non-zero MAGMOM, as NFPP's own INCAR did."""
    pytest.importorskip("doped")
    from doped.core import Defect, DefectEntry
    from monty.serialization import dumpfn
    from pymatgen.analysis.defects.core import Vacancy
    from pymatgen.core.entries import ComputedStructureEntry

    bulk = Structure(
        Lattice.cubic(8.0), ["Na"] * 3 + ["Fe"] * 3 + ["O"] * 2,
        [[i / 8, 0, 0] for i in range(8)],
    )
    defective = bulk.copy()
    defective.remove_sites([0])
    pmg_defect = Vacancy(structure=bulk, site=bulk[0])
    entry = DefectEntry(
        defect=(
            Defect.from_pmg_defect(pmg_defect)
            if hasattr(Defect, "from_pmg_defect")
            else pmg_defect
        ),
        charge_state=0,
        sc_entry=ComputedStructureEntry(defective, energy=-1.0),
        sc_defect_frac_coords=(0.0, 0.0, 0.0),
        name="Nb_Fe_0",
    )
    entry.defect_supercell = defective
    entry.bulk_supercell = bulk
    entry.calculation_metadata = {
        "run_metadata": {
            "defect_incar": {
                "ISPIN": 2,
                "MAGMOM": [0.0, 0.0, 4.0, 4.0, 4.0, 0.0, 0.0],
                "LDAU": True,
                "ENCUT": 520.0,
                "IBRION": 2,
                "NSW": 200,
                "NCORE": 16,
            }
        }
    }
    path = tmp_path / "magnetic.json"
    dumpfn({entry.name: entry}, str(path))
    return path


def test_nmr_setup_refuses_a_magnetic_entry(magnetic_doped_json, tmp_path, capsys):
    """The gap this closes: nmr_validity guards at PARSE time, by reading
    occupations out of a finished OUTCAR, so it can say nothing before
    the run -- which is when it would save the hours."""
    assert cli.main([
        "nmr", "setup", "--from-json", str(magnetic_doped_json),
        "--defect-entry", "Nb_Fe_0", "--output-dir", str(tmp_path / "a"),
    ]) == 2
    assert "LCHIMAG is the wrong quantity" in capsys.readouterr().err


def test_nmr_setup_allows_efg_on_a_magnetic_entry(magnetic_doped_json, tmp_path):
    assert cli.main([
        "nmr", "setup", "--from-json", str(magnetic_doped_json),
        "--defect-entry", "Nb_Fe_0", "--calc-type", "efg",
        "--output-dir", str(tmp_path / "b"),
    ]) == 0


def test_setup_inherits_the_source_calculations_physics(magnetic_doped_json, tmp_path):
    """The propagation half. Without it the generated INCAR had no ISPIN
    at all, so VASP ran a 3-Fe cell non-spin-polarised."""
    from pymatgen.io.vasp.inputs import Incar

    out = tmp_path / "efg"
    assert cli.main([
        "nmr", "setup", "--from-json", str(magnetic_doped_json),
        "--defect-entry", "Nb_Fe_0", "--calc-type", "efg", "--output-dir", str(out),
    ]) == 0
    incar = Incar.from_file(out / "INCAR")
    assert incar["ISPIN"] == 2
    assert incar["MAGMOM"] == [0.0, 0.0, 4.0, 4.0, 4.0, 0.0, 0.0]
    assert incar["ENCUT"] == 520.0
    assert incar["LDAU"] is True
    # ...and the tags that must not travel did not.
    assert incar.get("NCORE") is None
    assert incar.get("NSW") in (0, None)  # the technique's own, not the source's 200
    assert incar["EDIFF"] == 1e-08  # this package's, not the source's 1e-05


def test_setup_writes_a_provenance_sidecar(magnetic_doped_json, tmp_path):
    """What was inherited and what was not, recorded beside the manifest
    -- a sidecar rather than a manifest field, because the file route
    cannot produce it and the adapter must not force seven modules to
    grow a key."""
    import yaml

    out = tmp_path / "efg"
    assert cli.main([
        "nmr", "setup", "--from-json", str(magnetic_doped_json),
        "--defect-entry", "Nb_Fe_0", "--calc-type", "efg", "--output-dir", str(out),
    ]) == 0
    payload = yaml.safe_load((out / "doped_provenance.yaml").read_text())
    assert payload["magnetism"]["state"] == "magnetic"
    assert "ISPIN" in payload["incar"]["inherited_from_source_calculation"]
    skipped = " ".join(payload["incar"]["not_inherited"])
    assert "NCORE" in skipped and "IBRION" in skipped


def test_user_incar_still_beats_the_inherited_value(magnetic_doped_json, tmp_path):
    """Priority: package defaults < source calculation < --incar. This is
    also the only coherent way past the shielding guard -- deliberately
    asking for the non-spin-polarised orbital term."""
    from pymatgen.io.vasp.inputs import Incar

    out = tmp_path / "c"
    assert cli.main([
        "nmr", "setup", "--from-json", str(magnetic_doped_json),
        "--defect-entry", "Nb_Fe_0", "--output-dir", str(out),
        "--allow-magnetic", "--incar", "ISPIN=1",
    ]) == 0
    incar = Incar.from_file(out / "INCAR")
    assert incar["ISPIN"] == 1  # the user's
    assert incar["ENCUT"] == 520.0  # still the source's


def test_file_route_inherits_nothing_and_writes_no_sidecar(cdte_contcar, tmp_path):
    """The regression that matters: none of this reaches the plain
    --structure route, which has no entry to inherit from."""
    from pymatgen.io.vasp.inputs import Incar

    out = tmp_path / "plain"
    assert cli.main(["nmr", "setup", "--structure", str(cdte_contcar), "--output-dir", str(out)]) == 0
    assert not (out / "doped_provenance.yaml").exists()
    assert "ISPIN" not in Incar.from_file(out / "INCAR")


# ---------------------------------------------------------------------------
# What the doped route decides for itself: --max-radius for a lone dopant,
# a neutral FEFF cluster, and LDAUPRINT = 0
# ---------------------------------------------------------------------------


@pytest.fixture
def dopant_json(tmp_path):
    """Zn_Cd in CdTe, neutral and +1, each source INCAR a +U, spin-
    polarised run with LDAUPRINT = 2. The charged cell carries its net
    charge on the Structure, as a doped entry for a charged defect can."""
    pytest.importorskip("doped")
    from doped.core import Defect, DefectEntry
    from monty.serialization import dumpfn
    from pymatgen.analysis.defects.core import Substitution
    from pymatgen.core import PeriodicSite
    from pymatgen.core.entries import ComputedStructureEntry

    bulk = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    bulk.make_supercell([2, 2, 2])
    doped_cell = bulk.copy()
    doped_cell.replace(0, "Zn")
    pmg_defect = Substitution(
        structure=bulk, site=PeriodicSite("Zn", bulk[0].frac_coords, bulk.lattice)
    )

    entries = {}
    for charge in (0, 1):
        cell = doped_cell.copy()
        if charge:
            cell.set_charge(charge)
        name = f"Zn_Cd_{charge:+d}" if charge else "Zn_Cd_0"
        entry = DefectEntry(
            defect=(
                Defect.from_pmg_defect(pmg_defect)
                if hasattr(Defect, "from_pmg_defect")
                else pmg_defect
            ),
            charge_state=charge,
            sc_entry=ComputedStructureEntry(cell, energy=-1.0),
            sc_defect_frac_coords=tuple(bulk[0].frac_coords),
            name=name,
        )
        entry.defect_supercell = cell
        entry.bulk_supercell = bulk
        incar = {"ISPIN": 2, "LDAU": True, "LDAUTYPE": 2, "LDAUPRINT": 2}
        entry.calculation_metadata = {"run_metadata": {"defect_incar": incar}}
        entries[name] = entry

    path = tmp_path / "dopant.json"
    dumpfn(entries, str(path))
    return path


def _xps_setup(json_path, name, out, *extra):
    return cli.main([
        "xps", "setup", "--from-json", str(json_path), "--defect-entry", name,
        "--output-dir", str(out), *extra,
    ])


@pytest.mark.parametrize("command", ["xanes", "exafs"])
def test_from_json_defaults_max_radius_to_the_lone_dopant(dopant_json, tmp_path, command):
    """--from-json supplies the defect position; FEFF wants a radius with
    it. For the dopant itself, alone in the cell, the radius that selects
    just that atom is not a choice, so it is filled in."""
    out = tmp_path / command
    assert cli.main([
        command, "setup", "--from-json", str(dopant_json), "--defect-entry", "Zn_Cd_0",
        "--absorber-species", "Zn", "--output-dir", str(out),
    ]) == 0
    manifest = yaml.safe_load((out / "xas_manifest.yaml").read_text())
    radius = manifest["provenance"]["max_radius"]
    # Halfway from the Zn (on the defect site) to its Te neighbours, 2.806 A.
    assert radius == pytest.approx(6.48 * 3**0.5 / 4 / 2)
    [entry] = manifest["entries"]
    assert entry["distance_to_defect"] == pytest.approx(0.0)
    assert entry["is_representative"]


def test_from_json_keeps_an_explicit_max_radius(dopant_json, tmp_path):
    out = tmp_path / "xanes"
    assert cli.main([
        "xanes", "setup", "--from-json", str(dopant_json), "--defect-entry", "Zn_Cd_0",
        "--absorber-species", "Zn", "--max-radius", "4.0", "--output-dir", str(out),
    ]) == 0
    manifest = yaml.safe_load((out / "xas_manifest.yaml").read_text())
    assert manifest["provenance"]["max_radius"] == 4.0


@pytest.mark.parametrize("json_fixture, name, absorber", [
    ("dopant_json", "Zn_Cd_0", "Te"),  # a host species, 32 of it
    ("doped_json", "v_Cd_0", "Cd"),  # a vacancy: no atom on the site
])
def test_from_json_asks_for_max_radius_when_it_is_a_choice(
    json_fixture, name, absorber, tmp_path, capsys, request
):
    """With more than one absorber of the species, which of them count as
    near the defect is a judgement, so the error says what to add."""
    out = tmp_path / "xanes"
    assert cli.main([
        "xanes", "setup", "--from-json", str(request.getfixturevalue(json_fixture)),
        "--defect-entry", name, "--absorber-species", absorber, "--output-dir", str(out),
    ]) == 2
    err = capsys.readouterr().err
    assert "Add --max-radius" in err
    assert "atoms" in err and absorber in err
    _assert_dir_empty_or_absent(out)


def test_feff_setup_of_a_charged_entry_writes_a_neutral_cluster(dopant_json, tmp_path):
    """pymatgen's FEFF writer refuses a Structure with a net charge. The
    cluster has no counterpart for it, so the charge is dropped, said so,
    and recorded."""
    out = tmp_path / "xanes"
    with pytest.warns(UserWarning, match=r"net charge of \+1"):
        assert cli.main([
            "xanes", "setup", "--from-json", str(dopant_json), "--defect-entry", "Zn_Cd_+1",
            "--absorber-species", "Zn", "--allow-charged", "--output-dir", str(out),
        ]) == 0
    manifest = yaml.safe_load((out / "xas_manifest.yaml").read_text())
    assert manifest["provenance"]["net_charge_dropped"] == 1.0
    assert (out / manifest["entries"][0]["dir"] / "feff.inp").exists()
    # FEFF writes no INCAR, so its record says so, rather than listing tags
    # as inherited into a file that does not exist.
    assert not list(out.rglob("INCAR*"))
    payload = yaml.safe_load((out / "doped_provenance.yaml").read_text())
    assert set(payload["incar"]) == {"not_applicable"} and "kpoints" not in payload


def test_doped_route_sets_ldauprint_to_zero(dopant_json, tmp_path, capsys):
    """LDAUPRINT = 2 wrote 2.2 GB of OUTCAR on a 208-atom +U cell. It is
    no longer inherited, and is written as 0 wherever +U is on."""
    from pymatgen.io.vasp.inputs import Incar

    out = tmp_path / "xps"
    assert _xps_setup(dopant_json, "Zn_Cd_0", out) == 0
    incar = Incar.from_file(out / "INCAR")
    assert incar["LDAU"] is True
    assert incar["LDAUPRINT"] == 0
    assert "LDAUPRINT = 0" in capsys.readouterr().out

    payload = yaml.safe_load((out / "doped_provenance.yaml").read_text())
    record = payload["incar"]["set_for_this_entry"]["LDAUPRINT"]
    assert record["value"] == 0 and record["replaced"] == 2
    assert "2.2 GB" in record["why"]
    assert "LDAUPRINT" not in payload["incar"]["inherited_from_source_calculation"]
    assert any("LDAUPRINT" in tags for tags in payload["incar"]["not_inherited"])


def test_doped_route_keeps_an_explicit_ldauprint(dopant_json, tmp_path):
    from pymatgen.io.vasp.inputs import Incar

    out = tmp_path / "xps"
    assert _xps_setup(dopant_json, "Zn_Cd_0", out, "--incar", "LDAUPRINT=2") == 0
    assert Incar.from_file(out / "INCAR")["LDAUPRINT"] == 2
    payload = yaml.safe_load((out / "doped_provenance.yaml").read_text())
    assert payload["incar"]["set_for_this_entry"]["LDAUPRINT"]["set_explicitly"] is True


# ---------------------------------------------------------------------------
# --u-sweep: the same calculation at several Hubbard U values
# ---------------------------------------------------------------------------


@pytest.fixture
def nio_contcar(tmp_path):
    """Rock-salt NiO, written O-first so that the swept element is *not*
    the first species -- which is what makes the LDAUU ordering test
    able to fail."""
    lattice = Lattice.cubic(4.2)
    structure = Structure(lattice, ["O", "Ni"], [[0.5, 0.5, 0.5], [0, 0, 0]])
    structure.make_supercell([2, 2, 2])
    path = tmp_path / "NiO_CONTCAR"
    structure.to(filename=str(path), fmt="poscar")
    return path


def _incar_values(path, tag):
    for line in Path(path).read_text().splitlines():
        if line.strip().startswith(f"{tag} "):
            return line.split("=", 1)[1].split()
    return None


def test_u_sweep_writes_one_directory_per_value_and_a_manifest(nio_contcar, tmp_path):
    out = tmp_path / "sweep"
    assert cli.main([
        "xps", "setup", "--structure", str(nio_contcar),
        "--output-dir", str(out), "--u-sweep", "Ni:0,4,8",
    ]) == 0

    assert sorted(d.name for d in out.glob("U_*")) == ["U_0", "U_4", "U_8"]
    # Each is a complete, ordinary technique directory.
    for name in ("INCAR", "KPOINTS", "POSCAR", "xps_manifest.yaml"):
        assert (out / "U_4" / name).exists()

    manifest = yaml.safe_load((out / "u_sweep_manifest.yaml").read_text())
    assert manifest["provenance"]["element"] == "Ni"
    assert [e["u_eV"] for e in manifest["entries"]] == [0.0, 4.0, 8.0]


def test_u_sweep_writes_ldauu_in_potcar_species_order(nio_contcar, tmp_path):
    """The failure this ordering exists to prevent: LDAUU is positional,
    so putting the swept element's value in the wrong slot applies U to
    the other element and changes nothing visible. This structure is
    written O-first, so a naive "swept element goes first" would put U on
    oxygen."""
    out = tmp_path / "sweep"
    cli.main([
        "xps", "setup", "--structure", str(nio_contcar),
        "--output-dir", str(out), "--u-sweep", "Ni:0,6",
    ])

    from pymatgen.io.vasp.inputs import Poscar

    order = Poscar(Structure.from_file(str(nio_contcar))).site_symbols
    assert order == ["O", "Ni"]  # the premise of the test
    assert _incar_values(out / "U_6" / "INCAR", "LDAUU") == ["0.0", "6.0"]
    assert _incar_values(out / "U_6" / "INCAR", "LDAUL") == ["-1", "2"]
    assert _incar_values(out / "U_0" / "INCAR", "LDAUU") == ["0.0", "0.0"]


def test_u_sweep_leaves_an_explicit_incar_override_on_top(nio_contcar, tmp_path):
    """The sweep sets the U; the user still outranks it on everything
    else, including LDAUJ."""
    out = tmp_path / "sweep"
    cli.main([
        "xps", "setup", "--structure", str(nio_contcar), "--output-dir", str(out),
        "--u-sweep", "Ni:0,4", "--incar", "LDAUJ=[0.0, 1.0]",
    ])
    assert _incar_values(out / "U_4" / "INCAR", "LDAUJ") == ["0.0", "1.0"]


@pytest.mark.parametrize(
    ("spec", "fragment"),
    [
        ("Ni", "ELEMENT:U1,U2"),
        ("Ni:4", "at least two U values"),
        ("Ni:0,4,4", "repeated U values"),
        ("Ni:0,x", "must be numbers"),
        ("Fe:0,4", "not in this structure"),
        ("O:0,4", "p-block element"),
    ],
)
def test_u_sweep_refuses_a_spec_it_cannot_honour(
    nio_contcar, tmp_path, capsys, spec, fragment
):
    """Including the two that are physics rather than syntax: a U on an
    element that is not there, and a U on a p-block element, where there
    is no localised shell for it to correct."""
    assert cli.main([
        "xps", "setup", "--structure", str(nio_contcar),
        "--output-dir", str(tmp_path / "sweep"), "--u-sweep", spec,
    ]) == 2
    assert fragment in capsys.readouterr().err


def test_u_sweep_parse_aggregates_every_point(vcd_contcar, tmp_path):
    """On the v_Cd CdTe cell the rest of the XPS tests use, so what is
    being exercised is the sweep and not this technique's own
    referencing. Cd is d-block, so it is a legitimate thing to sweep."""
    out = tmp_path / "sweep"
    assert cli.main([
        "xps", "setup", "--structure", str(vcd_contcar),
        "--output-dir", str(out), "--u-sweep", "Cd:0,4",
    ]) == 0
    structure = Structure.from_file(str(vcd_contcar))
    for directory in out.glob("U_*"):
        _write_fake_xps_outcar(directory / "OUTCAR", len(structure))

    assert cli.main([
        "xps", "parse", "--dir", str(out), "--u-sweep",
        "--structure", str(vcd_contcar), "--defect-frac-coords", "0", "0", "0",
    ]) == 0

    # Each point still gets its own ordinary output...
    assert (out / "U_0" / "xps_spectrum.json").exists()
    assert (out / "U_4" / "xps_spectrum.json").exists()
    # ...and the overlay is the extra deliverable, in the {label: Spectrum}
    # shape plot_comparison already takes.
    combined = json.loads((out / "u_sweep_spectra.json").read_text())
    assert sorted(combined) == ["Cd U = 0 eV", "Cd U = 4 eV"]
    assert "positions" in combined["Cd U = 4 eV"]


def test_u_sweep_parse_needs_the_setup_manifest(tmp_path, capsys):
    (tmp_path / "notasweep").mkdir()
    assert cli.main([
        "xps", "parse", "--dir", str(tmp_path / "notasweep"), "--u-sweep",
        "--defect-frac-coords", "0", "0", "0",
    ]) == 1
    assert "run the setup stage with --u-sweep first" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# --force-ispin2 / DOPED_SPECTRA_FORCE_ISPIN2: ISPIN=2 with MAGMOM = N*0.0 in
# every INCAR a setup writes (docs/pitfalls.md, "Known issues")
# ---------------------------------------------------------------------------


def _incars_under(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): p.read_text() for p in sorted(root.rglob("INCAR"))}


def test_force_ispin2_flag_reaches_every_incar_a_setup_writes(cdte_contcar, tmp_path, capsys):
    """IR writes two different INCARs (phonon displacements and the
    LEPSILON born_charges run); both have to carry it, which is what
    implementing it once in inputs._merge buys."""
    natoms = len(Structure.from_file(cdte_contcar))
    out = tmp_path / "ir"
    assert cli.main(["ir", "setup", "--structure", str(cdte_contcar), "--output-dir", str(out),
                     "--force-ispin2"]) == 0
    incars = _incars_under(out)
    assert any(name.startswith("born_charges") for name in incars)
    assert any(name.startswith("phonon_displacements") for name in incars)
    for name, text in incars.items():
        assert "ISPIN = 2" in text, name
        assert f"MAGMOM = {natoms}*0.0" in text, name
    assert "ISPIN=2 forced by --force-ispin2" in capsys.readouterr().out


def test_without_force_ispin2_setup_incars_are_unchanged(cdte_contcar, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("DOPED_SPECTRA_FORCE_ISPIN2", raising=False)
    out = tmp_path / "ir"
    assert cli.main(["ir", "setup", "--structure", str(cdte_contcar), "--output-dir", str(out)]) == 0
    for name, text in _incars_under(out).items():
        assert "ISPIN" not in text, name
        assert "MAGMOM" not in text, name
    assert "forced" not in capsys.readouterr().out


@pytest.mark.parametrize("value", ["1", "true", "YES"])
def test_force_ispin2_environment_variable(cdte_contcar, tmp_path, monkeypatch, value):
    natoms = len(Structure.from_file(cdte_contcar))
    monkeypatch.setenv("DOPED_SPECTRA_FORCE_ISPIN2", value)
    out = tmp_path / "xps"
    assert cli.main(["xps", "setup", "--structure", str(cdte_contcar), "--output-dir", str(out)]) == 0
    text = (out / "INCAR").read_text()
    assert "ISPIN = 2" in text
    assert f"MAGMOM = {natoms}*0.0" in text


@pytest.mark.parametrize("value", ["0", "", "off"])
def test_force_ispin2_environment_variable_off(cdte_contcar, tmp_path, monkeypatch, value):
    monkeypatch.setenv("DOPED_SPECTRA_FORCE_ISPIN2", value)
    out = tmp_path / "xps"
    assert cli.main(["xps", "setup", "--structure", str(cdte_contcar), "--output-dir", str(out)]) == 0
    assert "ISPIN" not in (out / "INCAR").read_text()


def test_force_ispin2_environment_variable_refuses_an_unclear_value(cdte_contcar, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DOPED_SPECTRA_FORCE_ISPIN2", "maybe")
    out = tmp_path / "xps"
    assert cli.main(["xps", "setup", "--structure", str(cdte_contcar), "--output-dir", str(out)]) == 2
    assert "DOPED_SPECTRA_FORCE_ISPIN2='maybe' is neither on nor off" in capsys.readouterr().err
    _assert_dir_empty_or_absent(out)


def test_force_ispin2_keeps_a_magmom_given_with_incar(cdte_contcar, tmp_path):
    natoms = len(Structure.from_file(cdte_contcar))
    out = tmp_path / "xps"
    assert cli.main(["xps", "setup", "--structure", str(cdte_contcar), "--output-dir", str(out),
                     "--force-ispin2", "--incar", f"MAGMOM={[0.5] * natoms}"]) == 0
    text = (out / "INCAR").read_text()
    assert "ISPIN = 2" in text
    assert f"MAGMOM = {natoms}*0.5" in text


def test_force_ispin2_shows_in_a_dry_run(cdte_contcar, tmp_path, capsys):
    natoms = len(Structure.from_file(cdte_contcar))
    out = tmp_path / "xps"
    assert cli.main(["xps", "setup", "--structure", str(cdte_contcar), "--output-dir", str(out),
                     "--force-ispin2", "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "ISPIN = 2" in printed
    assert f"MAGMOM = {natoms}*0.0" in printed
    _assert_dir_empty_or_absent(out)


def test_force_ispin2_on_pl_setup_covers_both_branches(cdte_contcar, tmp_path):
    """PL is the setup whose result is built from total energies, and the
    one setup with its own argument list rather than the common one."""
    pytest.importorskip("doped")
    natoms = len(Structure.from_file(cdte_contcar))
    out = tmp_path / "pl"
    assert cli.main(["pl", "setup", "--ground-structure", str(cdte_contcar),
                     "--excited-structure", str(cdte_contcar), "--output-dir", str(out),
                     "--n-points", "3", "--force-ispin2"]) == 0
    incars = _incars_under(out)
    assert {name.split("/")[0] for name in incars} == {"ground", "excited"}
    for name, text in incars.items():
        assert "ISPIN = 2" in text, name
        assert f"MAGMOM = {natoms}*0.0" in text, name


# ---------------------------------------------------------------------------
# --from-json takes what the source calculation decided: its k-mesh, its
# POTCARs, its spin (the group's Li2NiO3 entries, 2026-11-03: a 2x2x2 run
# written as Gamma-only, a Ni POTCAR of another date accepted, and ISPIN=1
# on an odd-electron cell with its NUPDOWN kept -- each silently)
# ---------------------------------------------------------------------------


_SOURCE_POTCARS = ("PAW_PBE Zn 06Sep2000", "PAW_PBE Cd 06Sep2000", "PAW_PBE Te 08Apr2002")


def _fake_zn_cd_te_potcar(path, cd="PAW_PBE Cd 06Sep2000"):
    """Zn, Cd, Te as the Zn_Cd cell's POSCAR orders them; the ZVALs give
    576 electrons for the neutral cell (12 + 31 x 12 + 32 x 6)."""
    blocks = [(_SOURCE_POTCARS[0], 12.0), (cd, 12.0), (_SOURCE_POTCARS[2], 6.0)]
    path.write_text("".join(f"  {titel}\n   POMASS =  1.0; ZVAL   =   {zval:.3f}    mass and valenz\n"
                            " End of Dataset\n" for titel, zval in blocks))
    return path


@pytest.fixture
def sourced_json(tmp_path):
    """Zn_Cd in CdTe as a parsed doped entry carries it: the source INCAR,
    its Gamma-centred 2x2x2 mesh and its POTCARs. Zn_Cd_0 is even (576
    electrons, NUPDOWN 0); Zn_Cd_-1 odd (577, NUPDOWN 1)."""
    pytest.importorskip("doped")
    from doped.core import Defect, DefectEntry
    from monty.serialization import dumpfn
    from pymatgen.analysis.defects.core import Substitution
    from pymatgen.core import PeriodicSite
    from pymatgen.core.entries import ComputedStructureEntry
    from pymatgen.io.vasp.inputs import Kpoints

    bulk = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    bulk.make_supercell([2, 2, 2])
    cell = bulk.copy()
    cell.replace(0, "Zn")
    pmg_defect = Substitution(structure=bulk, site=PeriodicSite("Zn", bulk[0].frac_coords, bulk.lattice))
    entries = {}
    for name, charge, nelect, nupdown in (("Zn_Cd_0", 0, 576, 0), ("Zn_Cd_-1", -1, 577, 1)):
        entry = DefectEntry(
            defect=Defect.from_pmg_defect(pmg_defect) if hasattr(Defect, "from_pmg_defect") else pmg_defect,
            charge_state=charge, sc_entry=ComputedStructureEntry(cell, energy=-1.0),
            sc_defect_frac_coords=tuple(bulk[0].frac_coords), name=name,
        )
        entry.defect_supercell = cell
        entry.bulk_supercell = bulk
        entry.calculation_metadata = {"run_metadata": {
            "defect_incar": {"ISPIN": 2, "NUPDOWN": nupdown, "NELECT": nelect, "ENCUT": 400},
            "defect_kpoints": Kpoints.gamma_automatic((2, 2, 2)).as_dict(),
            "defect_potcar_symbols": [{"titel": titel, "hash": "h"} for titel in _SOURCE_POTCARS],
        }}
        entries[name] = entry
    path = tmp_path / "sourced.json"
    dumpfn(entries, str(path))
    return path


def test_from_json_takes_the_source_k_mesh_and_says_so(sourced_json, tmp_path, capsys):
    from pymatgen.io.vasp.inputs import Kpoints

    out = tmp_path / "xps"
    assert _xps_setup(sourced_json, "Zn_Cd_0", out) == 0
    kpoints = Kpoints.from_file(out / "KPOINTS")
    assert kpoints.kpts == [(2, 2, 2)] and kpoints.style == Kpoints.supported_modes.Gamma
    record = yaml.safe_load((out / "doped_provenance.yaml").read_text())["kpoints"]
    assert record["value"] == "2 2 2" and "the source calculation's mesh" in record["from"]
    assert "k-points: 2 2 2, from the source calculation's mesh" in capsys.readouterr().out

    # Typed, it wins, and the record says what it replaced.
    typed = tmp_path / "typed"
    assert _xps_setup(sourced_json, "Zn_Cd_0", typed, "--kpoints", "gamma") == 0
    assert Kpoints.from_file(typed / "KPOINTS").kpts == [(1, 1, 1)]
    record = yaml.safe_load((typed / "doped_provenance.yaml").read_text())["kpoints"]
    assert record["from"] == "--kpoints" and "differs" in record["source_calculation"]


def test_from_json_refuses_a_potcar_of_another_variant_than_the_source(sourced_json, tmp_path, capsys):
    other = _fake_zn_cd_te_potcar(tmp_path / "POTCAR_other", cd="PAW_PBE Cd 02Aug2007")
    assert _xps_setup(sourced_json, "Zn_Cd_0", tmp_path / "refused", "--potcar", str(other)) == 2
    assert "Cd: PAW_PBE Cd 02Aug2007 given, PAW_PBE Cd 06Sep2000 in the source" in capsys.readouterr().err
    assert not (tmp_path / "refused" / "INCAR").exists()

    allowed = tmp_path / "allowed"
    with pytest.warns(UserWarning, match="not the one its source calculation ran with"):
        assert _xps_setup(sourced_json, "Zn_Cd_0", allowed, "--potcar", str(other), "--allow-potcar-mismatch") == 0
    record = yaml.safe_load((allowed / "doped_provenance.yaml").read_text())["potcar"]
    assert record["status"].startswith("differs: allowed") and set(record["differ"]) == {"Cd"}

    same = tmp_path / "same"
    assert _xps_setup(sourced_json, "Zn_Cd_0", same, "--potcar", str(_fake_zn_cd_te_potcar(tmp_path / "POTCAR"))) == 0
    assert yaml.safe_load((same / "doped_provenance.yaml").read_text())["potcar"]["status"] == \
        "same as the source calculation's"


def test_ispin_1_drops_an_inherited_nupdown_and_refuses_an_odd_electron_count(sourced_json, tmp_path, capsys):
    from pymatgen.io.vasp.inputs import Incar

    even = tmp_path / "even"
    assert cli.main(["nmr", "setup", "--from-json", str(sourced_json), "--defect-entry", "Zn_Cd_0",
                     "--calc-type", "shielding", "--incar", "ISPIN=1", "--output-dir", str(even)]) == 0
    incar = Incar.from_file(even / "INCAR")
    assert incar["ISPIN"] == 1 and "NUPDOWN" not in incar
    record = yaml.safe_load((even / "doped_provenance.yaml").read_text())["incar"]["set_for_this_entry"]
    assert "removed" in record["NUPDOWN"]["why"]

    # The odd cell's source fixed one unpaired electron, so it reads as magnetic ...
    assert cli.main(["nmr", "setup", "--from-json", str(sourced_json), "--defect-entry", "Zn_Cd_-1",
                     "--calc-type", "shielding", "--incar", "ISPIN=1", "--output-dir", str(tmp_path / "a")]) == 2
    assert "magnetic" in capsys.readouterr().err
    # ... and waiving that does not make an odd count closed-shell.
    assert cli.main(["nmr", "setup", "--from-json", str(sourced_json), "--defect-entry", "Zn_Cd_-1",
                     "--calc-type", "shielding", "--allow-magnetic", "--incar", "ISPIN=1",
                     "--output-dir", str(tmp_path / "b")]) == 2
    assert "half-filled band" in capsys.readouterr().err
