"""Refusing VASP runs whose SCF stopped at NELM (_convergence.py).

VASP exits normally when it reaches NELM short of EDIFF, so the job looks
finished. The fixtures in tests/data/scf_convergence/ are synthetic, cut
to the lines the check reads, in VASP 6.6.0's formats (tests/data/
README.md): a run at NELM, a converged one, a two-stage optical run whose
second stage is ALGO = Exact with NELM = 1, and a vasprun.xml and an
OUTCAR at NELM. The real fixtures of the other tests are all converged,
and must stay readable.
"""

from __future__ import annotations

import json
import re
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

from doped_spectra._convergence import (
    UnconvergedScfWarning,
    require_scf_converged,
    scf_convergence,
    scf_gate,
)

DATA = Path(__file__).parent / "data"
SCF = DATA / "scf_convergence"
REAL_IR = DATA / "CdTe_bulk_IR"

_OSZICAR_HEADER = "       N       E                     dE             d eps       ncg     rms          rms(c)\n"


def _oszicar(*loops: list[tuple[float, float]]) -> str:
    """An OSZICAR with one ionic step per loop, each step ``(dE, d eps)``."""
    text = ""
    for n, loop in enumerate(loops, start=1):
        text += _OSZICAR_HEADER
        for step, (de, deps) in enumerate(loop, start=1):
            text += f"RMM: {step:3d}    -0.309226744646E+04   {de: .5E}   {deps: .5E}  1008   0.202E-02\n"
        text += f"   {n} F= -.30922674E+04 E0= -.30922627E+04  d E =-.941599E-02\n"
    return text


def _run(tmp_path: Path, name: str, incar: str, oszicar: str) -> Path:
    run = tmp_path / name
    run.mkdir(parents=True)
    (run / "INCAR").write_text(incar)
    (run / "OSZICAR").write_text(oszicar)
    return run


# ---------------------------------------------------------------------------
# Known answers on the fixtures
# ---------------------------------------------------------------------------


def test_a_run_stopped_at_nelm_is_refused_with_its_numbers():
    with pytest.raises(ValueError) as caught:
        require_scf_converged([SCF / "nelm_reached"], "test runs")
    message = str(caught.value)
    assert "did not converge in 1 of 1 test runs" in message
    assert f"{SCF / 'nelm_reached'}: SCF ran 12 steps, NELM = 12" in message
    assert "last dE -1.3e-04 eV against EDIFF 1e-06 (OSZICAR)" in message
    assert "allow_unconverged=True" in message and "--allow-unconverged" in message


def test_a_converged_run_passes():
    assert require_scf_converged([SCF / "converged"]) == []
    (check,) = scf_convergence(SCF / "converged")
    assert check.converged and check.loops[-1].steps == 9 and check.settings_from.name == "INCAR"


def test_the_exact_single_step_passes_and_its_ground_state_is_judged(tmp_path):
    """Stage 2 is ALGO = Exact with NELM = 1: one step by design, not an
    SCF at NELM. Stage 1, kept as *.stage1, is judged like any run."""
    checks = scf_convergence(SCF / "two_stage_optical")
    assert [c.source.name for c in checks] == ["OSZICAR.stage1", "OSZICAR"]
    assert checks[1].nelm == 1 and checks[1].single_step and checks[1].converged
    assert require_scf_converged([SCF / "two_stage_optical"]) == []

    run = tmp_path / "optical"
    shutil.copytree(SCF / "two_stage_optical", run)
    shutil.copy(SCF / "nelm_reached" / "OSZICAR", run / "OSZICAR.stage1")
    with pytest.raises(ValueError, match=r"optical: SCF ran 12 steps, NELM = 12.*\(OSZICAR\.stage1\)"):
        require_scf_converged([run])


def test_a_post_scf_single_step_passes(tmp_path):
    """nmr_hyperfine_incar(post_scf=True): ISTART = 1, NELM = 1, default ALGO."""
    run = _run(tmp_path, "hyperfine", "ISTART = 1\nNELM = 1\nLHYPERFINE = .TRUE.\n",
               _oszicar([(-3.1e-02, -1.2e-03)]))
    assert require_scf_converged([run]) == []


def test_a_vasprun_at_nelm_is_refused_and_a_real_one_passes():
    with pytest.raises(ValueError, match=r"vasprun_nelm: SCF ran 4 steps, NELM = 4, last dE -2\.1e-03 eV"):
        require_scf_converged([SCF / "vasprun_nelm" / "vasprun.xml"])
    real = REAL_IR / "phonon_displacements" / "disp-001" / "vasprun.xml"
    (check,) = scf_convergence(real)
    assert (check.source.name, check.loops[-1].steps, check.nelm) == ("vasprun.xml", 36, 200)
    assert check.converged


def test_an_outcar_at_nelm_is_refused_and_real_linear_response_runs_pass():
    """VASP 6 writes "aborting loop EDIFF was not reached (unconverged)".
    A real LEPSILON OUTCAR has its ground-state loop and its linear-response
    loops, each counted from 1 again: none of them is mistaken for a loop
    at NELM."""
    with pytest.raises(ValueError, match=r"outcar_nelm: SCF ran 4 steps, NELM = 4"):
        require_scf_converged([SCF / "outcar_nelm" / "OUTCAR"])
    (lepsilon,) = scf_convergence(REAL_IR / "born_charges" / "OUTCAR")
    assert lepsilon.loops[0].steps == 33 and len(lepsilon.loops) > 1 and lepsilon.converged
    for name in ("CdTe_bulk_LCHIMAG_OUTCAR", "NFPP_bulk_LEFG_OUTCAR", "H_one_atom_LHYPERFINE_OUTCAR",
                 "CdTe_bulk_XAS_TeK_OUTCAR", "CdTe_elastic_IBRION6_ISPIN2_OUTCAR.gz"):
        assert require_scf_converged([DATA / name]) == [], name


def test_a_loop_at_nelm_that_met_ediff_converged(tmp_path):
    """VASP stops at NELM either way; the last step's |dE| and |d eps|
    say whether it had converged there."""
    incar = "NELM = 3\nEDIFF = 1E-06\n"
    met = _run(tmp_path, "met", incar, _oszicar([(-1e-2, -1e-2), (-1e-5, -1e-5), (-4e-7, -2e-7)]))
    short = _run(tmp_path, "short", incar, _oszicar([(-1e-2, -1e-2), (-1e-5, -1e-5), (-4e-7, -3e-6)]))
    assert require_scf_converged([met]) == []
    with pytest.raises(ValueError, match="short: SCF ran 3 steps"):
        require_scf_converged([short])


def _algo_all_oszicar(steps: int, unlabelled: set[int], last_de: float) -> str:
    """An ALGO = All loop as VASP 6.6.0 wrote NFPP's: ``SDA:``/``CGA:``
    steps, and some with `` trl`` in the label's place and no colon.

    Synthetic. The layout is the one the campaign's run scripts were
    corrected to match on the real files (" trl  11 ...", three letters,
    no colon, then the step's own number: 2026-10-24_nfpp_irloc_rerun);
    the columns after the number are assumed to be a labelled step's. A
    trimmed real OSZICAR should replace this when one can be fetched."""
    text = _OSZICAR_HEADER
    for step in range(1, steps + 1):
        label = " trl" if step in unlabelled else ("SDA:" if step == 1 else "CGA:")
        de = last_de if step == steps else -1.0e-3
        text += f"{label}{step:4d}    -0.139900570000E+04   {de: .5E}   {de: .5E}  7776   0.202E-02 0.111E-02\n"
    return text + "   1 F= -.13990057E+04 E0= -.13990057E+04  d E =-.941599E-02  mag=    95.0000\n"


def test_an_algo_all_step_written_without_a_label_is_counted(tmp_path):
    """NFPP's Mo reference ran to NELM = 300, and a count of its labelled
    steps gave 291: ALGO = All had written the rest as `` trl`` lines
    (2026-10-25). This reader takes a loop's length from its last step
    line's own number, so the lines it missed mattered when the last one
    was among them: stopped at NELM on a `` trl`` step, the loop read as
    299 steps, short of NELM, and passed as converged."""
    incar = "ALGO = All\nNELM = 300\nEDIFF = 1E-8\n"
    at_nelm = _run(tmp_path, "at_nelm", incar, _algo_all_oszicar(300, {11, 57, 300}, last_de=-2.3e-6))
    (check,) = scf_convergence(at_nelm)
    assert check.loops[-1].steps == 300 and check.loops[-1].last_de == pytest.approx(-2.3e-6)
    with pytest.raises(ValueError, match=r"SCF ran 300 steps, NELM = 300.*last dE -2\.3e-06 eV against EDIFF 1e-08"):
        require_scf_converged([at_nelm], "test runs")

    # One that stopped short of NELM on an unlabelled step is converged, at that step's number.
    short = _run(tmp_path, "short", incar, _algo_all_oszicar(125, {11, 125}, last_de=-4.0e-9))
    assert require_scf_converged([short]) == []
    (check,) = scf_convergence(short)
    assert len(check.loops) == 1 and check.loops[0].steps == 125


def test_every_ionic_step_is_judged_unless_only_the_last_is_read(tmp_path):
    incar = "NELM = 3\nEDIFF = 1E-06\nIBRION = 2\nNSW = 5\n"
    run = _run(tmp_path, "relax", incar,
               _oszicar([(-1e-2, -1e-2)] * 3, [(-1e-2, -1e-2), (-4e-7, -2e-7)]))
    with pytest.raises(ValueError, match=r"relax: SCF loop 1 of 2 ran 3 steps"):
        require_scf_converged([run])
    assert require_scf_converged([run], final_only=True) == []


def test_vasp_defaults_and_settings_without_an_incar(tmp_path):
    """An INCAR without NELM means VASP's 60. With no INCAR, the OUTCAR's
    parameter block says what the run used."""
    run = _run(tmp_path, "default", "EDIFF = 1E-06\n", _oszicar([(-1e-2, -1e-2)] * 60))
    with pytest.raises(ValueError, match="NELM = 60"):
        require_scf_converged([run])

    other = tmp_path / "no_incar"
    other.mkdir()
    (other / "OSZICAR").write_text(_oszicar([(-1e-2, -1e-2)] * 4))
    shutil.copy(SCF / "outcar_nelm" / "OUTCAR", other / "OUTCAR")
    (check,) = scf_convergence(other)
    assert (check.source.name, check.settings_from.name, check.nelm) == ("OSZICAR", "OUTCAR", 4)


def test_nothing_to_judge_is_read_as_before(tmp_path):
    """A pruned OUTCAR (no iterations) or a hand-built vasprun.xml (no
    NELM) cannot be judged; real runs always can."""
    assert scf_convergence(DATA / "CdTe_vCd-2_dNELECT_head_OUTCAR") == []
    assert require_scf_converged([tmp_path, tmp_path / "missing" / "vasprun.xml"]) == []
    # Nor is a path that does not exist judged by its neighbours' files.
    assert scf_convergence(SCF / "nelm_reached" / "disp-001") == []


def test_a_refusal_lists_every_run_and_counts_past_ten(tmp_path):
    runs = [_run(tmp_path, f"disp-{n:03d}", "NELM = 3\n", _oszicar([(-1e-2, -1e-2)] * 3)) for n in range(1, 13)]
    with pytest.raises(ValueError) as caught:
        require_scf_converged(runs + [SCF / "converged"], "displacement runs")
    message = str(caught.value)
    assert "did not converge in 12 of 13 displacement runs" in message
    assert "disp-010: SCF" in message and "disp-011: SCF" not in message and "... and 2 more" in message


# ---------------------------------------------------------------------------
# The opt-out, and the gate
# ---------------------------------------------------------------------------


def test_allow_unconverged_warns_once_and_records(tmp_path):
    with pytest.raises(ValueError):
        with scf_gate(False):
            require_scf_converged([SCF / "nelm_reached"])
    with scf_gate(True) as gate:
        with pytest.warns(UnconvergedScfWarning, match="Read anyway"):
            assert len(require_scf_converged([SCF / "nelm_reached"])) == 1
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert require_scf_converged([SCF / "nelm_reached"]) == []  # already let through
    record = gate.provenance()["scf_convergence"]
    assert record["allow_unconverged"] is True
    (run,) = record["unconverged"]
    assert run["run"] == str(SCF / "nelm_reached")
    assert (run["steps"], run["nelm"], run["ediff_ev"], run["last_de_ev"]) == (12, 12, 1e-6, -1.3026e-04)
    assert scf_gate(False).provenance() == {}


def test_an_enclosing_gate_allows_for_the_readers_inside_it():
    with scf_gate(True) as outer:
        with scf_gate(False) as inner, pytest.warns(UnconvergedScfWarning):
            require_scf_converged([SCF / "nelm_reached"])
        assert inner.allow and inner.provenance()["scf_convergence"]["unconverged"]
    assert len(outer.overridden) == 1


# ---------------------------------------------------------------------------
# Through the readers
# ---------------------------------------------------------------------------


def _unconverged(run: Path) -> None:
    shutil.copy(SCF / "nelm_reached" / "INCAR", run / "INCAR")
    shutil.copy(SCF / "nelm_reached" / "OSZICAR", run / "OSZICAR")


def test_finite_displacement_ir_refuses_an_unconverged_displacement(tmp_path):
    pytest.importorskip("phonopy")
    from doped_spectra import ir

    root = tmp_path / "CdTe_bulk_IR"
    shutil.copytree(REAL_IR, root)
    _unconverged(root / "phonon_displacements" / "disp-001")
    with pytest.raises(ValueError, match=r"(?s)1 of 2 displacement runs.*disp-001: SCF ran 12 steps"):
        ir.parse_force_sets(root)
    with pytest.raises(ValueError, match="disp-001"):
        ir.gamma_point_ir_spectrum(root)

    with pytest.warns(UnconvergedScfWarning, match="disp-001"):
        spectrum = ir.gamma_point_ir_spectrum(root, allow_unconverged=True)
    (run,) = spectrum.metadata["scf_convergence"]["unconverged"]
    assert run["run"].endswith("disp-001") and run["steps"] == 12


def test_lepsilon_born_charges_are_refused_at_nelm(tmp_path):
    pytest.importorskip("phonopy")
    from doped_spectra import ir

    root = tmp_path / "CdTe_bulk_IR"
    shutil.copytree(REAL_IR, root)
    _unconverged(root / "born_charges")
    with pytest.raises(ValueError, match=r"(?s)LEPSILON runs.*born_charges: SCF ran 12 steps"):
        ir.parse_born_charges(root)
    with pytest.warns(UnconvergedScfWarning):
        born, _ = ir.parse_born_charges(root, allow_unconverged=True)
    assert born.shape == (64, 3, 3)


def test_a_partial_hessian_refuses_its_unconverged_displacements(tmp_path):
    """The NFPP case: most of a displace_within array at NELM."""
    pytest.importorskip("phonopy")
    from doped_spectra import ir

    from test_ir import _partial_dir

    out, info, _, _ = _partial_dir(tmp_path, radius=3.0)
    for directory in info["displacement_dirs"][2:]:
        _unconverged(Path(directory))
    with pytest.raises(ValueError, match=r"(?s)did not converge in 28 of 30 displacement runs.*and 18 more"):
        ir.partial_hessian_modes(out)
    with pytest.warns(UnconvergedScfWarning):
        *_, provenance = ir.gamma_modes(out, allow_unconverged=True)
    assert len(provenance["scf_convergence"]["unconverged"]) == 28


def test_training_data_drops_a_relaxations_unconverged_steps(tmp_path):
    """A relaxation's first ionic step at NELM is dropped and counted; the
    later steps, converged, stay. allow_unconverged keeps it, recorded."""
    pytest.importorskip("ase")
    from doped_spectra.backends.mlip import mlip_training_data

    from test_mlip import _edited_run

    run = _edited_run(tmp_path, "relax")
    text = run.read_text()
    start, end = text.index("<calculation>"), text.index("</calculation>") + len("</calculation>")
    run.write_text(text[:end] + ("\n " + text[start:end]) * 2 + text[end:])  # three ionic steps
    (run.parent / "INCAR").write_text("NELM = 3\nEDIFF = 1E-06\nIBRION = 2\nNSW = 3\n")
    (run.parent / "OSZICAR").write_text(_oszicar([(-1e-2, -1e-2)] * 3, [(-4e-7, -2e-7)], [(-4e-7, -2e-7)]))

    manifest = mlip_training_data(tmp_path / "out", relaxations=[run])
    assert manifest["frames"]["train"] == 2 and manifest["frames"]["dropped_unconverged_scf"] == 1
    assert manifest["sources"][0]["dropped_unconverged_scf"] == [0] and "scf_convergence" not in manifest

    with pytest.warns(UnconvergedScfWarning, match="relaxations"):
        manifest = mlip_training_data(tmp_path / "kept", relaxations=[run], allow_unconverged=True)
    assert manifest["frames"]["train"] == 3 and manifest["frames"]["dropped_unconverged_scf"] == 0
    assert manifest["scf_convergence"]["unconverged"][0]["unconverged_loops"] == 1

    static = _edited_run(tmp_path, "static")
    _unconverged(static.parent)
    with pytest.raises(ValueError, match="static runs"):
        mlip_training_data(tmp_path / "bad", rattled=[static])


def test_nmr_refuses_an_unconverged_run_and_reads_a_post_scf_step(tmp_path):
    from doped_spectra.nmr import parse_nmr_calculation

    root = tmp_path / "hyperfine"
    root.mkdir()
    shutil.copy(DATA / "H_one_atom_LHYPERFINE_OUTCAR", root / "OUTCAR")
    assert parse_nmr_calculation(root).calc_type == "hyperfine"  # real, converged

    _unconverged(root)
    with pytest.raises(ValueError, match=r"(?s)NMR runs.*hyperfine: SCF ran 12 steps"):
        parse_nmr_calculation(root)
    with pytest.warns(UnconvergedScfWarning):
        result = parse_nmr_calculation(root, allow_unconverged=True)
    assert result.metadata["scf_convergence"]["unconverged"][0]["steps"] == 12

    (root / "INCAR").write_text("ISTART = 1\nNELM = 1\nLHYPERFINE = .TRUE.\n")
    (root / "OSZICAR").write_text(_oszicar([(-3.1e-02, -1.2e-03)]))
    assert "scf_convergence" not in parse_nmr_calculation(root).metadata


def _dielectric_outcar() -> str:
    energies = np.linspace(0.1, 2.0, 5)
    block = "\n".join(f"  {e:.6f}   1.000000   1.000000   1.000000   0.000000   0.000000   0.000000" for e in energies)
    header = "    E(ev)      X         Y         Z         XY        YZ        ZX\n"
    rule = "------------------------------------------------------\n"
    return (" vasp.6.6.0 complex\n"
            " frequency dependent      IMAGINARY DIELECTRIC FUNCTION (independent particle, no local field effects)\n"
            + rule + header + block + "\n" + rule
            + " frequency dependent      REAL DIELECTRIC FUNCTION (independent particle, no local field effects)\n"
            + header + block + "\n" + rule)


def test_a_two_stage_optical_run_parses_and_its_stage1_is_checked(tmp_path):
    from doped_spectra.optical import parse_optical_calculation

    root = tmp_path / "optical"
    shutil.copytree(SCF / "two_stage_optical", root)
    (root / "OUTCAR").write_text(_dielectric_outcar())
    diel = parse_optical_calculation(root)
    assert len(diel.energies_eV) == 5 and "scf_convergence" not in diel.metadata

    shutil.copy(SCF / "nelm_reached" / "OSZICAR", root / "OSZICAR.stage1")
    with pytest.raises(ValueError, match=r"OSZICAR\.stage1"):
        parse_optical_calculation(root)


def test_the_cli_refuses_and_allow_unconverged_records(tmp_path, capsys):
    pytest.importorskip("phonopy")
    from doped_spectra import cli

    root = tmp_path / "CdTe_bulk_IR"
    shutil.copytree(REAL_IR, root)
    _unconverged(root / "phonon_displacements" / "disp-002")
    assert cli.main(["ir", "parse", "--dir", str(root)]) == 1
    assert re.search(r"did not converge in 1 of 2 displacement runs", capsys.readouterr().err)

    output = tmp_path / "ir.json"
    with pytest.warns(UnconvergedScfWarning, match="disp-002"):
        assert cli.main(["ir", "parse", "--dir", str(root), "--allow-unconverged", "--output", str(output)]) == 0
    record = json.loads(output.read_text())["metadata"]["scf_convergence"]
    assert record["allow_unconverged"] is True and record["unconverged"][0]["run"].endswith("disp-002")
