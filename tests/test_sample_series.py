"""A concentration series (defects_file.py, "A concentration series";
sample.scan over concentration_scale): fixed totals scaled, neutrality
re-solved at them so the free defects follow, and a point past the dilute
limit kept as refused.

The doped checks use doped's own CdTe example (tests/data/README.md), with
v_Cd as the "dopant" held at a fixed total and the 2+ donor
Te_i_Td_Te2.83_b, which doped solves freely, as the defect that follows it.
The spectra are a toy route's Gaussians: what is tested is the
bookkeeping of N_X f_{X,q} in the sum, not any technique's excess.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import physical_constants

from doped_spectra import cli, sample
from doped_spectra.core import Spectrum
from doped_spectra.defects_file import read_defects_file

DATA = Path(__file__).parent / "data"
THERMO = DATA / "CdTe_doped_thermo" / "CdTe_LZ_thermo_wout_meta.json.gz"
GRID = np.linspace(0.0, 10.0, 501)
K_B = physical_constants["Boltzmann constant in eV/K"][0]
#: The toy defect cell: one defect per 1000 A^3 is 1e21 cm^-3, the dilute limit.
CELL_A3 = 1000.0
DONOR = "Te_i_Td_Te2.83_b"


def _gaussian(centre, width=0.2, height=1.0):
    return height * np.exp(-0.5 * ((GRID - centre) / width) ** 2)


def _build(defect_dir, bulk_dir, options, *, charge, **_):
    """One Gaussian per directory and charge state, 1e-18 per defect: the
    directory's name (a, b, ...) and the charge set where it sits."""
    centre = 2.0 + "abcdef".index(Path(defect_dir).name) + 0.3 * charge
    excess = Spectrum(positions=GRID, intensities=_gaussian(centre, 0.2, 1e-18), kind="optical", units="eV",
                      is_stick=False, metadata={"supercell_volume_A3": CELL_A3, "defects_per_cell": 1,
                                                "perturbed_radius_ang": 3.0})
    bulk = Spectrum(positions=GRID, intensities=_gaussian(3.0, 0.5, 100.0), kind="optical", units="eV",
                    is_stick=False, metadata={"intensity_units": "cm^-1"})
    return excess, bulk


@pytest.fixture
def toy(monkeypatch, tmp_path):
    """A route named ``photoemission`` (so the CLI offers it) that builds
    ``_build``'s spectra, and the directories it is pointed at."""
    monkeypatch.setitem(sample.ROUTES, "photoemission",
                        sample.Route(_build, sticks=False, flags={"perturbed_radius": "perturbed_radius"}))
    for name in ("a", "b", "c", "d", "e", "bulk"):
        (tmp_path / name).mkdir()
    return tmp_path


def _file(tmp_path, defects, name="defects.yaml", **top):
    path = tmp_path / name
    path.write_text(json.dumps({**top, "defects": defects}))
    return read_defects_file(path, defect_keys=sample.SAMPLE_DEFECT_KEYS, top_level_keys=sample.SAMPLE_TOP_LEVEL_KEYS)


def _plain(tmp_path):
    """No doped block: A at 1e17, B at 1e16, each in one charge state."""
    return _file(tmp_path, {"A": {"concentration": 1e17, "dark_charge": 0, "dirs": {0: "a"}},
                            "B": {"concentration": 1e16, "dark_charge": -1, "dirs": {-1: "b"}}})


def _doped(tmp_path, fixed=None, **defects):
    """doped's CdTe, Te-rich, annealed at 873 K: v_Cd with every charge
    state, the donor that compensates it, and ``fixed`` totals."""
    doped = {"thermodynamics": str(THERMO), "chempot_limit": "CdTe-Te", "annealing_temperature": 873}
    if fixed is not None:
        doped["fixed_concentrations"] = fixed
    return _file(tmp_path, {"v_Cd": {"dirs": {0: "a", -1: "b", -2: "c"}},
                            "Te_i": {"doped_name": DONOR, "dirs": {2: "d"}}, **defects}, doped=doped)


def _scan(file, values, **kwargs):
    return sample.scan("photoemission", file.base / "bulk", file, "concentration_scale", values, **kwargs)


# ---------------------------------------------------------------------------
# Scale 1 is the sample itself; the file concentrations scale linearly
# ---------------------------------------------------------------------------


def test_scale_one_is_the_unscaled_sum_exactly(toy):
    """With and without a doped block, the point at scale 1 is the sample
    spectrum with no scaling asked: every number, not to a tolerance."""
    pytest.importorskip("doped")
    for file in (_plain(toy), _doped(toy, fixed={"v_Cd": 1e17})):
        plain = sample.sample_from_file("photoemission", toy / "bulk", file)
        ((value, scaled),) = _scan(file, [1.0])
        assert value == 1.0
        np.testing.assert_array_equal(scaled.sample.intensities, plain.sample.intensities)
        np.testing.assert_array_equal(scaled.bulk.intensities, plain.bulk.intensities)
        for name, record in plain.checks["defects"].items():
            other = scaled.checks["defects"][name]
            assert other["defect_concentration_cm-3"] == record["defect_concentration_cm-3"]
            assert other["fractions"] == record["fractions"]
            assert other["fermi_level_eV"] == record["fermi_level_eV"]
        assert scaled.sample.metadata["conditions"]["concentration_scale"] == 1.0


def test_file_concentrations_scale_linearly_and_the_bulk_does_not(toy):
    """Without a doped block nothing is solved: twice the concentration is
    twice each defect's contribution, the bulk is the same array, and a
    defect not named keeps its own."""
    file = _plain(toy)
    (_, one), (_, two) = _scan(file, [1.0, 2.0])
    np.testing.assert_array_equal(two.bulk.intensities, one.bulk.intensities)
    # sample - bulk loses ~1e-14 of the bulk's 100 to rounding; the contributions are the signal itself.
    assert two.defect_signal == pytest.approx(2.0 * one.defect_signal, abs=1e-12 * one.bulk.intensities.max())
    assert sum(p.intensities for p in two.contributions.values()) == pytest.approx(
        2.0 * sum(p.intensities for p in one.contributions.values()), rel=1e-12, abs=0.0)
    for label in one.contributions:
        assert two.contributions[label].intensities == pytest.approx(2.0 * one.contributions[label].intensities,
                                                                     rel=1e-12, abs=0.0)
    population = two.checks["defects"]["A"]["population"]
    assert population["concentration_scale"]["neutrality"] == "not solved: the file concentrations scale alone"
    assert population["concentration_scale"]["scaled_defects"] == ["A", "B"]

    (_, only_a), = _scan(file, [3.0], scaled_defects=["A"])
    assert only_a.checks["defects"]["A"]["defect_concentration_cm-3"] == pytest.approx(3e17, rel=1e-15)
    assert only_a.checks["defects"]["B"]["defect_concentration_cm-3"] == 1e16
    np.testing.assert_array_equal(only_a.contributions["B, q = -1"].intensities,
                                  one.contributions["B, q = -1"].intensities)
    assert only_a.contributions["A, q = 0"].intensities == pytest.approx(
        3.0 * one.contributions["A, q = 0"].intensities, rel=1e-12, abs=0.0)
    assert only_a.checks["defects"]["B"]["population"]["concentration_scale"]["this_defect_scaled"] is False


# ---------------------------------------------------------------------------
# With doped: neutrality re-solved at the scaled totals
# ---------------------------------------------------------------------------


def test_the_scaled_series_is_dopeds_solve_at_the_scaled_total(toy):
    """v_Cd fixed at 1e17 cm^-3 and scaled by 3: the Fermi level, every
    defect's total and its charge-state fractions are those of the
    fixed-totals solve at 3e17 (doped's anneal and quench with v_Cd held
    there), to 1e-9. The donor, which doped solves freely, follows: v_Cd is
    an acceptor, so more of it lowers the anneal's Fermi level, and a defect
    with only its 2+ state freezes in exp(2 dE_F / kT_anneal) more of it."""
    pytest.importorskip("doped")
    from doped_spectra import from_doped

    file = _doped(toy, fixed={"v_Cd": 1e17})
    (_, one), (_, three) = _scan(file, [1.0, 3.0])
    solves = {scale: from_doped.anneal_with_fixed_totals(file.thermo, {"v_Cd": 1e17 * scale},
                                                         annealing_temperature=873, limit="CdTe-Te")
              for scale in (1.0, 3.0)}
    for scale, result in ((1.0, one), (3.0, three)):
        solve = solves[scale]
        for name, doped_name in (("v_Cd", "v_Cd"), ("Te_i", DONOR)):
            record = result.checks["defects"][name]
            total = solve["totals_cm-3"][doped_name]
            assert record["fermi_level_eV"] == pytest.approx(solve["fermi_level_eV"], rel=1e-9, abs=0.0)
            assert record["defect_concentration_cm-3"] == pytest.approx(total, rel=1e-9, abs=0.0)
            for label, fraction in record["fractions"].items():
                assert fraction == pytest.approx(solve["concentrations_cm-3"][doped_name][label] / total,
                                                 rel=1e-9, abs=0.0), (scale, name, label)
            assert record["doped"]["annealing_fermi_level_eV"] == pytest.approx(
                solve["annealing_fermi_level_eV"], rel=1e-9, abs=0.0)
            assert record["population"]["neutrality"] == "solved at the fixed totals"
            assert record["population"]["concentration_scale"]["neutrality"] == "re-solved at the scaled fixed totals"
    assert three.checks["defects"]["v_Cd"]["defect_concentration_cm-3"] == pytest.approx(3e17, rel=1e-12)
    assert three.checks["defects"]["v_Cd"]["doped"]["fixed_concentrations_cm-3"] == {"v_Cd": pytest.approx(3e17)}

    hot = {scale: solves[scale]["annealing_fermi_level_eV"] for scale in solves}
    assert hot[3.0] < hot[1.0] and three.checks["defects"]["v_Cd"]["fermi_level_eV"] < \
        one.checks["defects"]["v_Cd"]["fermi_level_eV"]
    ratio = (three.checks["defects"]["Te_i"]["defect_concentration_cm-3"]
             / one.checks["defects"]["Te_i"]["defect_concentration_cm-3"])
    assert ratio == pytest.approx(np.exp(2.0 * (hot[1.0] - hot[3.0]) / (K_B * 873)), rel=1e-3)
    assert ratio > 4.0  # the donor follows the acceptor up; it is not held at scale 1's total
    # The donor is a contribution of its own: it scales by the ratio, not by 3.
    assert three.contributions["Te_i, q = +2"].intensities == pytest.approx(
        ratio * one.contributions["Te_i, q = +2"].intensities, rel=1e-9, abs=0.0)


def test_scaling_to_dopeds_own_total_gives_dopeds_own_quench(toy):
    """The fixed point, against doped's public solver: v_Cd fixed at a
    quarter of what doped's own 873 K anneal gives it, scaled by 4, is
    doped's get_fermi_level_and_concentrations with nothing fixed (to its
    1e-7 eV and 1e-5 tolerances, as test_doped_dark_state.py)."""
    pytest.importorskip("doped")
    file = _doped(toy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fermi_level, _, _, frame, hot, *_ = file.thermo.get_fermi_level_and_concentrations(
            annealing_temperature=873, quenched_temperature=300, limit="CdTe-Te", per_charge=True,
            skip_formatting=True, return_annealing_values=True)
        own = float(file.thermo.get_equilibrium_concentrations(
            temperature=873, limit="CdTe-Te", fermi_level=hot, per_charge=False,
            skip_formatting=True).loc["v_Cd"]["Concentration (cm^-3)"])
    file = _doped(toy, fixed={"v_Cd": own / 4})
    (_, result), = _scan(file, [4.0])
    for name, doped_name in (("v_Cd", "v_Cd"), ("Te_i", DONOR)):
        record = result.checks["defects"][name]
        assert record["fermi_level_eV"] == pytest.approx(fermi_level, abs=1e-7)
        assert record["defect_concentration_cm-3"] == pytest.approx(
            float(frame.loc[doped_name]["Concentration (cm^-3)"].sum()), rel=1e-5)


def test_a_defect_doped_solves_freely_cannot_be_scaled(toy):
    """Only a fixed total scales: the donor's total is doped's, solved with
    the Fermi level, and scaling it would not be the total neutrality was
    solved at. Refused, as is a scale with nothing fixed, a name nowhere,
    a factor that is not positive, and doped's own concentration at a
    given Fermi level. The CLI refuses each as a usage error."""
    pytest.importorskip("doped")
    file = _doped(toy, fixed={"v_Cd": 1e17})
    with pytest.raises(ValueError, match="Te_i cannot be scaled: doped solves its total freely"):
        _scan(file, [2.0], scaled_defects=["Te_i"])
    with pytest.raises(ValueError, match=f"{DONOR} cannot be scaled: doped solves its total freely"):
        file.dark_state("v_Cd", temperature=300.0,
                        overrides={"concentration_scale": 2.0, "scaled_defects": [DONOR]})
    with pytest.raises(ValueError, match="nothing to scale: doped solves every total here freely"):
        _doped(toy).scaling({"concentration_scale": 2.0})
    with pytest.raises(ValueError, match="names Ti_Fe, which is not a defect in the file or in doped's"):
        file.scaling({"concentration_scale": 2.0, "scaled_defects": ["Ti_Fe"]})
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="must be positive"):
            file.scaling({"concentration_scale": bad})
    with pytest.raises(ValueError, match="give a concentration_scale"):
        file.scaling({"scaled_defects": ["v_Cd"]})
    given = _file(toy, {"v_Cd": {"dirs": {0: "a", -1: "b", -2: "c"}}},
                  doped={"thermodynamics": str(THERMO), "chempot_limit": "CdTe-Te"}, dark_fermi_level=0.4)
    with pytest.raises(ValueError, match="at the given Fermi level its concentration is doped's"):
        given.scaling({"concentration_scale": 2.0, "scaled_defects": ["v_Cd"]})
    # A dopant fixed in doped's block but with no spectrum in the file still scales, and moves the rest.
    fixed_only = _file(toy, {"Te_i": {"doped_name": DONOR, "dirs": {2: "d"}}},
                       doped={"thermodynamics": str(THERMO), "chempot_limit": "CdTe-Te", "annealing_temperature": 873,
                              "fixed_concentrations": {"v_Cd": 1e17}})
    scaling = fixed_only.scaling({"concentration_scale": 2.0})
    assert scaling.fixed_concentrations == {"v_Cd": 2e17} and scaling.file_defects == frozenset()

    run = ["sample", "--technique", "photoemission", "--bulk", str(toy / "bulk"), "--defects", str(file.path),
           "--output-dir", str(toy / "out"), "--scan", "concentration_scale", "2"]
    assert cli.main([*run, "--scale-defects", "Te_i"]) == 2
    assert not (toy / "out").exists()  # refused before anything is built or written


# ---------------------------------------------------------------------------
# Past the dilute limit: refused, and kept in the scan
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore:At these concentrations:UserWarning")
def test_a_point_past_the_dilute_limit_is_recorded_as_refused(toy, capsys):
    """A at 2e20 cm^-3 in a cell of 1000 A^3 (1e21): scales 1 and 4 are
    drawn, 6 (1.2e21) is above the supercell's own concentration. It stays
    in the scan, in its place, with the defect, both concentrations and the
    reason; the CLI writes it to the scan JSON and prints it."""
    file = _file(toy, {"A": {"concentration": 2e20, "dark_charge": 0, "dirs": {0: "a"}}})
    points = _scan(file, [1.0, 6.0, 4.0])
    assert [value for value, _ in points] == [1.0, 6.0, 4.0]
    refused = points[1][1]
    assert isinstance(refused, sample.RefusedPoint)
    assert isinstance(points[0][1], sample.SampleSpectrum) and isinstance(points[2][1], sample.SampleSpectrum)
    assert refused.defect == "A"
    assert refused.concentration_cm3 == pytest.approx(1.2e21)
    assert refused.supercell_concentration_cm3 == pytest.approx(1e24 / CELL_A3)
    assert "above its supercell's own defect concentration" in refused.reason
    assert refused.conditions == {"concentration_scale": 6.0, "scaled_defects": ["A"]}
    # Another condition's scan is as it was: a point past the limit is an error, not a record.
    with pytest.raises(sample.DiluteLimitError, match="above its supercell's own"):
        sample.scan("photoemission", toy / "bulk",
                    _file(toy, {"A": {"concentration": 2e21, "transition_levels": {0: 0.5}, "dirs": {0: "a", -1: "a"}}},
                          name="dense.yaml", dark_fermi_level=0.5), "dark_fermi_level", [0.4])

    out = toy / "out"
    assert cli.main(["sample", "--technique", "photoemission", "--bulk", str(toy / "bulk"), "--defects",
                     str(file.path), "--output-dir", str(out), "--scan", "concentration_scale", "1", "6", "4",
                     "--scan-labels", "low", "too dense", "high"]) == 0
    scan = json.loads((out / "scan_photoemission_concentration_scale.json").read_text())
    rows = scan["points"]
    assert [row["value"] for row in rows] == [1.0, 6.0, 4.0]
    assert [row["label"] for row in rows] == ["low", "too dense", "high"]
    assert "refused" not in rows[0] and "above its supercell's own" in rows[1]["refused"]
    assert rows[1]["defect_concentration_cm-3"] == pytest.approx(1.2e21)
    assert rows[1]["supercell_defect_concentration_cm-3"] == pytest.approx(1e21)
    assert not (out / "sample_photoemission_concentration_scale_6.0.json").exists()
    assert (out / "scan_photoemission_concentration_scale.png").exists()
    printed = capsys.readouterr().out
    assert "1 refused" in printed and "6.0 (too dense): refused: A at 1.2e+21 cm^-3" in printed


# ---------------------------------------------------------------------------
# spec sample --scan concentration_scale, end to end
# ---------------------------------------------------------------------------


def test_spec_sample_concentration_series_end_to_end(toy):
    """--scan concentration_scale with --scale-defects and --scan-labels:
    one spectrum per point, labelled, each at its scaled concentration, and
    the flags refused where they mean nothing."""
    pytest.importorskip("doped")
    file = _doped(toy, fixed={"v_Cd": 1e17})
    out = toy / "out"
    run = ["sample", "--technique", "photoemission", "--bulk", str(toy / "bulk"), "--defects", str(file.path),
           "--output-dir", str(out)]
    assert cli.main([*run, "--scan", "concentration_scale", "0.2", "1", "2", "--scale-defects", "v_Cd",
                     "--scan-labels", "x=0.01", "x=0.05", "x=0.10"]) == 0
    rows = json.loads((out / "scan_photoemission_concentration_scale.json").read_text())["points"]
    assert [row["label"] for row in rows] == ["x=0.01", "x=0.05", "x=0.10"]
    for row, scale in zip(rows, (0.2, 1.0, 2.0)):
        assert row["defects"]["v_Cd"]["defect_concentration_cm-3"] == pytest.approx(1e17 * scale, rel=1e-12)
        assert row["scaled_defects"] == ["v_Cd"] and row["neutrality"] == "re-solved at the scaled fixed totals"
        spectrum = json.loads((out / row["spectrum"]).read_text())
        assert spectrum["metadata"]["scan_label"] == row["label"]
        assert spectrum["metadata"]["conditions"] == {"concentration_scale": scale, "scaled_defects": ["v_Cd"]}
    donors = [row["defects"]["Te_i"]["defect_concentration_cm-3"] for row in rows]
    assert donors[0] < donors[1] < donors[2]  # the compensating donor follows the acceptor
    fermi = [row["defects"]["v_Cd"]["fermi_level_eV"] for row in rows]
    assert fermi[0] > fermi[1] > fermi[2]
    assert (out / "scan_photoemission_concentration_scale.png").exists()

    assert cli.main([*run, "--scan", "dark_fermi_level", "0.3", "--scale-defects", "v_Cd"]) == 2
    assert cli.main([*run, "--scale-defects", "v_Cd"]) == 2
    assert cli.main([*run, "--scan", "concentration_scale", "1", "2", "--scan-labels", "one"]) == 2
    assert cli.main([*run, "--scan-labels", "one"]) == 2
    assert cli.main([*run, "--scan", "concentration_scale", "zero"]) == 2
