"""Spectra at real defect concentrations (sample.py): the sum, its checks,
the IR oscillator in absolute units, and concentrations from doped."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import atomic_mass, c, e, epsilon_0

from doped_spectra import sample
from doped_spectra.core import Spectrum
from doped_spectra.defects_file import DarkState, DefectsFileError, read_defects_file

DATA = Path(__file__).parent / "data"
THERMO = DATA / "CdTe_doped_thermo" / "CdTe_LZ_thermo_wout_meta.json.gz"
GRID = np.linspace(0.0, 10.0, 2001)


def _gaussian(centre, width=0.2, height=1.0):
    return height * np.exp(-0.5 * ((GRID - centre) / width) ** 2)


def _bulk():
    return Spectrum(positions=GRID, intensities=_gaussian(3.0, 0.5, 100.0), kind="optical", units="eV",
                    is_stick=False, metadata={"intensity_units": "cm^-1"})


def _excess(centre, height=1e-16, volume=1000.0, radius=5.0):
    return Spectrum(positions=GRID, intensities=_gaussian(centre, 0.2, height), kind="optical", units="eV",
                    is_stick=False, metadata={"supercell_volume_A3": volume, "defects_per_cell": 1,
                                              "perturbed_radius_ang": radius})


def _state(name, concentration, dark):
    return DarkState(name=name, concentration_cm3=concentration, dark=dark, source="given")


# ---------------------------------------------------------------------------
# The sum (module docstring, parts 0 and 3)
# ---------------------------------------------------------------------------


def test_the_sum_is_linear_and_vanishes_with_the_concentration():
    excess = {"A": {0: _excess(5.0), -1: _excess(7.0)}}
    tiny = sample.sample_spectrum(_bulk(), excess, {"A": _state("A", 1e3, {0: 0.25, -1: 0.75})})
    assert tiny.sample.intensities == pytest.approx(_bulk().intensities, abs=1e-10)

    one = sample.sample_spectrum(_bulk(), excess, {"A": _state("A", 1e17, {0: 0.25, -1: 0.75})})
    two = sample.sample_spectrum(_bulk(), excess, {"A": _state("A", 2e17, {0: 0.25, -1: 0.75})})
    assert two.defect_signal == pytest.approx(2 * one.defect_signal, rel=1e-12)
    assert one.contributions["A, q = -1"].intensities.max() == pytest.approx(0.75 * 1e17 * 1e-16, rel=1e-9)
    assert one.sample.intensities == pytest.approx(
        _bulk().intensities + sum(p.intensities for p in one.contributions.values()), rel=1e-12)
    md = one.sample.metadata["checks"]["defects"]["A"]
    assert md["fractions"] == {"0": 0.25, "-1": 0.75} and md["supercell_defect_concentration_cm-3"] == 1e21


def test_two_identical_halves_and_a_negligible_species_change_nothing():
    excess = {"A": {0: _excess(5.0)}}
    whole = sample.sample_spectrum(_bulk(), excess, {"A": _state("A", 1e17, 0)})
    halves = sample.sample_spectrum(_bulk(), {"A1": excess["A"], "A2": excess["A"]},
                                    {"A1": _state("A1", 5e16, 0), "A2": _state("A2", 5e16, 0)})
    assert halves.sample.intensities == pytest.approx(whole.sample.intensities, rel=1e-12)
    with_b = sample.sample_spectrum(_bulk(), {**excess, "B": {1: _excess(6.0)}},
                                    {"A": _state("A", 1e17, 0), "B": _state("B", 1e-3, 1)})
    assert with_b.sample.intensities == pytest.approx(whole.sample.intensities, abs=1e-15)


def test_a_sample_denser_than_its_supercell_is_refused_and_overlap_warns():
    excess = {"A": {0: _excess(5.0, volume=1000.0, radius=8.0)}}
    with pytest.raises(ValueError, match="above its supercell's own defect concentration"):
        sample.sample_spectrum(_bulk(), excess, {"A": _state("A", 2e21, 0)})
    # One per 1000 A^3 is 1e21 cm^-3; at 1e20 an 8 A sphere (2145 A^3) holds
    # another defect with probability 1 - exp(-0.21).
    with pytest.warns(UserWarning, match="no longer independent"):
        result = sample.sample_spectrum(_bulk(), excess, {"A": _state("A", 1e20, 0)})
    assert result.checks["overlap_probability"] == pytest.approx(1 - np.exp(-1e20 * 4 / 3 * np.pi * 512 * 1e-24))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sample.sample_spectrum(_bulk(), excess, {"A": _state("A", 1e18, 0)})


def test_a_charge_state_without_a_spectrum_is_refused():
    with pytest.raises(ValueError, match=r"no spectrum for charge state\(s\) \[-1\]"):
        sample.sample_spectrum(_bulk(), {"A": {0: _excess(5.0)}}, {"A": _state("A", 1e17, {0: 0.9, -1: 0.1})})


# ---------------------------------------------------------------------------
# Visibility (part 4)
# ---------------------------------------------------------------------------


def test_visibility_is_called_only_against_a_given_limit():
    excess = {"A": {0: _excess(5.0, height=1e-16)}}
    result = sample.sample_spectrum(_bulk(), excess, {"A": _state("A", 1e17, 0)})
    table = sample.visibility_table(result)
    assert table["windows_from"] == "sample" and table["note"].startswith("no detection limit")
    row = max(table["rows"], key=lambda r: r["defect_signal"])
    assert 4.5 < row["center"] < 5.5 and row["visible"] is None
    assert row["relative_to_bulk"] == pytest.approx(10.0 / np.abs(_bulk().intensities[(GRID >= row["xmin"]) & (GRID <= row["xmax"])]).max(), rel=1e-3)
    assert sample.visibility_table(result, detection_limit=0.01)["rows"][0]["visible"] is True
    assert sample.visibility_table(result, absolute_detection_limit=50.0)["rows"][0]["visible"] is False

    # At 1e12 cm^-3 nothing passes the 5% threshold in the sample: the
    # windows are then the supercell's, and the table says so.
    dilute = sample.sample_spectrum(_bulk(), excess, {"A": _state("A", 1e12, 0)})
    table = sample.visibility_table(dilute, detection_limit=1e-3)
    assert table["windows_from"] == "supercell" and table["rows"][0]["visible"] is False


# ---------------------------------------------------------------------------
# IR in absolute units (part 5)
# ---------------------------------------------------------------------------


def _modes():
    """Two optical modes of a 2-atom cell, with anisotropic Born charges."""
    rng = np.random.default_rng(3)
    freqs = np.array([0.0, 0.0, 0.0, 150.0, 210.0, 260.0])
    vectors = np.linalg.qr(rng.normal(size=(6, 6)))[0].T.reshape(6, 2, 3)
    masses = np.array([112.41, 127.6])
    eig = vectors / np.sqrt(masses)[None, :, None]
    born = np.array([2.3 * np.eye(3) + 0.1 * rng.normal(size=(3, 3)), -2.3 * np.eye(3)])
    born[1] = -born[0]
    return freqs, eig, born


def test_the_ir_oscillators_static_limit_is_the_ionic_dielectric_tensor():
    from doped_spectra.ir import ionic_dielectric_tensor, ir_spectrum_from_arrays

    freqs, eig, born = _modes()
    volume = 68.0
    spectrum = ir_spectrum_from_arrays(freqs, eig, born)
    omega = 2 * np.pi * c * 100 * spectrum.positions
    strengths = spectrum.intensities * e**2 / (3 * epsilon_0 * volume * 1e-30 * atomic_mass)
    static = float(np.sum(strengths / omega**2))
    assert static == pytest.approx(np.trace(ionic_dielectric_tensor(freqs, eig, born, volume)) / 3, rel=1e-12)


def test_the_integrated_absorption_is_the_lorentz_oscillators():
    """alpha(nu) = 2 w kappa / c of the full oscillator model, integrated,
    against N sum_m |z_m|^2 e^2 / (12 n c^2 eps0 u) with n = sqrt(eps_inf)."""
    from doped_spectra.ir import ir_spectrum_from_arrays

    freqs, eig, born = _modes()
    spectrum = ir_spectrum_from_arrays(freqs, eig, born)
    density = 1e17 * 1e6  # 1e17 cm^-3, in m^-3
    eps_inf, gamma_cm1 = 7.2, 0.2
    nu = np.linspace(1.0, 2000.0, 400_001)
    omega = 2 * np.pi * c * 100 * nu
    eps = np.full(nu.shape, eps_inf, dtype=complex)
    for position, intensity in zip(spectrum.positions, spectrum.intensities):
        w0, damping = 2 * np.pi * c * 100 * position, 2 * np.pi * c * 100 * gamma_cm1
        eps += density * intensity * e**2 / (3 * epsilon_0 * atomic_mass) / (w0**2 - omega**2 - 1j * damping * omega)
    alpha_cm = 2 * omega * np.sqrt(eps).imag / c / 100
    integrated = np.trapezoid(alpha_cm, nu)
    expected = 1e17 * sample.ir_integrated_absorption(spectrum.intensities, np.sqrt(eps_inf)).sum()
    assert integrated == pytest.approx(expected, rel=2e-3)
    # The prefactor itself: e^2 / (12 c^2 eps0 u), in cm.
    assert sample.IR_INTEGRATED_ABSORPTION_CM == pytest.approx(1.6188e-16, rel=1e-4)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_ir_excess_of_the_bulk_against_itself_is_nothing(tmp_path):
    pytest.importorskip("phonopy")
    from test_ir import _real_ir

    bulk = _real_ir(tmp_path)
    grid = np.linspace(100.0, 200.0, 2001)
    excess, alpha = sample.ir_excess(bulk, bulk, grid, linewidth_cm1=3.0)
    assert np.abs(excess.intensities).max() < 1e-12 * alpha.intensities.max() * 1e-21
    md = excess.metadata
    assert md["refractive_index"] == pytest.approx(np.sqrt(8.7217), rel=1e-3) and md["intensity_units"] == "cm^2"
    # The bulk's TO line at 139.3 cm^-1 absorbs some 1e4 cm^-1 at its peak:
    # the reststrahlen band the docs warn about.
    assert 1e3 < alpha.intensities.max() < 1e6 and abs(grid[alpha.intensities.argmax()] - 139.3) < 0.5


# ---------------------------------------------------------------------------
# Concentrations and fractions from doped (part 1)
# ---------------------------------------------------------------------------


def _doped_file(tmp_path, defects, **doped):
    path = tmp_path / "defects.yaml"
    path.write_text(json.dumps({"doped": {"thermodynamics": str(THERMO), **doped}, "defects": defects}))
    return read_defects_file(path, defect_keys={"dirs", "configurations"})


def test_concentrations_and_fractions_are_dopeds(tmp_path):
    pytest.importorskip("doped")
    from doped_spectra import from_doped

    file = _doped_file(tmp_path, {"v_Cd": {"dirs": {0: "a", -1: "b", -2: "c"}}}, chempot_limit="CdTe-Te",
                       annealing_temperature=873)
    state = file.dark_state("v_Cd", temperature=300.0, keep={0, -1, -2})
    reference = from_doped.dark_defect_state(str(THERMO), "v_Cd", temperature=300.0, annealing_temperature=873,
                                             limit="CdTe-Te")
    assert state.concentration_cm3 == pytest.approx(reference.defect_concentration_cm3, rel=1e-12)
    assert state.fractions() == pytest.approx(reference.populations, rel=1e-12)
    assert state.concentration_from == "doped" and state.record["fermi_level_from"] == "quenched"


def test_a_charge_state_with_no_calculation_is_dropped_only_below_max_dropped(tmp_path):
    """At E_F = 0.33 eV 3.3% of v_Cd sits in q = -2, which has no
    calculation here: refused at the default 1e-3, dropped at 0.05."""
    pytest.importorskip("doped")
    file = _doped_file(tmp_path, {"v_Cd": {"dirs": {0: "a", -1: "b"}}}, chempot_limit="CdTe-Te")
    with pytest.raises(ValueError, match="more than max_dropped"):
        file.dark_state("v_Cd", temperature=300.0, keep={0, -1}, overrides={"dark_fermi_level": 0.33})
    state = file.dark_state("v_Cd", temperature=300.0, keep={0, -1}, max_dropped=0.05,
                            overrides={"dark_fermi_level": 0.33})
    assert sum(state.fractions().values()) == pytest.approx(1.0) and "-2" in state.record["dropped_charge_states"]


def test_the_file_is_checked_strictly(tmp_path):
    path = tmp_path / "defects.yaml"
    path.write_text(json.dumps({"defects": {"A": {"concentration": 1e17, "dark_charge": 0, "colour": "red"}}}))
    with pytest.raises(DefectsFileError, match="unknown key"):
        read_defects_file(path, defect_keys={"dirs"})
    path.write_text(json.dumps({"defects": {"A": {"concentration": 1e17, "dark_charge": 0,
                                                  "transition_levels": {0: 0.3}}}}))
    with pytest.raises(DefectsFileError, match="would not be used"):
        read_defects_file(path).dark_state("A", temperature=300.0)
    path.write_text(json.dumps({"defects": {"A": {"concentration": 1e17, "dark_charge": -1, "dirs": {0: "x"}}}}))
    with pytest.raises(DefectsFileError, match="no data for that charge state"):
        read_defects_file(path, defect_keys={"dirs"}).dark_state("A", temperature=300.0, keep={0})


class _Entry:
    def __init__(self, name, charge, energy):
        self.name, self.charge_state, self.energy = name, charge, energy

    def formation_energy(self, vbm, fermi_level):
        return self.energy


class _Thermo:
    vbm = 0.0

    def __init__(self, entries):
        self.all_entries = {"X": entries}


def test_a_configuration_within_a_few_kt_must_be_named():
    kt = 8.617333262e-5 * 300.0
    thermo = _Thermo([_Entry("X_0", 0, 1.0), _Entry("X_0_meta", 0, 1.0 + kt), _Entry("X_-1", -1, 1.5)])
    with pytest.raises(ValueError, match="Say which one"):
        sample.configuration_check(thermo, "X", {0, -1}, 300.0)
    record = sample.configuration_check(thermo, "X", {0, -1}, 300.0, chosen={0: "X_0_meta"})
    assert record["0"]["configuration"] == "X_0_meta"
    assert record["0"]["share_of_charge_state"] == pytest.approx(np.exp(-1) / (1 + np.exp(-1)))
    assert record["-1"]["configurations_within_window"] == ["X_-1"]
    with pytest.raises(ValueError, match="is not a q = \\+0 entry"):
        sample.configuration_check(thermo, "X", {0}, 300.0, chosen={0: "X_-1"})
    # Far apart, nothing needs naming.
    far = _Thermo([_Entry("X_0", 0, 1.0), _Entry("X_0_meta", 0, 1.0 + 10 * kt)])
    assert sample.configuration_check(far, "X", {0}, 300.0)["0"]["configuration"] == "X_0"


# ---------------------------------------------------------------------------
# Builders (part 2)
# ---------------------------------------------------------------------------


def _area(spectrum_x, y, lo, hi):
    inside = (spectrum_x >= lo) & (spectrum_x <= hi)
    return float(np.trapezoid(y[inside], spectrum_x[inside]))


def test_the_site_fraction_on_a_synthetic_cell_with_known_shifts():
    """Four first-shell nuclei moved by +10 ppm, twelve second-shell by
    +1 ppm, the rest by 0.01: at N, a fraction N 16 / n_species of the
    bulk line moves, 4/16 of it to +10 ppm."""
    rows = ([{"site_index": i, "species": "Cd", "distance_ang": 2.8, "shift_ppm": 10.0} for i in range(4)]
            + [{"site_index": 4 + i, "species": "Cd", "distance_ang": 4.6, "shift_ppm": 1.0} for i in range(12)]
            + [{"site_index": 16 + i, "species": "Cd", "distance_ang": 7.0, "shift_ppm": 0.01} for i in range(20)]
            + [{"site_index": 40 + i, "species": "Te", "distance_ang": 2.8, "shift_ppm": 50.0} for i in range(4)])
    grid = np.linspace(-20.0, 30.0, 25001)
    density = 1.47e22  # Cd in CdTe, cm^-3
    excess, bulk = sample.site_excess_from_rows(rows, value_key="shift_ppm", species="Cd", grid=grid, linewidth=0.02,
                                                radius=5.0, species_density_cm3=density, kind="nmr", units="ppm",
                                                volume_a3=2000.0)
    assert excess.metadata["sites_within_radius"] == 16
    result = sample.sample_spectrum(bulk, {"v_Cd": {0: excess}}, {"v_Cd": _state("v_Cd", 1e19, 0)})
    fraction = 1e19 * excess.metadata["affected_per_defect_cm3"]
    assert fraction == pytest.approx(1e19 * 16 / density)
    # Lines 0.02 ppm wide: the windows below hold all but ~0.2% of each.
    signal = result.defect_signal
    assert _area(grid, signal, 5.0, 15.0) == pytest.approx(fraction * 4 / 16, rel=1e-2)
    # +-0.5 ppm about a line 0.02 ppm wide holds (2/pi) atan(0.5/0.01) = 98.7% of it.
    assert _area(grid, signal, 0.5, 1.5) == pytest.approx(fraction * 12 / 16 * 2 / np.pi * np.arctan(50), rel=1e-2)
    assert _area(grid, signal, -0.5, 0.5) == pytest.approx(-fraction * 2 / np.pi * np.arctan(50), rel=1e-2)
    assert _area(grid, signal, -20, 30) == pytest.approx(0.0, abs=1e-3 * fraction)


def test_raman_is_relative_to_the_bulks_strongest_line():
    from doped_spectra.core import Spectrum as S

    bulk = S(positions=np.array([120.0, 140.0, 140.0, 140.0]), intensities=np.array([1.0, 2.0, 2.0, 2.0]),
             kind="raman", units="cm-1", is_stick=True)
    defect = S(positions=np.array([120.0, 140.0, 140.0, 140.0, 160.0]),
               intensities=np.array([1.0, 2.0, 2.0, 2.0, 0.6]), kind="raman", units="cm-1", is_stick=True)
    grid = np.linspace(50.0, 250.0, 40001)
    excess, relative = sample.raman_excess_from_spectra(defect, 2000.0, bulk, 2000.0, grid, linewidth_cm1=0.1,
                                                        perturbed_radius=3.0)
    assert _area(grid, relative.intensities, 130, 150) == pytest.approx(1.0, rel=1e-2)  # the T2 triplet, area one
    result = sample.sample_spectrum(relative, {"X": {0: excess}}, {"X": _state("X", 1e20, 0)})
    # 0.6 of 6 units of activity, per 2000 A^3, at 1e20 cm^-3: 0.02 of the T2 line.
    assert _area(grid, result.defect_signal, 150, 170) == pytest.approx(0.6 / 6.0 * 2000e-24 * 1e20, rel=1e-2)
    assert "relative" in excess.metadata["limits"]


def test_the_pdos_excess_scales_the_bulk_to_the_defect_cells_volume():
    from doped_spectra.core import Spectrum as S

    grid = np.linspace(-5.0, 5.0, 1001)
    bulk = S(positions=grid, intensities=np.exp(-grid**2), kind="photoemission", units="eV", is_stick=False)
    doubled = S(positions=grid, intensities=2 * np.exp(-grid**2), kind="photoemission", units="eV", is_stick=False)
    excess, per_volume = sample.pdos_excess_from_spectra(doubled, 2000.0, bulk, 1000.0, perturbed_radius=5.0)
    assert np.abs(excess.intensities).max() < 1e-12
    assert per_volume.intensities.max() == pytest.approx(1.0 / 1000e-24)


def _xas_site(distance, charge=None, aligned=False, shift=0.0, multiplicity=1):
    from doped_spectra.core import Spectrum as S

    energies = np.linspace(-10.0, 30.0, 401)
    return S(positions=energies, intensities=np.tanh(energies - shift) + 1, kind="xas", units="eV", is_stick=False,
             metadata={"distance_to_defect": distance, "cell_charge": charge, "aligned": aligned,
                       "multiplicity": multiplicity, "species": "Te"})


def test_an_unaligned_charged_xas_cell_is_refused_and_an_aligned_one_counted():
    bulk = {0: _xas_site(None, aligned=True)}
    sites = {3: _xas_site(2.8, charge=-2, shift=0.5, multiplicity=4), 9: _xas_site(9.0, charge=-2)}
    with pytest.raises(ValueError, match="refusing to compare spectra from a charged"):
        sample.xas_excess_from_sites(sites, bulk, radius=5.0, absorber_density_cm3=1.47e22, defect_volume_a3=2000.0)
    excess, per_absorber = sample.xas_excess_from_sites(sites, bulk, radius=5.0, alignment_eV=0.0,
                                                        absorber_density_cm3=1.47e22, defect_volume_a3=2000.0)
    assert excess.metadata["absorbers_within_radius"] == 4 and excess.metadata["distances_ang"] == [2.8]
    expected = 4 * ((np.tanh(per_absorber.positions - 0.5) + 1) - per_absorber.intensities) / 1.47e22
    assert excess.intensities == pytest.approx(expected, abs=1e-30)


def test_an_unaligned_charged_xps_cell_is_refused(tmp_path):
    with pytest.raises(ValueError, match="charged supercell"):
        sample.site_shift_excess("xps", tmp_path, tmp_path, np.linspace(-5, 5, 11), species="Te", linewidth=0.1,
                                 radius=5.0, level="3d", charge=-1)


# ---------------------------------------------------------------------------
# spec sample, end to end
# ---------------------------------------------------------------------------


def _network_ir(tmp_path):
    """IR calculations of a 4x4x4 spring network with Born charges of +-1
    alternating over the lattice: the bulk, finite displacements in full,
    and a defect whose bond along +x from atom 0 is three times stiffer,
    displaced within 3.1 A."""
    pytest.importorskip("phonopy")
    from _harmonic import finish_runs, write_harmonic_displacements
    from test_hessian import _cubic, _neighbour, _springs
    from test_ir import _fake_lepsilon_vasprun

    from doped_spectra.ir import generate_ir_calculation

    structure = _cubic(4)
    signs = np.array([(-1) ** int(round(sum(site.frac_coords * 4))) for site in structure])
    born = _fake_lepsilon_vasprun(signs[:, None, None] * np.eye(3), 7.0 * np.eye(3))
    bulk = tmp_path / "bulk"
    info = generate_ir_calculation(structure, bulk)
    finish_runs(info["displacement_dirs"], structure, _springs(structure))
    defect = tmp_path / "defect"
    stiff = (0, _neighbour(structure, 0, [1, 0, 0]))
    write_harmonic_displacements(structure, _springs(structure, stiff), defect, 3.1, structure[0].frac_coords)
    for root in (bulk, defect):
        (root / "born_charges" / "vasprun.xml").write_text(born)
    return bulk, defect


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_spec_sample_ir_end_to_end(tmp_path):
    from doped_spectra import cli

    bulk, defect = _network_ir(tmp_path)
    path = tmp_path / "defects.yaml"
    path.write_text(json.dumps({"defects": {"X": {"concentration": 1e19, "dark_charge": 0, "dirs": {0: "defect"}}}}))
    out = tmp_path / "out"
    run = ["sample", "--technique", "ir", "--bulk", str(bulk), "--defects", str(path), "--output-dir", str(out)]
    assert cli.main([*run, "--linewidth", "5", "--fill", "bulk", "--bulk-fc", str(bulk),
                     "--detection-limit", "0.01"]) == 0
    for name in ("sample_ir.json", "bulk_ir.json", "visibility_ir.md", "sample_ir.png", "contributions_ir/X_q0.json"):
        assert (out / name).exists(), name
    data = json.loads((out / "sample_ir.json").read_text())
    x, y = np.array(data["positions"]), np.array(data["intensities"])
    alpha_bulk = np.array(json.loads((out / "bulk_ir.json").read_text())["intensities"])
    # The total oscillator strength is sum_a |Z*_a|^2 / M_a, whatever the
    # force constants: the stiff bond only moves intensity between modes.
    moved = np.trapezoid(np.abs(y - alpha_bulk), x)
    assert moved > 0 and abs(np.trapezoid(y - alpha_bulk, x)) < 0.02 * np.trapezoid(alpha_bulk, x) * 1e19 * 1728e-24
    md = data["metadata"]
    assert md["checks"]["defects"]["X"]["supercell_defect_concentration_cm-3"] == pytest.approx(1e24 / 1728.0)
    assert md["refractive_index"] == pytest.approx(np.sqrt(7.0)) and md["visibility"]["detection_limit"] == 0.01

    # A scan over the Fermi level, with transition levels instead of a dark charge.
    path.write_text(json.dumps({"dark_fermi_level": 0.5, "defects": {"X": {
        "concentration": 1e19, "transition_levels": {0: 0.5}, "dirs": {0: "defect", -1: "defect"}}}}))
    assert cli.main([*run, "--linewidth", "5", "--fill", "bulk", "--bulk-fc", str(bulk),
                     "--scan", "dark_fermi_level", "0.3", "0.5", "0.7"]) == 0
    scan = json.loads((out / "scan_ir_dark_fermi_level.json").read_text())
    assert [p["value"] for p in scan["points"]] == [0.3, 0.5, 0.7]
    assert scan["points"][1]["defects"]["X"]["fractions"] == pytest.approx({"0": 0.5, "-1": 0.5})
    assert (out / "scan_ir_dark_fermi_level.png").exists()

    # Refused: a technique that is not a sum, flags of another technique,
    # a missing linewidth, and a clamped partial Hessian.
    assert cli.main([*run, "--technique", "pl"]) == 2
    assert cli.main([*run, "--linewidth", "5", "--species", "Cd"]) == 2
    assert cli.main(run) == 2
    with pytest.raises(ValueError, match="clamped crystal"):
        from doped_spectra import sample as s

        s.ir_excess(defect, bulk, linewidth_cm1=5.0)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_spec_report_adds_the_spectrum_at_real_concentrations(tmp_path):
    """spec report --defects: the IR technique the file has directories for
    gets its sample figure and a visibility table in summary.md. The defect
    is a full finite-displacement run here: its atom 0 moved 0.05 A along
    the stiff bond, so Phonopy's symmetry is the defect's own."""
    from _harmonic import finish_runs
    from test_hessian import _cubic, _neighbour, _springs
    from test_ir import _fake_lepsilon_vasprun

    from doped_spectra import cli
    from doped_spectra.ir import generate_ir_calculation

    bulk, _ = _network_ir(tmp_path)
    structure = _cubic(4)
    stiff = (0, _neighbour(structure, 0, [1, 0, 0]))
    moved = structure.copy()
    moved.translate_sites([0], [0.05, 0.0, 0.0], frac_coords=False)
    defect = tmp_path / "defect_fd"
    info = generate_ir_calculation(moved, defect)
    finish_runs(info["displacement_dirs"], moved, _springs(structure, stiff))
    (defect / "born_charges" / "vasprun.xml").write_text((bulk / "born_charges" / "vasprun.xml").read_text())

    path = tmp_path / "defects.yaml"
    path.write_text(json.dumps({"defects": {"X": {"concentration": 1e19, "dark_charge": 0,
                                                  "dirs": {"ir": {0: "defect_fd"}}}}}))
    out = tmp_path / "report"
    run = ["report", "--defect", f"ir={defect}", "--bulk", f"ir={bulk}", "--output-dir", str(out)]
    assert cli.main([*run, "--defects", str(path), "--sample-option", "ir.linewidth=5",
                     "--detection-limit", "ir=0.01"]) == 0
    summary = (out / "summary.md").read_text()
    assert "### At real concentrations" in summary and "X: 1e+19 cm^-3 (file); q = 0: 1" in summary
    assert (out / "ir_sample.png").exists()

    # Over several techniques the dirs must name theirs; a technique with
    # directories in the file but no --defect cannot be drawn.
    path.write_text(json.dumps({"defects": {"X": {"concentration": 1e19, "dark_charge": 0, "dirs": {0: "defect_fd"}}}}))
    assert cli.main([*run, "--defects", str(path)]) == 2
    path.write_text(json.dumps({"defects": {"X": {"concentration": 1e19, "dark_charge": 0,
                                                  "dirs": {"ir": {0: "defect_fd"}, "xps": {0: "nowhere"}}}}}))
    assert cli.main([*run, "--defects", str(path), "--sample-option", "ir.linewidth=5"]) == 1
    assert cli.main([*run, "--sample-option", "ir.linewidth=5"]) == 2


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_two_supercell_sizes_record_their_difference(tmp_path):
    """larger_dirs with larger_bulk: the second size's excess is built too
    and its difference recorded. The same cell twice differs by nothing."""
    bulk, defect = _network_ir(tmp_path)
    path = tmp_path / "defects.yaml"
    path.write_text(json.dumps({"larger_bulk": "bulk", "defects": {"X": {
        "concentration": 1e18, "dark_charge": 0, "dirs": {0: "defect"}, "larger_dirs": {0: "defect"}}}}))
    file = read_defects_file(path, defect_keys=sample.SAMPLE_DEFECT_KEYS, top_level_keys=sample.SAMPLE_TOP_LEVEL_KEYS)
    from doped_spectra.hessian import BulkFiller

    result = sample.sample_from_file("ir", bulk, file, options={"linewidth_cm1": 5.0, "fill": BulkFiller(bulk)})
    record = result.checks["defects"]["X"]["charge_states"]["X, q = 0"]["supercell_size_difference"]
    assert record["relative_difference"] < 1e-12 and record["larger_supercell_volume_A3"] == pytest.approx(1728.0)
    path.write_text(json.dumps({"defects": {"X": {"concentration": 1e18, "dark_charge": 0, "dirs": {0: "defect"},
                                                  "larger_dirs": {0: "defect"}}}}))
    file = read_defects_file(path, defect_keys=sample.SAMPLE_DEFECT_KEYS, top_level_keys=sample.SAMPLE_TOP_LEVEL_KEYS)
    with pytest.raises(DefectsFileError, match="larger_dirs need larger_bulk"):
        sample.build_excesses("ir", bulk, file, options={"linewidth_cm1": 5.0, "fill": BulkFiller(bulk)})


def test_quenched_concentrations_are_dopeds_own(tmp_path):
    """Against doped's get_fermi_level_and_concentrations directly: v_Cd
    annealed at 873 K at the CdTe-Te limit, measured at 300 K."""
    pytest.importorskip("doped")
    from doped.thermodynamics import DefectThermodynamics

    thermo = DefectThermodynamics.from_json(str(THERMO))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, _, frame = thermo.get_fermi_level_and_concentrations(
            annealing_temperature=873, quenched_temperature=300, limit="CdTe-Te", per_charge=True,
            skip_formatting=True)
    concentrations = frame.loc["v_Cd"]["Concentration (cm^-3)"]
    file = _doped_file(tmp_path, {"v_Cd": {"dirs": {0: "a", -1: "b", -2: "c"}}}, chempot_limit="CdTe-Te",
                       annealing_temperature=873)
    state = file.dark_state("v_Cd", temperature=300.0, keep={0, -1, -2})
    assert state.concentration_cm3 == pytest.approx(float(concentrations.sum()), rel=1e-6)
    fractions = state.fractions()
    for label, value in concentrations.items():
        assert fractions[int(label)] == pytest.approx(value / concentrations.sum(), rel=1e-6)


def test_real_vcd0_nmr_site_excess(tmp_path):
    """The NMR route on real VASP 6.6.0 shieldings: bulk CdTe (64 atoms)
    and relaxed v_Cd(0) (63 atoms), 125Te, R = 5.1 A: the four Te next to
    the vacancy. In this cell Te 5.4 A away is shifted by 10^4 ppm too, so
    the warning that R leaves part of the defect out fires; and the two
    cells' G=0 terms differ, a constant in every shift, recorded."""
    import shutil

    from pymatgen.core import Lattice, Structure

    from test_nmr import _REAL_LCHIMAG_OUTCAR

    from doped_spectra.nmr import parse_nmr_calculation

    def outcar_cell(path, natoms):
        # The last positions block is the cell's (the first can be the
        # POSCAR's primitive header), and the lattice the one before it.
        lines = Path(path).read_text(errors="replace").splitlines()
        j = max(k for k, line in enumerate(lines) if "position of ions in fractional coordinates" in line)
        i = max(k for k, line in enumerate(lines[:j]) if "direct lattice vectors" in line)
        lattice = np.array([[float(x) for x in lines[i + 1 + r].split()[:3]] for r in range(3)])
        frac = np.array([[float(x) for x in lines[j + 1 + r].split()[:3]] for r in range(natoms)])
        return Structure(Lattice(lattice), ["Cd"] * (natoms - 32) + ["Te"] * 32, frac)

    dirs = {}
    for label, source, natoms in (("bulk", _REAL_LCHIMAG_OUTCAR, 64),
                                  ("defect", DATA / "CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR", 63)):
        dirs[label] = tmp_path / label
        dirs[label].mkdir()
        shutil.copy(source, dirs[label] / "OUTCAR")
        outcar_cell(source, natoms).to(filename=str(dirs[label] / "POSCAR"))

    with pytest.warns(UserWarning, match="R leaves part of the defect out"):
        excess, line = sample.site_shift_excess("nmr", dirs["defect"], dirs["bulk"], species="Te", linewidth=5.0,
                                                radius=5.1, defect_frac_coords=[0.5, 0.5, 0.5])
    md = excess.metadata
    assert md["sites_within_radius"] == 4 and all(site["distance_ang"] < 3.0 for site in md["sites"])
    assert md["largest_shift_beyond_radius"] > 1e3 and md["validity"] == {"defect": "validated", "bulk": "validated"}
    constant = {k: np.mean([s.sigma_iso_ppm - s.sigma_iso_ppm_excl_g0 for s in parse_nmr_calculation(d).sites])
                for k, d in dirs.items()}
    assert md["g0_offset_in_shifts_ppm"] == pytest.approx(constant["bulk"] - constant["defect"], rel=1e-9)
    density = md["species_density_cm-3"]
    assert density == pytest.approx(32 / (outcar_cell(_REAL_LCHIMAG_OUTCAR, 64).volume * 1e-24))
    sample.sample_spectrum(line, {"v_Cd": {0: excess}}, {"v_Cd": _state("v_Cd", 1e17, 0)})
    assert 1e17 * md["affected_per_defect_cm3"] == pytest.approx(1e17 * 4 / density)


def test_uv_vis_is_routed_through_absorption_cross_section(tmp_path):
    """optical_excess gives absorption_cross_section's cross-section and
    absorption_coefficient's bulk, on the energies both cover: GPAW-format
    optical directories written as test_optical_gpaw writes them."""
    from pymatgen.core import Lattice, Structure

    from test_optical_gpaw import export, setup

    from doped_spectra import optical

    a = 5.43 / 2
    cell = Structure(Lattice([[0, a, a], [a, 0, a], [a, a, 0]]), ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    bulk, defect = tmp_path / "bulk", tmp_path / "defect"
    for directory, scale in ((bulk, 1.0), (defect, 1.3)):
        setup(cell, directory)
        eps = np.array([[2 + 1j, 1 + 2j, -2 + 0.5j], [3 + 2j, 2 + 3j, -1 + 1j], [4 + 3j, 3 + 4j, -0.5 + 2j]])
        export(directory, eps_lfe_xyz=eps * scale)
    excess, alpha = sample.optical_excess(defect, bulk)
    sigma = optical.absorption_cross_section(optical.parse_optical_calculation(defect),
                                             optical.parse_optical_calculation(bulk))
    assert excess.intensities == pytest.approx(np.interp(excess.positions, sigma.positions, sigma.intensities))
    reference = optical.absorption_coefficient(optical.parse_optical_calculation(bulk))
    assert alpha.intensities == pytest.approx(np.interp(alpha.positions, reference.positions, reference.intensities))
    assert excess.metadata["intensity_units"] == "cm^2" and alpha.metadata["intensity_units"] == "cm^-1"
