"""Several defect species sharing the carriers: srh.
shared_steady_state_trapping, tas.defects_transient_absorption, the
kinetics with several species, and `--defects FILE` (srh.py's module
docstring, part 4).

The checks lean on invariants that hold whatever the species are:

- one defect split into two identical halves is the same defect;
- a species at a negligible concentration changes nothing;
- each species sits on its own chain's steady state at the shared free
  densities, and charge balances over all of them together;
- with emission and no pump, every species is in its dark state.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from doped_spectra import cli, kinetics, srh, tas
from doped_spectra.core import Spectrum

DATA = Path(__file__).parent / "data"
HOST = DATA / "CdTe_prim_LOPTICS" / "lvel_isym0"
THERMO = DATA / "CdTe_doped_thermo" / "CdTe_LZ_thermo_wout_meta.json.gz"


@pytest.fixture(scope="module")
def host():
    return tas.parse_tas_calculation(HOST)


@pytest.fixture(scope="module")
def background(host):
    return tas.dark_carrier_densities(host, 300, 0.3)


def _species(name, concentration, *, dark=0, emission=False):
    """A: one (0/-1) level at 0.33 eV. B: a (+1/0)/(0/-1) chain at 0.15 and 0.45 eV."""
    if name.startswith("A"):
        levels, electron, hole = {0: 0.33}, {0: 1e-8}, {-1: 1e-7}
    else:
        levels, electron, hole = {1: 0.15, 0: 0.45}, {1: 2e-8, 0: 5e-9}, {0: 1e-7, -1: 4e-8}
    if emission:
        dark = srh.equilibrium_populations(levels, 0.3, 300)
    return srh.DefectSpecies(name, concentration, dark, electron, hole)


def _sigma(center, amplitude):
    grid = np.linspace(0.0, 10.0, 2001)
    return Spectrum(grid, amplitude * np.exp(-(((grid - center) / 0.15) ** 2)), kind="optical", units="eV",
                    is_stick=False, metadata={"quantity": "absorption_cross_section", "intensity_units": "cm^2",
                                              "supercell_defect_concentration_cm-3": 4.6e20})


SIGMA_A = {0: _sigma(0.40, 1e-15), -1: _sigma(0.55, 5e-16)}
SIGMA_B = {1: _sigma(0.25, 2e-15), 0: _sigma(0.35, 1e-15), -1: _sigma(0.60, 8e-16)}


# ---------------------------------------------------------------------------
# The shared steady state
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("emission", [False, True])
def test_a_defect_split_in_two_halves_is_the_same_defect(background, emission):
    whole = srh.shared_steady_state_trapping([_species("A", 1e17, emission=emission)], 1e18,
                                             background=background if emission else None)
    halves = srh.shared_steady_state_trapping([_species("A1", 5e16, emission=emission),
                                               _species("A2", 5e16, emission=emission)], 1e18,
                                              background=background if emission else None)
    for q, f in whole.species["A"].populations.items():
        assert halves.species["A1"].populations[q] == pytest.approx(f, rel=1e-9)
        assert halves.species["A2"].populations[q] == pytest.approx(f, rel=1e-9)
    assert halves.free_electron_density_cm3 == pytest.approx(whole.free_electron_density_cm3, rel=1e-12)
    assert halves.recombination_rate_cm3_s == pytest.approx(whole.recombination_rate_cm3_s, rel=1e-9)
    assert halves.species["A1"].metadata["shared_with"] == ["A2"]


def test_a_negligible_species_changes_nothing():
    alone = srh.steady_state_trapping(1e17, 0, 1e18, {0: 1e-8}, {-1: 1e-7})
    together = srh.shared_steady_state_trapping([_species("A", 1e17), _species("B", 1.0)], 1e18)
    assert together.species["A"].populations[-1] == pytest.approx(alone.populations[-1], rel=1e-12)


@pytest.mark.parametrize("emission", [False, True])
def test_each_species_sits_on_its_own_chain_and_charge_balances_over_all(background, emission):
    species = [_species("A", 1e17, emission=emission), _species("B", 3e16, emission=emission)]
    state = srh.shared_steady_state_trapping(species, 1e18, background=background if emission else None)
    n, p = state.free_electron_density_cm3, state.free_hole_density_cm3
    n0, p0 = (background if emission else (0.0, 0.0))
    charge = 0.0
    for sp in species:
        thermal = srh.detailed_balance_densities(sp.dark, background) if emission else None
        again = srh.chain_populations(sp.electron_capture, sp.hole_capture, n, p, thermal_densities=thermal)
        own = state.species[sp.name].populations
        for q, f in again.items():
            assert own[q] == pytest.approx(f, rel=1e-8, abs=1e-15)
        dark = sp.dark if isinstance(sp.dark, dict) else {sp.dark: 1.0}
        charge += sp.concentration_cm3 * (sum(q * f for q, f in own.items()) - sum(q * f for q, f in dark.items()))
    assert (n - n0) - (p - p0) == pytest.approx(charge, rel=1e-8, abs=1e-8 * 1e18)
    assert state.recombination_rate_cm3_s == pytest.approx(
        sum(s.recombination_rate_cm3_s for s in state.species.values()), rel=1e-12)


def test_a_fast_trap_starves_a_slow_one():
    """A dense trap that takes electrons fast leaves few for a sparse one."""
    slow = _species("slow", 1e16)
    alone = srh.shared_steady_state_trapping([slow], 1e18)
    together = srh.shared_steady_state_trapping([srh.DefectSpecies("fast", 1e18, 0, {0: 1e-6}, {-1: 1e-9}), slow], 1e18)
    assert together.free_electron_density_cm3 < 0.1 * alone.free_electron_density_cm3
    assert together.species["slow"].populations[-1] < 0.1 * alone.species["slow"].populations[-1]


def test_with_emission_and_no_pump_every_species_is_in_its_dark_state(background):
    species = [_species("A", 1e17, emission=True), _species("B", 3e16, emission=True)]
    state = srh.shared_steady_state_trapping(species, 0.0, background=background)
    for sp in species:
        for q, f in sp.dark.items():
            assert state.species[sp.name].populations[q] == pytest.approx(f, rel=1e-9, abs=1e-15)
    assert abs(state.recombination_rate_cm3_s) < 1e-12 * 1e17 * 1e-7 * max(background)


def test_what_a_shared_steady_state_cannot_use_is_refused(background):
    with pytest.raises(ValueError, match="distinct names"):
        srh.shared_steady_state_trapping([_species("A", 1e16), _species("A", 1e16)], 1e18)
    with pytest.raises(ValueError, match="No defect species"):
        srh.shared_steady_state_trapping([], 1e18)
    with pytest.raises(ValueError, match="as a distribution"):  # one capture-only species among emitting ones
        srh.shared_steady_state_trapping([_species("A", 1e16, emission=True), _species("B", 1e16)], 1e18,
                                         background=background)
    with pytest.raises(ValueError, match="concentration of B must be positive"):
        srh.shared_steady_state_trapping([_species("A", 1e16), _species("B", 0.0)], 1e18)


# ---------------------------------------------------------------------------
# Defect TAS with several species
# ---------------------------------------------------------------------------


def test_the_tas_is_the_host_at_the_shared_densities_plus_each_species_part(host, background):
    species = [_species("A", 1e17, emission=True), _species("B", 3e16, emission=True)]
    state = srh.shared_steady_state_trapping(species, 1e18, background=background)
    spectrum = tas.defects_transient_absorption(host, species, {"A": SIGMA_A, "B": SIGMA_B}, state, 300, 1e18,
                                                dark_fermi_level=0.3)
    md = spectrum.metadata
    assert md["free_electron_density_cm-3"] == pytest.approx(state.free_electron_density_cm3, rel=1e-12)
    assert md["free_hole_density_cm-3"] == pytest.approx(state.free_hole_density_cm3, rel=1e-12)
    n0, p0 = background
    host_term = tas.transient_absorption(host, 300, state.free_electron_density_cm3 - n0,
                                         hole_density=state.free_hole_density_cm3 - p0, dark_fermi_level=0.3)
    np.testing.assert_allclose(md["host_delta_alpha_cm-1"], host_term.intensities, rtol=1e-9, atol=1e-9)
    assert {key.split(",")[0] for key in md["defect_components_cm-1"]} == {"A", "B"}
    np.testing.assert_allclose(spectrum.intensities,
                               md["host_delta_alpha_cm-1"] + sum(md["defect_components_cm-1"].values()))
    assert md["defects"]["B"]["light_populations"]["+1"] == pytest.approx(state.species["B"].populations[1])

    # A species' state from a shared solve is not one defect's on its own.
    with pytest.raises(ValueError, match="solved together with B"):
        tas.defect_transient_absorption(host, SIGMA_A, 1e17, species[0].dark, state.species["A"], 300, 1e18,
                                        dark_fermi_level=0.3)


def test_the_tas_of_a_defect_split_in_two_halves_is_the_same(host):
    whole = tas.defect_transient_absorption(host, SIGMA_A, 1e17, 0, {-1: 0.3}, 300, 1e18)
    halves = tas.defects_transient_absorption(host, [_species("A1", 5e16), _species("A2", 5e16)],
                                              {"A1": SIGMA_A, "A2": SIGMA_A}, {"A1": {-1: 0.3}, "A2": {-1: 0.3}},
                                              300, 1e18)
    np.testing.assert_allclose(halves.intensities, whole.intensities, rtol=1e-9, atol=1e-9)
    assert halves.metadata["electrons_captured_cm-3"] == pytest.approx(0.3e17)


# ---------------------------------------------------------------------------
# The kinetics with several species
# ---------------------------------------------------------------------------

DELAYS = np.concatenate(([0.0], np.logspace(-12, -6, 13)))


def test_kinetics_of_a_defect_split_in_two_halves_are_the_same():
    whole = kinetics.pump_probe_kinetics(1e18, DELAYS, defect_concentration=1e17, dark=0,
                                         electron_capture={0: 1e-8}, hole_capture={-1: 1e-7}, radiative=1e-10)
    halves = kinetics.pump_probe_kinetics(1e18, DELAYS, species=[_species("A1", 5e16), _species("A2", 5e16)],
                                          radiative=1e-10)
    np.testing.assert_allclose(halves.pairs_cm3, whole.pairs_cm3, rtol=1e-5, atol=1e-6 * 1e18)
    np.testing.assert_allclose(halves.species["A1"].populations[-1], whole.populations[-1], atol=1e-6)
    with pytest.raises(ValueError, match="several defect species"):
        halves.populations


def test_kinetics_with_several_species_conserve_charge_and_return_to_dark(background):
    species = [_species("A", 1e17, emission=True), _species("B", 3e16, emission=True)]
    delays = np.concatenate(([0.0], np.logspace(-12, -1, 12)))
    result = kinetics.pump_probe_kinetics(1e18, delays, species=species, background=background, radiative=1e-10)
    assert result.metadata["charge_residual"] < 1e-7 and result.metadata["fraction_residual"] < 1e-12
    for sp in species:
        for q, f in sp.dark.items():
            assert result.species[sp.name].populations[q][-1] == pytest.approx(f, rel=1e-5, abs=1e-12)


def test_where_trapping_is_fast_the_kinetics_settle_to_the_shared_steady_state():
    """Trapping here takes ~10 ps and the pairs live ~1 ns: the snapshot
    holds to about their ratio."""
    species = [srh.DefectSpecies("A", 1e16, 0, {0: 1e-7}, {-1: 1e-6}),
               srh.DefectSpecies("B", 5e15, 0, {0: 2e-7}, {-1: 5e-7})]
    delays = np.logspace(-11, -9, 3)
    result = kinetics.pump_probe_kinetics(1e18, delays, species=species)
    for i in range(delays.size):
        steady = srh.shared_steady_state_trapping(species, result.pairs_cm3[i])
        for name in ("A", "B"):
            assert result.species[name].populations[-1][i] == pytest.approx(
                steady.species[name].populations[-1], rel=1e-2)


def test_the_map_with_several_species_is_the_shared_tas_at_each_delay(host):
    species = [_species("A", 1e17), _species("B", 3e16, dark=0)]
    delays = np.array([0.0, 1e-10, 1e-8])
    result = kinetics.pump_probe_kinetics(1e18, delays, species=species)
    tas_map = tas.transient_absorption_kinetics(host, result, 300, {"A": SIGMA_A, "B": SIGMA_B})
    row = tas.defects_transient_absorption(host, result.defect_species(), {"A": SIGMA_A, "B": SIGMA_B},
                                           result.snapshot(1), 300, result.pairs_cm3[1])
    np.testing.assert_array_equal(tas_map.delta_alpha_cm1[1], row.intensities)
    assert set(tas_map.metadata["kinetics"]["defects"]) == {"A", "B"}
    with pytest.raises(ValueError, match="none for B"):
        tas.transient_absorption_kinetics(host, result, 300, {"A": SIGMA_A})


# ---------------------------------------------------------------------------
# --defects FILE
# ---------------------------------------------------------------------------


def _cross_section_files(tmp_path):
    names = {}
    for label, sigma in (("A", SIGMA_A), ("B", SIGMA_B)):
        names[label] = {}
        for charge, spectrum in sigma.items():
            path = tmp_path / f"sigma_{label}_{charge}.json"
            cli._write_spectrum_json(spectrum, path)
            names[label][charge] = path.name
    return names


def test_spec_tas_defect_and_kinetics_from_a_defects_file(tmp_path):
    files = _cross_section_files(tmp_path)
    defects = {
        "dark_fermi_level": 0.3,
        "defects": {
            "A": {"concentration": "1e17", "transition_levels": {0: 0.33}, "cross_sections": files["A"],
                  "electron_capture": {0: 1e-8}, "hole_capture": {-1: 1e-7}},
            "B": {"concentration": 3e16, "transition_levels": {1: 0.15, 0: 0.45}, "cross_sections": files["B"],
                  "electron_capture": {1: 2e-8, 0: 5e-9}, "hole_capture": {0: 1e-7, -1: 4e-8}},
        },
    }
    path = tmp_path / "defects.json"
    path.write_text(json.dumps(defects))
    host_flags = ["--host", str(HOST)]
    output = tmp_path / "two.json"
    assert cli.main(["tas", "defect", *host_flags, "--defects", str(path), "--carrier-density", "1e18",
                     "--output", str(output)]) == 0
    md = json.loads(output.read_text())["metadata"]
    assert set(md["defects"]) == {"A", "B"} and md["srh"]["thermal_emission"] is True
    figure = tmp_path / "two.png"
    assert cli.main(["tas", "plot", "--input", str(output), "--output", str(figure)]) == 0

    output = tmp_path / "map.json"
    assert cli.main(["tas", "kinetics", *host_flags, "--defects", str(path), "--carrier-density", "1e18",
                     "--delays", "1e-12", "1e-8", "--n-delays", "3", "--output", str(output)]) == 0
    assert set(json.loads(output.read_text())["metadata"]["kinetics"]["defects"]) == {"A", "B"}

    # Refused: single-defect flags with the file, and files that do not describe a shared state.
    refused = tmp_path / "refused.json"
    run = ["tas", "defect", *host_flags, "--carrier-density", "1e18", "--output", str(refused)]
    assert cli.main([*run, "--defects", str(path), "--dark-charge", "0"]) == 2
    for change in (
        {"extra": 1},
        {"defects": {"A": {**defects["defects"]["A"], "colour": "red"}}},
        {"defects": {"A": defects["defects"]["A"],
                     "B": {**defects["defects"]["B"], "electron_capture": {}, "hole_capture": {},
                           "light_populations": {0: 1.0}}}},
        {"defects": {"A": {key: value for key, value in defects["defects"]["A"].items() if key != "concentration"}}},
    ):
        path.write_text(json.dumps({**defects, **change}))
        assert cli.main([*run, "--defects", str(path)]) == 2, change


def test_a_defects_file_can_take_every_dark_state_from_doped(tmp_path):
    """v_Cd and Te_Cd from doped's CdTe example, quenched from 873 K: one
    Fermi level, and each defect's fractions and concentration. The
    fixture host is PBE, so only a loosened gap tolerance lets it run:
    this checks the plumbing, not the physics."""
    pytest.importorskip("doped")
    files = _cross_section_files(tmp_path)
    defects = {
        "doped": {"thermodynamics": str(THERMO), "chempot_limit": "CdTe-Te", "annealing_temperature": 873,
                  "gap_tolerance": 0.9},
        "defects": {
            "v_Cd": {"cross_sections": {0: files["A"][0], -1: files["A"][-1], -2: files["B"][-1]},
                     "electron_capture": {0: 1e-8, -1: 1e-9}, "hole_capture": {-1: 1e-7, -2: 1e-6}},
            "Te_Cd": {"cross_sections": {2: files["B"][1], 1: files["B"][0], 0: files["A"][0]},
                      "electron_capture": {2: 1e-8, 1: 1e-8}, "hole_capture": {1: 1e-7, 0: 1e-7}},
        },
    }
    path = tmp_path / "doped_defects.json"
    path.write_text(json.dumps(defects))
    output = tmp_path / "doped_two.json"
    assert cli.main(["tas", "defect", "--host", str(HOST), "--defects", str(path), "--carrier-density", "1e17",
                     "--output", str(output)]) == 0
    md = json.loads(output.read_text())["metadata"]
    states = md["doped_dark_states"]
    assert states["v_Cd"]["fermi_level_eV"] == pytest.approx(states["Te_Cd"]["fermi_level_eV"])
    assert md["dark_fermi_level_eV"] == pytest.approx(states["v_Cd"]["fermi_level_eV"])
    assert md["defects"]["v_Cd"]["defect_concentration_cm-3"] == pytest.approx(states["v_Cd"]["defect_concentration_cm-3"])
