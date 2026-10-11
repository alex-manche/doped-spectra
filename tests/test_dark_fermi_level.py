"""Thermal emission with a dark Fermi level: the host's background
carriers (tas.band_occupations, tas.dark_carrier_densities), the SRH
steady state with emission (srh.py's module docstring, part 3), and defect
TAS on top of both (tas.py's module docstring, part 6).

The SRH checks are against the textbook formulas with emission: the
two-state occupancy (C_n n + C_p p_1) / (C_n (n + n_1) + C_p (p + p_1)),
and the rate N C_n C_p (n p - n_1 p_1) / (C_n (n + n_1) + C_p (p + p_1)).
The emission densities are checked against the textbook n_1 and p_1 on
the host's own states, and detailed balance against the dark state
itself: with no pump, nothing changes and nothing recombines.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import physical_constants

from doped_spectra import cli, srh, tas
from doped_spectra.core import Spectrum

HOST = Path(__file__).parent / "data" / "CdTe_prim_LOPTICS" / "lvel_isym0"
KT_300 = physical_constants["Boltzmann constant in eV/K"][0] * 300


@pytest.fixture(scope="module")
def host():
    return tas.parse_tas_calculation(HOST)


# ---------------------------------------------------------------------------
# The host's dark state
# ---------------------------------------------------------------------------


def test_the_dark_state_holds_the_hosts_own_background(host):
    n0, p0 = tas.dark_carrier_densities(host, 300, 0.5)
    occ = tas.band_occupations(host, 300, 1e17, hole_density=2e17, dark_fermi_level=0.5)
    assert (occ.dark_electron_density_cm3, occ.dark_hole_density_cm3) == (n0, p0)
    assert (occ.carrier_density_cm3, occ.hole_density_cm3) == (1e17, 2e17)  # the excess, as asked
    assert occ.realised_electron_density_cm3 == pytest.approx(n0 + 1e17, rel=1e-9)
    assert occ.realised_hole_density_cm3 == pytest.approx(p0 + 2e17, rel=1e-9)
    # Fermi-Dirac at the dark level, written out independently.
    fermi_dirac = np.exp(-np.logaddexp(0.0, (host.eigenvalues_eV - occ.vbm_eV - 0.5) / KT_300))
    np.testing.assert_allclose(occ.dark, fermi_dirac, rtol=1e-12, atol=1e-300)  # but for subnormals


def test_the_background_obeys_mass_action_across_the_gap(host):
    """n_0 p_0 is the same wherever the Fermi level sits, away from the band
    edges, and n_0 rises by exp(dE / kT) as the level does."""
    (n_low, p_low), (n_mid, p_mid), (n_high, p_high) = (
        tas.dark_carrier_densities(host, 300, level) for level in (0.2, 0.335, 0.45))
    assert n_mid * p_mid == pytest.approx(n_low * p_low, rel=2e-3)
    assert n_high * p_high == pytest.approx(n_low * p_low, rel=2e-3)
    assert n_high / n_low == pytest.approx(np.exp(0.25 / KT_300), rel=5e-3)


def test_with_no_excess_nothing_changes(host):
    spectrum = tas.transient_absorption(host, 300, 0.0, hole_density=0.0, dark_fermi_level=0.6)
    assert np.max(np.abs(spectrum.intensities)) < 1e-6  # cm^-1, against ~1e4 for a pumped host
    md = spectrum.metadata
    assert md["realised_electron_density_cm-3"] == pytest.approx(md["dark_electron_density_cm-3"], rel=1e-9)
    assert md["realised_hole_density_cm-3"] == pytest.approx(md["dark_hole_density_cm-3"], rel=1e-9)


def test_a_background_far_below_the_pump_barely_matters(host):
    plain = tas.transient_absorption(host, 300, 1e18)
    background = tas.transient_absorption(host, 300, 1e18, dark_fermi_level=0.335)  # n_0, p_0 ~ 1e15
    scale = np.max(np.abs(plain.intensities))
    assert np.max(np.abs(background.intensities - plain.intensities)) < 1e-4 * scale


def test_taking_background_electrons_unbleaches_the_edge(host):
    """An excess may be negative, down to -n_0: defects taking carriers the
    dark host already had. In an n-type host that gives back absorption the
    dark electrons were blocking, just above the gap."""
    n0, _ = tas.dark_carrier_densities(host, 300, 0.6)
    half = tas.transient_absorption(host, 300, -0.5 * n0, hole_density=0.0, dark_fermi_level=0.6)
    assert half.metadata["realised_electron_density_cm-3"] == pytest.approx(0.5 * n0, rel=1e-9)
    edge = (half.positions > 0.7) & (half.positions < 1.0)
    assert np.all(half.intensities[edge] > 0)
    empty = tas.transient_absorption(host, 300, -n0, hole_density=0.0, dark_fermi_level=0.6)
    assert empty.metadata["electron_quasi_fermi_eV"] is None  # every background electron taken
    with pytest.raises(ValueError, match="more carriers than the dark state holds"):
        tas.band_occupations(host, 300, -1.01 * n0, hole_density=0.0, dark_fermi_level=0.6)


def test_a_dark_fermi_level_the_model_cannot_use_is_refused(host):
    for level in (-0.1, 0.0, 0.7):  # the PBE gap is 0.67 eV
        with pytest.raises(ValueError, match="not inside the gap"):
            tas.band_occupations(host, 300, 1e18, dark_fermi_level=level)
    with pytest.raises(ValueError, match="quasi_fermi_levels='eigenvalues'"):
        tas.band_occupations(host, 300, 1e18, dark_fermi_level=0.3, quasi_fermi_levels="dos")
    with pytest.raises(ValueError, match="non-negative"):
        tas.band_occupations(host, 300, -1e17)  # no background to take from


def test_a_degenerate_dark_host_is_warned_about(host):
    with pytest.warns(UserWarning, match="conduction band is degenerate"):
        tas.dark_carrier_densities(host, 300, 0.65)
    with pytest.warns(UserWarning, match="valence band is degenerate"):
        tas.dark_carrier_densities(host, 300, 0.02)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tas.dark_carrier_densities(host, 300, 0.335)


# ---------------------------------------------------------------------------
# The dark defect, and the carriers it takes
# ---------------------------------------------------------------------------


def test_the_equilibrium_populations_follow_the_fermi_level():
    f = srh.equilibrium_populations({1: 0.15, 0: 0.45}, 0.3, 300)
    assert f[0] / f[1] == pytest.approx(np.exp((0.3 - 0.15) / KT_300), rel=1e-12)
    assert f[-1] / f[0] == pytest.approx(np.exp((0.3 - 0.45) / KT_300), rel=1e-12)
    assert sum(f.values()) == pytest.approx(1.0)
    assert srh.equilibrium_populations({0: 0.33}, 0.33, 300) == {0: pytest.approx(0.5), -1: pytest.approx(0.5)}
    with pytest.raises(ValueError, match="one chain"):
        srh.equilibrium_populations({1: 0.1, -1: 0.5}, 0.3, 300)


@pytest.mark.parametrize("dark,light,expected", [
    ({0: 1.0}, {1: 0.3, 0: 0.5, -1: 0.2}, (0.2, 0.3)),  # one dark state: k below took k electrons
    ({0: 1.0}, {1: 0.1, -1: 0.4, -2: 0.5}, (1.4, 0.1)),
    ({0: 0.5, -1: 0.5}, {0: 0.2, -1: 0.8}, (0.3, 0.0)),  # a distribution, shifted down
    ({1: 0.2, 0: 0.6, -1: 0.2}, {1: 0.4, 0: 0.2, -1: 0.4}, (0.2, 0.2)),  # spread both ways
])
def test_captured_carriers_counts_the_net_move_across_each_link(dark, light, expected):
    electrons, holes = srh.captured_carriers(dark, light)
    assert (electrons, holes) == pytest.approx(expected)
    charge = sum(q * f for q, f in light.items()) - sum(q * f for q, f in dark.items())
    assert holes - electrons == pytest.approx(charge)


def test_one_dark_state_gives_its_own_rule_to_the_last_bit():
    """Counted from the side of each link holding less, which rounds least:
    30% moved up is 0.3 holes, not 1 - 0.7."""
    assert srh.captured_carriers({0: 1.0}, {0: 0.7, 1: 0.3}) == (0.0, 0.3)


# ---------------------------------------------------------------------------
# Emission rates, by detailed balance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("level,fermi_level", [(0.33, 0.2), (0.33, 0.45), (0.25, 0.4)])
def test_detailed_balance_gives_the_textbook_n1_p1_in_a_non_degenerate_host(host, level, fermi_level):
    background = tas.dark_carrier_densities(host, 300, fermi_level)
    dark = srh.equilibrium_populations({0: level}, fermi_level, 300)
    (n1, p1), = srh.detailed_balance_densities(dark, background).values()
    (n1_host, p1_host), = tas.thermal_emission_densities(host, 300, {0: level}).values()
    assert n1 == pytest.approx(n1_host, rel=2e-3) and p1 == pytest.approx(p1_host, rel=2e-3)
    assert n1 * p1 == pytest.approx(background[0] * background[1], rel=1e-12)


def test_near_a_band_edge_detailed_balance_keeps_the_boltzmann_n1(host):
    """20 meV under the CBM, the Fermi-Dirac density with the Fermi level at
    the level falls well short of the Boltzmann sum the textbook n_1 is.
    Detailed balance with a non-degenerate dark state gives the latter."""
    valence, vbm, _ = tas._band_edges(host)
    energies = host.eigenvalues_eV
    conduction = np.broadcast_to(~valence[:, None, :], energies.shape)
    weights = np.broadcast_to(host.kweights[None, :, None], energies.shape)
    prefactor = host.spin_factor / (host.volume_A3 * 1e-24)
    boltzmann = prefactor * np.sum(weights[conduction] * np.exp((vbm + 0.65 - energies[conduction]) / KT_300))

    dark = srh.equilibrium_populations({0: 0.65}, 0.3, 300)
    (n1, _), = srh.detailed_balance_densities(dark, tas.dark_carrier_densities(host, 300, 0.3)).values()
    (n1_fermi_dirac, _), = tas.thermal_emission_densities(host, 300, {0: 0.65}).values()
    assert n1 == pytest.approx(boltzmann, rel=1e-3)
    assert n1_fermi_dirac < 0.8 * boltzmann


# ---------------------------------------------------------------------------
# The steady state with emission
# ---------------------------------------------------------------------------

LEVELS = {1: 0.15, 0: 0.45}
ELECTRON, HOLE = {1: 2e-8, 0: 5e-9}, {0: 1e-7, -1: 4e-8}


def _two_states(host, fermi_level, level=0.33):
    return srh.equilibrium_populations({0: level}, fermi_level, 300), tas.dark_carrier_densities(host, 300, fermi_level)


@pytest.mark.parametrize("fermi_level", [0.1, 0.3, 0.55])
def test_with_no_pump_the_dark_state_is_the_steady_state(host, fermi_level):
    background = tas.dark_carrier_densities(host, 300, fermi_level)
    dark = srh.equilibrium_populations(LEVELS, fermi_level, 300)
    state = srh.steady_state_trapping(3e16, dark, 0.0, ELECTRON, HOLE, background=background)
    for q, f in dark.items():
        assert state.populations[q] == pytest.approx(f, rel=1e-9, abs=1e-15)
    assert state.free_electron_density_cm3 == pytest.approx(background[0], rel=1e-9)
    assert state.free_hole_density_cm3 == pytest.approx(background[1], rel=1e-9)
    capture_rate = 3e16 * max(ELECTRON.values()) * max(background)  # for scale
    assert abs(state.recombination_rate_cm3_s) < 1e-12 * capture_rate
    assert state.pair_lifetime_s is None
    assert state.dark_distribution() == dark


@pytest.mark.parametrize("fermi_level,n_x,pairs", [
    (0.5, 1e16, 1e18), (0.5, 1e18, 1e17), (0.2, 1e17, 1e16), (0.3, 1e16, 1e17),
])
def test_two_states_with_emission_are_the_textbook_srh(host, fermi_level, n_x, pairs):
    cn, cp = 1e-8, 1e-7
    dark, background = _two_states(host, fermi_level)
    state = srh.steady_state_trapping(n_x, dark, pairs, {0: cn}, {-1: cp}, background=background)
    (n1, p1), = srh.detailed_balance_densities(dark, background).values()
    n, p = state.free_electron_density_cm3, state.free_hole_density_cm3
    denominator = cn * (n + n1) + cp * (p + p1)
    assert state.populations[-1] == pytest.approx((cn * n + cp * p1) / denominator, rel=1e-9)
    assert state.recombination_rate_cm3_s == pytest.approx(
        n_x * cn * cp * (n * p - n1 * p1) / denominator, rel=1e-9)
    assert state.emission and state.dark_charge is None


@pytest.mark.parametrize("fermi_level,pairs", [(0.1, 1e16), (0.3, 1e18), (0.55, 1e17)])
def test_the_steady_state_with_emission_is_a_fixed_point_that_conserves_charge(host, fermi_level, pairs):
    n_x = 3e16
    background = tas.dark_carrier_densities(host, 300, fermi_level)
    dark = srh.equilibrium_populations(LEVELS, fermi_level, 300)
    state = srh.steady_state_trapping(n_x, dark, pairs, ELECTRON, HOLE, background=background)
    n, p = state.free_electron_density_cm3, state.free_hole_density_cm3
    again = srh.chain_populations(ELECTRON, HOLE, n, p,
                                  thermal_densities=srh.detailed_balance_densities(dark, background))
    for q, f in again.items():
        assert state.populations[q] == pytest.approx(f, rel=1e-9, abs=1e-15)
    n0, p0 = background
    assert n == pytest.approx(n0 + pairs - state.electrons_captured_cm3, rel=1e-9)
    assert p == pytest.approx(p0 + pairs - state.holes_captured_cm3, rel=1e-9)
    charge = n_x * (sum(q * f for q, f in state.populations.items()) - sum(q * f for q, f in dark.items()))
    assert (n - n0) - (p - p0) == pytest.approx(charge, rel=1e-9, abs=1e-9 * pairs)


def test_a_deep_level_with_little_background_is_the_capture_only_limit(host):
    """At 100 K a level 0.22 eV under the CBM barely emits, and a mid-gap
    Fermi level leaves ~1e4 carriers per cm^3. Next to 1e17 pairs both
    vanish, and emission's steady state is capture-only's."""
    background = tas.dark_carrier_densities(host, 100, 0.335)
    dark = srh.equilibrium_populations({0: 0.45}, 0.335, 100)
    assert dark[0] > 1 - 1e-5
    emission = srh.steady_state_trapping(1e16, dark, 1e17, {0: 1e-8}, {-1: 1e-7}, background=background)
    capture = srh.steady_state_trapping(1e16, 0, 1e17, {0: 1e-8}, {-1: 1e-7})
    assert emission.populations[-1] == pytest.approx(capture.populations[-1], rel=1e-5)
    assert emission.free_electron_density_cm3 == pytest.approx(capture.free_electron_density_cm3, rel=1e-5)
    assert emission.recombination_rate_cm3_s == pytest.approx(capture.recombination_rate_cm3_s, rel=1e-5)


def test_a_shallow_level_empties_itself_by_emission(host):
    """50 meV under the CBM, an electron the level captures is soon
    re-emitted: far fewer defects hold one than capture alone would say."""
    dark, background = _two_states(host, 0.335, level=0.62)
    emission = srh.steady_state_trapping(1e16, dark, 1e17, {0: 1e-8}, {-1: 1e-7}, background=background)
    with pytest.warns(UserWarning, match="too shallow"):
        capture = srh.steady_state_trapping(1e16, 0, 1e17, {0: 1e-8}, {-1: 1e-7},
                                            thermal_densities=tas.thermal_emission_densities(host, 300, {0: 0.62}))
    assert emission.populations[-1] < 0.05 * capture.populations[-1]


def test_what_emission_cannot_use_is_refused(host):
    dark, background = _two_states(host, 0.3)

    def call(d=dark, **kw):
        return srh.steady_state_trapping(1e16, d, 1e17, {0: 1e-8}, {-1: 1e-7}, **kw)

    with pytest.raises(ValueError, match="as a distribution"):
        call(0, background=background)
    with pytest.raises(ValueError, match="leave thermal_densities out"):
        call(background=background, thermal_densities=tas.thermal_emission_densities(host, 300, {0: 0.33}))
    with pytest.raises(ValueError, match="summing to 1"):
        call({0: 0.5, -1: 0.4}, background=background)
    with pytest.raises(ValueError, match="the chain does not"):
        call({1: 0.1, 0: 0.5, -1: 0.4}, background=background)
    with pytest.raises(ValueError, match="no population in charge state"):
        call({0: 1.0, -1: 0.0}, background=background)
    with pytest.raises(ValueError, match="non-negative"):
        call(background=(-1.0, 1e10))
    with pytest.raises(ValueError, match="only exists with thermal emission"):
        call()  # a distribution, but no background


# ---------------------------------------------------------------------------
# Defect TAS on a host with a dark Fermi level
# ---------------------------------------------------------------------------


def _sigma(center, amplitude):
    grid = np.linspace(0.0, 10.0, 2001)
    return Spectrum(grid, amplitude * np.exp(-(((grid - center) / 0.15) ** 2)), kind="optical", units="eV",
                    is_stick=False, metadata={"quantity": "absorption_cross_section", "intensity_units": "cm^2",
                                              "supercell_defect_concentration_cm-3": 4.6e20})


SIGMA = {0: _sigma(0.40, 1e-15), -1: _sigma(0.55, 5e-16)}


def test_defect_tas_against_a_dark_distribution(host):
    dark, _ = _two_states(host, 0.3)  # about 3/4 in 0 and 1/4 in -1
    n_x, pairs = 1e17, 1e18
    spectrum = tas.defect_transient_absorption(host, SIGMA, n_x, dark, {0: 0.5, -1: 0.5}, 300, pairs,
                                               dark_fermi_level=0.3)
    md = spectrum.metadata
    moved = 0.5 - dark[-1]  # the fraction that took an electron
    assert md["electrons_captured_cm-3"] == pytest.approx(n_x * moved) and md["holes_captured_cm-3"] == 0.0
    assert md["dark_charge"] is None
    assert md["dark_populations"] == {"0": pytest.approx(dark[0]), "-1": pytest.approx(dark[-1])}
    n0, p0 = md["dark_electron_density_cm-3"], md["dark_hole_density_cm-3"]
    assert (n0, p0) == tas.dark_carrier_densities(host, 300, 0.3)
    assert md["free_electron_density_cm-3"] == pytest.approx(n0 + pairs - n_x * moved)
    assert md["free_hole_density_cm-3"] == pytest.approx(p0 + pairs)

    # The host term is the host's own TAS at the excess, over the same background.
    host_term = tas.transient_absorption(host, 300, pairs - md["electrons_captured_cm-3"], hole_density=pairs,
                                         dark_fermi_level=0.3)
    np.testing.assert_array_equal(md["host_delta_alpha_cm-1"], host_term.intensities)
    # The defect term: the dark distribution's absorption moved to the light one's.
    e, grid = spectrum.positions, SIGMA[0].positions
    np.testing.assert_allclose(md["defect_components_cm-1"]["q = -1"],
                               n_x * moved * np.interp(e, grid, SIGMA[-1].intensities))
    np.testing.assert_allclose(md["defect_components_cm-1"]["q = 0"],
                               -n_x * moved * np.interp(e, grid, SIGMA[0].intensities))
    np.testing.assert_allclose(spectrum.intensities, md["host_delta_alpha_cm-1"] + md["defect_delta_alpha_cm-1"])


def test_nothing_named_against_a_dark_distribution_changes_nothing(host):
    dark, _ = _two_states(host, 0.3)
    spectrum = tas.defect_transient_absorption(host, SIGMA, 1e17, dark, {}, 300, 1e18, dark_fermi_level=0.3)
    plain = tas.transient_absorption(host, 300, 1e18, dark_fermi_level=0.3)
    np.testing.assert_array_equal(spectrum.intensities, plain.intensities)
    assert spectrum.metadata["defect_components_cm-1"] == {}


def test_defects_may_take_carriers_the_dark_host_already_had(host):
    """More electrons captured than the pump made, but fewer than it and the
    n-type background together: refused on an undoped host, allowed here,
    where the host term's excess is then negative."""
    dark = srh.equilibrium_populations({0: 0.6}, 0.55, 300)
    n0, _ = tas.dark_carrier_densities(host, 300, 0.55)
    n_x, pairs = 3e18, 1e18
    captured = n_x * (1.0 - dark[-1])
    assert pairs < captured < n0 + pairs
    md = tas.defect_transient_absorption(host, SIGMA, n_x, dark, {-1: 1.0}, 300, pairs,
                                         dark_fermi_level=0.55).metadata
    assert md["carrier_density_cm-3"] == pytest.approx(pairs - captured)  # the host's excess, negative
    assert md["free_electron_density_cm-3"] == pytest.approx(n0 + pairs - captured)
    with pytest.raises(ValueError, match="only capture carriers that exist"):
        tas.defect_transient_absorption(host, SIGMA, n_x, 0, {-1: 1.0}, 300, pairs)


def test_defect_tas_takes_the_emission_steady_state(host):
    dark, background = _two_states(host, 0.3)
    state = srh.steady_state_trapping(1e17, dark, 1e18, {0: 1e-8}, {-1: 1e-7}, background=background)
    md = tas.defect_transient_absorption(host, SIGMA, 1e17, dark, state, 300, 1e18,
                                         dark_fermi_level=0.3).metadata
    assert md["free_electron_density_cm-3"] == pytest.approx(state.free_electron_density_cm3, rel=1e-12)
    assert md["free_hole_density_cm-3"] == pytest.approx(state.free_hole_density_cm3, rel=1e-12)
    assert md["srh"]["thermal_emission"] is True
    assert md["srh"]["thermal_densities_from"] == "detailed_balance"

    def call(dark_state, populations, **kw):
        return tas.defect_transient_absorption(host, SIGMA, 1e17, dark_state, populations, 300, 1e18, **kw)

    with pytest.raises(ValueError, match="needs dark_fermi_level"):
        call(dark, state)
    with pytest.raises(ValueError, match="solved for"):
        call(srh.equilibrium_populations({0: 0.33}, 0.31, 300), state, dark_fermi_level=0.31)
    with pytest.raises(ValueError, match="not the host's at dark_fermi_level"):
        call(dark, state, dark_fermi_level=0.31)
    capture_only = srh.steady_state_trapping(1e17, 0, 1e18, {0: 1e-8}, {-1: 1e-7})
    with pytest.raises(ValueError, match="solved capture-only"):
        call(0, capture_only, dark_fermi_level=0.3)
    # A dark state so concentrated it passes for one charge state still
    # came with background carriers.
    concentrated = srh.equilibrium_populations({0: 0.45}, 0.2, 100)
    assert concentrated[-1] < 1e-9
    cold = srh.steady_state_trapping(1e17, concentrated, 1e18, {0: 1e-8}, {-1: 1e-7},
                                     background=tas.dark_carrier_densities(host, 100, 0.2))
    with pytest.raises(ValueError, match="pass the same dark_fermi_level"):
        call(0, cold)


# ---------------------------------------------------------------------------
# The CLI
# ---------------------------------------------------------------------------


def test_spec_tas_parse_with_a_dark_fermi_level(tmp_path, capsys):
    output = tmp_path / "tas.json"
    assert cli.main(["tas", "parse", "--dir", str(HOST), "--carrier-density", "1e18",
                     "--dark-fermi-level", "0.5", "--output", str(output), "--verbose"]) == 0
    md = json.loads(output.read_text())["metadata"]
    assert md["dark_fermi_level_eV"] == 0.5
    assert md["realised_electron_density_cm-3"] == pytest.approx(md["dark_electron_density_cm-3"] + 1e18, rel=1e-9)
    assert "background n_0" in capsys.readouterr().out


def test_spec_tas_defect_with_thermal_emission(tmp_path):
    flags = []
    for charge in (0, -1):
        path = tmp_path / f"sigma_{charge}.json"
        cli._write_spectrum_json(SIGMA[charge], path)
        flags += ["--cross-section", str(charge), str(path)]
    common = ["tas", "defect", "--host", str(HOST), *flags,
              "--defect-concentration", "1e17", "--carrier-density", "1e18"]
    dark = ["--dark-fermi-level", "0.3", "--transition-level", "0", "0.33"]
    capture = ["--electron-capture", "0", "1e-8", "--hole-capture", "-1", "1e-7"]
    output = tmp_path / "emission.json"
    assert cli.main([*common, *dark, *capture, "--output", str(output)]) == 0
    md = json.loads(output.read_text())["metadata"]
    assert md["srh"]["thermal_emission"] is True and md["dark_charge"] is None
    assert sum(md["dark_populations"].values()) == pytest.approx(1.0)
    assert md["dark_fermi_level_eV"] == 0.3

    # Explicit populations work too, as long as they name every state; none
    # at all leaves the defect as it is.
    both = ["--light-population", "0", "0.5", "--light-population", "-1", "0.5"]
    assert cli.main([*common, *dark, *both, "--output", str(output)]) == 0
    assert cli.main([*common, *dark, "--output", str(output)]) == 0
    assert cli.main([*common, *dark, "--light-population", "-1", "0.5"]) == 1  # no remainder rule

    # Refused: no levels to spread the dark state; levels for other links than
    # the coefficients make; and both ways of giving the dark state at once.
    assert cli.main([*common, "--dark-fermi-level", "0.3", *capture]) == 2
    assert cli.main([*common, "--dark-fermi-level", "0.3", "--transition-level", "1", "0.1", *capture]) == 2
    with pytest.raises(SystemExit):
        cli.main([*common, "--dark-charge", "0", *dark])
