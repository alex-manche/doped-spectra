"""Tests for doped_spectra.srh: the capture-only Shockley-Read-Hall steady
state, and its self-consistency with charge balance.

The checks are against the textbook deep-level SRH formulas: the
two-state occupancy C_n n / (C_n n + C_p p), and the rate
N C_n C_p n p / (C_n n + C_p p). They are not checked against srh.py's
own chain construction. The emission densities are checked against
n_1 p_1 = n_i^2, which holds wherever the level sits.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from doped_spectra import cli, srh, tas
from doped_spectra.core import Spectrum

HOST = Path(__file__).parent / "data" / "CdTe_prim_LOPTICS" / "lvel_isym0"


@pytest.fixture(scope="module")
def host():
    return tas.parse_tas_calculation(HOST)


# ---------------------------------------------------------------------------
# The stationary populations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n,p", [(1e17, 1e17), (1e18, 1e15), (1e14, 3e17)])
def test_two_states_give_the_textbook_occupancy(n, p):
    f = srh.chain_populations({0: 1e-8}, {-1: 3e-7}, n, p)
    expected = 1e-8 * n / (1e-8 * n + 3e-7 * p)
    assert f[-1] == pytest.approx(expected, rel=1e-12)
    assert f[0] == pytest.approx(1.0 - expected, rel=1e-12)


def test_a_longer_chain_follows_one_ratio_per_link():
    electron, hole = {1: 2e-8, 0: 5e-9}, {0: 1e-7, -1: 4e-8}
    n, p = 3e17, 1e17
    f = srh.chain_populations(electron, hole, n, p)
    assert f[0] / f[1] == pytest.approx(electron[1] * n / (hole[0] * p))
    assert f[-1] / f[0] == pytest.approx(electron[0] * n / (hole[-1] * p))
    assert sum(f.values()) == pytest.approx(1.0)


def test_extreme_ratios_neither_overflow_nor_divide_nothing_by_nothing():
    f = srh.chain_populations({0: 1e-6}, {-1: 1e-16}, 1e19, 1e5)
    assert f[-1] == pytest.approx(1.0) and np.isfinite(f[0])


# ---------------------------------------------------------------------------
# Self-consistency with the carriers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_x,pairs,electron,hole,dark", [
    (1e16, 1e18, {0: 1e-8}, {-1: 1e-7}, 0),
    (5e17, 1e18, {0: 1e-8}, {-1: 1e-7}, 0),
    (3e17, 1e17, {1: 1e-7, 0: 2e-8}, {0: 1e-8, -1: 5e-8}, 0),
    (2e17, 1e18, {1: 1e-7, 0: 2e-8}, {0: 1e-8, -1: 5e-8}, 1),
])
def test_the_steady_state_is_a_fixed_point_that_conserves_charge(n_x, pairs, electron, hole, dark):
    state = srh.steady_state_trapping(n_x, dark, pairs, electron, hole)
    n, p = state.free_electron_density_cm3, state.free_hole_density_cm3
    again = srh.chain_populations(electron, hole, n, p)
    for q, f in again.items():
        assert state.populations[q] == pytest.approx(f, rel=1e-9, abs=1e-15)
    net = n_x * sum((q - dark) * f for q, f in state.populations.items())
    assert n - p == pytest.approx(net, rel=1e-9, abs=1e-6 * pairs)
    assert n == pytest.approx(pairs - state.electrons_captured_cm3)
    assert p == pytest.approx(pairs - state.holes_captured_cm3)
    assert 0 < n <= pairs and 0 < p <= pairs


def test_the_recombination_rate_is_the_textbook_one():
    n_x, cn, cp, pairs = 1e16, 1e-8, 1e-7, 1e18
    state = srh.steady_state_trapping(n_x, 0, pairs, {0: cn}, {-1: cp})
    n, p = state.free_electron_density_cm3, state.free_hole_density_cm3
    expected = n_x * cn * cp * n * p / (cn * n + cp * p)
    assert state.recombination_rate_cm3_s == pytest.approx(expected, rel=1e-9)
    assert state.pair_lifetime_s == pytest.approx(pairs / expected, rel=1e-9)


def test_a_trap_that_barely_releases_fills_or_starves_the_band():
    """Hole capture almost switched off. With fewer defects than pairs,
    every defect ends up holding an electron. With more, the electrons run
    out first, and each defect holds P / N_X of one."""
    fill = srh.steady_state_trapping(1e16, 0, 1e18, {0: 1e-6}, {-1: 1e-16})
    assert fill.populations[-1] > 0.999
    assert fill.free_electron_density_cm3 == pytest.approx(1e18 - 1e16, rel=1e-3)
    starve = srh.steady_state_trapping(1e19, 0, 1e18, {0: 1e-6}, {-1: 1e-16})
    assert starve.populations[-1] == pytest.approx(0.1, rel=1e-3)
    assert starve.free_electron_density_cm3 < 1e-3 * 1e18


def test_no_pairs_leave_the_defect_in_its_dark_state():
    state = srh.steady_state_trapping(1e16, 0, 0.0, {0: 1e-8}, {-1: 1e-7})
    assert state.populations == {0: 1.0, -1: 0.0}
    assert state.recombination_rate_cm3_s == 0.0 and state.pair_lifetime_s is None


@pytest.mark.parametrize("electron,hole,dark,match", [
    ({0: 1e-8}, {}, 0, "needs both"),
    ({0: 0.0}, {-1: 1e-7}, 0, "positive"),
    ({1: 1e-8, -1: 1e-8}, {0: 1e-7, -2: 1e-7}, 0, "no link below"),
    ({0: 1e-8}, {-1: 1e-7}, 3, "not in the chain"),
])
def test_coefficients_that_do_not_make_a_steady_state_are_refused(electron, hole, dark, match):
    with pytest.raises(ValueError, match=match):
        srh.steady_state_trapping(1e16, dark, 1e18, electron, hole)


# ---------------------------------------------------------------------------
# Thermal emission, as a check on the host's own states
# ---------------------------------------------------------------------------


def test_n1_p1_is_the_intrinsic_product_wherever_the_level_sits(host):
    densities = tas.thermal_emission_densities(host, 300, {0: 0.25, 1: 0.45})
    (n1_a, p1_a), (n1_b, p1_b) = densities[0], densities[1]
    assert n1_a * p1_a == pytest.approx(n1_b * p1_b, rel=1e-3)
    assert n1_b > n1_a and p1_b < p1_a  # the higher level sits nearer the conduction band
    with pytest.raises(ValueError, match="not inside the host's gap"):
        tas.thermal_emission_densities(host, 300, {0: 0.9})  # the PBE gap is 0.67 eV


def test_a_level_too_shallow_for_capture_only_is_warned_about(host):
    shallow = tas.thermal_emission_densities(host, 300, {0: 0.66})  # 10 meV under the CBM
    with pytest.warns(UserWarning, match="too shallow"):
        srh.steady_state_trapping(1e16, 0, 1e17, {0: 1e-8}, {-1: 1e-7}, thermal_densities=shallow)
    deep = tas.thermal_emission_densities(host, 300, {0: 0.33})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        srh.steady_state_trapping(1e16, 0, 1e17, {0: 1e-8}, {-1: 1e-7}, thermal_densities=deep)


# ---------------------------------------------------------------------------
# Feeding defect TAS
# ---------------------------------------------------------------------------


def _sigma(center, amplitude):
    grid = np.linspace(0.0, 10.0, 2001)
    return Spectrum(grid, amplitude * np.exp(-(((grid - center) / 0.15) ** 2)), kind="optical", units="eV",
                    is_stick=False, metadata={"quantity": "absorption_cross_section", "intensity_units": "cm^2",
                                              "supercell_defect_concentration_cm-3": 4.6e20})


SIGMA = {0: _sigma(0.40, 1e-15), -1: _sigma(0.55, 5e-16)}


def test_defect_tas_takes_the_steady_state_and_agrees_on_the_free_carriers(host):
    state = srh.steady_state_trapping(1e17, 0, 1e18, {0: 1e-8}, {-1: 1e-7})
    spectrum = tas.defect_transient_absorption(host, SIGMA, 1e17, 0, state, 300, 1e18)
    md = spectrum.metadata
    assert md["free_electron_density_cm-3"] == pytest.approx(state.free_electron_density_cm3, rel=1e-12)
    assert md["free_hole_density_cm-3"] == pytest.approx(state.free_hole_density_cm3, rel=1e-12)
    assert md["srh"]["populations_from"] == "srh_steady_state"
    with pytest.raises(ValueError, match="solved for"):
        tas.defect_transient_absorption(host, SIGMA, 1e17, 0, state, 300, 2e18)


def test_spec_tas_defect_from_capture_coefficients(tmp_path):
    paths = {}
    for charge in (0, -1):
        paths[charge] = tmp_path / f"sigma_{charge}.json"
        cli._write_spectrum_json(SIGMA[charge], paths[charge])
    output = tmp_path / "srh_tas.json"
    common = ["tas", "defect", "--host", str(HOST),
              "--cross-section", "0", str(paths[0]), "--cross-section", "-1", str(paths[-1]),
              "--dark-charge", "0", "--defect-concentration", "1e17", "--carrier-density", "1e18"]
    assert cli.main([*common, "--electron-capture", "0", "1e-8", "--hole-capture", "-1", "1e-7",
                     "--transition-level", "0", "0.33", "--output", str(output)]) == 0
    written = json.loads(output.read_text())["metadata"]
    assert written["srh"]["populations_from"] == "srh_steady_state"
    assert sum(written["light_populations"].values()) == pytest.approx(1.0)
    assert written["srh"]["thermal_densities_cm-3"] is not None
    assert cli.main([*common, "--light-population", "-1", "0.3", "--electron-capture", "0", "1e-8",
                     "--hole-capture", "-1", "1e-7"]) == 2
