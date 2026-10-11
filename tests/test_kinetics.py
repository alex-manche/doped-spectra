"""Carrier kinetics across pump-probe delays: kinetics.pump_probe_kinetics,
and the TAS map built from it (tas.transient_absorption_kinetics, tas.py
part 7).

The time evolution is checked against closed forms, not against itself:

- radiative recombination alone, n = p = P: P_0 / (1 + B P_0 t);
- Auger alone: P_0 / sqrt(1 + 2 (C_n + C_p) P_0^2 t);
- minority carriers at low injection in a doped host: exp(-t / tau),
  with tau = 1 / (C_p N_X f).

It is also checked against srh.py's quasi-steady snapshot where trapping
is fast, against its own dark state at long delays, and for charge
conservation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from doped_spectra import cli, kinetics, plotting, srh, tas
from doped_spectra.core import Spectrum

HOST = Path(__file__).parent / "data" / "CdTe_prim_LOPTICS" / "lvel_isym0"
DELAYS = np.concatenate(([0.0], np.logspace(-13, -5, 33)))


@pytest.fixture(scope="module")
def host():
    return tas.parse_tas_calculation(HOST)


def _sigma(center, amplitude):
    grid = np.linspace(0.0, 10.0, 2001)
    return Spectrum(grid, amplitude * np.exp(-(((grid - center) / 0.15) ** 2)), kind="optical", units="eV",
                    is_stick=False, metadata={"quantity": "absorption_cross_section", "intensity_units": "cm^2",
                                              "supercell_defect_concentration_cm-3": 4.6e20})


SIGMA = {0: _sigma(0.40, 1e-15), -1: _sigma(0.55, 5e-16)}


# ---------------------------------------------------------------------------
# Closed forms
# ---------------------------------------------------------------------------


def test_radiative_recombination_is_the_textbook_second_order_decay():
    b, pairs = 1e-10, 1e18
    result = kinetics.pump_probe_kinetics(pairs, DELAYS, radiative=b)
    np.testing.assert_allclose(result.pairs_cm3, pairs / (1 + b * pairs * DELAYS), rtol=1e-5)
    np.testing.assert_allclose(result.electron_density_cm3, result.hole_density_cm3, rtol=1e-12)
    np.testing.assert_allclose(result.rates_cm3_s["pair_loss"], b * result.pairs_cm3 ** 2, rtol=1e-9)


def test_auger_recombination_is_the_textbook_third_order_decay():
    c, pairs = 1e-30, 1e18
    result = kinetics.pump_probe_kinetics(pairs, DELAYS, auger_electron=c, auger_hole=c)
    np.testing.assert_allclose(result.pairs_cm3, pairs / np.sqrt(1 + 2 * 2 * c * pairs ** 2 * DELAYS), rtol=1e-5)


def test_minority_carriers_decay_with_the_srh_lifetime_at_low_injection():
    """An n-type host whose defects sit in -1: injected holes are captured
    at C_p N_X f(-1) and the electrons they leave behind are refilled at
    once, so the holes decay exponentially."""
    n0, p0, n_x, cp = 1e17, 1e3, 1e15, 1e-7
    dark = {0: 1e-6, -1: 1 - 1e-6}
    result = kinetics.pump_probe_kinetics(1e12, DELAYS, defect_concentration=n_x, dark=dark,
                                          electron_capture={0: 1e-8}, hole_capture={-1: cp}, background=(n0, p0))
    tau = 1 / (cp * n_x * dark[-1])
    early = DELAYS < 5 * tau
    np.testing.assert_allclose(result.hole_density_cm3[early] - p0, 1e12 * np.exp(-DELAYS[early] / tau), rtol=1e-3)


# ---------------------------------------------------------------------------
# What it conserves, where it ends up, and the quasi-steady limit
# ---------------------------------------------------------------------------

LEVELS = {1: 0.15, 0: 0.45}
ELECTRON, HOLE = {1: 2e-8, 0: 5e-9}, {0: 1e-7, -1: 4e-8}


@pytest.fixture(scope="module")
def three_states(host):
    """A three-state defect at a dark Fermi level of 0.3 eV, with emission,
    radiative and Auger recombination all on."""
    background = tas.dark_carrier_densities(host, 300, 0.3)
    dark = srh.equilibrium_populations(LEVELS, 0.3, 300)
    delays = np.concatenate(([0.0], np.logspace(-12, -1, 23)))
    result = kinetics.pump_probe_kinetics(1e18, delays, defect_concentration=3e16, dark=dark,
                                          electron_capture=ELECTRON, hole_capture=HOLE, background=background,
                                          radiative=1e-10, auger_electron=1e-30, auger_hole=1e-30)
    return result, dark, background


def test_charge_and_the_fractions_are_conserved(three_states):
    result, _, _ = three_states
    assert result.metadata["charge_residual"] < 1e-7
    assert result.metadata["fraction_residual"] < 1e-12
    assert result.pairs_cm3[0] == pytest.approx(1e18, rel=1e-12)


def test_it_returns_to_its_dark_state(three_states):
    result, dark, (n0, p0) = three_states
    assert result.electron_density_cm3[-1] == pytest.approx(n0, rel=1e-5)
    assert result.hole_density_cm3[-1] == pytest.approx(p0, rel=1e-5)
    for q, f in dark.items():
        assert result.populations[q][-1] == pytest.approx(f, rel=1e-5, abs=1e-12)
    # What is left is the integration's charge error, not pairs.
    assert result.pairs_cm3[-1] < 10 * result.metadata["charge_residual"] * result.pairs_cm3[0]


def test_where_trapping_is_fast_the_populations_are_srhs_quasi_steady_state():
    """Trapping takes ~0.1 ns at these densities and the pairs live ~10
    ns. In between, each delay is srh.steady_state_trapping at its own P;
    before it, the traps have not filled yet."""
    delays = np.logspace(-12, -8, 9)
    result = kinetics.pump_probe_kinetics(1e18, delays, defect_concentration=1e16, dark=0,
                                          electron_capture={0: 1e-8}, hole_capture={-1: 1e-7})
    for i, delay in enumerate(delays):
        steady = srh.steady_state_trapping(1e16, 0, result.pairs_cm3[i], {0: 1e-8}, {-1: 1e-7})
        if 1e-10 <= delay <= 1e-8:
            assert result.populations[-1][i] == pytest.approx(steady.populations[-1], rel=1e-4)
            assert result.rates_cm3_s["pair_loss"][i] == pytest.approx(steady.recombination_rate_cm3_s, rel=1e-3)
        if delay == 1e-12:
            assert result.populations[-1][i] < 0.5 * steady.populations[-1]


@pytest.mark.parametrize("kwargs,match", [
    ({"carrier_density": 0.0}, "positive"),
    ({"delays": [1e-9, 1e-10]}, "ascending"),
    ({"delays": [-1e-9, 1e-9]}, "non-negative"),
    ({"radiative": -1.0}, "non-negative"),
    ({"defect_concentration": 1e16, "dark": 0, "electron_capture": {0: 1e-8}}, "both sets"),
    ({"defect_concentration": 1e16, "dark": {0: 0.5, -1: 0.5}, "electron_capture": {0: 1e-8},
      "hole_capture": {-1: 1e-7}}, "only exists with thermal emission"),
    ({"defect_concentration": 1e16, "dark": 0, "electron_capture": {0: 1e-8}, "hole_capture": {-1: 1e-7},
      "background": (1e10, 1e10)}, "as a distribution"),
    ({"dark": 0, "electron_capture": {0: 1e-8}, "hole_capture": {-1: 1e-7}}, "give defect_concentration"),
])
def test_what_the_kinetics_cannot_follow_is_refused(kwargs, match):
    arguments = {"carrier_density": 1e18, "delays": [0.0, 1e-9], **kwargs}
    with pytest.raises(ValueError, match=match):
        kinetics.pump_probe_kinetics(arguments.pop("carrier_density"), arguments.pop("delays"), **arguments)


# ---------------------------------------------------------------------------
# TAS across delays
# ---------------------------------------------------------------------------


def test_a_snapshot_is_what_defect_tas_takes_and_gives_back_the_free_densities(host, three_states):
    result, dark, _ = three_states
    for i in (1, 6, 10):
        snapshot = result.snapshot(i)
        md = tas.defect_transient_absorption(host, {**SIGMA, 1: _sigma(0.25, 2e-15)}, 3e16, dark, snapshot, 300,
                                             snapshot.carrier_density_cm3, dark_fermi_level=0.3).metadata
        assert md["free_electron_density_cm-3"] == pytest.approx(result.electron_density_cm3[i], rel=1e-6)
        assert md["free_hole_density_cm-3"] == pytest.approx(result.hole_density_cm3[i], rel=1e-6)
        assert md["srh"]["populations_from"] == "kinetics" and md["srh"]["delay_s"] == result.delays_s[i]


def test_the_map_is_one_single_delay_spectrum_per_delay(host):
    delays = np.array([0.0, 1e-11, 1e-9, 1e-7])
    defect = kinetics.pump_probe_kinetics(1e18, delays, defect_concentration=1e17, dark=0,
                                          electron_capture={0: 1e-8}, hole_capture={-1: 1e-7})
    tas_map = tas.transient_absorption_kinetics(host, defect, 300, SIGMA)
    assert tas_map.delta_alpha_cm1.shape == (delays.size, tas_map.energies_eV.size)
    row = tas.defect_transient_absorption(host, SIGMA, 1e17, 0, defect.snapshot(2), 300, defect.pairs_cm3[2])
    np.testing.assert_array_equal(tas_map.delta_alpha_cm1[2], row.intensities)
    np.testing.assert_array_equal(tas_map.host_delta_alpha_cm1[2], row.metadata["host_delta_alpha_cm-1"])

    b = 1e-10
    bulk = kinetics.pump_probe_kinetics(1e18, delays, radiative=b)
    bulk_map = tas.transient_absorption_kinetics(host, bulk, 300)
    analytic = 1e18 / (1 + b * 1e18 * 1e-9)
    np.testing.assert_allclose(bulk_map.delta_alpha_cm1[2], tas.transient_absorption(host, 300, analytic).intensities,
                               rtol=1e-4, atol=1e-6 * np.max(np.abs(bulk_map.delta_alpha_cm1)))
    assert np.all(np.abs(bulk_map.trace(0.8)[1:]) <= np.abs(bulk_map.trace(0.8)[:-1]) + 1e-9)  # it only fades

    restored = tas.TASMap.from_dict(json.loads(json.dumps(tas_map.to_dict(), default=cli._json_default)))
    np.testing.assert_allclose(restored.delta_alpha_cm1, tas_map.delta_alpha_cm1)


def test_what_the_map_cannot_use_is_refused(host, three_states):
    result, _, _ = three_states
    with pytest.raises(ValueError, match="give dark_fermi_level"):
        tas.transient_absorption_kinetics(host, result, 300, SIGMA)
    with pytest.raises(ValueError, match="not the host's at dark_fermi_level"):
        tas.transient_absorption_kinetics(host, result, 300, SIGMA, dark_fermi_level=0.35)
    with pytest.raises(ValueError, match="cross_sections are needed"):
        tas.transient_absorption_kinetics(host, result, 300, dark_fermi_level=0.3)


def test_the_plots_draw_the_map_and_its_traces(host):
    delays = np.array([0.0, 1e-11, 1e-9])
    tas_map = tas.transient_absorption_kinetics(host, kinetics.pump_probe_kinetics(1e18, delays, radiative=1e-10), 300)
    ax = plotting.plot_tas_map(tas_map, xlim=(0.2, 2.0))
    assert ax.get_yscale() == "log" and ax.get_ylabel() == "Pump-probe delay (s)"
    mesh = ax.collections[0]
    assert np.size(mesh.get_array()) == 2 * tas_map.energies_eV.size  # t = 0 left off the log axis
    assert mesh.norm.vmin == -mesh.norm.vmax
    ax = plotting.plot_tas_kinetics(tas_map, [0.8, 1.0], normalise=True)
    assert ax.get_xscale() == "log" and len(ax.get_lines()) == 3  # zero line and two traces
    assert max(abs(line.get_ydata()).max() for line in ax.get_lines()[1:]) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# The CLI
# ---------------------------------------------------------------------------


def test_spec_tas_kinetics_and_its_plots(tmp_path):
    flags = []
    for charge in (0, -1):
        path = tmp_path / f"sigma_{charge}.json"
        cli._write_spectrum_json(SIGMA[charge], path)
        flags += ["--cross-section", str(charge), str(path)]
    common = ["tas", "kinetics", "--host", str(HOST), "--carrier-density", "1e18",
              "--delays", "1e-12", "1e-8", "--n-delays", "3"]
    capture = ["--electron-capture", "0", "1e-8", "--hole-capture", "-1", "1e-7"]
    output = tmp_path / "map.json"
    assert cli.main([*common, *flags, *capture, "--dark-charge", "0", "--defect-concentration", "1e17",
                     "--radiative", "1e-10", "--output", str(output)]) == 0
    written = json.loads(output.read_text())
    assert written["quantity"] == "transient_absorption_map"
    assert np.asarray(written["delta_alpha_cm-1"]).shape == (3, len(written["energies_eV"]))
    assert written["metadata"]["kinetics"]["radiative_cm3_s"] == 1e-10
    for extra, name in (([], "map.png"), (["--trace-energy", "0.8", "--normalise"], "traces.png")):
        figure = tmp_path / name
        assert cli.main(["tas", "plot", "--input", str(output), "--output", str(figure), *extra]) == 0
        assert figure.stat().st_size > 0

    bulk = tmp_path / "bulk.json"
    assert cli.main([*common, "--auger-electron", "1e-30", "--output", str(bulk)]) == 0
    assert json.loads(bulk.read_text())["metadata"]["kinetics"]["defect_concentration_cm-3"] == 0.0

    assert cli.main(common) == 2  # nothing recombines
    assert cli.main([*common, *flags, "--dark-charge", "0", "--defect-concentration", "1e17"]) == 2  # no capture
    assert cli.main([*common, *capture, "--radiative", "1e-10"]) == 2  # capture with no defect
    assert cli.main([*common, "--radiative", "1e-10", "--dark-charge", "0",
                     "--output", str(tmp_path / "refused.json")]) == 2  # a dark charge with no defect
    assert cli.main(["tas", "kinetics", "--host", str(HOST), "--carrier-density", "1e18", "--delays", "1e-8",
                     "1e-12", "--radiative", "1e-10"]) == 2
