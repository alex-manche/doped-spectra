"""Defect TAS: tas.defect_transient_absorption, the dilute-limit
superposition of tas.py's module docstring, part 6.

The host is the real CdTe fixture from test_tas.py. The cross-sections
are synthetic Gaussians standing in for optical.absorption_cross_section
output, which has no real defect LOPTICS data to come from yet. The tests
check the bookkeeping, which is what this function adds on top of
tas.transient_absorption and optical.absorption_cross_section:

- the host term is exactly the host's TAS at the free densities;
- the defect term is exactly N_X sum_q Delta f_q sigma_q;
- charge is conserved;
- and what the model cannot describe is refused.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from doped_spectra import cli, plotting, tas
from doped_spectra.core import Spectrum

HOST = Path(__file__).parent / "data" / "CdTe_prim_LOPTICS" / "lvel_isym0"
GRID = np.linspace(0.0, 10.0, 2001)


def _sigma(center, amplitude, *, width=0.15, supercell=4.6e20, grid=GRID, quantity="absorption_cross_section"):
    """A stand-in per-defect cross-section (cm^2): one Gaussian band."""
    return Spectrum(grid, amplitude * np.exp(-(((grid - center) / width) ** 2)), kind="optical", units="eV",
                    is_stick=False, metadata={"quantity": quantity, "intensity_units": "cm^2",
                                              "supercell_defect_concentration_cm-3": supercell})


# Sub-gap bands: the dark state (q = 0) absorbs at 0.40 eV, and the state
# that has captured a hole (q = +1) at 0.25 eV. The PBE host gap is 0.67 eV.
SIGMA = {0: _sigma(0.40, 1e-15), 1: _sigma(0.25, 2e-15), -1: _sigma(0.55, 5e-16), 2: _sigma(0.30, 1e-15)}


@pytest.fixture(scope="module")
def host():
    return tas.parse_tas_calculation(HOST)


def test_with_nothing_captured_it_is_the_hosts_tas(host):
    plain = tas.transient_absorption(host, 300, 1e18)
    with_defect = tas.defect_transient_absorption(host, SIGMA, 1e17, 0, {}, 300, 1e18)
    np.testing.assert_array_equal(with_defect.intensities, plain.intensities)
    assert with_defect.metadata["defect_components_cm-1"] == {}


def test_a_captured_hole_leaves_the_bands_and_moves_the_defects_absorption(host):
    n_x, pairs = 1e17, 1e18
    spectrum = tas.defect_transient_absorption(host, SIGMA, n_x, 0, {1: 0.3}, 300, pairs)
    md = spectrum.metadata
    assert md["holes_captured_cm-3"] == pytest.approx(0.3 * n_x)
    assert md["electrons_captured_cm-3"] == 0.0
    assert md["free_hole_density_cm-3"] == pytest.approx(pairs - 0.3 * n_x)
    assert md["light_populations"] == {"0": pytest.approx(0.7), "+1": pytest.approx(0.3)}

    # The host term is the host's own TAS at the free densities, exactly.
    host_term = tas.transient_absorption(host, 300, pairs, hole_density=pairs - 0.3 * n_x)
    np.testing.assert_array_equal(md["host_delta_alpha_cm-1"], host_term.intensities)
    assert md["realised_hole_density_cm-3"] == pytest.approx(pairs - 0.3 * n_x, rel=1e-8)

    # The defect term: the dark state's band bleached, the new state's added.
    e = spectrum.positions
    np.testing.assert_allclose(md["defect_components_cm-1"]["q = +1"],
                               n_x * 0.3 * np.interp(e, GRID, SIGMA[1].intensities))
    np.testing.assert_allclose(md["defect_components_cm-1"]["q = 0"],
                               -n_x * 0.3 * np.interp(e, GRID, SIGMA[0].intensities))
    np.testing.assert_allclose(spectrum.intensities,
                               md["host_delta_alpha_cm-1"] + sum(md["defect_components_cm-1"].values()))
    assert spectrum.intensities[np.argmin(abs(e - 0.25))] > 0  # new sub-gap absorption
    assert md["defect_components_cm-1"]["q = 0"][np.argmin(abs(e - 0.40))] < 0  # the dark band bleached


@pytest.mark.parametrize("dark,populations", [
    (0, {1: 0.3}), (0, {-1: 0.5}), (-1, {0: 0.2, 1: 0.1}), (0, {-1: 0.25, 1: 0.25, 2: 0.1}),
])
def test_charge_is_conserved(host, dark, populations):
    """n_free - p_free is the charge the defects took on: a defect k states
    above the dark one has captured k holes, and k below, k electrons."""
    n_x = 1e17
    md = tas.defect_transient_absorption(host, SIGMA, n_x, dark, populations, 300, 1e18).metadata
    full = tas._pump_populations(dark, populations)
    net = n_x * sum((q - dark) * f for q, f in full.items())
    assert md["free_electron_density_cm-3"] - md["free_hole_density_cm-3"] == pytest.approx(net)


def test_the_defect_term_is_linear_in_its_concentration(host):
    one = tas.defect_transient_absorption(host, SIGMA, 1e16, 0, {1: 0.3}, 300, 1e18).metadata
    two = tas.defect_transient_absorption(host, SIGMA, 2e16, 0, {1: 0.3}, 300, 1e18).metadata
    np.testing.assert_allclose(two["defect_delta_alpha_cm-1"], 2.0 * one["defect_delta_alpha_cm-1"])


def test_what_the_model_cannot_describe_is_refused(host):
    call = lambda **kw: tas.defect_transient_absorption(  # noqa: E731
        host, kw.pop("sigma", SIGMA), kw.pop("n_x", 1e17), 0, kw.pop("pop", {1: 0.3}), 300, kw.pop("pairs", 1e18))
    with pytest.raises(ValueError, match="sum to 1"):
        call(pop={0: 0.5, 1: 0.3})
    with pytest.raises(ValueError, match="more than all the defects"):
        call(pop={1: 0.7, -1: 0.6})
    with pytest.raises(ValueError, match="non-negative"):
        call(pop={1: -0.1})
    with pytest.raises(ValueError, match="No cross-section for charge state"):
        call(sigma={0: SIGMA[0]})
    with pytest.raises(ValueError, match="only capture carriers that exist"):
        call(n_x=1e19, pop={1: 0.5}, pairs=1e18)
    with pytest.raises(ValueError, match="quantity"):
        call(sigma={0: SIGMA[0], 1: _sigma(0.25, 2e-15, quantity="defect_absorption")})
    with pytest.raises(ValueError, match="does not reach"):
        call(sigma={0: SIGMA[0], 1: _sigma(0.25, 2e-15, grid=np.linspace(0.0, 3.0, 601))})


def test_no_scissor_is_offered(host):
    """tas.py part 6: a rigid shift has no single right form for transitions
    into and out of a defect level, so the argument does not exist."""
    with pytest.raises(TypeError, match="band_gap"):
        tas.defect_transient_absorption(host, SIGMA, 1e17, 0, {1: 0.3}, 300, 1e18, band_gap=1.5)


def test_a_concentration_past_the_supercells_own_is_warned_about(host):
    dilute_only = {0: _sigma(0.40, 1e-15, supercell=1e16), 1: _sigma(0.25, 2e-15, supercell=1e16)}
    with pytest.warns(UserWarning, match="above the q = "):
        tas.defect_transient_absorption(host, dilute_only, 1e17, 0, {1: 0.3}, 300, 1e18)


def test_the_plot_draws_each_charge_states_part(host):
    spectrum = tas.defect_transient_absorption(host, SIGMA, 1e17, 0, {1: 0.3}, 300, 1e18)
    labels = plotting.plot_tas(spectrum).get_legend_handles_labels()[1]
    assert "defect, q = +1" in labels and "defect, q = 0" in labels
    labels = plotting.plot_tas(spectrum, defect_parts=False).get_legend_handles_labels()[1]
    assert not any(label.startswith("defect") for label in labels)


def test_spec_tas_defect_end_to_end_with_a_negative_charge(host, tmp_path):
    """Charges are passed as their own word (``-1``), which argparse reads
    as a number; ``-1=0.3`` it would take for an option."""
    paths = {}
    for charge in (0, -1):
        paths[charge] = tmp_path / f"sigma_{charge}.json"
        cli._write_spectrum_json(SIGMA[charge], paths[charge])
    output = tmp_path / "defect_tas.json"
    assert cli.main(["tas", "defect", "--host", str(HOST),
                     "--cross-section", "0", str(paths[0]), "--cross-section", "-1", str(paths[-1]),
                     "--dark-charge", "0", "--light-population", "-1", "0.4",
                     "--defect-concentration", "1e17", "--carrier-density", "1e18",
                     "--output", str(output)]) == 0
    written = json.loads(output.read_text())["metadata"]
    assert written["quantity"] == "defect_transient_absorption"
    assert written["electrons_captured_cm-3"] == pytest.approx(0.4e17)
    assert set(written["defect_components_cm-1"]) == {"q = 0", "q = -1"}
    figure = tmp_path / "defect_tas.png"
    assert cli.main(["tas", "plot", "--input", str(output), "--output", str(figure)]) == 0
    assert figure.stat().st_size > 0
    assert cli.main(["tas", "defect", "--host", str(HOST), "--cross-section", "zero", str(paths[0]),
                     "--dark-charge", "0", "--defect-concentration", "1e17",
                     "--carrier-density", "1e18"]) == 2
