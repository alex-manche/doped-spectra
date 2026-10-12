"""Per-defect absorption cross-sections and differential absorption:
optical.absorption_cross_section, defect_absorption and
differential_absorption (optical.py's module docstring, part 4b).

The model here is built so that the right answer is known from the
definition alone. There is a host Lorentz oscillator, and a per-defect
susceptibility chi (A^3): a sub-gap oscillator, minus a share of the
host's own polarisability, standing in for the atom a vacancy removes.
A supercell of volume V holding one defect then has exactly
eps_defect = eps_bulk + chi / V: linear in the defect concentration,
which is the one assumption a supercell calculation makes.

The cross-section is then checked against d alpha / d N taken by finite
differences of alpha(eps) = 4 pi E Im sqrt(eps) / hc, the definition,
rather than against the formula optical.py itself uses. Real defect
LOPTICS output is not available to pin against yet; the same TODO as
optical.py's own.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from doped_spectra import cli, plotting
from doped_spectra.optical import (
    DielectricFunction,
    _HC_EV_CM,
    absorption_coefficient,
    absorption_cross_section,
    defect_absorption,
    differential_absorption,
    energy_loss_function,
    parse_optical_calculation,
)

ENERGIES = np.linspace(0.0, 8.0, 1601)


def _host(energies):
    """eps_inf + f E0^2 / (E0^2 - E^2 - i Gamma E): strong absorption around
    3 eV, nearly transparent below 2 eV."""
    return 6.0 + 4.0 * 9.0 / (9.0 - energies**2 - 0.3j * energies)


def _chi(energies):
    """Per defect, in A^3: a sub-gap oscillator at 1.2 eV, and the removal
    of 20 A^3 worth of host polarisability."""
    sub_gap = 30.0 * 1.44 / (1.44 - energies**2 - 0.15j * energies)
    return sub_gap - 20.0 * (_host(energies) - 1.0)


def _structure(volume, natoms=64):
    rng = np.random.default_rng(0)
    return Structure(Lattice.cubic(volume ** (1.0 / 3.0)), ["H"] * natoms, rng.random((natoms, 3)))


def _diel(energies, eps, volume=None, natoms=64):
    tensor = np.zeros((energies.size, 3, 3), dtype=complex)
    for i in range(3):
        tensor[:, i, i] = eps
    structure = None if volume is None else _structure(volume, natoms)
    return DielectricFunction(energies, tensor, eps.real, eps.imag, structure=structure,
                              metadata={"technique": "optical"})


def _pair(volume, energies=ENERGIES):
    return (_diel(energies, _host(energies) + _chi(energies) / volume, volume),
            _diel(energies, _host(energies), volume))


def _alpha(eps, energies=ENERGIES):
    """The definition, written out here rather than imported."""
    return 4.0 * np.pi * energies * np.sqrt(eps).imag / _HC_EV_CM


def _d_alpha_d_n(energies=ENERGIES, h=1e14):
    """d alpha / d N at N = 0, central differences in N (cm^-3)."""
    host, chi = _host(energies), _chi(energies)
    return (_alpha(host + h * 1e-24 * chi, energies) - _alpha(host - h * 1e-24 * chi, energies)) / (2.0 * h)


# ---------------------------------------------------------------------------
# The cross-section is the dilute limit
# ---------------------------------------------------------------------------


def test_the_cross_section_is_d_alpha_d_n_whatever_the_supercell():
    reference = _d_alpha_d_n()
    for volume in (500.0, 2000.0, 8000.0):
        sigma = absorption_cross_section(*_pair(volume))
        assert sigma.metadata["intensity_units"] == "cm^2"
        np.testing.assert_allclose(sigma.intensities, reference, rtol=1e-6,
                                   atol=1e-6 * np.abs(reference).max())


def test_the_supercells_own_difference_is_a_chord_that_converges_to_it():
    """V (alpha_defect - alpha_bulk) depends on the cell; sigma does not. The
    gap closes as 1/V, which is what the recorded nonlinearity measures."""
    nonlinearity = {v: absorption_cross_section(*_pair(v)).metadata["supercell_nonlinearity"]
                    for v in (2000.0, 8000.0)}
    assert nonlinearity[2000.0] > nonlinearity[8000.0] > 0.0
    assert nonlinearity[2000.0] / nonlinearity[8000.0] == pytest.approx(4.0, rel=0.2)


def test_a_supercell_too_small_to_be_linear_is_flagged():
    """In this model the chord is 0.3% off at 2000 A^3, growing roughly as
    1/V to 18% at 40 A^3 and 95% at 20 A^3. The 20% warning is for a
    supercell that has left the linear regime, not for ordinary noise."""
    with pytest.warns(UserWarning, match="not in the linear regime"):
        sigma = absorption_cross_section(*_pair(20.0))
    assert sigma.metadata["supercell_nonlinearity"] > 0.2


def test_the_defect_adds_sub_gap_absorption_and_removes_host_absorption():
    sigma = absorption_cross_section(*_pair(2000.0))
    e, s = sigma.positions, sigma.intensities
    assert s[np.argmin(abs(e - 1.2))] > 0
    host_peak = (e > 2.5) & (e < 3.5)
    assert s[host_peak].min() < 0
    # One defect in 64 atoms of a ~2000 A^3 cell: 5e20 cm^-3, recorded.
    assert sigma.metadata["supercell_defect_concentration_cm-3"] == pytest.approx(5e20)


# ---------------------------------------------------------------------------
# At a real concentration
# ---------------------------------------------------------------------------


def test_defect_absorption_is_the_exact_change_at_a_real_concentration():
    sigma = absorption_cross_section(*_pair(2000.0))
    concentration = 1e17
    das = defect_absorption(sigma, concentration)
    exact = _alpha(_host(ENERGIES) + concentration * 1e-24 * _chi(ENERGIES)) - _alpha(_host(ENERGIES))
    assert das.metadata["intensity_units"] == "cm^-1"
    assert das.metadata["defect_concentration_cm-3"] == concentration
    np.testing.assert_allclose(das.intensities, exact, rtol=1e-5, atol=1e-5 * np.abs(exact).max())


def test_defect_absorption_warns_past_the_supercells_own_concentration():
    sigma = absorption_cross_section(*_pair(2000.0))  # 5e20 cm^-3
    with pytest.warns(UserWarning, match="above the supercell's own"):
        defect_absorption(sigma, 1e21)
    with pytest.raises(ValueError, match="positive"):
        defect_absorption(sigma, 0.0)
    with pytest.raises(ValueError, match="absorption_cross_section"):
        defect_absorption(defect_absorption(sigma, 1e17), 1e17)


# ---------------------------------------------------------------------------
# Grids, volumes and the same-supercell checks
# ---------------------------------------------------------------------------


def test_the_bulk_is_interpolated_onto_the_defects_grid():
    """VASP gives the defect and the bulk calculation different energy
    grids. The bulk here sits on a 0.02 eV grid starting 0.1 eV up, against
    the defect's 0.005 eV. Linear interpolation got the cross-section wrong
    by 55% of its peak next to the 0.3 eV-wide host peak. The spline is off
    by 0.3%."""
    defect, _ = _pair(2000.0)
    coarse = np.linspace(0.1, 7.5, 371)
    bulk = _diel(coarse, _host(coarse), 2000.0)
    sigma = absorption_cross_section(defect, bulk)
    assert sigma.positions.min() >= 0.1 and sigma.positions.max() <= 7.5
    reference = _d_alpha_d_n(sigma.positions)
    assert np.max(np.abs(sigma.intensities - reference)) < 1e-2 * np.abs(reference).max()


def test_the_volume_comes_from_the_structure_or_must_be_given():
    energies, host = ENERGIES, _host(ENERGIES)
    defect = _diel(energies, host + _chi(energies) / 2000.0)  # no structure
    bulk = _diel(energies, host)
    with pytest.raises(ValueError, match="volume"):
        absorption_cross_section(defect, bulk)
    explicit = absorption_cross_section(defect, bulk, volume_A3=2000.0)
    np.testing.assert_allclose(explicit.intensities, absorption_cross_section(*_pair(2000.0)).intensities)
    halved = absorption_cross_section(defect, bulk, volume_A3=2000.0, defects_per_cell=2)
    np.testing.assert_allclose(halved.intensities, explicit.intensities / 2.0)
    with pytest.raises(ValueError, match="defects_per_cell"):
        absorption_cross_section(defect, bulk, volume_A3=2000.0, defects_per_cell=0)


def test_two_different_supercells_are_warned_about():
    defect, _ = _pair(2000.0)
    with pytest.warns(UserWarning, match="differ in volume"):
        absorption_cross_section(defect, _diel(ENERGIES, _host(ENERGIES), 4000.0))
    with pytest.warns(UserWarning, match="atoms"):
        absorption_cross_section(defect, _diel(ENERGIES, _host(ENERGIES), 2000.0, natoms=216))


# ---------------------------------------------------------------------------
# PyTASER's DAS: two systems, no concentration
# ---------------------------------------------------------------------------


def test_differential_absorption_is_alpha_minus_alpha():
    a = absorption_coefficient(_diel(ENERGIES, _host(ENERGIES) + 0.3j * np.exp(-((ENERGIES - 1.5) / 0.2) ** 2)))
    b = absorption_coefficient(_diel(ENERGIES, _host(ENERGIES)))
    das = differential_absorption(a, b)
    np.testing.assert_allclose(das.intensities, a.intensities - b.intensities)
    assert das.metadata["quantity"] == "differential_absorption"
    assert das.intensities[np.argmin(abs(das.positions - 1.5))] > 0
    with pytest.raises(ValueError, match="absorption_coefficient"):
        differential_absorption(a, energy_loss_function(_diel(ENERGIES, _host(ENERGIES))))


# ---------------------------------------------------------------------------
# Plotting and the CLI
# ---------------------------------------------------------------------------


def test_cross_sections_are_overlaid_at_their_own_size_and_sign():
    sigma_a = absorption_cross_section(*_pair(2000.0))
    sigma_b = absorption_cross_section(*_pair(8000.0), metadata={"label": "larger cell"})
    ax = plotting.plot_differential_absorption({"v_Cd_0": sigma_a, "v_Cd_-1": sigma_b}, gap_energy=1.5)
    assert ax.get_ylabel() == r"$\sigma$ (cm$^{2}$)"
    drawn = [line for line in ax.get_lines() if not line.get_label().startswith("_")]
    np.testing.assert_allclose(drawn[0].get_ydata(), sigma_a.intensities)  # not normalised
    with pytest.raises(ValueError, match="mix"):
        plotting.plot_differential_absorption({"a": sigma_a, "b": defect_absorption(sigma_a, 1e17)})
    with pytest.raises(ValueError, match="quantity"):
        plotting.plot_differential_absorption({"a": absorption_coefficient(_pair(2000.0)[1])})


_OUTCAR_HEADER = """ vasp.6.4.0 complex

 executed on             LinuxIFC date 2024.01.01  00:00:00

 number of bands    NBANDS=     64

 total plane-waves  NPLWV =     100000

 IBRION =     -1
"""


def _write_calculation(path, eps, volume):
    """A LOPTICS directory as parse_optical_calculation reads one: the
    OUTCAR's two dielectric blocks, and the POSCAR the volume comes from."""
    path.mkdir()
    rule = "------------------------------------------------------"
    columns = "    E(ev)      X         Y         Z         XY        YZ        ZX"
    # The layout tests/test_optical.py's synthetic OUTCARs use, which
    # dielectric.py's parser is written against.
    lines = [" frequency dependent      IMAGINARY DIELECTRIC FUNCTION (independent particle, no local field effects)",
             rule, columns]
    lines += [f"  {e:.6f}   {v:.6f}   {v:.6f}   {v:.6f}   0.000000   0.000000   0.000000"
              for e, v in zip(ENERGIES, eps.imag)]
    lines += [rule,
              " frequency dependent      REAL DIELECTRIC FUNCTION (independent particle, no local field effects)",
              columns]
    lines += [f"  {e:.6f}   {v:.6f}   {v:.6f}   {v:.6f}   0.000000   0.000000   0.000000"
              for e, v in zip(ENERGIES, eps.real)]
    lines.append(rule)
    (path / "OUTCAR").write_text(_OUTCAR_HEADER + "\n".join(lines) + "\n")
    _structure(volume).to(filename=str(path / "POSCAR"), fmt="poscar")
    return path


@pytest.fixture
def das_dirs(tmp_path):
    defect = _write_calculation(tmp_path / "defect", _host(ENERGIES) + _chi(ENERGIES) / 2000.0, 2000.0)
    bulk = _write_calculation(tmp_path / "bulk", _host(ENERGIES), 2000.0)
    return defect, bulk


def test_spec_optical_das_writes_the_cross_section_and_the_absorption(das_dirs, tmp_path):
    defect, bulk = das_dirs
    sigma_json = tmp_path / "sigma.json"
    assert cli.main(["optical", "das", "--defect", str(defect), "--bulk", str(bulk),
                     "--output", str(sigma_json)]) == 0
    written = json.loads(sigma_json.read_text())
    assert written["metadata"]["quantity"] == "absorption_cross_section"
    expected = absorption_cross_section(parse_optical_calculation(defect), parse_optical_calculation(bulk))
    np.testing.assert_allclose(written["intensities"], expected.intensities)

    assert cli.main(["optical", "das", "--defect", str(defect), "--bulk", str(bulk),
                     "--concentration", "1e17"]) == 0
    at_concentration = json.loads((defect / "optical_defect_absorption.json").read_text())
    assert at_concentration["metadata"]["intensity_units"] == "cm^-1"
    np.testing.assert_allclose(at_concentration["intensities"], 1e17 * expected.intensities)


def test_spec_optical_plot_keeps_a_difference_unnormalised(das_dirs, tmp_path):
    defect, bulk = das_dirs
    sigma_json = tmp_path / "sigma.json"
    cli.main(["optical", "das", "--defect", str(defect), "--bulk", str(bulk), "--output", str(sigma_json)])
    figure = tmp_path / "sigma.png"
    assert cli.main(["optical", "plot", "--input", str(sigma_json), "--output", str(figure)]) == 0
    assert figure.stat().st_size > 0
    assert cli.main(["optical", "plot", "--input", str(sigma_json), "--bulk", str(sigma_json),
                     "--output", str(figure)]) == 2
    # An ordinary absorption spectrum still goes through the generic plot.
    alpha_json = tmp_path / "alpha.json"
    assert cli.main(["optical", "parse", "--dir", str(bulk), "--output", str(alpha_json)]) == 0
    assert cli.main(["optical", "plot", "--input", str(alpha_json), "--output", str(tmp_path / "a.png")]) == 0
