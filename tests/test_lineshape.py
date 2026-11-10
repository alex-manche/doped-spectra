"""The multi-phonon lineshape (``lineshape.py``).

Known answers: one displaced oscillator (Poisson weights at T = 0, the
Bessel closed form at finite T), sum rules that hold for any number of
modes, and a spring network whose force constants are exact, so that the
displacement and force routes must agree to rounding. Then, when AbiPy is
installed, its ``Lineshape`` on the same Phonopy object and the same
Delta-SCF displacements and forces (``parity`` extra, test-time only).
"""

from __future__ import annotations

import importlib.util
from typing import get_args

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure
from scipy.stats import poisson

import doped_spectra.photoluminescence as pl
from doped_spectra import lineshape as ls
from doped_spectra.core import Spectrum, SpectrumKind, lorentzian

requires_phonopy = pytest.mark.skipif(importlib.util.find_spec("phonopy") is None, reason="phonopy not installed")
requires_abipy = pytest.mark.skipif(
    importlib.util.find_spec("abipy") is None or importlib.util.find_spec("netCDF4") is None
    or importlib.util.find_spec("phonopy") is None,
    reason="abipy (with netCDF4) not installed: the parity extra",
)


# ---------------------------------------------------------------------------
# A spring network: exact force constants in any cell
# ---------------------------------------------------------------------------


def _cell() -> Structure:
    """Seven atoms: a diamond-like cell with a vacancy, two species."""
    structure = Structure.from_spacegroup("F-43m", Lattice.cubic(5.4), ["Si", "C"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    structure.remove_sites([0])
    return structure


def _spring_force_constants(structure: Structure, cutoff: float = 4.5, seed: int = 0) -> np.ndarray:
    """(N, N, 3, 3) in eV/Angstrom^2: a central spring plus a small
    isotropic term on every pair within ``cutoff``. Symmetric, and
    translation-invariant by construction."""
    rng = np.random.default_rng(seed)
    n = len(structure)
    fc = np.zeros((n, n, 3, 3))
    lattice = structure.lattice
    for i in range(n):
        for j in range(i + 1, n):
            distance, image = lattice.get_distance_and_image(structure[i].frac_coords, structure[j].frac_coords)
            if distance > cutoff:
                continue
            bond = lattice.get_cartesian_coords(structure[j].frac_coords + image - structure[i].frac_coords) / distance
            k = rng.uniform(4.0, 12.0)
            block = k * np.outer(bond, bond) + 0.15 * k * np.eye(3)
            fc[i, i] += block
            fc[j, j] += block
            fc[i, j] -= block
            fc[j, i] -= block
    return fc


def _modes(structure: Structure, fc: np.ndarray) -> ls.PhononModes:
    masses = np.array([float(site.specie.atomic_mass) for site in structure])
    n = len(structure)
    dynamical = fc.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n) / np.sqrt(np.repeat(masses, 3)[:, None] * np.repeat(masses, 3)[None, :])
    eigenvalues, vectors = np.linalg.eigh(dynamical)
    energies = np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues)) * pl._RAW_OMEGA_TO_EV
    return ls.PhononModes(energies / ls.CM1_TO_EV, vectors.T.reshape(3 * n, n, 3), masses, structure, "spring network")


def _stiffness(fc: np.ndarray) -> np.ndarray:
    n = fc.shape[0]
    return fc.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)


@pytest.fixture
def network():
    structure = _cell()
    fc = _spring_force_constants(structure)
    delta_r = np.random.default_rng(1).normal(scale=0.04, size=(len(structure), 3))
    return structure, fc, _modes(structure, fc), delta_r


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


def test_modes_must_be_orthonormal_eigenvectors(network):
    structure, _, modes, _ = network
    displacements = modes.eigenvectors / np.sqrt(modes.masses)[None, :, None]
    with pytest.raises(ValueError, match="not orthonormal"):
        ls.PhononModes(modes.frequencies_cm1, displacements, modes.masses, structure)
    back = ls.PhononModes.from_eigendisplacements(modes.frequencies_cm1, displacements, structure)
    np.testing.assert_allclose(back.eigenvectors, modes.eigenvectors, atol=1e-12)
    with pytest.raises(ValueError, match="not orthonormal"):
        ls.PhononModes.from_eigendisplacements(modes.frequencies_cm1, displacements, structure,
                                               masses=np.full(len(structure), 12.0))
    with pytest.raises(ValueError, match="do not describe modes"):
        ls.PhononModes(modes.frequencies_cm1[:-1], modes.eigenvectors, modes.masses, structure)


def test_translations_and_localisation(network):
    _, _, modes, _ = network
    weights = modes.translation_weights()
    assert np.sort(weights)[-3:] == pytest.approx(1.0) and np.sort(weights)[:-3].max() < 1e-12
    assert np.abs(modes.frequencies_cm1[np.argsort(weights)[-3:]]).max() < 1e-3
    assert modes.frequencies_cm1[3:].min() > 50
    beta = modes.localisation_ratios()
    n = len(modes.structure)
    assert (beta >= 1 - 1e-12).all() and (beta <= n + 1e-12).all()
    # One atom moving alone: IPR = 1, beta = N. Every atom equally: beta = 1.
    alone = np.zeros((n, 3))
    alone[2, 0] = 1.0
    together = np.full((n, 3), 1.0)
    assert 1.0 / ls.participation_ratio(alone) == pytest.approx(n)
    assert 1.0 / ls.participation_ratio(together) == pytest.approx(1.0)


@requires_phonopy
def test_modes_from_phonopy_match_the_direct_diagonalisation(network):
    from phonopy import Phonopy

    from doped_spectra.phonons import pmg_to_phonopy

    structure, fc, modes, _ = network
    phonon = Phonopy(pmg_to_phonopy(structure), supercell_matrix=np.eye(3, dtype=int))
    phonon.force_constants = fc
    # Phonopy's masses differ from pymatgen's in the fifth digit; give the direct route the same ones.
    direct = _modes_with_masses(structure, fc, phonon.supercell.masses)
    from_phonopy = ls.PhononModes.from_phonopy(phonon)
    np.testing.assert_allclose(from_phonopy.frequencies_cm1[3:], direct.frequencies_cm1[3:], rtol=1e-6)
    assert from_phonopy.source == "phonopy object"

    doubled = Phonopy(pmg_to_phonopy(structure), supercell_matrix=np.diag([2, 1, 1]))
    with pytest.raises(ValueError, match="identity supercell matrix"):
        ls.PhononModes.from_phonopy(doubled)


def _modes_with_masses(structure, fc, masses) -> ls.PhononModes:
    n = len(structure)
    root = np.sqrt(np.repeat(np.asarray(masses, dtype=float), 3))
    eigenvalues, vectors = np.linalg.eigh(_stiffness(fc) / (root[:, None] * root[None, :]))
    energies = np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues)) * pl._RAW_OMEGA_TO_EV
    return ls.PhononModes(energies / ls.CM1_TO_EV, vectors.T.reshape(3 * n, n, 3), masses, structure)


# ---------------------------------------------------------------------------
# Projections, the two routes, and the identities
# ---------------------------------------------------------------------------


def test_displacement_and_force_routes_agree_to_rounding(network):
    _, fc, modes, delta_r = network
    stiffness = _stiffness(fc)
    forces_ae = -(stiffness @ delta_r.ravel()).reshape(-1, 3)  # ground-state force at the excited geometry
    e_fc = 0.5 * delta_r.ravel() @ stiffness @ delta_r.ravel()
    result = ls.huang_rhys_factors(modes, delta_R=delta_r, forces=forces_ae, forces_at="Ae", e_fc_eV=e_fc)

    assert result["route"] == "displacements" and result["mode_record"]["translations_excluded"] == 3
    assert len(result["S"]) == 3 * len(modes.structure) - 3
    routes = result["routes"]
    assert routes["S_total_forces"] == pytest.approx(routes["S_total_displacements"], rel=1e-10)
    assert routes["max_abs_delta_Q_difference"] < 1e-10
    # The harmonic identity, exact here: sum S hbar omega = E_FC.
    assert result["harmonic_identity"]["sum_S_hbar_omega_eV"] == pytest.approx(e_fc, rel=1e-10)
    assert abs(result["harmonic_identity"]["difference_eV"]) < 1e-12

    forces_only = ls.huang_rhys_factors(modes, forces=forces_ae, forces_at="Ae")
    np.testing.assert_allclose(forces_only["S"], result["S"], rtol=1e-8, atol=1e-14)
    assert forces_only["route"] == "forces" and "routes" not in forces_only


def test_the_sign_of_the_force_route(network):
    """dQ_nu is the projection of R_e - R_g whichever force is used:
    -K dR at A_e with ground-state phonons, +K dR at A_g* with the
    excited state's (the same K here)."""
    _, fc, modes, delta_r = network
    keep = modes.translation_weights() < 0.5
    k_dr = (_stiffness(fc) @ delta_r.ravel()).reshape(-1, 3)
    from_dr = ls.mode_displacements(modes, delta_R=delta_r)[keep]
    np.testing.assert_allclose(ls.mode_displacements(modes, forces=-k_dr, forces_at="Ae")[keep], from_dr, atol=1e-10)
    np.testing.assert_allclose(ls.mode_displacements(modes, forces=k_dr, forces_at="Ag_star")[keep], from_dr, atol=1e-10)
    np.testing.assert_allclose(ls.mode_displacements(modes, forces=k_dr, forces_at="Ae")[keep], -from_dr, atol=1e-10)
    with pytest.raises(ValueError, match="forces_at must be"):
        ls.mode_displacements(modes, forces=k_dr)
    with pytest.raises(ValueError, match="one of them"):
        ls.mode_displacements(modes, delta_R=delta_r, forces=k_dr, forces_at="Ae")


def test_link_to_the_1d_model(network):
    """sum dQ_nu^2 = dQ^2 and sum p_nu omega_nu^2 = 2 E_FC / dQ^2, the
    four-point frequency (AbiPy Book, theory, Eqs. 37-39)."""
    structure, fc, modes, delta_r = network
    centre = (modes.masses[:, None] * delta_r).sum(axis=0) / modes.masses.sum()
    delta_r = delta_r - centre  # no rigid shift, so nothing is lost with the translations
    excited = structure.copy()
    for i, vector in enumerate(delta_r):
        excited.translate_sites([i], vector, frac_coords=False, to_unit_cell=False)
    e_fc = 0.5 * delta_r.ravel() @ _stiffness(fc) @ delta_r.ravel()
    four = pl.four_point_model(pl.FourPoints(structure, excited, 0.0, 2.0 + 0.7, 2.0, e_fc))
    result = ls.huang_rhys_factors(modes, delta_R=delta_r)
    assert result["delta_Q_total"] == pytest.approx(four["delta_Q_amu_sqrt_angstrom"], rel=1e-10)
    weights = result["delta_Q"] ** 2 / result["delta_Q_total"] ** 2
    effective = np.sqrt(np.sum(weights * result["energies_eV"] ** 2))
    assert effective == pytest.approx(four["hbar_Omega_g_eV"], rel=1e-10)
    # S_total = dQ^2 <omega> / 2 hbar and the 1D S uses sqrt(<omega^2>) >= <omega>: on harmonic surfaces
    # the many-mode S is the smaller one. Both give the same relaxation energy.
    assert result["S_total"] < four["S_em"]
    assert result["harmonic_identity"]["sum_S_hbar_omega_eV"] == pytest.approx(four["E_FC_g_eV"], rel=1e-10)


def test_one_mode_limit_is_the_1d_model(network):
    """A displacement along one eigenvector: the multi-mode S is the 1D S."""
    structure, fc, modes, _ = network
    index = 3 * len(structure) - 2
    delta_r = 0.3 * modes.eigenvectors[index] / np.sqrt(modes.masses)[:, None]
    excited = structure.copy()
    for i, vector in enumerate(delta_r):
        excited.translate_sites([i], vector, frac_coords=False, to_unit_cell=False)
    e_fc = 0.5 * delta_r.ravel() @ _stiffness(fc) @ delta_r.ravel()
    four = pl.four_point_model(pl.FourPoints(structure, excited, 0.0, 2.7, 2.0, e_fc))
    result = ls.huang_rhys_factors(modes, delta_R=delta_r)
    assert result["S_total"] == pytest.approx(four["S_em"], rel=1e-9)
    assert result["S"].max() == pytest.approx(result["S_total"], rel=1e-9)
    assert four["hbar_Omega_g_eV"] == pytest.approx(modes.energies_eV[index], rel=1e-9)


def test_soft_and_imaginary_modes_are_refused(network):
    structure, _, modes, delta_r = network
    frequencies = modes.frequencies_cm1.copy()
    soft = int(np.argsort(modes.translation_weights())[0])
    frequencies[soft] = -40.0
    broken = ls.PhononModes(frequencies, modes.eigenvectors, modes.masses, structure)
    with pytest.raises(ValueError, match=r"1 mode\(s\) below 5.0 cm\^-1 .*-40.0"):
        ls.huang_rhys_factors(broken, delta_R=delta_r)
    result = ls.huang_rhys_factors(broken, delta_R=delta_r, allow_soft_modes=True)
    assert result["mode_record"]["soft_modes_dropped"] == 1
    assert result["mode_record"]["soft_mode_frequencies_cm1"] == [-40.0]
    assert len(result["S"]) == 3 * len(structure) - 4

    lifted = modes.frequencies_cm1.copy()
    lifted[np.argsort(modes.translation_weights())[-1]] = 30.0
    with pytest.raises(ValueError, match="rigid translation sits at 30.0"):
        ls.huang_rhys_factors(ls.PhononModes(lifted, modes.eigenvectors, modes.masses, structure), delta_R=delta_r)


def test_a_clamped_block_has_no_translations(network):
    structure, _, modes, delta_r = network
    partial = ls.PhononModes(modes.frequencies_cm1[5:], modes.eigenvectors[5:], modes.masses, structure)
    with pytest.raises(ValueError, match="exclude_translations=False"):
        ls.huang_rhys_factors(partial, delta_R=delta_r)
    result = ls.huang_rhys_factors(partial, delta_R=delta_r, exclude_translations=False)
    assert result["mode_record"]["translations_excluded"] == 0 and len(result["S"]) == len(partial.frequencies_cm1)


# ---------------------------------------------------------------------------
# A larger phonon cell: forces only
# ---------------------------------------------------------------------------


def test_mapping_onto_a_larger_cell(network):
    structure, _, _, delta_r = network
    vacancy = [0.0, 0.0, 0.0]
    large = structure.copy()
    large.make_supercell([2, 1, 1])
    large.translate_sites(range(len(large)), [0.25, 0.0, 0.0], frac_coords=True, to_unit_cell=True)
    mapping = ls.map_onto_phonon_cell(structure, large, vacancy, [0.25, 0.0, 0.0])
    assert mapping["same_cell"] is False and mapping["max_residual"] < 1e-8
    assert len(set(mapping["indices"])) == len(structure)
    for i, j in enumerate(mapping["indices"]):
        assert large[j].specie == structure[i].specie

    fc = _spring_force_constants(large, seed=4)
    modes = _modes(large, fc)
    forces = np.random.default_rng(2).normal(scale=0.2, size=(len(structure), 3))
    with pytest.raises(ValueError, match="only when the phonon cell is the Delta-SCF cell"):
        ls.huang_rhys_factors(modes, delta_R=delta_r, mapping=mapping)
    with pytest.raises(ValueError, match="Pass the mapping"):
        ls.huang_rhys_factors(modes, forces=forces, forces_at="Ae")
    result = ls.huang_rhys_factors(modes, forces=forces, forces_at="Ae", mapping=mapping)
    placed = np.zeros((len(large), 3))
    placed[mapping["indices"]] = forces
    direct = ls.huang_rhys_factors(modes, forces=placed, forces_at="Ae")
    np.testing.assert_allclose(result["S"], direct["S"])
    assert result["same_cell"] is False and result["mapping_max_residual_ang"] < 1e-8


def test_mapping_refusals(network):
    structure, _, _, _ = network
    same = ls.map_onto_phonon_cell(structure, structure.copy())
    assert same["same_cell"] is True and list(same["indices"]) == list(range(len(structure)))
    large = structure.copy()
    large.make_supercell([2, 1, 1])
    with pytest.raises(ValueError, match="fractional coordinates in\n?.*each|coordinates in each"):
        ls.map_onto_phonon_cell(structure, large)
    with pytest.raises(ValueError, match="in both cells, or in neither"):
        ls.map_onto_phonon_cell(structure, large, [0, 0, 0])
    with pytest.raises(ValueError, match="no .* atom within 0.3 Angstrom"):
        ls.map_onto_phonon_cell(structure, large, [0, 0, 0], [0.1, 0.0, 0.0])
    # A phonon cell smaller than the Delta-SCF cell: two atoms claim one partner.
    with pytest.raises(ValueError, match="ambiguous"):
        ls.map_onto_phonon_cell(large, structure, [0, 0, 0], [0, 0, 0])


# ---------------------------------------------------------------------------
# The generating function
# ---------------------------------------------------------------------------


def test_one_mode_is_a_poisson_progression():
    s, energy, width = 1.7, 0.0500123, 0.004
    result = ls.generating_function_lineshape([energy], [s], zpl_width_eV=width)
    eps = result["eps_eV"]
    exact = sum(poisson.pmf(n, s) * lorentzian(eps, n * energy, width) for n in range(60))
    assert np.abs(result["A"] - exact).max() < 1e-3 * exact.max()
    assert result["zpl_weight"] == pytest.approx(np.exp(-s))
    assert result["integral"] == pytest.approx(1.0, abs=1e-3)
    assert result["grid"]["last_relative_change"] < result["grid"]["tolerance"]


@pytest.mark.parametrize("temperature", [150.0, 600.0])
def test_one_mode_at_finite_temperature_is_the_closed_form(temperature):
    """The displaced oscillator's Bessel-function weights, as the 1D
    module already has them, anti-Stokes lines included."""
    s, energy, width = 1.2, 0.03, 0.003
    result = ls.generating_function_lineshape([energy], [s], zpl_width_eV=width, temperature=temperature)
    p_values, weights = pl._vibronic_weights(s, temperature, energy, n_max=60)
    eps = result["eps_eV"]
    exact = sum(w * lorentzian(eps, p * energy, width) for p, w in zip(p_values, weights))
    assert np.abs(result["A"] - exact).max() < 1e-3 * exact.max()
    occupation = 1.0 / np.expm1(energy / (pl._KB_EV_PER_K * temperature))
    assert result["zpl_weight"] == pytest.approx(np.exp(-s * (2 * occupation + 1)))
    assert result["A"][eps < -0.5 * energy].max() > 1e-3 * result["A"].max()  # hot lines exist


@pytest.mark.parametrize("temperature", [0.0, 300.0])
def test_normalisation_and_first_moment_for_many_modes(temperature):
    rng = np.random.default_rng(5)
    energies = rng.uniform(0.01, 0.12, 300)
    s = rng.uniform(0.0, 0.02, 300)
    result = ls.generating_function_lineshape(energies, s, zpl_width_eV=1e-4, inhomogeneous_fwhm_eV=0.004,
                                              broadening_fwhm_eV=0.003, temperature=temperature)
    step = result["grid"]["energy_step_eV"]
    assert np.sum(result["A"]) * step == pytest.approx(1.0, abs=2e-3)
    # The mean energy given to the lattice is sum S hbar omega at any temperature.
    assert np.sum(result["eps_eV"] * result["A"]) * step == pytest.approx(np.sum(s * energies), rel=5e-3)
    assert result["mean_eps_eV"] == pytest.approx(np.sum(s * energies))


def test_sideband_broadening_leaves_the_zero_phonon_line_alone():
    energies, s, width = np.array([0.04, 0.07]), np.array([0.8, 0.5]), 0.002
    sharp = ls.generating_function_lineshape(energies, s, zpl_width_eV=width)
    smooth = ls.generating_function_lineshape(energies, s, zpl_width_eV=width, broadening_fwhm_eV=0.01)
    peak = np.exp(-s.sum()) * 2 / (np.pi * width)  # a Lorentzian of weight exp(-S) at its centre
    for result in (sharp, smooth):
        assert np.interp(0.0, result["eps_eV"], result["A"]) == pytest.approx(peak, rel=2e-2)
    at_line = lambda r: np.interp(0.04, r["eps_eV"], r["A"])  # noqa: E731
    assert at_line(smooth) < 0.5 * at_line(sharp)
    whole = ls.generating_function_lineshape(energies, s, zpl_width_eV=width, inhomogeneous_fwhm_eV=0.01)
    assert np.interp(0.0, whole["eps_eV"], whole["A"]) < 0.5 * peak


def test_lineshape_refusals():
    with pytest.raises(ValueError, match="must be positive"):
        ls.generating_function_lineshape([0.05], [1.0], zpl_width_eV=0.0)
    with pytest.raises(ValueError, match="not be negative"):
        ls.generating_function_lineshape([0.05], [1.0], zpl_width_eV=0.01, temperature=-1)
    with pytest.raises(ValueError, match="Mode energies must be positive"):
        ls.generating_function_lineshape([-0.05], [1.0], zpl_width_eV=0.01)
    with pytest.raises(ValueError, match="same, non-zero length"):
        ls.generating_function_lineshape([0.05, 0.06], [1.0], zpl_width_eV=0.01)
    with pytest.raises(ValueError, match="did not settle"):
        ls.generating_function_lineshape([0.05], [1.0], zpl_width_eV=0.01, tolerance=1e-12, max_refinements=1)


# ---------------------------------------------------------------------------
# Spectra
# ---------------------------------------------------------------------------


def test_emission_and_absorption_spectra(network):
    _, fc, modes, delta_r = network
    k_dr = (_stiffness(fc) @ delta_r.ravel()).reshape(-1, 3)
    emission_factors = ls.huang_rhys_factors(modes, forces=-k_dr, forces_at="Ae")
    widths = dict(zpl_width_eV=0.002, broadening_fwhm_eV=0.004)
    emission = ls.multiphonon_spectrum(2.0, emission_factors, temperature=77.0, **widths)
    assert isinstance(emission, Spectrum) and emission.kind == "pl" and emission.is_stick is False
    assert (np.diff(emission.positions) > 0).all() and emission.positions.min() > 0
    step = emission.metadata["grid"]["energy_step_eV"]
    assert np.sum(emission.intensities) * step == pytest.approx(1.0)
    bare = emission.metadata["lineshape_A_per_eV"]
    mean_photon = np.sum(emission.positions * bare) / np.sum(bare)
    relaxation = emission.metadata["harmonic_identity"]["sum_S_hbar_omega_eV"]
    assert mean_photon == pytest.approx(2.0 - relaxation, abs=2e-3)  # first moment: E_ZPL - sum S hbar omega
    for key, value in (("process", "emission"), ("prefactor", "E^3"), ("temperature_K", 77.0),
                       ("zpl_width_eV", 0.002), ("broadening_fwhm_eV", 0.004), ("route", "forces"),
                       ("forces_at", "Ae"), ("phonon_source", "spring network"), ("equal_mode_approximation", False)):
        assert emission.metadata[key] == value
    assert emission.metadata["mode_record"]["translations_excluded"] == 3

    # Absorption ends in the excited state: the A_e force is the wrong one unless the approximation is owned.
    with pytest.raises(ValueError, match="equal_mode_approximation=True"):
        ls.multiphonon_spectrum(2.0, emission_factors, process="absorption", **widths)
    absorption_factors = ls.huang_rhys_factors(modes, forces=k_dr, forces_at="Ag_star")
    absorption = ls.multiphonon_spectrum(2.0, absorption_factors, process="absorption", **widths)
    assert absorption.kind == "optical" and absorption.metadata["prefactor"] == "E"
    bare = absorption.metadata["lineshape_A_per_eV"]
    assert np.sum(absorption.positions * bare) / np.sum(bare) == pytest.approx(2.0 + relaxation, abs=2e-3)
    approximate = ls.multiphonon_spectrum(2.0, emission_factors, process="absorption",
                                          equal_mode_approximation=True, **widths)
    assert approximate.metadata["equal_mode_approximation"] is True
    with pytest.raises(ValueError, match="process must be"):
        ls.multiphonon_spectrum(2.0, emission_factors, process="raman", **widths)


def test_spectral_function_is_a_new_kind_with_an_axis_label(network):
    from doped_spectra import plotting

    _, _, modes, delta_r = network
    factors = ls.huang_rhys_factors(modes, delta_R=delta_r)
    spectrum = ls.spectral_function(factors)
    assert spectrum.kind == "huang_rhys" and spectrum.units == "meV" and spectrum.is_stick is True
    assert "huang_rhys" in get_args(SpectrumKind) and plotting._XLABELS["huang_rhys"] == "Phonon energy (meV)"
    assert spectrum.intensities.sum() == pytest.approx(factors["S_total"])
    assert len(spectrum.metadata["localisation_ratio"]) == len(spectrum.positions)
    x, y = spectrum.broadened(fwhm=3.0, shape="gaussian", npts=4000)
    assert np.sum(y) * (x[1] - x[0]) == pytest.approx(factors["S_total"], rel=1e-3)


# ---------------------------------------------------------------------------
# Parity with Lumabi
# ---------------------------------------------------------------------------


@requires_abipy
def test_parity_with_abipy_lineshape():
    """One Phonopy object and one set of dR and dF, into
    ``abipy.lumi.lineshape.Lineshape`` and into this module.

    The geometry, displacements and forces are AbiPy's NV- reference data
    (63 atoms); the force constants are a spring network on that cell, so
    the two codes see the same exact phonons. The spectra agree once four
    conventions are matched, each found by comparing numbers, not sources:

    - AbiPy's ``w`` is a Gaussian FWHM in meV on the whole band, the
      zero-phonon line included: ``inhomogeneous_fwhm_eV`` here, not
      ``broadening_fwhm_eV`` (which acts on S(hbar omega) only);
    - AbiPy's ``lamb`` gives a Lorentzian of full width ``lamb / pi`` meV;
    - AbiPy's ``A_hw`` is not normalised, and its integral changes with
      temperature (by 0.9% at 300 K here); both sides are compared at
      unit area;
    - AbiPy's localisation ratio sums the fourth powers of the 3N
      Cartesian components, ``3N sum e^4``, which depends on the
      orientation of the axes; this module keeps the per-atom form of
      Alkauskas et al. (2014), ``N sum_a |e_a|^4``. The first is
      recomputed below from this module's eigenvectors.

    What is left, up to 2e-4 of the peak, does not move when this
    module's grid is refined fourfold; AbiPy's energy step is 0.2 meV.
    """
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import abipy.data as abidata
        from abipy.lumi.deltaSCF import DeltaSCF
        from abipy.lumi.lineshape import Lineshape
        from phonopy import Phonopy

        from doped_spectra.phonons import pmg_to_phonopy

        reference = DeltaSCF.from_four_points_file([abidata.ref_file(name) for name in (
            "relaxed_gs_out_GSR.nc", "unrelaxed_ex_out_GSR.nc", "relaxed_ex_out_GSR.nc", "unrelaxed_gs_out_GSR.nc")])
        structure = Structure.from_sites(reference.structure_gs().sites)
        delta_r, forces, e_zpl = np.array(reference.diff_pos()), np.array(reference.forces_gs), reference.E_zpl()
        phonon = Phonopy(pmg_to_phonopy(structure), supercell_matrix=np.eye(3, dtype=int))
        phonon.force_constants = _spring_force_constants(structure, cutoff=3.0, seed=0) * 0.5  # modes up to 0.18 eV
        nitrogen = next(site.coords for site in structure if site.specie.symbol == "N")
        theirs = {}
        for use_forces in (False, True):
            theirs[use_forces] = Lineshape.from_phonopy_phonons(
                E_zpl=e_zpl, phonopy_ph=phonon, dSCF_structure=structure, use_forces=use_forces,
                dSCF_displacements=delta_r, dSCF_forces=forces, coords_defect_dSCF=nitrogen,
                coords_defect_phonons=nitrogen)

    modes = ls.PhononModes.from_phonopy(phonon)
    mapping = ls.map_onto_phonon_cell(structure, modes.structure)
    ours = {False: ls.huang_rhys_factors(modes, delta_R=delta_r, mapping=mapping),
            True: ls.huang_rhys_factors(modes, forces=forces, forces_at="Ae", mapping=mapping)}
    n_atoms = len(structure)
    kept = np.argsort(modes.translation_weights())[:-3]
    kept.sort()
    per_component = 3 * n_atoms * np.sum(modes.eigenvectors.reshape(3 * n_atoms, -1) ** 4, axis=1)

    for use_forces in (False, True):
        lumabi, mine = theirs[use_forces], ours[use_forces]
        partial = np.array(lumabi.S_nu())
        assert lumabi.n_modes() == 3 * n_atoms and np.abs(partial[:3]).max() < 1e-12  # its translations carry none
        # hbar and the atomic mass unit differ between the codes at the 1e-8 level.
        np.testing.assert_allclose(mine["S"], partial[3:], rtol=1e-6, atol=1e-12)
        assert mine["S_total"] == pytest.approx(lumabi.S_tot(), rel=1e-7)
        np.testing.assert_allclose(per_component[kept], np.array(lumabi.localization_ratio())[3:], rtol=1e-6)

        # S(hbar omega): AbiPy's broadening is a Gaussian FWHM in meV.
        x, y = lumabi.S_hbarOmega(broadening=3)
        _, curve = ls.spectral_function(mine).broadened(x=np.asarray(x) * 1000.0, fwhm=3.0, shape="gaussian")
        assert np.abs(curve * 1000.0 - y).max() < 1e-4 * np.max(y)

        for temperature in (0, 300):
            lamb, w = 3, 3
            spectrum = ls.multiphonon_spectrum(
                e_zpl, mine, zpl_width_eV=lamb / np.pi * 1e-3, inhomogeneous_fwhm_eV=w * 1e-3,
                temperature=temperature, tolerance=1e-4)
            for curve_of, ours_y in ((lumabi.A_hw, spectrum.metadata["lineshape_A_per_eV"]),
                                     (lumabi.L_hw, spectrum.intensities)):
                x, y = (np.asarray(a) for a in curve_of(T=temperature, lamb=lamb, w=w))
                window = (x > e_zpl - 1.0) & (x < e_zpl + 0.5)
                x, y = x[window], y[window]
                mine_y = np.interp(x, spectrum.positions, ours_y)
                y = y / np.trapezoid(y, x)
                mine_y = mine_y / np.trapezoid(mine_y, x)
                assert np.abs(mine_y - y).max() < 5e-4 * y.max(), (use_forces, temperature, curve_of.__name__)
