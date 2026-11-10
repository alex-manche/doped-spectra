"""The four-point 1D model of ``photoluminescence.py``.

Known answers first: two exactly quadratic surfaces in 3N dimensions, where
the four points and the sampled path must agree; then the numbers the AbiPy
Book prints for its own example; then, when AbiPy is installed, every number
of its ``DeltaSCF`` on the NV-centre files it ships (``parity`` extra,
test-time only: AbiPy is GPL-2.0 and is never a runtime dependency).
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

import doped_spectra.photoluminescence as pl
from doped_spectra.inputs import force_ispin2

requires_abipy = pytest.mark.skipif(
    importlib.util.find_spec("abipy") is None or importlib.util.find_spec("netCDF4") is None,
    reason="abipy (with netCDF4) not installed: the parity extra",
)


@pytest.fixture
def cell() -> Structure:
    structure = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    structure.remove_sites([0])
    return structure


def _displaced(structure: Structure, seed: int = 1, scale: float = 0.05) -> tuple[Structure, np.ndarray]:
    rng = np.random.default_rng(seed)
    step = rng.normal(scale=scale, size=(len(structure), 3))
    moved = structure.copy()
    for i, vector in enumerate(step):
        moved.translate_sites([i], vector, frac_coords=False, to_unit_cell=False)
    return moved, step


def _quadratic_surfaces(structure: Structure, step: np.ndarray, seed: int = 2):
    """Two positive-definite Hessians (eV/Angstrom^2) and the energies of
    ``E_g(x) = x K_g x / 2`` and ``E_e(x) = E0 + (x - d) K_e (x - d) / 2``."""
    rng = np.random.default_rng(seed)
    n = 3 * len(structure)

    def hessian():
        a = rng.normal(size=(n, n))
        return a @ a.T / n + np.eye(n)

    k_g, k_e = hessian(), hessian()
    d = step.ravel()
    e0 = 2.0

    def ground(x):
        return 0.5 * x @ k_g @ x

    def excited(x):
        return e0 + 0.5 * (x - d) @ k_e @ (x - d)

    return k_g, k_e, d, e0, ground, excited


def test_four_points_on_quadratic_surfaces(cell):
    excited_structure, step = _displaced(cell)
    k_g, k_e, d, e0, ground, excited = _quadratic_surfaces(cell, step)
    zero = np.zeros_like(d)
    points = pl.FourPoints(
        cell, excited_structure,
        E_Ag=ground(zero), E_Ag_star=excited(zero), E_Ae_star=excited(d), E_Ae=ground(d),
        forces_Ae=-(k_g @ d).reshape(-1, 3), forces_Ag_star=(k_e @ d).reshape(-1, 3),
    )
    model = pl.four_point_model(points, defect_frac_coords=[0, 0, 0])

    assert model["E_ZPL_eV"] == pytest.approx(e0)
    assert model["E_FC_g_eV"] == pytest.approx(0.5 * d @ k_g @ d)
    assert model["E_FC_e_eV"] == pytest.approx(0.5 * d @ k_e @ d)
    assert model["E_abs_eV"] - model["E_em_eV"] == pytest.approx(model["stokes_shift_eV"])
    assert model["delta_Q_amu_sqrt_angstrom"] == pytest.approx(pl.delta_Q(cell, excited_structure, reorient=False))
    np.testing.assert_allclose(model["delta_R_vectors"], step, atol=1e-10)
    # S = Omega dQ^2 / 2 hbar, the existing module's definition, from E_FC / hbar Omega.
    for s_key, omega_key in (("S_em", "hbar_Omega_g_eV"), ("S_abs", "hbar_Omega_e_eV")):
        assert model[s_key] == pytest.approx(
            pl.huang_rhys_factor(model["delta_Q_amu_sqrt_angstrom"], model[omega_key]), rel=1e-12
        )
    assert model["distance_from_defect"].shape == (len(cell),)
    assert model["forces_Ae_per_atom"].shape == (len(cell),)
    assert model["mass_table"] == pl.MASS_TABLE


def test_four_points_agree_with_the_seven_point_fit(tmp_path, cell, monkeypatch):
    """The prompt's known answer: on quadratic surfaces the two 1D
    estimates give the same Omega and S to better than 0.1%."""
    excited_structure, step = _displaced(cell)
    k_g, k_e, d, e0, ground, excited = _quadratic_surfaces(cell, step)
    with force_ispin2(cell):
        out = pl.generate_cc_calculation(cell, excited_structure, tmp_path / "cc", n_points=7, reorient=False)

    def _energy(vasprun_path):
        path = str(vasprun_path)
        entry = next(e for e in out["entries"] if e["ground_dir"] in path or e["excited_dir"] in path)
        x = entry["q_fraction"] * d
        return ground(x) if entry["ground_dir"] in path else excited(x)

    monkeypatch.setattr(pl, "_read_final_energy", _energy)
    fit = pl.parse_cc_calculation(tmp_path / "cc")

    zero = np.zeros_like(d)
    model = pl.four_point_model(
        pl.FourPoints(cell, excited_structure, ground(zero), excited(zero), excited(d), ground(d))
    )
    comparison = pl.compare_four_point_with_fit(model, fit)
    for branch in ("ground", "excited"):
        assert abs(comparison[branch]["relative_difference"]) < 1e-3
        assert comparison[branch]["S_four_point"] == pytest.approx(comparison[branch]["S_fit"], rel=1e-3)
    assert fit["E_ZPL_from_PES_eV"] == pytest.approx(model["E_ZPL_eV"], abs=1e-6)


def test_the_comparison_measures_anharmonicity(tmp_path, cell, monkeypatch):
    excited_structure, _ = _displaced(cell)
    with force_ispin2(cell):
        out = pl.generate_cc_calculation(cell, excited_structure, tmp_path / "cc", n_points=7, reorient=False)
    dq = out["delta_Q_amu_sqrt_angstrom"]

    def _energy(vasprun_path):
        path = str(vasprun_path)
        entry = next(e for e in out["entries"] if e["ground_dir"] in path or e["excited_dir"] in path)
        q = entry["delta_Q_amu_sqrt_angstrom"]
        if entry["ground_dir"] in path:
            return 0.5 * q**2 + 0.3 * q**4 / dq**2  # stiffens away from its minimum
        return 2.0 + 0.5 * (q - dq) ** 2

    monkeypatch.setattr(pl, "_read_final_energy", _energy)
    with pytest.warns(UserWarning, match="harmonic fit"):
        fit = pl.parse_cc_calculation(tmp_path / "cc", anharmonicity_threshold=1e-9)
    model = pl.four_point_model(pl.FourPoints(
        cell, excited_structure, E_Ag=0.0, E_Ag_star=2.0 + 0.5 * dq**2, E_Ae_star=2.0,
        E_Ae=0.5 * dq**2 + 0.3 * dq**2,
    ))
    comparison = pl.compare_four_point_with_fit(model, fit)
    assert abs(comparison["ground"]["relative_difference"]) > 0.05
    assert abs(comparison["excited"]["relative_difference"]) < 1e-3


def test_comparison_refuses_another_pair_of_geometries(cell):
    excited_structure, _ = _displaced(cell)
    model = pl.four_point_model(pl.FourPoints(cell, excited_structure, 0.0, 2.5, 2.0, 0.4))
    other = {"delta_Q_amu_sqrt_angstrom": 2 * model["delta_Q_amu_sqrt_angstrom"]}
    with pytest.raises(ValueError, match="not the same pair"):
        pl.compare_four_point_with_fit(model, other)


def test_abipy_book_numbers(cell):
    """The Sr[Li2Al2O2N2]:Eu example of the AbiPy Book's 1D post-processing
    page (read 2026-11-10): four total energies and the table it prints."""
    e_ag, e_ag_star, e_ae_star, e_ae = (
        -12934.332201652453, -12932.701536166687, -12932.770270017414, -12934.277595698035,
    )
    # One atom moved so that delta_Q is the page's 0.534574 amu^1/2 Angstrom.
    excited_structure = cell.copy()
    mass = float(cell[0].specie.atomic_mass)
    excited_structure.translate_sites([0], [0.534574 / np.sqrt(mass), 0, 0], frac_coords=False)
    model = pl.four_point_model(pl.FourPoints(cell, excited_structure, e_ag, e_ag_star, e_ae_star, e_ae))
    printed = {
        "E_em_eV": 1.507326, "E_abs_eV": 1.630665, "E_ZPL_eV": 1.561932, "E_FC_g_eV": 0.054606,
        "E_FC_e_eV": 0.068734, "stokes_shift_eV": 0.12334, "hbar_Omega_g_eV": 0.039969,
        "hbar_Omega_e_eV": 0.044842, "S_em": 1.366207, "S_abs": 1.532787,
    }
    for key, value in printed.items():
        assert model[key] == pytest.approx(value, abs=2e-6), key


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_refuses_a_franck_condon_shift_that_is_not_positive(cell):
    excited_structure, _ = _displaced(cell)
    with pytest.raises(ValueError, match=r"E_FC,e .* not positive"):
        pl.four_point_model(pl.FourPoints(cell, excited_structure, 0.0, 1.9, 2.0, 0.4))
    with pytest.raises(ValueError, match=r"E_FC,g .* not positive"):
        pl.four_point_model(pl.FourPoints(cell, excited_structure, 0.0, 2.5, 2.0, -0.1))


def test_refuses_identical_or_mismatched_geometries(cell):
    with pytest.raises(ValueError, match="identical"):
        pl.four_point_model(pl.FourPoints(cell, cell.copy(), 0.0, 2.5, 2.0, 0.4))
    strained = cell.copy()
    strained.scale_lattice(cell.volume * 1.01)
    with pytest.raises(ValueError, match="different lattices"):
        pl.displacement_vectors(cell, strained)
    reordered = Structure.from_sites([cell[-1], *cell[:-1]])
    with pytest.raises(ValueError, match="same order"):
        pl.displacement_vectors(cell, reordered)
    fewer = cell.copy()
    fewer.remove_sites([0])
    with pytest.raises(ValueError, match="atoms"):
        pl.displacement_vectors(cell, fewer)


def test_displacements_take_the_nearest_image(cell):
    wrapped = cell.copy()
    wrapped.translate_sites([0], [-0.02, 0, 0], frac_coords=True, to_unit_cell=True)
    vectors = pl.displacement_vectors(cell, wrapped)
    assert np.linalg.norm(vectors[0]) == pytest.approx(0.02 * 6.48)


def test_a_rigid_shift_is_reported_not_removed(cell):
    shifted = cell.copy()
    shifted.translate_sites(range(len(cell)), [0.01, 0, 0], frac_coords=False)
    model = pl.four_point_model(pl.FourPoints(cell, shifted, 0.0, 2.5, 2.0, 0.4))
    assert model["rigid_shift_ang"] == pytest.approx(0.01)
    assert model["delta_Q_without_shift"] == pytest.approx(0.0, abs=1e-9)
    assert model["delta_Q_amu_sqrt_angstrom"] > 0.1


# ---------------------------------------------------------------------------
# Transitions between charge states
# ---------------------------------------------------------------------------


def test_charge_transition_convention():
    """Emission direction fixes the labels: the excited state holds the
    free carrier. eps(0/-1) 0.4 eV above the VBM in a 1.5 eV gap."""
    electron_capture = pl.charge_transition_zpl(0.4, 1.5, "CBM")
    assert electron_capture["E_ZPL_eV"] == pytest.approx(1.1)
    assert electron_capture["ground_state"] == "q-1"
    hole_capture = pl.charge_transition_zpl(0.4, 1.5, "vbm")
    assert hole_capture["E_ZPL_eV"] == pytest.approx(0.4)
    assert hole_capture["ground_state"] == "q"
    # The two emissions of one level add up to the gap.
    assert electron_capture["E_ZPL_eV"] + hole_capture["E_ZPL_eV"] == pytest.approx(1.5)
    with pytest.raises(ValueError, match="outside the gap"):
        pl.charge_transition_zpl(1.6, 1.5, "CBM")
    with pytest.raises(ValueError, match="band_edge"):
        pl.charge_transition_zpl(0.4, 1.5, "gap")


def test_charge_transition_never_subtracts_across_charge_states(cell):
    excited_structure, _ = _displaced(cell)
    # Totals of the two charge states differ by tens of eV; only same-state differences are used.
    points = dict(E_Ag=-200.0, E_Ag_star=-170.0 + 0.3, E_Ae_star=-170.0, E_Ae=-200.0 + 0.2)
    with pytest.raises(ValueError, match="needs E_ZPL and zpl_source"):
        pl.four_point_model(pl.FourPoints(cell, excited_structure, transition="charge", **points))
    zpl = pl.charge_transition_zpl(0.4, 1.5, "CBM")
    model = pl.four_point_model(pl.FourPoints(
        cell, excited_structure, transition="charge", E_ZPL=zpl["E_ZPL_eV"], zpl_source=zpl["zpl_source"], **points,
    ))
    assert model["E_ZPL_eV"] == pytest.approx(1.1)
    assert model["E_abs_eV"] == pytest.approx(1.4)
    assert model["E_em_eV"] == pytest.approx(0.9)
    assert "CBM" in model["zpl_source"]


def test_dscf_refuses_a_contradicting_zpl(cell):
    excited_structure, _ = _displaced(cell)
    with pytest.raises(ValueError, match="leave E_ZPL out"):
        pl.four_point_model(pl.FourPoints(cell, excited_structure, 0.0, 2.5, 2.0, 0.4, E_ZPL=1.0))


# ---------------------------------------------------------------------------
# Parity with Lumabi, on the NV-centre files AbiPy ships
# ---------------------------------------------------------------------------


@requires_abipy
def test_parity_with_abipy_deltascf_on_its_nv_centre():
    """Every number of ``abipy.lumi.deltaSCF.DeltaSCF`` for the NV- centre
    in 63-atom diamond, from the four GSR.nc files in ``abipy.data``.

    Conventions this exposes: energies in eV and lengths in Angstrom on
    both sides; the same masses (pymatgen's); AbiPy's ``Delta_R`` is the
    norm over all atoms, ``delta_R_angstrom`` here. The frequencies agree
    to 1.4e-8 relative, the difference between the two codes' values of
    hbar and the atomic mass unit, and S with them.
    """
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import abipy.data as abidata
        from abipy.abilab import abiopen
        from abipy.lumi.deltaSCF import DeltaSCF

        names = ("relaxed_gs_out_GSR.nc", "unrelaxed_ex_out_GSR.nc", "relaxed_ex_out_GSR.nc",
                 "unrelaxed_gs_out_GSR.nc")  # A_g, A_g*, A_e*, A_e
        files = [abidata.ref_file(name) for name in names]
        reference = DeltaSCF.from_four_points_file(files)
        expected = reference.get_dict_results()
        expected_vectors = np.array(reference.diff_pos())
        runs = [abiopen(path) for path in files]
        energies = [float(run.energy) for run in runs]
        structures = [Structure.from_sites(run.structure.sites) for run in runs]
        forces = [np.array(run.cart_forces) for run in runs]
        for run in runs:
            run.close()

    model = pl.four_point_model(pl.FourPoints(
        structures[0], structures[2], *energies, forces_Ag_star=forces[1], forces_Ae=forces[3],
    ))
    rounding = {
        "E_em_eV": "E_em", "E_abs_eV": "E_abs", "E_ZPL_eV": "E_zpl", "E_FC_g_eV": "E_fc_gs",
        "E_FC_e_eV": "E_fc_ex", "stokes_shift_eV": "Delta_S", "delta_R_angstrom": "Delta_R ",
        "delta_Q_amu_sqrt_angstrom": "Delta_Q",
    }
    for ours, theirs in rounding.items():
        assert model[ours] == pytest.approx(float(expected[theirs]), rel=1e-12, abs=1e-12), ours
    constants = {"hbar_Omega_g_eV": "Eff_freq_gs", "hbar_Omega_e_eV": "Eff_freq_ex", "S_em": "S_em", "S_abs": "S_abs"}
    for ours, theirs in constants.items():
        assert model[ours] == pytest.approx(float(expected[theirs]), rel=5e-8), ours
    np.testing.assert_allclose(model["delta_R_vectors"], expected_vectors, atol=1e-12)
