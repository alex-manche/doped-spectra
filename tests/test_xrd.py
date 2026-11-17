"""X-ray and neutron powder diffraction (xrd.py): pymatgen's patterns
reproduced exactly, supercells, and the average crystal of a dilute
defect."""

from __future__ import annotations

import json

from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from doped_spectra import xrd

A = 6.5434  # the CdTe fixtures' lattice parameter, A


def _cdte(occupancy: float = 1.0) -> Structure:
    cd = {"Cd": occupancy} if occupancy < 1 else "Cd"
    return Structure.from_spacegroup("F-43m", Lattice.cubic(A), [cd, "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]])


def _primitive() -> Structure:
    return Structure(Lattice([[0, A / 2, A / 2], [A / 2, 0, A / 2], [A / 2, A / 2, 0]]),
                     ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]])


# ---------------------------------------------------------------------------
# Part 1: pymatgen reproduced
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("probe", ["xray", "neutron"])
@pytest.mark.parametrize("debye_waller", [None, {"Cd": 1.2, "Te": 0.8}])
@pytest.mark.parametrize("occupancy", [1.0, 0.97])
def test_bulk_cdte_is_pymatgens_pattern(probe, debye_waller, occupancy):
    from pymatgen.analysis.diffraction.neutron import NDCalculator
    from pymatgen.analysis.diffraction.xrd import XRDCalculator

    structure = _cdte(occupancy)
    calculator = (XRDCalculator if probe == "xray" else NDCalculator)(wavelength=1.54184,
                                                                        debye_waller_factors=debye_waller)
    reference = calculator.get_pattern(structure, scaled=False)
    pattern = xrd.powder_pattern(structure, wavelength="CuKa", probe=probe, debye_waller=debye_waller)
    assert pattern.positions == pytest.approx(np.asarray(reference.x), rel=1e-13)
    assert pattern.intensities == pytest.approx(np.asarray(reference.y), rel=1e-11)
    assert pattern.metadata["hkls"] == reference.hkls
    assert pattern.metadata["d_hkls_ang"] == pytest.approx(reference.d_hkls, rel=1e-13)
    assert pattern.kind == "xrd" and pattern.labels[0] == "(1 1 1)"


def test_a_hexagonal_cell_gets_four_indices_as_pymatgen_gives_them():
    from pymatgen.analysis.diffraction.xrd import XRDCalculator

    wurtzite = Structure.from_spacegroup("P6_3mc", Lattice.hexagonal(3.25, 5.21), ["Zn", "O"],
                                         [[1 / 3, 2 / 3, 0], [1 / 3, 2 / 3, 0.382]])
    reference = XRDCalculator().get_pattern(wurtzite, scaled=False)
    pattern = xrd.powder_pattern(wurtzite)
    assert pattern.intensities == pytest.approx(np.asarray(reference.y), rel=1e-11)
    assert pattern.metadata["hkls"] == reference.hkls


def test_a_pristine_supercell_is_its_primitive_cell_n_times_over():
    """F_super(M h) = n F_prim(h) at fundamental reflections and zero at the
    superlattice ones; the pattern is the primitive's, n^2 times stronger."""
    primitive = _primitive()
    matrix = np.array([[2, 0, 0], [0, 2, 0], [0, 0, 2]]) @ np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
    supercell = primitive.copy()
    supercell.make_supercell(matrix)
    n = len(supercell) // len(primitive)
    hkl_super, _ = xrd.reflections(supercell.lattice, xrd.wavelength_of("CuKa"))
    mask, hkl_bulk = xrd.fundamental_reflections(hkl_super, matrix)
    assert mask.any() and (~mask).any()
    f_super = xrd.structure_factors(supercell, hkl_super)
    assert f_super[mask] == pytest.approx(n * xrd.structure_factors(primitive, hkl_bulk[mask]), rel=1e-10)
    assert np.abs(f_super[~mask]).max() < 1e-9 * np.abs(f_super).max()
    a, b = xrd.powder_pattern(supercell), xrd.powder_pattern(primitive)
    assert a.positions == pytest.approx(b.positions, rel=1e-12)
    assert a.intensities == pytest.approx(n**2 * b.intensities, rel=1e-9)


# ---------------------------------------------------------------------------
# Part 2b: the excess amplitude
# ---------------------------------------------------------------------------


def _vacancy_cell(shift=(0.0, 0.0, 0.0)) -> tuple[Structure, Structure, np.ndarray]:
    primitive = _primitive()
    matrix = np.array([[2, 0, 0], [0, 2, 0], [0, 0, 2]]) @ np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
    cell = primitive.copy()
    cell.make_supercell(matrix)
    vacancy = next(i for i, site in enumerate(cell) if site.specie.symbol == "Cd" and np.allclose(site.frac_coords, 0))
    cell.remove_sites([vacancy])
    if any(shift):
        cell = Structure(cell.lattice, [s.species for s in cell], np.asarray(cell.frac_coords) + shift,
                         to_unit_cell=True)
    return primitive, cell, matrix


def test_an_unrelaxed_vacancy_is_a_fractional_occupancy_exactly():
    """F_bulk + N Omega DeltaF of an unrelaxed v_Cd is the bulk with Cd
    occupancy 1 - N Omega, to rounding; with the cell's origin moved, the
    same."""
    primitive, cell, _ = _vacancy_cell()
    hkl, _ = xrd.reflections(primitive.lattice, xrd.wavelength_of("CuKa"))
    excess, record = xrd.structure_factor_excess(cell, primitive, hkl, wavelength="CuKa")
    assert record["cells"] == 32 and record["superlattice_reflections_dropped"] > 0
    site_fraction = 0.01
    concentration = site_fraction / (primitive.volume * 1e-24)
    occupied = primitive.copy()
    occupied.replace(0, {"Cd": 1.0 - site_fraction})
    expected = xrd.structure_factors(occupied, hkl)
    assert xrd.structure_factors(primitive, hkl) + concentration * primitive.volume * 1e-24 * excess == \
        pytest.approx(expected, rel=1e-12, abs=1e-12)
    sample, _, _ = xrd.sample_pattern(primitive, [{"label": "v_Cd", "concentration_cm3": concentration,
                                                   "excess": excess, "relaxation_volume": None}])
    assert sample.intensities == pytest.approx(xrd.powder_pattern(occupied).intensities, rel=1e-11)

    _, moved, _ = _vacancy_cell(shift=(0.137, -0.052, 0.311))
    again, record = xrd.structure_factor_excess(moved, primitive, hkl)
    assert again == pytest.approx(excess, rel=1e-9, abs=1e-9) and record["atoms_on_bulk_sites"] == len(moved)


def test_a_defect_cell_that_is_not_a_supercell_is_refused():
    primitive, cell, _ = _vacancy_cell()
    stretched = Structure(Lattice(np.asarray(cell.lattice.matrix) * [1.0, 1.0, 1.07]), cell.species, cell.frac_coords)
    with pytest.raises(ValueError, match="not an integer supercell"):
        xrd.structure_factor_excess(stretched, primitive, [[1, 1, 1]])


# ---------------------------------------------------------------------------
# Part 2a and 2c: strain, Vegard, peak shifts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strain", [np.eye(3) * 1e-3, np.diag([1e-3, 0.0, 0.0]),
                                    np.array([[0, 5e-4, 0], [5e-4, 0, 0], [0, 0, 0]])])
def test_the_shift_formula_on_a_strained_cell(strain):
    """Delta(2theta) = -2 tan(theta) eps_G against the exact Bragg angles of
    the strained lattice, to first order in the strain."""
    structure = _cdte()
    hkl = np.array([[1, 1, 1], [2, 0, 0], [2, 2, 0], [3, 1, 1], [1, 1, 3], [3, 3, 1]])
    two_theta, shift = xrd.peak_shifts(structure.lattice, hkl, strain, "CuKa")
    lam = xrd.wavelength_of("CuKa")
    strained = np.asarray(structure.lattice.matrix) @ (np.eye(3) + strain)
    exact = 2 * np.degrees(np.arcsin(lam * np.linalg.norm(hkl @ np.linalg.inv(strained).T, axis=1) / 2))
    assert exact - two_theta == pytest.approx(shift, abs=2e-3 * np.abs(shift).max() + 1e-9)


def test_vegard_linearity_and_the_cubic_bulk_modulus():
    c = xrd.cubic_elastic_constants(53.5, 36.7, 19.9)  # GPa, illustrative
    bulk_modulus = (53.5 + 2 * 36.7) / 3 / 160.2176634  # eV/A^3
    dipole = np.diag([-6.0, -6.0, -6.0])  # eV, isotropic
    volume = xrd.relaxation_volume_tensor(dipole, c)
    assert np.trace(volume) == pytest.approx(np.trace(dipole) / (3 * bulk_modulus), rel=1e-12)
    assert volume == pytest.approx(np.eye(3) * np.trace(volume) / 3, abs=1e-12)
    for concentration in (1e16, 1e17, 1e18, 1e19):
        strain = xrd.mean_strain([(concentration, volume)])
        assert np.trace(strain) / 3 == pytest.approx(concentration * 1e-24 * np.trace(volume) / 3, rel=1e-12)


def _outcar(path, stress, *, ispin=2, encut=450.0, volume=2241.12, version="6.6.0", nelect=574.0, lattice=None):
    """A minimal OUTCAR; with ``lattice`` (rows, A) it prints the cell as VASP
    does, the reciprocal vectors beside the direct ones."""
    cell = []
    if lattice is not None:
        reciprocal = np.linalg.inv(np.asarray(lattice, dtype=float)).T
        cell = ["      direct lattice vectors                 reciprocal lattice vectors"] + [
            "   " + "".join(f"{v:13.9f}" for v in row) + "   " + "".join(f"{v:13.9f}" for v in other)
            for row, other in zip(np.asarray(lattice, dtype=float), reciprocal)]
    path.write_text("\n".join([
        f" vasp.{version} 13Aug25 (build) complex",
        f"   ENCUT  =  {encut} eV  33.07 Ry",
        "   PREC   = accura",
        f"   ISPIN  =      {ispin}",
        "   ISIF   =      2",
        f"   NELECT =     {nelect}",
        f"  volume of cell :     {volume}",
        *cell,
        "  in kB " + " ".join(f"{v:.5f}" for v in stress),
    ]) + "\n")
    return path


def test_the_elastic_dipole_and_its_refusals(tmp_path):
    bulk = _outcar(tmp_path / "bulk_OUTCAR", [1.0, 1.0, 1.0, 0, 0, 0])
    defect = _outcar(tmp_path / "defect_OUTCAR", [-9.0, -9.0, -11.0, 0.5, 0, 0])
    assert xrd.VASP_STRESS_SIGN == -1  # measured: studies/2026-10-15_xrd_stress_sign/
    measured, record = xrd.elastic_dipole(defect, bulk)
    assert record["stress_sign"] == -1 and record["stress_sign_from"] == "VASP_STRESS_SIGN"
    with pytest.raises(ValueError, match="must be"):
        xrd.elastic_dipole(defect, bulk, stress_sign=0)
    dipole, record = xrd.elastic_dipole(defect, bulk, stress_sign=-1)
    printed = np.array([[-10.0, 0.5, 0.0], [0.5, -10.0, 0.0], [0.0, 0.0, -12.0]])
    assert dipole == pytest.approx(2241.12 * printed * xrd.KBAR_TO_EV_PER_A3, rel=1e-12)
    assert record["stress_sign_from"] == "given" and np.array_equal(dipole, measured)
    with pytest.raises(ValueError, match="differ in"):
        xrd.elastic_dipole(_outcar(tmp_path / "d2", [0] * 6, encut=500.0), bulk, stress_sign=-1)
    with pytest.raises(ValueError, match="ISPIN = 1 run of VASP 6.6.0"):
        xrd.elastic_dipole(_outcar(tmp_path / "d3", [0] * 6, ispin=1), _outcar(tmp_path / "b3", [0] * 6, ispin=1),
                           stress_sign=-1)
    with pytest.raises(ValueError, match="not uniquely defined"):
        xrd.elastic_dipole(defect, bulk, stress_sign=-1, charge=-2)
    _, record = xrd.elastic_dipole(defect, bulk, stress_sign=-1, charge=-2, allow_charged=True)
    assert "Bruneval" in record["caveat"]


def test_the_stress_sign_is_measured_from_a_compressed_and_an_expanded_cell(tmp_path):
    """Pressure rises on compression: a code that prints pressure gives the
    compressed cell the larger mean, so tensile-positive stress is minus
    what it prints."""
    small = _outcar(tmp_path / "small", [15.0, 15.0, 15.0, 0, 0, 0], volume=69.0)
    large = _outcar(tmp_path / "large", [-14.0, -14.0, -14.0, 0, 0, 0], volume=71.0)
    assert xrd.measure_stress_sign(small, large)["sign"] == -1
    assert xrd.measure_stress_sign(_outcar(tmp_path / "s2", [-15.0] * 3 + [0] * 3, volume=69.0),
                                   _outcar(tmp_path / "l2", [14.0] * 3 + [0] * 3, volume=71.0))["sign"] == 1
    with pytest.raises(ValueError, match="smaller volume"):
        xrd.measure_stress_sign(large, small)


_DATA = Path(__file__).parent / "data"


def test_vasp_660_prints_pressure_on_real_cdte():
    """The measurement behind VASP_STRESS_SIGN: primitive CdTe at 0.99 and
    1.01 of the fixtures' a0, VASP 6.6.0, ISPIN = 2, ENCUT 450
    (studies/2026-10-15_xrd_stress_sign/, BlueBEAR job 57845878)."""
    measured = xrd.measure_stress_sign(_DATA / "CdTe_sign_a0.99_ISPIN2_OUTCAR", _DATA / "CdTe_sign_a1.01_ISPIN2_OUTCAR")
    assert measured["sign"] == xrd.VASP_STRESS_SIGN == -1
    assert measured["printed_mean_kB"] == pytest.approx({"compressed": 26.72136, "expanded": 1.65212}, abs=1e-5)
    assert measured["volumes_A3"] == {"compressed": 67.96, "expanded": 72.16}
    assert measured["settings"]["ISPIN"] == "2" and measured["settings"]["VASP"] == "6.6.0"


def test_the_elastic_moduli_of_real_cdte():
    """IBRION = 6, ISIF = 3 on primitive CdTe, same runs: VASP's table in
    kBar, read into GPa in Voigt order; cubic to the printed digits."""
    c = xrd.read_elastic_moduli(_DATA / "CdTe_elastic_IBRION6_ISPIN2_OUTCAR.gz")
    assert c == pytest.approx(xrd.cubic_elastic_constants(52.50389, 35.77432, 19.15895), abs=1e-6)
    assert (c[0, 0] + 2 * c[0, 1]) / 3 == pytest.approx(41.35, abs=0.01)  # B, GPa


def test_elastic_moduli_are_read_and_put_in_voigt_order(tmp_path):
    """VASP prints XX YY ZZ XY YZ ZX in kBar; Voigt is xx yy zz yz xz xy, GPa."""
    rows = {"XX": [535, 367, 367, 0, 0, 0], "YY": [367, 535, 367, 0, 0, 0], "ZZ": [367, 367, 535, 0, 0, 0],
            "XY": [0, 0, 0, 199, 0, 0], "YZ": [0, 0, 0, 0, 198, 0], "ZX": [0, 0, 0, 0, 0, 197]}
    text = [" TOTAL ELASTIC MODULI (kBar)", " Direction    XX          YY          ZZ          XY          YZ          ZX",
            " " + "-" * 80] + [f" {k}  " + "  ".join(f"{v:10.4f}" for v in r) for k, r in rows.items()]
    path = tmp_path / "OUTCAR"
    path.write_text("\n".join(text) + "\n")
    c = xrd.read_elastic_moduli(path)
    assert c[0, 0] == 53.5 and c[0, 1] == 36.7
    assert (c[3, 3], c[4, 4], c[5, 5]) == (19.8, 19.7, 19.9)  # yz, zx, xy


# ---------------------------------------------------------------------------
# From the --defects file, end to end
# ---------------------------------------------------------------------------


def test_a_sample_pattern_from_the_defects_file(tmp_path):
    import json

    from doped_spectra import sample
    from doped_spectra.defects_file import read_defects_file

    primitive, cell, _ = _vacancy_cell()
    for name, stress in (("bulk", [1.0, 1.0, 1.0, 0, 0, 0]), ("vCd0", [-9.0, -9.0, -9.0, 0, 0, 0]),
                         ("vCd-2", [-12.0, -12.0, -12.0, 0, 0, 0])):
        (tmp_path / name).mkdir()
        _outcar(tmp_path / name / "OUTCAR", stress, volume=round(cell.volume, 4))
        # fmt given: pymatgen 2025.10.7, the floor, infers it only from a
        # name with "POSCAR" in it.
        cell.to(filename=str(tmp_path / name / "CONTCAR"), fmt="poscar")
    path = tmp_path / "defects.yaml"
    path.write_text(json.dumps({"defects": {"v_Cd": {"concentration": 1e18, "dark_charge": 0,
                                                     "dirs": {"xrd": {0: "vCd0"}}}}}))
    file = read_defects_file(path, defect_keys=sample.SAMPLE_DEFECT_KEYS)
    elastic = xrd.cubic_elastic_constants(53.5, 36.7, 19.9)
    patterned, bulk_pattern, record = xrd.sample_from_defects_file(
        primitive, tmp_path / "bulk", file, elastic_gpa=elastic, stress_sign=-1, resolution_deg=0.001)
    # One per 1e18 cm^-3, a dipole of -V (sigma_d - sigma_b) = V * 10 kB along the
    # diagonal in VASP's printing, here tensile-positive = -printed: P < 0, so
    # the lattice contracts and the peaks move up.
    assert record["delta_a_over_a"] < 0 and all(row["shift_deg"] > 0 for row in record["strongest_reflections"])
    bulk_modulus = (53.5 + 2 * 36.7) / 3 / 160.2176634
    dipole = -cell.volume * (-1) * (-10.0) * xrd.KBAR_TO_EV_PER_A3 * 3  # trace of P, eV
    assert record["delta_a_over_a"] == pytest.approx(1e18 * 1e-24 * dipole / (3 * bulk_modulus) / 3, rel=1e-9)
    assert record["per_charge_state"]["v_Cd, q = 0"]["superlattice_reflections_dropped"] > 0
    assert all(row["visible"] in (True, False) for row in record["strongest_reflections"])
    assert patterned.metadata["bulk_pattern"]["positions"] == pytest.approx(bulk_pattern.positions.tolist())

    path.write_text(json.dumps({"defects": {"v_Cd": {"concentration": 1e18, "dark_charge": -2,
                                                     "dirs": {"xrd": {-2: "vCd-2"}}}}}))
    file = read_defects_file(path, defect_keys=sample.SAMPLE_DEFECT_KEYS)
    with pytest.raises(ValueError, match="not uniquely defined"):
        xrd.sample_from_defects_file(primitive, tmp_path / "bulk", file, elastic_gpa=elastic, stress_sign=-1)
    _, _, record = xrd.sample_from_defects_file(primitive, tmp_path / "bulk", file, elastic_gpa=elastic,
                                                stress_sign=-1, allow_charged=True)
    assert "Bruneval" in record["per_charge_state"]["v_Cd, q = -2"]["dipole"]["caveat"]


def test_spec_xrd_end_to_end(tmp_path, capsys):
    import json

    from doped_spectra import cli

    primitive, cell, _ = _vacancy_cell()
    primitive.to(filename=str(tmp_path / "bulk.vasp"), fmt="poscar")
    cell.to(filename=str(tmp_path / "defect.vasp"), fmt="poscar")
    out = tmp_path / "pattern.json"
    assert cli.main(["xrd", "pattern", "--structure", str(tmp_path / "bulk.vasp"), "--output", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["kind"] == "xrd" and data["positions"] == pytest.approx(xrd.powder_pattern(primitive, two_theta_range=(10, 90)).positions.tolist())

    # A defect supercell's pattern is refused, and drawn only when asked, labelled.
    run = ["xrd", "pattern", "--structure", str(tmp_path / "defect.vasp"), "--bulk-structure", str(tmp_path / "bulk.vasp"),
           "--output", str(tmp_path / "defect.json")]
    assert cli.main(run) == 2
    assert "not a sample's" in capsys.readouterr().err
    assert cli.main([*run, "--defect-supercell"]) == 0
    assert "DEFECT SUPERCELL PATTERN" in json.loads((tmp_path / "defect.json").read_text())["metadata"]["warning"]

    for name, stress in (("bulk_sc", [1.0, 1.0, 1.0, 0, 0, 0]), ("vCd0", [-9.0, -9.0, -9.0, 0, 0, 0])):
        (tmp_path / name).mkdir()
        _outcar(tmp_path / name / "OUTCAR", stress, volume=round(cell.volume, 4))
        cell.to(filename=str(tmp_path / name / "CONTCAR"), fmt="poscar")
    defects = tmp_path / "defects.yaml"
    defects.write_text(json.dumps({"defects": {"v_Cd": {"concentration": 1e18, "dark_charge": 0,
                                                        "dirs": {0: "vCd0"}}}}))
    run = ["xrd", "sample", "--bulk-structure", str(tmp_path / "bulk.vasp"), "--bulk-supercell", str(tmp_path / "bulk_sc"),
           "--defects", str(defects), "--elastic", "53.5", "36.7", "19.9", "--output-dir", str(tmp_path / "s")]
    assert cli.main(run) == 0  # the measured sign, xrd.VASP_STRESS_SIGN
    assert cli.main([*run, "--vasp-stress-sign", "-1", "--resolution", "0.01"]) == 0
    printed = capsys.readouterr().out
    assert "delta a / a = -" in printed and "below the resolution" in printed
    assert cli.main(["xrd", "plot", "--input", str(tmp_path / "s" / "sample_xrd.json"),
                     "--output", str(tmp_path / "s" / "sample.png")]) == 0
    assert "relative lattice change -" in capsys.readouterr().out
    assert (tmp_path / "s" / "sample.png").exists()


def test_vasp_total_elastic_moduli_are_the_clamped_ion_ones_plus_the_ionic_contribution():
    """The sum elastic_tensor_from_strains makes, as VASP makes it: on the real
    CdTe IBRION = 6 run, its symmetrised clamped-ion table plus its ionic
    relaxation table is its total."""
    path = _DATA / "CdTe_elastic_IBRION6_ISPIN2_OUTCAR.gz"
    clamped = xrd.read_elastic_moduli(path, "SYMMETRIZED ELASTIC MODULI")
    ionic = xrd.read_elastic_moduli(path, "ELASTIC MODULI CONTR FROM IONIC RELAXATION")
    assert clamped + ionic == pytest.approx(xrd.read_elastic_moduli(path), abs=1e-12)
    assert ionic[3, 3] == pytest.approx(-17.67197, abs=1e-5)  # GPa: the ions soften C44 from 36.8 to 19.2


def _strained_runs(tmp_path, elastic, delta, sigma0, lattice=None, **settings):
    """OUTCARs of statics strained +/- delta along each Voigt component, for
    a crystal of elastic tensor ``elastic`` (GPa) under ``sigma0`` (GPa,
    Voigt, tensile positive), printed as VASP prints: pressure, in kB, XX YY
    ZZ XY YZ ZX. With ``lattice``, each prints its strained cell."""
    runs = {}
    for j in range(6):
        for sign in (1, -1):
            strain = np.zeros(6)
            strain[j] = sign * delta
            s = sigma0 + elastic @ strain
            printed = -10.0 * np.array([s[0], s[1], s[2], s[5], s[3], s[4]])
            cell = None if lattice is None else xrd.strained_lattice(lattice, j, sign * delta)
            runs[(j, sign)] = _outcar(tmp_path / f"run_{j}_{sign}", printed, lattice=cell, **settings)
    return runs


def test_the_elastic_tensor_from_strained_statics(tmp_path):
    """Central differences of the standard stress give back an orthorhombic
    tensor with every coupling distinct, and the ionic table adds on."""
    rng = np.random.default_rng(1)
    elastic = np.zeros((6, 6))
    elastic[:3, :3] = [[120.0, 40.0, 35.0], [40.0, 105.0, 30.0], [35.0, 30.0, 90.0]]
    elastic[3, 3], elastic[4, 4], elastic[5, 5] = 41.0, 33.0, 52.0
    sigma0 = rng.normal(scale=0.5, size=6)  # a residual stress cancels
    runs = _strained_runs(tmp_path, elastic, 0.01, sigma0)
    tensor, record = xrd.elastic_tensor_from_strains(runs, 0.01)
    assert tensor == pytest.approx(elastic, abs=1e-6)
    assert record["positive_definite"] and record["asymmetry_before_symmetrising"] < 1e-8

    ionic = np.diag([-15.0, -14.0, -12.0, -4.0, -7.0, -5.5])
    vasp_order = ionic[np.ix_([0, 1, 2, 5, 3, 4], [0, 1, 2, 5, 3, 4])] * 10.0  # GPa -> kBar, XX YY ZZ XY YZ ZX
    labels = ["XX", "YY", "ZZ", "XY", "YZ", "ZX"]
    (tmp_path / "ionic").write_text("\n".join(
        [" ELASTIC MODULI CONTR FROM IONIC RELAXATION (kBar)", " Direction    XX  YY  ZZ  XY  YZ  ZX", " " + "-" * 40]
        + [f" {labels[k]}  " + " ".join(f"{v:.4f}" for v in vasp_order[k]) for k in range(6)]) + "\n")
    total, record = xrd.elastic_tensor_from_strains(runs, 0.01, ionic_outcar=tmp_path / "ionic")
    assert total == pytest.approx(elastic + ionic, abs=1e-6)
    assert np.array(record["clamped_gpa"]) == pytest.approx(elastic, abs=1e-6)

    runs[(2, -1)] = _outcar(tmp_path / "other", [0] * 6, encut=500.0)
    with pytest.raises(ValueError, match="differ in"):
        xrd.elastic_tensor_from_strains(runs, 0.01)
    del runs[(2, -1)]
    with pytest.raises(ValueError, match=r"\(2, -1\)"):
        xrd.elastic_tensor_from_strains(runs, 0.01)


def test_an_unconverged_strained_static_is_refused_unless_allowed(tmp_path):
    """#32's SCF gate on #30's tensor: a strained static that stopped at NELM
    short of EDIFF puts an unconverged stress into one column of the
    tensor. Refused; allowed, it is read and recorded."""
    import shutil

    scf = Path(__file__).parent / "data" / "scf_convergence" / "nelm_reached"
    elastic = np.diag([120.0, 105.0, 90.0, 41.0, 33.0, 52.0])
    runs = _strained_runs(tmp_path, elastic, 0.01, np.zeros(6))
    bad = tmp_path / "unconverged"
    bad.mkdir()
    runs[(1, 1)] = Path(shutil.copy(runs[(1, 1)], bad / "OUTCAR"))
    for name in ("INCAR", "OSZICAR"):
        shutil.copy(scf / name, bad / name)
    with pytest.raises(ValueError, match="strained statics"):
        xrd.elastic_tensor_from_strains(runs, 0.01)
    with pytest.warns(UserWarning):
        tensor, record = xrd.elastic_tensor_from_strains(runs, 0.01, allow_unconverged=True)
    assert tensor == pytest.approx(elastic, abs=1e-6)
    assert record["scf_convergence"]["allow_unconverged"] and len(record["scf_convergence"]["unconverged"]) == 1


def test_a_voigt_strain_moves_the_lattice_as_its_tensor_says():
    lattice = np.diag([6.0, 9.0, 12.0])
    stretched = xrd.strained_lattice(lattice, 1, 0.01)
    assert stretched == pytest.approx(np.diag([6.0, 9.09, 12.0]))
    sheared = xrd.strained_lattice(lattice, 3, 0.02)  # yz, engineering: eps_yz = 0.01
    assert sheared[1] == pytest.approx([0.0, 9.0, 0.09]) and sheared[2] == pytest.approx([0.0, 0.12, 12.0])
    assert xrd.voigt_strain_tensor(5, 0.02)[0, 1] == pytest.approx(0.01)


def test_spec_xrd_reads_a_full_elastic_tensor(tmp_path):
    from doped_spectra.cli import CLIError, _read_elastic_tensor

    tensor = np.diag([100.0, 90.0, 80.0, 30.0, 25.0, 20.0])
    (tmp_path / "c.json").write_text(json.dumps({"elastic_gpa": tensor.tolist()}))
    assert _read_elastic_tensor(tmp_path / "c.json") == pytest.approx(tensor)
    (tmp_path / "bare.json").write_text(json.dumps(tensor.tolist()))
    assert _read_elastic_tensor(tmp_path / "bare.json") == pytest.approx(tensor)
    unstable = tensor.copy()
    unstable[0, 0] = -5.0
    (tmp_path / "bad.json").write_text(json.dumps(unstable.tolist()))
    with pytest.raises(CLIError, match="positive definite"):
        _read_elastic_tensor(tmp_path / "bad.json")


# ---------------------------------------------------------------------------
# The cell the elastic constants were measured on, against the defects' host
# ---------------------------------------------------------------------------

#: NFPP (studies/2026-10-19_nfpp_xrd): the tensor was measured on the DFPT
#: cell, which printed -46 kB; the defects sit in the host supercell, +13 kB.
_NFPP_TENSOR_CELL = np.diag([18.39, 10.77, 6.60])
_NFPP_HOST_CELL = np.diag([18.00, 10.61, 6.49])


def test_the_nfpp_tensors_cell_is_two_percent_and_six_gpa_from_its_host():
    record = xrd.elastic_cell_mismatch(
        {"lattice_A": _NFPP_TENSOR_CELL.tolist(), "printed_stress_kB": (-46.0 * np.eye(3)).tolist()},
        {"lattice_A": _NFPP_HOST_CELL.tolist(), "printed_stress_kB": (13.0 * np.eye(3)).tolist()},
    )
    assert record["compared"] and record["mismatch"]
    assert record["supercell_matrix"] == np.eye(3, dtype=int).tolist()
    assert np.diag(record["strain_tensor_cell_to_host"]) == pytest.approx(
        [18.00 / 18.39 - 1, 10.61 / 10.77 - 1, 6.49 / 6.60 - 1], rel=1e-12)
    assert record["largest_strain"] == pytest.approx(1 - 18.00 / 18.39, rel=1e-12)  # 2.1%
    assert record["volume_change"] == pytest.approx(18.00 * 10.61 * 6.49 / (18.39 * 10.77 * 6.60) - 1, rel=1e-12)
    # VASP prints pressure (VASP_STRESS_SIGN = -1): +13 kB against -46 kB is 5.9 GPa.
    assert record["tensor_cell"]["pressure_GPa"] == pytest.approx(-4.6)
    assert record["host_cell"]["pressure_GPa"] == pytest.approx(1.3)
    assert record["pressure_difference_GPa"] == pytest.approx(5.9)
    assert "2.1%" in record["note"] and "5.9 GPa" in record["note"]


def test_a_tensor_from_the_primitive_cell_is_compared_through_the_supercell_matrix():
    """The usual case: elastic constants from the primitive cell, defects in
    a supercell of it. The same crystal is no mismatch; one 1% larger is."""
    primitive, cell, matrix = _vacancy_cell()
    same = xrd.elastic_cell_mismatch({"lattice_A": primitive.lattice.matrix.tolist()},
                                     {"lattice_A": cell.lattice.matrix.tolist()})
    assert same["compared"] and same["mismatch"] is False
    assert same["supercell_matrix"] == matrix.tolist() and same["largest_strain"] == pytest.approx(0.0, abs=1e-12)
    assert same["pressure_difference_GPa"] is None  # neither run's stress was given
    larger = xrd.elastic_cell_mismatch({"lattice_A": (1.01 * primitive.lattice.matrix).tolist()},
                                       {"lattice_A": cell.lattice.matrix.tolist()})
    assert larger["mismatch"] and larger["largest_strain"] == pytest.approx(1 - 1 / 1.01, rel=1e-9)
    assert larger["supercell_matrix"] == matrix.tolist()

    # A cell that is no integer supercell in the same orientation: said, not guessed at.
    rotated = xrd.elastic_cell_mismatch({"lattice_A": np.diag([4.0, 5.0, 6.0]).tolist()},
                                        {"lattice_A": np.diag([5.0, 6.0, 4.0]).tolist()})
    assert rotated["compared"] is False and rotated["mismatch"] is None
    assert "integer supercell" in rotated["note"] and rotated["host_cell"]["lengths_A"] == pytest.approx([5, 6, 4])
    nothing = xrd.elastic_cell_mismatch(None, {"lattice_A": cell.lattice.matrix.tolist()})
    assert nothing["compared"] is False and "no cell" in nothing["note"]


def test_the_strained_runs_record_the_cell_they_straddle(tmp_path):
    """The +/- lattices average to the unstrained one exactly, and their
    printed stresses to its own (a linear crystal here), so the tensor
    carries its cell to wherever it is used."""
    elastic = np.diag([120.0, 105.0, 90.0, 41.0, 33.0, 52.0])
    sigma0 = np.array([4.6, 4.6, 4.6, 0.0, 0.0, 0.0])  # GPa, tensile: VASP prints -46 kB
    runs = _strained_runs(tmp_path, elastic, 0.01, sigma0, lattice=_NFPP_TENSOR_CELL)
    _, record = xrd.elastic_tensor_from_strains(runs, 0.01)
    assert np.array(record["cell"]["lattice_A"]) == pytest.approx(_NFPP_TENSOR_CELL, abs=1e-8)
    assert np.array(record["cell"]["printed_stress_kB"]) == pytest.approx(-46.0 * np.eye(3), abs=1e-4)
    # Runs that print no lattice (none of VASP's): the stress is still recorded.
    bare = _strained_runs(tmp_path, elastic, 0.01, sigma0)
    assert xrd.elastic_tensor_from_strains(bare, 0.01)[1]["cell"]["lattice_A"] is None


def test_an_outcars_first_cell_and_stress_are_the_unstrained_ones():
    """An IBRION = 6 run prints its strained cells after the first: the
    cell its moduli belong to is the first, with the first stress."""
    path = _DATA / "CdTe_elastic_IBRION6_ISPIN2_OUTCAR.gz"
    cell = xrd.read_elastic_cell(path)
    assert np.array(cell["lattice_A"]) == pytest.approx(3.2717 * (np.ones((3, 3)) - np.eye(3)), abs=1e-9)
    assert np.diag(cell["printed_stress_kB"]) == pytest.approx([13.26537] * 3)
    assert np.diag(xrd.read_outcar_stress(path)) != pytest.approx([13.26537] * 3)  # the last is a strained cell's


def _nfpp_like_sample(tmp_path, host_lattice=_NFPP_HOST_CELL):
    """One neutral defect in an orthorhombic host of NFPP's cell, and the
    --defects file for it."""
    from doped_spectra import sample
    from doped_spectra.defects_file import read_defects_file

    sites = [[x, y, z] for x in (0.0, 0.5) for y in (0.0, 0.5) for z in (0.1, 0.4, 0.7)]
    species = ["Na", "Fe", "O"] * 4
    bulk = Structure(Lattice(host_lattice), species, sites)
    defect = Structure(Lattice(host_lattice), ["Na", "Ti", "O"] + species[3:], sites)
    for name, stress, structure in (("bulk", [13.0, 13.0, 13.0, 0, 0, 0], bulk), ("Ti_Fe", [9.0, 8.0, 7.0, 0, 0, 0], defect)):
        (tmp_path / name).mkdir()
        _outcar(tmp_path / name / "OUTCAR", stress, volume=round(bulk.volume, 4), lattice=host_lattice)
        structure.to(filename=str(tmp_path / name / "CONTCAR"), fmt="poscar")
    path = tmp_path / "defects.yaml"
    path.write_text(json.dumps({"defects": {"Ti_Fe": {"concentration": 1e20, "dark_charge": 0,
                                                      "dirs": {"xrd": {0: "Ti_Fe"}}}}}))
    return bulk, read_defects_file(path, defect_keys=sample.SAMPLE_DEFECT_KEYS)


def test_a_sample_records_the_elastic_tensors_cell_and_warns_when_it_is_not_the_hosts(tmp_path):
    """NFPP's case: the tensor of a cell 2% and 6 GPa from the defects' host
    was used without a word. Now the sample's record has the mismatch, and
    a warning says the shifts carry it."""
    import warnings

    bulk, file = _nfpp_like_sample(tmp_path)
    elastic = np.diag([120.0, 105.0, 90.0, 41.0, 33.0, 52.0]) + 30.0 * np.pad(np.ones((3, 3)) - np.eye(3), (0, 3))
    tensor_cell = {"lattice_A": _NFPP_TENSOR_CELL.tolist(), "printed_stress_kB": (-46.0 * np.eye(3)).tolist()}
    with pytest.warns(UserWarning, match=r"up to 2\.1% from the defects' host"):
        patterned, _, record = xrd.sample_from_defects_file(bulk, tmp_path / "bulk", file, elastic_gpa=elastic,
                                                            elastic_cell=tensor_cell)
    found = record["elastic_tensor_cell"]
    assert found["mismatch"] and found["pressure_difference_GPa"] == pytest.approx(5.9)
    assert found["host_cell"]["from"] == str(tmp_path / "bulk" / "OUTCAR")
    assert patterned.metadata["sample"]["elastic_tensor_cell"] == found

    # The host's own cell: recorded, and nothing to warn about.
    own = {"lattice_A": _NFPP_HOST_CELL.tolist(), "printed_stress_kB": (13.0 * np.eye(3)).tolist()}
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _, _, record = xrd.sample_from_defects_file(bulk, tmp_path / "bulk", file, elastic_gpa=elastic,
                                                    elastic_cell=own)
        assert record["elastic_tensor_cell"]["mismatch"] is False
        assert record["elastic_tensor_cell"]["pressure_difference_GPa"] == pytest.approx(0.0, abs=1e-12)
        # Constants that came with no cell: said, since nothing was checked.
        _, _, record = xrd.sample_from_defects_file(bulk, tmp_path / "bulk", file, elastic_gpa=elastic)
        assert record["elastic_tensor_cell"]["compared"] is False
        assert "no cell" in record["elastic_tensor_cell"]["note"]
        # And with no elastic constants there is no tensor to have a cell.
        _, _, record = xrd.sample_from_defects_file(bulk, tmp_path / "bulk", file, elastic_gpa=None)
        assert "elastic_tensor_cell" not in record


def test_spec_xrd_sample_takes_the_tensors_cell_from_its_file_or_from_elastic_cell(tmp_path, capsys):
    from doped_spectra import cli

    bulk, _ = _nfpp_like_sample(tmp_path)
    bulk.to(filename=str(tmp_path / "bulk.vasp"), fmt="poscar")
    elastic = np.diag([120.0, 105.0, 90.0, 41.0, 33.0, 52.0]) + 30.0 * np.pad(np.ones((3, 3)) - np.eye(3), (0, 3))
    cell = {"lattice_A": _NFPP_TENSOR_CELL.tolist(), "printed_stress_kB": (-46.0 * np.eye(3)).tolist()}
    (tmp_path / "with_cell.json").write_text(json.dumps({"elastic_gpa": elastic.tolist(), "cell": cell}))
    (tmp_path / "bare.json").write_text(json.dumps({"elastic_gpa": elastic.tolist()}))  # NFPP's file as it was written
    run = ["xrd", "sample", "--bulk-structure", str(tmp_path / "bulk.vasp"), "--bulk-supercell", str(tmp_path / "bulk"),
           "--defects", str(tmp_path / "defects.yaml")]

    def sample_record(*arguments, output):
        assert cli.main([*run, *arguments, "--output-dir", str(tmp_path / output)]) == 0
        return json.loads((tmp_path / output / "sample_xrd.json").read_text())["metadata"]["sample"]["elastic_tensor_cell"]

    with pytest.warns(UserWarning, match="defects' host"):
        record = sample_record("--elastic-tensor", str(tmp_path / "with_cell.json"), output="a")
    assert record["mismatch"] and record["largest_strain"] == pytest.approx(1 - 18.00 / 18.39)
    assert "elastic constants' cell: strained by up to 2.1%" in capsys.readouterr().out

    record = sample_record("--elastic-tensor", str(tmp_path / "bare.json"), output="b")
    assert record["compared"] is False
    assert "elastic constants' cell: no cell" in capsys.readouterr().out

    # The run the tensor came from supplies the cell that its file lacks.
    _outcar(tmp_path / "e0_OUTCAR", [-46.0, -46.0, -46.0, 0, 0, 0], lattice=_NFPP_TENSOR_CELL)
    with pytest.warns(UserWarning, match="defects' host"):
        record = sample_record("--elastic-tensor", str(tmp_path / "bare.json"), "--elastic-cell",
                               str(tmp_path / "e0_OUTCAR"), output="c")
    assert record["mismatch"] and record["pressure_difference_GPa"] == pytest.approx(5.9)
    bulk.to(filename=str(tmp_path / "own.vasp"), fmt="poscar")
    with pytest.warns(UserWarning, match="isotropic approximation"):  # cubic constants, orthorhombic host
        record = sample_record("--elastic", "120", "40", "35", "--elastic-cell", str(tmp_path / "own.vasp"),
                               output="d")
    assert record["mismatch"] is False and record["pressure_difference_GPa"] is None

    assert cli.main([*run, "--no-strain", "--elastic-cell", str(tmp_path / "own.vasp")]) == 2
    assert "--elastic-cell" in capsys.readouterr().err


def test_a_sample_holds_each_defect_in_every_orientation(tmp_path):
    """Averaged over the host's point group, an anisotropic relaxation
    volume keeps its trace and loses what the host's symmetry forbids: in
    cubic CdTe it becomes isotropic, in an orthorhombic host diagonal; so
    symmetry-equivalent reflections shift alike."""
    cubic = Structure.from_spacegroup("F-43m", Lattice.cubic(6.5434), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    volume = np.array([[-12.0, 3.0, 1.0], [3.0, -5.0, 2.0], [1.0, 2.0, -9.0]])
    average, record = xrd.orientation_average(volume, cubic)
    assert average == pytest.approx(np.eye(3) * np.trace(volume) / 3, abs=1e-12)
    assert record["point_group"] == "-43m" and record["operations"] == 24

    ortho = Structure(Lattice.orthorhombic(5.0, 6.0, 7.0), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    average, record = xrd.orientation_average(volume, ortho)
    assert average == pytest.approx(np.diag(np.diag(volume)), abs=1e-12)
    assert record["point_group"] == "mmm"

    contribution = [{"label": "d", "concentration_cm3": 1e20, "excess": None, "relaxation_volume": volume}]
    _, _, sample = xrd.sample_pattern(ortho, contribution, two_theta_range=(10, 80))
    _, _, single = xrd.sample_pattern(ortho, contribution, two_theta_range=(10, 80), average_orientations=False)
    assert np.allclose(np.array(sample["mean_strain"]) - np.diag(np.diag(sample["mean_strain"])), 0)
    assert np.trace(sample["mean_strain"]) == pytest.approx(np.trace(single["mean_strain"]), rel=1e-12)
    lam = xrd.wavelength_of("CuKa")
    _, plus = xrd.peak_shifts(ortho.lattice, [(1, 1, 0)], np.array(sample["mean_strain"]), lam)
    _, minus = xrd.peak_shifts(ortho.lattice, [(1, -1, 0)], np.array(sample["mean_strain"]), lam)
    assert plus[0] == pytest.approx(minus[0], rel=1e-12)
    _, plus1 = xrd.peak_shifts(ortho.lattice, [(1, 1, 0)], np.array(single["mean_strain"]), lam)
    _, minus1 = xrd.peak_shifts(ortho.lattice, [(1, -1, 0)], np.array(single["mean_strain"]), lam)
    assert abs(plus1[0] - minus1[0]) > 1e-4  # the one orientation splits them
