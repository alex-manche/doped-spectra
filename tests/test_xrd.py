"""X-ray and neutron powder diffraction (xrd.py): pymatgen's patterns
reproduced exactly, supercells, and the average crystal of a dilute
defect."""

from __future__ import annotations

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


def _outcar(path, stress, *, ispin=2, encut=450.0, volume=2241.12, version="6.6.0", nelect=574.0):
    path.write_text("\n".join([
        f" vasp.{version} 13Aug25 (build) complex",
        f"   ENCUT  =  {encut} eV  33.07 Ry",
        "   PREC   = accura",
        f"   ISPIN  =      {ispin}",
        "   ISIF   =      2",
        f"   NELECT =     {nelect}",
        f"  volume of cell :     {volume}",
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
        (cell if name != "bulk" else cell).to(filename=str(tmp_path / name / "CONTCAR"))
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
