"""Tests for doped_spectra.vasp_binary: is_single_gamma_kpoint /
vasp_binary_for."""

from __future__ import annotations

from pymatgen.io.vasp.inputs import Incar, Kpoints

from doped_spectra.vasp_binary import is_single_gamma_kpoint, vasp_binary_for


def test_is_single_gamma_kpoint_true_for_default_gamma_automatic():
    assert is_single_gamma_kpoint(Kpoints.gamma_automatic((1, 1, 1))) is True


def test_is_single_gamma_kpoint_false_for_denser_gamma_mesh():
    assert is_single_gamma_kpoint(Kpoints.gamma_automatic((2, 2, 2))) is False


def test_is_single_gamma_kpoint_false_for_monkhorst_1x1x1():
    # Same mesh, but not Gamma-centered -- vasp_gam specifically needs the
    # Gamma-centered single point, not just "one k-point somewhere".
    assert is_single_gamma_kpoint(Kpoints.monkhorst_automatic((1, 1, 1))) is False


def test_vasp_binary_for_gamma_only():
    assert vasp_binary_for(Kpoints.gamma_automatic((1, 1, 1))) == "vasp_gam"


def test_vasp_binary_for_dense_mesh():
    assert vasp_binary_for(Kpoints.gamma_automatic((4, 4, 4))) == "vasp_std"


def test_vasp_binary_for_ncl_overrides_gamma_only():
    incar = Incar({"LSORBIT": True})
    assert vasp_binary_for(Kpoints.gamma_automatic((1, 1, 1)), incar) == "vasp_ncl"


def test_vasp_binary_for_noncollinear_flag():
    incar = Incar({"LNONCOLLINEAR": True})
    assert vasp_binary_for(Kpoints.gamma_automatic((4, 4, 4)), incar) == "vasp_ncl"


def test_vasp_binary_for_plain_dict_incar():
    assert vasp_binary_for(Kpoints.gamma_automatic((1, 1, 1)), {"LSORBIT": False}) == "vasp_gam"


def test_vasp_binary_for_none_incar_no_error():
    assert vasp_binary_for(Kpoints.gamma_automatic((1, 1, 1)), None) == "vasp_gam"


def test_lepsilon_moves_gamma_only_to_vasp_std():
    """vasp_gam refuses LEPSILON (VASP 6.6.0, BlueBEAR job 57850579): a
    Gamma-only Born-charge or dielectric run needs vasp_std."""
    gamma = Kpoints.gamma_automatic((1, 1, 1))
    assert vasp_binary_for(gamma, Incar({"LEPSILON": True})) == "vasp_std"
    assert vasp_binary_for(gamma, {"LEPSILON": False}) == "vasp_gam"
    assert vasp_binary_for(gamma, Incar({"LEPSILON": True, "LSORBIT": True})) == "vasp_ncl"
