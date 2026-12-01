"""A defect's kind, intrinsic or extrinsic (defects_file.defect_kind): a
vacancy, an antisite and a self-interstitial are intrinsic; a defect that
adds an element the host lacks is extrinsic. A given kind must agree with
the host's composition, and the kind reaches the sample result."""

from __future__ import annotations

import json

import numpy as np
import pytest

from doped_spectra import sample
from doped_spectra.core import Spectrum
from doped_spectra.defects_file import DefectsFileError, read_defects_file

CDTE = {"Cd", "Te"}


def _kind(*args):
    from doped_spectra.defects_file import defect_kind

    return defect_kind(*args)


@pytest.mark.parametrize("name, kind", [
    ("v_Cd", "intrinsic"),       # vacancy
    ("Te_Cd", "intrinsic"),      # antisite
    ("Cd_i_C3v", "intrinsic"),   # native interstitial
    ("Te_i", "intrinsic"),
    ("Cl_Te", "extrinsic"),      # foreign substitution
    ("Cu_i_Td", "extrinsic"),    # foreign interstitial
    ("V_Cd", "extrinsic"),       # vanadium on Cd, not a vacancy (doped writes v_X)
])
def test_kind_is_inferred_from_the_hosts_composition(name, kind):
    assert _kind(name, CDTE) == (kind, "inferred")


def test_the_same_species_is_intrinsic_in_one_host_and_extrinsic_in_another():
    assert _kind("Cl_Te", {"Cd", "Te", "Cl"})[0] == "intrinsic"
    assert _kind("Te_Cd", {"Cd", "Se"})[0] == "extrinsic"


def test_an_explicit_kind_that_agrees_is_kept_and_checked():
    assert _kind("Cl_Te", CDTE, "extrinsic") == ("extrinsic", "file, checked against the host")
    assert _kind("v_Cd", CDTE, "intrinsic") == ("intrinsic", "file, checked against the host")


@pytest.mark.parametrize("name, given", [("Cl_Te", "intrinsic"), ("v_Cd", "extrinsic"), ("Te_Cd", "extrinsic")])
def test_a_contradictory_kind_is_refused_naming_the_defect(name, given):
    with pytest.raises(DefectsFileError, match=name):
        _kind(name, CDTE, given)


def test_an_invalid_kind_is_refused_when_the_file_is_read(tmp_path):
    path = tmp_path / "defects.yaml"
    path.write_text(json.dumps({"defects": {"Cl_Te": {"concentration": 1e16, "dark_charge": 1, "kind": "dopant"}}}))
    with pytest.raises(DefectsFileError, match="Cl_Te.*dopant"):
        read_defects_file(path)
    path.write_text(json.dumps({"defects": {"Cl_Te": {"concentration": 1e16, "dark_charge": 1, "kind": "extrinsic"}}}))
    assert read_defects_file(path).defects["Cl_Te"]["kind"] == "extrinsic"


def test_an_unknown_host_or_name_keeps_a_given_kind_unchecked():
    assert _kind("X", CDTE) == (None, None)
    assert _kind("X", CDTE, "extrinsic") == ("extrinsic", "file")
    assert _kind("Cl_Te", None) == (None, None)
    assert _kind("v_Cd", None) == ("intrinsic", "inferred")


def _write_cdte(directory):
    from pymatgen.core import Lattice, Structure

    directory.mkdir()
    Structure(Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]).to(
        filename=str(directory / "POSCAR"))


def _line(metadata):
    grid = np.linspace(0.0, 10.0, 201)
    return Spectrum(positions=grid, intensities=np.exp(-((grid - 5.0) ** 2)), kind="optical", units="eV",
                    is_stick=False, metadata=metadata)


def _excess():
    return _line({"supercell_volume_A3": 1000.0, "defects_per_cell": 1, "perturbed_radius_ang": 3.0})


def test_the_kind_reaches_the_sample_result(tmp_path):
    bulk_dir = tmp_path / "bulk"
    _write_cdte(bulk_dir)
    path = tmp_path / "defects.yaml"
    path.write_text(json.dumps({"defects": {
        "v_Cd": {"concentration": 1e16, "dark_charge": 0, "dirs": {0: "a"}},
        "Cl_Te": {"concentration": 1e16, "dark_charge": 1, "dirs": {1: "b"}},
        "Cd_Te": {"concentration": 1e16, "dark_charge": 0, "dirs": {0: "c"}, "kind": "intrinsic"},
    }}))
    file = read_defects_file(path, defect_keys={"dirs"})
    states = sample.dark_states(file, "uvvis", bulk_dir=bulk_dir)
    assert {n: s.kind for n, s in states.items()} == {"v_Cd": "intrinsic", "Cl_Te": "extrinsic",
                                                       "Cd_Te": "intrinsic"}
    excess = {"v_Cd": {0: _excess()}, "Cl_Te": {1: _excess()}, "Cd_Te": {0: _excess()}}
    result = sample.sample_spectrum(_line({}), excess, states)
    checks = result.sample.metadata["checks"]["defects"]
    assert checks["Cl_Te"]["kind"] == "extrinsic" and checks["Cl_Te"]["kind_from"] == "inferred"
    assert checks["v_Cd"]["kind"] == "intrinsic"
    assert checks["Cd_Te"]["kind_from"] == "file, checked against the host"

    path.write_text(json.dumps({"defects": {
        "Cl_Te": {"concentration": 1e16, "dark_charge": 1, "dirs": {1: "b"}, "kind": "intrinsic"}}}))
    with pytest.raises(DefectsFileError, match="Cl_Te"):
        sample.dark_states(read_defects_file(path, defect_keys={"dirs"}), "uvvis", bulk_dir=bulk_dir)
