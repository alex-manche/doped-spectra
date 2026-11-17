"""Direct tests of doped_spectra.inputs's INCAR builders -- the NCORE=1
PEAD constraint on born_charges_incar/raman_dielectric_incar, and
force_ispin2 (everything else is exercised indirectly via
ir.py/raman.py/nmr.py's own generate_*_calculation tests).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from doped_spectra.inputs import (
    born_charges_incar,
    cc_static_incar,
    force_ispin2,
    nmr_hyperfine_incar,
    nmr_shielding_incar,
    phonon_incar,
    raman_dielectric_incar,
)


def test_born_charges_incar_forces_ncore_1_by_default():
    incar = born_charges_incar()
    assert incar["NCORE"] == 1


def test_born_charges_incar_ncore_1_no_warning(recwarn):
    incar = born_charges_incar({"NCORE": 1})
    assert incar["NCORE"] == 1
    assert len(recwarn) == 0


def test_born_charges_incar_warns_and_overrides_conflicting_ncore():
    with pytest.warns(UserWarning, match="PEAD"):
        incar = born_charges_incar({"NCORE": 4})
    assert incar["NCORE"] == 1


def test_raman_dielectric_incar_inherits_ncore_1_constraint():
    with pytest.warns(UserWarning, match="PEAD"):
        incar = raman_dielectric_incar({"NCORE": 8})
    assert incar["NCORE"] == 1


def test_raman_dielectric_incar_lcalceps_uses_finite_fields():
    """LCALCEPS instead of LEPSILON/LPEAD, still through the PEAD routines
    (NCORE = 1), and fine with a hybrid functional."""
    incar = raman_dielectric_incar(method="lcalceps")
    assert incar["LCALCEPS"] is True
    assert "LEPSILON" not in incar and "LPEAD" not in incar
    assert incar["IBRION"] == -1 and incar["NCORE"] == 1

    hybrid = raman_dielectric_incar({"LHFCALC": True, "HFSCREEN": 0.2}, method="lcalceps")
    assert hybrid["LHFCALC"] is True
    with pytest.raises(ValueError, match="LEPSILON does not support hybrid"):
        raman_dielectric_incar({"LHFCALC": True})  # the default is still LEPSILON

    with pytest.warns(UserWarning, match="LCALCEPS"):
        assert raman_dielectric_incar({"NCORE": 4}, method="lcalceps")["NCORE"] == 1


def test_raman_dielectric_incar_refuses_a_mixed_or_unknown_method():
    with pytest.raises(ValueError, match="Drop LEPSILON"):
        raman_dielectric_incar({"LEPSILON": True}, method="lcalceps")
    with pytest.raises(ValueError, match="method must be one of"):
        raman_dielectric_incar(method="loptics")


# ---------------------------------------------------------------------------
# force_ispin2: the workaround for the VASP 6.6.0 build whose ISPIN=1 total
# energies are wrong (docs/pitfalls.md, "Known issues")
# ---------------------------------------------------------------------------


@pytest.fixture
def cdte8():
    return Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )


def test_force_ispin2_writes_ispin2_and_one_zero_moment_per_atom(cdte8):
    with force_ispin2(cdte8) as forced:
        incar = phonon_incar()
    assert incar["ISPIN"] == 2
    assert incar["MAGMOM"] == [0.0] * 8
    assert "MAGMOM = 8*0.0" in incar.get_str()
    assert forced.applied == 1


def test_without_force_ispin2_nothing_changes(cdte8):
    """Opt-in: outside the block, and after it, the INCAR is what it
    always was -- no ISPIN, so VASP's own default of 1."""
    with force_ispin2(cdte8):
        pass
    incar = phonon_incar()
    assert "ISPIN" not in incar
    assert "MAGMOM" not in incar


@pytest.mark.parametrize("as_given", [tuple, np.array], ids=["tuple", "array"])
def test_a_tuple_or_an_array_setting_is_written_the_way_a_list_is(as_given):
    """pymatgen writes a list as VASP reads it (``MAGMOM = 2*5.0 2*0.6``)
    and anything else through ``str``. A tuple came out as ``MAGMOM =
    (5.0, 5.0, 0.6, 0.6)``, an integer array as ``LDAUL = [ 2 -1]``, and a
    float-array MAGMOM raised from inside pymatgen. VASP reads none of the
    bracketed forms as the numbers meant (found 2026-10-21 on a run script
    that re-emitted an INCAR as ``MAGMOM = [..]``)."""
    as_lists = {"MAGMOM": [5.0, 5.0, 0.6, 0.6], "LDAUL": [2, -1], "LDAUU": [4.0, 0.0], "DIPOL": [0.5, 0.5, 0.5]}
    written = phonon_incar({tag: as_given(values) for tag, values in as_lists.items()}).get_str()

    assert written == phonon_incar(as_lists).get_str()
    assert "MAGMOM = 2*5.0 2*0.6" in written and "LDAUL = 2 -1" in written
    assert not set("[](),") & set(written)


def test_numpy_scalars_reach_the_incar_as_python_ones():
    incar = cc_static_incar({"NELECT": np.float64(127.0), "NBANDS": np.int64(96), "MAGMOM": [np.float64(0.6)] * 2})
    assert type(incar["NELECT"]) is float and type(incar["NBANDS"]) is int
    assert [type(moment) for moment in incar["MAGMOM"]] == [float, float]


def test_the_suite_refuses_any_incar_written_with_brackets_or_commas(tmp_path):
    """``conftest.py`` checks every INCAR a test writes through pymatgen,
    whichever writer built it; this is that check seen to fire, on an
    ``Incar`` built round ``inputs._merge``."""
    from pymatgen.io.vasp.inputs import Incar

    with pytest.raises(AssertionError, match=r"MAGMOM = \(1\.0, -1\.0\)"):
        Incar({"MAGMOM": (1.0, -1.0)}).write_file(tmp_path / "INCAR")
    Incar({"SYSTEM": "NFPP (x = 0.05), Ti on Fe1", "MAGMOM": [1.0, -1.0]}).write_file(tmp_path / "INCAR")


def test_force_ispin2_is_undone_by_an_exception(cdte8):
    with pytest.raises(RuntimeError):
        with force_ispin2(cdte8):
            raise RuntimeError("setup failed")
    assert "ISPIN" not in cc_static_incar()


def test_force_ispin2_keeps_a_magmom_that_was_set(cdte8):
    with force_ispin2(cdte8):
        incar = cc_static_incar({"MAGMOM": [1.0] * 8})
    assert incar["ISPIN"] == 2
    assert incar["MAGMOM"] == [1.0] * 8


def test_force_ispin2_overrides_an_explicit_ispin1_and_says_so(cdte8):
    with force_ispin2(cdte8, source="--force-ispin2"):
        with pytest.warns(UserWarning, match="--force-ispin2: overriding ISPIN=1"):
            incar = cc_static_incar({"ISPIN": 1})
    assert incar["ISPIN"] == 2
    assert incar["MAGMOM"] == [0.0] * 8


def test_force_ispin2_leaves_spin_polarised_incars_alone(cdte8):
    """Already ISPIN=2 -- hyperfine always, or because someone asked:
    their moments (or VASP's default) are deliberate, and zeroing them
    would quench the magnetism the calculation is about."""
    with force_ispin2(cdte8) as forced:
        hyperfine = nmr_hyperfine_incar([1.0, 2.0])
        asked = cc_static_incar({"ISPIN": 2})
    assert hyperfine["ISPIN"] == 2 and "MAGMOM" not in hyperfine
    assert asked["ISPIN"] == 2 and "MAGMOM" not in asked
    assert forced.applied == 0


def test_force_ispin2_leaves_a_noncollinear_incar_alone(cdte8):
    """Not an ISPIN=1 run, and its MAGMOM would need three values per
    atom, not one."""
    with force_ispin2(cdte8):
        incar = cc_static_incar({"LSORBIT": True})
    assert "ISPIN" not in incar
    assert "MAGMOM" not in incar


def test_force_ispin2_leaves_a_shielding_at_ispin1_with_a_warning(cdte8):
    """nmr_shielding_incar refuses ISPIN=2 for a physics reason, and the
    shielding is unaffected by the bug (< 0.01 ppm): left alone, said."""
    with force_ispin2(cdte8) as forced:
        with pytest.warns(UserWarning, match="leaving this LCHIMAG INCAR at ISPIN=1"):
            incar = nmr_shielding_incar(structure=cdte8)
    assert "ISPIN" not in incar
    assert forced.applied == 0


def test_force_ispin2_does_not_zero_moments_the_structure_carries(cdte8):
    magnetic = cdte8.copy()
    magnetic.add_site_property("magmom", [1.0] + [0.0] * 7)
    with force_ispin2(magnetic):
        with pytest.warns(UserWarning, match="structure carries magnetic moments"):
            incar = cc_static_incar()
    assert incar["ISPIN"] == 2
    assert "MAGMOM" not in incar


def test_force_ispin2_treats_all_zero_site_moments_as_none(cdte8):
    quiet = cdte8.copy()
    quiet.add_site_property("magmom", [0.0] * 8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with force_ispin2(quiet):
            incar = cc_static_incar()
    assert incar["MAGMOM"] == [0.0] * 8
