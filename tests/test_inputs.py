"""Direct tests of doped_spectroscopy.inputs's INCAR builders -- currently
just the NCORE=1 PEAD constraint on born_charges_incar/raman_dielectric_incar
(everything else is exercised indirectly via ir.py/raman.py/nmr.py's own
generate_*_calculation tests).
"""

from __future__ import annotations

import pytest

from doped_spectroscopy.inputs import born_charges_incar, raman_dielectric_incar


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
