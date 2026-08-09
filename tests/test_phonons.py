"""phonons.py now holds only generic Phonopy<->pymatgen utilities (the
workflow it used to contain -- PhononWorkflow -- was a duplicate of
ir.py's generate_ir_calculation/parse_force_sets/gamma_point_ir_spectrum
and was removed; see ir.py for that coverage).
"""

from __future__ import annotations

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

phonopy = pytest.importorskip("phonopy")

from doped_spectroscopy.phonons import (  # noqa: E402
    THZ_TO_CM1,
    phonopy_to_pmg,
    pmg_to_phonopy,
)


@pytest.fixture
def cdte():
    return Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )


def test_pmg_phonopy_roundtrip(cdte):
    atoms = pmg_to_phonopy(cdte)
    assert [s for s in atoms.symbols] == [s.specie.symbol for s in cdte]
    np.testing.assert_allclose(atoms.cell, cdte.lattice.matrix)
    np.testing.assert_allclose(atoms.scaled_positions, cdte.frac_coords, atol=1e-10)

    back = phonopy_to_pmg(atoms)
    assert len(back) == len(cdte)
    assert [s.specie.symbol for s in back] == [s.specie.symbol for s in cdte]
    np.testing.assert_allclose(back.lattice.matrix, cdte.lattice.matrix)


def test_thz_to_cm1_matches_phonopy():
    # Guards against the hardcoded literal in phonons.py drifting from
    # Phonopy's own physical-constants registry.
    from phonopy.physical_units import get_physical_units

    assert THZ_TO_CM1 == pytest.approx(get_physical_units().THzToCm, rel=1e-12)
