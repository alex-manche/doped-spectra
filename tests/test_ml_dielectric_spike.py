"""scripts/ml_dielectric_spike/compare.py on a stand-in for a field-aware
model: an ASE calculator whose Born charges are DFT's and whose
susceptibility is a bond-polarisability model's, so every number it
compares has a known answer."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("phonopy")
pytest.importorskip("ase")

from ase.calculators.calculator import Calculator, all_changes  # noqa: E402
from pymatgen.io.ase import AseAtomsAdaptor  # noqa: E402

from _harmonic import finish_runs  # noqa: E402
from test_atomic_raman import _model, _primitive, _springs  # noqa: E402

from doped_spectra import ir  # noqa: E402

SCRIPT = Path(__file__).parents[1] / "scripts" / "ml_dielectric_spike" / "compare.py"


def _script():
    spec = importlib.util.spec_from_file_location("ml_dielectric_compare", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FieldStub(Calculator):
    """``becs`` and ``polarizability`` as MACE-Field's calculator names
    them: DFT's Z* and eps for the 64-atom bulk cell, and a bond model's
    eps for the primitive cell, scaled by ``scale``."""

    implemented_properties = ["energy", "becs", "polarizability"]

    def __init__(self, scale: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.scale = scale
        self.prim = _primitive()
        self.model = _model(self.prim)
        self.bulk_z, self.bulk_eps = ir.parse_born_charges(Path(__file__).parent / "data" / "CdTe_bulk_IR")

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        structure = AseAtomsAdaptor.get_structure(self.atoms)
        if len(structure) == 64:
            becs, eps = self.bulk_z, self.bulk_eps
        else:
            becs, eps = np.zeros((len(structure), 3, 3)), np.eye(3) + self.scale * (self.model.epsilon(structure) - np.eye(3))
        self.results = {"energy": 0.0, "becs": becs, "polarizability": (eps - np.eye(3)) * 0.0055263}


@pytest.fixture(scope="module")
def bulk_eps(tmp_path_factory):
    prim = _primitive()
    out = tmp_path_factory.mktemp("prim") / "ir"
    info = ir.generate_ir_calculation(prim, out, with_epsilon=True)
    finish_runs(info["displacement_dirs"], prim, _springs(prim), _model(prim))
    return out


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_model_that_is_dft_compares_to_nothing(bulk_eps):
    result = _script().compare(FieldStub(), bulk_eps=bulk_eps)
    born = result["bulk_born"]
    assert born["z_star_largest_error_e"] < 1e-12 and born["eps_inf"]["relative"] < 1e-5
    assert born["z_star_mean_trace"]["Cd"]["model"] == pytest.approx(2.335, abs=1e-3)
    raman = result["bulk_raman"]
    assert raman["atoms"] == [0, 1] and raman["relative_error_largest"] < 1e-3
    assert result["skipped"] == ["v_Cd(0) Born charges (--defect-born)", "v_Cd(0) atomic Raman tensors (--defect-eps)"]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_model_ten_per_cent_off_is_ten_per_cent_off(bulk_eps):
    result = _script().compare(FieldStub(scale=1.1), bulk_eps=bulk_eps)
    assert result["bulk_raman"]["relative_error_median"] == pytest.approx(0.1, rel=1e-2)
