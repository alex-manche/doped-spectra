"""MACE models on TurboMACE (backends/turbomace.py) and the switch back to mace-torch (MACE_BACKEND=torch).

The engine choice and the refusals need neither engine. The comparison with mace-torch needs mace-torch,
TurboMACE and MACE-MPA-0's weights already in mace-torch's cache (no download in the suite), and skips without them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from doped_spectra.backends import turbomace


def test_turbomace_is_the_default_engine_and_torch_switches_back(monkeypatch):
    monkeypatch.delenv("MACE_BACKEND", raising=False)
    assert turbomace.engine() == "turbomace"
    monkeypatch.setenv("MACE_BACKEND", "torch")
    assert turbomace.engine() == "torch"
    monkeypatch.setenv("MACE_BACKEND", "cueq")
    with pytest.raises(ValueError, match="'turbomace' \\(the default\\) or 'torch'"):
        turbomace.engine()


def test_a_missing_turbomace_is_an_error_that_names_the_way_back(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "turbomace", None)  # import turbomace -> ImportError
    weights = tmp_path / "fine-tuned.model"
    weights.write_bytes(b"not read: TurboMACE is checked first")
    with pytest.raises(ImportError, match="MACE_BACKEND=torch"):
        turbomace.calculator(weights, "cpu", "float64", None)


def test_only_float64_and_float32_map_to_a_precision(tmp_path):
    with pytest.raises(ValueError, match="float64 or float32"):
        turbomace.calculator(tmp_path / "x.model", "cpu", "float16", None)


def _mpa0_checkpoint() -> Path:
    pytest.importorskip("mace")
    pytest.importorskip("turbomace")
    path = Path.home() / ".cache" / "mace" / "macempa0mediummodel"
    if not path.is_file():
        pytest.skip("MACE-MPA-0 medium is not in mace-torch's cache (the suite does not download it)")
    return path


def test_turbomace_gives_mace_torchs_forces_and_records_the_engine(monkeypatch, tmp_path):
    path = _mpa0_checkpoint()
    from ase.build import bulk

    from doped_spectra.backends.mlip import load_model

    monkeypatch.setenv("TURBOMACE_CACHE", str(tmp_path))
    atoms = bulk("MgO", "rocksalt", a=4.25, cubic=True) * (2, 2, 2)
    atoms.rattle(0.05, seed=3)
    results = {}
    for name in ("torch", "turbomace"):
        monkeypatch.setenv("MACE_BACKEND", name)
        calculator, record = load_model(str(path))
        probe = atoms.copy()
        probe.calc = calculator
        results[name] = (probe.get_potential_energy(), probe.get_forces(), record)
    (e0, f0, r0), (e1, f1, r1) = results["torch"], results["turbomace"]
    assert abs(e1 - e0) / len(atoms) < 1e-6
    np.testing.assert_allclose(f1, f0, atol=1e-5)
    assert r0["engine"] == "mace-torch" and r1["engine"] == "turbomace"
    assert r1["tmace_file"].endswith(".tmace") and Path(r1["tmace_file"]).parent == tmp_path
    assert r0["weights_sha256"] == r1["weights_sha256"]
    # a second load reuses the export
    load_model(str(path))
    assert len(list(tmp_path.glob("*.tmace"))) == 1
