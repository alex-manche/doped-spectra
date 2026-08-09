"""Tests of doped_spectroscopy.raman, the wrappers around the vendored
Phonopy-Spectroscopy maths (see tests/test_vendored_spectroscopy.py for
tests of the vendored code directly).

Like tests/test_ir.py, builds minimal but format-correct fake vasprun.xml
LEPSILON outputs by hand, since there's no real VASP output to pin against
yet -- this locks down the directory-mapping contract between
generate_raman_displacements/collect_dielectric_tensors/raman_spectrum and
the array shapes/values fed through them.
"""

from __future__ import annotations

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

phonopy = pytest.importorskip("phonopy")

from doped_spectroscopy.raman import (  # noqa: E402
    collect_dielectric_tensors,
    generate_raman_displacements,
    raman_spectrum,
)


def _fake_lepsilon_vasprun(epsilon: np.ndarray, version: str = "6.4.0") -> str:
    lines = ['<?xml version="1.0" encoding="ISO-8859-1"?>', "<modeling>"]
    lines.append(f'<generator><i type="string" name="version">{version}</i></generator>')
    lines.append("<calculation>")
    lines.append('<varray name="epsilon">')
    lines += [f"<v> {r[0]:.8f} {r[1]:.8f} {r[2]:.8f} </v>" for r in epsilon]
    lines.append("</varray>")
    lines.append("</calculation></modeling>")
    return "\n".join(lines)


@pytest.fixture
def cdte():
    return Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )


def test_generate_raman_displacements_default_filter(cdte):
    natoms = len(cdte)
    nmodes = 3 * natoms
    rng = np.random.default_rng(0)

    # One acoustic-like (freq <= 0) mode and the rest positive, so the
    # default mode_filter (freq_cm1 > 0) should drop exactly one mode.
    freqs = rng.uniform(50.0, 300.0, size=nmodes)
    freqs[0] = -1.0
    eigendisplacements = rng.normal(size=(nmodes, natoms, 3))

    result = generate_raman_displacements(cdte, freqs, eigendisplacements, step=0.01)

    assert 0 not in result
    assert set(result) == set(range(1, nmodes))
    for j, entry in result.items():
        assert entry["frequency_cm1"] == pytest.approx(freqs[j])
        assert entry["q_steps"] == [-0.01, 0.01]
        assert len(entry["structures"]) == 2
        assert len(entry["structures"][0]) == natoms


def test_generate_raman_displacements_mode_filter(cdte):
    natoms = len(cdte)
    nmodes = 3 * natoms
    freqs = np.linspace(-10.0, 300.0, nmodes)
    eigendisplacements = np.zeros((nmodes, natoms, 3))
    eigendisplacements[:, 0, 0] = 1.0

    # Restrict to a frequency window via mode_filter, overriding the
    # default "freq > 0" behaviour.
    result = generate_raman_displacements(
        cdte,
        freqs,
        eigendisplacements,
        step=0.02,
        mode_filter=lambda j, f: 100.0 <= f <= 200.0,
    )

    assert set(result) == {j for j, f in enumerate(freqs) if 100.0 <= f <= 200.0}
    assert len(result) > 0


def test_collect_dielectric_tensors_finite_difference(cdte, tmp_path):
    d = np.diag([1.0, 2.0, 3.0])
    eps0 = np.eye(3) * 7.0
    step = 0.05

    dirs = {}
    for q in (-step, step):
        d_dir = tmp_path / f"q_{q:+.3f}"
        d_dir.mkdir()
        (d_dir / "vasprun.xml").write_text(_fake_lepsilon_vasprun(eps0 + q * d))
        dirs[q] = d_dir

    tensor = collect_dielectric_tensors(dirs, cdte.volume)
    expected = (cdte.volume / (4.0 * np.pi)) * d
    np.testing.assert_allclose(tensor, expected, rtol=1e-6)


def test_raman_spectrum_end_to_end(cdte, tmp_path):
    natoms = len(cdte)
    nmodes = 3 * natoms
    rng = np.random.default_rng(1)

    freqs = rng.uniform(50.0, 300.0, size=nmodes)
    eigendisplacements = rng.normal(scale=0.1, size=(nmodes, natoms, 3))

    displacement_sets = generate_raman_displacements(
        cdte, freqs, eigendisplacements, step=0.05,
        mode_filter=lambda j, f: j < 2,  # keep it small/fast
    )
    assert set(displacement_sets) == {0, 1}

    eps0 = np.eye(3) * 7.0
    dirs = {}
    for j, entry in displacement_sets.items():
        d = rng.normal(size=(3, 3))
        d = d + d.T  # symmetric, like a physical dielectric-tensor derivative
        mode_dirs = {}
        for q in entry["q_steps"]:
            d_dir = tmp_path / f"mode-{j}" / f"q_{q:+.4f}"
            d_dir.mkdir(parents=True)
            (d_dir / "vasprun.xml").write_text(_fake_lepsilon_vasprun(eps0 + q * d))
            mode_dirs[q] = d_dir
        dirs[j] = mode_dirs

    spectrum = raman_spectrum(cdte.volume, displacement_sets, dirs)

    assert spectrum.kind == "raman"
    assert spectrum.units == "cm-1"
    assert len(spectrum.positions) == 2
    assert np.all(np.isfinite(spectrum.intensities))
    assert spectrum.metadata["technique"] == "Raman"
    assert set(spectrum.metadata["raman_tensors"]) == {0, 1}
    for tensor in spectrum.metadata["raman_tensors"].values():
        assert np.shape(tensor) == (3, 3)


def test_collect_dielectric_tensors_missing_vasprun_raises(cdte, tmp_path):
    d_dir = tmp_path / "only_one"
    d_dir.mkdir()
    (d_dir / "vasprun.xml").write_text(_fake_lepsilon_vasprun(np.eye(3) * 7.0))

    with pytest.raises(FileNotFoundError):
        collect_dielectric_tensors(
            {-0.01: d_dir, 0.01: tmp_path / "missing"}, cdte.volume
        )
