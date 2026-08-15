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

import warnings

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

phonopy = pytest.importorskip("phonopy")

from doped_spectroscopy.raman import (  # noqa: E402
    character_filter,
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


# ---------------------------------------------------------------------------
# THz-vs-cm^-1 unit sanity check (a real, observed failure mode: forgetting
# to convert Phonopy's native THz to cm^-1 before calling
# generate_raman_displacements/character_filter silently retains zero
# modes, with no error -- see phonons._warn_if_looks_like_thz)
# ---------------------------------------------------------------------------


def test_generate_raman_displacements_warns_on_thz_like_frequencies(cdte):
    natoms = len(cdte)
    nmodes = 3 * natoms
    rng = np.random.default_rng(0)
    # Typical solid: Gamma-point frequencies span ~0-8 THz -- exactly what
    # forgetting phonons.THZ_TO_CM1 looks like when mislabelled as cm^-1.
    freqs_thz_mislabelled = rng.uniform(1.0, 8.0, nmodes)
    eigendisplacements = rng.normal(size=(nmodes, natoms, 3))

    with pytest.warns(UserWarning, match="THz"):
        result = generate_raman_displacements(
            cdte, freqs_thz_mislabelled, eigendisplacements,
            mode_filter=lambda j, f: 50.0 <= f <= 600.0,
        )
    # The actual silent-failure symptom this warning exists to explain:
    # every mode rejected, with no error.
    assert len(result) == 0


def test_generate_raman_displacements_no_thz_warning_for_real_cm1(cdte):
    natoms = len(cdte)
    nmodes = 3 * natoms
    rng = np.random.default_rng(1)
    freqs_cm1 = rng.uniform(50.0, 300.0, nmodes)  # genuine cm^-1 range
    eigendisplacements = rng.normal(size=(nmodes, natoms, 3))

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        generate_raman_displacements(cdte, freqs_cm1, eigendisplacements)  # must not warn/raise


# ---------------------------------------------------------------------------
# character_filter -- the natural mode_filter for this module (see the
# module docstring's real v_Cd Te-Te dimer motivation)
# ---------------------------------------------------------------------------


@pytest.fixture
def dimer_cell():
    # A 3-atom cell mimicking "a dimer plus one bystander atom" -- Te-Te
    # 2.0 Ang apart along x, Cd elsewhere. Not a physically relaxed defect
    # cell, just enough geometry for stretch/bend to be well-defined.
    lattice = Lattice.cubic(10.0)
    return Structure(
        lattice, ["Te", "Te", "Cd"],
        [[0.4, 0.5, 0.5], [0.6, 0.5, 0.5], [0.0, 0.0, 0.0]],
    )


def test_character_filter_selects_by_weight(dimer_cell):
    natoms = len(dimer_cell)
    on_pair = np.zeros((natoms, 3))
    on_pair[0] = [1.0, 0.0, 0.0]  # entirely on atom 0 (in the pair)
    off_pair = np.zeros((natoms, 3))
    off_pair[2] = [1.0, 0.0, 0.0]  # entirely on atom 2 (not in the pair)
    eigendisplacements = np.stack([off_pair, on_pair])
    freqs = np.array([100.0, 100.0])

    mode_filter = character_filter(eigendisplacements, dimer_cell, [0, 1], min_weight=0.5)
    assert mode_filter(0, freqs[0]) is False
    assert mode_filter(1, freqs[1]) is True


def test_character_filter_selects_by_stretch(dimer_cell):
    natoms = len(dimer_cell)
    stretch = np.zeros((natoms, 3))
    stretch[0] = [1.0, 0.0, 0.0]
    stretch[1] = [-1.0, 0.0, 0.0]
    bend = np.zeros((natoms, 3))
    bend[0] = [0.0, 1.0, 0.0]
    bend[1] = [0.0, -1.0, 0.0]
    eigendisplacements = np.stack([bend, stretch])

    mode_filter = character_filter(eigendisplacements, dimer_cell, [0, 1], min_stretch=0.9)
    assert mode_filter(0, 100.0) is False  # pure bend
    assert mode_filter(1, 100.0) is True  # pure stretch


def test_character_filter_drops_non_positive_frequency(dimer_cell):
    natoms = len(dimer_cell)
    stretch = np.zeros((natoms, 3))
    stretch[0] = [1.0, 0.0, 0.0]
    stretch[1] = [-1.0, 0.0, 0.0]
    eigendisplacements = np.stack([stretch])

    mode_filter = character_filter(eigendisplacements, dimer_cell, [0, 1])
    assert mode_filter(0, -5.0) is False  # would otherwise pass (weight/stretch both high)
    assert mode_filter(0, 5.0) is True


def test_character_filter_freq_range(dimer_cell):
    natoms = len(dimer_cell)
    stretch = np.zeros((natoms, 3))
    stretch[0] = [1.0, 0.0, 0.0]
    stretch[1] = [-1.0, 0.0, 0.0]
    eigendisplacements = np.stack([stretch])

    mode_filter = character_filter(eigendisplacements, dimer_cell, [0, 1], freq_range=(50.0, 200.0))
    assert mode_filter(0, 30.0) is False  # below the window
    assert mode_filter(0, 100.0) is True  # inside the window
    assert mode_filter(0, 300.0) is False  # above the window


def test_character_filter_min_stretch_requires_pair(dimer_cell):
    eigendisplacements = np.zeros((1, len(dimer_cell), 3))
    with pytest.raises(ValueError, match="pair"):
        character_filter(eigendisplacements, dimer_cell, [0], min_stretch=0.5)


def test_character_filter_integrates_with_generate_raman_displacements(dimer_cell):
    natoms = len(dimer_cell)
    stretch = np.zeros((natoms, 3))
    stretch[0] = [1.0, 0.0, 0.0]
    stretch[1] = [-1.0, 0.0, 0.0]
    bend = np.zeros((natoms, 3))
    bend[0] = [0.0, 1.0, 0.0]
    bend[1] = [0.0, -1.0, 0.0]
    translation = np.full((natoms, 3), 0.3)
    eigendisplacements = np.stack([stretch, bend, translation])
    freqs = np.array([150.0, 160.0, 0.5])  # translation deliberately near-acoustic but positive

    mode_filter = character_filter(
        eigendisplacements, dimer_cell, [0, 1], min_weight=0.3, min_stretch=0.9,
    )
    result = generate_raman_displacements(
        dimer_cell, freqs, eigendisplacements, mode_filter=mode_filter
    )
    # Only the pure-stretch mode passes: bend fails min_stretch (stretch=0),
    # translation also fails min_stretch (stretch=0 in the degenerate
    # no-relative-motion case -- see mode_character's docstring -- even
    # though its weight alone would pass min_weight).
    assert set(result) == {0}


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
