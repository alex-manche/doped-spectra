"""Round-trip tests of the Raman setup/parse persistence layer
(generate_raman_calculation / parse_raman_calculation / raman_manifest.yaml),
mirroring tests/test_ir.py's phonopy_disp.yaml round trip.

Builds minimal but format-correct fake vasprun.xml LEPSILON outputs by hand,
since there's no real VASP output to pin against yet -- this locks down the
manifest schema, the mode/step -> directory mapping, and that a *second*,
independent parse_raman_calculation call reproduces the same Spectrum a
caller would get by driving collect_dielectric_tensors/raman_spectrum with
the dirs mapping by hand (tests/test_raman.py).
"""

from __future__ import annotations

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

phonopy = pytest.importorskip("phonopy")
yaml = pytest.importorskip("yaml")

from doped_spectra.raman import (  # noqa: E402
    generate_raman_calculation,
    parse_raman_calculation,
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


@pytest.fixture
def small_modes(cdte):
    natoms = len(cdte)
    nmodes = 3 * natoms
    rng = np.random.default_rng(0)
    freqs = rng.uniform(50.0, 300.0, size=nmodes)
    eigendisplacements = rng.normal(scale=0.1, size=(nmodes, natoms, 3))
    return freqs, eigendisplacements


def test_generate_raman_calculation_layout(cdte, small_modes, tmp_path):
    freqs, eigendisplacements = small_modes
    info = generate_raman_calculation(
        cdte, freqs, eigendisplacements, tmp_path / "raman",
        step=0.02, mode_filter=lambda j, f: j in (0, 3),
        mode_filter_description="modes 0 and 3 only (test fixture)",
    )

    assert info["manifest_path"].exists()
    assert set(info["displacement_sets"]) == {0, 3}
    assert len(info["entries"]) == 4  # 2 modes x 2 steps

    for entry in info["entries"]:
        d = tmp_path / "raman" / entry["dir"]
        for name in ("POSCAR", "INCAR", "KPOINTS"):
            assert (d / name).exists()

    incar_text = (tmp_path / "raman" / info["entries"][0]["dir"] / "INCAR").read_text()
    assert "LEPSILON" in incar_text


def test_generate_raman_calculation_manifest_schema(cdte, small_modes, tmp_path):
    freqs, eigendisplacements = small_modes
    nmodes = len(freqs)
    info = generate_raman_calculation(
        cdte, freqs, eigendisplacements, tmp_path / "raman",
        step=0.02, mode_filter=lambda j, f: j in (0, 3),
        mode_filter_description="modes 0 and 3 only (test fixture)",
    )

    manifest = yaml.safe_load(info["manifest_path"].read_text())

    assert manifest["schema_version"] == 1
    prov = manifest["provenance"]
    assert prov["mode_filter_description"] == "modes 0 and 3 only (test fixture)"
    assert prov["step_type"] == "delta_q"
    assert prov["nominal_step"] == pytest.approx(0.02)
    assert prov["cell_volume_ang3"] == pytest.approx(cdte.volume)
    assert "normal_coordinate_convention" in prov and prov["normal_coordinate_convention"]
    assert isinstance(prov["poscar_sha256"], str) and len(prov["poscar_sha256"]) == 64
    # Default kpoints is Gamma-only 1x1x1, but the INCAR sets LEPSILON.
    assert prov["vasp_binary"] == "vasp_std"  # LEPSILON: vasp_gam refuses it (BlueBEAR job 57850579)

    # Reproducibility: every mode is accounted for, filtered ones included,
    # each with a stated (if generic, for a custom mode_filter) reason.
    assert len(manifest["mode_selection"]) == nmodes
    included = {m["index"] for m in manifest["mode_selection"] if m["included"]}
    assert included == {0, 3}
    assert all(m["reason"] for m in manifest["mode_selection"])

    assert len(manifest["entries"]) == 4
    for entry in manifest["entries"]:
        assert entry["mode_index"] in (0, 3)
        assert entry["step"] in (-0.02, 0.02)


def test_round_trip_setup_fake_vasprun_parse(cdte, small_modes, tmp_path):
    freqs, eigendisplacements = small_modes
    rng = np.random.default_rng(2)

    info = generate_raman_calculation(
        cdte, freqs, eigendisplacements, tmp_path / "raman",
        step=0.05, mode_filter=lambda j, f: j in (1, 2),
    )

    eps0 = np.eye(3) * 7.0
    d_by_mode = {}
    for j in (1, 2):
        d = rng.normal(size=(3, 3))
        d_by_mode[j] = d + d.T  # symmetric, like a physical dielectric derivative

    for entry in info["entries"]:
        d_dir = tmp_path / "raman" / entry["dir"]
        eps = eps0 + entry["step"] * d_by_mode[entry["mode_index"]]
        (d_dir / "vasprun.xml").write_text(_fake_lepsilon_vasprun(eps))

    spectrum = parse_raman_calculation(tmp_path / "raman", structure=cdte)

    assert spectrum.kind == "raman"
    assert spectrum.units == "cm-1"
    np.testing.assert_allclose(
        sorted(spectrum.positions), sorted([freqs[1], freqs[2]])
    )
    assert spectrum.metadata["mode_indices"] == [1, 2]
    assert set(spectrum.metadata["raman_tensors"]) == {1, 2}
    assert spectrum.metadata["raman_manifest_path"] == str(info["manifest_path"])

    # Cross-check against the finite-difference formula directly, same as
    # tests/test_raman.py's collect_dielectric_tensors test.
    from doped_spectra._vendored.spectroscopy.raman import (
        scalar_average_raman_activity_tensor,
    )

    for i, j in enumerate(spectrum.metadata["mode_indices"]):
        expected_tensor = (cdte.volume / (4.0 * np.pi)) * d_by_mode[j]
        np.testing.assert_allclose(
            spectrum.metadata["raman_tensors"][j], expected_tensor, rtol=1e-6
        )
        expected_scalar = scalar_average_raman_activity_tensor(expected_tensor)
        assert spectrum.intensities[i] == pytest.approx(expected_scalar, rel=1e-6)


def test_round_trip_with_lcalceps(cdte, small_modes, tmp_path):
    """--epsilon-method lcalceps: every displaced geometry gets an LCALCEPS
    INCAR, the manifest says so, and the epsilon_scf VASP writes for it is
    read back into the same Raman tensors."""
    from pymatgen.io.vasp.inputs import Incar

    freqs, eigendisplacements = small_modes
    info = generate_raman_calculation(
        cdte, freqs, eigendisplacements, tmp_path / "raman",
        step=0.05, mode_filter=lambda j, f: j == 1, epsilon_method="lcalceps",
    )
    manifest = yaml.safe_load((tmp_path / "raman" / "raman_manifest.yaml").read_text())
    assert manifest["provenance"]["epsilon_method"] == "lcalceps"

    derivative = np.diag([1.0, 2.0, 3.0])
    for entry in info["entries"]:
        d_dir = tmp_path / "raman" / entry["dir"]
        incar = Incar.from_file(d_dir / "INCAR")
        assert incar["LCALCEPS"] is True and "LEPSILON" not in incar
        eps = np.eye(3) * 7.0 + entry["step"] * derivative
        (d_dir / "vasprun.xml").write_text(
            _fake_lepsilon_vasprun(eps).replace('name="epsilon"', 'name="epsilon_scf"')
        )

    spectrum = parse_raman_calculation(tmp_path / "raman", structure=cdte)
    assert spectrum.metadata["epsilon_method"] == "lcalceps"
    np.testing.assert_allclose(
        spectrum.metadata["raman_tensors"][1], cdte.volume / (4.0 * np.pi) * derivative, rtol=1e-6
    )


def test_a_manifest_without_epsilon_method_was_lepsilon(cdte, small_modes, tmp_path):
    freqs, eigendisplacements = small_modes
    info = generate_raman_calculation(
        cdte, freqs, eigendisplacements, tmp_path / "raman", step=0.05,
        mode_filter=lambda j, f: j == 1,
    )
    path = tmp_path / "raman" / "raman_manifest.yaml"
    manifest = yaml.safe_load(path.read_text())
    assert manifest["provenance"].pop("epsilon_method") == "lepsilon"
    path.write_text(yaml.safe_dump(manifest, sort_keys=False))
    for entry in info["entries"]:
        eps = np.eye(3) * 7.0 + entry["step"] * np.eye(3)
        (tmp_path / "raman" / entry["dir"] / "vasprun.xml").write_text(_fake_lepsilon_vasprun(eps))
    assert parse_raman_calculation(tmp_path / "raman").metadata["epsilon_method"] == "lepsilon"


def test_round_trip_matches_manual_dirs(cdte, small_modes, tmp_path):
    # parse_raman_calculation must reproduce exactly what a caller driving
    # collect_dielectric_tensors/raman_spectrum by hand (tests/test_raman.py)
    # would get -- the manifest is a bookkeeping convenience, not a
    # different code path.
    from doped_spectra.raman import raman_spectrum

    freqs, eigendisplacements = small_modes
    rng = np.random.default_rng(3)

    info = generate_raman_calculation(
        cdte, freqs, eigendisplacements, tmp_path / "raman",
        step=0.03, mode_filter=lambda j, f: j == 0,
    )
    d = rng.normal(size=(3, 3))
    d = d + d.T
    eps0 = np.eye(3) * 6.0

    for entry in info["entries"]:
        d_dir = tmp_path / "raman" / entry["dir"]
        (d_dir / "vasprun.xml").write_text(
            _fake_lepsilon_vasprun(eps0 + entry["step"] * d)
        )

    via_manifest = parse_raman_calculation(tmp_path / "raman")

    manual_dirs = {
        0: {
            entry["step"]: tmp_path / "raman" / entry["dir"]
            for entry in info["entries"]
        }
    }
    via_manual = raman_spectrum(
        cdte.volume, {0: {"frequency_cm1": float(freqs[0])}}, manual_dirs
    )

    np.testing.assert_allclose(via_manifest.positions, via_manual.positions)
    np.testing.assert_allclose(via_manifest.intensities, via_manual.intensities)


def test_parse_raman_calculation_missing_manifest_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_raman_calculation(tmp_path / "does_not_exist")


def test_parse_raman_calculation_bad_schema_version_raises(tmp_path):
    root = tmp_path / "raman"
    root.mkdir()
    (root / "raman_manifest.yaml").write_text(
        yaml.safe_dump({"schema_version": 999, "provenance": {}, "entries": []})
    )
    with pytest.raises(ValueError, match="schema_version"):
        parse_raman_calculation(root)


def test_parse_raman_calculation_warns_on_structure_mismatch(
    cdte, small_modes, tmp_path
):
    freqs, eigendisplacements = small_modes
    info = generate_raman_calculation(
        cdte, freqs, eigendisplacements, tmp_path / "raman",
        step=0.02, mode_filter=lambda j, f: j == 0,
    )
    for entry in info["entries"]:
        d_dir = tmp_path / "raman" / entry["dir"]
        (d_dir / "vasprun.xml").write_text(_fake_lepsilon_vasprun(np.eye(3) * 7.0))

    other_structure = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.00), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    with pytest.warns(UserWarning, match="does not match"):
        parse_raman_calculation(tmp_path / "raman", structure=other_structure)
