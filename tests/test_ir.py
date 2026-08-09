"""Round-trip test of the setup_ir.py / parse_ir.py Phonopy plumbing.

Builds minimal but format-correct fake ``vasprun.xml`` files (forces-only /
LEPSILON) by hand, since we have no real VASP output to pin against yet —
this at least locks down directory layout, ordering between
generate_ir_calculation and parse_force_sets, and the array shapes/units fed
into ir_spectrum_from_arrays.
"""

from __future__ import annotations

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

phonopy = pytest.importorskip("phonopy")

from doped_spectroscopy.ir import (  # noqa: E402
    gamma_point_ir_spectrum,
    generate_ir_calculation,
    parse_born_charges,
    parse_force_sets,
)


def _fake_forces_vasprun(forces: np.ndarray, positions: np.ndarray, version="6.4.0") -> str:
    lines = ['<?xml version="1.0" encoding="ISO-8859-1"?>', "<modeling>"]
    lines.append(f'<generator><i type="string" name="version">{version}</i></generator>')
    lines.append("<calculation>")
    lines.append("<structure>")
    lines.append('<varray name="positions">')
    lines += [f"<v> {p[0]:.8f} {p[1]:.8f} {p[2]:.8f} </v>" for p in positions]
    lines.append("</varray>")
    lines.append("</structure>")
    lines.append('<varray name="forces">')
    lines += [f"<v> {f[0]:.8f} {f[1]:.8f} {f[2]:.8f} </v>" for f in forces]
    lines.append("</varray>")
    lines.append("<energy>")
    lines.append('<i name="e_fr_energy"> -1.0 </i>')
    lines.append('<i name="e_wo_entrp"> -1.0 </i>')
    lines.append('<i name="e_0_energy"> -1.0 </i>')
    lines.append("</energy>")
    lines.append("</calculation></modeling>")
    return "\n".join(lines)


def _fake_lepsilon_vasprun(born: np.ndarray, epsilon: np.ndarray, version="6.4.0") -> str:
    lines = ['<?xml version="1.0" encoding="ISO-8859-1"?>', "<modeling>"]
    lines.append(f'<generator><i type="string" name="version">{version}</i></generator>')
    lines.append("<calculation>")
    lines.append('<varray name="epsilon">')
    lines += [f"<v> {r[0]:.8f} {r[1]:.8f} {r[2]:.8f} </v>" for r in epsilon]
    lines.append("</varray>")
    lines.append('<array name="born_charges">')
    for atom in born:
        lines.append("<set>")
        lines += [f"<v> {r[0]:.8f} {r[1]:.8f} {r[2]:.8f} </v>" for r in atom]
        lines.append("</set>")
    lines.append("</array>")
    lines.append("</calculation></modeling>")
    return "\n".join(lines)


@pytest.fixture
def cdte():
    return Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )


def test_generate_ir_calculation_layout(cdte, tmp_path):
    info = generate_ir_calculation(cdte, tmp_path / "ir", distance=0.01)

    assert info["phonopy_yaml"].exists()
    assert len(info["displacement_dirs"]) == len(info["phonon"].supercells_with_displacements)
    for d in info["displacement_dirs"]:
        for name in ("POSCAR", "INCAR", "KPOINTS"):
            assert (d / name).exists()
    for name in ("POSCAR", "INCAR", "KPOINTS"):
        assert (info["born_charges_dir"] / name).exists()

    incar_text = (info["displacement_dirs"][0] / "INCAR").read_text()
    assert "IBRION = -1" in incar_text
    born_incar_text = (info["born_charges_dir"] / "INCAR").read_text()
    assert "LEPSILON" in born_incar_text


def test_parse_force_sets_missing_dirs_raises(cdte, tmp_path):
    generate_ir_calculation(cdte, tmp_path / "ir", distance=0.01)
    with pytest.raises(FileNotFoundError):
        parse_force_sets(tmp_path / "ir")  # no vasprun.xml written yet


def test_full_round_trip(cdte, tmp_path):
    rng = np.random.default_rng(0)
    out = tmp_path / "ir"
    info = generate_ir_calculation(cdte, out, distance=0.01)
    natoms = len(cdte)

    for d in info["displacement_dirs"]:
        forces = rng.normal(scale=0.02, size=(natoms, 3))
        (d / "vasprun.xml").write_text(_fake_forces_vasprun(forces, cdte.frac_coords))

    phonon = parse_force_sets(out)
    assert phonon.force_constants.shape == (natoms, natoms, 3, 3)
    assert (out / "FORCE_SETS").exists()

    born = rng.normal(scale=0.5, size=(natoms, 3, 3))
    born -= born.mean(axis=0, keepdims=True)  # roughly obey the acoustic sum rule
    epsilon = np.eye(3) * 7.0
    (info["born_charges_dir"] / "vasprun.xml").write_text(
        _fake_lepsilon_vasprun(born, epsilon)
    )

    born_parsed, epsilon_parsed = parse_born_charges(out)
    assert born_parsed.shape == (natoms, 3, 3)
    # atol only: the fake vasprun.xml above round-trips through "%.8f" text,
    # same precision VASP itself writes, so bit-exact equality isn't expected.
    np.testing.assert_allclose(born_parsed, born, atol=1e-7)
    np.testing.assert_allclose(epsilon_parsed, epsilon, atol=1e-7)

    spectrum = gamma_point_ir_spectrum(out, drop_below_cm1=-1e9)
    assert spectrum.kind == "ir"
    assert spectrum.units == "cm-1"
    assert len(spectrum.positions) == 3 * natoms
    assert np.all(np.isfinite(spectrum.intensities))
    assert spectrum.metadata["n_displacement_calcs"] == len(info["displacement_dirs"])
    assert spectrum.metadata["nac"] is False


def _write_fake_displacement_forces(info, natoms, frac_coords, rng, scale=0.02):
    for d in info["displacement_dirs"]:
        forces = rng.normal(scale=scale, size=(natoms, 3))
        (d / "vasprun.xml").write_text(_fake_forces_vasprun(forces, frac_coords))


def test_parse_force_sets_symmetrizes_force_constants(cdte, tmp_path):
    # Random (unphysical) forces have no reason to obey the acoustic sum
    # rule on their own; symmetrize_force_constants() must enforce it.
    rng = np.random.default_rng(1)
    out = tmp_path / "ir"
    info = generate_ir_calculation(cdte, out, distance=0.01)
    _write_fake_displacement_forces(info, len(cdte), cdte.frac_coords, rng)

    phonon = parse_force_sets(out)
    residual = np.abs(phonon.force_constants.sum(axis=1)).max()
    assert residual < 1e-6


def test_parse_force_sets_warns_on_imaginary_modes(cdte, tmp_path):
    # These random forces don't come from any real potential, so the
    # resulting force constants are unphysical and reliably produce modes
    # well past -20 cm^-1 -- exactly the case the warning exists for.
    rng = np.random.default_rng(1)
    out = tmp_path / "ir"
    info = generate_ir_calculation(cdte, out, distance=0.01)
    _write_fake_displacement_forces(info, len(cdte), cdte.frac_coords, rng)

    with pytest.warns(UserWarning, match=r"below -20 cm\^-1"):
        parse_force_sets(out)


def test_nac_matches_no_nac_at_bare_gamma(cdte, tmp_path):
    # See gamma_point_ir_spectrum's docstring: without a propagation
    # direction, Phonopy falls back to the non-NAC (TO-like) result right
    # at q=[0,0,0] regardless of nac_params, so nac=True must reproduce the
    # nac=False frequencies here.
    rng = np.random.default_rng(2)
    out = tmp_path / "ir"
    info = generate_ir_calculation(cdte, out, distance=0.01)
    natoms = len(cdte)
    _write_fake_displacement_forces(info, natoms, cdte.frac_coords, rng)

    born = rng.normal(scale=0.5, size=(natoms, 3, 3))
    born -= born.mean(axis=0, keepdims=True)
    epsilon = np.eye(3) * 7.0
    (info["born_charges_dir"] / "vasprun.xml").write_text(
        _fake_lepsilon_vasprun(born, epsilon)
    )

    with pytest.warns(UserWarning):
        spec_no_nac = gamma_point_ir_spectrum(out, drop_below_cm1=-1e9, nac=False)
    with pytest.warns(UserWarning):
        spec_nac = gamma_point_ir_spectrum(out, drop_below_cm1=-1e9, nac=True)

    # atol, not rtol: one acoustic mode sits at ~1e-6 cm^-1 in both cases
    # (should be exactly 0), where float noise from going through the NAC
    # code path at all -- even though it evaluates to a no-op here -- swamps
    # any relative comparison without being physically meaningful.
    np.testing.assert_allclose(spec_no_nac.positions, spec_nac.positions, atol=1e-3)
    assert spec_no_nac.metadata["nac"] is False
    assert spec_nac.metadata["nac"] is True
