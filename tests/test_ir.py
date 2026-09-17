"""Round-trip test of the setup_ir.py / parse_ir.py Phonopy plumbing.

Builds minimal but format-correct fake ``vasprun.xml`` files (forces-only /
LEPSILON) by hand -- this locks down directory layout, ordering between
generate_ir_calculation and parse_force_sets, and the array shapes/units fed
into ir_spectrum_from_arrays, independent of any real output.

The Born-charges/spectrum *values* are separately pinned against a real
VASP 6.6.0 CdTe bulk (64 atoms) IR calculation under
``tests/data/CdTe_bulk_IR/`` (Phonopy displacements + LEPSILON) -- see
``test_pin_against_real_outcar`` below and ``tests/data/README.md`` for
provenance. That real fixture is also what drove ``parse_born_charges``
gaining an OUTCAR fallback (``pymatgen.io.vasp.outputs.Outcar.
read_lepsilon()``): the fixture ships only an ``OUTCAR`` for the
born_charges step, not a ``vasprun.xml``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

phonopy = pytest.importorskip("phonopy")
yaml = pytest.importorskip("yaml")

from doped_spectra.ir import (  # noqa: E402
    born_charge_sum,
    gamma_point_ir_spectrum,
    generate_ir_calculation,
    parse_born_charges,
    parse_force_sets,
)

# The metadata gamma_point_ir_spectrum writes on its own, with no donor
# involved. Asserted as an *exact* set wherever it appears below: the
# born_from work added keys, and the thing worth locking is that none of
# them leak onto the default path (the born_from-only keys are checked
# separately, in test_born_from_metadata_records_donor_and_hashes).
_BASE_METADATA_KEYS = {
    "technique",
    "n_displacement_calcs",
    "epsilon_electronic",
    "born_charge_sum",
    "nac",
}

_REAL_IR_DIR = Path(__file__).parent / "data" / "CdTe_bulk_IR"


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

    assert info["manifest_path"].exists()
    manifest = yaml.safe_load(info["manifest_path"].read_text())
    assert manifest["schema_version"] == 1
    # Default kpoints is Gamma-only 1x1x1 -> vasp_gam for both steps (see
    # vasp_binary.py).
    assert manifest["provenance"]["displacements_vasp_binary"] == "vasp_gam"
    assert manifest["provenance"]["born_charges_vasp_binary"] == "vasp_gam"


def test_generate_ir_calculation_accepts_potcar_already_at_born_dir(cdte, tmp_path):
    """Regression test: generate_ir_calculation copies potcar_path into
    every displacement dir *and* born_charges_dir -- if the caller already
    placed the POTCAR at born_charges/POTCAR (e.g. having prepared that
    directory by hand before calling), potcar_path and that destination
    resolve to the same file, which used to raise shutil.SameFileError on
    the born_charges copy specifically (the displacement-dir copies were
    always fine, different destinations) -- see doped_spectra._files.
    copy_potcar_if_needed, now used at both call sites in ir.py."""
    out = tmp_path / "ir"
    born_dir = out / "born_charges"
    born_dir.mkdir(parents=True)
    potcar_path = born_dir / "POTCAR"
    potcar_path.write_text("fake potcar content")

    info = generate_ir_calculation(cdte, out, distance=0.01, potcar_path=potcar_path)

    assert (info["born_charges_dir"] / "POTCAR").read_text() == "fake potcar content"
    for d in info["displacement_dirs"]:
        assert (d / "POTCAR").read_text() == "fake potcar content"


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
    assert set(spectrum.metadata) == _BASE_METADATA_KEYS
    # The fake Born charges above were recentred, so the sum rule holds --
    # to the "%.8f" the fake vasprun.xml round-trips through, same reason
    # the born/epsilon comparisons above are atol-only.
    assert spectrum.metadata["born_charge_sum"] == pytest.approx(0.0, abs=1e-7)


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


# ---------------------------------------------------------------------------
# Real-output pin-down: VASP 6.6.0, CdTe bulk, 64 atoms (2x2x2 of the
# 8-atom conventional cubic cell) -- see tests/data/README.md for full
# provenance (INCAR tags, VASP version, date).
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _REAL_IR_DIR.exists(), reason=f"{_REAL_IR_DIR} not present")
def test_pin_against_real_outcar(tmp_path):
    """Force constants from 2 real displacement ``vasprun.xml``s + Born
    charges/dielectric tensor from a real ``born_charges/OUTCAR`` (no
    ``vasprun.xml`` for that step -- exercises ``parse_born_charges``'s
    OUTCAR fallback, see the module docstring), reproducing:

    - Z*(Cd) = +2.335 (diagonal, isotropic) -- and, by charge neutrality
      in this binary compound, Z*(Te) = -2.335 (not separately asserted by
      the user's spec, but checked here since it's free and a useful
      consistency check).
    - eps_inf = 8.72 (diagonal, isotropic).
    - Exactly one triply-degenerate IR-active mode at 139.3 cm^-1
      (intensity 2.92) -- the zinc-blende T2 selection rule: every other
      Gamma-point mode of this 2x2x2-folded 64-atom supercell (zone-
      boundary phonons of the primitive 2-atom cell, folded back to
      Gamma) stays exactly IR-silent, since band-folding alone does not
      by itself break the selection rule that keeps them dark.
    - 189 modes total in the reported spectrum (3*64=192 total Gamma
      modes, minus 3 acoustic ones below the default 5 cm^-1 cutoff).

    Parses off a *copy* of the fixture (``parse_force_sets`` writes a
    ``FORCE_SETS`` file into whatever directory it's given) so the shared
    ``tests/data/`` fixture itself is never mutated by running this test.
    """
    import shutil

    real_ir_copy = tmp_path / "CdTe_bulk_IR"
    shutil.copytree(_REAL_IR_DIR, real_ir_copy)

    phonon = parse_force_sets(real_ir_copy)
    assert len(phonon.supercell.masses) == 64

    born, epsilon = parse_born_charges(real_ir_copy)
    assert born.shape == (64, 3, 3)

    cd_born = born[:32]  # POSCAR order: 32 Cd then 32 Te (see tests/data/README.md)
    te_born = born[32:]
    np.testing.assert_allclose(cd_born, np.broadcast_to(np.eye(3) * 2.3352, (32, 3, 3)), atol=1e-3)
    np.testing.assert_allclose(te_born, np.broadcast_to(np.eye(3) * -2.3352, (32, 3, 3)), atol=1e-3)

    np.testing.assert_allclose(epsilon, np.eye(3) * 8.721671, atol=1e-3)

    spectrum = gamma_point_ir_spectrum(real_ir_copy)
    assert len(spectrum.positions) == 189

    active = spectrum.intensities > 1e-6
    assert active.sum() == 3  # one triply-degenerate T2 mode
    np.testing.assert_allclose(spectrum.positions[active], 139.2863, atol=1e-2)
    np.testing.assert_allclose(spectrum.intensities[active], 2.9199, atol=1e-2)

    silent = ~active
    assert silent.sum() == 186
    np.testing.assert_allclose(spectrum.intensities[silent], 0.0, atol=1e-6)

    # Real neutral output: the acoustic sum rule on the Born charges holds
    # to machine precision here (1.3e-14 -- cubic CdTe's Z*(Cd)/Z*(Te) are
    # equal and opposite to the precision VASP prints), so this pins both
    # born_charge_sum's own arithmetic and the fact that it stays quiet on
    # a neutral cell. See _BORN_SUM_WARN_E for why this value does *not*
    # calibrate the warning threshold's noise floor.
    assert spectrum.metadata["born_charge_sum"] == pytest.approx(0.0, abs=1e-9)
    assert set(spectrum.metadata) == _BASE_METADATA_KEYS


# ---------------------------------------------------------------------------
# Acoustic sum rule on the Born charges: the one charged-cell signal the
# parse half can see for itself (see ir.born_charge_sum).
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _REAL_IR_DIR.exists(), reason=f"{_REAL_IR_DIR} not present")
def test_born_charge_sum_is_zero_on_the_real_neutral_fixture():
    born, _ = parse_born_charges(_REAL_IR_DIR)
    assert born_charge_sum(born) == pytest.approx(0.0, abs=1e-9)


def test_born_charge_sum_is_an_integer_away_when_a_charge_is_added():
    """The arithmetic, independent of any VASP output: shifting every
    atom's Z* by q/natoms moves the sum by exactly q."""
    rng = np.random.default_rng(7)
    born = rng.normal(scale=0.5, size=(16, 3, 3))
    born -= born.mean(axis=0, keepdims=True)
    assert born_charge_sum(born) == pytest.approx(0.0, abs=1e-12)
    assert born_charge_sum(born + np.eye(3) / 16) == pytest.approx(1.0, abs=1e-12)
    assert born_charge_sum(born - 2 * np.eye(3) / 16) == pytest.approx(-2.0, abs=1e-12)


def test_gamma_point_ir_spectrum_warns_when_the_born_charges_do_not_sum_to_zero(
    cdte, tmp_path
):
    """The charged-cell diagnostic on the default path -- no born_from
    involved. Phrased on the nearest integer, not on the sign: see
    _warn_if_born_sum_nonzero."""
    rng = np.random.default_rng(3)
    out = tmp_path / "ir"
    info = generate_ir_calculation(cdte, out, distance=0.01)
    natoms = len(cdte)
    _write_fake_displacement_forces(info, natoms, cdte.frac_coords, rng)

    born = rng.normal(scale=0.5, size=(natoms, 3, 3))
    born -= born.mean(axis=0, keepdims=True)
    born += np.eye(3) * (-2.0 / natoms)  # a -2 cell, as jellium would show it
    (info["born_charges_dir"] / "vasprun.xml").write_text(
        _fake_lepsilon_vasprun(born, np.eye(3) * 7.0)
    )

    with pytest.warns(UserWarning, match=r"sum to -2\.000 e, not 0"):
        spectrum = gamma_point_ir_spectrum(out, drop_below_cm1=-1e9)

    assert spectrum.metadata["born_charge_sum"] == pytest.approx(-2.0, abs=1e-6)


def test_born_sum_warning_stays_quiet_within_the_threshold(cdte, tmp_path):
    """0.1 e of sum-rule violation is what a converged neutral cell
    actually looks like; the warning must not fire on it."""
    rng = np.random.default_rng(4)
    out = tmp_path / "ir"
    info = generate_ir_calculation(cdte, out, distance=0.01)
    natoms = len(cdte)
    _write_fake_displacement_forces(info, natoms, cdte.frac_coords, rng)

    born = rng.normal(scale=0.5, size=(natoms, 3, 3))
    born -= born.mean(axis=0, keepdims=True)
    born += np.eye(3) * (0.1 / natoms)
    (info["born_charges_dir"] / "vasprun.xml").write_text(
        _fake_lepsilon_vasprun(born, np.eye(3) * 7.0)
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spectrum = gamma_point_ir_spectrum(out, drop_below_cm1=-1e9)
    assert not [w for w in caught if "sum to" in str(w.message)]
    assert spectrum.metadata["born_charge_sum"] == pytest.approx(0.1, abs=1e-6)



# ---------------------------------------------------------------------------
# phonopy_available: present on disk is not the same as importable
# ---------------------------------------------------------------------------


def _make_phonopy_import_fail(monkeypatch, exc: ImportError) -> None:
    """Force the next real ``import phonopy`` to raise ``exc``, while leaving
    Phonopy genuinely present on disk (so ``find_spec`` still finds it) --
    the exact situation the old ``find_spec``-based check could not see.
    Mirrors tests/test_photoemission.py's galore eviction helpers.
    """
    import builtins
    import sys

    for name in [n for n in sys.modules if n == "phonopy" or n.startswith("phonopy.")]:
        monkeypatch.delitem(sys.modules, name, raising=False)

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "phonopy" or name.startswith("phonopy."):
            raise exc
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_phonopy_available_is_false_when_installed_but_unimportable(monkeypatch):
    """Regression: ``phonopy_available`` used to be ``importlib.util.
    find_spec("phonopy") is not None``, which never executes the module --
    so an installed-but-broken Phonopy (NumPy ABI break after a NumPy
    upgrade, partial install) reported available, ``spec info`` printed
    ``[OK] phonopy <version>``, and the real error only surfaced later, raw,
    from inside whichever technique the user then ran.
    """
    import importlib.util

    from doped_spectra import ir

    # Precondition: Phonopy really is on disk, so find_spec would say yes.
    assert importlib.util.find_spec("phonopy") is not None

    _make_phonopy_import_fail(
        monkeypatch, ImportError("numpy.core.multiarray failed to import", name="numpy")
    )
    assert ir.phonopy_available() is False


def test_require_phonopy_separates_broken_from_missing(monkeypatch):
    """The two states need different advice: a broken install needs
    reinstalling, a missing one needs installing. Both must chain the
    original cause rather than swallowing it."""
    from doped_spectra import ir

    _make_phonopy_import_fail(
        monkeypatch, ImportError("numpy.core.multiarray failed to import", name="numpy")
    )
    with pytest.raises(ImportError, match="installed, but failed to import") as excinfo:
        ir._require_phonopy()
    assert "force-reinstall" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, ImportError)


def test_require_phonopy_missing_still_gives_the_install_command(monkeypatch):
    from doped_spectra import ir

    _make_phonopy_import_fail(
        monkeypatch, ModuleNotFoundError("No module named 'phonopy'", name="phonopy")
    )
    with pytest.raises(ImportError, match=r'pip install "doped-spectra\[phonons\]"') as excinfo:
        ir._require_phonopy()
    assert "force-reinstall" not in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, ModuleNotFoundError)


def test_raman_require_phonopy_shares_the_broken_diagnosis(monkeypatch):
    """raman.py has its own _require_phonopy with its own not-found message;
    the broken case must be diagnosed identically (shared
    ir._phonopy_broken_error), naming the Raman workflow."""
    from doped_spectra import raman

    _make_phonopy_import_fail(
        monkeypatch, ImportError("numpy.core.multiarray failed to import", name="numpy")
    )
    with pytest.raises(ImportError, match="installed, but failed to import") as excinfo:
        raman._require_phonopy()
    message = str(excinfo.value)
    assert "Raman disk workflow" in message
    assert "force-reinstall" in message
