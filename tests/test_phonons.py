"""phonons.py now holds only generic Phonopy<->pymatgen utilities (the
workflow it used to contain -- PhononWorkflow -- was a duplicate of
ir.py's generate_ir_calculation/parse_force_sets/gamma_point_ir_spectrum
and was removed; see ir.py for that coverage).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

phonopy = pytest.importorskip("phonopy")

from doped_spectroscopy.phonons import (  # noqa: E402
    THZ_TO_CM1,
    frequencies_and_eigenvectors_at_q,
    gamma_eigendisplacements,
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
    # Phonopy's own physical-constants registry -- another moving target,
    # checked directly (not assumed) against two very different Phonopy
    # generations:
    # - v2.20.0 through (at least) v2.34.1: no ``phonopy.physical_units``
    #   module at all -- ``THzToCm`` is a plain module-level constant in
    #   ``phonopy.units``, not something returned by an accessor function.
    # - v4.4.0 (the current latest -- no 3.x was ever installed while
    #   checking this): ``phonopy.physical_units.get_physical_units()``
    #   now exists and is the preferred way -- the old ``phonopy.units.*``
    #   module-level constants still work, but are themselves deprecated
    #   (``DeprecationWarning: phonopy.units.* is deprecated``).
    # Same hasattr/try-except robustness pattern used throughout
    # phonons.py/ir.py for this exact kind of Phonopy version churn: try
    # the modern accessor first, fall back to the plain constant for a
    # Phonopy install old enough to only have that.
    try:
        from phonopy.physical_units import get_physical_units

        thz_to_cm1 = get_physical_units().THzToCm
    except ImportError:
        from phonopy.units import THzToCm

        thz_to_cm1 = THzToCm

    assert THZ_TO_CM1 == pytest.approx(thz_to_cm1, rel=1e-12)


# ---------------------------------------------------------------------------
# frequencies_and_eigenvectors_at_q: modern run_qpoints API, with a
# fallback to the deprecated get_frequencies_with_eigenvectors for a
# Phonopy install old enough to lack run_qpoints entirely.
# ---------------------------------------------------------------------------


def _fake_forces_vasprun(forces: np.ndarray, positions: np.ndarray) -> str:
    lines = ['<?xml version="1.0" encoding="ISO-8859-1"?>', "<modeling>"]
    lines.append('<generator><i type="string" name="version">6.4.0</i></generator>')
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


@pytest.fixture
def phonon_with_force_constants(cdte, tmp_path):
    """A real ``Phonopy`` object with force constants set -- via
    ``ir.generate_ir_calculation``/``parse_force_sets`` and small random
    (unphysical, but non-trivial) forces, exactly the object
    ``frequencies_and_eigenvectors_at_q`` is meant to be called on."""
    from doped_spectroscopy.ir import generate_ir_calculation, parse_force_sets

    rng = np.random.default_rng(0)
    info = generate_ir_calculation(cdte, tmp_path / "ir", distance=0.01)
    for d in info["displacement_dirs"]:
        forces = rng.normal(scale=0.02, size=(len(cdte), 3))
        (d / "vasprun.xml").write_text(_fake_forces_vasprun(forces, cdte.frac_coords))
    return parse_force_sets(tmp_path / "ir")


def test_frequencies_and_eigenvectors_at_q_modern_api(phonon_with_force_constants, cdte):
    natoms = len(cdte)
    freqs, evecs = frequencies_and_eigenvectors_at_q(phonon_with_force_constants)
    assert freqs.shape == (3 * natoms,)
    assert evecs.shape == (3 * natoms, 3 * natoms)
    assert np.iscomplexobj(evecs)

    # Cross-check directly against run_qpoints itself -- same object, same
    # q-point, must agree exactly (this is a thin wrapper, not a
    # reimplementation).
    phonon_with_force_constants.run_qpoints([[0.0, 0.0, 0.0]], with_eigenvectors=True)
    qpoints = phonon_with_force_constants.qpoints
    np.testing.assert_allclose(freqs, qpoints.frequencies[0])
    np.testing.assert_allclose(evecs, qpoints.eigenvectors[0])


def test_frequencies_and_eigenvectors_at_q_falls_back_without_run_qpoints(
    phonon_with_force_constants, cdte, monkeypatch
):
    # Simulate a Phonopy old enough to lack run_qpoints entirely (deleting
    # the bound method from the class -- the class itself always has it in
    # the installed version -- so hasattr() on the instance, which is what
    # frequencies_and_eigenvectors_at_q actually checks, becomes False).
    # monkeypatch restores the class automatically at teardown.
    phonon = phonon_with_force_constants
    monkeypatch.delattr(type(phonon), "run_qpoints")
    assert not hasattr(phonon, "run_qpoints")

    called_with = {}
    real_get = type(phonon).get_frequencies_with_eigenvectors

    def _spy_get(self, q):
        called_with["q"] = list(q)
        return real_get(self, q)

    monkeypatch.setattr(type(phonon), "get_frequencies_with_eigenvectors", _spy_get)

    with pytest.warns(UserWarning, match="run_qpoints"):
        freqs, evecs = frequencies_and_eigenvectors_at_q(phonon, (0.0, 0.0, 0.0))

    assert called_with["q"] == [0.0, 0.0, 0.0]  # the fallback was actually called, with the right q
    assert freqs.shape == (3 * len(cdte),)
    assert evecs.shape == (3 * len(cdte), 3 * len(cdte))


def test_frequencies_and_eigenvectors_at_q_default_q_is_gamma(phonon_with_force_constants):
    freqs_default, _ = frequencies_and_eigenvectors_at_q(phonon_with_force_constants)
    freqs_explicit, _ = frequencies_and_eigenvectors_at_q(phonon_with_force_constants, (0.0, 0.0, 0.0))
    np.testing.assert_allclose(freqs_default, freqs_explicit)


# ---------------------------------------------------------------------------
# gamma_eigendisplacements: the cm^-1 + mass-weighted-real-eigendisplacement
# conversion every downstream consumer (raman.py, mode_character/rank_
# modes_by_character, ir.py) actually needs -- in one place, not hand-
# rolled per caller.
# ---------------------------------------------------------------------------


def test_gamma_eigendisplacements_shape_and_units(phonon_with_force_constants, cdte):
    natoms = len(cdte)
    freqs_cm1, eigendisplacements = gamma_eigendisplacements(phonon_with_force_constants)

    assert freqs_cm1.shape == (3 * natoms,)
    assert eigendisplacements.shape == (3 * natoms, natoms, 3)
    assert not np.iscomplexobj(eigendisplacements)  # real, not Phonopy's raw complex eigenvectors

    # Matches frequencies_and_eigenvectors_at_q's THz output, scaled by
    # THZ_TO_CM1 -- not an independent re-derivation.
    freqs_thz, _ = frequencies_and_eigenvectors_at_q(phonon_with_force_constants)
    np.testing.assert_allclose(freqs_cm1, freqs_thz * THZ_TO_CM1)


def test_gamma_eigendisplacements_matches_manual_mass_weighting(phonon_with_force_constants, cdte):
    # Cross-check against the same manual reshape/mass-weight/real-part
    # steps ir.py used to do inline before this helper existed -- must
    # agree exactly, this is a refactor, not a reimplementation.
    freqs_cm1, eigendisplacements = gamma_eigendisplacements(phonon_with_force_constants)

    freqs_thz, evecs = frequencies_and_eigenvectors_at_q(phonon_with_force_constants)
    masses = phonon_with_force_constants.supercell.masses
    natoms = len(masses)
    nmodes = evecs.shape[1]
    manual = np.empty((nmodes, natoms, 3))
    for j in range(nmodes):
        manual[j] = (evecs[:, j].reshape(natoms, 3) / np.sqrt(masses)[:, None]).real

    np.testing.assert_allclose(eigendisplacements, manual)
    np.testing.assert_allclose(freqs_cm1, freqs_thz * THZ_TO_CM1)


def test_gamma_eigendisplacements_frequencies_are_cm1_scale_not_thz(phonon_with_force_constants):
    # A sanity check on the unit itself, independent of the cross-checks
    # above: at least one Gamma-point mode of a real (if noisy/synthetic-
    # forces) CdTe force-constant matrix should land in a plausible cm^-1
    # range once converted -- this is the exact conversion the module
    # docstring's "real, observed failure mode" is about getting right.
    freqs_cm1, _ = gamma_eigendisplacements(phonon_with_force_constants)
    assert np.any(np.abs(freqs_cm1) > 10.0)


def test_warn_if_looks_like_thz_fires_below_threshold():
    from doped_spectroscopy.phonons import _warn_if_looks_like_thz

    with pytest.warns(UserWarning, match="THz"):
        _warn_if_looks_like_thz(np.array([1.0, 5.0, 8.0]), "test context")


def test_warn_if_looks_like_thz_silent_above_threshold():
    from doped_spectroscopy.phonons import _warn_if_looks_like_thz

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _warn_if_looks_like_thz(np.array([1.0, 50.0, 150.0]), "test context")  # must not warn


def test_warn_if_looks_like_thz_ignores_non_finite():
    from doped_spectroscopy.phonons import _warn_if_looks_like_thz

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _warn_if_looks_like_thz(np.array([np.nan, 50.0, np.inf]), "test context")  # must not warn


def test_gamma_eigendisplacements_output_does_not_trip_thz_check(phonon_with_force_constants):
    # gamma_eigendisplacements' own output must never itself trip
    # phonons._warn_if_looks_like_thz -- it already returns cm^-1.
    from doped_spectroscopy.phonons import _warn_if_looks_like_thz

    freqs_cm1, _ = gamma_eigendisplacements(phonon_with_force_constants)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _warn_if_looks_like_thz(freqs_cm1, "test")  # must not warn
