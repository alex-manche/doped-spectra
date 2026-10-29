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

import json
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
    "mode_source",
    "n_displacement_calcs",
    "epsilon_electronic",
    "born_charge_sum",
    "born_charges_gap",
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


def test_ir_intensity_contracts_the_displacement_index_of_born_charges():
    """Z*_ik: i is the field (polarisation) direction, k the displacement.
    A Z* whose only entry is Z*_xz makes a z displacement carry an x
    dipole, so a mode moving along z is IR-active. Contracting the wrong
    index uses the transpose, and the same mode came out dark."""
    from doped_spectra.ir import ir_spectrum_from_arrays

    zstar = np.zeros((1, 3, 3))
    zstar[0, 0, 2] = 2.0
    along_z = np.array([[[0.0, 0.0, 1.0]]])
    along_x = np.array([[[1.0, 0.0, 0.0]]])
    assert ir_spectrum_from_arrays(np.array([100.0]), along_z, zstar).intensities[0] == pytest.approx(4.0)
    assert ir_spectrum_from_arrays(np.array([100.0]), along_x, zstar).intensities[0] == pytest.approx(0.0)


def test_ir_intensity_matches_phonopy_spectroscopy_for_nonsymmetric_born_charges():
    """A low-symmetry defect's Z* is not symmetric. The intensity has to be
    the one Phonopy-Spectroscopy's own routine gives, mode by mode."""
    from doped_spectra._vendored.spectroscopy.ir import calculate_ir_intensity
    from doped_spectra.ir import ir_spectrum_from_arrays

    rng = np.random.default_rng(7)
    zstar = rng.normal(size=(5, 3, 3))
    modes = rng.normal(size=(4, 5, 3))
    spectrum = ir_spectrum_from_arrays(np.full(4, 100.0), modes, zstar)
    expected = [calculate_ir_intensity(mode, zstar) for mode in modes]
    assert spectrum.intensities == pytest.approx(expected, rel=1e-12)


# ---------------------------------------------------------------------------
# VASP's own second derivatives (IBRION=7/8 DFPT, or 5/6) with LEPSILON
# ---------------------------------------------------------------------------


def _real_ir(tmp_path) -> Path:
    """A copy of the real CdTe IR fixture: parse_force_sets writes
    FORCE_SETS beside the dataset, and the fixture itself must not change."""
    import shutil

    copy = tmp_path / "CdTe_bulk_IR"
    if not copy.exists():
        shutil.copytree(_REAL_IR_DIR, copy)
    return copy


def _zinc_blende_eps_ion(real_phonon, born, freqs, eig) -> float:
    """eps_ion of zinc-blende CdTe from its closed form, N (Z* e)^2 /
    (eps0 V mu omega_TO^2): only the zone-centre TO carries a dipole.
    Independent of ir.ionic_dielectric_tensor's sum over modes."""
    from scipy.constants import atomic_mass, c, e, epsilon_0, pi

    from doped_spectra.ir import ir_spectrum_from_arrays
    from doped_spectra.phonons import phonopy_to_pmg

    cell = phonopy_to_pmg(real_phonon.supercell)
    symbols = list(real_phonon.supercell.symbols)
    masses = real_phonon.supercell.masses
    m_cd, m_te = masses[symbols.index("Cd")], masses[symbols.index("Te")]
    mu = m_cd * m_te / (m_cd + m_te) * atomic_mass
    zstar = born[symbols.index("Cd")][0, 0]
    spectrum = ir_spectrum_from_arrays(freqs, eig, born)
    omega_to = 2 * pi * c * 100 * spectrum.positions[np.argmax(spectrum.intensities)]
    return len(cell) / 2 * (zstar * e) ** 2 / (epsilon_0 * cell.volume * 1e-30 * mu * omega_to**2)


def _rows(matrix) -> str:
    return "".join(f"   {r[0]:14.8f}{r[1]:14.8f}{r[2]:14.8f}\n" for r in matrix)


def _dfpt_dir_from_real_fixture(tmp_path, *, eps_ion_scale=1.0, ionic=True, fmt="outcar"):
    """A VASP IBRION=8 + LEPSILON run built from the real CdTe fixture:
    its force constants, Born charges and eps_inf, written the way VASP
    writes them (OUTCAR's SECOND DERIVATIVES, or vasprun.xml's mass-
    weighted Hessian). The eps_ion "VASP printed" is the zinc-blende closed
    form, times ``eps_ion_scale``."""
    from phonopy.interface.vasp import write_vasp

    from doped_spectra.phonons import gamma_eigendisplacements

    real = parse_force_sets(_real_ir(tmp_path))
    born, epsilon = parse_born_charges(_REAL_IR_DIR)
    freqs, eig = gamma_eigendisplacements(real)
    eps_ion = np.eye(3) * _zinc_blende_eps_ion(real, born, freqs, eig) * eps_ion_scale
    fc = real.force_constants
    natoms = fc.shape[0]

    d = tmp_path / f"dfpt_{fmt}"
    d.mkdir()
    write_vasp(d / "POSCAR", real.supercell)

    if fmt == "outcar":
        labels = [f"{i + 1}{axis}" for i in range(natoms) for axis in "XYZ"]
        lines = [" SECOND DERIVATIVES (NOT SYMMETRIZED)", " " + "-" * 36,
                 "       " + " ".join(f"{label:>11s}" for label in labels)]
        second = -fc.transpose(0, 2, 1, 3).reshape(3 * natoms, 3 * natoms)  # VASP prints -Phi
        for label, row in zip(labels, second):
            lines.append(f"{label:>5s} " + " ".join(f"{v:11.6f}" for v in row))
        text = "\n".join(lines) + "\n\n"
        text += (" MACROSCOPIC STATIC DIELECTRIC TENSOR (including local field effects in DFT)\n"
                 " " + "-" * 54 + "\n" + _rows(epsilon) + " " + "-" * 54 + "\n\n")
        text += (" BORN EFFECTIVE CHARGES (including local field effects) (in |e|, cummulative output)\n"
                 " " + "-" * 49 + "\n")
        for i, z in enumerate(born, start=1):
            text += f" ion {i:4d}\n" + "".join(
                f"    {k}  {r[0]:11.5f}{r[1]:11.5f}{r[2]:11.5f}\n" for k, r in enumerate(z, start=1)
            )
        text += " " + "-" * 49 + "\n\n"
        if ionic:
            text += (" MACROSCOPIC STATIC DIELECTRIC TENSOR IONIC CONTRIBUTION\n"
                     " " + "-" * 37 + "\n" + _rows(eps_ion) + " " + "-" * 37 + "\n")
        (d / "OUTCAR").write_text(text)
        return d

    # vasprun.xml: VASP 5's Hessian, -Phi / sqrt(m_i m_j) in eV/A^2/amu.
    masses = real.supercell.masses
    symbols = list(real.supercell.symbols)
    hessian = -fc.transpose(0, 2, 1, 3).reshape(3 * natoms, 3 * natoms)
    weights = np.repeat(np.sqrt(masses), 3)
    hessian = hessian / np.outer(weights, weights)
    types = list(dict.fromkeys(symbols))
    lines = ['<?xml version="1.0" encoding="ISO-8859-1"?>', "<modeling>",
             '<generator><i type="string" name="version">5.4.4</i></generator>',
             '<atominfo><array name="atomtypes"><set>']
    for t in types:
        lines.append(f"<rc><c>{symbols.count(t)}</c><c>{t}</c><c>{masses[symbols.index(t)]:.8f}</c>"
                     f"<c>0.0</c><c>PAW_PBE {t}</c></rc>")
    lines += ["</set></array></atominfo>", "<calculation>", '<varray name="epsilon">']
    lines += [f"<v> {r[0]:.8f} {r[1]:.8f} {r[2]:.8f} </v>" for r in epsilon]
    lines += ["</varray>", '<array name="born_charges">']
    for atom in born:
        lines += ["<set>"] + [f"<v> {r[0]:.8f} {r[1]:.8f} {r[2]:.8f} </v>" for r in atom] + ["</set>"]
    lines.append("</array>")
    if ionic:
        lines += ['<varray name="epsilon_ion">'] + [
            f"<v> {r[0]:.8f} {r[1]:.8f} {r[2]:.8f} </v>" for r in eps_ion] + ["</varray>"]
    lines += ["<dynmat>", '<varray name="hessian">']
    lines += ["<v> " + " ".join(f"{v:.10e}" for v in row) + " </v>" for row in hessian]
    lines += ["</varray>", "</dynmat>", "</calculation></modeling>"]
    (d / "vasprun.xml").write_text("\n".join(lines))
    return d


def test_ionic_dielectric_tensor_matches_the_zinc_blende_closed_form(tmp_path):
    """eps_ion summed over every mode of the real 64-atom CdTe cell equals
    the closed form, where only the TO mode carries a dipole: 3.30, which
    with eps_inf = 8.72 gives eps_0 = 12.0."""
    from doped_spectra.ir import ionic_dielectric_tensor
    from doped_spectra.phonons import gamma_eigendisplacements, phonopy_to_pmg

    real = parse_force_sets(_real_ir(tmp_path))
    born, _ = parse_born_charges(_REAL_IR_DIR)
    freqs, eig = gamma_eigendisplacements(real)
    eps_ion = ionic_dielectric_tensor(freqs, eig, born, phonopy_to_pmg(real.supercell).volume)
    expected = _zinc_blende_eps_ion(real, born, freqs, eig)
    assert np.diag(eps_ion) == pytest.approx([expected] * 3, rel=1e-6)
    assert expected == pytest.approx(3.30, abs=0.01)
    assert np.abs(eps_ion - np.diag(np.diag(eps_ion))).max() < 1e-8


@pytest.mark.parametrize("fmt", ["outcar", "vasprun"])
def test_a_dfpt_run_gives_the_finite_displacement_spectrum(tmp_path, fmt):
    """The same force constants and Born charges, read from VASP's own
    second derivatives instead of Phonopy displacements, give the same
    spectrum -- and eps_ion rebuilt from them matches what VASP printed."""
    from doped_spectra.ir import is_dfpt_directory

    dfpt = _dfpt_dir_from_real_fixture(tmp_path, fmt=fmt)
    assert is_dfpt_directory(dfpt) and not is_dfpt_directory(_REAL_IR_DIR)

    via_dfpt = gamma_point_ir_spectrum(dfpt)
    via_displacements = gamma_point_ir_spectrum(_real_ir(tmp_path))
    # The OUTCAR prints its second derivatives to six decimals, as VASP's
    # own does: the frequencies then agree to ~1e-5, not exactly.
    assert via_dfpt.positions == pytest.approx(via_displacements.positions, rel=2e-5)
    assert via_dfpt.intensities == pytest.approx(via_displacements.intensities, rel=1e-3, abs=1e-8)

    md = via_dfpt.metadata
    assert md["mode_source"] == "dfpt"
    assert md["second_derivatives_from"].endswith("OUTCAR" if fmt == "outcar" else "vasprun.xml")
    assert md["eps_ion_check"]["status"] == "passed"
    assert md["eps_ion_check"]["relative_deviation"] < 1e-3
    assert "n_displacement_calcs" not in md


def test_an_eps_ion_mismatch_is_refused_unless_overridden(tmp_path):
    dfpt = _dfpt_dir_from_real_fixture(tmp_path, eps_ion_scale=1.5)
    with pytest.raises(ValueError, match="eps_ion rebuilt from the parsed modes"):
        gamma_point_ir_spectrum(dfpt)
    with pytest.warns(UserWarning, match="eps_ion rebuilt"):
        spectrum = gamma_point_ir_spectrum(dfpt, check_eps_ion=False)
    check = spectrum.metadata["eps_ion_check"]
    assert check["status"].startswith("failed, overridden")
    assert check["relative_deviation"] == pytest.approx(1 / 3, rel=1e-3)  # |1 - 1.5| / 1.5


def test_eps_ion_check_without_an_ionic_tensor_is_recorded_not_refused(tmp_path):
    dfpt = _dfpt_dir_from_real_fixture(tmp_path, ionic=False)
    spectrum = gamma_point_ir_spectrum(dfpt)
    assert spectrum.metadata["eps_ion_check"]["status"].startswith("not available")


def test_a_dfpt_run_can_lend_its_born_charges(tmp_path):
    """born_from accepts a VASP second-derivative run as the donor."""
    dfpt = _dfpt_dir_from_real_fixture(tmp_path)
    with pytest.warns(UserWarning):
        spectrum = gamma_point_ir_spectrum(_real_ir(tmp_path), born_from=dfpt)
    reference = gamma_point_ir_spectrum(_real_ir(tmp_path))
    assert spectrum.intensities == pytest.approx(reference.intensities, rel=1e-6, abs=1e-8)
    assert spectrum.metadata["born_from"] == str(dfpt.resolve())


# ---------------------------------------------------------------------------
# --displace-within: a partial Hessian of the atoms near the defect
# ---------------------------------------------------------------------------


def _partial_dir(tmp_path, radius, name="partial"):
    """generate_ir_calculation(displace_within=radius) on the real CdTe
    cell, with every displaced run's forces written from the real force
    constants as an exact harmonic model, F = -Phi u, and the real Born
    charges. Returns (directory, info, full force constants, cell)."""
    import shutil

    from doped_spectra.phonons import phonopy_to_pmg

    real = parse_force_sets(_real_ir(tmp_path))
    cell = phonopy_to_pmg(real.supercell)
    fc = real.force_constants
    out = tmp_path / name
    info = generate_ir_calculation(
        cell, out, distance=0.01, displace_within=radius, defect_frac_coords=cell[0].frac_coords,
    )
    data = yaml.safe_load((out / "partial_hessian.yaml").read_text())
    for entry in data["displacements"]:
        u = np.zeros((len(cell), 3))
        u[entry["atom"], "xyz".index(entry["axis"])] = entry["sign"] * 0.01
        forces = -np.einsum("ijab,jb->ia", fc, u)
        (out / entry["dir"] / "vasprun.xml").write_text(_fake_forces_vasprun(forces, cell.frac_coords))
    shutil.copy(_REAL_IR_DIR / "born_charges" / "OUTCAR", out / "born_charges" / "OUTCAR")
    return out, info, fc, real


def test_displace_within_writes_only_the_atoms_near_the_defect(tmp_path):
    """Atom 0 (Cd) and its four Te neighbours at 2.8 A: 5 atoms, 30 statics,
    each moving one atom by 0.01 A along one axis."""
    from pymatgen.core import Structure as PmgStructure

    out, info, _, real = _partial_dir(tmp_path, radius=3.0)
    assert len(info["displaced_atoms"]) == 5 and info["displaced_atoms"][0] == 0
    assert len(info["displacement_dirs"]) == 30
    assert not (out / "phonopy_disp.yaml").exists()
    assert (out / "born_charges" / "POSCAR").exists()

    data = yaml.safe_load((out / "partial_hessian.yaml").read_text())
    assert "partial Hessian" in data["provenance"]["note"]
    cell = PmgStructure.from_dict(data["provenance"]["structure"])
    first = data["displacements"][0]
    moved = PmgStructure.from_file(out / first["dir"] / "POSCAR")
    delta = moved.cart_coords - cell.cart_coords
    assert np.abs(delta[first["atom"]]).max() == pytest.approx(0.01, abs=1e-6)
    assert np.abs(np.delete(delta, first["atom"], axis=0)).max() < 1e-6


def test_partial_hessian_modes_are_the_mass_weighted_block(tmp_path):
    """The partial-Hessian frequencies are the eigenvalues of the mass-
    weighted Phi block of the displaced atoms, computed here directly."""
    from scipy.constants import atomic_mass, c, e, pi

    from doped_spectra.ir import partial_hessian_modes

    out, info, fc, real = _partial_dir(tmp_path, radius=3.0)
    freqs, eig, _, provenance = partial_hessian_modes(out)

    atoms = info["displaced_atoms"]
    block = fc[np.ix_(atoms, atoms)].transpose(0, 2, 1, 3).reshape(3 * len(atoms), 3 * len(atoms))
    weights = np.repeat(np.sqrt(real.supercell.masses[atoms]), 3)
    eigenvalues = np.linalg.eigvalsh(block / np.outer(weights, weights))
    expected = np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues) * e / (1e-20 * atomic_mass)) / (2 * pi * c * 100)
    assert np.sort(freqs) == pytest.approx(np.sort(expected), rel=1e-6, abs=1e-3)

    # Fixed atoms do not move in any mode, and there are 3 x 5 modes.
    assert eig.shape == (15, 64, 3)
    fixed = [i for i in range(64) if i not in atoms]
    assert np.abs(eig[:, fixed]).max() == 0.0
    assert provenance["mode_source"] == "partial_hessian"
    assert provenance["partial_hessian"]["displaced_atoms"] == atoms


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("filler", ["clamped", "bulk", "mlip"])
def test_a_partial_hessian_over_the_whole_cell_is_the_full_spectrum(tmp_path, filler):
    """With every atom inside the radius the partial Hessian is the full
    one, so the spectrum is the finite-displacement route's -- whatever
    fills the (now empty) region outside R."""
    from doped_spectra.hessian import BulkFiller, MLIPFiller
    from doped_spectra.phonons import phonopy_to_pmg

    out, info, fc, real = _partial_dir(tmp_path, radius=30.0)
    assert len(info["displaced_atoms"]) == 64

    if filler == "clamped":
        fill = None
    elif filler == "bulk":
        fill = BulkFiller(_real_ir(tmp_path))
    else:
        pytest.importorskip("ase")
        from _harmonic import HarmonicCalculator

        fill = MLIPFiller(HarmonicCalculator(phonopy_to_pmg(real.supercell), fc))
    partial = gamma_point_ir_spectrum(out, fill=fill)
    full = gamma_point_ir_spectrum(_real_ir(tmp_path))
    assert partial.positions == pytest.approx(full.positions, rel=1e-5)
    assert partial.intensities == pytest.approx(full.intensities, rel=1e-4, abs=1e-8)

    md = partial.metadata
    assert md["n_displacement_calcs"] == 384
    if filler == "clamped":
        assert md["mode_source"] == "partial_hessian"
        assert "partial Hessian" in md["partial_hessian"]["note"]
    else:
        assert md["mode_source"] == "hybrid_hessian"
        assert md["hybrid_hessian"]["filler"] == filler
        assert "hybrid Hessian" in md["hybrid_hessian"]["note"]


def test_a_partial_hessian_refuses_nac_and_a_missing_defect(tmp_path):
    out, _, _, _ = _partial_dir(tmp_path, radius=3.0)
    with pytest.raises(ValueError, match="nac=True needs the full force constants"):
        gamma_point_ir_spectrum(out, nac=True)
    with pytest.raises(ValueError, match="needs defect_frac_coords"):
        generate_ir_calculation(
            Structure.from_file(out / "born_charges" / "POSCAR"), tmp_path / "x", displace_within=3.0,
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
    # ...except LEPSILON, which vasp_gam refuses (BlueBEAR job 57850579).
    assert manifest["provenance"]["born_charges_vasp_binary"] == "vasp_std"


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
# born_from: modes from this cell, Born charges from another calculation
# ---------------------------------------------------------------------------


def _random_born(natoms, rng):
    """Random Z*, recentred so the acoustic sum rule holds -- otherwise
    every born_from test would also trip the sum-rule warning and stop
    testing what it means to test."""
    born = rng.normal(scale=0.5, size=(natoms, 3, 3))
    return born - born.mean(axis=0, keepdims=True)


def _ir_dir(structure, out, rng, born=None, epsilon=None):
    """A generate_ir_calculation directory with finished (fake) outputs:
    forces in every displacement dir, and a LEPSILON vasprun.xml in
    born_charges/ unless ``born`` is None."""
    info = generate_ir_calculation(structure, out, distance=0.01)
    _write_fake_displacement_forces(info, len(structure), structure.frac_coords, rng)
    if born is not None:
        epsilon = np.eye(3) * 7.0 if epsilon is None else epsilon
        (info["born_charges_dir"] / "vasprun.xml").write_text(
            _fake_lepsilon_vasprun(born, epsilon)
        )
    return info


def test_born_from_round_trip(cdte, tmp_path):
    """The whole point, end to end: a directory with no Born charges of
    its own, plus a second generated directory that has them.

    The assertion is equality with the same LEPSILON output read locally.
    born_from must change *where* the charges are read from and nothing
    else -- not the forces, not the eigenvectors, not the arithmetic.
    """
    rng = np.random.default_rng(11)
    natoms = len(cdte)
    born = _random_born(natoms, rng)

    receiver = tmp_path / "ir_charged"
    donor = tmp_path / "ir_neutral"
    _ir_dir(cdte, receiver, np.random.default_rng(5))
    _ir_dir(cdte, donor, np.random.default_rng(6), born=born)

    with pytest.warns(UserWarning):
        borrowed = gamma_point_ir_spectrum(
            receiver, drop_below_cm1=-1e9, born_from=donor
        )

    # Now give the receiver the identical LEPSILON output of its own.
    (receiver / "born_charges" / "vasprun.xml").write_text(
        _fake_lepsilon_vasprun(born, np.eye(3) * 7.0)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        local = gamma_point_ir_spectrum(receiver, drop_below_cm1=-1e9)

    np.testing.assert_array_equal(borrowed.positions, local.positions)
    np.testing.assert_array_equal(borrowed.intensities, local.intensities)
    assert borrowed.metadata["epsilon_electronic"] == local.metadata["epsilon_electronic"]


def test_born_from_warns_and_names_what_is_and_is_not_approximated(cdte, tmp_path):
    rng = np.random.default_rng(12)
    receiver = tmp_path / "ir_charged"
    donor = tmp_path / "ir_neutral"
    _ir_dir(cdte, receiver, np.random.default_rng(5))
    _ir_dir(cdte, donor, np.random.default_rng(6), born=_random_born(len(cdte), rng))

    with pytest.warns(UserWarning, match="The frequencies are unaffected") as caught:
        gamma_point_ir_spectrum(receiver, drop_below_cm1=-1e9, born_from=donor)
    message = "\n".join(str(w.message) for w in caught)
    assert str(donor) in message
    assert "identify modes" in message
    # No NAC here, so the LO-TO clause must NOT be present.
    assert "LO-TO" not in message

    with pytest.warns(UserWarning, match="LO-TO splitting") as caught_nac:
        gamma_point_ir_spectrum(
            receiver, drop_below_cm1=-1e9, born_from=donor, nac=True
        )
    assert "not only an intensity question" in "\n".join(
        str(w.message) for w in caught_nac
    )


def test_born_from_names_an_ignored_local_lepsilon_output(cdte, tmp_path):
    """Pointing at the wrong directory looks exactly like this, so the
    warning says when it is overriding a finished local calculation."""
    rng = np.random.default_rng(13)
    receiver = tmp_path / "ir_charged"
    donor = tmp_path / "ir_neutral"
    _ir_dir(cdte, receiver, np.random.default_rng(5), born=_random_born(len(cdte), rng))
    _ir_dir(cdte, donor, np.random.default_rng(6), born=_random_born(len(cdte), rng))

    with pytest.warns(UserWarning, match="is being ignored") as caught:
        gamma_point_ir_spectrum(receiver, drop_below_cm1=-1e9, born_from=donor)
    assert "born_charges/vasprun.xml" in "\n".join(str(w.message) for w in caught)


def test_born_from_metadata_records_donor_and_hashes(cdte, tmp_path):
    from doped_spectra._files import poscar_sha256
    from doped_spectra.phonons import phonopy_to_pmg

    rng = np.random.default_rng(14)
    receiver = tmp_path / "ir_charged"
    donor = tmp_path / "ir_neutral"
    _ir_dir(cdte, receiver, np.random.default_rng(5))
    info = _ir_dir(
        cdte, donor, np.random.default_rng(6),
        born=_random_born(len(cdte), rng), epsilon=np.eye(3) * 9.5,
    )

    with pytest.warns(UserWarning):
        spectrum = gamma_point_ir_spectrum(
            receiver, drop_below_cm1=-1e9, born_from=donor
        )

    md = spectrum.metadata
    assert set(md) == _BASE_METADATA_KEYS | {
        "born_from",
        "born_from_cell",
        "born_from_poscar_sha256",
        "supercell_poscar_sha256",
        "epsilon_electronic_from",
        "born_approximation",
        "born_from_charge",
        "born_response",
    }
    # The fake LEPSILON run carries no NELECT: the donor's neutrality is
    # recorded as unknown, never assumed.
    assert md["born_from_charge"]["status"] == "unknown"
    assert md["born_response"].startswith("neutral-donor response")
    assert md["born_from"] == str(donor.resolve())
    assert md["epsilon_electronic_from"] == str(donor.resolve())
    assert md["born_from_cell"] == str((donor / "born_charges" / "POSCAR").resolve())
    assert md["born_from_poscar_sha256"] == poscar_sha256(
        phonopy_to_pmg(info["phonon"].supercell)
    )
    # Same cell here, so the two hashes agree -- what matters is that both
    # are recorded, so a later reader can tell whether they did.
    assert md["supercell_poscar_sha256"] == md["born_from_poscar_sha256"]
    # epsilon followed the Born charges, as documented.
    np.testing.assert_allclose(md["epsilon_electronic"], np.eye(3) * 9.5, atol=1e-7)
    assert "identify modes" in md["born_approximation"]
    # No POTCAR or OUTCAR in this synthetic donor, so no TITEL key -- the
    # populated case is test_born_from_records_the_donors_potcar_titles.
    assert "born_from_potcar_titel" not in md
    # Everything must survive json.dumps -- this is what the CLI writes.
    json.dumps(md)


def _rotate_lattice(structure, matrix):
    return Structure(
        Lattice(structure.lattice.matrix @ matrix),
        structure.species,
        structure.frac_coords,
    )


def _swap_species(structure):
    swapped = structure.copy()
    swapped.replace(0, "Te")
    swapped.replace(len(structure) - 1, "Cd")
    return swapped


_ROT_Z90 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        pytest.param(
            lambda s: s * (2, 1, 1), "atoms; the force constants in", id="atom_count"
        ),
        pytest.param(_swap_species, "same species sequence", id="species_sequence"),
        pytest.param(
            lambda s: Structure(Lattice.cubic(6.80), s.species, s.frac_coords),
            "do not have the same lattice",
            id="lattice_size",
        ),
        pytest.param(
            lambda s: _rotate_lattice(s, _ROT_Z90),
            "merely rotated relative to this one",
            id="lattice_rotated",
        ),
    ],
)
def test_born_from_refuses_a_donor_that_is_not_the_same_cell(
    cdte, tmp_path, mutate, expected
):
    """The four hard refusals, in one place.

    ``lattice_rotated`` is the one that justifies comparing the lattice
    component by component rather than on a/b/c/angles: a 90-degree
    rotation about z leaves 6.48/6.48/6.48/90/90/90 completely unchanged,
    and Born-charge tensors are Cartesian, so it would hand over correctly
    indexed but wrongly oriented Z*.
    """
    receiver = tmp_path / "ir_charged"
    donor = tmp_path / "ir_donor"
    _ir_dir(cdte, receiver, np.random.default_rng(5))
    donor_structure = mutate(cdte)
    _ir_dir(
        donor_structure, donor, np.random.default_rng(6),
        born=_random_born(len(donor_structure), np.random.default_rng(7)),
    )

    with pytest.raises(ValueError, match=expected):
        gamma_point_ir_spectrum(receiver, drop_below_cm1=-1e9, born_from=donor)


def test_born_from_atom_count_refusal_names_both_counts(cdte, tmp_path):
    receiver = tmp_path / "ir_charged"
    donor = tmp_path / "ir_donor"
    _ir_dir(cdte, receiver, np.random.default_rng(5))
    big = cdte * (2, 1, 1)
    _ir_dir(big, donor, np.random.default_rng(6), born=_random_born(len(big), np.random.default_rng(7)))

    with pytest.raises(ValueError) as exc:
        gamma_point_ir_spectrum(receiver, drop_below_cm1=-1e9, born_from=donor)
    assert f"has {len(big)} atoms" in str(exc.value)
    assert f"are for {len(cdte)}" in str(exc.value)


def test_born_from_warns_on_displaced_atoms_and_flags_a_permutation(cdte, tmp_path):
    """Same count, same species sequence, same lattice -- so none of the
    refusals can see it. Two same-species atoms swapped in position is
    exactly the silent-and-wrong case, and all this can do is name the
    evidence."""
    receiver = tmp_path / "ir_charged"
    donor = tmp_path / "ir_donor"
    _ir_dir(cdte, receiver, np.random.default_rng(5))

    frac = cdte.frac_coords.copy()
    cd_sites = [i for i, s in enumerate(cdte) if s.specie.symbol == "Cd"]
    i, j = cd_sites[0], cd_sites[1]
    frac[[i, j]] = frac[[j, i]]
    permuted = Structure(cdte.lattice, cdte.species, frac)
    _ir_dir(
        permuted, donor, np.random.default_rng(6),
        born=_random_born(len(permuted), np.random.default_rng(7)),
    )

    with pytest.warns(UserWarning, match="permuted atom ordering") as caught:
        gamma_point_ir_spectrum(receiver, drop_below_cm1=-1e9, born_from=donor)
    message = "\n".join(str(w.message) for w in caught)
    assert "relaxed independently" in message
    assert "NELECT" in message


def test_born_from_refuses_the_lepsilon_directory_itself(cdte, tmp_path):
    receiver = tmp_path / "ir_charged"
    donor = tmp_path / "ir_neutral"
    _ir_dir(cdte, receiver, np.random.default_rng(5))
    _ir_dir(cdte, donor, np.random.default_rng(6), born=_random_born(len(cdte), np.random.default_rng(7)))

    with pytest.raises(ValueError, match="IR calculation root") as exc:
        gamma_point_ir_spectrum(
            receiver, drop_below_cm1=-1e9, born_from=donor / "born_charges"
        )
    assert str(donor) in str(exc.value)


def test_born_from_refuses_a_missing_directory(cdte, tmp_path):
    receiver = tmp_path / "ir_charged"
    _ir_dir(cdte, receiver, np.random.default_rng(5))
    with pytest.raises(FileNotFoundError, match="does not exist"):
        gamma_point_ir_spectrum(
            receiver, drop_below_cm1=-1e9, born_from=tmp_path / "nope"
        )


def test_born_from_names_itself_when_the_donor_has_no_lepsilon_output(cdte, tmp_path):
    """parse_born_charges's own "neither X nor Y found" message says
    nothing about *which* directory was asked for, which is confusing when
    two are in play -- so it gets prefixed."""
    receiver = tmp_path / "ir_charged"
    donor = tmp_path / "ir_neutral"
    _ir_dir(cdte, receiver, np.random.default_rng(5))
    _ir_dir(cdte, donor, np.random.default_rng(6))  # no born written

    with pytest.raises(FileNotFoundError, match="No LEPSILON output under born_from"):
        gamma_point_ir_spectrum(receiver, drop_below_cm1=-1e9, born_from=donor)


def test_born_from_refuses_when_the_donor_cell_cannot_be_checked(cdte, tmp_path):
    """No POSCAR and no phonopy_disp.yaml: the Born charges parse fine,
    but nothing says what order they are in. Refuse rather than assume --
    that assumption is the entire risk of this feature."""
    receiver = tmp_path / "ir_charged"
    donor = tmp_path / "ir_neutral"
    _ir_dir(cdte, receiver, np.random.default_rng(5))
    _ir_dir(cdte, donor, np.random.default_rng(6), born=_random_born(len(cdte), np.random.default_rng(7)))
    (donor / "born_charges" / "POSCAR").unlink()
    (donor / "phonopy_disp.yaml").unlink()

    with pytest.raises(ValueError, match="nothing to check the donor's atom ordering"):
        gamma_point_ir_spectrum(receiver, drop_below_cm1=-1e9, born_from=donor)


def test_born_from_falls_back_to_phonopy_disp_yaml_for_the_donor_cell(cdte, tmp_path):
    """A finished calculation often arrives with an OUTCAR and no POSCAR
    -- this repo's own real fixture, tests/data/CdTe_bulk_IR/, is exactly
    that. Without this fallback it could not be used as a donor."""
    receiver = tmp_path / "ir_charged"
    donor = tmp_path / "ir_neutral"
    _ir_dir(cdte, receiver, np.random.default_rng(5))
    _ir_dir(cdte, donor, np.random.default_rng(6), born=_random_born(len(cdte), np.random.default_rng(7)))
    (donor / "born_charges" / "POSCAR").unlink()

    with pytest.warns(UserWarning):
        spectrum = gamma_point_ir_spectrum(
            receiver, drop_below_cm1=-1e9, born_from=donor
        )
    assert spectrum.metadata["born_from_cell"] == str(
        (donor / "phonopy_disp.yaml").resolve()
    )


def test_born_from_records_the_donors_potcar_titles(cdte, tmp_path):
    """Two identical cells run with Cd and with Cd_sv give Z* that are not
    comparable, and the species-sequence check cannot see it (both say
    "Cd"). Not a refusal -- the receiver's own pseudopotentials are not
    reliably on disk to compare against -- so the donor's go in metadata."""
    receiver = tmp_path / "ir_charged"
    donor = tmp_path / "ir_neutral"
    _ir_dir(cdte, receiver, np.random.default_rng(5))
    _ir_dir(cdte, donor, np.random.default_rng(6), born=_random_born(len(cdte), np.random.default_rng(7)))
    (donor / "born_charges" / "POTCAR").write_text(
        "   TITEL  = PAW_PBE Cd_sv 06Sep2000\n"
        "   some other line\n"
        "   TITEL  = PAW_PBE Te 08Apr2002\n"
    )

    with pytest.warns(UserWarning):
        spectrum = gamma_point_ir_spectrum(
            receiver, drop_below_cm1=-1e9, born_from=donor
        )
    assert spectrum.metadata["born_from_potcar_titel"] == [
        "PAW_PBE Cd_sv 06Sep2000",
        "PAW_PBE Te 08Apr2002",
    ]


@pytest.mark.skipif(not _REAL_IR_DIR.exists(), reason=f"{_REAL_IR_DIR} not present")
def test_donor_potcar_titles_read_from_a_real_outcar():
    from doped_spectra.ir import _donor_potcar_titles

    assert _donor_potcar_titles(_REAL_IR_DIR) == [
        "PAW_PBE Cd 06Sep2000",
        "PAW_PBE Te 08Apr2002",
    ]


def test_born_from_records_the_local_born_sum_and_the_difference(cdte, tmp_path):
    """On the born_from path the local born_charges/ is otherwise never
    read, so the difference of the two sums -- the better charge estimator,
    since two runs on the same cell share most of their sum-rule residual
    -- would not exist anywhere. Recorded only; nothing warns on it."""
    natoms = len(cdte)
    receiver = tmp_path / "ir_charged"
    donor = tmp_path / "ir_neutral"

    # Receiver: a "-2 cell" as jellium would report it. Donor: neutral.
    local_born = _random_born(natoms, np.random.default_rng(21)) + np.eye(3) * (
        -2.0 / natoms
    )
    _ir_dir(cdte, receiver, np.random.default_rng(5), born=local_born)
    _ir_dir(cdte, donor, np.random.default_rng(6), born=_random_born(natoms, np.random.default_rng(22)))

    with pytest.warns(UserWarning):
        spectrum = gamma_point_ir_spectrum(
            receiver, drop_below_cm1=-1e9, born_from=donor
        )

    md = spectrum.metadata
    assert md["born_charge_sum"] == pytest.approx(0.0, abs=1e-6)  # the donor's
    assert md["born_charge_sum_local"] == pytest.approx(-2.0, abs=1e-6)
    assert md["born_charge_sum_delta"] == pytest.approx(-2.0, abs=1e-6)
    json.dumps(md)


def test_born_from_is_unaffected_by_an_unreadable_local_lepsilon(cdte, tmp_path):
    """A damaged local file must never cost a valid donor. The two
    diagnostic keys go missing; nothing else changes and nothing warns
    about it."""
    natoms = len(cdte)
    receiver = tmp_path / "ir_charged"
    donor = tmp_path / "ir_neutral"
    _ir_dir(cdte, receiver, np.random.default_rng(5))
    _ir_dir(cdte, donor, np.random.default_rng(6), born=_random_born(natoms, np.random.default_rng(22)))

    # Present enough for _local_lepsilon_output to find it, truncated
    # enough that parsing it cannot work.
    (receiver / "born_charges" / "vasprun.xml").write_text("<modeling><calcul")

    with pytest.warns(UserWarning, match="is being ignored") as caught:
        spectrum = gamma_point_ir_spectrum(
            receiver, drop_below_cm1=-1e9, born_from=donor
        )

    md = spectrum.metadata
    assert "born_charge_sum_local" not in md
    assert "born_charge_sum_delta" not in md
    # The donor was used normally, and nothing complained about the file.
    assert md["born_from"] == str(donor.resolve())
    assert not [w for w in caught if "born_charge_sum_local" in str(w.message)]


def test_born_from_pointing_at_output_dir_is_a_no_op(cdte, tmp_path):
    """Not an approximation, so it must not be described as one -- and it
    must not add donor metadata either."""
    out = tmp_path / "ir"
    _ir_dir(cdte, out, np.random.default_rng(5), born=_random_born(len(cdte), np.random.default_rng(7)))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spectrum = gamma_point_ir_spectrum(out, drop_below_cm1=-1e9, born_from=out)
    assert not [w for w in caught if "are being taken from" in str(w.message)]
    assert set(spectrum.metadata) == _BASE_METADATA_KEYS


def test_born_from_none_is_unchanged(cdte, tmp_path):
    """The regression. Passing born_from=None explicitly must be
    indistinguishable from not passing it at all: same numbers, same
    metadata keys, and no born_from warning anywhere."""
    out = tmp_path / "ir"
    _ir_dir(cdte, out, np.random.default_rng(5), born=_random_born(len(cdte), np.random.default_rng(7)))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        implicit = gamma_point_ir_spectrum(out, drop_below_cm1=-1e9)
        explicit = gamma_point_ir_spectrum(out, drop_below_cm1=-1e9, born_from=None)

    np.testing.assert_array_equal(implicit.positions, explicit.positions)
    np.testing.assert_array_equal(implicit.intensities, explicit.intensities)
    assert set(implicit.metadata) == set(explicit.metadata) == _BASE_METADATA_KEYS
    # Matched on the warning's own words, not on the substring "born_from":
    # tmp_path embeds the test name, and the imaginary-mode warning prints
    # the directory, so that substring is in the output either way.
    assert not [w for w in caught if "are being taken from" in str(w.message)]


def test_born_from_warns_when_the_donor_itself_is_charged(cdte, tmp_path):
    """The cell comparison cannot see this: a -1 donor for a -2 receiver
    is the same cell in every checkable respect. The sum rule is what
    catches it, and it must say the *donor* is the problem."""
    receiver = tmp_path / "ir_charged"
    donor = tmp_path / "ir_donor"
    _ir_dir(cdte, receiver, np.random.default_rng(5))
    natoms = len(cdte)
    born = _random_born(natoms, np.random.default_rng(7)) + np.eye(3) * (-1.0 / natoms)
    _ir_dir(cdte, donor, np.random.default_rng(6), born=born)

    with pytest.warns(UserWarning, match="borrowed from") as caught:
        spectrum = gamma_point_ir_spectrum(
            receiver, drop_below_cm1=-1e9, born_from=donor
        )
    message = "\n".join(str(w.message) for w in caught)
    assert "does not look like a neutral calculation either" in message
    assert spectrum.metadata["born_charge_sum"] == pytest.approx(-1.0, abs=1e-6)


def test_the_lepsilon_gap_is_read_from_the_last_occupations_of_either_file(tmp_path):
    from doped_spectra.ir import lepsilon_gap_info

    assert lepsilon_gap_info(_REAL_IR_DIR / "born_charges")["status"] == "gap"  # real CdTe, ISPIN 1
    table = "  band No.  band energies     occupation \n{}\n\n"
    metal = table.format("      1     -8.8876      2.00000\n      2      1.9000      1.00000\n"
                         "      3      3.0000      0.00000")
    insulator = table.format("      1     -8.8876      2.00000\n      2      1.9000      2.00000\n"
                             "      3      3.0000      0.00000")
    outcar = tmp_path / "metal" / "OUTCAR"
    outcar.parent.mkdir()
    outcar.write_text(f" E-fermi :   2.0\n k-point     1 :  0.0 0.0 0.0\n{metal}")
    record = lepsilon_gap_info(outcar.parent)
    assert record["status"] == "no_gap" and record["partly_filled"] == [
        {"spin": 1, "kpoint": 1, "band": 2, "occupation": 0.5}]  # 1 of 2 at ISPIN 1: half full
    # Only the last printout counts: an early SCF step's smearing is not the answer.
    outcar.write_text(f" E-fermi :   2.0\n k-point     1 :  0.0 0.0 0.0\n{metal}"
                      f" E-fermi :   2.0\n k-point     1 :  0.0 0.0 0.0\n{insulator}")
    assert lepsilon_gap_info(outcar)["status"] == "gap"
    bare = tmp_path / "vasprun.xml"
    bare.write_text(_fake_lepsilon_vasprun(np.zeros((2, 3, 3)), np.eye(3)))
    assert lepsilon_gap_info(bare)["status"] == "unknown"  # no eigenvalues: never assumed either way


def test_born_from_refuses_a_donor_with_no_gap(cdte, tmp_path):
    """Born charges are a linear response, which needs a gap, and nothing
    checked a donor for one. The NFPP donors had none, twice over: run at
    NELECT + 1 with the charged state's NUPDOWN (half-integer spin
    channels), then at integer channels with a band partly filled. Both
    are refused, saying why; a donor with a gap is used, its gap recorded.
    The cell's own LEPSILON without a gap warns: its frequencies stand."""
    from _harmonic import with_charge_header, with_occupations

    receiver = tmp_path / "ir_charged"
    _ir_dir(cdte, receiver, np.random.default_rng(5))
    born = _random_born(len(cdte), np.random.default_rng(7))
    full = [1.0] * 36 + [0.0] * 4  # 72 electrons in 4 Cd + 4 Te, 36 per spin
    metal = [1.0] * 35 + [0.66, 0.34] + [0.0] * 3

    def donor(name, nupdown, occupations=None):
        path = tmp_path / name
        _ir_dir(cdte, path, np.random.default_rng(6), born=born)
        lepsilon = path / "born_charges" / "vasprun.xml"
        text = with_charge_header(lepsilon.read_text(), 72, [(4, "Cd", 12.0), (4, "Te", 6.0)], ispin=2,
                                  nupdown=nupdown)
        lepsilon.write_text(text if occupations is None else with_occupations(text, occupations))
        return path

    with pytest.raises(ValueError, match="NUPDOWN = 1: spin channels of 36.5 and 35.5"):
        gamma_point_ir_spectrum(receiver, born_from=donor("half", 1))
    with pytest.raises(ValueError, match=r"has no gap: 2 band\(s\) partly filled .*spin 1 k-point 1 band 36 at 0.66"):
        gamma_point_ir_spectrum(receiver, born_from=donor("metal", 0, [metal, full]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spectrum = gamma_point_ir_spectrum(receiver, drop_below_cm1=-1e9, born_from=donor("good", 0, [full, full]))
    assert spectrum.metadata["born_charges_gap"]["status"] == "gap"
    assert spectrum.metadata["born_from_charge"]["spin_channels"] == [36, 36]

    own = tmp_path / "ir_own"
    _ir_dir(cdte, own, np.random.default_rng(5), born=born)
    lepsilon = own / "born_charges" / "vasprun.xml"
    lepsilon.write_text(with_occupations(lepsilon.read_text(), [metal]))
    with pytest.warns(UserWarning, match="has no gap: 2 band"):
        spectrum = gamma_point_ir_spectrum(own, drop_below_cm1=-1e9)
    assert spectrum.metadata["born_charges_gap"]["status"] == "no_gap"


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
