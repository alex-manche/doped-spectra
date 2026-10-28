"""The hybrid Hessian (hessian.py): DFT force-constant rows near the
defect, a filler for the rest.

Known answers first. A network of central springs has exact force
constants, so every filler has an exact answer: the clamped filler the
block of the displaced atoms, the bulk and mlip fillers the defect
network's own force constants, whenever everything the defect changed lies
inside R. Then the real CdTe force constants (tests/data/CdTe_bulk_IR/),
embedded into themselves, which must give the bulk back for any R. Then
the refusals.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

pytest.importorskip("phonopy")

from _harmonic import HarmonicCalculator, spring_force_constants, write_harmonic_displacements  # noqa: E402

from doped_spectra import ir  # noqa: E402
from doped_spectra.geometry import sites_within  # noqa: E402
from doped_spectra.hessian import (  # noqa: E402
    HYBRID_HESSIAN_NOTES,
    BulkFiller,
    DisplacementRows,
    MLIPFiller,
    assemble_hybrid_force_constants,
    nac_refusal,
    perpendicular_widths,
    resolve_filler,
    supercell_matrix,
)

A = 3.0  # simple-cubic lattice constant, Angstrom
K1, K2 = 2.0, 0.5  # nearest- and next-nearest-neighbour springs, eV/A^2
REACH = 4.4  # past the a*sqrt(2) = 4.24 A shell, short of a*sqrt(3) = 5.20 A


def _cubic(nx: int, ny: int | None = None, nz: int | None = None) -> Structure:
    return Structure(Lattice.cubic(A), ["Si"], [[0, 0, 0]]) * (nx, ny or nx, nz or nx)


def _neighbour(structure: Structure, i: int, step) -> int:
    """The site one lattice step from site i."""
    target = structure.lattice.get_fractional_coords(structure[i].coords + A * np.asarray(step, float))
    delta = structure.frac_coords - target
    delta -= np.rint(delta)
    return int(np.argmin(np.linalg.norm(delta @ structure.lattice.matrix, axis=1)))


def _springs(structure: Structure, stiff: tuple[int, int] | None = None, factor: float = 3.0) -> np.ndarray:
    """Nearest springs K1 and next-nearest K2; the nearest pair ``stiff``
    is ``factor`` times stiffer: the "defect"."""
    def stiffness(i, j, distance):
        if abs(distance - A) < 1e-3:
            return K1 * (factor if stiff is not None and {i, j} == set(stiff) else 1.0)
        if abs(distance - A * np.sqrt(2)) < 1e-3:
            return K2
        return 0.0

    return spring_force_constants(structure, stiffness, REACH)


def _frequencies(structure: Structure, fc: np.ndarray, atoms=None) -> np.ndarray:
    """Sorted Gamma frequencies (cm^-1) of ``fc`` restricted to ``atoms``,
    by diagonalising the mass-weighted matrix directly, without Phonopy."""
    from scipy.constants import atomic_mass, c, e, pi

    from doped_spectra.phonons import pmg_to_phonopy

    atoms = list(range(len(structure))) if atoms is None else list(atoms)
    block = fc[np.ix_(atoms, atoms)]
    n = len(atoms)
    weights = np.repeat(np.sqrt(np.asarray(pmg_to_phonopy(structure).masses)[atoms]), 3)
    matrix = block.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n) / np.outer(weights, weights)
    eigenvalues = np.linalg.eigvalsh(matrix)
    omega = np.sqrt(np.abs(eigenvalues) * e / (1e-20 * atomic_mass))
    return np.sort(np.sign(eigenvalues) * omega / (2 * pi * c * 100))


def _rows(structure: Structure, fc: np.ndarray, centre, radius: float) -> DisplacementRows:
    """The rows a displace_within run of ``fc`` would give, built directly."""
    displaced = sites_within(structure, centre, radius)
    return DisplacementRows(
        structure=structure, displaced=tuple(displaced), rows=fc[displaced], distance=0.01,
        radius=radius, defect_frac_coords=tuple(float(c) for c in centre), n_calcs=6 * len(displaced),
    )


def _acoustic(frequencies) -> list[float]:
    return sorted(np.asarray(frequencies, dtype=float).tolist(), key=abs)[:3]


# ---------------------------------------------------------------------------
# Spring networks: exact answers for every filler
# ---------------------------------------------------------------------------


def test_every_filler_gives_the_exact_answer_on_a_stiffened_bond(tmp_path):
    """A 4x4x4 simple-cubic spring network whose bond between atom 0 and
    its +x neighbour is three times stiffer, displaced within 3.1 A of
    atom 0: the atom and its six neighbours, the stiff bond included.

    - clamped: the block of those seven atoms, exactly;
    - bulk (the pristine network) and mlip (a potential with the pristine
      or the defect network's force constants): the defect network's own
      modes, all 192 of them, three rigid translations at zero."""
    structure = _cubic(4)
    stiff = (0, _neighbour(structure, 0, [1, 0, 0]))
    defect_fc, bulk_fc = _springs(structure, stiff), _springs(structure)
    out = tmp_path / "network"
    info = write_harmonic_displacements(structure, defect_fc, out, 3.1, structure[0].frac_coords)
    displaced = info["displaced_atoms"]
    assert len(displaced) == 7 and set(stiff) <= set(displaced)

    clamped, _, provenance = ir.gamma_modes(out)
    assert provenance["mode_source"] == "partial_hessian"
    assert provenance["partial_hessian"]["filler"] == "clamped"
    assert np.sort(clamped) == pytest.approx(_frequencies(structure, defect_fc, displaced), abs=1e-4)

    exact = _frequencies(structure, defect_fc)
    bulk_phonon = ir._phonon_with_force_constants(structure, bulk_fc)
    hybrid, eig, provenance = ir.gamma_modes(out, fill=BulkFiller(bulk_phonon))
    assert np.sort(hybrid) == pytest.approx(exact, abs=1e-4)
    assert eig.shape == (192, 64, 3)
    assert max(abs(f) for f in _acoustic(hybrid)) < 1.0
    record = provenance["hybrid_hessian"]
    assert provenance["mode_source"] == "hybrid_hessian" and record["filler"] == "bulk"
    assert record["displaced_atoms"] == displaced
    # Only the two atoms of the stiff bond see a row unlike the bulk's.
    unlike = {e["atom"] for e in record["bulk"]["dft_rows_against_bulk"] if e["relative_difference"] > 1e-6}
    assert unlike == set(stiff)

    pytest.importorskip("ase")
    for potential in (bulk_fc, defect_fc):
        calculator = HarmonicCalculator(structure, potential)
        hybrid, _, provenance = ir.gamma_modes(out, fill=MLIPFiller(calculator))
        assert np.sort(hybrid) == pytest.approx(exact, abs=1e-4)
        assert max(abs(f) for f in _acoustic(hybrid)) < 1.0
        mlip = provenance["hybrid_hessian"]["mlip"]
        assert mlip["force_calls"] == 1 + 6 * (64 - 7)
        assert calculator.calls == mlip["force_calls"] + mlip["conservative_check"]["evaluations"]
        assert mlip["residual_force_max_ev_per_ang"] == pytest.approx(0.0, abs=1e-12)
        assert mlip["calculator"].endswith("HarmonicCalculator")


def test_a_vacancy_neighbour_outside_r_needs_the_whole_self_block(tmp_path):
    """Remove one atom and displace its six nearest neighbours only. Its
    twelve next-nearest neighbours sit outside R with bulk self-terms that
    still hold their spring to the missing atom. Setting each whole
    self-block from the rest of its row removes it exactly. Setting only
    the diagonal components, as Razinkovas et al. do, leaves the
    off-diagonal half of that spring: K2/2 in xy for a bond along [110]."""
    pristine = _cubic(4)
    defect = pristine.copy()
    defect.remove_sites([0])
    exact = _springs(defect)
    rows = _rows(defect, exact, [0, 0, 0], 3.1)
    assert len(rows.displaced) == 6

    filler_fc, record, cutoff = BulkFiller(ir._phonon_with_force_constants(pristine, _springs(pristine))).force_constants(rows)
    assert record["defect_type"] == "vacancy" and record["vacancy_distance_ang"] == pytest.approx(0.0, abs=1e-8)
    fc, assembly = assemble_hybrid_force_constants(rows, filler_fc, cutoff)
    assert np.abs(fc - exact).max() < 1e-10
    asr = assembly["acoustic_sum_rule"]
    # The missing spring is K2 e e^T, of Frobenius norm K2, on each of them.
    assert asr["correction_ev_per_ang2"]["outside"]["max"] == pytest.approx(K2, rel=1e-9)
    assert asr["residual_ev_per_ang2_max"] < 1e-10

    outside = rows.outside()
    off_diagonal = ~np.eye(3, dtype=bool)
    diagonal_only = fc.copy()
    for i in outside:
        diagonal_only[i, i][off_diagonal] = filler_fc[i, i][off_diagonal]
    left = np.linalg.norm(diagonal_only.sum(axis=1), axis=(1, 2)).max()
    assert left == pytest.approx(K2 / np.sqrt(2), rel=1e-9)
    assert np.abs(_frequencies(defect, diagonal_only) - _frequencies(defect, exact)).max() > 1.0


def test_a_smaller_bulk_cell_maps_below_half_its_width():
    """Bulk force constants from a 3x3x3 cell (27 atoms, 9 A across)
    under a 6x3x3 defect cell. The springs reach a*sqrt(2) = 4.24 A, under
    half the width, 4.5 A, so every pair within a 4.4 A cutoff reads one
    periodic image there, and the result is exact. Without a cutoff, or
    with one that takes in the a*sqrt(3) = 5.20 A shell, it is refused; a
    cutoff of 4.6 A still uses no pair past 4.24 A, and is accepted."""
    small = _cubic(3)
    defect = _cubic(6, 3, 3)
    stiff = (0, _neighbour(defect, 0, [1, 0, 0]))
    exact = _springs(defect, stiff)
    rows = _rows(defect, exact, defect[0].frac_coords, 3.1)
    bulk_phonon = ir._phonon_with_force_constants(small, _springs(small))

    filler_fc, record, cutoff = BulkFiller(bulk_phonon, cutoff=4.4).force_constants(rows)
    assert record["same_supercell"] is False
    assert record["supercell_matrix"] == [[2, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert record["half_width_ang"] == pytest.approx(4.5)
    fc, assembly = assemble_hybrid_force_constants(rows, filler_fc, cutoff)
    assert np.abs(fc - exact).max() < 1e-10
    assert assembly["pairs_zeroed"] > 0
    assert max(abs(f) for f in _acoustic(_frequencies(defect, fc))) < 1.0

    for refused in (None, 5.3):
        with pytest.raises(ValueError, match=r"Give a cutoff below 4\.50 A"):
            BulkFiller(bulk_phonon, cutoff=refused).force_constants(rows)
    BulkFiller(bulk_phonon, cutoff=4.6).force_constants(rows)


def test_a_cutoff_zeroes_dft_pairs_too():
    """Precedence: a pair beyond the cutoff is zero whatever its source."""
    structure = _cubic(4)
    fc = _springs(structure)
    rows = _rows(structure, fc, structure[0].frac_coords, 3.1)
    bulk = ir._phonon_with_force_constants(structure, fc)
    filler_fc, _, cutoff = BulkFiller(bulk, cutoff=3.5).force_constants(rows)
    assembled, assembly = assemble_hybrid_force_constants(rows, filler_fc, cutoff)
    distances = structure.distance_matrix
    beyond = distances > 3.5
    assert np.abs(assembled[beyond]).max() == 0.0
    assert assembly["pairs_zeroed"] == int(beyond.sum() // 2)
    # Only the nearest springs survive, so this is the K1-only network.
    nearest = spring_force_constants(structure, lambda i, j, d: K1 if abs(d - A) < 1e-3 else 0.0, REACH)
    assert np.abs(assembled - nearest).max() < 1e-10


# ---------------------------------------------------------------------------
# The real CdTe force constants, embedded into themselves
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_bulk(tmp_path_factory):
    """The real 64-atom CdTe force constants, as a Phonopy object, and a
    copy of the fixture directory they came from."""
    from test_ir import _real_ir

    directory = _real_ir(tmp_path_factory.mktemp("real"))
    return ir.parse_force_sets(directory), directory


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("radius", [2.0, 5.0])
def test_bulk_into_bulk_gives_the_bulk_modes_for_any_radius(tmp_path, real_bulk, radius):
    """Every DFT row is the bulk's here, so the hybrid Hessian is the bulk
    Hessian whatever R is: R = 2 A displaces one atom, R = 5 A seventeen."""
    from test_ir import _partial_dir

    _, bulk_dir = real_bulk
    out, info, _, _ = _partial_dir(tmp_path, radius=radius)
    full = ir.gamma_point_ir_spectrum(bulk_dir)
    hybrid = ir.gamma_point_ir_spectrum(out, fill=BulkFiller(bulk_dir))

    assert hybrid.positions == pytest.approx(full.positions, abs=1e-3)
    assert hybrid.intensities == pytest.approx(full.intensities, rel=1e-4, abs=1e-8)
    record = hybrid.metadata["hybrid_hessian"]
    assert max(abs(f) for f in record["acoustic_cm1"]) < 1.0
    assert record["displaced_atoms"] == info["displaced_atoms"]
    assert record["displace_within_ang"] == radius and record["cutoff_ang"] is None
    assert record["note"] == HYBRID_HESSIAN_NOTES["bulk"]
    bulk = record["bulk"]
    assert bulk["same_supercell"] is True and bulk["defect_type"] is None
    assert bulk["n_atoms_from_bulk"] == 64 - len(info["displaced_atoms"])
    assert bulk["largest_match_distance_ang"] == pytest.approx(0.0, abs=1e-6)
    assert max(e["relative_difference"] for e in bulk["dft_rows_against_bulk"]) < 1e-5


def test_the_antisymmetric_remainder_goes_to_the_pairs_present(real_bulk):
    """Zinc blende has no inversion centre, so its pair blocks need not be
    symmetric: the real second-neighbour Cd-Cd blocks are 0.27 of their
    0.49 eV/A^2 antisymmetric. Remove a Cd and set the self-blocks from
    the rest of each row, and every one of its twelve second neighbours
    is left with an antisymmetric row sum no symmetric self-block can
    take. The pair step removes it exactly, keeps the matrix symmetric,
    leaves zero pairs zero and the self-blocks as they were set."""
    from doped_spectra.hessian import _restore_acoustic_sum_rule

    phonon, _ = real_bulk
    cell = _bulk_cell(real_bulk)
    distances = cell.distance_matrix[0]
    second = np.flatnonzero(np.isclose(distances, 4.627, atol=0.01))
    assert len(second) == 12 and all(cell[j].specie.symbol == "Cd" for j in second)
    blocks = phonon.force_constants[0, second]
    antisymmetric = np.linalg.norm(0.5 * (blocks - blocks.transpose(0, 2, 1)), axis=(1, 2))
    assert antisymmetric.max() == pytest.approx(0.267, abs=0.001)
    assert np.linalg.norm(blocks, axis=(1, 2)).max() == pytest.approx(0.495, abs=0.001)

    keep = list(range(1, len(cell)))
    fc = phonon.force_constants[np.ix_(keep, keep)].copy()
    defect = cell.copy()
    defect.remove_sites([0])
    far = defect.distance_matrix > 6.0
    fc[far] = 0.0
    record = _restore_acoustic_sum_rule(fc, [])
    assert record["antisymmetric_remainder_ev_per_ang2_max"] > 0.1  # the order of the missing blocks' 0.27
    assert record["pair_correction_ev_per_ang2"]["max"] > 0
    assert record["residual_ev_per_ang2_max"] < 1e-10
    assert np.abs(fc.sum(axis=1)).max() < 1e-10
    assert np.abs(fc - fc.transpose(1, 0, 3, 2)).max() < 1e-12
    assert np.abs(fc[far]).max() == 0.0
    index = np.arange(len(keep))
    assert np.abs(fc[index, index] - fc[index, index].transpose(0, 2, 1)).max() < 1e-12
    assert max(abs(f) for f in _acoustic(_frequencies(defect, fc))) < 1.0

    # Nothing to do on a matrix that already obeys the rule.
    before = fc.copy()
    again = _restore_acoustic_sum_rule(fc, [])
    assert again["pair_correction_ev_per_ang2"]["max"] == 0.0
    assert np.abs(fc - before).max() < 1e-12


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_nac_is_allowed_only_with_the_bulk_filler_and_no_pair_zeroed(tmp_path, real_bulk):
    from test_ir import _partial_dir

    phonon, _ = real_bulk
    out, _, fc, real = _partial_dir(tmp_path, radius=3.0)
    plain = ir.gamma_point_ir_spectrum(out, fill=BulkFiller(phonon))
    with_nac = ir.gamma_point_ir_spectrum(out, fill=BulkFiller(phonon), nac=True)
    assert with_nac.positions == pytest.approx(plain.positions, abs=1e-8)
    assert with_nac.metadata["nac"] is True

    with pytest.raises(ValueError, match="the cutoff zeroed"):
        ir.gamma_point_ir_spectrum(out, fill=BulkFiller(phonon, cutoff=5.0), nac=True)
    with pytest.raises(ValueError, match="refused with the mlip filler"):
        ir.gamma_point_ir_spectrum(out, fill=MLIPFiller(object()), nac=True)
    with pytest.raises(ValueError, match="needs the full force constants"):
        ir.gamma_point_ir_spectrum(out, nac=True)
    assert nac_refusal("bulk", 0) is None


def _cdte_rows(structure: Structure, radius: float = 3.0, centre=None) -> DisplacementRows:
    centre = structure[0].frac_coords if centre is None else centre
    return _rows(structure, np.zeros((len(structure),) * 2 + (3, 3)), centre, radius)


def _bulk_cell(real_bulk) -> Structure:
    from doped_spectra.phonons import phonopy_to_pmg

    return phonopy_to_pmg(real_bulk[0].supercell)


def _far_from(structure: Structure, i: int, species: str) -> int:
    distances = structure.distance_matrix[i]
    return int(max((j for j in range(len(structure)) if structure[j].specie.symbol == species),
                   key=lambda j: distances[j]))


def test_a_substituent_or_interstitial_outside_r_is_refused(real_bulk):
    bulk = _bulk_cell(real_bulk)
    far_cd = _far_from(bulk, 0, "Cd")

    substituted = bulk.copy()
    substituted.replace(far_cd, "Zn")
    with pytest.raises(ValueError, match=r"substitution \(Zn, atom \d+\).*outside R = 3 A"):
        BulkFiller(real_bulk[0]).force_constants(_cdte_rows(substituted))

    antisite = bulk.copy()
    antisite.replace(far_cd, "Te")
    with pytest.raises(ValueError, match=r"substitution \(Te, atom \d+\)"):
        BulkFiller(real_bulk[0]).force_constants(_cdte_rows(antisite))

    interstitial = bulk.copy()
    # A tetrahedral interstitial site of zinc blende, far from atom 0.
    interstitial.append("Te", [0.375, 0.375, 0.375])
    with pytest.raises(ValueError, match=r"interstitial \(Te, atom \d+\)"):
        BulkFiller(real_bulk[0]).force_constants(_cdte_rows(interstitial))

    # Inside R the same substituent is accepted: its rows are DFT's.
    rows = _cdte_rows(substituted, radius=3.0, centre=substituted[far_cd].frac_coords)
    _, record, _ = BulkFiller(real_bulk[0]).force_constants(rows)
    assert record["defect_type"] == "substitution" and record["defect_site_index"] == far_cd


def test_an_atom_of_a_species_the_bulk_lacks_is_left_out_before_doped_sees_it(monkeypatch):
    """At pymatgen 2025.10.7 doped's site mapping crashes on a species the
    bulk lacks (no sites to measure distances to), so a substituent such as
    Zn in CdTe could not use the bulk filler at all. It is left out of the
    mapping, as an atom with no site of its species always was."""
    import doped.utils.parsing as parsing

    from doped_spectra.hessian import _map_to_bulk

    bulk = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    ) * 2
    defect = bulk.copy()
    zn = next(i for i, site in enumerate(defect) if site.specie.symbol == "Cd")
    defect.replace(zn, "Zn")

    real = parsing.get_site_mapping_indices

    def host_species_only(struct1, struct2, **kwargs):
        foreign = {e.symbol for e in struct1.composition.elements} - {
            e.symbol for e in struct2.composition.elements
        }
        assert not foreign, f"doped was handed {foreign}, which the bulk lacks"
        return real(struct1, struct2, **kwargs)

    monkeypatch.setattr(parsing, "get_site_mapping_indices", host_species_only)
    mapping = _map_to_bulk(defect, bulk, list(range(len(defect))))
    assert set(mapping) == set(range(len(defect))) - {zn}
    assert all(bulk[b].specie == defect[i].specie and d < 1e-8 for i, (b, d) in mapping.items())
    assert _map_to_bulk(defect, bulk, [zn]) == {}


def test_a_vacancy_outside_r_or_a_complex_is_refused(real_bulk):
    bulk = _bulk_cell(real_bulk)
    far_cd = _far_from(bulk, 0, "Cd")

    vacancy = bulk.copy()
    vacancy.remove_sites([far_cd])
    with pytest.raises(ValueError, match=r"vacancy's missing Cd sat .* outside R = 3 A"):
        BulkFiller(real_bulk[0]).force_constants(_cdte_rows(vacancy))

    pair = bulk.copy()
    pair.remove_sites([far_cd, _far_from(bulk, 0, "Te")])
    with pytest.raises(ValueError, match="doped could not name this cell"):
        BulkFiller(real_bulk[0]).force_constants(_cdte_rows(pair))


def test_an_atom_the_defect_moved_far_must_lie_inside_r(real_bulk):
    """Same composition as the bulk (a polaron, say): no defect site to
    check, but an atom outside R moved 0.8 A cannot take bulk values."""
    bulk = _bulk_cell(real_bulk)
    moved = bulk.copy()
    far = _far_from(bulk, 0, "Te")
    moved.translate_sites([far], [0.8, 0.0, 0.0], frac_coords=False)
    with pytest.raises(ValueError, match=rf"Atom {far} \(Te\).*sits 0\.80 A from the nearest free bulk site"):
        BulkFiller(real_bulk[0]).force_constants(_cdte_rows(moved))

    shifted = bulk.copy()
    shifted.translate_sites([far], [0.3, 0.0, 0.0], frac_coords=False)
    _, record, _ = BulkFiller(real_bulk[0]).force_constants(_cdte_rows(shifted))
    assert record["largest_match_distance_ang"] == pytest.approx(0.3, abs=1e-4)
    assert record["largest_match_atom"] == far


def test_supercell_matrix_takes_another_basis_and_refuses_a_rotation_or_a_larger_bulk():
    """Only Cartesian positions matter, so another basis for the same
    lattice is the same supercell; a rotated crystal, a mirrored cell or a
    bulk cell larger than the defect cell is not."""
    cubic = Lattice.cubic(6.5)
    assert supercell_matrix(Lattice.cubic(13.0), cubic).tolist() == np.diag([2, 2, 2]).tolist()
    rotated = Lattice(np.array([[0.0, 13.0, 0.0], [-13.0, 0.0, 0.0], [0.0, 0.0, 13.0]]))
    assert supercell_matrix(rotated, cubic).tolist() == [[0, 2, 0], [-2, 0, 0], [0, 0, 2]]
    with pytest.raises(ValueError, match="not an integer supercell"):
        supercell_matrix(Lattice.cubic(13.0), Lattice.cubic(13.0 * 1.2))
    with pytest.raises(ValueError, match="not an integer supercell"):
        supercell_matrix(Lattice.cubic(6.5), Lattice.cubic(13.0))
    tilted = Lattice(np.array([[13.0, 0.5, 0.0], [0.0, 13.0, 0.0], [0.0, 0.0, 13.0]]))
    with pytest.raises(ValueError, match="same orientation"):
        supercell_matrix(tilted, cubic)
    mirrored = Lattice(np.diag([13.0, 13.0, -13.0]))
    with pytest.raises(ValueError, match="mirrored"):
        supercell_matrix(mirrored, cubic)
    assert perpendicular_widths(Lattice.cubic(6.5)) == pytest.approx([6.5] * 3)


def test_fillers_are_named_and_fill_applies_to_displace_within_only(tmp_path, real_bulk):
    assert resolve_filler(None).name == resolve_filler("clamped").name == "clamped"
    with pytest.raises(ValueError, match="BulkFiller"):
        resolve_filler("bulk")
    with pytest.raises(ValueError, match="MLIPFiller"):
        resolve_filler("mlip")
    with pytest.raises(ValueError, match="fill must be one of"):
        resolve_filler("springs")

    _, bulk_dir = real_bulk
    with pytest.raises(ValueError, match="applies to a displace_within calculation"):
        ir.gamma_modes(bulk_dir, fill=BulkFiller(bulk_dir))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        freqs, _, provenance = ir.gamma_modes(bulk_dir, fill="clamped")
    assert provenance["mode_source"] == "finite_displacement"


def test_a_partial_hessian_directory_cannot_be_the_bulk(tmp_path):
    structure = _cubic(3)
    out = tmp_path / "partial"
    write_harmonic_displacements(structure, _springs(structure), out, 3.1, structure[0].frac_coords)
    with pytest.raises(ValueError, match="force constants must be complete"):
        BulkFiller(out).force_constants(_rows(structure, _springs(structure), structure[0].frac_coords, 3.1))


def test_the_bulk_calculation_is_read_and_left_as_it_was(tmp_path):
    """The bulk is only borrowed: nothing is written into it, so a
    read-only one works (parse_force_sets would write FORCE_SETS there)."""
    import os
    import shutil

    from test_ir import _REAL_IR_DIR

    from doped_spectra.hessian import _bulk_phonon

    bulk = tmp_path / "bulk"
    shutil.copytree(_REAL_IR_DIR, bulk, ignore=shutil.ignore_patterns("FORCE_SETS"))
    os.chmod(bulk, 0o555)
    try:
        phonon, record = _bulk_phonon(bulk)
    finally:
        os.chmod(bulk, 0o755)
    assert phonon.force_constants is not None and record["bulk_mode_source"] == "finite_displacement"
    assert not (bulk / "FORCE_SETS").exists()
