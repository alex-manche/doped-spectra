"""Force-constant embedding into a larger cell (``embedding.py``).

The known answer is a zinc-blende lattice of nearest-neighbour springs,
whose force constants are exact in a cell of any size, with a defect that
changes the springs it touches: a stiffer substituent, a vacancy, an
interstitial. The embedded force constants must then be those of the same
model built directly in the target cell. Then the hybrid Hessian of
``hessian.py`` as the special case target = defect cell, real CdTe with
its Born charges for the non-analytic term, and AbiPy's ``Embedded_phonons``
on the same two Phonopy objects (``parity`` extra, test-time only).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

pytest.importorskip("phonopy")
pytest.importorskip("doped")

from phonopy import Phonopy  # noqa: E402

from doped_spectra import embedding as emb  # noqa: E402
from doped_spectra import lineshape as ls  # noqa: E402
from doped_spectra.geometry import sites_within  # noqa: E402
from doped_spectra.hessian import BulkFiller, DisplacementRows, assemble_hybrid_force_constants  # noqa: E402
from doped_spectra.phonons import THZ_TO_CM1, phonopy_to_pmg, pmg_to_phonopy  # noqa: E402

DATA = Path(__file__).parent / "data"
requires_abipy = pytest.mark.skipif(
    importlib.util.find_spec("abipy") is None, reason="abipy not installed: the parity extra")

A = 5.4  # cubic cell edge; nearest neighbours 2.34 A apart
BOND = 2.6
STIFFNESS = {frozenset(("Si", "C")): 8.0, frozenset(("Ge", "C")): 14.0, frozenset(("Si", "N")): 5.0,
             frozenset(("C", "N")): 5.0, frozenset(("Ge", "N")): 5.0}


def _unit() -> Structure:
    return Structure.from_spacegroup("F-43m", Lattice.cubic(A), ["Si", "C"], [[0, 0, 0], [0.25, 0.25, 0.25]])


def _model(structure: Structure, reference: Structure | None = None) -> np.ndarray:
    """Force constants of the spring model on ``structure``: a central
    spring and a small isotropic term on every bond shorter than ``BOND``,
    its stiffness set by the two species. Bond directions come from
    ``reference`` (the same atoms on their ideal sites) when given, so a
    relaxed geometry has the force constants of the ideal one."""
    geometry = reference or structure
    n = len(structure)
    fc = np.zeros((n, n, 3, 3))
    lattice = geometry.lattice
    distances = np.asarray(geometry.distance_matrix)
    for i in range(n):
        for j in np.flatnonzero((distances[i] < BOND) & (np.arange(n) > i)):
            k = STIFFNESS[frozenset((structure[i].specie.symbol, structure[int(j)].specie.symbol))]
            _, image = lattice.get_distance_and_image(geometry[i].frac_coords, geometry[int(j)].frac_coords)
            bond = lattice.get_cartesian_coords(geometry[int(j)].frac_coords + image - geometry[i].frac_coords)
            bond /= np.linalg.norm(bond)
            block = k * np.outer(bond, bond) + 0.15 * k * np.eye(3)
            fc[i, i] += block
            fc[j, j] += block
            fc[i, j] -= block
            fc[j, i] -= block
    return fc


def _phonon(structure: Structure, fc: np.ndarray, supercell=(1, 1, 1)) -> Phonopy:
    phonon = Phonopy(pmg_to_phonopy(structure), supercell_matrix=np.diag(supercell), primitive_matrix=np.eye(3))
    phonon.force_constants = fc
    return phonon


@pytest.fixture(scope="module")
def bulk() -> Phonopy:
    """Bulk force constants in a 2x2x2 supercell (64 atoms) of the cubic cell."""
    phonon = Phonopy(pmg_to_phonopy(_unit()), supercell_matrix=np.diag([2, 2, 2]), primitive_matrix=np.eye(3))
    phonon.force_constants = _model(phonopy_to_pmg(phonon.supercell))
    return phonon


def _defect_cell(kind: str, relax: float = 0.0) -> tuple[Structure, Structure, np.ndarray]:
    """A 64-atom defect cell, the same atoms on ideal sites, and the
    defect's fractional coordinates. ``relax`` moves the defect's
    neighbours by that many Angstrom, outwards."""
    ideal = _unit()
    ideal.make_supercell([2, 2, 2])
    site = next(i for i, s in enumerate(ideal) if s.specie.symbol == "Si"
                and np.allclose(s.frac_coords, [0.5, 0.5, 0.5]))
    centre = np.array(ideal[site].frac_coords)
    neighbours = [i for i in sites_within(ideal, centre, BOND) if i != site]
    if kind == "substitution":
        ideal.replace(site, "Ge")
    elif kind == "interstitial":
        centre = centre + np.array([0.25, 0.25, 0.25]) / 2 + np.array([0.125, 0.125, 0.125])  # an empty tetrahedral site
        neighbours = sites_within(ideal, centre, BOND)
        ideal.append("N", centre)
    relaxed = ideal.copy()
    for i in neighbours:
        _, image = ideal.lattice.get_distance_and_image(centre, ideal[i].frac_coords)
        away = ideal.lattice.get_cartesian_coords(ideal[i].frac_coords + image - centre)
        relaxed.translate_sites([i], relax * away / np.linalg.norm(away), frac_coords=False, to_unit_cell=False)
    if kind == "vacancy":
        ideal.remove_sites([site])
        relaxed.remove_sites([site])
    return relaxed, ideal, centre


def _frequencies(phonon: Phonopy) -> np.ndarray:
    """Gamma frequencies (cm^-1) of the phonon's whole supercell."""
    whole = Phonopy(phonon.supercell, supercell_matrix=np.eye(3, dtype=int), primitive_matrix=np.eye(3),
                    is_symmetry=False)
    whole.force_constants = np.asarray(phonon.force_constants)
    whole.run_qpoints([[0, 0, 0]])
    return np.sort(whole.qpoints.frequencies[0]) * THZ_TO_CM1


# ---------------------------------------------------------------------------
# Bulk into bulk
# ---------------------------------------------------------------------------


def test_bulk_force_constants_are_exact_in_the_target_cell(bulk):
    target, record = emb.bulk_in_target_cell(bulk, Lattice.cubic(3 * A))
    structure = phonopy_to_pmg(target.supercell)
    assert len(structure) == 216
    np.testing.assert_allclose(target.force_constants, _model(structure), atol=1e-9)
    assert record["bulk_range_ang"] == pytest.approx(A) and record["bulk_supercell_atoms"] == 64
    assert record["non_analytic_term"].startswith("none")
    with pytest.raises(ValueError, match="whole number"):
        emb.bulk_in_target_cell(bulk, Lattice.cubic(2.5 * A))


@pytest.mark.parametrize("r_defect", [2.0, 2.6])
def test_bulk_embedded_into_bulk_is_bulk_folded_to_gamma(bulk, r_defect):
    """Whatever R_d, embedding the pristine cell gives the bulk modes at
    the q-points commensurate with the target cell."""
    pristine = phonopy_to_pmg(bulk.supercell)
    defect = _phonon(pristine, np.asarray(bulk.force_constants))
    result = emb.embed_force_constants(defect, bulk, [0.5, 0.5, 0.5], r_defect=r_defect, target=(2, 1, 1))
    assert len(result.structure) == 128 and result.record["sites_removed"] == 0 == result.record["atoms_added"]
    # The target is 4x2x2 cubic cells; q in units of the cubic cell's reciprocal vectors.
    bulk.run_qpoints([[i / 4, j / 2, k / 2] for i in range(4) for j in range(2) for k in range(2)])
    folded = np.sort(np.concatenate(bulk.qpoints.frequencies)) * THZ_TO_CM1
    np.testing.assert_allclose(_frequencies(result.phonon), folded, atol=1e-4)
    assert result.record["acoustic_sum_rule"]["residual_ev_per_ang2_max"] < 1e-10


# ---------------------------------------------------------------------------
# A defect: exact when R_d covers what the defect changed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["substitution", "vacancy", "interstitial"])
@pytest.mark.parametrize("target", [(1, 1, 1), (2, 1, 1), (2, 2, 2)])
def test_embedded_defect_is_the_model_in_the_target_cell(bulk, kind, target):
    structure, ideal, centre = _defect_cell(kind)
    defect = _phonon(structure, _model(structure))
    result = emb.embed_force_constants(defect, bulk, centre, r_defect=2.6, target=target)
    n = 64 * int(np.prod(target)) + {"substitution": 0, "vacancy": -1, "interstitial": 1}[kind]
    assert len(result.structure) == n and result.record["embedded_atoms"] == n
    np.testing.assert_allclose(result.phonon.force_constants, _model(result.structure), atol=1e-8)
    assert result.record["defect_type"] == kind
    assert result.record["target_is_defect_cell"] is (target == (1, 1, 1))
    # Three rigid translations, numerically zero after the sum rule.
    frequencies = _frequencies(result.phonon)
    assert np.abs(frequencies[:3]).max() < 1.0 and frequencies[3] > 20
    expected = {"substitution": (1, 1, 1, 0), "vacancy": (1, 0, 0, 0), "interstitial": (0, 1, 0, 1)}[kind]
    record = result.record
    assert (record["sites_removed"], record["atoms_added"], record["added_atoms_on_a_removed_site"],
            record["added_atoms_without_bulk_force_constants"]) == expected


def test_relaxed_atoms_keep_their_positions_and_the_mapping_is_reported(bulk):
    structure, ideal, centre = _defect_cell("vacancy", relax=0.12)
    defect = _phonon(structure, _model(structure, reference=ideal))
    result = emb.embed_force_constants(defect, bulk, centre, r_defect=2.6, target=(2, 2, 1))
    mapping = result.mapping()
    assert mapping["same_cell"] is False and len(mapping["indices"]) == len(structure)
    # Every defect-cell atom sits where it sat, relative to the defect.
    for d, i in enumerate(mapping["indices"]):
        assert result.structure[int(i)].specie == structure[d].specie
        a = structure.lattice.get_distance_and_image(centre, structure[d].frac_coords)[0]
        b = result.structure.lattice.get_distance_and_image(result.defect_frac_coords,
                                                            result.structure[int(i)].frac_coords)[0]
        assert a == pytest.approx(b, abs=1e-8)
    assert result.record["largest_mapping_residual_ang"] < 1e-6  # the atoms outside R_d did not move
    # lineshape.map_onto_phonon_cell finds the same atoms from the geometry alone.
    found = ls.map_onto_phonon_cell(structure, result.structure, centre, result.defect_frac_coords)
    np.testing.assert_array_equal(found["indices"], mapping["indices"])


def test_a_small_r_defect_misses_part_of_the_defect(bulk):
    """With R_d inside the first shell the substituent's stiffer bonds are
    not taken from the defect cell, and the result is not the model."""
    structure, _, centre = _defect_cell("substitution")
    defect = _phonon(structure, _model(structure))
    result = emb.embed_force_constants(defect, bulk, centre, r_defect=1.0, target=(2, 1, 1))
    assert np.abs(np.asarray(result.phonon.force_constants) - _model(result.structure)).max() > 1.0
    assert result.record["atoms_within_r_defect"] == 1


# ---------------------------------------------------------------------------
# One code path with the hybrid Hessian
# ---------------------------------------------------------------------------


def test_target_equal_to_the_defect_cell_is_the_hybrid_hessian(bulk):
    """``pair_rule="either"`` in the defect's own cell is
    ``assemble_hybrid_force_constants`` with the bulk filler, to rounding.
    The defect force constants are perturbed everywhere so that the two
    would differ if they chose their pairs differently."""
    structure, _, centre = _defect_cell("vacancy", relax=0.05)
    rng = np.random.default_rng(0)
    noise = rng.normal(scale=0.05, size=(len(structure),) * 2 + (3, 3))
    fc = _model(structure) + noise + noise.transpose(1, 0, 3, 2)
    radius = 4.6
    displaced = sites_within(structure, centre, radius)
    rows = DisplacementRows(structure=structure, displaced=tuple(displaced), rows=fc[displaced], distance=0.01,
                            radius=radius, defect_frac_coords=tuple(centre), n_calcs=6 * len(displaced))
    filler_fc, _, cutoff = BulkFiller(bulk).force_constants(rows)
    hybrid, hybrid_record = assemble_hybrid_force_constants(rows, filler_fc, cutoff)

    result = emb.embed_force_constants(rows, bulk, centre, r_defect=radius, target=(1, 1, 1), pair_rule="either")
    order = result.mapping()["indices"]
    embedded = np.asarray(result.phonon.force_constants)[np.ix_(order, order)]
    np.testing.assert_allclose(embedded, hybrid, atol=1e-10)
    assert result.record["acoustic_sum_rule"]["method"] == hybrid_record["acoustic_sum_rule"]["method"]

    # The full defect force constants, with R_d covering every pair the rows hold, give the same.
    full = emb.embed_force_constants(_phonon(structure, fc), bulk, centre, r_defect=radius, pair_rule="either")
    np.testing.assert_allclose(np.asarray(full.phonon.force_constants)[np.ix_(order, order)], hybrid, atol=1e-10)

    with pytest.raises(ValueError, match="larger than the radius the displacement runs covered"):
        emb.embed_force_constants(rows, bulk, centre, r_defect=5.0, pair_rule="either")


# ---------------------------------------------------------------------------
# The radii and the refusals
# ---------------------------------------------------------------------------


def test_radii_are_checked_against_the_defect_cell(bulk):
    structure, _, centre = _defect_cell("substitution")
    defect = _phonon(structure, _model(structure))
    with pytest.raises(ValueError, match=r"not below half the defect cell's smallest perpendicular width \(5.40 A\)"):
        emb.embed_force_constants(defect, bulk, centre, r_defect=5.4, target=(2, 1, 1))
    # In the defect's own cell the force constants are the cell's, images and all: no limit.
    whole = emb.embed_force_constants(defect, bulk, centre, r_defect=9.5)
    order = whole.mapping()["indices"]
    np.testing.assert_allclose(np.asarray(whole.phonon.force_constants)[np.ix_(order, order)],
                               defect.force_constants, atol=1e-8)
    # Two atoms within R_d on opposite sides of the defect: their force constant is an image's.
    with pytest.raises(ValueError, match=r"nearer periodic image. Keep r_defect below 2.70 A"):
        emb.embed_force_constants(defect, bulk, centre, r_defect=4.0, target=(2, 2, 2))
    ok = emb.embed_force_constants(defect, bulk, centre, r_defect=4.0, r_bulk=5.0, target=(2, 1, 1))
    assert ok.record["r_bulk_ang"] == 5.0 and ok.record["pairs_zeroed"] > 0
    assert ok.record["longest_defect_pair_ang"] < 5.0
    np.testing.assert_allclose(ok.phonon.force_constants, _model(ok.structure), atol=1e-8)  # springs end at 2.6 A
    for bad in (dict(r_defect=-1.0), dict(r_defect=2.0, r_bulk=0.0), dict(r_defect=2.0, pair_rule="any"),
                dict(r_defect=2.0, target=(0, 1, 1))):
        with pytest.raises(ValueError):
            emb.embed_force_constants(defect, bulk, centre, **bad)


def test_a_defect_outside_r_defect_is_refused(bulk):
    structure, _, centre = _defect_cell("substitution")
    defect = _phonon(structure, _model(structure))
    elsewhere = centre + np.array([0.25, 0.25, 0.0])
    with pytest.raises(ValueError, match="outside R = 2 A"):
        emb.embed_force_constants(defect, bulk, elsewhere, r_defect=2.0)


def test_size_guard_and_cost(bulk):
    structure, _, centre = _defect_cell("vacancy")
    defect = _phonon(structure, _model(structure))
    with pytest.raises(ValueError, match=r"about 4032 atoms: .* GB .* max_atoms = 4000"):
        emb.embed_force_constants(defect, bulk, centre, r_defect=2.6, target=(4, 4, 4))
    cost = emb.diagonalisation_cost(1500)
    assert cost["matrix_size"] == 4500 and cost["memory_gb"] == pytest.approx(0.486)
    assert emb.diagonalisation_cost(2000)["operations_relative_to_1000_atoms"] == pytest.approx(8.0)
    result = emb.embed_force_constants(defect, bulk, centre, r_defect=2.6, target=(2, 1, 1))
    assert result.record["cost"]["n_atoms"] == 127


def test_inputs_that_are_not_force_constants(bulk):
    structure, _, centre = _defect_cell("vacancy")
    with pytest.raises(ValueError, match="Phonopy object with force constants"):
        emb.embed_force_constants(Phonopy(pmg_to_phonopy(structure), supercell_matrix=np.eye(3, dtype=int), primitive_matrix=np.eye(3)),
                                  bulk, centre, r_defect=2.6)
    defect = _phonon(structure, _model(structure))
    other = structure.copy()
    other.replace(0, "Ge")
    with pytest.raises(ValueError, match="does not have the atoms of the force constants"):
        emb.embed_force_constants(defect, bulk, centre, r_defect=2.6, defect_structure=other)


# ---------------------------------------------------------------------------
# Convergence with the target size
# ---------------------------------------------------------------------------


def test_huang_rhys_factor_converges_with_target_size(bulk):
    """The same forces on the defect's neighbours, in targets of 63, 511
    and 1727 atoms: S moves less at each step, and the sideband fills in."""
    structure, ideal, centre = _defect_cell("vacancy", relax=0.05)
    defect = _phonon(structure, _model(structure, reference=ideal))
    forces = np.zeros((len(structure), 3))
    for i in sites_within(structure, centre, BOND):
        _, image = structure.lattice.get_distance_and_image(centre, structure[i].frac_coords)
        away = structure.lattice.get_cartesian_coords(structure[i].frac_coords + image - centre)
        forces[i] = 0.8 * away / np.linalg.norm(away)  # a breathing force on the four neighbours

    totals, distinct = [], []
    for multiple in (1, 2, 3):
        result = emb.embed_force_constants(defect, bulk, centre, r_defect=2.6, target=(multiple,) * 3)
        modes = ls.PhononModes.from_phonopy(result.phonon)
        factors = ls.huang_rhys_factors(modes, forces=forces, forces_at="Ae", mapping=result.mapping())
        totals.append(factors["S_total"])
        distinct.append(int((factors["S"] > 1e-6 * factors["S_total"]).sum()))
    # The steps shrink: the long-wavelength modes that carry most of S here are sampled more finely.
    assert abs(totals[2] - totals[1]) < 0.5 * abs(totals[1] - totals[0])
    assert abs(totals[2] - totals[1]) < 0.05 * totals[2]
    assert distinct[0] < distinct[1] < distinct[2]


# ---------------------------------------------------------------------------
# A polar host: real CdTe, with its Born charges
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cdte():
    import warnings

    from doped_spectra import ir
    from doped_spectra.ir import _mode_phonon

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        phonon, _ = _mode_phonon(DATA / "CdTe_bulk_IR", write_force_sets=False)
        born, epsilon = ir.parse_born_charges(DATA / "CdTe_bulk_IR")
    from phonopy.interface.calculator import get_calculator_physical_units

    return phonon, {"born": born, "dielectric": epsilon, "factor": get_calculator_physical_units("vasp").nac_factor}


def test_cdte_non_analytic_term_at_the_folded_points_not_at_gamma(cdte):
    """Real CdTe force constants (64 atoms) into a cell twice as long.

    Without Born charges the target's top mode is the 64-atom force
    constants interpolated to the folded point q = (1/2, 0, 0) of that
    cell: 157.3 cm^-1, already above the TO at Gamma (139.3), because a
    supercell's force constants hold the dipole interaction within their
    own range. With Born charges the interpolation sums it properly there:
    161.7 cm^-1. Nothing is added at q = 0, so the TO modes of the 64-atom
    Gamma point are all still in the target's spectrum."""
    phonon, nac = cdte
    lattice = phonopy_to_pmg(phonon.supercell).lattice
    target_lattice = Lattice(np.diag([2, 1, 1]) @ lattice.matrix)

    plain, record = emb.bulk_in_target_cell(phonon, target_lattice)
    assert record["non_analytic_term"].startswith("none") and record["bulk_range_ang"] == pytest.approx(6.543, abs=1e-3)
    phonon.run_qpoints([[0, 0, 0], [0.5, 0, 0]])
    folded = np.sort(np.concatenate(phonon.qpoints.frequencies)) * THZ_TO_CM1
    np.testing.assert_allclose(_frequencies(plain), folded, atol=1e-3)
    top_without = _frequencies(plain)[-1]
    assert top_without == pytest.approx(157.3, abs=0.2)

    phonon.nac_params = nac
    try:
        polar, record = emb.bulk_in_target_cell(phonon, target_lattice)
        assert record["non_analytic_term"].startswith("included at the commensurate q != 0")
        phonon.run_qpoints([[0.5, 0, 0]])
        at_half = np.sort(phonon.qpoints.frequencies[0]) * THZ_TO_CM1
    finally:
        phonon.nac_params = None
    with_nac = _frequencies(polar)
    assert with_nac[-1] == pytest.approx(161.7, abs=0.2)
    assert with_nac[-1] == pytest.approx(at_half[-1], abs=1e-3)
    # The target's own Gamma is untouched: the TO modes of the 64-atom Gamma are all still there.
    phonon.run_qpoints([[0, 0, 0]])
    gamma = np.sort(phonon.qpoints.frequencies[0]) * THZ_TO_CM1
    for frequency in gamma[-3:]:
        assert np.abs(with_nac - frequency).min() < 1e-3


# ---------------------------------------------------------------------------
# Parity with Lumabi
# ---------------------------------------------------------------------------


def _whole(phonon: Phonopy) -> Phonopy:
    """The phonon's supercell as a Phonopy object of its own, so that its
    Gamma point is the whole cell's."""
    whole = Phonopy(phonon.supercell, supercell_matrix=np.eye(3, dtype=int), primitive_matrix=np.eye(3),
                    is_symmetry=False)
    whole.force_constants = np.asarray(phonon.force_constants)
    return whole


@requires_abipy
@pytest.mark.parametrize("kind", ["substitution", "vacancy"])
@pytest.mark.parametrize("noise_scale", [0.0, 0.02])
def test_parity_with_abipy_embedded_phonons(bulk, kind, noise_scale):
    """The same pristine and defect Phonopy objects into
    ``abipy.embedding.embedding_ifc.Embedded_phonons`` and into this
    module: frequencies, localisation ratios and the Huang-Rhys factor of
    the same forces agree.

    AbiPy takes the pristine object already in the target cell; it is
    given the one this module interpolates. Its ``rc_2`` is R_d, with the
    same meaning: a pair takes the defect value when both atoms are within
    rc_2 of the defect.

    Its ``rc_1`` is **not** compared. On this lattice, whose springs end
    at 2.34 A, ``rc_1`` = 3, 5 and 8 A each leave 368 of the 1536 pairs,
    11 A leaves 472, and the cell acquires modes at 246i cm^-1: whatever
    it measures, it is not the separation of the pair, which is what
    Razinkovas et al.'s r_c1 and ``r_bulk`` here are. It is set large
    enough to do nothing (the AbiPy Book does not use it either). With no
    second radius, R_d must stay below a quarter of the defect cell's
    width here, a limit AbiPy does not have (``embedding.py``, part 3).

    The sum rule. AbiPy restores it on the alpha = alpha components of
    each self-term (the AbiPy Book's Eq. 53, as Razinkovas et al.); this
    package sets the whole 3x3 self-block and removes the antisymmetric
    remainder (``hessian.py``, part 2). On force constants whose row sums
    have no off-diagonal part (``noise_scale=0``: central springs) the two
    agree to 1e-3 cm^-1. With random noise on the defect cell's force
    constants they do not: AbiPy's rigid translations are left at up to
    3 cm^-1, this package's at zero, and the other modes differ by up to
    0.5 cm^-1.
    """
    import contextlib
    import io
    import warnings

    structure, ideal, centre = _defect_cell(kind, relax=0.03)
    rng = np.random.default_rng(1)
    noise = rng.normal(scale=noise_scale, size=(len(structure),) * 2 + (3, 3))
    defect = _phonon(structure, _model(structure, reference=ideal) + noise + noise.transpose(1, 0, 3, 2))
    r_defect, target = 2.6, (2, 2, 1)
    ours = emb.embed_force_constants(defect, bulk, centre, r_defect=r_defect, target=target)

    pristine, _ = emb.bulk_in_target_cell(bulk, Lattice(np.diag(target) @ structure.lattice.matrix))
    pristine_structure = phonopy_to_pmg(pristine.supercell)
    centre_cart = structure.lattice.get_cartesian_coords(centre)
    site = int(np.argmin([pristine_structure.lattice.get_distance_and_image(
        pristine_structure.lattice.get_fractional_coords(centre_cart), s.frac_coords)[0] for s in pristine_structure]))
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        from abipy.embedding.embedding_ifc import Embedded_phonons

        theirs = Embedded_phonons.from_phonopy_instances(
            phonopy_pristine=pristine, phonopy_defect=defect, structure_defect_wo_relax=ideal,
            main_defect_coords_in_pristine=centre_cart, main_defect_coords_in_defect=centre_cart,
            substitutions_list=[[site, "Ge"]] if kind == "substitution" else None,
            vacancies_list=[site] if kind == "vacancy" else None,
            cut_off_mode="manual", rc_1=100.0, rc_2=r_defect, verbose=0, asr=True)
    theirs = _whole(theirs)

    ours_frequencies, theirs_frequencies = _frequencies(ours.phonon), _frequencies(theirs)
    assert np.abs(ours_frequencies[:3]).max() < 1e-3
    if noise_scale:
        assert 0.5 < np.abs(theirs_frequencies[:3]).max() < 5.0
        assert np.abs(ours_frequencies[3:] - theirs_frequencies[3:]).max() < 1.0
        return
    np.testing.assert_allclose(ours_frequencies, theirs_frequencies, atol=1e-3)

    forces = np.random.default_rng(2).normal(scale=0.3, size=(len(structure), 3))
    forces[np.linalg.norm(structure.cart_coords - centre_cart, axis=1) > 4.0] = 0.0
    results = []
    # AbiPy returns the cell shifted so that the defect is at its origin.
    for phonon, defect_in_cell in ((ours.phonon, ours.defect_frac_coords), (theirs, np.zeros(3))):
        modes = ls.PhononModes.from_phonopy(phonon)
        mapping = ls.map_onto_phonon_cell(structure, modes.structure, centre, defect_in_cell)
        results.append(ls.huang_rhys_factors(modes, forces=forces, forces_at="Ae", mapping=mapping))
    assert results[0]["S_total"] == pytest.approx(results[1]["S_total"], rel=1e-5)
    # Localisation of the non-degenerate modes (a degenerate set may be mixed differently).
    energies = results[0]["energies_eV"]
    gaps = np.diff(energies)
    lonely = np.flatnonzero((np.concatenate(([1.0], gaps)) > 1e-6) & (np.concatenate((gaps, [1.0])) > 1e-6))
    assert len(lonely) > 50
    np.testing.assert_allclose(results[0]["localisation_ratio"][lonely], results[1]["localisation_ratio"][lonely],
                               rtol=1e-3)
