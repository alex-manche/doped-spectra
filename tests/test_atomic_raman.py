"""Raman tensors of every mode from atomic Raman tensors (atomic_raman.py).

The dielectric tensor comes from a bond-polarisability model
(``_harmonic.BondPolarisability``): an exact, known function of the
geometry, translation-invariant, carrying the crystal's symmetry through
its bonds. A Te-Te dimer is an extra, strongly polarisable bond the bulk
does not have. The forces come from central springs. So every route has an
exact answer to reproduce:

- in bulk CdTe, the T2 mode's Raman tensor from atomic tensors is the
  per-mode d(eps)/dQ of raman.py, an algebraic identity once the
  conventions match;
- Phonopy's symmetry-reduced displacements, fitted with the site
  symmetry and carried by the space group, give the model's tensors on
  every atom, and the sum rule;
- a defect's DFT tensors within R and the bulk's outside give the
  model's own spectrum;
- the projection onto bulk Gamma modes agrees on host-like modes and
  flags the dimer.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
import yaml
from pymatgen.core import Lattice, Structure

pytest.importorskip("phonopy")

from _harmonic import BondPolarisability, finish_runs, spring_force_constants  # noqa: E402

from doped_spectra import ir, raman  # noqa: E402
from doped_spectra._vendored.spectroscopy.raman import scalar_average_raman_activity_tensor  # noqa: E402
from doped_spectra.atomic_raman import (  # noqa: E402
    RAMAN_SUM_RULE_WARN,
    atomic_raman_spectrum,
    atomic_raman_tensors,
    mode_raman_tensors,
    projected_raman_spectrum,
)
from doped_spectra.hessian import BulkFiller  # noqa: E402

A = 6.5434  # the CdTe fixture's lattice parameter, A
NN, NNN = A * np.sqrt(3) / 4, A / np.sqrt(2)
K1, K2_CD, K2_TE, K_DIMER = 3.0, 0.9, 0.3, 8.0  # springs, eV/A^2
CDTE_BOND = (10.0, 4.0, 40.0, 6.0)  # a_par, a_perp, and their derivatives (1/A)
DIMER_BOND = (12.0, 3.0, 300.0, 20.0)  # far more polarisable along its length
DIMER_LENGTH = 2.83  # v_Cd(0)'s Te-Te dimer, A


def _primitive() -> Structure:
    return Structure(Lattice([[0, A / 2, A / 2], [A / 2, 0, A / 2], [A / 2, A / 2, 0]]),
                     ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]])


def _bulk() -> Structure:
    return Structure.from_spacegroup(
        "F-43m", Lattice.cubic(A), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    ) * (2, 2, 2)


def _springs(structure: Structure, dimer=None) -> np.ndarray:
    def k(i, j, d):
        if dimer and {i, j} == set(dimer):
            return K_DIMER
        if abs(d - NN) < 0.45:
            return K1
        if abs(d - NNN) < 0.3:
            return K2_CD if structure[i].specie.symbol != "Te" else K2_TE
        return 0.0

    return spring_force_constants(structure, k, 5.0)


def _model(structure: Structure, dimer=None) -> BondPolarisability:
    def bond(i, j, d):
        if dimer and {i, j} == set(dimer):
            return DIMER_BOND
        return CDTE_BOND if abs(d - NN) < 0.45 else None

    return BondPolarisability(structure, bond, 3.3)


def _intensities(tensors) -> np.ndarray:
    return np.array([scalar_average_raman_activity_tensor(t) for t in tensors])


@pytest.fixture(scope="module")
def primitive_run(tmp_path_factory):
    """``spec ir setup --with-epsilon`` on primitive CdTe, finished: the
    bulk atomic Raman tensors."""
    prim = _primitive()
    out = tmp_path_factory.mktemp("prim") / "ir"
    info = ir.generate_ir_calculation(prim, out, with_epsilon=True)
    finish_runs(info["displacement_dirs"], prim, _springs(prim), _model(prim))
    return out, prim


def _vacancy_dimer() -> tuple[Structure, list[int]]:
    """v_Cd at the origin, with two of its Te neighbours pulled into a
    2.83 A dimer."""
    bulk = _bulk()
    vacancy = next(i for i, site in enumerate(bulk) if site.specie.symbol == "Cd" and np.allclose(site.frac_coords, 0))
    pair = [j for j in range(len(bulk)) if abs(bulk.get_distance(vacancy, j) - NN) < 1e-3][:2]
    distance, image = bulk.lattice.get_distance_and_image(bulk[pair[0]].frac_coords, bulk[pair[1]].frac_coords)
    vector = bulk.lattice.get_cartesian_coords(bulk[pair[1]].frac_coords + image - bulk[pair[0]].frac_coords)
    shift = 0.5 * (distance - DIMER_LENGTH) * vector / distance
    bulk.translate_sites([pair[0]], shift, frac_coords=False)
    bulk.translate_sites([pair[1]], -shift, frac_coords=False)
    bulk.remove_sites([vacancy])
    return bulk, [j - 1 if j > vacancy else j for j in pair]


def _defect_run(tmp_path, structure, dimer, radius) -> tuple:
    out = tmp_path / "defect"
    info = ir.generate_ir_calculation(
        structure, out, with_epsilon=True, displace_within=radius, defect_frac_coords=[0, 0, 0],
    )
    model = _model(structure, dimer)
    finish_runs(info["displacement_dirs"], structure, _springs(structure, dimer), model)
    return out, model


def _bulk_filler() -> BulkFiller:
    bulk = _bulk()
    return BulkFiller(ir._phonon_with_force_constants(bulk, _springs(bulk)))


# ---------------------------------------------------------------------------
# Bulk: symmetry, rescaling, and the per-mode identity
# ---------------------------------------------------------------------------


def test_bulk_tensors_come_from_symmetry_reduced_displacements(primitive_run):
    """Phonopy displaces each of the two atoms once, along (0, 1, 1)/sqrt(2)
    and in one direction only; the site symmetry completes the rest. The fit
    is the model's tensors to the O(u^2) of a 0.01 A step, with the
    zinc-blende form (a displacement along x moves eps_yz only), and the sum
    rule holds."""
    out, prim = primitive_run
    data = yaml.safe_load((out / "phonopy_disp.yaml").read_text())
    assert len(data["displacements"]) == 2
    tensors = atomic_raman_tensors(out)
    assert tensors.known.all()
    exact = _model(prim).atomic_tensors()
    assert np.abs(tensors.tensors - exact).max() < 1e-4 * np.abs(exact).max()
    cd_x = tensors.tensors[0, 0]
    zinc_blende = np.zeros((3, 3))
    zinc_blende[1, 2] = zinc_blende[2, 1] = cd_x[1, 2]
    assert abs(cd_x[1, 2]) > 0.1 and np.abs(cd_x - zinc_blende).max() < 1e-5
    assert tensors.record["sum_rule_relative"] < 1e-10
    assert tensors.record["n_operations"] == 24


def test_supercell_tensors_are_the_primitive_ones_rescaled(primitive_run, tmp_path):
    """The same model in the 64-atom cell, from its own two symmetry-reduced
    displacements, carried to all 64 atoms: each tensor is the primitive's
    times V_prim / V_cell, since eps is a cell average."""
    out, prim = primitive_run
    bulk = _bulk()
    info = ir.generate_ir_calculation(bulk, tmp_path / "sc", with_epsilon=True)
    assert len(info["displacement_dirs"]) == 2
    finish_runs(info["displacement_dirs"], bulk, _springs(bulk), _model(bulk))
    cell = atomic_raman_tensors(tmp_path / "sc")
    primitive = atomic_raman_tensors(out)
    scale = prim.volume / bulk.volume
    for atom, site in enumerate(bulk):
        expected = primitive.tensors[0 if site.specie.symbol == "Cd" else 1] * scale
        assert np.abs(cell.tensors[atom] - expected).max() < 1e-4 * np.abs(expected).max()
    assert np.allclose(cell.activity()[0], primitive.activity()[0], rtol=1e-4)


def test_the_t2_raman_tensor_from_atomic_tensors_is_the_per_mode_one(primitive_run, tmp_path):
    """raman.py displaces the cell along each T2 mode and differences eps;
    the atomic route sums V/(4 pi) d(eps)/du X. With the same eigenvectors,
    the volume prefactor and the normal-coordinate convention, the two
    are one quantity: agreement far inside 1%."""
    out, prim = primitive_run
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        freqs, eig, _ = ir.gamma_modes(out)
    optical = [j for j in range(len(freqs)) if freqs[j] > 5]
    assert len(optical) == 3
    atomic = mode_raman_tensors(atomic_raman_tensors(out).activity(), eig)

    per_mode_dir = tmp_path / "raman"
    raman.generate_raman_calculation(prim, freqs, eig, per_mode_dir, mode_filter=lambda j, f: j in optical)
    entries = yaml.safe_load((per_mode_dir / "raman_manifest.yaml").read_text())["entries"]
    finish_runs([per_mode_dir / e["dir"] for e in entries], prim, None, _model(prim))
    per_mode = raman.parse_raman_calculation(per_mode_dir)
    for j in optical:
        reference = np.asarray(per_mode.metadata["raman_tensors"][j])
        assert np.linalg.norm(atomic[j] - reference) < 1e-3 * np.linalg.norm(reference)


# ---------------------------------------------------------------------------
# A defect: DFT tensors within R, bulk tensors outside
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_every_mode_of_a_defect_from_its_own_and_the_bulks_tensors(primitive_run, tmp_path):
    """v_Cd with a Te-Te dimer, displaced within 5 A (16 atoms, 96 statics),
    the 47 atoms outside R described by the bulk: force constants for the
    modes, atomic Raman tensors for the polarisability. Every mode's
    intensity is the model's own; the strongest line is the dimer stretch,
    above the bulk band; the sum rule holds."""
    out_prim, _ = primitive_run
    structure, dimer = _vacancy_dimer()
    out, model = _defect_run(tmp_path, structure, dimer, 5.0)
    spectrum = atomic_raman_spectrum(out, fill=_bulk_filler(), bulk_tensors=out_prim)

    freqs, eig, _ = ir.gamma_modes(out, fill=_bulk_filler())
    exact = _intensities(mode_raman_tensors(structure.volume / (4 * np.pi) * model.atomic_tensors(), eig))
    keep = freqs > 5
    assert spectrum.positions == pytest.approx(freqs[keep])
    assert np.abs(spectrum.intensities - exact[keep]).max() < 1e-3 * exact.max()

    strongest = int(np.argmax(spectrum.intensities))
    assert spectrum.positions[strongest] > 180.0  # above the bulk's 169 cm^-1
    assert spectrum.intensities[strongest] > 3 * np.sort(spectrum.intensities)[-2]
    md = spectrum.metadata
    assert md["raman_route"] == "atomic Raman tensors" and md["mode_source"] == "hybrid_hessian"
    assert md["sum_rule"]["status"] == "passed" and md["sum_rule"]["relative"] < 1e-3
    assert md["bulk_tensors"]["volume_ratio"] == pytest.approx(_primitive().volume / structure.volume)
    # Noiseless: what the even parts scatter by is the curvature, (u^2/2) eps"
    assert md["atomic_tensors"]["signal_to_noise"]["median"] > 30
    json.dumps(md)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_clamped_modes_need_no_bulk_tensors_and_the_hybrid_ones_do(tmp_path):
    structure, dimer = _vacancy_dimer()
    out, _ = _defect_run(tmp_path, structure, dimer, 3.5)
    clamped = atomic_raman_spectrum(out)
    assert clamped.metadata["mode_source"] == "partial_hessian"
    assert clamped.metadata["sum_rule"]["status"].startswith("not checked")
    with pytest.raises(ValueError, match="Pass bulk_tensors="):
        atomic_raman_spectrum(out, fill=_bulk_filler())


@pytest.mark.filterwarnings("ignore:.*hybrid Hessian")
def test_too_small_an_r_shows_in_the_sum_rule(primitive_run, tmp_path):
    """Within 3.5 A only the four Te are displaced; the Cd bonded to the
    two that formed the dimer sit outside R with bonds the bulk does not
    have, and their bulk tensors no longer sum to zero with the rest: 20%
    of the largest tensor (1e-5 at R = 5 A), while the intensities are
    still within 1.3% of the strongest line. The check speaks first."""
    out_prim, _ = primitive_run
    structure, dimer = _vacancy_dimer()
    out, _ = _defect_run(tmp_path, structure, dimer, 3.5)
    with pytest.warns(UserWarning, match="do not sum to zero"):
        spectrum = atomic_raman_spectrum(out, fill=_bulk_filler(), bulk_tensors=out_prim)
    assert spectrum.metadata["sum_rule"]["status"] == "failed"
    assert spectrum.metadata["sum_rule"]["relative"] == pytest.approx(0.20, abs=0.01)
    assert spectrum.metadata["sum_rule"]["relative"] > RAMAN_SUM_RULE_WARN


# ---------------------------------------------------------------------------
# Projection onto bulk Gamma modes
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_projection_agrees_on_host_modes_and_flags_the_dimer(primitive_run, tmp_path):
    """Zn on a Cd site changes a mass and nothing else: the TO triplet keeps
    97.6% of its weight in the bulk's Gamma modes, and the projection gives
    its intensity to within 3% of the atomic tensors. The dimer stretch has
    none of its weight there: it is listed as not described and left out,
    not given a small intensity."""
    out_prim, _ = primitive_run

    zinc = _bulk()
    zinc.replace(next(i for i, s in enumerate(zinc) if np.allclose(s.frac_coords, 0)), "Zn")
    out, _ = _defect_run(tmp_path / "zn", zinc, None, 5.0)
    projected = projected_raman_spectrum(out, out_prim, fill=_bulk_filler())
    atomic = atomic_raman_spectrum(out, fill=_bulk_filler(), bulk_tensors=out_prim)
    captured = np.asarray(projected.metadata["projection"]["captured_weight"])
    host = [j for j in projected.metadata["mode_indices"] if captured[j] > 0.95]
    assert len(host) == 3
    by_mode = dict(zip(atomic.metadata["mode_indices"], atomic.intensities))
    for j, intensity in zip(projected.metadata["mode_indices"], projected.intensities):
        if j in host:
            assert intensity == pytest.approx(by_mode[j], rel=0.03)

    structure, dimer = _vacancy_dimer()
    out, _ = _defect_run(tmp_path / "dimer", structure, dimer, 5.0)
    projected = projected_raman_spectrum(out, out_prim, fill=_bulk_filler())
    atomic = atomic_raman_spectrum(out, fill=_bulk_filler(), bulk_tensors=out_prim)
    strongest = atomic.metadata["mode_indices"][int(np.argmax(atomic.intensities))]
    flagged = {m["mode_index"]: m["captured_weight"] for m in projected.metadata["not_described"]}
    assert strongest in flagged and flagged[strongest] < 0.01
    assert strongest not in projected.metadata["mode_indices"]


# ---------------------------------------------------------------------------
# Noise, refusals, and the LCALCEPS layout
# ---------------------------------------------------------------------------


def test_the_noise_is_measured_from_the_runs_themselves(tmp_path):
    """Noise on eps larger than the displacement's own signal: the even
    parts of the +/- pairs scatter as much as the odd parts, and the parse
    says so."""
    structure, dimer = _vacancy_dimer()
    out = tmp_path / "noisy"
    info = ir.generate_ir_calculation(structure, out, with_epsilon=True, displace_within=3.5,
                                      defect_frac_coords=[0, 0, 0])
    finish_runs(info["displacement_dirs"], structure, _springs(structure, dimer), _model(structure, dimer),
                noise=2e-3, rng=np.random.default_rng(1))
    with pytest.warns(UserWarning, match="barely above the noise"):
        tensors = atomic_raman_tensors(out)
    assert tensors.record["signal_to_noise"]["median"] < 3


def test_atomic_tensors_need_eps_in_the_runs(tmp_path):
    structure, dimer = _vacancy_dimer()
    out = tmp_path / "forces_only"
    info = ir.generate_ir_calculation(structure, out, displace_within=3.5, defect_frac_coords=[0, 0, 0])
    finish_runs(info["displacement_dirs"], structure, _springs(structure, dimer))
    with pytest.raises(ValueError, match="without --with-epsilon"):
        atomic_raman_tensors(out)
    with pytest.raises(ValueError, match="applies with with_epsilon=True only"):
        ir.generate_ir_calculation(structure, tmp_path / "x", epsilon_method="lcalceps")


def test_lcalceps_runs_are_read_as_lepsilon_ones(tmp_path):
    """LCALCEPS stores eps as epsilon_scf; the same tensors come out."""
    structure, dimer = _vacancy_dimer()
    results = {}
    for method, name in (("lepsilon", "epsilon"), ("lcalceps", "epsilon_scf")):
        out = tmp_path / method
        info = ir.generate_ir_calculation(structure, out, with_epsilon=True, epsilon_method=method,
                                          displace_within=3.5, defect_frac_coords=[0, 0, 0])
        finish_runs(info["displacement_dirs"], structure, None, _model(structure, dimer), epsilon_name=name)
        assert ("LCALCEPS" in (info["displacement_dirs"][0] / "INCAR").read_text()) == (method == "lcalceps")
        results[method] = atomic_raman_tensors(out)
    assert results["lcalceps"].record["epsilon_method"] == "lcalceps"
    assert np.allclose(results["lcalceps"].tensors, results["lepsilon"].tensors)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_modes_can_come_from_another_calculation_of_the_same_cell(primitive_run, tmp_path):
    """The Raman tensors of the eps runs within R, with the modes of a full
    calculation of the same cell: the validation pairing (the per-mode
    reference's own modes). A different cell is refused."""
    out_prim, _ = primitive_run
    structure, dimer = _vacancy_dimer()
    out, model = _defect_run(tmp_path, structure, dimer, 5.0)
    full = tmp_path / "full"
    info = ir.generate_ir_calculation(structure, full)
    finish_runs(info["displacement_dirs"], structure, _springs(structure, dimer))

    spectrum = atomic_raman_spectrum(out, bulk_tensors=out_prim, modes_from=full)
    freqs, eig, _ = ir.gamma_modes(full)
    exact = _intensities(mode_raman_tensors(structure.volume / (4 * np.pi) * model.atomic_tensors(), eig))
    assert np.abs(spectrum.intensities - exact[freqs > 5]).max() < 1e-3 * exact.max()
    assert spectrum.metadata["mode_source"] == "finite_displacement"
    assert spectrum.metadata["modes_from"] == str(full.resolve())

    with pytest.raises(ValueError, match="same atoms in the same order"):
        atomic_raman_spectrum(out, bulk_tensors=out_prim, modes_from=out_prim)
