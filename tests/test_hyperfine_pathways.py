"""Per-pathway hyperfine constants from a set of spin configurations.

The cell is deliberately synthetic and deliberately unambiguous: one Li
nucleus, two Fe centres, and one bridging O each, placed so that one
pathway is a 180-degree Fe-O-Li and the other a 90-degree one. Both
classifiers must therefore find exactly two pathways, and a fit that
recovers the constants they were built from is the whole claim of the
module.

The OUTCAR builder is imported from ``test_nmr_hyperfine`` rather than
copied: there is one VASP LHYPERFINE layout in this repository and a
second hand-written copy of it would drift from the first.
"""

from __future__ import annotations

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from doped_spectra.hyperfine_pathways import (
    Pathways,
    check_separable,
    classify_pathways,
    design_matrix,
    generate_pathway_calculation,
    parse_pathway_calculation,
    predict_coupling,
    solve_pathways,
    spin_configurations,
)

from test_nmr_hyperfine import _hyperfine_outcar  # noqa: E402

# Cartesian, in a box big enough that no periodic image is closer.
#   0 Li (5,5,5)                 the observed nucleus
#   1 O  (5,5,7)   2 A from Li   bridges Fe1
#   2 O  (7,5,5)   2 A from Li   bridges Fe2
#   3 Fe (5,5,9)   4.00 A from Li, Fe-O-Li = 180 deg
#   4 Fe (7,7,5)   2.83 A from Li, Fe-O-Li =  90 deg
_NUCLEUS = [0]
_CENTRES = [3, 4]
_A_180 = 5.0   # MHz through the linear pathway
_A_90 = -1.2   # and through the bent one, with the opposite sign


@pytest.fixture
def cell():
    return Structure(
        Lattice.cubic(14.0),
        ["Li", "O", "O", "Fe", "Fe"],
        [[5, 5, 5], [5, 5, 7], [7, 5, 5], [5, 5, 9], [7, 7, 5]],
        coords_are_cartesian=True,
    )


@pytest.fixture
def angle_pathways(cell):
    return classify_pathways(
        cell, _NUCLEUS, _CENTRES,
        classifier="bridging_angle", max_distance_a=5.0, anion_cutoff_a=2.5,
    )


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def test_the_bridging_angle_separates_the_two_pathways(cell, angle_pathways):
    """The 90/180 distinction is an angle, so the classifier that bins
    angles is the one that reproduces it."""
    assert len(angle_pathways.names) == 2
    linear = angle_pathways.labels[(0, 3)]
    bent = angle_pathways.labels[(0, 4)]
    assert linear != bent
    assert "120-180" in linear and "0-120" in bent
    details = angle_pathways.details["pairs"]
    assert details["0-3"]["widest_deg"] == pytest.approx(180.0, abs=1e-6)
    assert details["0-4"]["widest_deg"] == pytest.approx(90.0, abs=1e-6)


def test_the_distance_classifier_also_separates_them_here(cell):
    pathways = classify_pathways(
        cell, _NUCLEUS, _CENTRES, classifier="distance", max_distance_a=5.0,
    )
    assert len(pathways.names) == 2
    assert pathways.labels[(0, 3)] != pathways.labels[(0, 4)]


def test_a_pair_with_no_bridging_anion_is_skipped_and_recorded():
    """A centre with no shared anion is not a superexchange pathway, so
    it is left out rather than binned into one -- and the omission is
    recorded, because a silently dropped neighbour is a pathway constant
    that quietly absorbs it."""
    # Same cell, except Fe2 is pushed 3 A from its O: beyond the bond
    # cutoff, so only the linear Fe1 pathway survives.
    stretched = Structure(
        Lattice.cubic(14.0),
        ["Li", "O", "O", "Fe", "Fe"],
        [[5, 5, 5], [5, 5, 7], [7, 5, 5], [5, 5, 9], [7, 8, 5]],
        coords_are_cartesian=True,
    )
    pathways = classify_pathways(
        stretched, _NUCLEUS, _CENTRES,
        classifier="bridging_angle", max_distance_a=5.0, anion_cutoff_a=2.5,
    )
    assert list(pathways.labels) == [(0, 3)]
    assert len(pathways.names) == 1
    dropped = pathways.details["unbridged_pairs"]
    assert [entry["centre"] for entry in dropped] == [4]
    assert dropped[0]["distance_a"] == pytest.approx(3.606, abs=1e-3)


def test_classifier_must_be_chosen(cell):
    with pytest.raises(ValueError, match="no default"):
        classify_pathways(cell, _NUCLEUS, _CENTRES, classifier="guess", max_distance_a=5.0)


def test_bridging_angle_needs_an_anion_cutoff(cell):
    with pytest.raises(ValueError, match="anion_cutoff_a"):
        classify_pathways(
            cell, _NUCLEUS, _CENTRES, classifier="bridging_angle", max_distance_a=5.0
        )


def test_everything_beyond_the_cutoff_is_refused_not_silently_empty(cell):
    with pytest.raises(ValueError, match="no \\(nucleus, centre\\) pair"):
        classify_pathways(cell, _NUCLEUS, _CENTRES, classifier="distance", max_distance_a=1.0)


# ---------------------------------------------------------------------------
# Separability -- the check that has to happen before the cluster time
# ---------------------------------------------------------------------------


def test_single_flip_separates_and_ferromagnetic_alone_does_not(cell, angle_pathways):
    flips = spin_configurations(len(_CENTRES), "single_flip")
    assert flips.shape == (3, 2)
    np.testing.assert_array_equal(flips[0], [1, 1])

    report = check_separable(angle_pathways, _NUCLEUS, _CENTRES, flips)
    assert report["rank"] == report["n_pathways"] == 2

    with pytest.raises(ValueError, match="cannot separate"):
        check_separable(
            angle_pathways, _NUCLEUS, _CENTRES,
            spin_configurations(len(_CENTRES), "ferromagnetic"),
        )


def test_the_design_matrix_is_the_additive_model_written_down(cell, angle_pathways):
    matrix, rows = design_matrix(
        angle_pathways, _NUCLEUS, _CENTRES, spin_configurations(2, "single_flip")
    )
    assert rows == [(0, 0), (0, 1), (0, 2)]
    bent = angle_pathways.names.index(angle_pathways.labels[(0, 4)])
    linear = angle_pathways.names.index(angle_pathways.labels[(0, 3)])
    # config 0 is FM; config 1 flips centre 3 (linear); config 2 flips centre 4.
    assert matrix[0, linear] == 1 and matrix[0, bent] == 1
    assert matrix[1, linear] == -1 and matrix[1, bent] == 1
    assert matrix[2, linear] == 1 and matrix[2, bent] == -1


def test_spins_must_be_plus_or_minus_one(cell, angle_pathways):
    with pytest.raises(ValueError, match="only \\+1 and -1"):
        design_matrix(angle_pathways, _NUCLEUS, _CENTRES, np.array([[1, 0]]))


# ---------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------


def _synthetic_couplings(pathways, configurations, *, a_180=_A_180, a_90=_A_90, noise=None):
    linear = pathways.labels[(0, 3)]
    constants = {linear: a_180, pathways.labels[(0, 4)]: a_90}
    couplings = {}
    for index, spins in enumerate(configurations):
        value = spins[0] * constants[linear] + spins[1] * constants[pathways.labels[(0, 4)]]
        if noise is not None:
            value += noise[index]
        couplings[(0, index)] = value
    return couplings, constants


def test_the_constants_come_back_out(cell, angle_pathways):
    """Build couplings from known per-pathway constants, solve, get them
    back. This is the entire claim of the module."""
    configurations = spin_configurations(2, "single_flip")
    couplings, constants = _synthetic_couplings(angle_pathways, configurations)
    solution = solve_pathways(
        angle_pathways, _NUCLEUS, _CENTRES, configurations, couplings
    )
    for name, expected in constants.items():
        assert solution.constants_mhz[name] == pytest.approx(expected, abs=1e-10)
    assert solution.max_abs_residual_mhz < 1e-10
    assert solution.rank == 2


def test_an_arrangement_that_was_never_calculated_can_be_predicted(cell, angle_pathways):
    """The point of the decomposition."""
    configurations = spin_configurations(2, "single_flip")
    couplings, _ = _synthetic_couplings(angle_pathways, configurations)
    solution = solve_pathways(angle_pathways, _NUCLEUS, _CENTRES, configurations, couplings)

    # Both centres down: not among the three configurations that were run.
    assert predict_coupling(solution, angle_pathways, 0, _CENTRES, [-1, -1]) == pytest.approx(
        -_A_180 - _A_90
    )


def test_non_additive_data_is_refused_rather_than_absorbed(cell, angle_pathways):
    """Additivity is the assumption; the residuals are how it gets
    tested."""
    configurations = spin_configurations(2, "single_flip")
    couplings, _ = _synthetic_couplings(
        angle_pathways, configurations, noise=[0.0, 0.0, 3.0]
    )
    with pytest.raises(ValueError, match="additive pathway model does not fit"):
        solve_pathways(
            angle_pathways, _NUCLEUS, _CENTRES, configurations, couplings,
            max_residual_mhz=0.1,
        )
    # ... and without the guard it comes back, with the residual visible.
    solution = solve_pathways(angle_pathways, _NUCLEUS, _CENTRES, configurations, couplings)
    assert solution.max_abs_residual_mhz > 0.5


def test_a_missing_row_is_refused(cell, angle_pathways):
    configurations = spin_configurations(2, "single_flip")
    couplings, _ = _synthetic_couplings(angle_pathways, configurations)
    couplings.pop((0, 2))
    with pytest.raises(ValueError, match="no coupling given"):
        solve_pathways(angle_pathways, _NUCLEUS, _CENTRES, configurations, couplings)


# ---------------------------------------------------------------------------
# Setup and parse: the full VASP-facing round trip
# ---------------------------------------------------------------------------

_NGYROMAG = "16.546 -5.774 1.382"  # Li, O, Fe -- distinct, so a mix-up shows
_MOMENT = 4.2


def _write_configuration(directory, spins, coupling_mhz, *, a_1c_mhz=0.0, moments=None):
    """One configuration's OUTCAR: the Li contact row carries the
    coupling, the Fe moments carry the spin arrangement."""
    contact_rows = [
        (0.0, 0.0, coupling_mhz - a_1c_mhz, a_1c_mhz, coupling_mhz),  # 0 Li
        (0.0, 0.0, -0.01, 0.0, -0.01),                                # 1 O
        (0.0, 0.0, -0.01, 0.0, -0.01),                                # 2 O
        (0.1, 0.1, 3.3, -0.9, 3.4),                                   # 3 Fe
        (0.1, 0.1, 3.3, -0.9, 3.4),                                   # 4 Fe
    ]
    dipolar_rows = [(0.0,) * 6] * 5
    total_rows = [(0.0, 0.0, 0.0, 0.0)] * 5
    if moments is None:
        moments = [0.0, 0.0, 0.0, _MOMENT * spins[0], _MOMENT * spins[1]]
    (directory / "OUTCAR").write_text(
        _hyperfine_outcar(
            ngyromag=_NGYROMAG, moments=moments, ions_per_type="1  2  2",
            contact_rows=contact_rows, dipolar_rows=dipolar_rows, total_rows=total_rows,
        )
    )


def _setup(cell, tmp_path, pathways, configurations, **kwargs):
    return generate_pathway_calculation(
        cell, tmp_path / "pathways",
        pathways=pathways, nucleus_indices=_NUCLEUS, centre_indices=_CENTRES,
        configurations=configurations, ngyromag=[16.546, -5.774, 1.382],
        magmom_centre_mu_b=_MOMENT, **kwargs,
    )


def test_setup_refuses_before_writing_anything(cell, angle_pathways, tmp_path):
    """The design matrix depends on the configurations and the
    classification alone, so an unseparable set is knowable for free --
    and is worth knowing before the cluster time, not after."""
    with pytest.raises(ValueError, match="cannot separate"):
        _setup(cell, tmp_path, angle_pathways, spin_configurations(2, "ferromagnetic"))
    assert not (tmp_path / "pathways").exists()


def test_setup_writes_one_directory_per_configuration_with_signed_magmom(
    cell, angle_pathways, tmp_path
):
    configurations = spin_configurations(2, "single_flip")
    info = _setup(cell, tmp_path, angle_pathways, configurations)
    assert len(info["entries"]) == 3
    assert info["separability"]["rank"] == 2

    from pymatgen.io.vasp.inputs import Incar

    for entry, spins in zip(info["entries"], configurations):
        incar = Incar.from_file(info["output_dir"] / entry["dir"] / "INCAR")
        assert incar["LHYPERFINE"] is True and incar["ISPIN"] == 2
        # Centres signed by the configuration, everything else at zero.
        assert incar["MAGMOM"] == [0.0, 0.0, 0.0, _MOMENT * spins[0], _MOMENT * spins[1]]
        # NUPDOWN would fight the flip this method depends on.
        assert "NUPDOWN" not in incar
        assert (info["output_dir"] / entry["dir"] / "POSCAR").exists()


def test_round_trip_recovers_the_constants_through_written_outcars(
    cell, angle_pathways, tmp_path
):
    configurations = spin_configurations(2, "single_flip")
    info = _setup(cell, tmp_path, angle_pathways, configurations)
    couplings, constants = _synthetic_couplings(angle_pathways, configurations)
    for entry, spins in zip(info["entries"], configurations):
        _write_configuration(
            info["output_dir"] / entry["dir"], spins,
            couplings[(0, entry["configuration_index"])],
        )

    parsed = parse_pathway_calculation(
        info["output_dir"], structure=cell, include_core_polarisation=False,
    )
    solution = parsed["solution"]
    for name, expected in constants.items():
        assert solution.constants_mhz[name] == pytest.approx(expected, abs=1e-6)
    assert solution.max_abs_residual_mhz < 1e-6
    # And the constants predict an arrangement nobody calculated.
    assert predict_coupling(
        solution, parsed["pathways"], 0, parsed["centre_indices"], [-1, -1]
    ) == pytest.approx(-_A_180 - _A_90, abs=1e-6)


def test_the_core_term_is_a_choice_the_parse_will_not_make(cell, angle_pathways, tmp_path):
    """VASP excludes A_1c from A_tot, so fitting with or without it gives
    different constants -- and the difference is the core term itself."""
    configurations = spin_configurations(2, "single_flip")
    info = _setup(cell, tmp_path, angle_pathways, configurations)
    couplings, _ = _synthetic_couplings(angle_pathways, configurations)
    for entry, spins in zip(info["entries"], configurations):
        _write_configuration(
            info["output_dir"] / entry["dir"], spins,
            couplings[(0, entry["configuration_index"])], a_1c_mhz=-0.5,
        )

    without = parse_pathway_calculation(
        info["output_dir"], structure=cell, include_core_polarisation=False
    )["couplings_mhz"]
    with_core = parse_pathway_calculation(
        info["output_dir"], structure=cell, include_core_polarisation=True
    )["couplings_mhz"]
    for key in without:
        assert with_core[key] - without[key] == pytest.approx(-0.5)


def test_a_configuration_that_collapsed_back_is_refused(cell, angle_pathways, tmp_path):
    """A flipped centre that fell into the ferromagnetic solution writes
    a perfectly normal OUTCAR, and the fit would absorb it silently."""
    configurations = spin_configurations(2, "single_flip")
    info = _setup(cell, tmp_path, angle_pathways, configurations)
    couplings, _ = _synthetic_couplings(angle_pathways, configurations)
    for entry, spins in zip(info["entries"], configurations):
        # Configuration 1 was set up with centre 3 down; it converged up.
        moments = ([0.0, 0.0, 0.0, _MOMENT, _MOMENT]
                   if entry["configuration_index"] == 1 else None)
        _write_configuration(
            info["output_dir"] / entry["dir"], spins,
            couplings[(0, entry["configuration_index"])], moments=moments,
        )

    with pytest.raises(ValueError) as excinfo:
        parse_pathway_calculation(
            info["output_dir"], structure=cell, include_core_polarisation=False
        )
    message = str(excinfo.value)
    assert "did not converge to the spin direction" in message
    assert "centre 3 was set up down" in message
    assert "+4.200 muB" in message
