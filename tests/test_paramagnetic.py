"""Tests for ``paramagnetic``: the <S_z> conversion settled by the
hydrogen experiment, and the Curie laws built on it.

The conversion is pinned against the **real measured numbers** from
``scripts/nmr_sz_convention/`` (one H atom, then two far apart, both
ferromagnetically constrained), which is what unblocked this module.
Everything else is dimensional analysis and internal consistency --
there is no reference paramagnetic shift in this repository to check
against, and the one literature benchmark is xfailed until its value and
reference are supplied.
"""

from __future__ import annotations

import pytest

from doped_spectra.paramagnetic import (
    CURIE_LAWS,
    HYDROGEN_SZ_EXPERIMENT,
    SZ_NORMALISATION,
    contact_shift,
    hyperfine_coupling_per_ion,
    total_shift,
)

# A complete, self-consistent set of inputs for a 23Na nucleus next to
# high-spin Fe(II) -- the NFPP case: Na4Fe3(PO4)2(P2O7) balances only with
# Fe2+, and its bulk PBE+U run (tests/data/NFPP_bulk_LEFG_OUTCAR) carries
# 96 muB over 24 Fe, i.e. S = 2 each. Values are plumbing, not physics:
# what is asserted below is how the conversion responds to them.
_NFPP_LIKE = {
    "a_tot_mhz": 1.5,
    "a_1c_mhz": -0.4,
    "include_core_polarisation": True,
    "gyromagnetic_ratio_mhz_per_t": 11.2687,  # 23Na
    "spin": 2.0,  # high-spin Fe(II), d6
    "g_electron": 2.0023193,
    "temperature_k": 300.0,
    "s_z_cell": 48.0,  # 24 Fe x 2 (= 96 muB / 2)
    "n_magnetic_centres": 24,
    "magnetic_order": "FM",
}


# ---------------------------------------------------------------------------
# The <S_z> conversion, against the experiment that settled it
# ---------------------------------------------------------------------------


def test_the_two_hydrogen_cells_give_the_same_coupling_per_ion():
    """The regression on the measured result. Two cells containing
    physically identical isolated hydrogen atoms must give the same
    per-ion coupling once VASP's <S_z> normalisation is undone."""
    one = HYDROGEN_SZ_EXPERIMENT["one_h"]
    two = HYDROGEN_SZ_EXPERIMENT["two_h"]
    spin = HYDROGEN_SZ_EXPERIMENT["spin"]

    a_one = hyperfine_coupling_per_ion(one["a_tot_mhz"], one["s_z_cell"], spin)
    a_two = hyperfine_coupling_per_ion(two["a_tot_mhz"], two["s_z_cell"], spin)

    assert a_one == pytest.approx(1456.186)
    assert a_two == pytest.approx(1456.232)
    assert a_one == pytest.approx(a_two, rel=1e-4)


def test_the_raw_couplings_halve_as_measured():
    """The observation itself: A_tot halves when <S_z> doubles, which is
    what says VASP normalises per cell spin."""
    one = HYDROGEN_SZ_EXPERIMENT["one_h"]
    two = HYDROGEN_SZ_EXPERIMENT["two_h"]

    assert one["a_tot_mhz"] / two["a_tot_mhz"] == pytest.approx(2.0, rel=1e-4)
    # ... i.e. A * <S_z> is the invariant, to 3.2e-5.
    product_one = one["a_tot_mhz"] * one["s_z_cell"]
    product_two = two["a_tot_mhz"] * two["s_z_cell"]
    assert product_two == pytest.approx(product_one, rel=1e-4)
    assert SZ_NORMALISATION == "per_cell_total_sz"


def test_dividing_instead_of_multiplying_would_disagree_by_four():
    """The direction of the factor, pinned because it is the one that
    hides: dividing by 2<S_z> coincides with multiplying in the ONE-atom
    cell (where 2<S_z> = 1) and disagrees by 4x in the two-atom one.

    Written as a test rather than a comment so that anyone who "fixes"
    the conversion to a division has to delete this."""
    one = HYDROGEN_SZ_EXPERIMENT["one_h"]
    two = HYDROGEN_SZ_EXPERIMENT["two_h"]
    spin = HYDROGEN_SZ_EXPERIMENT["spin"]

    wrong_one = one["a_tot_mhz"] / (2 * one["s_z_cell"])
    wrong_two = two["a_tot_mhz"] / (2 * two["s_z_cell"])
    assert wrong_one == pytest.approx(1456.186)  # indistinguishable here
    assert wrong_two == pytest.approx(364.058)  # and 4x off here
    assert wrong_two / wrong_one == pytest.approx(0.25, rel=1e-3)

    # What this module does instead makes the two cells agree.
    assert hyperfine_coupling_per_ion(
        two["a_tot_mhz"], two["s_z_cell"], spin
    ) == pytest.approx(
        hyperfine_coupling_per_ion(one["a_tot_mhz"], one["s_z_cell"], spin), rel=1e-4
    )


def test_the_converted_coupling_is_the_free_hydrogen_value():
    """The cross-check the hydrogen system was chosen for: the answer is
    a textbook number, so the conversion can be checked against physics
    and not only against itself. ~2.5% high is a normal PAW/GGA error for
    the spin density at the nucleus."""
    one = HYDROGEN_SZ_EXPERIMENT["one_h"]
    a_ion = hyperfine_coupling_per_ion(
        one["a_tot_mhz"], one["s_z_cell"], HYDROGEN_SZ_EXPERIMENT["spin"]
    )
    experimental = HYDROGEN_SZ_EXPERIMENT["free_hydrogen_splitting_mhz"]

    assert a_ion == pytest.approx(experimental, rel=0.03)
    assert a_ion > experimental  # and it is the computed value, not the measured one


def test_hydrogen_has_no_core_term():
    """A_1c = 0.000 for hydrogen, which has no core shell -- which is
    also what confirms this package reads VASP's five contact columns in
    the right order."""
    for cell in ("one_h", "two_h"):
        assert HYDROGEN_SZ_EXPERIMENT[cell]["a_1c_mhz"] == 0.0


def test_a_zero_spin_cell_is_refused_rather_than_divided_by():
    with pytest.raises(ValueError, match="no net spin"):
        hyperfine_coupling_per_ion(100.0, 0.0, 2.5)
    with pytest.raises(ValueError, match="spin must be positive"):
        hyperfine_coupling_per_ion(100.0, 1.0, 0.0)


# ---------------------------------------------------------------------------
# The Curie laws agree with each other
# ---------------------------------------------------------------------------


def test_the_three_curie_forms_agree_in_the_ideal_regime():
    """Curie, mu_eff and susceptibility are one relation written three
    ways; in the ideal (spin-only, non-interacting) regime they must give
    the same number. Any disagreement is a factor somewhere."""
    from scipy.constants import Avogadro, Boltzmann
    from scipy.constants import physical_constants

    bohr_magneton = physical_constants["Bohr magneton"][0]
    vacuum_permeability = physical_constants["vacuum mag. permeability"][0]

    spin = _NFPP_LIKE["spin"]
    g_electron = _NFPP_LIKE["g_electron"]
    temperature = _NFPP_LIKE["temperature_k"]

    # The ideal-regime values of the other two forms' inputs.
    mu_eff_bohr = g_electron * (spin * (spin + 1.0)) ** 0.5
    mu_eff = mu_eff_bohr * bohr_magneton
    chi_molar = Avogadro * vacuum_permeability * mu_eff**2 / (3 * Boltzmann * temperature)

    curie = contact_shift(**_NFPP_LIKE, law="curie")
    by_mu_eff = contact_shift(**_NFPP_LIKE, law="mu_eff", mu_eff_bohr=mu_eff_bohr)
    by_chi = contact_shift(
        **_NFPP_LIKE, law="susceptibility", chi_molar_m3_per_mol=chi_molar
    )

    assert by_mu_eff.shift_ppm == pytest.approx(curie.shift_ppm, rel=1e-12)
    assert by_chi.shift_ppm == pytest.approx(curie.shift_ppm, rel=1e-12)


def test_curie_weiss_reduces_to_curie_at_zero_theta():
    curie = contact_shift(**_NFPP_LIKE, law="curie")
    weiss = contact_shift(**_NFPP_LIKE, law="curie_weiss", theta_k=0.0)
    assert weiss.shift_ppm == pytest.approx(curie.shift_ppm)


def test_curie_weiss_needs_a_theta_and_refuses_the_ordered_regime():
    with pytest.raises(ValueError, match="needs theta_k"):
        contact_shift(**_NFPP_LIKE, law="curie_weiss")
    with pytest.raises(ValueError, match="diverges at the ordering temperature"):
        contact_shift(**_NFPP_LIKE, law="curie_weiss", theta_k=400.0)


def test_each_law_names_the_input_it_needs():
    with pytest.raises(ValueError, match="chi_molar_m3_per_mol"):
        contact_shift(**_NFPP_LIKE, law="susceptibility")
    with pytest.raises(ValueError, match="mu_eff_bohr"):
        contact_shift(**_NFPP_LIKE, law="mu_eff")
    with pytest.raises(ValueError, match="law must be one of"):
        contact_shift(**_NFPP_LIKE, law="pascal")
    assert set(CURIE_LAWS) == {"curie", "curie_weiss", "susceptibility", "mu_eff"}


# ---------------------------------------------------------------------------
# Dimensional analysis
# ---------------------------------------------------------------------------


def test_the_hyperfine_field_is_the_coupling_over_gamma():
    """B_hf [T] = A_ion [MHz] / (gamma/2pi [MHz/T]) -- the step that
    needs no hbar and no 2pi, because VASP prints A/h and NGYROMAG is
    gamma/2pi, so the factor of h cancels."""
    result = contact_shift(**_NFPP_LIKE)
    assert result.hyperfine_field_t == pytest.approx(
        result.a_ion_mhz / _NFPP_LIKE["gyromagnetic_ratio_mhz_per_t"]
    )


def test_the_shift_is_linear_in_the_coupling():
    base = contact_shift(**_NFPP_LIKE)
    doubled = contact_shift(**{**_NFPP_LIKE, "a_tot_mhz": 2 * _NFPP_LIKE["a_tot_mhz"],
                              "a_1c_mhz": 2 * _NFPP_LIKE["a_1c_mhz"]})
    assert doubled.shift_ppm == pytest.approx(2 * base.shift_ppm)


def test_the_shift_follows_one_over_temperature():
    warm = contact_shift(**{**_NFPP_LIKE, "temperature_k": 300.0})
    cold = contact_shift(**{**_NFPP_LIKE, "temperature_k": 150.0})
    assert cold.shift_ppm == pytest.approx(2 * warm.shift_ppm)


def test_the_shift_follows_s_s_plus_one():
    low = contact_shift(**{**_NFPP_LIKE, "spin": 0.5, "s_z_cell": 0.5 * 24})
    high = contact_shift(**_NFPP_LIKE)  # S = 2
    # S(S+1): 0.75 vs 6, but A_ion also scales with <S_z>/S, which is
    # the same 24 centres either way -- so only the thermal factor moves.
    assert high.curie_factor_per_tesla / low.curie_factor_per_tesla == pytest.approx(
        (2.0 * 3.0) / (0.5 * 1.5)
    )


def test_a_negative_gyromagnetic_ratio_flips_the_sign():
    """113Cd, 125Te and 17O have negative gamma; the resulting shift
    really does change sign, and must not be absorbed into a magnitude."""
    positive = contact_shift(**_NFPP_LIKE)
    negative = contact_shift(
        **{**_NFPP_LIKE, "gyromagnetic_ratio_mhz_per_t": -_NFPP_LIKE["gyromagnetic_ratio_mhz_per_t"]}
    )
    assert negative.shift_ppm == pytest.approx(-positive.shift_ppm)


def test_the_shift_is_reported_in_ppm():
    """Dimensionless x 1e6: the factor is 1/T, B_hf is T, so the product
    is dimensionless before scaling."""
    result = contact_shift(**_NFPP_LIKE)
    dimensionless = result.hyperfine_field_t * result.curie_factor_per_tesla
    assert result.shift_ppm == pytest.approx(dimensionless * 1e6)


# ---------------------------------------------------------------------------
# Nothing has a default
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "missing",
    [
        "a_tot_mhz", "include_core_polarisation", "gyromagnetic_ratio_mhz_per_t",
        "spin", "g_electron", "temperature_k", "s_z_cell", "n_magnetic_centres",
        "magnetic_order",
    ],
)
def test_every_physical_input_is_required(missing):
    """Each one changes the answer and none can be inferred from the
    calculation, so a default here would produce a number that looks like
    a result."""
    inputs = {key: value for key, value in _NFPP_LIKE.items() if key != missing}
    with pytest.raises(TypeError, match=missing):
        contact_shift(**inputs)


def test_core_polarisation_must_be_chosen_and_changes_the_answer():
    with_core = contact_shift(**_NFPP_LIKE)
    without = contact_shift(**{**_NFPP_LIKE, "include_core_polarisation": False})

    assert with_core.a_vasp_mhz == pytest.approx(
        _NFPP_LIKE["a_tot_mhz"] + _NFPP_LIKE["a_1c_mhz"]
    )
    assert without.a_vasp_mhz == pytest.approx(_NFPP_LIKE["a_tot_mhz"])
    # A 27% difference here, which is why it is not defaulted.
    assert abs(with_core.shift_ppm - without.shift_ppm) / abs(without.shift_ppm) > 0.2


def test_including_the_core_term_needs_the_core_term():
    inputs = {key: value for key, value in _NFPP_LIKE.items() if key != "a_1c_mhz"}
    with pytest.raises(ValueError, match="needs a_1c_mhz"):
        contact_shift(**inputs)


# ---------------------------------------------------------------------------
# The guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ["AFM", "other", "ferromagnetic", None])
def test_only_a_ferromagnetic_cell_is_rescaled(order):
    """<S_z> is not the sum of the site moments in an AFM cell, so the
    same arithmetic gives a different, wrong answer without failing."""
    with pytest.raises(ValueError, match="only \\['FM'\\]"):
        contact_shift(**{**_NFPP_LIKE, "magnetic_order": order})


def test_a_centre_count_that_disagrees_with_the_spin_is_refused():
    """The consistency check n_magnetic_centres exists for: <S_z>/S must
    equal the number of aligned centres, or the cell did not converge to
    the state being assumed."""
    with pytest.raises(ValueError, match="did not converge to the state"):
        contact_shift(**{**_NFPP_LIKE, "n_magnetic_centres": 12})
    # ... and the same mismatch seen from the spin side: Fe(III)'s S = 5/2
    # on a cell whose <S_z> says 24 x Fe(II).
    with pytest.raises(ValueError, match="did not converge to the state"):
        contact_shift(**{**_NFPP_LIKE, "spin": 2.5})


def test_zero_and_negative_temperatures_are_refused():
    for temperature in (0.0, -10.0):
        with pytest.raises(ValueError, match="temperature_k must be positive"):
            contact_shift(**{**_NFPP_LIKE, "temperature_k": temperature})


def test_an_nmr_silent_nucleus_is_refused():
    with pytest.raises(ValueError, match="NMR-silent"):
        contact_shift(**{**_NFPP_LIKE, "gyromagnetic_ratio_mhz_per_t": 0.0})


# ---------------------------------------------------------------------------
# The total shift, and the orbital term that is not computed
# ---------------------------------------------------------------------------


def test_total_shift_adds_the_orbital_term_and_keeps_its_provenance():
    contact = contact_shift(**_NFPP_LIKE)
    total = total_shift(contact, orbital_shift_ppm=12.0, orbital_shift_source="LCHIMAG on ZnP analogue")

    assert total["shift_ppm"] == pytest.approx(contact.shift_ppm + 12.0)
    assert total["orbital_ppm"] == 12.0
    assert total["complete"] is True


def test_an_omitted_orbital_term_is_stated_and_marks_the_total_incomplete():
    """LCHIMAG cannot compute an orbital shielding for a magnetic system,
    so omitting it is the usual honest answer for a paramagnet -- but a
    stated omission is a different thing from an unstated one."""
    contact = contact_shift(**_NFPP_LIKE)
    total = total_shift(contact, orbital_shift_ppm=0.0, orbital_shift_source="omitted")

    assert total["shift_ppm"] == pytest.approx(contact.shift_ppm)
    assert total["complete"] is False


def test_the_orbital_source_cannot_be_left_blank():
    contact = contact_shift(**_NFPP_LIKE)
    with pytest.raises(ValueError, match="must say where the orbital term came"):
        total_shift(contact, orbital_shift_ppm=0.0, orbital_shift_source="")


# ---------------------------------------------------------------------------
# The literature benchmark, still outstanding
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    reason=(
        "TODO(reference value): needs one published paramagnetic shift to "
        "check end to end -- an Fe(III) phosphate 31P or 7Li shift from "
        "Middlemiss et al., Chem. Mater. 25, 1723 (2013), doi:10.1021/"
        "cm400201t, or the Fe(III) phosphate study doi:10.1021/ja102678r. "
        "NOT yet written against a value, because that workflow does NOT "
        "consume VASP's A_iso: it integrates the unpaired spin density at "
        "the nucleus in the ferromagnetic state and applies a site-specific "
        "scaling factor, so its normalisation is not VASP's and the "
        "conversion between the two is exactly where a factor can hide. "
        "The reference needs to come with the convention it was computed "
        "in, or the test pins a coincidence."
    ),
    strict=True,
)
def test_against_a_published_paramagnetic_shift():
    raise NotImplementedError(
        "supply a published shift, its temperature, its S, and the "
        "normalisation convention it was computed in"
    )
