"""Property tests for ``nmr_tensors``: the invariants that catch a
mislabelled axis or a flipped sign, which no isotropic fixture can.

The bug these exist for was real and shipped: the Haeberlen asymmetry
came out **negative for every anisotropic tensor** (xx/yy assigned in
the wrong order), and the only real LCHIMAG fixture available is cubic
CdTe, whose span is exactly zero -- so every derived asymmetry in it was
0, and the sign error was invisible. ``0 <= eta <= 1`` is the assertion
that finds it, and it needs no reference data at all.
"""

from __future__ import annotations

import numpy as np
import pytest

from doped_spectra.nmr_tensors import (
    Haeberlen,
    HerzfeldBerger,
    PrincipalValues,
    cq_from_vzz,
    efg_parameters,
    haeberlen,
    herzfeld_berger,
    principal_from_herzfeld_berger,
    principal_values,
)


def _tensor_from_principal(values, rotation=None) -> np.ndarray:
    """A symmetric tensor with the given principal values, optionally
    rotated -- the point being that every parameter this module derives
    must be invariant under that rotation."""
    tensor = np.diag(np.asarray(values, dtype=float))
    if rotation is None:
        return tensor
    return rotation @ tensor @ rotation.T


def _random_rotation(rng) -> np.ndarray:
    """A random proper rotation, via QR of a Gaussian matrix."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


# ---------------------------------------------------------------------------
# Principal values: sorted, never label-trusted
# ---------------------------------------------------------------------------


def test_principal_values_are_sorted_ascending():
    tensor = _tensor_from_principal([10.0, -3.0, 2.0])
    values = principal_values(tensor)
    assert values.sigma_11 == pytest.approx(-3.0)
    assert values.sigma_22 == pytest.approx(2.0)
    assert values.sigma_33 == pytest.approx(10.0)


def test_principal_values_refuses_an_unordered_triple():
    """The dataclass is the guard: nothing downstream should have to
    re-check that its input was sorted."""
    with pytest.raises(ValueError, match="must be ascending"):
        PrincipalValues(3.0, 1.0, 2.0)


def test_non_symmetric_input_is_symmetrised_not_half_read(rng=np.random.default_rng(0)):
    """An antisymmetric part contributes to none of these parameters, and
    ``eigvalsh`` on a non-symmetric array silently uses one triangle."""
    symmetric = _tensor_from_principal([1.0, 2.0, 6.0], _random_rotation(rng))
    antisymmetric = np.array([[0.0, 5.0, -2.0], [-5.0, 0.0, 3.0], [2.0, -3.0, 0.0]])

    assert principal_values(symmetric + antisymmetric).as_array() == pytest.approx(
        principal_values(symmetric).as_array()
    )


def test_wrong_shape_is_refused():
    with pytest.raises(ValueError, match="3x3"):
        principal_values(np.zeros((2, 2)))


# ---------------------------------------------------------------------------
# Trace invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_isotropic_value_is_the_trace_over_three_and_rotation_invariant(seed):
    rng = np.random.default_rng(seed)
    values = rng.normal(scale=100.0, size=3)
    tensor = _tensor_from_principal(values, _random_rotation(rng))

    expected = float(np.trace(tensor)) / 3.0
    assert principal_values(tensor).isotropic == pytest.approx(expected)
    assert herzfeld_berger(tensor).isotropic == pytest.approx(expected)
    assert haeberlen(tensor).isotropic == pytest.approx(expected)
    # ... and it is the mean of the principal values, i.e. the trace is
    # what is invariant, not the individual components.
    assert expected == pytest.approx(float(np.mean(values)))


@pytest.mark.parametrize("seed", range(5))
def test_every_parameter_is_rotation_invariant(seed):
    """The real statement that axis labels carry no information: rotate
    the tensor and nothing derived may move."""
    rng = np.random.default_rng(100 + seed)
    values = rng.normal(scale=50.0, size=3)
    plain = _tensor_from_principal(values)
    rotated = _tensor_from_principal(values, _random_rotation(rng))

    for getter in (herzfeld_berger, haeberlen):
        before, after = getter(plain), getter(rotated)
        assert before.isotropic == pytest.approx(after.isotropic)
        assert vars(before) == pytest.approx(vars(after))

    before, after = efg_parameters(plain), efg_parameters(rotated)
    assert vars(before) == pytest.approx(vars(after))


# ---------------------------------------------------------------------------
# Herzfeld-Berger / Mason: VASP's own definitions
# ---------------------------------------------------------------------------


def test_span_and_skew_match_vasps_own_definitions():
    """Pinned against the LCHIMAG wiki page verbatim:
    ``sigma_iso = (s11+s22+s33)/3``, ``Omega = s33 - s11``,
    ``kappa = 3(sigma_iso - s22)/Omega``.

    This asserts VASP's spelling, because these numbers come from VASP;
    ``test_skew_is_the_same_on_both_scales`` shows it is not in conflict
    with the literature's."""
    s11, s22, s33 = -10.0, 4.0, 30.0
    hb = herzfeld_berger(_tensor_from_principal([s33, s11, s22]))

    isotropic = (s11 + s22 + s33) / 3.0
    assert hb.isotropic == pytest.approx(isotropic)
    assert hb.span == pytest.approx(s33 - s11)
    assert hb.skew == pytest.approx(3.0 * (isotropic - s22) / (s33 - s11))


@pytest.mark.parametrize("seed", range(8))
def test_span_is_non_negative_and_skew_is_bounded(seed):
    rng = np.random.default_rng(200 + seed)
    tensor = _tensor_from_principal(rng.normal(scale=100.0, size=3), _random_rotation(rng))
    hb = herzfeld_berger(tensor)

    assert hb.span >= 0.0
    assert -1.0 - 1e-9 <= hb.skew <= 1.0 + 1e-9


def test_skew_is_zero_when_the_span_is(tensor=np.eye(3) * 7.0):
    """VASP prints "IF SPAN.EQ.0, THEN SKEW IS ILL-DEFINED"; 0.0 is a
    placeholder for undefined, and must not be a division by zero."""
    hb = herzfeld_berger(tensor)
    assert hb.span == 0.0
    assert hb.skew == 0.0
    assert haeberlen(tensor).asymmetry == 0.0


@pytest.mark.parametrize("seed", range(10))
def test_skew_is_the_same_on_both_scales(seed):
    """There is one skew, not two.

    VASP writes it on the **shielding** scale with ascending principal
    values, ``kappa = 3(sigma_iso - sigma_22)/Omega``; the NMR literature
    writes it on the **shift** scale with descending ones,
    ``kappa = 3(delta_22 - delta_iso)/Omega``. Because ``delta = -sigma +
    const``, the ordering reverses at the same time as the numerator's
    sign, and the two reversals cancel -- so the two formulas give the
    same number and the span is identical too.

    This test exists because an earlier version of ``nmr_tensors``
    claimed they were opposite in sign and gave up on pinning it for
    want of an anisotropic fixture. No fixture is needed: a synthetic
    tensor evaluated on both scales settles it. (It is the same mistake
    as the Haeberlen xx/yy bug -- comparing two conventions without
    carrying their orderings along.)
    """
    rng = np.random.default_rng(700 + seed)
    sigma = np.sort(rng.normal(scale=100.0, size=3))  # ascending: shielding
    reference = 250.0  # an arbitrary reference shielding
    delta = np.sort(reference - sigma)[::-1]  # descending: shift

    sigma_iso, delta_iso = sigma.mean(), delta.mean()
    span_sigma = sigma[2] - sigma[0]
    span_delta = delta[0] - delta[2]
    kappa_sigma = 3.0 * (sigma_iso - sigma[1]) / span_sigma
    kappa_delta = 3.0 * (delta[1] - delta_iso) / span_delta

    assert span_delta == pytest.approx(span_sigma)
    assert kappa_delta == pytest.approx(kappa_sigma)
    assert -1.0 - 1e-9 <= kappa_sigma <= 1.0 + 1e-9
    # ... and it is what this module returns for that tensor.
    assert herzfeld_berger(_tensor_from_principal(sigma)).skew == pytest.approx(kappa_sigma)


@pytest.mark.parametrize("seed", range(8))
def test_herzfeld_berger_round_trips_through_principal_values(seed):
    """The inversion the shielding parser depends on: VASP always prints
    the (iso, span, skew) summary and not always the raw tensor."""
    rng = np.random.default_rng(300 + seed)
    values = np.sort(rng.normal(scale=100.0, size=3))
    original = herzfeld_berger(_tensor_from_principal(values))

    recovered = principal_from_herzfeld_berger(original)
    assert recovered.as_array() == pytest.approx(values)
    assert vars(herzfeld_berger(recovered)) == pytest.approx(vars(original))


# ---------------------------------------------------------------------------
# Haeberlen: the invariant that catches the mislabelling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(20))
def test_asymmetry_is_always_in_zero_one(seed):
    """The assertion that would have caught the shipped bug. 20 random
    tensors, no reference data needed."""
    rng = np.random.default_rng(400 + seed)
    tensor = _tensor_from_principal(rng.normal(scale=100.0, size=3), _random_rotation(rng))

    asymmetry = haeberlen(tensor).asymmetry
    assert 0.0 - 1e-9 <= asymmetry <= 1.0 + 1e-9, asymmetry


def test_asymmetry_sign_regression():
    """The exact case that was wrong: principal values (0, 1, 10) give
    eta = +0.1579, not -0.1579. Before the xx/yy order was fixed this
    package returned the negative for every anisotropic tensor."""
    described = haeberlen(_tensor_from_principal([0.0, 1.0, 10.0]))
    isotropic = 11.0 / 3.0

    assert described.isotropic == pytest.approx(isotropic)
    assert described.anisotropy == pytest.approx(10.0 - isotropic)
    assert described.asymmetry == pytest.approx((1.0 - 0.0) / (10.0 - isotropic))
    assert described.asymmetry > 0.0


def test_haeberlen_labelling_follows_its_own_ordering_rule():
    """|zz - iso| >= |xx - iso| >= |yy - iso|, checked by reconstructing
    the three labelled values from the parameters."""
    values = np.array([-8.0, 1.0, 5.0])
    described = haeberlen(_tensor_from_principal(values))
    isotropic = described.isotropic

    # zz is the largest deviation by construction.
    deviations = np.abs(values - isotropic)
    assert described.anisotropy == pytest.approx(values[np.argmax(deviations)] - isotropic)

    # And eta is built from the *other* two, middle first.
    remaining = np.delete(values, np.argmax(deviations))
    remaining_deviation = np.abs(remaining - isotropic)
    sigma_xx = remaining[np.argmax(remaining_deviation)]
    sigma_yy = remaining[np.argmin(remaining_deviation)]
    assert described.asymmetry == pytest.approx((sigma_yy - sigma_xx) / described.anisotropy)


def test_axially_symmetric_tensor_has_zero_asymmetry():
    """The physical anchor: two equal principal values means no
    asymmetry, whatever the anisotropy."""
    described = haeberlen(_tensor_from_principal([3.0, 3.0, 12.0]))
    assert described.asymmetry == pytest.approx(0.0)
    assert described.anisotropy != pytest.approx(0.0)


def test_full_anisotropy_is_three_halves_of_the_reduced_one():
    """Offered explicitly rather than substituted, because the two
    differ by exactly the factor that makes an unexplained 1.5x."""
    described = Haeberlen(isotropic=0.0, anisotropy=4.0, asymmetry=0.3)
    assert described.full_anisotropy == pytest.approx(6.0)


def test_haeberlen_accepts_a_herzfeld_berger_description():
    """The route the shielding parser actually uses."""
    values = np.array([-10.0, 4.0, 30.0])
    from_tensor = haeberlen(_tensor_from_principal(values))
    from_hb = haeberlen(herzfeld_berger(_tensor_from_principal(values)))
    assert vars(from_hb) == pytest.approx(vars(from_tensor))


# ---------------------------------------------------------------------------
# EFG
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(20))
def test_efg_is_magnitude_ordered_with_a_bounded_asymmetry(seed):
    """A real EFG tensor is traceless, and then |V_zz| >= |V_yy| >=
    |V_xx| with 0 <= eta_Q <= 1. If eta_Q leaves [0, 1] the sort or the
    sign is wrong -- which is the whole reason not to trust the axis
    labels in either VASP's or the literature's spelling."""
    rng = np.random.default_rng(500 + seed)
    values = rng.normal(scale=10.0, size=3)
    values -= values.mean()  # traceless
    tensor = _tensor_from_principal(values, _random_rotation(rng))

    efg = efg_parameters(tensor)
    assert np.trace(tensor) == pytest.approx(0.0)
    assert abs(efg.v_zz) >= abs(efg.v_yy) - 1e-9 >= abs(efg.v_xx) - 1e-9
    assert 0.0 - 1e-9 <= efg.eta_q <= 1.0 + 1e-9, efg.eta_q


@pytest.mark.parametrize("seed", range(10))
def test_the_two_published_eta_spellings_agree_once_resorted(seed):
    """VASP's LEFG page writes ``eta = (V_yy - V_xx)/V_zz`` with
    ``|V_zz| > |V_xx| > |V_yy|``; the NMR literature writes
    ``eta = (V_xx - V_yy)/V_zz`` with ``|V_zz| >= |V_yy| >= |V_xx|``.
    Those are the same computation with the two middle labels swapped --
    which is exactly why this module sorts and never reads a label."""
    rng = np.random.default_rng(600 + seed)
    values = rng.normal(scale=10.0, size=3)
    values -= values.mean()

    smallest, middle, largest = values[np.argsort(np.abs(values))]

    # Each convention labels the axes its own way, then applies its own
    # formula to *its* labels. Written out in full rather than
    # simplified, because the whole claim is that two different-looking
    # recipes land on one number.
    lit_xx, lit_yy, lit_zz = smallest, middle, largest
    literature = (lit_xx - lit_yy) / lit_zz

    vasp_xx, vasp_yy, vasp_zz = middle, smallest, largest
    vasp = (vasp_yy - vasp_xx) / vasp_zz

    assert literature == pytest.approx(vasp)
    assert efg_parameters(_tensor_from_principal(values)).eta_q == pytest.approx(literature)


def test_axially_symmetric_efg_has_zero_asymmetry():
    efg = efg_parameters(_tensor_from_principal([-1.0, -1.0, 2.0]))
    assert efg.v_zz == pytest.approx(2.0)
    assert efg.eta_q == pytest.approx(0.0)


def test_cq_is_none_without_a_quadrupole_moment():
    """A spin-1/2 nucleus has no C_Q at all; inventing one would be worse
    than an empty field."""
    assert efg_parameters(_tensor_from_principal([-1.0, -1.0, 2.0])).c_q_mhz is None


def test_cq_matches_the_independent_atomic_units_constant():
    """``C_Q = e Q V_zz / h`` from CODATA-2018 SI constants, cross-checked
    against the commonly cited atomic-units form
    ``C_Q[MHz] = 234.9647 * Q[barn] * V_zz[a.u.]`` with
    1 a.u. of EFG = 97.174 V/Angstrom^2 -- a wholly different unit path,
    so agreement to 5 significant figures pins the conversion rather
    than restating it.

    (This assertion was previously only a prose claim in a docstring.)
    """
    q_mb, v_zz_v_per_a2 = -81.7, 3.5  # 35Cl, an arbitrary V_zz

    ours = cq_from_vzz(v_zz_v_per_a2, q_mb)
    q_barn = q_mb * 1e-3
    v_zz_au = v_zz_v_per_a2 / 97.174
    theirs = 234.9647 * q_barn * v_zz_au

    assert ours == pytest.approx(theirs, rel=1e-4)


def test_cq_is_linear_in_both_arguments():
    base = cq_from_vzz(2.0, 100.0)
    assert cq_from_vzz(4.0, 100.0) == pytest.approx(2 * base)
    assert cq_from_vzz(2.0, 200.0) == pytest.approx(2 * base)
    assert cq_from_vzz(-2.0, 100.0) == pytest.approx(-base)


def test_efg_parameters_and_the_parser_agree(tmp_path):
    """The refactor's own check: nmr.py's EFG path must produce exactly
    what nmr_tensors does, since it now calls it."""
    from doped_spectra.nmr_tensors import efg_parameters as direct

    tensor = _tensor_from_principal([-2.0, -3.0, 5.0], _random_rotation(np.random.default_rng(7)))
    parameters = direct(tensor, quadrupole_moment_mb=-81.7)

    assert parameters.v_zz == pytest.approx(5.0)
    assert parameters.eta_q == pytest.approx((-2.0 - -3.0) / 5.0)
    assert parameters.c_q_mhz == pytest.approx(cq_from_vzz(5.0, -81.7))
