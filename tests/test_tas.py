"""Tests for doped_spectra.tas: transient absorption from a LOPTICS WAVEDER.

Three layers, in the order a failure is easiest to read:

1. The numerical pieces against pymatgen, whose optics module is
   VASP's own LOPTICS written in Python: the windowed SLOT smearing
   against ``get_delta``, the stacked Kramers-Kronig transform against
   ``kramers_kronig``, and the signed alpha against
   ``optical.absorption_coefficient``.
2. A toy band structure, where the physics can be checked directly:
   carrier densities held exactly, channels and band pairs summing
   exactly to the total, the scissor moving only what it should, and
   refusals for what the model does not cover.
3. Real VASP 6.3.0 output, PyTASER's own CdTe fixtures (see
   tests/data/README.md): the self-check against VASP's eps2, symmetry
   and LVEL not mattering, and PyTASER itself as the reference. It is
   reproduced to 1e-7 where the two are meant to agree. Where they are
   not, each departure listed in tas.py's module docstring, part 2, is
   pinned by a test, so that the docstring's numbers are measured
   rather than remembered.
"""

from __future__ import annotations

import copy
import gzip
import subprocess
import sys
import warnings
from itertools import zip_longest
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from doped_spectra import cli, optical, plotting, tas
from doped_spectra.core import Spectrum

DATA = Path(__file__).parent / "data" / "CdTe_prim_LOPTICS"
LVEL_ISYM0 = DATA / "lvel_isym0"
NO_LVEL_SYMMETRY = DATA / "no_lvel_symmetry_on"


# ---------------------------------------------------------------------------
# 1. Numerical pieces against pymatgen
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sigma,ismear", [(0.1, 0), (0.007, 0), (0.3, 0), (0.05, -1), (0.1, 1)])
def test_smeared_deltas_are_pymatgens_get_delta(sigma, ismear):
    """The windowed SLOT is get_delta summed per group, to rounding. The
    cases cover a Gaussian narrower than a bin, Fermi smearing's long
    tails, Methfessel-Paxton, and transitions at the grid's two ends and
    beyond it."""
    from pymatgen.io.vasp.optics import get_delta

    rng = np.random.default_rng(0)
    nedos, step = 700, 0.0189
    x0 = np.concatenate([rng.uniform(0.0, nedos * step, 60), [0.0, 1e-4, nedos * step - 0.01, nedos * step + 3.0]])
    weights = rng.uniform(-1.0, 2.0, x0.size)
    groups = rng.integers(0, 3, x0.size)
    ours = tas._smeared_deltas(x0, weights, groups, 3, nedos, step, sigma, ismear)
    reference = np.zeros((3, nedos))
    for x, w, g in zip(x0, weights, groups):
        reference[g] += w * get_delta(x0=x, sigma=sigma, nx=nedos, dx=step, ismear=ismear)
    np.testing.assert_allclose(ours, reference, rtol=0, atol=1e-10 * np.abs(reference).max())


def test_kramers_kronig_is_pymatgens_row_by_row():
    from pymatgen.io.vasp.optics import kramers_kronig

    rng = np.random.default_rng(1)
    nedos, step, cshift = 600, 0.02, 0.1
    rows = np.abs(rng.normal(size=(3, nedos))).cumsum(axis=1) * np.exp(-np.arange(nedos) / 150.0)
    ours = tas._kramers_kronig(rows, step, cshift)
    for row, out in zip(rows, ours):
        np.testing.assert_allclose(out, kramers_kronig(row.astype(complex), nedos, step, cshift),
                                   rtol=1e-10, atol=1e-12)


def test_alpha_is_optical_absorption_coefficient_until_eps2_turns_negative():
    """One formula, not two that drift. tas.py takes its alpha from
    optical._signed_alpha. For an absorbing state that is
    optical.absorption_coefficient's alpha; for a population-inverted
    one it goes negative (gain), where absorption_coefficient's k is
    clipped at zero.

    They agree to 1e-6, not to rounding. absorption_coefficient's k =
    sqrt((|eps| - eps1) / 2) cancels to ~1e-7 where eps2 << eps1, just
    above the onset; Im sqrt(eps) does not."""
    assert tas._signed_alpha is optical._signed_alpha
    energies = np.linspace(0.0, 5.0, 400)
    eps1 = 7.0 + np.sin(energies)
    eps2 = np.clip(energies - 1.0, 0.0, None) ** 1.5
    diel = optical.DielectricFunction(energies, np.zeros((energies.size, 3, 3), complex), eps1, eps2)
    np.testing.assert_allclose(optical._signed_alpha(eps1 + 1j * eps2, energies),
                               optical.absorption_coefficient(diel).intensities, rtol=1e-6, atol=1e-9)
    gain = optical._signed_alpha(eps1 - 1j * eps2, energies)
    assert np.all(gain[eps2 > 0] < 0)


def test_the_wavelength_axis_uses_opticals_hc():
    assert plotting._HC_EV_NM == pytest.approx(optical._HC_EV_CM * 1e7, rel=1e-15)


# ---------------------------------------------------------------------------
# 2. A toy band structure
# ---------------------------------------------------------------------------


def _toy(nk=41, stored=None, cb0_offset=None):
    """Two valence and two conduction bands, parabolic in q in [0, 1].

    With all four bands:

    - VB0 = -1.5 - 0.5 q^2
    - VB1 = -q^2 (VBM 0 at q = 0)
    - CB0 = 1 + q^2 (CBM 1)
    - CB1 = 4 + 0.5 q^2

    So the bleach (VB1->CB0) starts at the 1 eV gap, hole absorption
    (VB0->VB1) sits at 1.0-1.5 eV and electron absorption (CB0->CB1) at
    2.5-3.0 eV. ``stored`` mimics a WAVEDER written without LVEL:
    derivatives only for pairs touching the first ``stored`` bands.
    """
    q = np.linspace(0.0, 1.0, nk)
    bands = np.stack([-1.5 - 0.5 * q**2, -(q**2), 1.0 + q**2, 4.0 + 0.5 * q**2])
    if cb0_offset is not None:
        bands[2, -1] = cb0_offset
    eigenvalues = bands[:, :, None]
    occupations = np.zeros_like(eigenvalues)
    occupations[:2] = 1.0
    m2 = np.array([[0.0, 2.0, 1.0, 0.5],
                   [2.0, 0.0, 3.0, 0.7],
                   [1.0, 3.0, 0.0, 2.5],
                   [0.5, 0.7, 2.5, 0.0]])
    matrix_elements = np.broadcast_to(m2[:, :, None, None], (4, 4, nk, 1)).copy()
    if stored is not None:
        matrix_elements[stored:, stored:] = np.nan
    return tas.OpticalTransitions(
        eigenvalues_eV=eigenvalues, occupations=occupations, kweights=np.full(nk, 1.0 / nk),
        matrix_elements=matrix_elements, efermi_eV=0.5, volume_A3=50.0, energy_step_eV=0.01,
        nedos=1000, cshift_eV=0.1, metadata={"waveder_stored_bands": stored or 4},
    )


@pytest.mark.parametrize("temperature,density", [(300, 1e17), (300, 1e20), (77, 1e19), (1000, 1e21)])
def test_quasi_fermi_levels_hold_exactly_the_requested_density(temperature, density):
    occ = tas.band_occupations(_toy(), temperature, density)
    assert occ.realised_electron_density_cm3 == pytest.approx(density, rel=1e-8)
    assert occ.realised_hole_density_cm3 == pytest.approx(density, rel=1e-8)
    assert np.all(occ.dark[:2] == 1.0) and np.all(occ.dark[2:] == 0.0)
    assert occ.hole_quasi_fermi_eV < occ.electron_quasi_fermi_eV


def test_a_density_the_bands_cannot_hold_is_refused():
    # one conduction band, 2 electrons per 50 A^3 cell: at most 4e22 cm^-3
    with pytest.raises(ValueError, match="does not fit"):
        tas.band_occupations(_toy(), 300, 1e23)


@pytest.mark.parametrize("temperature,density", [(0, 1e19), (-5, 1e19)])
def test_a_non_positive_temperature_is_refused(temperature, density):
    with pytest.raises(ValueError, match="positive"):
        tas.band_occupations(_toy(), temperature, density)


@pytest.mark.parametrize("electrons,holes", [(-1e19, None), (1e19, -1e18)])
def test_a_negative_density_is_refused(electrons, holes):
    with pytest.raises(ValueError, match="non-negative"):
        tas.band_occupations(_toy(), 300, electrons, hole_density=holes)


def test_electrons_and_holes_can_differ_and_each_holds_its_own_density():
    """After a defect has captured some of one kind (part 6), n != p."""
    occ = tas.band_occupations(_toy(), 300, 1e20, hole_density=3e19)
    assert occ.realised_electron_density_cm3 == pytest.approx(1e20, rel=1e-8)
    assert occ.realised_hole_density_cm3 == pytest.approx(3e19, rel=1e-8)


def test_no_holes_leave_the_valence_band_dark():
    """All holes captured: the valence band is as it was, so hole absorption
    vanishes and the bleach comes from the electrons alone."""
    toy = _toy()
    occ = tas.band_occupations(toy, 300, 1e20, hole_density=0.0)
    assert occ.hole_quasi_fermi_eV is None and occ.realised_hole_density_cm3 == 0.0
    np.testing.assert_array_equal(occ.light[occ.valence[:, 0]], 1.0)
    spectrum = tas.transient_absorption(toy, 300, 1e20, hole_density=0.0, energy_range=(0.0, 6.0))
    assert not np.any(spectrum.metadata["components_cm-1"]["hole_absorption"])
    assert spectrum.metadata["vbm_minus_hole_quasi_fermi_eV"] is None
    assert spectrum.metadata["components_cm-1"]["bleach"].min() < 0


def test_no_carriers_at_all_give_no_signal():
    spectrum = tas.transient_absorption(_toy(), 300, 0.0)
    assert not np.any(spectrum.intensities)


def test_channels_and_band_pairs_each_sum_exactly_to_the_total():
    spectrum = tas.transient_absorption(_toy(), 300, 1e21, energy_range=(0.0, 6.0))
    md = spectrum.metadata
    scale = np.abs(spectrum.intensities).max()
    np.testing.assert_allclose(sum(md["components_cm-1"].values()), spectrum.intensities,
                               rtol=0, atol=1e-9 * scale)
    listed = sum(np.asarray(p["delta_alpha_cm-1"]) for p in md["band_pairs"])
    other = md["other_band_pairs_cm-1"]
    np.testing.assert_allclose(listed + (0.0 if other is None else other), spectrum.intensities,
                               rtol=0, atol=1e-9 * scale)
    np.testing.assert_allclose(md["alpha_light_cm-1"] - md["alpha_dark_cm-1"], spectrum.intensities,
                               rtol=0, atol=1e-9 * scale)


def test_each_channel_lands_where_its_bands_put_it():
    spectrum = tas.transient_absorption(_toy(), 300, 1e21, energy_range=(0.0, 6.0))
    e, parts = spectrum.positions, spectrum.metadata["components_cm-1"]
    assert e[np.argmin(parts["bleach"])] == pytest.approx(1.0, abs=0.15)
    assert e[np.argmax(parts["hole_absorption"])] == pytest.approx(1.5, abs=0.15)
    assert e[np.argmax(parts["electron_absorption"])] == pytest.approx(3.0, abs=0.15)
    assert parts["bleach"].min() < 0 and parts["stimulated_emission"].min() < 0
    labels = {p["label"] for p in spectrum.metadata["band_pairs"]}
    assert {"VB->CB", "VB-1->VB", "CB->CB+1"} <= labels


def test_the_signal_is_linear_in_density_until_the_band_edges_fill():
    low = tas.transient_absorption(_toy(), 300, 1e16).intensities
    double = tas.transient_absorption(_toy(), 300, 2e16).intensities
    np.testing.assert_allclose(double, 2.0 * low, rtol=0, atol=1e-3 * np.abs(double).max())


def test_the_scissor_moves_interband_transitions_and_nothing_else():
    """tas.py part 4: why band_gap is an argument, not Spectrum.shifted afterwards."""
    toy = _toy()
    results = {}
    for gap in (None, 1.4):
        occ = tas.band_occupations(toy, 300, 1e20, band_gap=gap)
        eigenvalues, _ = tas._scissored(toy, occ.valence, gap)
        x0, _, ids, groups = tas._pump_induced_transitions(toy, eigenvalues, occ, np.ones(4, bool))
        channel = np.array([groups[i][3] for i in ids])
        results[gap] = {c: np.sort(x0[channel == c]) for c in tas.CHANNELS}
    for c in ("bleach", "stimulated_emission"):
        np.testing.assert_allclose(results[1.4][c], results[None][c] + 0.4, atol=1e-12)
    for c in ("hole_absorption", "electron_absorption"):
        np.testing.assert_allclose(results[1.4][c], results[None][c], atol=1e-12)
    assert tas.transient_absorption(toy, 300, 1e20, band_gap=1.4).metadata["band_gap_eV"] == pytest.approx(1.4)


def test_a_gapless_ground_state_is_refused():
    with pytest.raises(ValueError, match="No band gap"):
        tas.band_occupations(_toy(cb0_offset=-0.2), 300, 1e19)


def test_missing_matrix_elements_are_refused_not_read_as_zero():
    # Electrons in CB0 need CB0->CB1, which a WAVEDER holding only the two
    # valence bands' pairs does not contain.
    with pytest.raises(ValueError, match="LVEL"):
        tas.transient_absorption(_toy(stored=2), 300, 1e20)
    # Holding CB0's pairs is enough: the pump changes nothing beyond it.
    np.testing.assert_allclose(tas.transient_absorption(_toy(stored=3), 300, 1e20).intensities,
                               tas.transient_absorption(_toy(), 300, 1e20).intensities)


# ---------------------------------------------------------------------------
# 3. Real VASP output: PyTASER's CdTe fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cdte():
    return tas.parse_tas_calculation(LVEL_ISYM0)


def test_the_fixture_parses_and_reproduces_vasps_own_eps2(cdte):
    md = cdte.metadata
    assert (md["nbands"], md["nkpoints"], md["ispin"], md["waveder_stored_bands"]) == (24, 36, 1, 24)
    check = md["dielectric_self_check"]
    assert check["compared"] and check["max_relative_deviation_eps2"] < 1e-3
    assert check["max_relative_deviation_eps1"] < 2e-3
    occ = tas.band_occupations(cdte, 300, 1e19)
    assert occ.cbm_eV - occ.vbm_eV == pytest.approx(0.6702, abs=1e-4)


def test_a_misread_waveder_is_refused(monkeypatch):
    read = tas._read_waveder
    monkeypatch.setattr(tas, "_read_waveder", lambda path, gamma: 1.1 * read(path, gamma))
    with pytest.raises(ValueError, match="misread"):
        tas.parse_tas_calculation(LVEL_ISYM0)


def test_symmetry_on_and_no_lvel_give_the_same_tas(cdte):
    """tas.py part 0: 8 irreducible k-points without LVEL, against 36 with
    ISYM=0 and LVEL. These are two separate VASP runs, so they agree to
    within their own numerical noise."""
    reduced = tas.parse_tas_calculation(NO_LVEL_SYMMETRY)
    assert (reduced.metadata["nkpoints"], reduced.metadata["waveder_stored_bands"]) == (8, 18)
    assert reduced.metadata["dielectric_self_check"]["max_relative_deviation_eps2"] < 1e-3
    full = tas.transient_absorption(cdte, 300, 1e19).intensities
    ours = tas.transient_absorption(reduced, 300, 1e19).intensities
    assert np.max(np.abs(ours - full)) / np.max(np.abs(full)) < 1e-3


def test_fixture_tas_holds_the_requested_carriers_and_is_bleach_led(cdte):
    spectrum = tas.transient_absorption(cdte, 300, 1e19)
    md = spectrum.metadata
    assert md["realised_electron_density_cm-3"] == pytest.approx(1e19, rel=1e-8)
    assert md["realised_hole_density_cm-3"] == pytest.approx(1e19, rel=1e-8)
    assert spectrum.kind == "tas" and not spectrum.is_stick
    assert spectrum.intensities.min() < -1e3
    assert md["band_pairs"][0]["label"] in {"VB->CB", "VB-1->CB", "VB-2->CB"}


def test_the_dos_route_under_populates_and_says_so(cdte):
    """tas.py part 2(a): PyTASER's quasi-Fermi levels, solved on the
    SIGMA-smeared DOS, leave the fixture's k-point states holding a tenth
    of the electrons and a twentieth of the holes asked for."""
    with pytest.warns(UserWarning, match="not the 1e\\+19 requested"):
        occ = tas.band_occupations(cdte, 300, 1e19, quasi_fermi_levels="dos")
    assert occ.realised_electron_density_cm3 / 1e19 == pytest.approx(0.0995, rel=0.02)
    assert occ.realised_hole_density_cm3 / 1e19 == pytest.approx(0.0500, rel=0.02)
    assert occ.electron_quasi_fermi_eV - occ.cbm_eV == pytest.approx(-0.158, abs=2e-3)


# --- PyTASER itself as the reference ---------------------------------------


@pytest.fixture(scope="module")
def pytaser_generator():
    pytest.importorskip("pytaser")
    # Importing pytaser.generator installs an 'ignore' filter for every
    # RuntimeWarning in the interpreter (tas.py part 2f). catch_warnings
    # undoes it when the import is done, so it cannot hide a warning from
    # the rest of the suite.
    with warnings.catch_warnings():
        import pytaser.generator as generator

        warnings.simplefilter("ignore")
        tg = generator.TASGenerator.from_vasp_outputs(
            str(LVEL_ISYM0 / "vasprun.xml.gz"), str(LVEL_ISYM0 / "WAVEDER")
        )
    return generator, tg


def _pytaser_alpha(generator, tg, occupations):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alpha, _ = generator.occ_dependent_alpha(tg.dfc, occupations, sigma=0.1, processes=1)
    return {key: value.real for key, value in alpha.items()}


def _lowered_cutoff(generator, cutoff):
    """PyTASER's own transition filter, with its |f_i - f_f| > 0.01 cut
    replaced, and otherwise unchanged."""
    from pymatgen.electronic_structure.core import Spin

    def get_nonzero_band_transitions(occs, eigs_shifted, rspin, spin, sigma, nedos, deltae, ismear,
                                     min_band, max_band, nk):
        s = 0 if spin == Spin.up else 1
        ib, jb, ik = np.meshgrid(np.arange(min_band, max_band + 1), np.arange(min_band, max_band + 1),
                                 np.arange(nk), indexing="ij")
        keep = (eigs_shifted[jb, ik, s] > eigs_shifted[ib, ik, s]) & (np.abs(occs[ib, ik] - occs[jb, ik]) > cutoff)
        n = int(keep.sum())
        return list(zip_longest(ib[keep].ravel(), jb[keep].ravel(), ik[keep].ravel(), [rspin] * n,
                                [spin] * n, [sigma] * n, [nedos] * n, [deltae] * n, [ismear] * n,
                                fillvalue=None))

    return get_nonzero_band_transitions


def _occupancies(tg, temperature, density):
    from pymatgen.electronic_structure.core import Spin

    return (tg.band_occupancies(temperature, density, dark=True)[Spin.up],
            tg.band_occupancies(temperature, density, dark=False)[Spin.up])


def test_matches_pytaser_occupations_and_dark_absorption(cdte, pytaser_generator):
    generator, tg = pytaser_generator
    dark, light = _occupancies(tg, 300, 1e19)
    with pytest.warns(UserWarning):
        occ = tas.band_occupations(cdte, 300, 1e19, quasi_fermi_levels="dos")
    np.testing.assert_allclose(occ.dark[..., 0], dark, rtol=0, atol=1e-15)
    np.testing.assert_allclose(occ.light[..., 0], light, rtol=0, atol=1e-15)

    with pytest.warns(UserWarning):
        spectrum = tas.transient_absorption(cdte, 300, 1e19, quasi_fermi_levels="dos",
                                            band_window_eV=6.0, energy_range=(0.2, 5.0))
    grid = np.arange(cdte.nedos) * cdte.energy_step_eV
    window = (grid >= 0.2) & (grid <= 5.0)
    reference = _pytaser_alpha(generator, tg, dark)["both"][window]
    # 1.1e-7 is the two codes' hc: PyTASER's 1.23984212e-4 eV cm against
    # optical.py's CODATA 1.239841984e-4. On top of it, PyTASER squares the
    # matrix elements in single precision; hence relative to the peak.
    ours = np.asarray(spectrum.metadata["alpha_dark_cm-1"])
    assert np.max(np.abs(ours - reference)) / np.max(reference) < 2e-7


def test_matches_pytaser_under_illumination_with_its_cutoff_lowered(cdte, pytaser_generator, monkeypatch):
    generator, tg = pytaser_generator
    monkeypatch.setattr(generator, "get_nonzero_band_transitions", _lowered_cutoff(generator, 1e-10))
    dark, light = _occupancies(tg, 300, 1e19)
    reference = _pytaser_alpha(generator, tg, light)["both"] - _pytaser_alpha(generator, tg, dark)["both"]
    with pytest.warns(UserWarning):
        spectrum = tas.transient_absorption(cdte, 300, 1e19, quasi_fermi_levels="dos",
                                            band_window_eV=6.0, energy_range=(0.2, 5.0))
    grid = np.arange(cdte.nedos) * cdte.energy_step_eV
    reference = reference[(grid >= 0.2) & (grid <= 5.0)]
    assert np.max(np.abs(spectrum.intensities - reference)) / np.max(np.abs(reference)) < 5e-7


def test_pytaser_cutoff_drops_photoinduced_absorption(pytaser_generator, monkeypatch):
    """tas.py part 2(b): what PyTASER's 0.01 cut removes from the pump-on
    spectrum at 1e19 cm^-3, with its own occupations."""
    generator, tg = pytaser_generator
    dark, light = _occupancies(tg, 300, 1e19)
    with_cut = _pytaser_alpha(generator, tg, light)["both"]
    monkeypatch.setattr(generator, "get_nonzero_band_transitions", _lowered_cutoff(generator, 1e-10))
    without_cut = _pytaser_alpha(generator, tg, light)["both"]
    grid = np.arange(tg.dfc.nedos) * tg.dfc.deltae
    window = (grid >= 0.2) & (grid <= 5.0)
    dropped = (without_cut - with_cut)[window]
    signal = np.max(np.abs((without_cut - _pytaser_alpha(generator, tg, dark)["both"])[window]))
    assert 0.01 < dropped.max() / signal < 0.05  # ~19 cm^-1 against a ~870 cm^-1 bleach
    assert dropped.max() > -dropped.min()  # net photoinduced *absorption*


@pytest.mark.parametrize("density,low,high", [(1e19, 0.0, 0.005), (1e20, 0.01, 0.03)])
def test_pytasers_separate_emission_conversion(pytaser_generator, density, low, high):
    """tas.py part 2(c): PyTASER's abs - em - dark against the net
    conversion, both from its own arrays."""
    generator, tg = pytaser_generator
    dark, light = _occupancies(tg, 300, density)
    lit, off = _pytaser_alpha(generator, tg, light), _pytaser_alpha(generator, tg, dark)
    grid = np.arange(tg.dfc.nedos) * tg.dfc.deltae
    window = (grid >= 0.3) & (grid <= 5.0)
    separate = (lit["absorption"] - lit["emission"] - off["both"])[window]
    net = (lit["both"] - off["both"])[window]
    assert low <= np.max(np.abs(separate - net)) / np.max(np.abs(net)) < high


def test_importing_pytaser_changes_warnings_everywhere_and_tas_does_not():
    """tas.py part 2(f), in a fresh interpreter: the filter PyTASER
    installs, and that this package installs none."""
    pytest.importorskip("pytaser")
    code = (
        "import warnings\n"
        "import doped_spectra.tas\n"
        "ours = [f for f in warnings.filters if f[2] is RuntimeWarning and f[0] == 'ignore']\n"
        "import pytaser.generator\n"
        "theirs = [f for f in warnings.filters if f[2] is RuntimeWarning and f[0] == 'ignore']\n"
        "print(len(ours), len(theirs))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            cwd=Path(__file__).parents[1], check=True)
    assert result.stdout.split() == ["0", "1"]


# ---------------------------------------------------------------------------
# Spin-polarised calculations: refused until one is pinned against VASP
# ---------------------------------------------------------------------------


def _fortran_records(path: Path) -> list[bytes]:
    raw, records, position = path.read_bytes(), [], 0
    while position < len(raw):
        length = int(np.frombuffer(raw, np.int32, 1, position)[0])
        records.append(raw[position + 4:position + 4 + length])
        position += length + 8
    return records


def _as_ispin_2(source: Path, target: Path, *, second_channel: bool) -> Path:
    """``source``, an ISPIN = 1 fixture, relabelled ISPIN = 2 in ``target``.

    ``second_channel`` also writes the spin-down eigenvalues and WAVEDER
    block, as copies of the spin-up ones. That is a stand-in built on the
    layout pymatgen's reader assumes; it is not VASP's output."""
    target.mkdir()
    with gzip.open(source / "vasprun.xml.gz", "rt") as handle:
        root = ElementTree.fromstring(handle.read())
    ispin = next(node for node in root.iter("i") if node.get("name") == "ISPIN")
    assert ispin.text.strip() == "1"
    ispin.text = "     2"
    if second_channel:
        # Both blocks: pymatgen keeps the last <eigenvalues> it meets, which
        # is the copy under <projected>.
        for eigenvalues in root.iter("eigenvalues"):
            spins = eigenvalues.find("array/set")
            down = copy.deepcopy(spins.find("set"))
            down.set("comment", "spin 2")
            spins.append(down)
    with gzip.open(target / "vasprun.xml.gz", "wb") as handle:
        handle.write(ElementTree.tostring(root))

    header, nodes, plasmon, cder = _fortran_records(source / "WAVEDER")
    if second_channel:
        nbands, stored, nkpoints, _ = np.frombuffer(header, np.int32)
        header = np.array([nbands, stored, nkpoints, 2], np.int32).tobytes()
        block = np.frombuffer(cder, np.complex64).reshape(3, 1, nkpoints, stored, nbands)
        cder = np.repeat(block, 2, axis=1).tobytes()
    with open(target / "WAVEDER", "wb") as handle:
        for record in (header, nodes, plasmon, cder):
            length = np.int32(len(record)).tobytes()
            handle.write(length + record + length)
    return target


def test_a_spin_polarised_calculation_is_refused_with_the_reason(tmp_path):
    """FINALISE 1.4, G4: the reader took ISPIN = 2 without ever having been
    checked on one. The refusal comes from the INCAR tag, before the
    eigenvalues or the WAVEDER are looked at."""
    run = _as_ispin_2(NO_LVEL_SYMMETRY, tmp_path / "ispin2", second_channel=False)
    with pytest.raises(ValueError, match="ISPIN = 2") as refusal:
        tas.parse_tas_calculation(run)
    message = str(refusal.value)
    assert "no spin-polarised WAVEDER" in message
    assert "allow_spin_polarised=True" in message


def test_a_spin_polarised_calculation_can_be_accepted_and_says_it_is_unvalidated(tmp_path):
    """The waiver. Two identical spin channels must give the ISPIN = 1
    spectrum, which pins the package's own spin factor and sums. It says
    nothing about how VASP lays a spin-polarised WAVEDER out, which is
    what stays unvalidated, and the metadata says so."""
    run = _as_ispin_2(NO_LVEL_SYMMETRY, tmp_path / "ispin2", second_channel=True)
    with pytest.warns(UserWarning, match="spin-polarised"):
        polarised = tas.parse_tas_calculation(run, allow_spin_polarised=True)
    assert polarised.metadata["ispin"] == 2
    assert "not validated" in polarised.metadata["spin_polarised"]
    assert "allow_spin_polarised=True" in polarised.metadata["spin_polarised"]
    assert polarised.metadata["dielectric_self_check"]["max_relative_deviation_eps2"] < 1e-3

    reference = tas.parse_tas_calculation(NO_LVEL_SYMMETRY)
    assert "spin_polarised" not in reference.metadata
    paired = tas.transient_absorption(reference, 300, 1e19).intensities
    ours = tas.transient_absorption(polarised, 300, 1e19).intensities
    np.testing.assert_allclose(ours, paired, rtol=1e-9, atol=1e-9 * np.max(np.abs(paired)))


def test_cli_refuses_a_spin_polarised_calculation_until_told_to_accept_it(tmp_path, capsys):
    run = _as_ispin_2(NO_LVEL_SYMMETRY, tmp_path / "ispin2", second_channel=True)
    command = ["tas", "parse", "--dir", str(run), "--carrier-density", "1e19",
               "--output", str(tmp_path / "tas_spectrum.json")]
    assert cli.main(command) == 1
    assert "--allow-spin-polarised" in capsys.readouterr().err
    with pytest.warns(UserWarning, match="spin-polarised"):
        assert cli.main([*command, "--allow-spin-polarised"]) == 0
    spectrum = cli._read_spectrum_json(tmp_path / "tas_spectrum.json")
    assert "not validated" in spectrum.metadata["spin_polarised"]


@pytest.mark.parametrize("stage", ["defect", "kinetics"])
def test_the_defect_and_kinetics_commands_take_the_same_waiver(stage):
    extra = ["--delays", "1e-12", "1e-6"] if stage == "kinetics" else []
    args = cli.build_parser().parse_args(["tas", stage, "--host", "host", "--carrier-density", "1e19",
                                          "--allow-spin-polarised", *extra])
    assert args.allow_spin_polarised is True


# ---------------------------------------------------------------------------
# Setup, CLI and plotting
# ---------------------------------------------------------------------------


@pytest.fixture
def cdte_poscar(tmp_path):
    from pymatgen.core import Lattice, Structure

    structure = Structure.from_spacegroup("F-43m", Lattice.cubic(6.48), ["Cd", "Te"],
                                          [[0, 0, 0], [0.25, 0.25, 0.25]])
    path = tmp_path / "POSCAR"
    structure.to(filename=str(path), fmt="poscar")
    return path


def test_setup_writes_loptics_and_lvel_and_leaves_symmetry_on(cdte_poscar, tmp_path):
    from pymatgen.io.vasp.inputs import Incar

    out = tmp_path / "tas"
    assert cli.main(["tas", "setup", "--structure", str(cdte_poscar), "--kpoints", "8 8 8",
                     "--nbands", "24", "--output-dir", str(out)]) == 0
    incar = Incar.from_file(out / "INCAR")
    assert incar["LOPTICS"] is True and incar["LVEL"] is True and incar["NBANDS"] == 24
    assert "ISYM" not in incar
    assert (out / "KPOINTS").exists() and (out / "tas_manifest.yaml").exists()


def test_setup_needs_kpoints_and_refuses_a_defect_entry(cdte_poscar, tmp_path):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["tas", "setup", "--structure", str(cdte_poscar)])
    assert cli.main(["tas", "setup", "--from-json", "defects.json", "--defect-entry", "v_Cd_0",
                     "--kpoints", "4 4 4", "--nbands", "24", "--output-dir", str(tmp_path / "x")]) == 2


def test_parse_and_plot_end_to_end(tmp_path):
    spectrum_json = tmp_path / "tas_spectrum.json"
    assert cli.main(["tas", "parse", "--dir", str(LVEL_ISYM0), "--carrier-density", "1e19",
                     "--band-gap", "1.5", "--output", str(spectrum_json)]) == 0
    spectrum = cli._read_spectrum_json(spectrum_json)
    assert spectrum.kind == "tas"
    assert spectrum.metadata["band_gap_eV"] == pytest.approx(1.5)
    assert set(spectrum.metadata["components_cm-1"]) == set(tas.CHANNELS)
    for extra in ([], ["--xaxis", "wavelength", "--band-pairs", "3", "--components", "--no-transparent"]):
        figure = tmp_path / f"tas{len(extra)}.png"
        assert cli.main(["tas", "plot", "--input", str(spectrum_json), "--output", str(figure), *extra]) == 0
        assert figure.stat().st_size > 0


def test_plot_tas_draws_the_total_and_the_channels_that_matter(cdte):
    spectrum = tas.transient_absorption(cdte, 300, 1e19)
    ax = plotting.plot_tas(spectrum)
    labels = ax.get_legend_handles_labels()[1]
    assert r"$\Delta\alpha$" in labels and "bleach" in labels
    assert "stimulated emission" not in labels  # under 1% of the total here
    assert ax.get_xlabel() == "Photon energy (eV)"
    ax = plotting.plot_tas(spectrum, xaxis="wavelength", components=False)
    assert ax.get_xlabel() == "Wavelength (nm)"


def test_band_pairs_replace_the_channels_and_never_share_their_colours(cdte):
    spectrum = tas.transient_absorption(cdte, 300, 1e19)
    ax = plotting.plot_tas(spectrum, band_pairs=4, label="CdTe, 1e19")
    labels = ax.get_legend_handles_labels()[1]
    # The total keeps its own label however many pairs are drawn: it once
    # took the last pair's, from a loop variable that shadowed `label`.
    assert labels[-1] == "CdTe, 1e19"
    assert "bleach" not in labels
    # On this Gamma-dominated mesh the three top valence bands are degenerate,
    # so their three identical curves are drawn once, as their sum.
    assert r"VB-2 + VB-1 + VB $\rightarrow$ CB" in labels
    merged = next(line for line in ax.get_lines() if line.get_label().startswith("VB-2 + "))
    single = np.asarray(spectrum.metadata["band_pairs"][0]["delta_alpha_cm-1"])
    np.testing.assert_allclose(merged.get_ydata(), 3.0 * single, rtol=1e-5)
    ax = plotting.plot_tas(spectrum, band_pairs=4, components=True)
    colors = {line.get_label(): line.get_color() for line in ax.get_lines()}
    channel_colors = {colors[name] for name in ("bleach", "electron absorption") if name in colors}
    pair_colors = {c for label, c in colors.items() if r"$\rightarrow$" in label}
    assert channel_colors and len(pair_colors) == 2 and not channel_colors & pair_colors
    with pytest.raises(ValueError, match="kind='tas'"):
        plotting.plot_tas(Spectrum([1.0], [1.0], kind="optical", units="eV", is_stick=False))
