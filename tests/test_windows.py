"""Tests for doped_spectra.windows -- interesting_windows and
default_broadening_fwhm, the two pieces of manual judgement
report.analyse_defect needs removed before it can scan an arbitrary
bulk/defect pair with no prior knowledge of where the interesting physics
is.

Two kinds of check: synthetic spectra where the right answer is known by
construction (a single line moved in an otherwise-identical massif should
give exactly one window, centred on it), and scenarios built to match
real, previously hand-identified results on v_Cd(0) in CdTe (the Te 3d
XPS shoulders, the NMR dimer's large shifts, the 153.6 cm^-1 Raman mode --
see raman.py's/phonons.py's own module docstrings for that same number),
so this isn't validated purely in the abstract.
"""

from __future__ import annotations

import numpy as np
import pytest

from doped_spectra.core import Spectrum
from doped_spectra.windows import default_broadening_fwhm, interesting_windows


def _spectrum(positions, intensities, kind="xps", units="eV", is_stick=True):
    return Spectrum(
        positions=np.asarray(positions, dtype=float),
        intensities=np.asarray(intensities, dtype=float),
        kind=kind,
        units=units,
        is_stick=is_stick,
    )


# ---------------------------------------------------------------------------
# Known-answer synthetic cases
# ---------------------------------------------------------------------------


def test_single_shifted_line_gives_one_window_centred_on_it():
    """The core known-answer case: an otherwise-identical massif of lines,
    one of them moved -- interesting_windows must return exactly one
    window, and it must actually contain the moved line."""
    massif_positions = np.array([50.0, 120.0, 200.0, 260.0, 340.0, 410.0])
    massif_intensities = np.array([1.0, 0.8, 0.6, 0.9, 0.5, 0.7])

    bulk = _spectrum(massif_positions, massif_intensities, kind="raman", units="cm-1")
    moved = massif_positions.copy()
    moved[2] = 208.0  # the 200.0 line shifts by 8 cm^-1 -- a modest,
    # realistic defect-induced shift, well within a few linewidths
    # (merge_distance defaults to 3*fwhm) so the "vanishes here, appears
    # there" signal reads as one perturbed feature, not two independent
    # ones -- a much larger, implausible shift would legitimately produce
    # two separate windows instead, which is not a bug in the detection.
    defect = _spectrum(moved, massif_intensities, kind="raman", units="cm-1")

    windows = interesting_windows(defect, reference=bulk, fwhm=5.0)

    assert len(windows) == 1
    w = windows[0]
    assert w["xmin"] < 208.0 < w["xmax"]
    assert w["xmin"] < 200.0 < w["xmax"]  # covers both the old and new position
    assert w["method"] == "bulk_diff"


def test_a_bleach_is_a_feature_and_the_diff_is_scaled_by_its_magnitude():
    """Signed (TAS) spectra. The bulk-difference scale is the largest
    magnitude, not the maximum. For a bleach the maximum is ~0, and the
    1e-30 fallback used to flag every point where the two curves differed
    at all: here, everywhere the added Gaussian had not yet underflowed,
    most of the 5 eV range."""
    x = np.linspace(0.0, 5.0, 1001)
    reference = _spectrum(x, -1000.0 * np.exp(-(((x - 2.0) / 0.2) ** 2)), kind="tas", is_stick=False)
    changed = _spectrum(x, reference.intensities - 300.0 * np.exp(-(((x - 3.5) / 0.1) ** 2)),
                        kind="tas", is_stick=False)

    windows = interesting_windows(changed, reference=reference)

    assert len(windows) == 1
    assert windows[0]["xmin"] < 3.5 < windows[0]["xmax"]
    assert windows[0]["xmax"] - windows[0]["xmin"] < 1.5


def test_identical_spectra_give_no_windows():
    positions = np.array([50.0, 120.0, 200.0])
    intensities = np.array([1.0, 0.8, 0.6])
    bulk = _spectrum(positions, intensities, kind="raman", units="cm-1")
    defect = _spectrum(positions.copy(), intensities.copy(), kind="raman", units="cm-1")

    assert interesting_windows(defect, reference=bulk, fwhm=5.0) == []


def test_windows_sorted_by_score_descending():
    positions = np.array([50.0, 150.0, 250.0, 350.0])
    intensities = np.array([1.0, 1.0, 1.0, 1.0])
    bulk = _spectrum(positions, intensities, kind="raman", units="cm-1")

    moved = positions.copy()
    moved[1] += 5.0  # small shift -> small diff
    defect_intensities = intensities.copy()
    defect_intensities[3] = 3.0  # big intensity change -> big diff
    defect = _spectrum(moved, defect_intensities, kind="raman", units="cm-1")

    windows = interesting_windows(defect, reference=bulk, fwhm=5.0)
    assert len(windows) == 2
    assert windows[0]["score"] >= windows[1]["score"]
    assert windows[0]["xmin"] < 350.0 < windows[0]["xmax"]


def test_outlier_detection_flags_isolated_peaks_only():
    """No-reference fallback: a tight cluster of "bulk-like" peaks plus a
    couple of genuine outliers -- only the outliers should be flagged.
    The cluster is bounded (uniform, not normal), so no cluster member
    can itself cross the IQR fence by chance -- a normal sample would
    legitimately produce the occasional "mild outlier" at 20 points, which
    isn't what this test is checking for."""
    rng = np.random.default_rng(0)
    cluster = rng.uniform(-10.0, 10.0, size=20)
    outliers = np.array([500.0, -400.0])
    positions = np.concatenate([cluster, outliers])
    intensities = np.ones_like(positions)
    spectrum = _spectrum(positions, intensities, kind="nmr", units="ppm")

    windows = interesting_windows(spectrum, reference=None, fwhm=5.0)

    assert len(windows) == 2
    centers = sorted(w["center"] for w in windows)
    assert centers[0] == pytest.approx(-400.0, abs=10.0)
    assert centers[1] == pytest.approx(500.0, abs=10.0)
    for w in windows:
        assert w["method"] == "outlier"


def test_outlier_detection_returns_empty_with_too_few_peaks():
    spectrum = _spectrum([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], kind="nmr", units="ppm")
    assert interesting_windows(spectrum, reference=None) == []


def test_outlier_detection_returns_empty_when_all_peaks_coincide():
    spectrum = _spectrum([5.0] * 8, [1.0] * 8, kind="nmr", units="ppm")
    assert interesting_windows(spectrum, reference=None) == []


# ---------------------------------------------------------------------------
# Scenarios matching real, previously hand-identified v_Cd(0)/CdTe results
# (constructed to have the same reported positions -- not the actual raw
# calculation output, which isn't part of this test suite's fixtures, but
# built to genuinely exercise the detection the same way that output would)
# ---------------------------------------------------------------------------


def test_finds_te_3d_xps_shoulders():
    """Te 3d core-level shoulders at -0.47/+0.53 eV next to the main line
    -- two new features close enough together that a poorly-chosen merge
    distance could either miss one or merge both into the (unperturbed)
    main line; a typical lab XPS resolution (~0.15 eV) should resolve all
    three as distinct windows around the two shoulders only."""
    bulk = _spectrum([0.0], [1.0], kind="xps", units="eV")
    defect = _spectrum([0.0, -0.47, 0.53], [1.0, 0.3, 0.35], kind="xps", units="eV")

    windows = interesting_windows(defect, reference=bulk, fwhm=0.15)

    assert len(windows) == 2
    centers = sorted(w["center"] for w in windows)
    assert centers[0] == pytest.approx(-0.47, abs=0.05)
    assert centers[1] == pytest.approx(0.53, abs=0.05)
    # The unperturbed main line at 0.0 eV must not itself be flagged.
    for w in windows:
        assert not (w["xmin"] < 0.0 < w["xmax"] and abs(w["center"]) < 0.1)


def test_finds_nmr_dimer_shifts_far_outside_bulk_range():
    """The A-center/dimer sites at roughly +18000/-25000 ppm, against a
    supercell where every other (far-from-defect) site sits within a few
    hundred ppm of zero -- exactly the "no separate bulk calculation, use
    internal referencing" case nmr.py's own module docstring describes:
    once shifts are already referenced, there is no separate bulk
    Spectrum left to diff against, only the outlier method applies. The
    "bulk-like" shifts are bounded (uniform, not normal), so none of them
    can itself cross the IQR fence by chance -- a normal sample would
    legitimately produce the occasional "mild outlier" at 30 points, which
    isn't what this test is checking for."""
    rng = np.random.default_rng(1)
    bulk_like_shifts = rng.uniform(-80.0, 80.0, size=30)
    dimer_shifts = np.array([18000.0, -25000.0])
    shifts = np.concatenate([bulk_like_shifts, dimer_shifts])
    spectrum = _spectrum(shifts, np.ones_like(shifts), kind="nmr", units="ppm")

    windows = interesting_windows(spectrum, reference=None)

    assert len(windows) == 2
    centers = sorted(w["center"] for w in windows)
    assert centers[0] == pytest.approx(-25000.0, rel=0.01)
    assert centers[1] == pytest.approx(18000.0, rel=0.01)


def test_finds_153p6_cm1_raman_mode():
    """The Te-Te dimer stretch mode at 153.6 cm^-1 (see raman.py's/
    phonons.py's own module docstrings for the same real result on
    neutral v_Cd in CdTe) -- a genuinely new, symmetry-broken mode with no
    bulk counterpart at all, next to a set of bulk modes that survive
    into the defect spectrum roughly unperturbed."""
    bulk_modes = np.array([65.0, 140.0, 173.5, 167.3, 210.0])
    bulk = _spectrum(bulk_modes, np.full_like(bulk_modes, 0.5), kind="raman", units="cm-1")

    defect_positions = np.append(bulk_modes, 153.6)
    defect_intensities = np.append(np.full_like(bulk_modes, 0.5), 1.0)
    defect = _spectrum(defect_positions, defect_intensities, kind="raman", units="cm-1")

    windows = interesting_windows(defect, reference=bulk, fwhm=5.0)

    assert len(windows) == 1
    assert windows[0]["xmin"] < 153.6 < windows[0]["xmax"]


# ---------------------------------------------------------------------------
# default_broadening_fwhm
# ---------------------------------------------------------------------------


def test_default_broadening_fwhm_raises_for_continuous_kind():
    spectrum = _spectrum([1.0, 2.0], [1.0, 1.0], kind="xas", is_stick=False)
    with pytest.raises(ValueError, match="continuous"):
        default_broadening_fwhm(spectrum)


@pytest.mark.parametrize("kind,unit", [("ir", "cm-1"), ("raman", "cm-1"), ("nmr", "ppm"), ("xps", "eV")])
def test_default_broadening_fwhm_within_bounds(kind, unit):
    rng = np.random.default_rng(2)
    positions = rng.uniform(0, 1000, size=15)
    spectrum = _spectrum(positions, np.ones_like(positions), kind=kind, units=unit)

    fwhm = default_broadening_fwhm(spectrum)

    from doped_spectra.windows import _FWHM_BOUNDS

    lo, hi = _FWHM_BOUNDS[kind]
    assert lo <= fwhm <= hi


def test_default_broadening_fwhm_scales_with_close_lines():
    """Two lines much closer together than the technique's usual spacing
    should pull the default fwhm down towards the technique's own floor,
    not stay at some fixed value regardless of the data."""
    close = _spectrum([100.0, 100.5], [1.0, 1.0], kind="xps", units="eV")
    far = _spectrum([100.0, 900.0], [1.0, 1.0], kind="xps", units="eV")

    assert default_broadening_fwhm(close) <= default_broadening_fwhm(far)


def test_default_broadening_fwhm_single_peak_falls_back_to_floor():
    from doped_spectra.windows import _FWHM_BOUNDS

    spectrum = _spectrum([100.0], [1.0], kind="ir", units="cm-1")
    assert default_broadening_fwhm(spectrum) == _FWHM_BOUNDS["ir"][0]
