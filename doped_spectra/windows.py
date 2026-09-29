"""Automatic "where should I actually look" detection for a ``Spectrum``,
and a data-derived default broadening width to go with it -- the two
pieces of manual judgement ``report.analyse_defect`` needs to remove
before it can look at an arbitrary bulk/defect pair with no prior
knowledge of what the answer looks like.

Two independent, separately testable functions:

- ``default_broadening_fwhm``: a technique-appropriate broadening width
  derived from the spectrum's own peak spacing/spread, not a single
  hardcoded number shared across every technique (0.15 eV happens to suit
  XPS, 200 ppm happens to suit NMR -- neither suits the other).
- ``interesting_windows``: the energy/frequency/shift windows worth a
  closer look -- around a bulk-vs-defect difference above ``threshold``
  when a reference spectrum is given, or around outlier peaks (far from
  the bulk of the *other* peaks in the same spectrum, in IQR units) when
  it isn't. Works identically on stick spectra (broadened first, with
  ``default_broadening_fwhm`` if no ``fwhm`` is given) and already-
  continuous ones.

Neither function knows anything about which technique produced its input
-- they operate purely on ``core.Spectrum``'s own fields (``positions``,
``intensities``, ``is_stick``, ``kind`` only to look up a broadening
bound). All technique-specific glue (which directory holds what, how to
turn a parsed result into one of these ``Spectrum``s, atomic assignment)
is ``report.py``'s job, not this module's.
"""

from __future__ import annotations

import numpy as np

from .core import Spectrum

__all__ = ["default_broadening_fwhm", "interesting_windows"]

# (min, max) instrumental/natural linewidth this package will ever pick
# automatically, per stick-spectrum kind -- continuous kinds (xas/optical/
# photoemission/pl) have no entry: they're already broadened/sampled by
# the calculation or its parsing library (Spectrum.is_stick=False), so
# there is nothing for this package to broaden.
#
# - ir/raman: typical solid-state vibrational linewidths (natural +
#   instrumental) span roughly a few to a few tens of cm^-1 for a
#   well-resolved mode; VASP's own finite-displacement/DFPT phonons have
#   no natural linewidth at all (delta functions), so this is purely an
#   instrumental/presentation choice within that range.
# - nmr: solution/solid-state NMR linewidths vary enormously with nucleus
#   and quadrupolar coupling -- a quadrupolar nucleus near a defect
#   (exactly this package's main use case) can be many hundred ppm wide;
#   the floor (5 ppm) matches a well-resolved diamagnetic solid-state
#   line, the ceiling (2000 ppm) a strongly quadrupolar-broadened one.
# - xps: typical lab (Al/Mg K-alpha) XPS instrumental resolution is a few
#   hundred meV; the floor/ceiling bracket "high-resolution synchrotron"
#   to "lab source, unmonochromated".
_FWHM_BOUNDS: dict[str, tuple[float, float]] = {
    "ir": (2.0, 30.0),
    "raman": (2.0, 20.0),
    "nmr": (5.0, 2000.0),
    "xps": (0.1, 1.0),
    "xrd": (0.05, 0.3),  # degrees 2-theta; presentation width only
}


def default_broadening_fwhm(spectrum: Spectrum) -> float:
    """A broadening width (same units as ``spectrum.positions``) derived
    from the spectrum's own data, not a single number hardcoded across
    every technique.

    Rule: ``0.3 * min(median nearest-neighbour peak spacing, std of peak
    positions)``, clipped to the technique's own physically-reasonable
    instrumental range (``_FWHM_BOUNDS``). The two candidate scales cover
    the two ways a single hardcoded default goes wrong in opposite
    directions:

    - **Median spacing** stops two genuinely close lines from being
      smeared into one indistinguishable hump -- the failure mode a
      too-wide fixed default hits on a dense spectrum.
    - **Std of positions** still gives a sensible width when there's only
      one line, or all lines sit at nearly the same position (median
      spacing is then ~0 or undefined) -- the failure mode relying on
      spacing *alone* would hit.

    Taking the *smaller* of the two, then a fixed fraction (0.3, chosen so
    neighbouring lines at that spacing are still visibly resolved rather
    than merged) errs towards under- rather than over-broadening, since
    ``interesting_windows`` (built on this) failing to notice two
    close-but-resolved lines is a worse failure than a slightly
    under-smoothed plot.

    Raises
    ------
    ValueError
        ``spectrum.kind`` has no entry in ``_FWHM_BOUNDS`` -- i.e. it's
        already a continuous spectrum (``is_stick=False``) with nothing
        to broaden, or a kind this function doesn't know.
    """
    lo, hi = _FWHM_BOUNDS.get(spectrum.kind, (None, None))
    if lo is None:
        raise ValueError(
            f"No default broadening width for kind={spectrum.kind!r} -- only "
            f"stick-spectrum kinds have one ({sorted(_FWHM_BOUNDS)}); "
            "continuous kinds are already broadened/sampled by the "
            "calculation itself (see Spectrum.is_stick's docstring)."
        )

    positions = spectrum.positions
    if positions.size < 2:
        return lo

    sorted_positions = np.sort(positions)
    spacings = np.diff(sorted_positions)
    spacings = spacings[spacings > 0]
    median_spacing = float(np.median(spacings)) if spacings.size else 0.0
    std = float(np.std(positions))

    candidates = [c for c in (median_spacing, std) if c > 0]
    if not candidates:
        return lo  # every peak at exactly the same position -- degenerate

    fwhm = 0.3 * min(candidates)
    return float(np.clip(fwhm, lo, hi))


def _effective_linewidth(spectrum: Spectrum, fwhm: float | None) -> float:
    """The linewidth scale used to set ``margin``/``merge_distance``
    defaults -- ``fwhm`` if given, else ``default_broadening_fwhm`` for a
    stick spectrum, else a linewidth estimated directly from the
    continuous curve's own peaks (``scipy.signal.peak_widths``), falling
    back to 1% of the data range if no peak is found at all (e.g. a flat
    or monotonic curve)."""
    if fwhm is not None:
        return float(fwhm)
    if spectrum.is_stick:
        return default_broadening_fwhm(spectrum)

    from scipy.signal import find_peaks, peak_widths

    # |y|: a signed spectrum's features are its extrema of either sign (a
    # TAS bleach is a negative peak). Identical for a non-negative one.
    y = np.abs(spectrum.intensities)
    span = float(spectrum.positions.max() - spectrum.positions.min()) or 1.0
    if y.size == 0 or y.max() <= 0:
        return span * 0.01

    peaks, _ = find_peaks(y, prominence=0.05 * y.max())
    if peaks.size == 0:
        return span * 0.01

    widths_in_points = peak_widths(y, peaks, rel_height=0.5)[0]
    dx = float(np.median(np.diff(spectrum.positions))) if spectrum.positions.size > 1 else span
    estimate = float(np.median(widths_in_points)) * abs(dx)
    return estimate if estimate > 0 else span * 0.01


def _connected_regions(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start/end (inclusive) index pairs of each contiguous run of
    ``True`` in ``mask``."""
    regions: list[tuple[int, int]] = []
    start: int | None = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            regions.append((start, i - 1))
            start = None
    if start is not None:
        regions.append((start, len(mask) - 1))
    return regions


def _merge_regions(
    regions: list[tuple[int, int]], x: np.ndarray, merge_distance: float
) -> list[tuple[int, int]]:
    """Merge index-pair regions whose gap in ``x``-space is smaller than
    ``merge_distance`` -- "fewer, wider windows" rather than one window
    per grid point that happens to cross ``threshold``."""
    if not regions:
        return []
    merged = [list(regions[0])]
    for start, end in regions[1:]:
        gap = x[start] - x[merged[-1][1]]
        if gap < merge_distance:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [(int(s), int(e)) for s, e in merged]


def _windows_from_reference_diff(
    spectrum: Spectrum,
    reference: Spectrum,
    threshold: float,
    fwhm: float,
    margin: float,
    merge_distance: float,
    npoints: int,
) -> list[dict]:
    lo = min(spectrum.positions.min(), reference.positions.min())
    hi = max(spectrum.positions.max(), reference.positions.max())
    if lo >= hi:
        return []
    x = np.linspace(lo, hi, npoints)

    def _on_grid(s: Spectrum) -> np.ndarray:
        if s.is_stick:
            # Gaussian, not Spectrum.broadened's own Lorentzian default:
            # a Lorentzian's slowly-decaying (1/x^2) tails let a strong,
            # completely unperturbed line spuriously widen or merge a
            # nearby genuine feature's threshold-crossing region -- purely
            # an artefact of this internal detection step, not a claim
            # about the real lineshape (plotting the actual spectrum still
            # uses Spectrum.broadened's own default elsewhere).
            return s.broadened(x=x, fwhm=fwhm, shape="gaussian")[1]
        return np.interp(x, s.positions, s.intensities)

    y_defect = _on_grid(spectrum)
    y_bulk = _on_grid(reference)

    # Largest magnitude, not maximum: for a mostly negative (signed)
    # spectrum the maximum is ~0, and dividing by the 1e-30 fallback flagged
    # the whole range. Identical for a non-negative spectrum.
    scale = float(np.max(np.abs(y_bulk)))
    if scale <= 0:
        scale = max(float(np.max(np.abs(y_defect))), 1e-30)
    diff = np.abs(y_defect - y_bulk) / scale

    regions = _merge_regions(_connected_regions(diff > threshold), x, merge_distance)
    windows = []
    for start, end in regions:
        segment = diff[start : end + 1]
        peak_idx = start + int(np.argmax(segment))
        windows.append(
            {
                "xmin": float(x[start] - margin),
                "xmax": float(x[end] + margin),
                # Where the difference actually peaks, not the midpoint of
                # the (possibly asymmetric) threshold-crossing region --
                # more physically meaningful, and not skewed by one side
                # of an overlapping neighbouring feature crossing the
                # threshold further than the other.
                "center": float(x[peak_idx]),
                "score": float(segment.max()),
                "method": "bulk_diff",
            }
        )
    windows.sort(key=lambda w: w["score"], reverse=True)
    return windows


def _windows_from_outliers(
    spectrum: Spectrum,
    margin: float,
    merge_distance: float,
    outlier_iqr_multiplier: float,
) -> list[dict]:
    if spectrum.is_stick:
        positions = spectrum.positions
    else:
        from scipy.signal import find_peaks

        y = np.abs(spectrum.intensities)  # extrema of either sign, as _effective_linewidth
        if y.size == 0 or y.max() <= 0:
            return []
        peak_idx, _ = find_peaks(y, prominence=0.05 * y.max())
        positions = spectrum.positions[peak_idx]

    if positions.size < 5:
        # Too few peaks to define a robust "main mass" to be isolated
        # from -- not an error, just nothing this method can say.
        return []

    median = float(np.median(positions))
    q1, q3 = np.percentile(positions, [25, 75])
    iqr = float(q3 - q1)
    if iqr <= 0:
        # No spread at all in the "main mass" to define an outlier fence
        # from (e.g. a self-referenced shift spectrum where every far-
        # from-defect site sits at *exactly* zero by construction) --
        # there is no numeric "how far is enough" to compute the usual
        # way, but a peak that isn't at that single shared position is
        # still unambiguously the interesting one. Falls back to flagging
        # any deviation at all, scored by the raw (non-IQR-normalised)
        # distance from the median instead of a z-score.
        z = np.abs(positions - median)
        outlier_mask = z > 0
    else:
        z = np.abs(positions - median) / iqr
        outlier_mask = z > outlier_iqr_multiplier
    if not outlier_mask.any():
        return []

    order = np.argsort(positions[outlier_mask])
    outlier_positions = positions[outlier_mask][order]
    outlier_scores = z[outlier_mask][order]

    groups = [[0]]
    for i in range(1, outlier_positions.size):
        if outlier_positions[i] - outlier_positions[groups[-1][-1]] < merge_distance:
            groups[-1].append(i)
        else:
            groups.append([i])

    windows = []
    for group in groups:
        group_positions = outlier_positions[group]
        windows.append(
            {
                "xmin": float(group_positions.min() - margin),
                "xmax": float(group_positions.max() + margin),
                "center": float(group_positions.mean()),
                "score": float(outlier_scores[group].max()),
                "method": "outlier",
            }
        )
    windows.sort(key=lambda w: w["score"], reverse=True)
    return windows


def interesting_windows(
    spectrum: Spectrum,
    reference: Spectrum | None = None,
    threshold: float = 0.05,
    fwhm: float | None = None,
    margin: float | None = None,
    merge_distance: float | None = None,
    npoints: int = 4000,
    outlier_iqr_multiplier: float = 1.5,
) -> list[dict]:
    """Energy/frequency/shift windows of ``spectrum`` worth a closer look,
    with no prior knowledge of where the interesting physics is.

    Two independent detection methods, chosen automatically by whether
    ``reference`` is given:

    1. **With a reference** (typically the bulk/pristine spectrum of the
       same technique): resample both onto a common grid (broadening
       stick spectra with ``fwhm`` first), compute the normalised
       difference ``|I_defect - I_bulk| / max(I_bulk)``, and keep the
       connected regions where it exceeds ``threshold`` -- merged if
       separated by less than ``merge_distance``, then padded by
       ``margin`` on each side. ``score`` is each window's peak
       difference (so ``1.0`` means "the defect spectrum has zero
       intensity exactly where the bulk one peaks, or vice versa").
    2. **Without a reference** (a single spectrum, no bulk counterpart
       available): find this spectrum's own peaks (its own sticks, or
       ``scipy.signal.find_peaks`` on a continuous curve) and flag the
       ones sitting far from the *median* peak position, in units of the
       interquartile range of all peak positions (a robust, outlier-
       resistant "how far from the main mass" measure that doesn't
       assume a particular distribution the way a plain std-based
       z-score would). ``score`` is each window's largest such
       IQR-distance. Needs at least 5 peaks to define a "main mass" to
       be isolated from -- returns ``[]`` below that, or if every peak
       sits at (near) the same position (IQR = 0, no meaningful outlier
       scale).

    Parameters
    ----------
    spectrum, reference
        The spectrum to scan, and (optional) the one to compare it
        against. Same ``kind`` expected if both given (not enforced here
        -- comparing across kinds is nonsensical but not this function's
        job to police).
    threshold
        Reference-diff method only: minimum normalised difference to
        flag (default 0.05, i.e. 5% of the reference's own peak height).
    fwhm
        Broadening width for stick spectra (both methods). If ``None``
        (default), ``default_broadening_fwhm(spectrum)``.
    margin
        Padding added on each side of every window, so a plot of it shows
        some baseline either side rather than cropping tight to the
        flagged region. If ``None`` (default), ``2 * fwhm`` (stick) or
        twice the estimated local peak width (continuous).
    merge_distance
        Windows/outlier peaks closer than this are merged into one. If
        ``None`` (default), ``3 * fwhm``/estimated peak width -- "a few
        linewidths apart", so one broadened line doesn't get split into
        several adjacent windows by grid noise.
    npoints
        Grid resolution for the reference-diff method.
    outlier_iqr_multiplier
        No-reference method only: a peak is flagged if its distance from
        the median, in IQR units, exceeds this (default 1.5 -- the
        conventional Tukey outlier fence).

    Returns
    -------
    List of ``{"xmin", "xmax", "center", "score", "method"}`` dicts,
    sorted by ``score`` descending -- the user can take the top few
    directly, or filter/sort differently themselves.
    """
    linewidth = _effective_linewidth(spectrum, fwhm)
    if margin is None:
        margin = 2.0 * linewidth
    if merge_distance is None:
        merge_distance = 3.0 * linewidth

    if reference is not None:
        return _windows_from_reference_diff(
            spectrum, reference, threshold, linewidth, margin, merge_distance, npoints
        )
    return _windows_from_outliers(spectrum, margin, merge_distance, outlier_iqr_multiplier)
