"""One colour scheme by defect kind (intrinsic blues, extrinsic oranges,
unknown greys, bulk dashed) across the plotting functions."""

from __future__ import annotations

import colorsys
import itertools

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pytest

from doped_spectra import plotting
from doped_spectra._doped_style import BULK_COLOR, MUTED_COLOR
from doped_spectra._spectra_style import KIND_COLORS, kind_color, kind_colors
from doped_spectra.core import Spectrum
from doped_spectra.defects_file import DarkState
from doped_spectra.sample import sample_spectrum


# --- colour arithmetic, written out here rather than borrowed -------------

def _relative_luminance(color) -> float:
    """WCAG 2.1 relative luminance (sRGB linearisation, Rec. 709 weights)."""
    rgb = np.array(mcolors.to_rgb(color))
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return float(lin @ [0.2126, 0.7152, 0.0722])


def _contrast_with_white(color) -> float:
    """WCAG 2.1 contrast ratio (L1 + 0.05) / (L2 + 0.05), white L = 1."""
    return 1.05 / (_relative_luminance(color) + 0.05)


def _lab(color) -> np.ndarray:
    """CIE 1976 L*a*b* under D65, from sRGB."""
    rgb = np.array(mcolors.to_rgb(color))
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = m @ lin / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def _hsv(color):
    return colorsys.rgb_to_hsv(*mcolors.to_rgb(color))


def _is_blue(color) -> bool:
    h, s, _ = _hsv(color)
    return 190 <= 360 * h <= 240 and s > 0.3


def _is_orange(color) -> bool:
    h, s, _ = _hsv(color)
    return 10 <= 360 * h <= 40 and s > 0.5


def _is_neutral(color) -> bool:
    return _hsv(color)[1] < 0.05


def test_sanity_of_the_colour_arithmetic():
    # Black on white is 21:1; white on white 1:1; L* of mid grey #777 ~ 50.
    assert _contrast_with_white("#000000") == pytest.approx(21.0)
    assert _contrast_with_white("#FFFFFF") == pytest.approx(1.0)
    assert _lab("#777777")[0] == pytest.approx(50.0, abs=0.5)
    assert _is_blue("#0072B2") and _is_orange("#D55E00") and _is_neutral("#7F7F7F")


# --- the mapping -----------------------------------------------------------

@pytest.mark.parametrize("kind,family", [("intrinsic", _is_blue), ("extrinsic", _is_orange), (None, _is_neutral)])
def test_six_per_kind_in_family_distinct_and_readable_on_white(kind, family):
    colors = [kind_color(kind, i) for i in range(6)]
    assert all(family(c) for c in colors), colors
    assert len(set(colors)) == 6
    for a, b in itertools.combinations(colors, 2):
        assert np.linalg.norm(_lab(a) - _lab(b)) >= 10.0, (a, b)
    for c in colors:
        assert _contrast_with_white(c) >= 3.0, c


def test_kinds_never_share_a_colour_and_bulk_is_not_one_of_them():
    every = [c for seq in KIND_COLORS.values() for c in seq]
    assert len(set(map(str.lower, every))) == len(every)
    assert BULK_COLOR.lower() not in map(str.lower, every)
    assert MUTED_COLOR.lower() not in map(str.lower, every)


def test_index_counts_within_a_kind():
    assert kind_colors(["intrinsic", "extrinsic", "intrinsic", None, "extrinsic"]) == [
        kind_color("intrinsic", 0), kind_color("extrinsic", 0), kind_color("intrinsic", 1),
        kind_color(None, 0), kind_color("extrinsic", 1),
    ]
    assert kind_color("intrinsic", 6) == kind_color("intrinsic", 0)  # repeats past six
    with pytest.raises(ValueError):
        kind_color("native", 0)


# --- real plotting functions -----------------------------------------------

def _curve(n=200, centre=1.0, **md):
    x = np.linspace(0.0, 2.0, n)
    return Spectrum(positions=x, intensities=np.exp(-((x - centre) / 0.1) ** 2), kind="optical", units="eV",
                    is_stick=False, metadata=md)


def _lines(ax):
    return {line.get_label(): line for line in ax.get_lines() if not line.get_label().startswith("_")}


def test_plot_comparison_colours_by_kind_with_the_host():
    spectra = {"bulk": _curve(), "Te_Cd": _curve(centre=0.8), "Cu_Cd": _curve(centre=1.2), "v_Cd": _curve(centre=0.5)}
    ax = plotting.plot_comparison(spectra, bulk_label="bulk", host_elements=["Cd", "Te"])
    colors = {line.get_label(): mcolors.to_hex(line.get_color()) for line in ax.get_lines()}
    styles = {line.get_label(): line.get_linestyle() for line in ax.get_lines()}
    labels = list(colors)  # formatted names, in the order given
    bulk, te_cd, cu_cd, v_cd = labels
    assert styles[bulk] == "--" and colors[bulk].lower() == BULK_COLOR.lower()
    assert _is_blue(colors[te_cd]) and _is_blue(colors[v_cd]) and colors[te_cd] != colors[v_cd]
    assert _is_orange(colors[cu_cd])
    assert styles[te_cd] == styles[cu_cd] == "-"
    plt.close("all")


def test_plot_comparison_without_the_host_does_not_guess():
    # Te_Cd and Cu_Cd need the host to be told apart: grey. A vacancy is
    # intrinsic in any host: blue.
    spectra = {"Te_Cd": _curve(), "Cu_Cd": _curve(), "v_Cd": _curve()}
    ax = plotting.plot_comparison(spectra)
    te_cd, cu_cd, v_cd = (mcolors.to_hex(line.get_color()) for line in ax.get_lines())
    assert _is_neutral(te_cd) and _is_neutral(cu_cd) and te_cd != cu_cd
    assert _is_blue(v_cd)
    plt.close("all")


def test_plot_differential_absorption_colours_by_kind():
    spectra = {"Cu_Cd": _curve(quantity="defect_absorption"), "Te_Cd": _curve(quantity="defect_absorption")}
    ax = plotting.plot_differential_absorption(spectra, host_elements=["Cd", "Te"])
    data = [line for line in ax.get_lines() if len(line.get_xdata()) > 2]
    cu, te = (mcolors.to_hex(line.get_color()) for line in data)
    assert _is_orange(cu) and _is_blue(te)
    plt.close("all")


def _sample(kinds: dict):
    x = np.linspace(0.0, 2.0, 100)
    bulk = Spectrum(positions=x, intensities=np.ones_like(x), kind="optical", units="eV", is_stick=False,
                    metadata={"intensity_units": "cm^-1"})
    md = {"supercell_volume_A3": 1000.0, "perturbed_radius_ang": 3.0}
    excess = {name: {0: _curve(100, **md)} for name in kinds}
    states = {name: DarkState(name=name, concentration_cm3=1e16, dark=0, source="dark_charge", kind=kind)
              for name, kind in kinds.items()}
    return sample_spectrum(bulk, excess, states)


def test_plot_sample_spectrum_contributions_by_kind_grouped_and_bulk_dashed():
    # Given extrinsic first: the legend still lists intrinsic first.
    result = _sample({"Cu_Cd": "extrinsic", "X_odd": None, "v_Cd": "intrinsic", "Te_Cd": "intrinsic"})
    ax = plotting.plot_sample_spectrum(result)
    upper = _lines(ax)
    assert upper["bulk"].get_linestyle() == "--"
    assert mcolors.to_hex(upper["bulk"].get_color()).lower() == MUTED_COLOR.lower()
    sample_color = mcolors.to_hex(upper["sample"].get_color())
    assert not (_is_blue(sample_color) or _is_orange(sample_color))

    below = ax.figure.axes[1]
    drawn = [line for line in below.get_lines() if len(line.get_xdata()) > 2]
    colors = [mcolors.to_hex(line.get_color()) for line in drawn]
    # Order: v_Cd, Te_Cd (intrinsic, as given), Cu_Cd, X_odd.
    assert _is_blue(colors[0]) and _is_blue(colors[1]) and colors[0] != colors[1]
    assert _is_orange(colors[2])
    assert _is_neutral(colors[3])
    legend = [t.get_text() for t in below.get_legend().get_texts()]
    assert len(legend) == 4 and "Cu" in legend[2]
    plt.close("all")


def test_plot_sample_spectrum_infers_unrecorded_kinds_from_the_host():
    result = _sample({"Cu_Cd": None, "Te_Cd": None})
    ax = plotting.plot_sample_spectrum(result, host_elements=["Cd", "Te"])
    drawn = [line for line in ax.figure.axes[1].get_lines() if len(line.get_xdata()) > 2]
    te, cu = (mcolors.to_hex(line.get_color()) for line in drawn)
    assert _is_blue(te) and _is_orange(cu)
    plt.close("all")
