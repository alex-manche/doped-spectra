"""Every site-line route of ``spec sample`` draws its lines on the sum's
grid (``sample.Route.common_grid``): NMR, paramagnetic NMR (single S and
spin-flip groups), 57Fe Moessbauer and the EFG |C_Q|.

Each builder draws on its own grid by default, its lines' reach plus 20
linewidths (``sample._stick_grid``). With two defects of different reach
the sum's grid is wider than the first builder's. Before the fix,
``build_excesses`` interpolated that builder's bulk, and every excess,
onto the wider grid, with zeros outside its range. The tails of each
Lorentzian were then cut, and the bulk line was not the sum of its
lines: on NFPP 6.4e-4 of the maximum for 57Fe, 1.9e-3 for 23Na |C_Q|.

Here every line is a Lorentzian of area one, (gamma/pi) / ((x - x0)^2 +
gamma^2) with gamma = FWHM/2, written out again below rather than taken
from ``core.lorentzian``. On [a, b] it holds (1/pi)[atan((b - x0)/gamma)
- atan((a - x0)/gamma)] of its area. The written bulk and each excess
must equal those sums on the sum's grid, ends included, and their areas
the truncated analytic ones.

The cells are stand-ins for parsed runs. The parser is replaced by
hand-built results, while the routes, ``build_excesses`` and
``sample_from_file`` are the package's own.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

import test_paramagnetic_spin_flip as flip
import test_sample_paramagnetic_nmr as para
from doped_spectra import nmr, sample
from doped_spectra.defects_file import read_defects_file
from doped_spectra.nmr import NMRResult, NMRSiteResult

# ---------------------------------------------------------------------------
# Analytic lines
# ---------------------------------------------------------------------------


def _lines(x, lines, fwhm):
    """sum_k w_k L(x; x_k), L of area one and FWHM ``fwhm``."""
    gamma = fwhm / 2.0
    return sum(w * (gamma / np.pi) / ((x - x0) ** 2 + gamma**2) for w, x0 in lines)


def _held(lines, fwhm, a, b):
    """The area of ``_lines`` on [a, b], analytically."""
    gamma = fwhm / 2.0
    return sum(w * (np.arctan((b - x0) / gamma) - np.arctan((a - x0) / gamma)) / np.pi for w, x0 in lines)


def _doublet(weight, splitting):
    """A 57Fe powder doublet: half the weight at -|dE_Q|/2 and at +|dE_Q|/2
    (sample._quadrupole_doublet)."""
    return [(weight / 2, -splitting / 2), (weight / 2, splitting / 2)]


def _check_on_one_grid(bulk, excesses, expected, fwhm, density, reach):
    """``bulk`` and every excess (``{key: Spectrum}``, per defect, in cm^3)
    on one grid reaching ``reach`` + 20 linewidths each side, equal to
    the analytic ``expected`` (``{"bulk": lines, key: lines}``, excess
    lines per atom of the species) to 1e-12, ends included; and each
    area, and its ratio to the bulk's, the truncated analytic one."""
    grid = bulk.positions
    lo, hi = -reach - 20 * fwhm, reach + 20 * fwhm
    assert (grid[0], grid[-1]) == pytest.approx((lo, hi), rel=1e-12)
    line = _lines(grid, expected["bulk"], fwhm)
    assert np.abs(bulk.intensities - line).max() < 1e-12 * line.max()
    # At the ends too, where a zero-padded bulk was zero.
    assert bulk.intensities[[0, -1]] == pytest.approx(line[[0, -1]], rel=1e-12)
    bulk_area = np.trapezoid(bulk.intensities, grid)
    held_bulk = _held(expected["bulk"], fwhm, lo, hi)
    # The trapezoid rule on a tenth-linewidth step: its error is of order
    # h^2/12 times the tails' slope at the ends, below 1e-8 here.
    assert bulk_area == pytest.approx(held_bulk, abs=1e-7)
    assert sorted(map(str, excesses)) == sorted(str(k) for k in expected if k != "bulk")
    for key, spectrum in excesses.items():
        np.testing.assert_array_equal(spectrum.positions, grid)
        moved = spectrum.intensities * density  # atoms of the species, per defect
        want = _lines(grid, expected[key], fwhm)
        scale = np.abs(want).max()
        assert np.abs(moved - want).max() < 1e-12 * scale, key
        assert np.abs(moved[[0, -1]] - want[[0, -1]]).max() < 1e-12 * scale, key
        held = _held(expected[key], fwhm, lo, hi)
        assert np.trapezoid(moved, grid) == pytest.approx(held, abs=1e-7), key
        assert np.trapezoid(moved, grid) / bulk_area == pytest.approx(held / held_bulk, abs=1e-7), key


def _excesses(excess):
    return {(name, q): spectrum for name, charges in excess.items() for q, spectrum in charges.items()}


def _defects_file(tmp_path, defects):
    path = tmp_path / "defects.yaml"
    path.write_text(json.dumps({"defects": defects}))
    return read_defects_file(path, defect_keys=sample.SAMPLE_DEFECT_KEYS, top_level_keys=sample.SAMPLE_TOP_LEVEL_KEYS)


# ---------------------------------------------------------------------------
# The Fe/Na cube: NMR (Na shieldings), Moessbauer (Fe), EFG (Na |C_Q|)
# ---------------------------------------------------------------------------

CUBE = 10.0  # A
FE = [(x, y, z) for x in (0.0, 0.5) for y in (0.0, 0.5) for z in (0.0, 0.5)]
NA = [(x + 0.25, y + 0.25, z + 0.25) for x, y, z in FE]
DENSITY = 8 / (CUBE**3 * 1e-24)  # Fe, and Na, per cm^3


def _cube(fe_species):
    return Structure(Lattice.cubic(CUBE), list(fe_species) + ["Na"] * 8, FE + NA)


def _cube_result(structure, *, fe=None, na=None, kind):
    """A parsed run of the cube: ``fe`` the Fe atoms' 57Fe splittings
    (mm/s, in Fe order), ``na`` the Na atoms' values: |C_Q| (MHz) for
    ``kind="efg"``, sigma_iso (ppm) for ``kind="shielding"``."""
    sites, fe, na = [], iter(fe or []), iter(na or [])
    for i, site in enumerate(structure):
        symbol = site.specie.symbol
        if symbol == "Fe" and kind == "efg":
            sites.append(NMRSiteResult(index=i, species="Fe", v_zz=1.0, eta_efg=0.0,
                                       quadrupole_splitting_mm_s=next(fe)))
        elif symbol == "Na" and kind == "efg":
            sites.append(NMRSiteResult(index=i, species="Na", v_zz=1.0, eta_efg=0.0, quadrupole_moment_mb=104.0,
                                       c_q_mhz=next(na)))
        elif symbol == "Na":
            sites.append(NMRSiteResult(index=i, species="Na", sigma_iso_ppm=next(na)))
        else:  # Fe of a shielding run, or the Ti dopant: no value of the species summed
            sites.append(NMRSiteResult(index=i, species=symbol))
    return NMRResult(calc_type=kind, sites=sites, structure=structure)


@pytest.fixture
def parsed(monkeypatch, tmp_path):
    """``{directory name: NMRResult}``, read through the routes' parser.
    A fresh copy each call: the NMR route parses the bulk twice and
    refuses a result referenced to itself."""
    table = {}

    def parse(root, structure=None, **_):
        return copy.deepcopy(table[Path(root).name])

    monkeypatch.setattr(nmr, "parse_nmr_calculation", parse)
    return table, tmp_path


def _register(table, tmp_path, results):
    table.update(results)
    for name in results:
        (tmp_path / name).mkdir(exist_ok=True)


def _two_defects(tmp_path, technique, narrow_first):
    """Two Ti_Fe-like defects at the origin: "narrow" moves lines within
    the bulk's reach, "wide" past it."""
    defects = {name: {"concentration": 1e18, "dark_charge": 0, "dirs": {technique: {0: name}},
                      "defect_frac_coords": [0.0, 0.0, 0.0]} for name in ("narrow", "wide")}
    return _defects_file(tmp_path, defects if narrow_first else dict(reversed(list(defects.items()))))


@pytest.mark.parametrize("narrow_first", [True, False])
def test_the_mossbauer_sum_draws_every_doublet_on_the_sums_grid(parsed, narrow_first):
    """Bulk: eight Fe at |dE_Q| = 1.0 mm/s. Ti on Fe 0 takes one doublet
    away in both defects, and moves Fe 1 to 0.8 mm/s ("narrow": its own
    grid reaches 1.0 + 20 x 0.1 = 3.0 mm/s) or to 2.0 ("wide": 4.0). On
    the sum's grid, +-4.0 mm/s, the bulk is the doublet D(1.0), and each
    excess D(new) - 2 D(1.0) per Fe atom: area -1, one Fe gone."""
    table, tmp_path = parsed
    fwhm = 0.1
    ti = _cube(["Ti"] + ["Fe"] * 7)
    _register(table, tmp_path, {
        "bulk": _cube_result(_cube(["Fe"] * 8), fe=[1.0] * 8, na=[2.0] * 8, kind="efg"),
        "narrow": _cube_result(ti, fe=[0.8] + [1.0] * 6, na=[2.0] * 8, kind="efg"),
        "wide": _cube_result(ti, fe=[2.0] + [1.0] * 6, na=[2.0] * 8, kind="efg"),
    })
    file = _two_defects(tmp_path, "mossbauer", narrow_first)
    bulk, excess = sample.build_excesses("mossbauer", tmp_path / "bulk", file,
                                         options={"linewidth": fwhm, "radius": 12.0})
    expected = {"bulk": _doublet(1.0, 1.0),
                ("narrow", 0): _doublet(1.0, 0.8) + _doublet(-2.0, 1.0),
                ("wide", 0): _doublet(1.0, 2.0) + _doublet(-2.0, 1.0)}
    _check_on_one_grid(bulk, _excesses(excess), expected, fwhm, DENSITY, reach=2.0)
    assert bulk.kind == "mossbauer" and bulk.units == "mm/s"

    # Through the sum: N = 1e18 cm^-3 of each takes 2N/n_Fe of the area.
    result = sample.sample_from_file("mossbauer", tmp_path / "bulk", file,
                                     options={"linewidth": fwhm, "radius": 12.0})
    x = result.sample.positions
    np.testing.assert_array_equal(x, bulk.positions)
    ratio = np.trapezoid(result.sample.intensities, x) / np.trapezoid(result.bulk.intensities, x)
    held = lambda lines: _held(lines, fwhm, x[0], x[-1])  # noqa: E731
    assert ratio == pytest.approx(1 + 1e18 / DENSITY * (held(expected[("narrow", 0)]) + held(expected[("wide", 0)]))
                                  / held(expected["bulk"]), abs=1e-10)


@pytest.mark.parametrize("narrow_first", [True, False])
def test_the_efg_sum_draws_every_line_on_the_sums_grid(parsed, narrow_first):
    """23Na |C_Q|: every bulk Na at 3.0 MHz, FWHM 0.1 MHz. "narrow" moves
    Na 8 to 2.5 MHz (its grid +-5.0), "wide" to 3.5 MHz (+-5.5). Each
    excess is one Na line moved, area zero on the whole line, and on the
    grid the truncated arctan difference."""
    table, tmp_path = parsed
    fwhm = 0.1
    ti = _cube(["Ti"] + ["Fe"] * 7)
    _register(table, tmp_path, {
        "bulk": _cube_result(_cube(["Fe"] * 8), fe=[1.0] * 8, na=[3.0] * 8, kind="efg"),
        "narrow": _cube_result(ti, fe=[1.0] * 7, na=[2.5] + [3.0] * 7, kind="efg"),
        "wide": _cube_result(ti, fe=[1.0] * 7, na=[3.5] + [3.0] * 7, kind="efg"),
    })
    file = _two_defects(tmp_path, "efg", narrow_first)
    bulk, excess = sample.build_excesses("efg", tmp_path / "bulk", file,
                                         options={"linewidth": fwhm, "species": "Na", "radius": 12.0,
                                                  "quantity": "c_q"})
    expected = {"bulk": [(1.0, 3.0)],
                ("narrow", 0): [(1.0, 2.5), (-1.0, 3.0)],
                ("wide", 0): [(1.0, 3.5), (-1.0, 3.0)]}
    _check_on_one_grid(bulk, _excesses(excess), expected, fwhm, DENSITY, reach=3.5)
    assert bulk.kind == "efg" and bulk.units == "MHz"


def test_one_lorentzian_is_not_cut_where_the_first_builders_grid_ends(parsed):
    """The minimal case: the bulk is one Lorentzian at 3.0 MHz, FWHM 0.1.
    The first defect moves nothing, so its builder's grid is +-5.0; the
    second reaches 3.5 MHz, and the sum's grid +-5.5. Past +-5.0 the bulk
    is the Lorentzian's tail, 4.0e-3 at 5.0 against 6.37 at its peak; it
    was zero there before the fix, 6.2e-4 of the maximum away."""
    table, tmp_path = parsed
    ti = _cube(["Ti"] + ["Fe"] * 7)
    _register(table, tmp_path, {
        "bulk": _cube_result(_cube(["Fe"] * 8), fe=[1.0] * 8, na=[3.0] * 8, kind="efg"),
        "narrow": _cube_result(ti, fe=[1.0] * 7, na=[3.0] * 8, kind="efg"),
        "wide": _cube_result(ti, fe=[1.0] * 7, na=[3.5] + [3.0] * 7, kind="efg"),
    })
    file = _two_defects(tmp_path, "efg", narrow_first=True)
    bulk, excess = sample.build_excesses("efg", tmp_path / "bulk", file,
                                         options={"linewidth": 0.1, "species": "Na", "radius": 12.0,
                                                  "quantity": "c_q"})
    x = bulk.positions
    assert (x[0], x[-1]) == pytest.approx((-5.5, 5.5), rel=1e-12)
    line = _lines(x, [(1.0, 3.0)], 0.1)
    padded = np.abs(x) > 5.0 + 1e-9
    assert padded.sum() > 100
    assert np.abs(bulk.intensities - line)[padded].max() < 1e-12 * line.max()
    assert np.abs(bulk.intensities - line).max() < 1e-12 * line.max()
    assert not excess["narrow"][0].intensities.any()  # it moves nothing: zero everywhere, exactly


@pytest.mark.parametrize("narrow_first", [True, False])
def test_the_nmr_sum_draws_every_line_on_the_sums_grid(parsed, narrow_first):
    """23Na shieldings: four bulk Na at sigma 103 ppm and four at 97, so
    shifts -3 and +3 ppm against their mean, 100. "narrow" moves a -3 ppm
    Na to -2 (sigma 102; its grid +-5.0 ppm), "wide" a +3 ppm Na to +3.5
    (sigma 96.5; +-5.5 ppm). The bulk is half a line at each shift, each
    excess one line moved from its own site's shift."""
    table, tmp_path = parsed
    fwhm = 0.1
    low = [i for i, p in enumerate(FE) if p.count(0.5) % 2 == 0]  # the sigma 103 Na
    sigma = [103.0 if i in low else 97.0 for i in range(8)]
    high = next(i for i in range(8) if i not in low)
    narrow, wide = list(sigma), list(sigma)
    narrow[low[0]], wide[high] = 102.0, 96.5
    ti = _cube(["Ti"] + ["Fe"] * 7)
    _register(table, tmp_path, {
        "bulk": _cube_result(_cube(["Fe"] * 8), na=sigma, kind="shielding"),
        "narrow": _cube_result(ti, na=narrow, kind="shielding"),
        "wide": _cube_result(ti, na=wide, kind="shielding"),
    })
    file = _two_defects(tmp_path, "nmr", narrow_first)
    bulk, excess = sample.build_excesses("nmr", tmp_path / "bulk", file,
                                         options={"linewidth": fwhm, "species": "Na", "radius": 12.0})
    expected = {"bulk": [(0.5, -3.0), (0.5, 3.0)],
                ("narrow", 0): [(1.0, -2.0), (-1.0, -3.0)],
                ("wide", 0): [(1.0, 3.5), (-1.0, 3.0)]}
    _check_on_one_grid(bulk, _excesses(excess), expected, fwhm, DENSITY, reach=3.5)
    assert bulk.kind == "nmr" and bulk.units == "ppm"


# ---------------------------------------------------------------------------
# Paramagnetic NMR: one S per cell, and spin-flip groups
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("narrow_first", [True, False])
def test_the_paramagnetic_sum_draws_every_line_on_the_sums_grid(monkeypatch, tmp_path, narrow_first):
    """The 7Li cube of test_sample_paramagnetic_nmr: four Li at A_tot =
    1.0 MHz (delta_1 = 542 ppm at 300 K, S = 2) and four at -0.5
    (delta_2 = -271 ppm). "narrow", the Li vacancy at the origin, takes a
    delta_1 line away (its grid +-(542 + 20) ppm); "wide" moves a
    delta_2 Li to A_tot = 1.3 MHz (704 ppm), past it."""
    corners, couplings = para._li_positions()
    lattice = Lattice.cubic(para.A)
    moved = list(couplings)
    second = couplings.index(para.A2)
    moved[second] = 1.3
    table = {"bulk": para._hyperfine(Structure(lattice, ["Li"] * 8, corners), couplings),
             "narrow": para._hyperfine(Structure(lattice, ["Li"] * 7, corners[1:]), couplings[1:]),
             "wide": para._hyperfine(Structure(lattice, ["Li"] * 8, corners), moved)}
    monkeypatch.setattr(sample, "_read_nmr_cell", lambda directory: table[Path(directory).name])
    for name in table:
        (tmp_path / name).mkdir()
    defects = {name: {"concentration": 1e18, "dark_charge": 0, "dirs": {"paramagnetic_nmr": {0: name}},
                      "defect_frac_coords": para.FRAC} for name in ("narrow", "wide")}
    file = _defects_file(tmp_path, defects if narrow_first else dict(reversed(list(defects.items()))))
    fwhm = 1.0
    bulk, excess = sample.build_excesses("paramagnetic_nmr", tmp_path / "bulk", file,
                                         options={**para.CONVERSION, "temperature_k": 300.0})
    # The shifts the route computed, the very floats it drew at, against the Curie law by hand.
    contact = excess["wide"][0].metadata["contact_ppm"]
    d1, d2 = contact["bulk"][0], contact["bulk"][second]
    d3 = contact["defect"][second]
    for value, a in ((d1, para.A1), (d2, para.A2), (d3, 1.3)):
        assert value == pytest.approx(para._hand_shift(a, 300.0), rel=1e-12)
    expected = {"bulk": [(0.5, d1), (0.5, d2)],
                ("narrow", 0): [(-1.0, d1)],
                ("wide", 0): [(1.0, d3), (-1.0, d2)]}
    density = 8 / (para.A**3 * 1e-24)
    _check_on_one_grid(bulk, _excesses(excess), expected, fwhm, density, reach=d3)


def test_the_spin_flip_group_path_draws_on_the_sums_grid_too(monkeypatch, tmp_path):
    """The Ti_Fe cell of test_paramagnetic_spin_flip, its Ti antiparallel
    to the Fe and its shifts from the flip pair (group_spins, flip_dirs),
    reaches only the bulk's 352 ppm. A second, single-S cell of the bulk
    with Li 3 more strongly coupled (A_tot sum 1.0 MHz: 542 ppm) widens
    the sum's grid. The group path's excess is drawn on it like any
    other: its two Li moved from their own bulk sites' shifts."""
    bulk_structure = flip._structure(["Fe", "Fe", "Fe", "Li", "Li"])
    bulk_couplings = {3: [0.3, 0.1, 0.25], 4: [-0.05, 0.2, 0.1]}
    wide_couplings = {3: [0.3, 0.1, 0.6], 4: bulk_couplings[4]}
    table = {"bulk": flip._cell((2.0, 2.0, 2.0), couplings=bulk_couplings, structure=bulk_structure,
                                magnetic_order="FM"),
             "ti": flip._cell(flip.REFERENCE), "ti_flip": flip._cell(flip.TI_FLIP),
             "wide": flip._cell((2.0, 2.0, 2.0), couplings=wide_couplings, structure=bulk_structure,
                                magnetic_order="FM")}
    monkeypatch.setattr(sample, "_read_nmr_cell", lambda directory: table[Path(directory).name])
    for name in table:
        (tmp_path / name).mkdir()
    file = _defects_file(tmp_path, {
        "Ti_Fe": {"concentration": 1e18, "dark_charge": 0, "defect_frac_coords": flip.COORDS[2],
                  "dirs": {"paramagnetic_nmr": {0: "ti"}}, "group_spins": {0: {"Fe": 2, "Ti": 0.5}},
                  "flip_dirs": {0: {"Ti": "ti_flip"}}},
        "wide": {"concentration": 1e18, "dark_charge": 0, "defect_frac_coords": flip.COORDS[2],
                 "dirs": {"paramagnetic_nmr": {0: "wide"}}}})
    fwhm = 1.0
    bulk, excess = sample.build_excesses("paramagnetic_nmr", tmp_path / "bulk", file, options=dict(flip.OPTIONS))
    ti, wide = excess["Ti_Fe"][0].metadata["contact_ppm"], excess["wide"][0].metadata["contact_ppm"]
    assert excess["Ti_Fe"][0].metadata["paramagnetic"]["defect"]["group_spins"] == {"Fe": 2.0, "Ti": 0.5}
    b3, b4 = ti["bulk"][3], ti["bulk"][4]
    t3, t4, w3 = ti["defect"][3], ti["defect"][4], wide["defect"][3]
    assert (t3, t4) == pytest.approx((flip._hand(3), flip._hand(4)), rel=1e-12)
    assert w3 == pytest.approx(1.0 / flip.GAMMA_LI7 * flip._curie(2.0) * 1e6, rel=1e-12)
    assert max(abs(b3), abs(b4), abs(t3), abs(t4)) < w3  # the group path's own grid is the narrower
    expected = {"bulk": [(0.5, b3), (0.5, b4)],
                ("Ti_Fe", 0): [(1.0, t3), (-1.0, b3), (1.0, t4), (-1.0, b4)],
                ("wide", 0): [(1.0, w3), (-1.0, b3)]}
    density = 2 / (bulk_structure.volume * 1e-24)
    _check_on_one_grid(bulk, _excesses(excess), expected, fwhm, density, reach=w3)
