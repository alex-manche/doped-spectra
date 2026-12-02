"""spec sample's quadrupole routes (sample.quadrupole_excess): 57Fe
Moessbauer doublets and the NMR EFG site distribution of a doped sample.

The cells are synthetic: a 10 A cube of eight Fe and eight Na on two
interpenetrating simple-cubic lattices, with hand-set V_zz, eta and C_Q,
so every number checked follows from the formulas by hand. The parser is
replaced by those hand-built results; the route, build_excesses,
sample_from_file and scan are the package's own.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from doped_spectra import cli, nmr, sample
from doped_spectra.core import lorentzian
from doped_spectra.defects_file import read_defects_file
from doped_spectra.nmr import NMRResult, NMRSiteResult, mossbauer_quadrupole_splitting_mm_s

A = 10.0  # A, cubic cell
FE = [(x, y, z) for x in (0.0, 0.5) for y in (0.0, 0.5) for z in (0.0, 0.5)]
NA = [(x + 0.25, y + 0.25, z + 0.25) for x, y, z in FE]
DEFECT = FE[0]  # Ti on the Fe at the origin
DENSITY_FE = 8 / (A**3 * 1e-24)  # Fe atoms per cm^3

#: Hand value: V_zz = 10 V/A^2, eta = 0. Delta E_Q = e Q V_zz / 2 with Q =
#: 160 mb = 1.6e-29 m^2 and V_zz = 1e21 V/m^2 is 8e-9 eV; times c / E_gamma
#: (2.99792458e11 mm/s / 14412.9 eV) it is 0.166403 mm/s.
VZZ_HAND, SPLIT_HAND = 10.0, 0.166403


def _structure(fe_species):
    return Structure(Lattice.cubic(A), list(fe_species) + ["Na"] * 8, FE + NA)


def _result(structure, fe_vzz, na_cq, fe_eta=None, na_eta=None):
    """An LEFG result: each Fe its V_zz (V/A^2) and the 57Fe splitting
    from it, each Na its C_Q (MHz) and eta."""
    sites, fe, na = [], iter(fe_vzz), iter(na_cq)
    fe_eta, na_eta = iter(fe_eta or [0.0] * 8), iter(na_eta or [0.0] * 8)
    for i, site in enumerate(structure):
        if site.specie.symbol == "Fe":
            v, eta = next(fe), next(fe_eta)
            sites.append(NMRSiteResult(index=i, species="Fe", v_zz=v, eta_efg=eta,
                                       quadrupole_splitting_mm_s=mossbauer_quadrupole_splitting_mm_s(v, eta)))
        elif site.specie.symbol == "Na":
            cq, eta = next(na), next(na_eta)
            sites.append(NMRSiteResult(index=i, species="Na", v_zz=1.0, eta_efg=eta, quadrupole_moment_mb=104.0,
                                       c_q_mhz=cq))
        else:  # the Ti dopant: no 57Fe, and no Q in the table
            sites.append(NMRSiteResult(index=i, species=site.specie.symbol, v_zz=50.0, eta_efg=0.0))
    return NMRResult(calc_type="efg", sites=sites, structure=structure,
                     metadata={"defect_frac_coords": list(DEFECT)})


#: The bulk: six Fe at V_zz = 10, two (indices 6, 7) at 40; Na at C_Q 2 MHz.
BULK_VZZ = [VZZ_HAND] * 6 + [40.0] * 2
BULK_CQ = [2.0] * 8


def _bulk():
    return _result(_structure(["Fe"] * 8), BULK_VZZ, BULK_CQ)


def _ti_fe(fe_vzz=None, na_cq=None, na_eta=None):
    """Ti on Fe 0: seven Fe left (bulk atoms 1-7), each its own V_zz."""
    vzz = fe_vzz or BULK_VZZ[1:]
    return _result(_structure(["Ti"] + ["Fe"] * 7), vzz, na_cq or BULK_CQ, na_eta=na_eta)


def _excess(defect, quantity="mossbauer", species="Fe", grid=None, linewidth=0.002, radius=12.0):
    bulk = _bulk()
    return sample.quadrupole_excess_from_results(
        defect, bulk, structure=defect.structure, bulk_structure=bulk.structure, defect_frac_coords=DEFECT,
        quantity=quantity, species=species, linewidth=linewidth, radius=radius, grid=grid)


GRID = np.linspace(-1.0, 1.0, 200001)


def _area(x, y, centre, half=0.04):
    inside = (x >= centre - half) & (x <= centre + half)
    return float(np.trapezoid(y[inside], x[inside]))


def _held(fwhm, half=0.04):
    """A Lorentzian of FWHM 2 gamma holds (2/pi) atan(h/gamma) of its area within +-h."""
    return 2 / np.pi * np.arctan(half / (fwhm / 2))


# ---------------------------------------------------------------------------
# The doublet
# ---------------------------------------------------------------------------


def test_doublet_lines_sit_at_plus_minus_half_the_splitting_from_a_known_vzz():
    """V_zz = 10 V/A^2, eta = 0 gives Delta E_Q = 0.166403 mm/s by hand
    (module docstring): every bulk Fe's doublet has its two lines at
    -/+0.0832 mm/s, and none at zero (the isomer shift is zero, not a
    line). With eta = 1 the splitting is sqrt(1 + 1/3) times larger."""
    assert mossbauer_quadrupole_splitting_mm_s(VZZ_HAND, 0.0) == pytest.approx(SPLIT_HAND, rel=1e-5)
    uniform = _result(_structure(["Fe"] * 8), [VZZ_HAND] * 8, BULK_CQ)
    _, bulk = sample.quadrupole_excess_from_results(
        _ti_fe([VZZ_HAND] * 7), uniform, structure=_ti_fe().structure, bulk_structure=uniform.structure,
        defect_frac_coords=DEFECT, quantity="mossbauer", species="Fe", linewidth=0.002, radius=12.0, grid=GRID)
    x, y = bulk.positions, bulk.intensities
    peaks = sorted(x[1:-1][(y[1:-1] > y[:-2]) & (y[1:-1] > y[2:])])
    assert peaks == pytest.approx([-SPLIT_HAND / 2, SPLIT_HAND / 2], abs=2e-5)
    assert y[np.argmin(np.abs(x))] < 1e-3 * y.max()
    assert bulk.units == "mm/s" and bulk.kind == "mossbauer"
    assert bulk.metadata["isomer_shift_mm_s"] == 0.0 and "isomer shift" in bulk.metadata["notes"]
    assert mossbauer_quadrupole_splitting_mm_s(VZZ_HAND, 1.0) == pytest.approx(SPLIT_HAND * np.sqrt(4 / 3), 1e-5)


# ---------------------------------------------------------------------------
# Area weights
# ---------------------------------------------------------------------------


def test_each_sites_area_is_its_share_of_the_57fe_atoms():
    """The bulk, six Fe at V_zz 10 and two at 40: area 6/8 in the inner
    doublet and 2/8 in the outer, half on each line. Ti on the Fe at the
    origin (an inner-site atom) takes one inner atom's doublet away, per
    defect: -1/2 atom on each inner line, nothing on the outer; and with
    one outer neighbour moved to V_zz 20, half an atom leaves each outer
    line and arrives at +-(2 x 0.0832)/2."""
    fwhm = 0.0002
    _, bulk = _excess(_ti_fe(), grid=GRID, linewidth=fwhm)
    x, y = bulk.positions, bulk.intensities
    inner, outer = SPLIT_HAND / 2, 4 * SPLIT_HAND / 2
    for sign in (-1, 1):
        assert _area(x, y, sign * inner) == pytest.approx(6 / 8 / 2 * _held(fwhm), rel=1e-3)
        assert _area(x, y, sign * outer) == pytest.approx(2 / 8 / 2 * _held(fwhm), rel=1e-3)
    assert np.trapezoid(y, x) == pytest.approx(1.0, abs=2e-3)

    excess, _ = _excess(_ti_fe(), grid=GRID, linewidth=fwhm)
    dy = excess.intensities * DENSITY_FE  # atoms per defect
    for sign in (-1, 1):
        assert _area(x, dy, sign * inner) == pytest.approx(-0.5 * _held(fwhm), rel=1e-3)
        assert abs(_area(x, dy, sign * outer)) < 1e-4  # tails of the inner lines only
    assert excess.metadata["removed_per_defect"] == 1 and excess.metadata["pairing"]["removed"] == [0]

    moved = _excess(_ti_fe(BULK_VZZ[1:6] + [20.0, 40.0]), grid=GRID, linewidth=fwhm)[0].intensities * DENSITY_FE
    s1 = mossbauer_quadrupole_splitting_mm_s(VZZ_HAND, 0.0)  # linear in V_zz
    expected = (_quadrupole(x, 2 * s1, fwhm) - _quadrupole(x, 4 * s1, fwhm)
                - _quadrupole(x, s1, fwhm))
    assert np.abs(moved - expected).max() < 1e-9 * np.abs(expected).max()


def _quadrupole(x, splitting, fwhm):
    return 0.5 * (lorentzian(x, -splitting / 2, fwhm) + lorentzian(x, splitting / 2, fwhm))


def test_efg_route_is_a_site_weighted_distribution_of_cq_and_eta():
    """Na: every bulk atom at |C_Q| = 2 MHz. In the Ti cell one Na at
    -3 MHz (sign dropped: a powder sees |C_Q|) with eta 0.4: one atom's
    line leaves 2 MHz and arrives at 3; in eta, at 0.4 from 0."""
    grid = np.linspace(-6.0, 6.0, 120001)
    cq = [-3.0] + [2.0] * 7
    excess, bulk = _excess(_ti_fe(na_cq=cq), quantity="c_q", species="Na", grid=grid, linewidth=0.01)
    density_na = 8 / (A**3 * 1e-24)
    expected = lorentzian(grid, 3.0, 0.01) - lorentzian(grid, 2.0, 0.01)
    assert np.abs(excess.intensities * density_na - expected).max() < 1e-9 * expected.max()
    assert bulk.units == "MHz" and bulk.kind == "efg"
    eta_grid = np.linspace(-1.0, 2.0, 30001)
    excess, bulk = _excess(_ti_fe(na_eta=[0.4] + [0.0] * 7), quantity="eta", species="Na", grid=eta_grid,
                           linewidth=0.01)
    expected = lorentzian(eta_grid, 0.4, 0.01) - lorentzian(eta_grid, 0.0, 0.01)
    assert np.abs(excess.intensities * density_na - expected).max() < 1e-9 * expected.max()
    assert bulk.units == "1"


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_species_without_the_quadrupole_moment_or_isotope_are_refused():
    """EFG of Fe (no quadrupolar NMR isotope; 160 mb is the Moessbauer
    state's) and of P (I = 1/2) are refused, as is a Na atom with no C_Q
    (no moment known), Moessbauer of anything but 57Fe, and Moessbauer
    from a run whose Fe atoms carry no splitting."""
    with pytest.raises(ValueError, match="use --technique mossbauer"):
        _excess(_ti_fe(), quantity="c_q", species="Fe")
    with pytest.raises(ValueError, match="no quadrupolar isotope"):
        sample.check_quadrupole_species("c_q", "P")
    with pytest.raises(ValueError, match="57Fe only"):
        _excess(_ti_fe(), quantity="mossbauer", species="Na")
    no_moment = _ti_fe()
    no_moment.sites[9].c_q_mhz = None
    with pytest.raises(ValueError, match="no quadrupole moment is known"):
        _excess(no_moment, quantity="c_q", species="Na")
    no_splitting = _ti_fe()
    no_splitting.sites[3].quadrupole_splitting_mm_s = None
    with pytest.raises(ValueError, match="no splitting_mm_s"):
        _excess(no_splitting)


# ---------------------------------------------------------------------------
# Through the defects file: scale 1 is the unscaled sum
# ---------------------------------------------------------------------------


@pytest.fixture
def lefg_runs(monkeypatch, tmp_path):
    """Directories ti0 (Ti_Fe, neutral) and bulk, read by the real
    route through a parser that returns the hand-built results."""
    results = {"bulk": _bulk(), "ti0": _ti_fe(BULK_VZZ[1:6] + [20.0, 40.0])}
    monkeypatch.setattr(nmr, "parse_nmr_calculation", lambda root, structure=None, **_: results[Path(root).name])
    for name in results:
        (tmp_path / name).mkdir()
    path = tmp_path / "defects.yaml"
    path.write_text(json.dumps({"defects": {"Ti_Fe": {"concentration": 1e18, "dark_charge": 0,
                                                      "dirs": {0: "ti0"}}}}))
    return read_defects_file(path, defect_keys=sample.SAMPLE_DEFECT_KEYS, top_level_keys=sample.SAMPLE_TOP_LEVEL_KEYS)


def test_scale_one_is_the_unscaled_sum_and_the_sum_is_the_bulk_plus_n_ds(lefg_runs):
    """sample = bulk + N dS through the mossbauer route, and the scan
    point at concentration_scale 1 is that sample, every number."""
    file = lefg_runs
    options = {"linewidth": 0.01, "radius": 12.0}
    plain = sample.sample_from_file("mossbauer", file.base / "bulk", file, options=options)
    ((value, scaled),) = sample.scan("mossbauer", file.base / "bulk", file, "concentration_scale", [1.0],
                                     options=options)
    assert value == 1.0
    np.testing.assert_array_equal(scaled.sample.intensities, plain.sample.intensities)
    np.testing.assert_array_equal(scaled.bulk.intensities, plain.bulk.intensities)
    excess = plain.excess["Ti_Fe, q = 0"] if "Ti_Fe, q = 0" in plain.excess else next(iter(plain.excess.values()))
    np.testing.assert_allclose(plain.sample.intensities, plain.bulk.intensities + 1e18 * excess.intensities,
                               rtol=0, atol=1e-12 * plain.bulk.intensities.max())
    # 1e18 cm^-3 of Ti_Fe against 8e21 Fe cm^-3: 1/8000 of the Fe gone, the rest moved.
    x = plain.sample.positions
    assert np.trapezoid(plain.defect_signal, x) == pytest.approx(-1e18 / DENSITY_FE, rel=2e-2)
    assert plain.sample.units == "mm/s"


# ---------------------------------------------------------------------------
# The CLI
# ---------------------------------------------------------------------------


def _options(*argv):
    parser = cli.build_parser()
    args = parser.parse_args(["sample", "--bulk", "b", "--defects", "d", *argv])
    return cli._sample_options(args)


def test_cli_offers_both_routes_with_their_flags():
    """--technique mossbauer needs --linewidth and takes no --species (it
    is 57Fe); --technique efg needs --species, and --efg-quantity eta
    reaches the builder (c_q when not given)."""
    assert _options("--technique", "mossbauer", "--linewidth", "0.2") == {"linewidth": 0.2, "radius": 6.0}
    with pytest.raises(cli.CLIError, match="--species do not apply to --technique mossbauer"):
        _options("--technique", "mossbauer", "--linewidth", "0.2", "--species", "Fe")
    with pytest.raises(cli.CLIError, match="--technique mossbauer needs --linewidth"):
        _options("--technique", "mossbauer")
    assert _options("--technique", "efg", "--linewidth", "0.1", "--species", "Na")["quantity"] == "c_q"
    assert _options("--technique", "efg", "--linewidth", "0.1", "--species", "Na",
                    "--efg-quantity", "eta")["quantity"] == "eta"
    with pytest.raises(cli.CLIError, match="--efg-quantity do not apply to --technique nmr"):
        _options("--technique", "nmr", "--linewidth", "1", "--species", "Na", "--efg-quantity", "eta")
