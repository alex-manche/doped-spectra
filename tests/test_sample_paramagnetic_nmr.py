"""spec sample --technique paramagnetic_nmr: each nucleus at its
Fermi-contact (Curie law) plus orbital shift, the defect's atoms replacing
their own host sites' lines, summed at concentration.

The cells are stand-ins for parsed LHYPERFINE runs (``sample._read_nmr_cell``
is replaced): a cubic host of eight Li on two sites, four at each coupling,
and a Li vacancy cell. What is tested is the conversion and its weights,
against hand values: B_hf = A_ion / (gamma/2pi), A_ion = A_VASP <S_z> / S
(paramagnetic.py), delta = B_hf g_e mu_B S(S+1) / (3 k_B T).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure
from scipy.constants import Boltzmann, physical_constants

from doped_spectra import cli, sample
from doped_spectra.core import lorentzian
from doped_spectra.defects_file import read_defects_file
from doped_spectra.nmr import NMRResult, NMRSiteResult

MU_B = physical_constants["Bohr magneton"][0]
GAMMA_LI7 = 16.548  # MHz/T, 7Li gamma/2pi (IUPAC 2001, Harris et al., Pure Appl. Chem. 73, 1795)
A = 8.0  # A, the cubic cell
#: The bulk's two Li sites: (0,0,0)-type at A1, the body-centred-type at A2.
A1, A2 = 1.0, -0.5  # MHz, VASP's A_tot
S, G_E = 2.0, 2.0023
FRAC = [0.0, 0.0, 0.0]  # the vacancy

CONVERSION = dict(species="Li", linewidth=1.0, radius=20.0, spin=S, g_electron=G_E,
                  include_core_polarisation="no", orbital_shift_ppm=0.0, orbital_shift_source="omitted")


def _li_positions():
    corners = [[x, y, z] for x in (0, 0.5) for y in (0, 0.5) for z in (0, 0.5)]
    # Site 1: the four with an even number of 0.5s; site 2 the others.
    return corners, [A1 if p.count(0.5) % 2 == 0 else A2 for p in corners]


def _hyperfine(structure, couplings, *, total_mu_b=2 * S, centres=1, calc_type="hyperfine"):
    """A parsed FM hyperfine cell: <S_z> = total/2, ``centres`` Fe moments."""
    sites = [NMRSiteResult(index=i, species=site.specie.symbol, a_tot_mhz=a, a_1c_mhz=0.0,
                           gyromagnetic_ratio_mhz_per_t=GAMMA_LI7) for i, (site, a) in enumerate(zip(structure,
                                                                                                    couplings))]
    metadata = {"magnetic_order": "FM", "defect_frac_coords": FRAC,
                "nmr_validity": {"evidence": {"total_magnetisation_mu_b": total_mu_b},
                                 "magnetic_sites": [{"index": 0, "species": "Fe", "moment_mu_b": 3.8}] * centres}}
    return NMRResult(calc_type=calc_type, sites=sites, structure=structure, metadata=metadata)


def _cells(defect_couplings=None, **defect_kwargs):
    corners, couplings = _li_positions()
    lattice = Lattice.cubic(A)
    bulk = Structure(lattice, ["Li"] * 8, corners)
    vacancy = Structure(lattice, ["Li"] * 7, corners[1:])
    near = defect_couplings if defect_couplings is not None else couplings[1:]
    return {"bulk": _hyperfine(bulk, couplings), "v": _hyperfine(vacancy, near, **defect_kwargs)}


@pytest.fixture
def cells(monkeypatch, tmp_path):
    table = {}

    def read(directory):
        return table[Path(directory).name]

    monkeypatch.setattr(sample, "_read_nmr_cell", read)
    for name in ("bulk", "v", "w"):
        (tmp_path / name).mkdir()
    table.update(_cells())
    return table, tmp_path


def _hand_shift(a_vasp, temperature, s_z=S, spin=S):
    a_ion = a_vasp * s_z / spin
    return a_ion / GAMMA_LI7 * G_E * MU_B * spin * (spin + 1) / (3 * Boltzmann * temperature) * 1e6


def _excess(tmp_path, temperature=300.0, **kwargs):
    return sample.paramagnetic_nmr_excess(tmp_path / "v", tmp_path / "bulk",
                                          temperature_k=temperature, bulk_spin=S,
                                          **{**CONVERSION, "include_core_polarisation": False, **kwargs})


# ---------------------------------------------------------------------------
# The Curie law, by hand
# ---------------------------------------------------------------------------


def test_contact_shift_is_the_hand_value_and_goes_as_one_over_t(cells):
    """One site at A_tot = 1 MHz, S = 2, <S_z> = 2: the hand Curie value at
    300 K (542 ppm for 7Li: B_hf = 1/16.548 T times 2.0023 mu_B 6 / (3 k_B 300 K) = 8.967e-3 /T), half of it at 600 K; the orbital term is
    added unscaled."""
    table, tmp_path = cells
    table["v"] = _cells(defect_couplings=[2.0] + [A2, A2, A1, A2, A1, A1])["v"]
    hot, _ = _excess(tmp_path, 600.0)
    cold, _ = _excess(tmp_path, 300.0)
    assert cold.metadata["contact_ppm"]["defect"][0] == pytest.approx(_hand_shift(2.0, 300.0), rel=1e-12)
    assert _hand_shift(1.0, 300.0) == pytest.approx(541.9, abs=0.1)
    for i, value in cold.metadata["contact_ppm"]["defect"].items():
        assert hot.metadata["contact_ppm"]["defect"][i] == pytest.approx(value / 2, rel=1e-12)
    shifted, _ = _excess(tmp_path, 300.0, orbital_shift_ppm=7.0)
    site = next(s for s in shifted.metadata["sites"] if s["site_index"] == 0)
    assert site["shift"] == pytest.approx(_hand_shift(2.0, 300.0) + 7.0, rel=1e-12)


def test_s_z_rescaling_enters_the_shift(cells):
    """<S_z> = 4 (two centres) doubles A_ion for the same printed A."""
    table, tmp_path = cells
    corners, couplings = _li_positions()
    table["v"] = _cells(total_mu_b=4 * S, centres=2)["v"]
    one, _ = _excess(tmp_path)
    assert one.metadata["contact_ppm"]["defect"][0] == pytest.approx(_hand_shift(couplings[1], 300.0, s_z=2 * S))


# ---------------------------------------------------------------------------
# Site weights
# ---------------------------------------------------------------------------


def test_bulk_line_is_its_atoms_lines_area_one_and_the_vacancy_takes_one_away(cells):
    """The bulk line is the mean of its eight atoms' Lorentzians, four at
    each site's shift. The vacancy cell's atoms sit at their own sites'
    shifts, so the excess is exactly one atom's line taken away at the
    removed atom's site, per nucleus density: -L(delta_1) / n_Li."""
    _, tmp_path = cells
    excess, bulk = _excess(tmp_path)
    grid = bulk.positions
    d1, d2 = _hand_shift(A1, 300.0), _hand_shift(A2, 300.0)
    expected = 0.5 * lorentzian(grid, d1, 1.0) + 0.5 * lorentzian(grid, d2, 1.0)
    np.testing.assert_allclose(bulk.intensities, expected, rtol=1e-10, atol=1e-14)
    density = 8 / (A ** 3 * 1e-24)
    np.testing.assert_allclose(excess.intensities * density, -lorentzian(grid, d1, 1.0), rtol=1e-8, atol=1e-12)
    assert excess.metadata["removed_per_defect"] == 1
    assert excess.metadata["affected_per_defect_cm3"] == pytest.approx(7 / density)


def test_a_perturbed_atom_moves_from_its_own_site_not_the_mean(cells):
    """One atom of site 2 at a new coupling: its own site-2 line moves to the
    new shift, weight one atom; the other site's line is untouched."""
    table, tmp_path = cells
    _, couplings = _li_positions()
    near = list(couplings[1:])
    moved = near.index(A2)
    near[moved] = 3.0
    table["v"] = _cells(defect_couplings=near)["v"]
    excess, bulk = _excess(tmp_path)
    grid = bulk.positions
    d1, d2, d3 = (_hand_shift(a, 300.0) for a in (A1, A2, 3.0))
    density = 8 / (A ** 3 * 1e-24)
    expected = lorentzian(grid, d3, 1.0) - lorentzian(grid, d2, 1.0) - lorentzian(grid, d1, 1.0)
    np.testing.assert_allclose(excess.intensities * density, expected, rtol=1e-8, atol=1e-12)


# ---------------------------------------------------------------------------
# The sum at concentration
# ---------------------------------------------------------------------------


def _file(tmp_path, **extra):
    path = tmp_path / "defects.yaml"
    path.write_text(json.dumps({"defects": {"v_Li": {"concentration": 1e19, "dark_charge": -1,
                                                     "dirs": {"paramagnetic_nmr": {-1: "v"}}, **extra}}}))
    return read_defects_file(path, defect_keys=sample.SAMPLE_DEFECT_KEYS, top_level_keys=sample.SAMPLE_TOP_LEVEL_KEYS)


OPTIONS = {**CONVERSION, "temperature_k": 300.0}


def test_scale_one_is_the_unscaled_sum_and_the_sum_is_linear(cells):
    """The concentration series at scale 1 is the sample itself, every
    number; at scale 2 the defect signal doubles (lines add in N), and the
    excess records no non-additivity."""
    _, tmp_path = cells
    file = _file(tmp_path)
    plain = sample.sample_from_file("paramagnetic_nmr", tmp_path / "bulk", file, options=dict(OPTIONS))
    (v1, one), (v2, two) = sample.scan("paramagnetic_nmr", tmp_path / "bulk", file, "concentration_scale",
                                       [1.0, 2.0], options=dict(OPTIONS))
    np.testing.assert_array_equal(one.sample.intensities, plain.sample.intensities)
    np.testing.assert_array_equal(one.bulk.intensities, plain.bulk.intensities)
    np.testing.assert_allclose(two.defect_signal, 2 * one.defect_signal, rtol=1e-9,
                               atol=1e-12 * np.abs(one.bulk.intensities).max())
    part = next(iter(plain.contributions.values()))
    assert part.metadata["non_additivity"]["value"] == 0.0
    # The sample's area is the bulk's one, less the fraction N/n_Li of nuclei the vacancies removed.
    density = 8 / (A ** 3 * 1e-24)
    x = plain.sample.positions
    lost = np.trapezoid(plain.bulk.intensities - plain.sample.intensities, x)
    assert lost == pytest.approx(1e19 / density * np.trapezoid(lorentzian(x, _hand_shift(A1, 300.0), 1.0), x),
                                 rel=1e-6)


def test_a_state_takes_its_own_spin_from_the_file(cells):
    """spin: {q: S} overrides --spin for that state: S = 1 with <S_z> = 1
    gives the S(S+1) and <S_z>/S of S = 1."""
    table, tmp_path = cells
    table["v"] = _cells(total_mu_b=2.0)["v"]
    file = _file(tmp_path, spin={-1: 1.0})
    _, excess = sample.build_excesses("paramagnetic_nmr", tmp_path / "bulk", file, options=dict(OPTIONS))
    _, couplings = _li_positions()
    contact = excess["v_Li"][-1].metadata["contact_ppm"]["defect"][0]
    assert contact == pytest.approx(_hand_shift(couplings[1], 300.0, s_z=1.0, spin=1.0), rel=1e-12)


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_a_closed_shell_state_given_as_paramagnetic_is_refused(cells):
    table, tmp_path = cells
    table["v"] = _cells(total_mu_b=0.0)["v"]
    with pytest.raises(ValueError, match="closed shell .* given as paramagnetic"):
        _excess(tmp_path)
    table.update(_cells())
    file = _file(tmp_path, spin={-1: 0})
    with pytest.raises(ValueError, match="closed shell .* given as paramagnetic"):
        sample.build_excesses("paramagnetic_nmr", tmp_path / "bulk", file, options=dict(OPTIONS))


def test_a_closed_shell_host_is_diamagnetic_not_refused(cells):
    """A diamagnetic host: its contact shifts are zero, its line at the orbital shift."""
    table, tmp_path = cells
    corners, couplings = _li_positions()
    table["bulk"] = _hyperfine(Structure(Lattice.cubic(A), ["Li"] * 8, corners), couplings, total_mu_b=0.0)
    excess, bulk = _excess(tmp_path, orbital_shift_ppm=3.0)
    assert set(excess.metadata["contact_ppm"]["bulk"].values()) == {0.0}
    assert bulk.positions[np.argmax(bulk.intensities)] == pytest.approx(3.0, abs=0.05)


def test_a_missing_temperature_is_refused(cells):
    _, tmp_path = cells
    with pytest.raises(ValueError, match="1/T.*no default"):
        _excess(tmp_path, None)


def test_a_shielding_run_is_not_a_hyperfine_one(cells):
    table, tmp_path = cells
    table["v"] = _cells(calc_type="shielding")["v"]
    with pytest.raises(ValueError, match="not a hyperfine one"):
        _excess(tmp_path)


# ---------------------------------------------------------------------------
# The CLI
# ---------------------------------------------------------------------------

FLAGS = ["--linewidth", "20", "--species", "Li", "--radius", "20", "--shift-temperature", "300", "--spin", "2",
         "--g-electron", "2.0023", "--core-polarisation", "no", "--orbital-shift", "0",
         "--orbital-shift-source", "omitted"]


def test_cli_flags_reach_the_builder_and_temperature_is_required(cells):
    _, tmp_path = cells
    file = _file(tmp_path)
    out = tmp_path / "out"
    assert cli.main(["sample", "--technique", "paramagnetic_nmr", "--bulk", str(tmp_path / "bulk"),
                     "--defects", str(file.path), "--output-dir", str(out), *FLAGS]) == 0
    written = json.loads((out / "sample_paramagnetic_nmr.json").read_text())
    assert written["metadata"]["technique"] == "paramagnetic_nmr"
    parser = cli.build_parser()
    args = parser.parse_args(["sample", "--technique", "paramagnetic_nmr", "--bulk", "b", "--defects", "d", *FLAGS])
    options = cli._sample_options(args)
    assert options["temperature_k"] == 300.0 and options["include_core_polarisation"] == "no"
    assert options["orbital_shift_ppm"] == 0.0 and options["orbital_shift_source"] == "omitted"
    without = [f for i, f in enumerate(FLAGS) if f != "--shift-temperature" and FLAGS[i - 1] != "--shift-temperature"]
    args = parser.parse_args(["sample", "--technique", "paramagnetic_nmr", "--bulk", "b", "--defects", "d", *without])
    with pytest.raises(cli.CLIError, match="needs --shift-temperature"):
        cli._sample_options(args)
    args = parser.parse_args(["sample", "--technique", "nmr", "--bulk", "b", "--defects", "d", "--linewidth", "1",
                              "--species", "Li", "--spin", "2"])
    with pytest.raises(cli.CLIError, match="--spin do not apply to --technique nmr"):
        cli._sample_options(args)
