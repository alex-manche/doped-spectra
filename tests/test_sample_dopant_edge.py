"""spec sample --dopant-edge: the XAS edge of a dopant the host has not.

The sample's edge is the per-absorber average over every dopant absorber,
sum_X sum_q N_X f_{X,q} sum_sites mu / sum_X sum_q N_X f_{X,q} n_X, with
n_X counted from each defect cell's structure. Each defect state's sites
here are flat spectra of one known height, so every expected value is a
weighted mean worked out by hand."""

from __future__ import annotations

import json

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from doped_spectra import cli, sample, xas
from doped_spectra.core import Spectrum
from doped_spectra.defects_file import read_defects_file

_ENERGIES = np.linspace(4960.0, 5010.0, 101)


def _site(height, multiplicity=1, species="Ti"):
    return Spectrum(positions=_ENERGIES, intensities=np.full_like(_ENERGIES, float(height)), kind="xas", units="eV",
                    is_stick=False, metadata={"species": species, "multiplicity": multiplicity,
                                              "distance_to_defect": 0.0, "cell_charge": None, "aligned": True})


def _cell(species):
    """A 10 A cubic Fe-O cell whose first atoms are ``species``."""
    symbols = list(species) + ["Fe"] * (4 - len(species)) + ["O"] * 4
    coords = [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5],
              [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [0.5, 0.5, 0.5]]
    return Structure(Lattice.cubic(10.0), symbols, coords)


def _setup(tmp_path, monkeypatch, defects: dict, cells: dict, heights: dict, host=("Fe",), top=None):
    """Directories with POSCARs, ``parse_xas_calculation`` answering each
    with its sites (``heights[dir]``: [(height, multiplicity), ...]), and
    the defects file."""
    bulk = tmp_path / "bulk"
    bulk.mkdir()
    _cell(list(host)).to(filename=str(bulk / "POSCAR"))
    for name, species in cells.items():
        (tmp_path / name).mkdir()
        _cell(species).to(filename=str(tmp_path / name / "POSCAR"))

    def parse(directory, **_):
        rows = heights[directory.name]
        return {"sites": {i: _site(h, m) for i, (h, m) in enumerate(rows)}}

    monkeypatch.setattr(xas, "parse_xas_calculation", parse)
    path = tmp_path / "defects.yaml"
    path.write_text(json.dumps({**(top or {}), "defects": defects}))
    file = read_defects_file(path, defect_keys=sample.SAMPLE_DEFECT_KEYS, top_level_keys=sample.SAMPLE_TOP_LEVEL_KEYS)
    return bulk, file, path


def _one(concentration, directory):
    return {"concentration": concentration, "dark_charge": 0, "dirs": {0: directory}}


def _edge(bulk, file, species="Ti"):
    return sample.sample_from_file("xas", bulk, file, options={"radius": 6.0, "dopant_edge": species})


def test_two_dopant_defects_give_the_concentration_weighted_average(tmp_path, monkeypatch):
    """A at 1e17 (mu = 1), B at 3e17 (mu = 3), one Ti each: the edge is
    (1e17 * 1 + 3e17 * 3) / 4e17 = 2.5 per Ti, not the unweighted 2.0,
    not a sum, and with no bulk term."""
    bulk, file, _ = _setup(tmp_path, monkeypatch, {"A": _one(1e17, "a"), "B": _one(3e17, "b")},
                           {"a": ["Ti"], "b": ["Ti"]}, {"a": [(1.0, 1)], "b": [(3.0, 1)]})
    result = _edge(bulk, file)
    assert result.sample.intensities == pytest.approx(2.5)
    assert result.bulk.intensities == pytest.approx(0.0)
    assert sum(p.intensities for p in result.contributions.values()) == pytest.approx(result.sample.intensities)
    assert result.sample.metadata["intensity_units"] == "per dopant absorber"
    assert "no bulk term and no excess" in result.sample.metadata["notes"]
    assert result.checks["dopant_absorbers_cm-3"] == pytest.approx(4e17)


def test_mixed_charge_states_weight_by_their_fractions(tmp_path, monkeypatch):
    """One defect in q = 0 (mu = 2) and q = -1 (mu = 6): the edge is
    f_0 * 2 + f_-1 * 6, with the file's own fractions."""
    defects = {"X": {"concentration": 1e17, "transition_levels": {0: 0.45}, "dirs": {0: "x0", -1: "xm1"},
                     "alignment": {-1: 0.0}}}
    bulk, file, _ = _setup(tmp_path, monkeypatch, defects, {"x0": ["Ti"], "xm1": ["Ti"]},
                           {"x0": [(2.0, 1)], "xm1": [(6.0, 1)]}, top={"dark_fermi_level": 0.5})
    result = _edge(bulk, file)
    fractions = result.checks["defects"]["X"]["fractions"]
    f0, fm = fractions["0"], fractions["-1"]
    assert 0.0 < f0 < 1.0 and f0 + fm == pytest.approx(1.0)
    assert result.sample.intensities == pytest.approx(2.0 * f0 + 6.0 * fm)


def test_a_cell_with_two_dopant_absorbers_is_averaged_per_absorber(tmp_path, monkeypatch):
    """C holds two Ti (mu = 1 and 5) at 1e17, A one Ti (mu = 1) at 1e17:
    C alone gives (1 + 5) / 2 = 3, not 6; with A, (1 + 6) / 3 = 7/3. The
    count is the structure's, and sites reported with a multiplicity of
    two count twice."""
    cells = {"a": ["Ti"], "c": ["Ti", "Ti"], "m": ["Ti", "Ti"]}
    heights = {"a": [(1.0, 1)], "c": [(1.0, 1), (5.0, 1)], "m": [(3.0, 2)]}
    bulk, file, _ = _setup(tmp_path, monkeypatch, {"C": _one(1e17, "c")}, cells, heights)
    assert _edge(bulk, file).sample.intensities == pytest.approx(3.0)
    (tmp_path / "2").mkdir()
    bulk, file, _ = _setup(tmp_path / "2", monkeypatch, {"A": _one(1e17, "a"), "C": _one(1e17, "c")}, cells, heights)
    assert _edge(bulk, file).sample.intensities == pytest.approx(7.0 / 3.0)
    (tmp_path / "3").mkdir()
    bulk, file, _ = _setup(tmp_path / "3", monkeypatch, {"A": _one(1e17, "a"), "M": _one(1e17, "m")}, cells, heights)
    assert _edge(bulk, file).sample.intensities == pytest.approx(7.0 / 3.0)


def test_doubling_every_concentration_leaves_the_edge_unchanged(tmp_path, monkeypatch):
    defects = {"A": _one(1e17, "a"), "C": _one(2e17, "c")}
    cells, heights = {"a": ["Ti"], "c": ["Ti", "Ti"]}, {"a": [(1.0, 1)], "c": [(2.0, 1), (4.0, 1)]}
    bulk, file, _ = _setup(tmp_path, monkeypatch, defects, cells, heights)
    once = _edge(bulk, file)
    (tmp_path / "2").mkdir()
    doubled = {k: {**v, "concentration": 2 * v["concentration"]} for k, v in defects.items()}
    bulk, file, _ = _setup(tmp_path / "2", monkeypatch, doubled, cells, heights)
    twice = _edge(bulk, file)
    # (1e17 * 1 + 2e17 * 6) / (1e17 + 2e17 * 2) = 13 / 5
    assert once.sample.intensities == pytest.approx(13.0 / 5.0)
    assert twice.sample.intensities == pytest.approx(once.sample.intensities, rel=1e-12)


def test_an_edge_in_neither_host_nor_defect_is_refused_by_name(tmp_path, monkeypatch):
    """No Ti in the host nor the cell: a named refusal, no division by zero
    absorbers. The host-edge route on a bulk without the element is refused
    too, pointing at --dopant-edge, and so is a host element asked for as a
    dopant edge."""
    bulk, file, _ = _setup(tmp_path, monkeypatch, {"V": _one(1e17, "v")}, {"v": []}, {"v": [(1.0, 1)]})
    with pytest.raises(sample.DopantEdgeError, match="Ti is in neither the host nor this defect cell"):
        _edge(bulk, file)
    with pytest.raises(sample.DopantEdgeError, match="host has Fe"):
        _edge(bulk, file, species="Fe")
    with pytest.raises(sample.DopantEdgeError, match="host's absorber density"):
        sample.xas_excess_from_sites({0: _site(1.0)}, {0: _site(1.0)}, radius=6.0, absorber_density_cm3=0.0,
                                     defect_volume_a3=1000.0)
    with pytest.raises(sample.DopantEdgeError, match="no defect of the sample holds an absorber"):
        empty = sample.SampleSpectrum(sample=_site(0.0), bulk=_site(0.0), contributions={}, excess={})
        sample.dopant_edge_average(empty)


def test_the_cli_flag_writes_the_per_absorber_edge(tmp_path, monkeypatch):
    bulk, _, path = _setup(tmp_path, monkeypatch, {"A": _one(1e17, "a"), "B": _one(3e17, "b")},
                           {"a": ["Ti"], "b": ["Ti"]}, {"a": [(1.0, 1)], "b": [(3.0, 1)]})
    out = tmp_path / "out"
    assert cli.main(["sample", "--technique", "xas", "--bulk", str(bulk), "--defects", str(path),
                     "--dopant-edge", "Ti", "--output-dir", str(out)]) == 0
    written = json.loads((out / "sample_xas.json").read_text())
    assert np.asarray(written["intensities"]) == pytest.approx(2.5)
    with pytest.raises(cli.CLIError, match="--dopant-edge do not apply to --technique xps"):
        cli._sample_options(cli.build_parser().parse_args(
            ["sample", "--technique", "xps", "--bulk", "b", "--defects", "d", "--linewidth", "1", "--species", "O",
             "--level", "1s", "--dopant-edge", "Ti"]))
