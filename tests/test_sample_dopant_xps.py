"""spec sample --technique xps --dopant-line: the XPS line of a dopant the
host has not, at concentration.

Each dopant atom is one Lorentzian of area one at its shift from a
reference compound run at the same settings,

    Delta E = (BE_atom + C_q) - (<BE>_ref + C_ref),

and the sample's line is the per-atom average over every dopant atom,
sum_X sum_q N_X f_{X,q} sum_atoms L(E - Delta E) / sum_X sum_q N_X f_{X,q}
n_X. The runs here are 'spec xps setup' directories with ICORELEVEL = 1
OUTCARs written by hand, so every expected value is a Lorentzian, or a
weighted mean of them, worked out from the eigenvalues given."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from pymatgen.core import Lattice, Structure

from doped_spectra import cli, sample
from doped_spectra.core import lorentzian
from doped_spectra.defects_file import read_defects_file
from doped_spectra.xps import generate_xps_calculation

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

#: The reference compound's Mo 3d eigenvalue (MoO2 here), and the ones the
#: host's atoms report.
_REFERENCE_MO = -214.0
_HOST = {"Fe": ("2p", -700.0), "O": ("1s", -500.0)}
_LINEWIDTH = 0.4
_SETTINGS = {"ENCUT": 520}


def _write_levels(path: Path, levels) -> None:
    header = (" vasp.6.4.0 complex\n\n executed on             LinuxIFC date 2024.01.01\n\n"
              " number of bands    NBANDS=     64\n\n total plane-waves  NPLWV =     100000\n\n"
              " IBRION =     -1\n\n"
              f"   number of dos      NEDOS =    301   number of ions     NIONS =      {len(levels)}\n")
    lines = [" the core state eigenenergies are"]
    lines += [f"      {i}- " + "  ".join(f"{label}  {value:.4f}" for label, value in atom.items())
              for i, atom in enumerate(levels, start=1)]
    lines.append(" E-fermi :   0.1302     XC(G=0):  -7.9677    alpha+bet : -5.0607")
    path.write_text(header + "\n".join(lines) + "\n")


def _host_cell(first=()):
    """Fe4O4 in a 10 A cube, rock salt, its first Fe sites ``first``."""
    symbols = list(first) + ["Fe"] * (4 - len(first)) + ["O"] * 4
    return Structure(Lattice.cubic(10.0), symbols,
                     [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5],
                      [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [0.5, 0.5, 0.5]])


def _moo2():
    """MoO2 in the fluorite structure, a 10 A cube: four Mo, one site."""
    o = [[x, y, z] for x in (0.25, 0.75) for y in (0.25, 0.75) for z in (0.25, 0.75)]
    return Structure(Lattice.cubic(10.0), ["Mo"] * 4 + ["O"] * 8,
                     [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5], *o])


def _run(directory: Path, structure, mo=(), *, every_atom=True, settings=_SETTINGS, mo_level="3d") -> Path:
    """A 'spec xps setup' run of ``structure`` and its OUTCAR: host atoms
    at ``_HOST``, the Mo atoms (in order) at the eigenvalues ``mo``, or all
    at ``_REFERENCE_MO``. ``every_atom``: a manifest entry per atom, so two
    Mo of one symmetry group may differ."""
    generate_xps_calculation(structure, directory, incar_settings=dict(settings))
    if every_atom:
        manifest = yaml.safe_load((directory / "xps_manifest.yaml").read_text())
        manifest["entries"] = [{"site_index": i, "species": s.specie.symbol, "multiplicity": 1,
                                "distance_to_defect": None, "dir": "."} for i, s in enumerate(structure)]
        (directory / "xps_manifest.yaml").write_text(yaml.safe_dump(manifest))
    values = iter(mo)
    levels = []
    for site in structure:
        symbol = site.specie.symbol
        if symbol == "Mo":
            levels.append({mo_level: next(values, _REFERENCE_MO)})
        else:
            label, value = _HOST[symbol]
            levels.append({label: value})
    _write_levels(directory / "OUTCAR", levels)
    return directory


def _mo(shift, *, reference_alignment=0.0, alignment=0.0):
    """The eigenvalue that puts a Mo atom at ``shift`` from the reference:
    shift = (BE + C_q) - (BE_ref + C_ref), BE = -eigenvalue."""
    return -(-_REFERENCE_MO + reference_alignment + shift - alignment)


def _setup(tmp_path: Path, defects: dict, cells: dict, *, top=None):
    """Bulk, the reference compound and each defect cell ``{dir: (structure,
    Mo eigenvalues)}``, and the defects file."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    _run(tmp_path / "bulk", _host_cell(), every_atom=False)
    _run(tmp_path / "moo2", _moo2(), every_atom=False)
    for name, (structure, mo) in cells.items():
        _run(tmp_path / name, structure, mo)
    path = tmp_path / "defects.yaml"
    path.write_text(json.dumps({**(top or {}), "defects": defects}))
    file = read_defects_file(path, defect_keys=sample.SAMPLE_DEFECT_KEYS, top_level_keys=sample.SAMPLE_TOP_LEVEL_KEYS)
    return tmp_path / "bulk", file, path


def _one(concentration, directory, charge=0, **extra):
    return {"concentration": concentration, "dark_charge": charge, "dirs": {charge: directory}, **extra}


def _line(bulk, file, tmp_path, *, element="Mo", reference_alignment=0.0, reference_be=None, **options):
    options = {"linewidth": _LINEWIDTH, "level": "3d", "radius": 6.0, "dopant_line": element,
               "reference_dir": str(tmp_path / "moo2"), "reference_alignment_eV": reference_alignment,
               "reference_be_eV": reference_be, **options}
    return sample.sample_from_file("xps", bulk, file, options=options)


def _expected(grid, shifts_and_weights):
    total = sum(w for _, w in shifts_and_weights)
    return sum(w * lorentzian(grid, s, _LINEWIDTH) for s, w in shifts_and_weights) / total


# ---------------------------------------------------------------------------
# The average
# ---------------------------------------------------------------------------


def test_two_dopant_defects_give_the_concentration_weighted_average(tmp_path):
    """A at 1e17 (Mo at +1 eV), B at 3e17 (Mo at +3 eV), one Mo each: the
    line is (1 L(1) + 3 L(3)) / 4 per Mo, not the unweighted mean or a sum,
    with no bulk term; the mean shift is 2.5 eV."""
    cells = {"a": (_host_cell(["Mo"]), [_mo(1.0)]), "b": (_host_cell(["Mo"]), [_mo(3.0)])}
    bulk, file, _ = _setup(tmp_path, {"A": _one(1e17, "a"), "B": _one(3e17, "b")}, cells)
    result = _line(bulk, file, tmp_path)
    grid = result.sample.positions
    expected = _expected(grid, [(1.0, 1e17), (3.0, 3e17)])
    assert np.abs(result.sample.intensities - expected).max() < 1e-9 * expected.max()
    assert result.bulk.intensities == pytest.approx(0.0)
    assert sum(p.intensities for p in result.contributions.values()) == pytest.approx(result.sample.intensities)
    assert result.checks["mean_shift_eV"] == pytest.approx(2.5, abs=1e-9)
    assert result.checks["dopant_atoms_cm-3"] == pytest.approx(4e17)
    assert result.sample.metadata["intensity_units"] == "per dopant atom"
    assert "no bulk term and no excess" in result.sample.metadata["notes"]
    # Each atom's line has area one, and the average is per atom: area one,
    # less only the Lorentzian tails past the grid.
    area = np.trapezoid(result.sample.intensities, grid)
    tails = sum(w * (1 - (np.arctan((grid[-1] - s) / (_LINEWIDTH / 2)) - np.arctan((grid[0] - s) / (_LINEWIDTH / 2)))
                     / np.pi) for s, w in ((1.0, 0.25), (3.0, 0.75)))
    assert area == pytest.approx(1.0 - tails, rel=1e-5)


def test_a_cell_with_two_dopant_atoms_is_averaged_per_atom(tmp_path):
    """C holds two Mo (at +1 and +5 eV) at 1e17: alone it gives (L(1) +
    L(5)) / 2, not their sum; with A (one Mo at +1 eV) at 1e17, (2 L(1) +
    L(5)) / 3. The count is the cell's atoms of Mo."""
    cells = {"a": (_host_cell(["Mo"]), [_mo(1.0)]), "c": (_host_cell(["Mo", "Mo"]), [_mo(1.0), _mo(5.0)])}
    bulk, file, _ = _setup(tmp_path / "c", {"C": _one(1e17, "c")}, cells)
    alone = _line(bulk, file, tmp_path / "c")
    expected = (lorentzian(alone.sample.positions, 1.0, _LINEWIDTH)
                + lorentzian(alone.sample.positions, 5.0, _LINEWIDTH)) / 2
    assert np.abs(alone.sample.intensities - expected).max() < 1e-9 * expected.max()
    assert alone.checks["mean_shift_eV"] == pytest.approx(3.0, abs=1e-9)
    assert alone.excess["C, q = 0"].metadata["dopant_atoms_per_defect"] == 2

    bulk, file, _ = _setup(tmp_path / "ac", {"A": _one(1e17, "a"), "C": _one(1e17, "c")}, cells)
    both = _line(bulk, file, tmp_path / "ac")
    expected = _expected(both.sample.positions, [(1.0, 2.0), (5.0, 1.0)])
    assert np.abs(both.sample.intensities - expected).max() < 1e-9 * expected.max()
    assert both.checks["mean_shift_eV"] == pytest.approx(7.0 / 3.0, abs=1e-9)


def test_doubling_every_concentration_leaves_the_line_unchanged(tmp_path):
    cells = {"a": (_host_cell(["Mo"]), [_mo(1.0)]), "c": (_host_cell(["Mo", "Mo"]), [_mo(2.0), _mo(4.0)])}
    defects = {"A": _one(1e17, "a"), "C": _one(2e17, "c")}
    bulk, file, _ = _setup(tmp_path / "once", defects, cells)
    once = _line(bulk, file, tmp_path / "once")
    doubled = {k: {**v, "concentration": 2 * v["concentration"]} for k, v in defects.items()}
    bulk, file, _ = _setup(tmp_path / "twice", doubled, cells)
    twice = _line(bulk, file, tmp_path / "twice")
    # (1e17 * 1 + 2e17 * (2 + 4)) / (1e17 + 2e17 * 2) = 13 / 5
    assert once.checks["mean_shift_eV"] == pytest.approx(13.0 / 5.0, abs=1e-9)
    assert twice.sample.positions == pytest.approx(once.sample.positions)
    assert twice.sample.intensities == pytest.approx(once.sample.intensities, rel=1e-12)
    assert twice.checks["dopant_atoms_cm-3"] == pytest.approx(2 * once.checks["dopant_atoms_cm-3"])


# ---------------------------------------------------------------------------
# The shift against the reference
# ---------------------------------------------------------------------------


def test_the_shift_is_each_cells_aligned_level_less_the_references(tmp_path):
    """A charged cell (q = +1, its alignment C_q = +0.10 eV) with its Mo 3d
    eigenvalue at -214.38 eV; the reference MoO2's at -214.00 eV, its
    alignment C_ref = -0.20 eV. Delta E = (214.38 + 0.10) - (214.00 - 0.20)
    = +0.68 eV; with MoO2's measured 229.0 eV, 229.68 eV absolute. The line
    peaks there, and each atom records both."""
    cells = {"q1": (_host_cell(["Mo"]), [-214.38])}
    bulk, file, _ = _setup(tmp_path, {"Mo_Fe": _one(1e17, "q1", charge=1, alignment={1: 0.10})}, cells)
    result = _line(bulk, file, tmp_path, reference_alignment=-0.20, reference_be=229.0)
    assert result.checks["mean_shift_eV"] == pytest.approx(0.68, abs=1e-9)
    assert result.checks["mean_binding_energy_eV"] == pytest.approx(229.68, abs=1e-9)
    grid = result.sample.positions
    assert grid[np.argmax(result.sample.intensities)] == pytest.approx(0.68, abs=grid[1] - grid[0])
    expected = lorentzian(grid, 0.68, _LINEWIDTH)
    assert np.abs(result.sample.intensities - expected).max() < 1e-9 * expected.max()
    atom = result.excess["Mo_Fe, q = +1"].metadata["atoms"][0]
    assert atom["shift_eV"] == pytest.approx(0.68, abs=1e-9)
    assert atom["binding_energy_eV"] == pytest.approx(229.68, abs=1e-9)
    reference = result.checks["reference"]
    assert reference["formula"] == "MoO2" and reference["reference_dir"] == str(tmp_path / "moo2")
    assert reference["mean_binding_energy_eV"] == pytest.approx(214.0)
    assert reference["alignment_eV"] == -0.20 and reference["binding_energy_eV"] == 229.0
    assert reference["atoms"] == 4  # one site of four atoms, as set up
    assert result.sample.metadata["alignment_eV"] == 0.10

    # The other sign of C_ref moves the line the other way, by 2 C_ref;
    # without a measured energy there is no absolute one.
    other = _line(bulk, file, tmp_path, reference_alignment=0.20)
    assert other.checks["mean_shift_eV"] == pytest.approx(0.28, abs=1e-9)
    assert other.checks["mean_binding_energy_eV"] is None
    assert other.excess["Mo_Fe, q = +1"].metadata["atoms"][0]["binding_energy_eV"] is None


def test_settings_not_recorded_are_listed_and_warned_of(tmp_path):
    """No ENCUT in either run and no POTCAR: not assumed equal, recorded."""
    cells = {"a": (_host_cell(["Mo"]), [_mo(1.0)])}
    bulk, file, _ = _setup(tmp_path, {"A": _one(1e17, "a")}, cells)
    for name in ("a", "moo2"):
        _run(tmp_path / name, _moo2() if name == "moo2" else _host_cell(["Mo"]),
             [] if name == "moo2" else [_mo(1.0)], every_atom=name != "moo2", settings={})
    with pytest.warns(UserWarning, match="not compared, since not recorded: ENCUT"):
        sample.xps_dopant_line(tmp_path / "a", bulk, element="Mo", level="3d", linewidth=_LINEWIDTH, radius=6.0,
                               reference_dir=tmp_path / "moo2", reference_alignment_eV=0.0)
    result = _line(bulk, file, tmp_path)
    settings = result.excess["A, q = 0"].metadata["reference"]["settings"]
    assert any("ENCUT" in item for item in settings["not_compared"])
    assert any("POTCAR" in item for item in settings["not_compared"])
    assert settings["compared_elements"] == ["Mo", "O"]


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def _potcar(directory: Path, *titels: str) -> None:
    (directory / "POTCAR").write_text("".join(f"   TITEL  = {t}\n  End of Dataset\n" for t in titels))


def test_refusals(tmp_path):
    cells = {"a": (_host_cell(["Mo"]), [_mo(1.0)]), "vo": (_host_cell(), [])}
    bulk, file, _ = _setup(tmp_path, {"A": _one(1e17, "a")}, cells)
    build = dict(element="Mo", level="3d", linewidth=_LINEWIDTH, radius=6.0, reference_dir=tmp_path / "moo2",
                 reference_alignment_eV=0.0)

    def line(directory="a", **changes):
        return sample.xps_dopant_line(tmp_path / directory, bulk, **{**build, **changes})

    # A host element's line is a host line; an element in neither is nothing.
    with pytest.raises(sample.DopantLineError, match="host has Fe"):
        line(element="Fe")
    with pytest.raises(sample.DopantLineError, match="Mo is in neither the host nor this defect cell"):
        line("vo")
    # The reference: named, an XPS run, of the element, with the level.
    with pytest.raises(sample.DopantLineError, match="name the reference compound"):
        line(reference_dir=None)
    (tmp_path / "empty").mkdir()
    with pytest.raises(sample.DopantLineError, match="no xps_manifest.yaml"):
        line(reference_dir=tmp_path / "empty")
    with pytest.raises(sample.DopantLineError, match=r"reference compound \(FeO\) has no Mo"):
        line(reference_dir=bulk)
    _run(tmp_path / "moo2_4d", _moo2(), every_atom=False, mo_level="4d")
    with pytest.raises(sample.DopantLineError, match="reports no Mo 3d"):
        line(reference_dir=tmp_path / "moo2_4d")
    # Its alignment is given, never taken as zero.
    with pytest.raises(sample.DopantLineError, match="no potential alignment between them can be computed"):
        line(reference_alignment_eV=None)
    # A charged cell needs its own, as a host line does.
    with pytest.raises(sample.DopantLineError, match="charged supercell"):
        line(charge=1)
    # Run at other settings.
    for name, settings, message in (("encut", {"ENCUT": 450}, "different ENCUT: 520 and 450"),
                                    ("default", {}, "one sets ENCUT"),
                                    ("ps", {**_SETTINGS, "GGA": "PS"}, "different functionals")):
        _run(tmp_path / name, _moo2(), every_atom=False, settings=settings)
        with pytest.raises(sample.DopantLineError, match=message):
            line(reference_dir=tmp_path / name)
    _potcar(tmp_path / "a", "PAW_PBE Mo_pv 08Apr2002", "PAW_PBE Fe_pv 02Aug2007", "PAW_PBE O 08Apr2002")
    _potcar(tmp_path / "moo2", "PAW_PBE Mo_sv 02Feb2006", "PAW_PBE O 08Apr2002")
    with pytest.raises(sample.DopantLineError, match="different POTCARs for Mo"):
        line()
    _potcar(tmp_path / "moo2", "PAW_PBE Mo_pv 08Apr2002", "PAW_PBE O 08Apr2002")
    assert line()[0].metadata["reference"]["settings"]["not_compared"] == []
    manifest = yaml.safe_load((tmp_path / "moo2" / "xps_manifest.yaml").read_text())
    manifest["provenance"]["method"] = "final_state"
    (tmp_path / "moo2" / "xps_manifest.yaml").write_text(yaml.safe_dump(manifest))
    with pytest.raises(sample.DopantLineError, match="not one XPS method"):
        line()


def test_route_refusals(tmp_path):
    """Through the route: --species another element, the reference flags
    without --dopant-line, and a sample with no dopant atom at all."""
    cells = {"a": (_host_cell(["Mo"]), [_mo(1.0)])}
    bulk, file, _ = _setup(tmp_path, {"A": _one(1e17, "a", defect_frac_coords=[0, 0, 0])}, cells)
    with pytest.raises(sample.DopantLineError, match="--species Fe and --dopant-line Mo"):
        _line(bulk, file, tmp_path, species="Fe")
    with pytest.raises(sample.DopantLineError, match="reference_dir, reference_alignment_eV belong to a dopant"):
        sample.sample_from_file("xps", bulk, file, options={
            "linewidth": _LINEWIDTH, "species": "Fe", "level": "2p", "radius": 7.5, "dopant_line": None,
            "reference_dir": str(tmp_path / "moo2"), "reference_alignment_eV": 0.0, "reference_be_eV": None})
    with pytest.raises(sample.DopantLineError, match="no defect of the sample holds an atom of this element"):
        empty = sample.SampleSpectrum(sample=_line(bulk, file, tmp_path).bulk, bulk=_line(bulk, file, tmp_path).bulk,
                                      contributions={}, excess={})
        sample.dopant_line_average(empty)


# ---------------------------------------------------------------------------
# The CLI
# ---------------------------------------------------------------------------


def test_the_cli_writes_the_per_atom_line(tmp_path, capsys):
    cells = {"a": (_host_cell(["Mo"]), [_mo(1.0, reference_alignment=0.1)]),
             "b": (_host_cell(["Mo"]), [_mo(3.0, reference_alignment=0.1)])}
    bulk, _, path = _setup(tmp_path, {"A": _one(1e17, "a"), "B": _one(3e17, "b")}, cells)
    out = tmp_path / "out"
    assert cli.main(["sample", "--technique", "xps", "--bulk", str(bulk), "--defects", str(path),
                     "--linewidth", str(_LINEWIDTH), "--level", "3d", "--dopant-line", "Mo",
                     "--reference-compound", str(tmp_path / "moo2"), "--reference-alignment", "0.1",
                     "--reference-be", "229.0", "--output-dir", str(out)]) == 0
    assert "Mo 3d: mean shift +2.500 eV from MoO2" in capsys.readouterr().out
    written = json.loads((out / "sample_xps.json").read_text())
    grid = np.asarray(written["positions"])
    expected = _expected(grid, [(1.0, 1e17), (3.0, 3e17)])
    assert np.abs(np.asarray(written["intensities"]) - expected).max() < 1e-9 * expected.max()
    checks = written["metadata"]["checks"]
    assert checks["mean_binding_energy_eV"] == pytest.approx(231.5)
    assert checks["reference"]["alignment_eV"] == 0.1

    def options(*flags):
        return cli._sample_options(cli.build_parser().parse_args(
            ["sample", "--technique", "xps", "--bulk", "b", "--defects", "d", "--linewidth", "1", "--level", "3d",
             *flags]))

    # --dopant-line stands for --species; without either, --species is asked for.
    assert options("--dopant-line", "Mo")["dopant_line"] == "Mo"
    with pytest.raises(cli.CLIError, match="--technique xps needs --species"):
        options()
    with pytest.raises(cli.CLIError, match="--dopant-line, --reference-compound do not apply to --technique xas"):
        cli._sample_options(cli.build_parser().parse_args(
            ["sample", "--technique", "xas", "--bulk", "b", "--defects", "d", "--dopant-line", "Mo",
             "--reference-compound", "r"]))
