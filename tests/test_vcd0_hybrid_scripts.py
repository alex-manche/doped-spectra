"""scripts/vCd0_hybrid_hessian/: the fixture extraction and the convergence
table, end to end, on a synthetic full finite-displacement run.

The run is the real 64-atom CdTe cell with one Cd removed and every atom
rattled by up to 0.01 A, so that Phonopy writes +/- x, y, z for every
atom, as it did for the real v_Cd(0): 378 statics. Its forces come from a
known model, the real bulk force constants without the vacancy, with the
sum rule restored the way hessian.py restores it, so the model is
translation-invariant. That model is what the bulk filler
assumes outside R, so the bulk filler must give the full result back once
the vacancy's neighbours are inside R, and the clamped filler must not.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

phonopy = pytest.importorskip("phonopy")

from _harmonic import harmonic_forces  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts" / "vCd0_hybrid_hessian"
BULK_IR = REPO / "tests" / "data" / "CdTe_bulk_IR"

_GENERATOR = """<generator>
  <i name="program" type="string">vasp </i>
  <i name="version" type="string">6.6.0  </i>
  <i name="subversion" type="string">synthetic (tests/test_vcd0_hybrid_scripts.py) </i>
  <i name="platform" type="string">none </i>
  <i name="date" type="string">2026 10 15 </i>
  <i name="time" type="string">00:00:00 </i>
 </generator>"""


def _vasprun(frac_positions, forces) -> str:
    """A forces vasprun.xml with the blocks a real one has around them."""
    rows = lambda name, values: (  # noqa: E731
        f'  <varray name="{name}" >\n'
        + "".join(f"   <v> {v[0]:16.8f} {v[1]:16.8f} {v[2]:16.8f} </v>\n" for v in values)
        + "  </varray>"
    )
    return "\n".join([
        '<?xml version="1.0" encoding="ISO-8859-1"?>', "<modeling>", " " + _GENERATOR,
        " <incar>", '  <i type="int" name="IBRION">    -1</i>', '  <i name="ENCUT">    450.00000000</i>',
        " </incar>", " <calculation>", "  <structure>", rows("positions", frac_positions), "  </structure>",
        rows("forces", forces), "  <energy>", '   <i name="e_fr_energy">    -1.00000000 </i>',
        '   <i name="e_wo_entrp">    -1.00000000 </i>', '   <i name="e_0_energy">    -1.00000000 </i>',
        "  </energy>", " </calculation>", "</modeling>", "",
    ])


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    """The synthetic full run, laid out as 'spec ir setup' writes it."""
    import shutil

    from phonopy import Phonopy
    from phonopy.interface.vasp import write_vasp

    from doped_spectra.ir import parse_born_charges, parse_force_sets
    from doped_spectra.phonons import phonopy_to_pmg, pmg_to_phonopy

    root = tmp_path_factory.mktemp("vcd0_full")
    bulk_copy = root / "bulk"
    shutil.copytree(BULK_IR, bulk_copy)
    bulk = parse_force_sets(bulk_copy)
    born, epsilon = parse_born_charges(BULK_IR)

    from doped_spectra.hessian import _restore_acoustic_sum_rule

    cell = phonopy_to_pmg(bulk.supercell)
    keep = list(range(1, len(cell)))
    fc = bulk.force_constants[np.ix_(keep, keep)].copy()
    _restore_acoustic_sum_rule(fc, [])  # translation-invariant without atom 0
    assert np.abs(fc.sum(axis=1)).max() < 1e-10

    from pymatgen.core import Structure

    rng = np.random.default_rng(3)
    rattle = rng.uniform(-0.01, 0.01, (len(keep), 3))
    defect = Structure(cell.lattice, [cell[i].species for i in keep], cell.cart_coords[keep] + rattle,
                       coords_are_cartesian=True)

    fd = root / "v_Cd_0_IR"
    fd.mkdir()
    phonon = Phonopy(pmg_to_phonopy(defect), supercell_matrix=np.eye(3, dtype=int), primitive_matrix="P")
    phonon.generate_displacements(distance=0.01)
    phonon.save(fd / "phonopy_disp.yaml")
    for k, displaced in enumerate(phonon.supercells_with_displacements, start=1):
        d = fd / "phonon_displacements" / f"disp-{k:03d}"
        d.mkdir(parents=True)
        frac = np.asarray(displaced.scaled_positions) - np.asarray(phonon.supercell.scaled_positions)
        u = (frac - np.rint(frac)) @ np.asarray(phonon.supercell.cell)
        (d / "vasprun.xml").write_text(_vasprun(displaced.scaled_positions, harmonic_forces(fc, u)))
    (fd / "born_charges").mkdir()
    write_vasp(fd / "born_charges" / "POSCAR", phonon.supercell)
    module = _load("extract_fixture")
    (fd / "born_charges" / "vasprun.xml").write_text(
        module.lepsilon_vasprun(born[keep], epsilon, _GENERATOR)
    )
    return fd, len(phonon.supercells_with_displacements)


def test_extraction_keeps_the_statics_near_the_vacancy_and_the_full_result(full_run, tmp_path):
    fd, n_statics = full_run
    assert n_statics == 378
    out = tmp_path / "fixture"
    subprocess.run(
        [sys.executable, str(SCRIPTS / "extract_fixture.py"), "--fd-dir", str(fd), "--radius", "5.0",
         "--output", str(out), "--bulk-dir", str(BULK_IR)],
        check=True, capture_output=True, text=True,
    )
    import yaml

    data = yaml.safe_load((out / "partial_hessian.yaml").read_text())
    provenance = data["provenance"]
    # doped finds the missing Cd at the origin; within 5 A of it sit its
    # 4 Te and 12 Cd neighbours: 96 statics of the 378.
    assert np.allclose(np.mod(np.asarray(provenance["defect_frac_coords"]) + 0.5, 1) - 0.5, 0, atol=1e-6)
    assert len(provenance["displaced_atoms"]) == 16 and len(data["displacements"]) == 96
    assert len(list((out / "phonon_displacements").glob("disp-*/vasprun.xml.gz"))) == 96

    reference = json.loads((out / "reference_full_fd.json").read_text())
    assert reference["mode_source"] == "finite_displacement" and reference["n_statics"] == 378
    assert len(reference["frequencies_cm1"]) == 189
    record = yaml.safe_load((out / "provenance.yaml").read_text())
    assert record["vasp"]["version"] == "6.6.0" and len(record["statics_kept"]) == 96
    assert all(len(entry["sha256"]) == 64 for entry in record["statics_kept"].values())
    assert "doped get_defect_type_site_idxs_and_unrelaxed_structure" in record["vacancy"]["from"]

    # The fixture is a displace_within calculation the package parses as
    # it is, and nothing was written into the full run.
    from doped_spectra import ir

    assert ir.is_partial_hessian_directory(out)
    freqs, _, _ = ir.gamma_modes(out)
    assert len(freqs) == 3 * 16
    assert not (fd / "FORCE_SETS").exists()


def test_the_bulk_filler_converges_to_the_full_result_and_the_clamped_one_does_not(full_run, tmp_path):
    """The model outside R is the bulk, so once the vacancy's neighbours
    are displaced the bulk filler gives the full result back. The clamped
    partial Hessian stays stiffer, and misses most of the spectrum."""
    import shutil

    fd, _ = full_run
    out = tmp_path / "fixture"
    subprocess.run(
        [sys.executable, str(SCRIPTS / "extract_fixture.py"), "--fd-dir", str(fd), "--radius", "5.0",
         "--output", str(out), "--bulk-dir", str(BULK_IR)],
        check=True, capture_output=True, text=True,
    )
    bulk = tmp_path / "bulk"
    shutil.copytree(BULK_IR, bulk)
    result = _load("convergence").converge(out, bulk, [3.0, 5.0], fwhm=3.0)
    rows = {(r["radius_ang"], r["filler"]): r for r in result["rows"]}
    for radius in (3.0, 5.0):
        assert abs(rows[(radius, "bulk")]["dimer_shift_cm1"]) < 0.05
        assert rows[(radius, "bulk")]["ir_l1_difference"] < 0.01
        assert max(abs(f) for f in rows[(radius, "bulk")]["acoustic_cm1"]) < 1.0
        assert rows[(radius, "clamped")]["ir_l1_difference"] > 0.3
    assert "| full | 63 / 378 |" in _load("convergence").markdown(result)


REAL = REPO / "tests" / "data" / "CdTe_vCd0_IR_near"


def test_the_real_vcd0_dimer_stretch_with_the_bulk_filler(tmp_path):
    """The real v_Cd(0) full run (378 ISPIN = 2 statics, BlueBEAR,
    tests/data/CdTe_vCd0_IR_near): with DFT rows within R and bulk force
    constants outside, the Te-Te dimer stretch is within 0.05 cm^-1 of the
    full 153.58 at 5.1 and 6 A, and the translations are at zero. Its
    weight on the two Te is not monotonic in R (0.895, then 0.853 against
    the full 0.891), and the IR spectrum is not converged by 6 A."""
    import shutil

    bulk = tmp_path / "bulk"
    shutil.copytree(BULK_IR, bulk)
    result = _load("convergence").converge(REAL, bulk, [3.0, 5.1, 6.0], fwhm=3.0)
    assert result["full"]["dimer_cm1"] == pytest.approx(153.583851, abs=1e-6)
    assert result["full"]["dimer_weight"] == pytest.approx(0.891253, abs=1e-6)
    rows = {(r["radius_ang"], r["filler"]): r for r in result["rows"]}
    assert "grow R past 5.08 A" in rows[(3.0, "bulk")]["refused"]
    for radius, weight, l1 in ((5.1, 0.8950, 0.4626), (6.0, 0.8530, 0.3097)):
        row = rows[(radius, "bulk")]
        assert abs(row["dimer_shift_cm1"]) < 0.05
        assert row["dimer_weight"] == pytest.approx(weight, abs=1e-3)
        assert row["ir_l1_difference"] == pytest.approx(l1, abs=1e-3)
        assert max(abs(f) for f in row["acoustic_cm1"]) < 1.0
    assert rows[(3.0, "clamped")]["dimer_shift_cm1"] < -100  # clamped at 3 A: a different mode
