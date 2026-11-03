"""Small analytical calculations for the agent tests and demo.

Spring networks and a bond-polarisability model with known answers (the
same builders the IR, sample and Raman tests use); nothing here is real
VASP output except where a test says it copies tests/data/CdTe_bulk_IR.
Not a test module.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from _harmonic import finish_runs, with_charge_header


def network(root: Path) -> tuple[Path, Path]:
    """``(bulk, defect)``: a 64-atom spring network, finite displacements
    in full, and a defect (one stiff bond) displaced within 3.1 A; Born
    charges +-1. ``test_sample._network_ir``."""
    from test_sample import _network_ir

    root.mkdir(parents=True, exist_ok=True)
    return _network_ir(root)


def donor(root: Path, defect: Path, scale: float = 2.0, *, neutral_count: bool = True, occupations=None,
          **spin) -> Path:
    """A neutral-count Born-charge donor of ``defect``'s cell; ISPIN and
    NUPDOWN (``ispin=``, ``nupdown=``) and band ``occupations`` join its
    LEPSILON run's header when given."""
    from _harmonic import with_occupations
    from test_sample_donors import _donor

    from doped_spectra.ir import mode_cell

    n = len(mode_cell(defect))
    path = _donor(root, defect, scale)
    lepsilon = path / "born_charges" / "vasprun.xml"
    text = with_charge_header(lepsilon.read_text(), 4.0 * n if neutral_count else 4.0 * n + 1, [(n, "Si", 4.0)],
                              **spin)
    lepsilon.write_text(text if occupations is None else with_occupations(text, occupations))
    return path


def with_nelect(directory: Path, nelect: float, species: str = "Si", zval: float = 4.0, **spin) -> None:
    """Give every displacement run of ``directory`` a NELECT/ZVAL header
    (and ISPIN/NUPDOWN, given as ``ispin=``, ``nupdown=``)."""
    from doped_spectra.ir import mode_cell

    n = len(mode_cell(directory))
    for path in directory.glob("phonon_displacements/disp-*/vasprun.xml"):
        path.write_text(with_charge_header(path.read_text(), nelect, [(n, species, zval)], **spin))


def raman_pair(root: Path) -> tuple[Path, Path]:
    """``(reference, defect)`` for IR-to-Raman reuse: primitive CdTe and a
    v_Cd dimer cell, both set up --with-epsilon and finished from the
    bond-polarisability model; the reference also gets a LEPSILON run."""
    from test_atomic_raman import _defect_run, _model, _primitive, _springs, _vacancy_dimer
    from test_ir import _fake_lepsilon_vasprun

    from doped_spectra import ir

    root.mkdir(parents=True, exist_ok=True)
    prim = _primitive()
    reference = root / "reference"
    info = ir.generate_ir_calculation(prim, reference, with_epsilon=True)
    finish_runs(info["displacement_dirs"], prim, _springs(prim), _model(prim))
    born = np.array([2.0 * np.eye(3), -2.0 * np.eye(3)])
    (reference / "born_charges" / "vasprun.xml").write_text(_fake_lepsilon_vasprun(born, 7.0 * np.eye(3)))
    structure, dimer = _vacancy_dimer()
    defect, _ = _defect_run(root, structure, dimer, 3.0)
    signs = np.array([2.0 if site.specie.symbol == "Cd" else -2.0 for site in structure])
    (defect / "born_charges" / "vasprun.xml").write_text(
        _fake_lepsilon_vasprun(signs[:, None, None] * np.eye(3), 7.0 * np.eye(3)))
    return reference, defect


def cdte_bulk(root: Path) -> Path:
    """The 64-atom CdTe cell ``raman_pair``'s vacancy dimer is cut from,
    finished from the same springs, with Born charges +-2: a reference for
    that defect, and its bulk filler."""
    from test_atomic_raman import _bulk, _springs
    from test_ir import _fake_lepsilon_vasprun

    from doped_spectra import ir

    bulk = _bulk()
    out = root / "bulk64"
    info = ir.generate_ir_calculation(bulk, out)
    finish_runs(info["displacement_dirs"], bulk, _springs(bulk))
    signs = np.array([2.0 if site.specie.symbol == "Cd" else -2.0 for site in bulk])
    (out / "born_charges" / "vasprun.xml").write_text(
        _fake_lepsilon_vasprun(signs[:, None, None] * np.eye(3), 7.0 * np.eye(3)))
    return out


def write_request(path: Path, **fields) -> Path:
    request = {"schema_version": "1", "request_id": "test", "observables": ["ir"], **fields}
    path.write_text(json.dumps(request, indent=1))
    return path


def tree_state(root: Path) -> dict:
    """``{relative path: (size, mtime_ns)}`` of every file under ``root``."""
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(root.rglob("*")) if p.is_file()}


def strip_runs(directory: Path, keep: int) -> None:
    """Remove all but ``keep`` displacement outputs, and the LEPSILON output."""
    runs = sorted(directory.glob("phonon_displacements/disp-*/vasprun.xml"))
    for path in runs[keep:]:
        path.unlink()
    for path in (directory / "born_charges").glob("vasprun.xml"):
        path.unlink()


def copy(source: Path, destination: Path) -> Path:
    shutil.copytree(source, destination)
    return destination
