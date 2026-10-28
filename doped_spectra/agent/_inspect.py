"""``inspect``: what the supplied paths hold, read-only.

Reads only the paths a request names, and only their headers, manifests
and structures: no force set is parsed here, because Phonopy's parser
writes FORCE_SETS into the directory it reads (``ir.parse_force_sets``).
``tests/test_agent.py`` checks that inspection leaves every file as it was.
"""

from __future__ import annotations

import warnings
from pathlib import Path

from ._schema import Result, diagnostic

#: The setup defaults ``generate_ir_calculation`` uses, for counting the
#: statics of a calculation that does not exist yet.
_SETUP_DISTANCE, _SETUP_SYMPREC = 0.01, 1e-5


def _structure_record(structure) -> dict:
    from .._files import poscar_sha256

    return {"atoms": len(structure), "formula": structure.composition.formula,
            "volume_A3": float(structure.volume), "species": sorted({s.specie.symbol for s in structure}),
            "structure_sha256": poscar_sha256(structure),
            "fingerprint_note": "sha256 of pymatgen's POSCAR re-serialisation of the cell, computed here"}


def _layout(directory: Path) -> str | None:
    from .. import ir

    if ir.is_partial_hessian_directory(directory):
        return "partial_hessian"
    if (directory / "phonopy_disp.yaml").exists():
        return "finite_displacement"
    if ir.is_dfpt_directory(directory):
        return "dfpt"
    return None


def _born_output(directory: Path) -> Path | None:
    for name in ("vasprun.xml", "vasprun.xml.gz", "OUTCAR", "OUTCAR.gz"):
        if (directory / "born_charges" / name).exists():
            return directory / "born_charges" / name
    return None


def magnetic_state(run: dict) -> dict:
    """The spin treatment a run record (``_model_checks.run_charge_info``,
    or ``runs_charge_info`` over a force set) read from the headers: a
    donor or a model is valid for one charge *and* magnetic state, so both
    are recorded. ``moment`` is ``"fixed"`` (NUPDOWN >= 0), ``"free"``
    (NUPDOWN = -1) or ``"not recorded"``."""
    many = "runs" in run  # runs_charge_info: lists of the distinct values

    def values(key):
        if many:
            return list(run.get(key) or [])
        return [] if run.get(key) is None else [run[key]]

    ispin, nelect, nupdown, channels = (values(k) for k in ("ispin", "nelect", "nupdown", "spin_channels"))
    moment = "not recorded" if not nupdown else "fixed" if min(nupdown) >= 0 else "free"
    return {"ispin": ispin, "nelect": nelect, "nupdown": nupdown, "spin_channels": channels, "moment": moment,
            "source": run.get("source")}


def _manifest_provenance(directory: Path) -> dict | None:
    import yaml

    for name in ("partial_hessian.yaml", "ir_manifest.yaml"):
        path = directory / name
        if path.exists():
            data = yaml.safe_load(path.read_text()) or {}
            return data.get("provenance") or {}
    return None


def inspect_ir_dir(path, *, where: str) -> tuple[dict, list[dict]]:
    """``(record, diagnostics)`` for one IR calculation directory."""
    from .. import ir

    directory = Path(path)
    record: dict = {"path": str(directory), "exists": directory.is_dir()}
    found: list[dict] = []
    if not directory.is_dir():
        found.append(diagnostic("PATH_NOT_FOUND", f"{where}: {directory} does not exist", field=where,
                                remedy="check the path, or give structure= to plan a new calculation"))
        return record, found
    layout = _layout(directory)
    record["layout"] = layout
    if layout is None:
        found.append(diagnostic("UNRECOGNISED_IR_LAYOUT", f"{where}: {directory} has no partial_hessian.yaml, no "
                                "phonopy_disp.yaml and no VASP second derivatives", field=where,
                                remedy="point at a 'spec ir setup' root or a finished IBRION=5-8 run"))
        return record, found

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        structure = ir.mode_cell(directory)
    record["structure"] = _structure_record(structure)

    # Expected and finished force runs.
    if layout == "partial_hessian":
        import yaml

        data = yaml.safe_load((directory / "partial_hessian.yaml").read_text())
        runs = [directory / entry["dir"] for entry in data["displacements"]]
        provenance = data.get("provenance") or {}
        record["partial_hessian"] = {"displace_within_ang": provenance.get("displace_within_ang"),
                                     "displaced_atoms": len(provenance.get("displaced_atoms") or []),
                                     "defect_frac_coords": provenance.get("defect_frac_coords")}
        count_source = "partial_hessian.yaml (six statics per displaced atom)"
    elif layout == "finite_displacement":
        import yaml

        data = yaml.safe_load((directory / "phonopy_disp.yaml").read_text())
        expected = len(data.get("displacements") or [])
        runs = sorted((directory / "phonon_displacements").glob("disp-*"))
        if expected and len(runs) != expected:
            found.append(diagnostic("MISSING_DISPLACEMENT_OUTPUT", f"{where}: phonopy_disp.yaml lists {expected} "
                                    f"displacements and {len(runs)} disp-* directories exist", field=where))
        count_source = "phonopy_disp.yaml (symmetry-reduced displacements)"
    else:
        runs = [directory]
        count_source = "one IBRION=5-8 run"
    finished = [r for r in runs if any((r / n).exists() for n in ("vasprun.xml", "vasprun.xml.gz"))
                or (layout == "dfpt")]
    missing = [str(r) for r in runs if r not in finished]
    # Every missing directory, not a sample: plan hands this list on as the
    # directories to run, and a researcher runs what it lists.
    record["force_runs"] = {"expected": len(runs), "with_output": len(finished), "missing": missing,
                            "missing_count": len(missing), "count_source": count_source}
    if missing:
        found.append(diagnostic(
            "AWAITING_EXTERNAL_RESULTS" if len(missing) == len(runs) else "MISSING_DISPLACEMENT_OUTPUT",
            f"{where}: {len(missing)} of {len(runs)} force runs have no vasprun.xml (e.g. {missing[0]})",
            field=where, details={"missing": missing[:10]},
            remedy="run VASP in those directories; an input directory existing does not mean it ran"))

    born = _born_output(directory) if layout != "dfpt" else None
    record["born_charges"] = {"present": layout == "dfpt" or born is not None,
                              "file": str(born) if born else None,
                              "note": "LEPSILON in the IBRION run itself; checked at analysis" if layout == "dfpt" else None}
    if layout != "dfpt" and born is None:
        found.append(diagnostic("MISSING_BORN_CHARGES", f"{where}: no born_charges/vasprun.xml or OUTCAR",
                                field=where, remedy="run the born_charges/ LEPSILON calculation, or give born_from"))

    provenance = _manifest_provenance(directory)
    record["with_epsilon"] = None if provenance is None else bool(provenance.get("with_epsilon"))
    record["manifest"] = provenance is not None

    # The charge state of the force runs, every one of them (headers only).
    if finished:
        try:
            info = ir.calculation_charge_info(directory)
        except ValueError as exc:
            info = {"status": "conflicting", "charge": None, "detail": str(exc)}
            found.append(diagnostic("CONFLICTING_RUN_CHARGES", f"{where}: {exc}", field=where))
        record["run_charge"] = info
        if info.get("status") == "unreadable":
            found.append(diagnostic("UNREADABLE_CHARGE", f"{where}: {info.get('detail')}", field=where,
                                    severity="warning"))
    else:
        record["run_charge"] = {"status": "unknown", "charge": None, "detail": "no finished run to read"}
    if born is not None:
        from .._model_checks import run_charge_info

        record["born_charge_run"] = run_charge_info(born)
    if record["born_charges"]["present"]:
        record["born_charges"]["gap"] = ir.lepsilon_gap_info(born if born is not None else directory)
    record["magnetic_state"] = magnetic_state(record["run_charge"])
    return record, found, structure


def _resolve_charge(state: dict, record: dict, where: str) -> tuple[dict, list[dict]]:
    """The state's effective charge: supplied, read, both (checked), or unknown -- never assumed neutral."""
    supplied = state.get("charge")
    run = record.get("run_charge") or {}
    read = run.get("charge") if run.get("status") in ("neutral", "charged") else None
    found = []
    if supplied is not None and read is not None and supplied != read:
        found.append(diagnostic("CHARGE_CONFLICT", f"{where}: the request says q = {supplied:+d} "
                                f"({state.get('charge_source')}), the runs' NELECT says q = {read:+d}",
                                field=f"{where}.charge", remedy="fix the request or the runs; nothing is chosen"))
        return {"value": None, "status": "conflict", "supplied": supplied, "read": read}, found
    if supplied is not None:
        status = "supplied_and_confirmed" if read is not None else "supplied_unverified"
        return {"value": supplied, "status": status, "source": state.get("charge_source"),
                "runs": run.get("status")}, found
    if read is not None:
        return {"value": read, "status": "read_from_runs", "source": run.get("source")}, found
    found.append(diagnostic("UNKNOWN_CHARGE_STATE", f"{where}: no charge was supplied and the runs carry no "
                            "NELECT/ZVAL; it is unknown, not neutral", field=f"{where}.charge",
                            remedy="give charge and charge_source (e.g. from the doped DefectEntry)"))
    return {"value": None, "status": "unknown"}, found


def _donor(state_cell, donor_dir: Path, where: str) -> tuple[dict, list[dict]]:
    from pymatgen.core import Structure

    from .. import ir
    from .._model_checks import run_charge_info

    found = []
    record = {"path": str(donor_dir), "exists": donor_dir.is_dir()}
    if not donor_dir.is_dir():
        found.append(diagnostic("PATH_NOT_FOUND", f"{where}.born_from: {donor_dir} does not exist",
                                field=f"{where}.born_from"))
        return record, found
    born = _born_output(donor_dir)
    record["born_charges"] = str(born) if born else None
    if born is None:
        found.append(diagnostic("MISSING_BORN_CHARGES", f"{where}.born_from: {donor_dir} has no born_charges/ output",
                                field=f"{where}.born_from"))
    else:
        info = run_charge_info(born)
        record["charge"] = info
        record["magnetic_state"] = magnetic_state(info)
        if info["status"] == "charged":
            found.append(diagnostic("SCIENTIFIC_GUARD", f"{where}.born_from is itself charged (q = {info['charge']:+d}); "
                                    "a donor stands in for a neutral response", field=f"{where}.born_from",
                                    remedy="run the donor at the neutral electron count"))
        elif info["status"] != "neutral":
            found.append(diagnostic("DONOR_UNVERIFIED", f"{where}.born_from: the donor's electron count is "
                                    f"{info['status']}; its neutrality is recorded as unverified",
                                    field=f"{where}.born_from", severity="warning"))
        record["gap"], gap_found = _donor_gap(info, ir.lepsilon_gap_info(born), where)
        record["has_gap"] = {"gap": True, "no_gap": False}.get(record["gap"]["status"])
        found += gap_found
    poscar = donor_dir / "born_charges" / "POSCAR"
    if poscar.exists() and state_cell is not None:
        try:
            record["cell"] = ir.require_same_cell(state_cell, Structure.from_file(str(poscar)), "the state's cell",
                                                  "the donor", position_tolerance=float("inf"))
        except ValueError as exc:
            found.append(diagnostic("INCOMPATIBLE_DONOR_CELL", f"{where}.born_from: {exc}", field=f"{where}.born_from"))
    else:
        record["cell"] = "not checked here (no born_charges/POSCAR); checked at analysis"
    return record, found


def _donor_gap(charge: dict, gap: dict, where: str) -> tuple[dict, list[dict]]:
    """The donor's gap, as ``ir.gamma_point_ir_spectrum`` will judge it:
    half-integer spin channels or a partly filled band is no gap (filed as
    a missing input, so the state falls back to its frequencies); no
    occupations to read is unverified."""
    channels = charge.get("spin_channels")
    if channels and any(float(n) != int(n) for n in channels):
        gap = {**gap, "status": "no_gap", "detail": f"half-integer spin channels {channels}"}
        return gap, [diagnostic(
            "DONOR_NO_GAP", f"{where}.born_from runs NELECT = {charge['nelect']} at NUPDOWN = {charge['nupdown']}: "
            f"spin channels of {channels[0]} and {channels[1]} electrons, a partly filled band by construction",
            field=f"{where}.born_from", details={"spin_channels": channels},
            remedy="rerun the donor at a NUPDOWN of NELECT's parity (the neutral state's own), or use the "
                   "frequencies alone")]
    if gap["status"] == "no_gap":
        bands = ", ".join(f"spin {b['spin']} band {b['band']} at {b['occupation']:g}" for b in gap["partly_filled"][:3])
        return gap, [diagnostic(
            "DONOR_NO_GAP", f"{where}.born_from has no gap: {gap['partly_filled_count']} band(s) partly filled in "
            f"{gap['path']} ({bands}); Born charges are a linear response, which needs one",
            field=f"{where}.born_from", details={"partly_filled": gap["partly_filled"]},
            remedy="a donor at another NUPDOWN that has a gap, or the frequencies alone (no IR intensities)")]
    if gap["status"] == "unknown":
        return gap, [diagnostic(
            "DONOR_UNVERIFIED", f"{where}.born_from: whether the donor has a gap could not be checked "
            f"({gap['detail']}); recorded as unverified", field=f"{where}.born_from", severity="warning")]
    return gap, []


def planned_force_runs(structure, setup: dict) -> dict:
    """How many statics a setup would write, counted without writing any."""
    from .. import ir
    from ..geometry import sites_within

    if setup.get("displace_within_ang") is not None:
        atoms = sites_within(structure, setup["defect_frac_coords"], setup["displace_within_ang"])
        return {"statics": 6 * len(atoms), "displaced_atoms": len(atoms),
                "count_source": "six statics per atom within R (geometry.sites_within on the supplied structure)"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        phonon = ir._build_displacement_phonon(structure, _SETUP_DISTANCE, True, "auto", _SETUP_SYMPREC)
    return {"statics": len(phonon.supercells_with_displacements),
            "count_source": "Phonopy's symmetry-reduced displacements for this structure (in memory, nothing written)"}


def inspect_request(request: dict) -> Result:
    """The ``inspect`` operation on a validated request."""
    from pymatgen.core import Structure

    from .. import ir

    result = Result(operation="inspect", request_id=request["request_id"], scientific_validity="not_applicable")
    data: dict = {"reference": None, "defects": [], "mode_source": request["mode_source"]}
    reference_cell = None
    ref = request.get("reference") or {}
    if ref.get("ir_dir"):
        record, found, *rest = inspect_ir_dir(ref["ir_dir"], where="reference.ir_dir")
        reference_cell = rest[0] if rest else None
        result.extend(found)
        data["reference"] = record
    elif "ir" in request["observables"] or "raman" in request["observables"]:
        result.add(diagnostic("MISSING_REFERENCE", "no reference.ir_dir: the defect cannot be compared with the bulk",
                              field="reference.ir_dir", severity="warning",
                              remedy="give the bulk IR calculation of the same functional and settings"))

    mode = request["mode_source"]
    if mode["kind"] == "bulk_fill" and mode.get("bulk_fc"):
        bulk, found, *rest = inspect_ir_dir(mode["bulk_fc"], where="mode_source.bulk_fc")
        result.extend(found)
        data["bulk_fc"] = bulk
    for i, defect in enumerate(request["defects"]):
        states = []
        for j, state in enumerate(defect["states"]):
            where = f"defects[{i}].states[{j}]"
            entry: dict = {"charge_request": state.get("charge")}
            cell = None
            if state.get("ir_dir"):
                record, found, *rest = inspect_ir_dir(state["ir_dir"], where=f"{where}.ir_dir")
                cell = rest[0] if rest else None
                result.extend(found)
                entry["ir"] = record
                if "magnetic_state" in record:
                    entry["magnetic_state"] = record["magnetic_state"]
            elif state.get("structure"):
                path = Path(state["structure"])
                if not path.exists():
                    result.add(diagnostic("PATH_NOT_FOUND", f"{where}.structure: {path} does not exist",
                                          field=f"{where}.structure"))
                else:
                    cell = Structure.from_file(str(path))
                    entry["structure"] = _structure_record(cell)
                    entry["planned_force_runs"] = planned_force_runs(cell, state.get("setup") or {})
            effective, found = _resolve_charge(state, entry.get("ir") or {}, where)
            result.extend(found)
            entry["charge"] = effective
            if state.get("born_from"):
                donor, found = _donor(cell, Path(state["born_from"]), where)
                result.extend(found)
                entry["born_from"] = donor
            elif effective.get("value") not in (None, 0):
                result.add(diagnostic("CHARGED_CELL_OWN_BORN_CHARGES", f"{where}: a charged cell (q = "
                                      f"{effective['value']:+d}) with no born_from would use its own LEPSILON, whose "
                                      "response is ill defined", field=f"{where}.born_from", severity="warning",
                                      remedy="give born_from: the same cell run at the neutral electron count"))
            if cell is not None and reference_cell is not None:
                entry["reference_relation"] = _reference_relation(cell, reference_cell, mode, where, result)
            states.append(entry)
        data["defects"].append({"name": defect["name"], "states": states,
                                "concentration": defect["concentration"], "population": defect["population"]})
    result.data = data
    result.status = "blocked" if result.blocked else "complete"
    result.provenance = {"read_only": True, "paths_read": _paths(request)}
    _ = ir  # imported for the layout helpers above
    return result


def _reference_relation(cell, reference_cell, mode: dict, where: str, result: Result) -> dict:
    from ..hessian import supercell_matrix

    relation = {"volume_ratio": float(cell.volume / reference_cell.volume),
                "atoms": [len(cell), len(reference_cell)]}
    try:
        matrix = supercell_matrix(cell.lattice, reference_cell.lattice)
        relation["supercell_matrix"] = [[int(x) for x in row] for row in matrix]
    except ValueError as exc:
        relation["supercell_matrix"] = None
        if mode["kind"] == "bulk_fill":
            result.add(diagnostic("INCOMPATIBLE_REFERENCE_CELL", f"{where}: {exc}", field="mode_source.bulk_fc"))
    return relation


def _paths(request: dict) -> list[str]:
    paths = []
    for key in ("ir_dir", "with_epsilon_dir"):
        if (request.get("reference") or {}).get(key):
            paths.append(request["reference"][key])
    if request["mode_source"].get("bulk_fc"):
        paths.append(request["mode_source"]["bulk_fc"])
    for defect in request["defects"]:
        for state in defect["states"]:
            paths += [state[k] for k in ("ir_dir", "born_from", "structure") if state.get(k)]
    return paths
