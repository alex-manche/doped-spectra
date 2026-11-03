"""``analyse``: the package's own IR, Raman and sample code on completed data.

Nothing here computes a force constant, an intensity, a concentration or an
alignment: it calls ``ir.gamma_point_ir_spectrum``, ``atomic_raman.
atomic_raman_spectrum`` and ``sample.sample_from_file``, with the guards
they carry, and records what they returned. What is new is the bookkeeping:
staging, compact findings, artifacts with hashes, provenance.

Staging: Phonopy's force-set parser writes FORCE_SETS into the directory it
reads, so every calculation analysed is first copied (without WAVECAR, CHG*,
WAVEDER and similar bulky files the parse never reads) into
``<output>/staging/``. The source runs are not touched.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import shutil
import warnings
from pathlib import Path

import numpy as np

from ._schema import Result, diagnostic, to_json

_STAGING_IGNORE = shutil.ignore_patterns("WAVECAR*", "CHG", "CHGCAR*", "WAVEDER*", "PROCAR*", "DOSCAR*",
                                         "vaspout.h5", "LOCPOT*", "ELFCAR*", "AECCAR*", "FORCE_SETS")


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def require_new_output(output_dir: Path, operation: str) -> list[dict]:
    if output_dir.exists() and any(output_dir.iterdir()):
        return [diagnostic("OUTPUT_EXISTS", f"{output_dir} already holds files; {operation} never overwrites",
                           field="output_dir", remedy="give a new or empty directory")]
    return []


class _Recorder:
    """Collect the warnings the scientific code raises, as diagnostics,
    inside one call -- locally, never by changing global filters."""

    def __init__(self, result: Result, step: str):
        self.result, self.step = result, step

    def __enter__(self):
        self._context = warnings.catch_warnings(record=True)
        self.caught = self._context.__enter__()
        warnings.simplefilter("always")
        return self

    def __exit__(self, *exc):
        self._context.__exit__(*exc)
        seen = set()
        for w in self.caught:
            text = str(w.message)
            if text in seen or not issubclass(w.category, UserWarning):
                continue
            seen.add(text)
            self.result.add(diagnostic("LIBRARY_WARNING", text, severity="warning", step=self.step,
                                       blocks_interpretation=False, details={"category": w.category.__name__}))
        return False


class _Bundle:
    """Artifacts written under the output directory, each with an id and hash."""

    def __init__(self, root: Path):
        self.root = root
        self.items: list[dict] = []

    def spectrum(self, artifact_id: str, spectrum, relpath: str, description: str) -> dict:
        path = self.root / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(to_json({"positions": spectrum.positions, "intensities": spectrum.intensities,
                                 "kind": spectrum.kind, "units": spectrum.units, "is_stick": spectrum.is_stick,
                                 "labels": spectrum.labels, "metadata": spectrum.metadata}, indent=None))
        return self._add(artifact_id, relpath, "spectrum", description,
                         {"kind": spectrum.kind, "x_units": spectrum.units, "points": int(len(spectrum.positions)),
                          "intensity_units": (spectrum.metadata or {}).get("intensity_units")})

    def file(self, artifact_id: str, relpath: str, kind: str, description: str, extra: dict | None = None) -> dict:
        return self._add(artifact_id, relpath, kind, description, extra or {})

    def _add(self, artifact_id, relpath, kind, description, extra) -> dict:
        item = {"id": artifact_id, "path": relpath, "kind": kind, "description": description,
                "sha256": sha256_file(self.root / relpath), **extra}
        self.items.append(item)
        return item


def _stage(source: str, staging: Path, name: str) -> Path:
    destination = staging / name
    shutil.copytree(source, destination, ignore=_STAGING_IGNORE, symlinks=False)
    return destination


def _ir_summary(spectrum, reference=None, linewidth: float = 5.0) -> dict:
    positions = np.asarray(spectrum.positions, dtype=float)
    intensities = np.asarray(spectrum.intensities, dtype=float)
    order = np.argsort(intensities)[::-1][:5]
    summary = {"modes": int(len(positions)),
               "strongest": [{"frequency_cm1": float(positions[k]), "intensity_e2_per_amu": float(intensities[k])}
                             for k in order],
               "highest_frequency_cm1": float(positions.max()) if len(positions) else None,
               "total_intensity_e2_per_amu": float(intensities.sum())}
    if reference is not None and len(reference.positions):
        top = float(np.max(reference.positions))
        above = [(float(f), float(i)) for f, i in zip(positions, intensities) if f > top + linewidth]
        summary["above_reference_band"] = {
            "rule": f"frequency > the reference's highest mode ({top:.4g} cm^-1) + one linewidth ({linewidth:g} cm^-1)",
            "threshold_cm1": top + linewidth,
            "count": len(above),
            "modes": [{"frequency_cm1": f, "intensity_e2_per_amu": i} for f, i in sorted(above)[:10]]}
    return summary


def _model_objects(request: dict, trusted: dict):
    """The filler or provider the mode source asks for, loaded only from a
    known name or the trusted configuration (plan has already refused
    anything else)."""
    from ..backends.mlip import KNOWN_MODELS, load_model

    mode = request["mode_source"]
    if mode["kind"] in ("dft", "bulk_fill"):
        return None, None
    spec = mode["model"]
    target = trusted.get(spec, spec) if spec not in KNOWN_MODELS else spec
    calculator, record = load_model(target)
    record = {**record, "requested_as": spec}
    if mode["kind"] == "mlip_fill":
        from ..hessian import MLIPFiller

        return MLIPFiller(calculator, model=record), None
    from ..backends._providers import AseForceProvider

    provider = AseForceProvider(calculator, name=record.get("name"))
    provider.record = record
    return None, provider


def analyse_request(request: dict, plan: Result, output_dir, trusted: dict | None = None) -> Result:
    """The ``analyse`` operation: ``plan`` is ``plan_request``'s result."""
    from .. import ir, plotting
    from ..hessian import BulkFiller

    trusted = trusted or {}
    # Absolute from here on: the staged copies' paths are written into
    # inputs/defects.yaml, which resolves them against its own directory.
    output_dir = Path(output_dir).resolve()
    result = Result(operation="analyse", request_id=request["request_id"], scientific_validity="conditional")
    if "analyse" not in request["allowed_actions"]:
        result.add(diagnostic("ACTION_NOT_ALLOWED", "allowed_actions does not include 'analyse'",
                              field="allowed_actions", remedy="add 'analyse' to allowed_actions"))
        result.status = "blocked"
        return result
    result.extend(require_new_output(output_dir, "analyse"))
    result.extend(plan.errors + plan.missing_inputs + plan.warnings)
    if plan.status in ("blocked", "unsupported") or result.blocked:
        result.status = "blocked" if plan.status != "unsupported" else "unsupported"
        result.data = {"plan_status": plan.status}
        result.next_actions = plan.next_actions
        return result

    steps = {s["id"]: s for s in plan.data["steps"]}
    inspection = plan.data["inspection"]
    output_dir.mkdir(parents=True, exist_ok=True)
    staging = output_dir / "staging"
    bundle = _Bundle(output_dir)
    settings = request["settings"]
    linewidth = settings["ir_linewidth_cm1"]
    staged: dict[str, str] = {}

    def stage(source, name):
        if source not in staged:
            staged[source] = str(_stage(source, staging, name))
        return staged[source]

    mode = request["mode_source"]
    filler, provider = _model_objects(request, trusted)
    if mode["kind"] == "bulk_fill":
        filler = BulkFiller(stage(mode["bulk_fc"], "bulk_fc"), cutoff=mode.get("cutoff_ang"))

    data: dict = {"question": request.get("question"), "ir": {}, "raman": {}, "sample": None,
                  "not_analysed": []}
    reference = None
    ref = request.get("reference") or {}
    if ref.get("ir_dir"):
        with _Recorder(result, "reference"):
            try:
                reference = ir.gamma_point_ir_spectrum(stage(ref["ir_dir"], "reference"),
                                                       drop_below_cm1=settings["drop_below_cm1"])
            except (ValueError, FileNotFoundError) as exc:
                result.add(diagnostic("SCIENTIFIC_GUARD", f"reference IR: {exc}", step="reference",
                                      blocks_interpretation=True))
        if reference is not None:
            bundle.spectrum("A-ir-reference", reference, "spectra/ir_reference.json",
                            "IR stick spectrum of the reference (bulk) cell, |Z*.X|^2 per mode, e^2/amu")
            data["ir"]["reference"] = _ir_summary(reference)

    from ._plan import state_label

    findings = []
    spectra = {}
    shared = _shared_calculations(request, inspection)
    for i, defect in enumerate(request["defects"]):
        for j, state in enumerate(defect["states"]):
            seen = inspection["defects"][i]["states"][j]
            label = state_label(defect["name"], seen, j)
            step = steps.get(f"analyse_ir_{label}")
            modes_step = steps.get(f"analyse_modes_{label}")
            if modes_step is not None and "ir" in request["observables"]:
                directory = stage(state["ir_dir"], f"ir_{label}")
                because = modes_step["parameters"]["intensities_missing_because"]
                data["not_analysed"].append({"state": label, "reason": f"no IR intensities ({because}); mode "
                                             "frequencies only, under data.modes"})
                _modes(result, data, bundle, findings, label, defect["name"], directory,
                       _mode_kwargs(ir, directory, filler, provider), seen, settings, because, shared.get((i, j)))
                continue
            if step is None or step["status"] != "ready" or "ir" not in request["observables"]:
                data["not_analysed"].append({"state": label, "reason": "inputs incomplete" if step else "not requested"})
                continue
            directory = stage(state["ir_dir"], f"ir_{label}")
            kwargs = {"drop_below_cm1": settings["drop_below_cm1"], "born_from": state.get("born_from"),
                      **_mode_kwargs(ir, directory, filler, provider)}
            with _Recorder(result, f"analyse_ir_{label}"):
                try:
                    spectrum = ir.gamma_point_ir_spectrum(directory, **kwargs)
                except (ValueError, FileNotFoundError) as exc:
                    result.add(diagnostic("SCIENTIFIC_GUARD", f"{label}: {exc}", step=f"analyse_ir_{label}",
                                          remedy="the package's own check refused this calculation; nothing was "
                                                 "switched to another method"))
                    data["not_analysed"].append({"state": label, "reason": "refused by a scientific check"})
                    continue
            spectra[label] = spectrum
            artifact = bundle.spectrum(f"A-ir-{label}", spectrum, f"spectra/ir_{label}.json",
                                       f"IR stick spectrum of {defect['name']} ({label}), e^2/amu")
            summary = _ir_summary(spectrum, reference, linewidth)
            md = spectrum.metadata
            summary["mode_source"] = md.get("mode_source")
            summary["born_charges_from"] = md.get("born_from", "the cell's own LEPSILON")
            summary["charge"] = seen["charge"]
            summary["magnetic_state"] = seen.get("magnetic_state")
            if state.get("born_from"):
                summary["born_from_magnetic_state"] = (seen.get("born_from") or {}).get("magnetic_state")
            summary["diagnostics"] = {k: md[k] for k in ("born_charge_sum", "born_charges_gap", "eps_ion_check",
                                                         "born_from_charge", "born_response") if k in md}
            summary.update(_mode_source_summary(md))
            if shared.get((i, j)):
                summary["shared_calculation"] = shared[(i, j)]
            try:
                weights = _line_weights(ir, directory, spectrum, _mode_kwargs(ir, directory, filler, provider),
                                        settings["drop_below_cm1"])
            except (ValueError, FileNotFoundError):
                weights = None  # the IR pass took the same route and passed; recorded as not measured
            if weights is not None:
                order = np.argsort(weights["shares"])[::-1][:5]
                spread = float(np.ptp(weights["shares"])) if len(weights["shares"]) else 0.0
                summary["defect_weight"] = {
                    # Whether the weights tell the modes apart: in a clamped
                    # Hessian whose moving atoms are all the defect's, every
                    # mode lies wholly on them.
                    "informative": spread > _INFORMATIVE_SPREAD,
                    **{k: weights[k] for k in ("atoms", "species", "distances_ang", "where", "rule", "shares")},
                    "positions": np.asarray(spectrum.positions, dtype=float).tolist(),
                    "intensities": weights["intensities"],
                    "largest": [{"frequency_cm1": float(spectrum.positions[k]), "share": float(weights["shares"][k]),
                                 "intensity_e2_per_amu": float(weights["intensities"][k])} for k in order]}
            data["ir"][label] = summary
            figure = output_dir / "figures" / f"ir_{label}.png"
            figure.parent.mkdir(parents=True, exist_ok=True)
            if reference is not None:
                plotting.plot_comparison({"reference (bulk cell)": reference, f"{defect['name']} ({label})": spectrum},
                                         fwhm=linewidth, normalise=True, filename=str(figure))
                caption = (f"IR of {defect['name']} ({label}) against the reference cell: Lorentzian FWHM {linewidth:g} "
                           "cm^-1, each trace normalised to its own maximum (shapes, not sizes). Supercell spectra, "
                           "not a sample.")
            else:
                plotting.plot_comparison({f"{defect['name']} ({label})": spectrum}, fwhm=linewidth, normalise=True,
                                         filename=str(figure))
                caption = f"IR of {defect['name']} ({label}), FWHM {linewidth:g} cm^-1, normalised; no reference."
            figure_artifact = bundle.file(f"A-fig-ir-{label}", f"figures/ir_{label}.png", "figure", caption)
            findings.extend(_ir_findings(label, defect["name"], summary, artifact, figure_artifact, data["ir"].get("reference")))
            if "raman" in request["observables"]:
                _raman(request, result, data, bundle, findings, label, directory, filler, steps, staged, seen)

    if "ir" in request["observables"] and steps.get("sample_ir", {}).get("status") == "ready" and reference is not None:
        if provider is not None:
            result.add(diagnostic("UNSUPPORTED_COMBINATION", "a sample spectrum from whole-cell model modes is not "
                                  "implemented (spec sample refuses --backend nep: one model per charge state)",
                                  step="sample_ir", severity="warning", blocks_interpretation=False))
        else:
            _sample(request, inspection, result, data, bundle, findings, staged, filler, output_dir, plotting)
    elif "ir" in request["observables"]:
        data["not_analysed"].append({"state": "sample", "reason": steps.get("sample_ir", {}).get("status",
                                                                                           "no reference")})

    findings.extend(_recommendations(request, data))
    result.add(diagnostic("UNCERTAINTY_NOT_QUANTIFIED", "no convergence study (displacement, region radius, cutoff, "
                          "supercell) or uncertainty is attached to these numbers; none is invented",
                          severity="info", blocks_interpretation=False))
    result.findings = findings
    result.data = data
    result.artifacts = bundle.items
    expected = [s for s in plan.data["steps"] if s["kind"] == "local_analysis" and s["id"] != "model_force_constants"]
    done = ({f"analyse_ir_{k}" for k in data["ir"] if k != "reference"} | {f"analyse_raman_{k}" for k in data["raman"]}
            | {f"analyse_modes_{k}" for k in data.get("modes", {})})
    if data["sample"]:
        done.add("sample_ir")
    if not done:
        result.status = "blocked" if result.blocked else "partial"
    elif all(s["id"] in done for s in expected) and not result.blocked:
        result.status = "complete"
    else:
        result.status = "partial"
    # Only a spectrum that used a charged cell's own LEPSILON rests on it;
    # frequencies without intensities use no Born charges at all.
    own_charged = any(label != "reference" and (summary.get("charge") or {}).get("value") not in (None, 0)
                      and summary.get("born_charges_from") == "the cell's own LEPSILON"
                      for label, summary in data["ir"].items())
    if mode["kind"] in ("mlip_fill", "whole_cell_model") or own_charged:
        result.scientific_validity = "unvalidated"
    result.provenance = _provenance(request, plan, staged)
    request_copy = output_dir / "request.json"
    request_copy.write_text(to_json({k: v for k, v in request.items() if not k.startswith("_")}))
    result.provenance["reproduce"] = (f"spec agent analyse --request {request_copy} --output-dir NEW_DIR --json "
                                      "(the request with its defaults resolved; paths are absolute)")
    result.next_actions = [{"action": f"spec agent report --result {output_dir / 'result.json'} --output-dir REPORT --json",
                            "why": "render the researcher summary from this saved result"}] + [
        {"action": f["statement"], "why": f"recommendation {f['id']}"} for f in findings
        if f["type"] == "recommendation"] + [
        a for a in plan.next_actions if not a["action"].startswith("spec agent analyse")]
    (output_dir / "result.json").write_text(to_json(result.as_dict()))
    return result


def _mode_kwargs(ir, directory, filler, provider) -> dict:
    """Where the modes of ``directory`` come from, as ``ir.gamma_modes``
    and ``ir.gamma_point_ir_spectrum`` both take it."""
    if provider is not None:
        return {"backend": "nep", "provider": provider}
    if ir.is_partial_hessian_directory(directory):
        return {"fill": filler}
    return {}


def _mode_source_summary(md: dict) -> dict:
    """The hybrid, partial-Hessian and model records of a mode source."""
    out = {}
    if "hybrid_hessian" in md:
        hybrid = md["hybrid_hessian"]
        out["hybrid"] = {"filler": hybrid["filler"], "displace_within_ang": hybrid["displace_within_ang"],
                         "displaced_atoms": len(hybrid["displaced_atoms"]),
                         "cutoff_ang": hybrid.get("cutoff_ang"), "pairs_zeroed": hybrid.get("pairs_zeroed"),
                         "acoustic_cm1": hybrid.get("acoustic_cm1"),
                         "acoustic_sum_rule": hybrid.get("acoustic_sum_rule"), "note": hybrid.get("note")}
    if "partial_hessian" in md:
        out["partial"] = {"note": md["partial_hessian"]["note"]}
    if md.get("backend", "vasp") != "vasp":
        record = md[md["backend"]]
        out["model"] = {k: record.get(k) for k in ("model", "validated", "validation_status", "charge_check",
                                                   "raw", "reciprocity_check", "n_force_calls_total")}
    return out


#: An atom this close to a defect's recorded site is the defect's own atom
#: (a substitution or an interstitial). With none there, the site is a
#: vacancy, and the defect's atoms are its neighbours: every atom within
#: this factor of the nearest one's distance (v_Cd(0) in CdTe: the four Te
#: at 2.10 to 2.57 A, the next atoms past 4 A).
_SITE_ATOM_TOLERANCE_ANG = 0.5
_VACANCY_SHELL_FACTOR = 1.5

#: Below this spread (largest minus smallest share) the weights on the
#: defect do not tell its modes apart, and no mode is called localised.
_INFORMATIVE_SPREAD = 0.01


def _defect_site(md: dict) -> list | None:
    """The defect position a mode source records (a ``displace_within``
    calculation's), or ``None``."""
    return (md.get("partial_hessian") or md.get("hybrid_hessian") or {}).get("defect_frac_coords")


def _defect_weights(directory, eigendisplacements, md) -> dict | None:
    """Each mode's weight on the defect, ``m |u|^2`` on its atoms over the
    whole mode (``phonons.localization_ratio`` of the mass-weighted
    eigenvector): the atom on the recorded defect site, or for a vacancy
    the atoms around the empty site. ``None`` when no site is recorded."""
    from collections import Counter

    from ..ir import mode_cell
    from ..phonons import localization_ratio, pmg_to_phonopy

    site = _defect_site(md)
    if site is None:
        return None
    structure = mode_cell(directory)
    distances = structure.lattice.get_all_distances([site], structure.frac_coords)[0]
    nearest = int(np.argmin(distances))
    if distances[nearest] <= _SITE_ATOM_TOLERANCE_ANG:
        atoms = [nearest]
        where = f"the {structure[nearest].specie.symbol} at the defect site (atom {nearest})"
        rule = "the atom on the defect's recorded site"
    else:
        atoms = sorted(np.flatnonzero(distances <= _VACANCY_SHELL_FACTOR * distances[nearest]).tolist(),
                       key=lambda i: distances[i])
        counts = Counter(structure[i].specie.symbol for i in atoms)
        where = ("the " + " and ".join(f"{n} {el}" for el, n in counts.items()) + " around the empty site (atoms "
                 + ", ".join(str(i) for i in atoms) + ")")
        rule = (f"no atom on the recorded site (a vacancy), so its neighbours: every atom within "
                f"{_VACANCY_SHELL_FACTOR:g} x the nearest one's distance ({distances[nearest]:.2f} A)")
    root_mass = np.sqrt(np.asarray(pmg_to_phonopy(structure).masses))[:, None]
    return {"atoms": atoms, "species": [structure[i].specie.symbol for i in atoms],
            "distances_ang": [round(float(distances[i]), 3) for i in atoms], "where": where,
            "rule": rule + "; each mode's weight m|u|^2 on these atoms, over the whole mode",
            "shares": [localization_ratio(e * root_mass, atoms) for e in eigendisplacements]}


def _line_weights(ir, directory, spectrum, mode_kwargs, cut) -> dict | None:
    """The defect weight of each line of an IR spectrum. A spectrum keeps no
    eigenvectors, so the modes are taken again from ``ir.gamma_modes`` on
    the same calculation, whose frequencies must be the spectrum's lines;
    only where a defect site is recorded. The warnings of that second pass
    are the IR pass's own, already recorded."""
    if _defect_site(spectrum.metadata) is None:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        freqs, eigendisplacements, md = ir.gamma_modes(directory, **mode_kwargs)
    freqs = np.asarray(freqs, dtype=float)
    mask = freqs > cut
    if not np.allclose(freqs[mask], spectrum.positions, atol=1e-6):
        return None
    weights = _defect_weights(directory, np.asarray(eigendisplacements)[mask], md)
    if weights is not None:
        weights["intensities"] = np.asarray(spectrum.intensities, dtype=float).tolist()
    return weights


def _modes(result, data, bundle, findings, label, name, directory, kwargs, seen, settings, because,
           shared=None) -> None:
    """Frequencies without intensities, for a state whose force runs are
    complete and which has no usable Born charges (``because`` says why):
    the modes need forces alone."""
    from .. import ir

    with _Recorder(result, f"analyse_modes_{label}"):
        try:
            freqs, eigendisplacements, md = ir.gamma_modes(directory, **kwargs)
        except (ValueError, FileNotFoundError) as exc:
            result.add(diagnostic("SCIENTIFIC_GUARD", f"{label}: {exc}", step=f"analyse_modes_{label}",
                                  remedy="the package's own check refused this calculation; nothing was "
                                         "switched to another method"))
            data["not_analysed"].append({"state": f"modes {label}", "reason": "refused by a scientific check"})
            return
    order = np.argsort(freqs)
    freqs = np.asarray(freqs, dtype=float)[order]
    site = _defect_weights(directory, np.asarray(eigendisplacements)[order], md)
    cut = settings["drop_below_cm1"]
    keep = freqs > cut
    kept, imaginary = freqs[keep], freqs[freqs < -cut]
    path = bundle.root / "modes" / f"modes_{label}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_json({"frequencies_cm1": freqs, "units": "cm^-1, imaginary as negative",
                             "defect_site_share": site and site["shares"], "intensities": None,
                             "metadata": md}, indent=None))
    artifact = bundle.file(f"A-modes-{label}", f"modes/modes_{label}.json", "modes",
                           f"Gamma-point mode frequencies of {name} ({label}), cm^-1; no intensities",
                           {"x_units": "cm^-1", "points": int(len(freqs))})
    summary = {"mode_source": md.get("mode_source"), "modes": int(len(kept)), "drop_below_cm1": cut,
               "frequencies_cm1": kept.tolist(), "imaginary_cm1": imaginary.tolist(),
               "near_zero": int(len(freqs) - len(kept) - len(imaginary)), "charge": seen["charge"],
               "intensities": None, "intensities_missing_because": because,
               "magnetic_state": seen.get("magnetic_state"), "defect_site": None, **_mode_source_summary(md)}
    largest = []
    if site is not None:
        shares = np.asarray(site["shares"])[keep]
        largest = [{"frequency_cm1": float(kept[k]), "share": float(shares[k])} for k in np.argsort(shares)[::-1][:3]]
        summary["defect_site"] = {**{k: site[k] for k in ("atoms", "species", "distances_ang", "where", "rule")},
                                  "shares": shares.tolist(), "largest": largest}
    data.setdefault("modes", {})[label] = summary
    text = (f"{name} ({label}): {summary['modes']} Gamma-point modes above {cut:g} cm^-1 from the "
            f"{str(summary['mode_source']).replace('_', ' ')}"
            + (f", from {kept[0]:.1f} to {kept[-1]:.1f} cm^-1" if len(kept) else "")
            + (f"; {len(imaginary)} imaginary" if len(imaginary) else "") + ".")
    if largest:
        text += (f" The modes with most weight on {site['where']}: "
                 + ", ".join(f"{m['frequency_cm1']:.1f} cm^-1 ({100 * m['share']:.0f}%)" for m in largest) + ".")
    text += f" No IR intensities ({because})."
    limitations = ["frequencies only: which modes are IR active, and how strongly, needs Born charges",
                   *_mode_limitations(summary, shared),
                   "harmonic, Gamma point", "convergence in displacement and supercell not quantified"]
    if largest:
        limitations.insert(1, "the weight on the defect's atoms says where a mode lives, not whether an "
                              "experiment sees it")
    findings.append({"id": f"F-modes-{label}-frequencies", "type": "observation", "statement": text,
                     "metric": {"modes": summary["modes"], "range_cm1": [float(kept[0]), float(kept[-1])] if len(kept)
                                else None, "imaginary_cm1": summary["imaginary_cm1"], "defect_site_largest": largest},
                     "units": "cm^-1; share is a fraction of the mode", "evidence": [artifact["id"]],
                     "limitations": limitations})


def _recommendations(request: dict, data: dict) -> list[dict]:
    """What to calculate or measure next, from rules on the result itself."""
    out = []
    # Only where the weight on the defect was not measured, or cannot tell
    # the modes apart: then it is the next thing to check.
    local = [label for label, s in data["ir"].items()
             if (s.get("above_reference_band") or {}).get("count")
             and not (s.get("defect_weight") or {}).get("informative")]
    if local:
        clamped = any("partial" in data["ir"][label] for label in local)
        out.append({"id": "F-next-localisation", "type": "recommendation",
                    "statement": f"Check how localised the mode(s) above the host band are ({', '.join(local)}) before "
                                 "comparing with a measured line" + (
                                     ": describe the atoms outside R (mode_source bulk_fill or mlip_fill), since a "
                                     "clamped Hessian moves only the atoms near the defect." if clamped else
                                     ", with phonons.localization_ratio on the defect's atoms."),
                    "metric": None, "units": None, "evidence": [f"A-ir-{label}" for label in local], "limitations": []})
    if data["sample"] and data["sample"]["detection_limit_relative"] is None:
        out.append({"id": "F-next-detection-limit", "type": "recommendation",
                    "statement": "Supply the measurement's detection limit (settings.detection_limit_relative) to "
                                 "decide whether the predicted change is visible.",
                    "metric": None, "units": None, "evidence": ["A-sample-ir"], "limitations": []})
    if any(s.get("hybrid") for k, s in data["ir"].items() if k != "reference"):
        out.append({"id": "F-next-convergence", "type": "recommendation",
                    "statement": "Converge the hybrid region radius and bulk cutoff on the defect lines "
                                 "(docs/validation_protocols.md, P4) before quoting frequencies to better than a "
                                 "few cm^-1.", "metric": None, "units": None, "evidence": [], "limitations": []})
    if request["mode_source"]["kind"] in ("mlip_fill", "whole_cell_model"):
        out.append({"id": "F-next-validate-model", "type": "recommendation",
                    "statement": "Validate the model on held-out DFT of this cell and charge state "
                                 "('spec ir mlip-validate') before relying on its modes.",
                    "metric": None, "units": None, "evidence": [], "limitations": []})
    return out


def _charge_text(q) -> str:
    return "0" if q == 0 else f"{q:+d}" if isinstance(q, int) else str(q)


def _shared_calculations(request: dict, inspection: dict) -> dict:
    """``{(defect, state): text}`` for a state whose force runs are another
    charge state's calculation: one cell for both, so its frequencies are
    that cell's, not those of a cell relaxed at its own charge."""
    out = {}
    for i, defect in enumerate(request["defects"]):
        by_dir: dict = {}
        for j, state in enumerate(defect["states"]):
            if state.get("ir_dir"):
                by_dir.setdefault(str(Path(state["ir_dir"]).resolve()), []).append(j)
        for path, states in by_dir.items():
            for j in states:
                q = inspection["defects"][i]["states"][j]["charge"].get("value")
                others = sorted({inspection["defects"][i]["states"][k]["charge"].get("value") for k in states
                                 if k != j} - {q}, key=str)
                if others:
                    out[(i, j)] = (f"the force runs are the same calculation as q = "
                                   f"{', '.join(_charge_text(o) for o in others)}'s: one cell for both charge "
                                   "states, so these are that cell's modes, not those of a cell relaxed at this charge")
    return out


def _mode_limitations(summary: dict, shared: str | None = None) -> list[str]:
    """What the mode source does to the frequencies, for every finding
    built on them."""
    out = []
    if "partial" in summary:
        out.append(summary["partial"]["note"] + "; holding the outer atoms fixed raises the frequencies (each "
                   "clamped mode lies at or above its counterpart in the whole cell, by eigenvalue interlacing)")
    if (summary.get("hybrid") or {}).get("note"):
        out.append(summary["hybrid"]["note"])
    if shared:
        out.append(shared)
    return out


def _intensity_limitations(summary: dict) -> list[str]:
    """What the Born charges do to the intensities."""
    from ..ir import _BORN_SUM_WARN_E

    out = []
    if summary.get("born_charges_from") not in (None, "the cell's own LEPSILON"):
        out.append("Born charges from a neutral-count donor (born_from): use these intensities to identify which "
                   "lines appear and which are active, not to quote intensity ratios between defect lines")
    elif (summary.get("charge") or {}).get("value") not in (None, 0):
        out.append("Born charges from this charged cell's own LEPSILON, whose response is ill defined: the "
                   "intensities are unvalidated")
    diagnostics = summary.get("diagnostics") or {}
    total = diagnostics.get("born_charge_sum")
    if total is not None and abs(total) > _BORN_SUM_WARN_E:
        out.append(f"the Born charges sum to {total:+.2f} e, not 0 (the acoustic sum rule): the LEPSILON run they "
                   "came from looks charged or unconverged, so the intensities are not reliable")
    if (diagnostics.get("born_charges_gap") or {}).get("status") == "no_gap":
        out.append("the LEPSILON run the Born charges came from has no gap (a band partly filled), so they are not "
                   "a dielectric response")
    return out


def _inherited_limitations(data: dict) -> list[str]:
    """The sample sums its states' spectra, and inherits what limits them:
    their Born charges first (the signal is an intensity), then their
    forces."""
    states = [(label, summary) for label, summary in data["ir"].items() if label != "reference"]
    return ([f"{label}: {text}" for label, summary in states for text in _intensity_limitations(summary)]
            + [f"{label}: {summary['shared_calculation']}" for label, summary in states
               if summary.get("shared_calculation")])


def _ir_findings(label, name, summary, artifact, figure, reference) -> list[dict]:
    out = []
    modes_limits = _mode_limitations(summary, summary.get("shared_calculation"))
    strongest = summary["strongest"][0] if summary["strongest"] else None
    if strongest:
        text = (f"{name} ({label}): {summary['modes']} IR modes above the cut; the strongest at "
                f"{strongest['frequency_cm1']:.1f} cm^-1 ({strongest['intensity_e2_per_amu']:.3g} e^2/amu)")
        if reference and reference["strongest"]:
            r = reference["strongest"][0]
            text += f", against the reference's strongest at {r['frequency_cm1']:.1f} cm^-1"
        out.append({"id": f"F-ir-{label}-lines", "type": "observation", "statement": text + ".",
                    "metric": {"modes": summary["modes"], "strongest": summary["strongest"][:3]},
                    "units": "cm^-1; intensity |Z*.X|^2 in e^2/amu, absolute per supercell (not a sample)",
                    "evidence": [artifact["id"], figure["id"]],
                    "limitations": [*_intensity_limitations(summary), *modes_limits,
                                    "harmonic, Gamma point, bare TO modes (no LO-TO splitting)",
                                    "convergence in displacement and supercell not quantified"]})
    above = summary.get("above_reference_band")
    weight = summary.get("defect_weight")
    if above is not None:
        statement = (f"{above['count']} mode(s) of {name} ({label}) lie above the reference's band (rule: {above['rule']})"
                     + ("." if above["count"] else ": no local mode above the host band."))
        if weight and weight["informative"] and above["count"]:
            shares = [x for f, x in zip(weight["positions"], weight["shares"]) if f > above["threshold_cm1"]]
            statement += (f" They carry {', '.join(f'{100 * x:.1f} %' for x in shares)} of their weight on "
                          f"{weight['where']}.")
        out.append({"id": f"F-ir-{label}-above-band", "type": "observation", "statement": statement,
                    "metric": above, "units": "cm^-1", "evidence": [artifact["id"]],
                    "limitations": [("above the band is not the same as localised: the weight on the defect is "
                                     f"measured in F-ir-{label}-defect-modes") if weight and weight["informative"] else
                                    ("above the band is not the same as localised, and in this calculation the weight "
                                     f"on the defect cannot tell the modes apart (F-ir-{label}-defect-modes)")
                                    if weight else
                                    ("above the band is not the same as localised, and no defect site is recorded "
                                     "for this calculation, so localisation is not measured"), *modes_limits]})
    if weight and not weight["informative"]:
        low = min(weight["shares"]) if weight["shares"] else 0.0
        out.append({"id": f"F-ir-{label}-defect-modes", "type": "observation",
                    "statement": (f"Every IR mode of {name} ({label}) lies wholly on {weight['where']}: they are the "
                                  "only atoms that move in this calculation, so the weight cannot single out a defect "
                                  "mode." if low > 0.99 else
                                  f"Every IR mode of {name} ({label}) has about the same weight on {weight['where']} "
                                  f"({100 * low:.0f} %), so the weight cannot single out a defect mode."),
                    "metric": {"atoms": weight["atoms"], "rule": weight["rule"], "smallest_share": low},
                    "units": "share is a fraction of the mode", "evidence": [artifact["id"]],
                    "limitations": [weight["rule"], *modes_limits]})
    elif weight:
        band = above["threshold_cm1"] if above is not None else None
        lines = weight["largest"][:3]
        dark = 1e-6 * max(weight["intensities"], default=0.0)  # below a millionth of the strongest line

        def where(f):
            return "" if band is None else ", above the host band" if f > band else ", inside the host band"

        def seen(m):
            intensity = m["intensity_e2_per_amu"]
            return "IR dark" if intensity <= dark else f"{intensity:.3g} e^2/amu"

        out.append({"id": f"F-ir-{label}-defect-modes", "type": "observation",
                    "statement": f"The IR modes of {name} ({label}) with most weight on {weight['where']}: "
                                 + ", ".join(f"{m['frequency_cm1']:.1f} cm^-1 ({100 * m['share']:.0f} %, "
                                             f"{seen(m)}{where(m['frequency_cm1'])})" for m in lines) + ".",
                    "metric": {"largest": weight["largest"], "atoms": weight["atoms"], "rule": weight["rule"]},
                    "units": "cm^-1; share is a fraction of the mode; intensity e^2/amu", "evidence": [artifact["id"]],
                    "limitations": [weight["rule"], "the weight on the defect says where a mode lives; the intensity "
                                    "says whether IR sees it", *modes_limits, *_intensity_limitations(summary)]})
        top = lines[0]
        out.append({"id": f"F-ir-{label}-local-hypothesis", "type": "hypothesis",
                    "statement": f"{top['frequency_cm1']:.1f} cm^-1, with {100 * top['share']:.0f} % of its weight on "
                                 f"{weight['where']}, is the mode most localised on {name}"
                                 + (" (inside the host band, where the host absorbs too)"
                                    if band is not None and top["frequency_cm1"] <= band else "")
                                 + "; a measured line near it is a candidate, to be confirmed (isotope or concentration "
                                   "dependence) before it is attributed, and one matching line is not a unique "
                                   "identification.",
                    "metric": top, "units": "cm^-1", "evidence": [artifact["id"]], "limitations": modes_limits})
    return out


def _raman(request, result, data, bundle, findings, label, directory, filler, steps, staged, seen) -> None:
    from .. import atomic_raman, ir

    step = steps.get(f"analyse_raman_{label}")
    if step is None or step["status"] != "ready":
        data["not_analysed"].append({"state": f"raman {label}", "reason": "no dielectric derivatives (see plan)"})
        return
    bulk = None
    if step["parameters"].get("bulk_tensors"):
        bulk = staged.get(request["reference"]["ir_dir"])
    with _Recorder(result, step["id"]):
        try:
            spectrum = atomic_raman.atomic_raman_spectrum(directory, fill=filler if ir.is_partial_hessian_directory(directory) else None,
                                                          bulk_tensors=bulk)
        except (ValueError, FileNotFoundError) as exc:
            result.add(diagnostic("SCIENTIFIC_GUARD", f"Raman {label}: {exc}", step=step["id"]))
            return
    artifact = bundle.spectrum(f"A-raman-{label}", spectrum, f"spectra/raman_{label}.json",
                               f"Raman activities of {label} from atomic Raman tensors (relative units)")
    positions, activity = np.asarray(spectrum.positions), np.asarray(spectrum.intensities)
    order = np.argsort(activity)[::-1][:3]
    md = spectrum.metadata
    data["raman"][label] = {"modes": int(len(positions)), "route": md.get("raman_route"),
                            "strongest": [{"frequency_cm1": float(positions[k]), "activity": float(activity[k])}
                                          for k in order],
                            "sum_rule": md.get("sum_rule"), "reused": {
                                "modes": "from the IR displacement runs (the same force constants)",
                                "dielectric_derivatives": "from the same runs' eps (set up --with-epsilon)"}}
    findings.append({"id": f"F-raman-{label}-lines", "type": "observation",
                     "statement": f"Raman of {label}: {len(positions)} modes from the IR runs' own atomic Raman "
                                  f"tensors; the strongest activity at {positions[order[0]]:.1f} cm^-1." if len(order) else
                                  f"Raman of {label}: no mode passed the filter.",
                     "metric": data["raman"][label]["strongest"], "units": "cm^-1; activity in relative units",
                     "evidence": [artifact["id"]],
                     "limitations": ["activities, not absolute cross-sections (no laser frequency or resonance)",
                                     "finite-difference eps noise recorded in the spectrum metadata"]})


def _sample(request, inspection, result, data, bundle, findings, staged, filler, output_dir, plotting) -> None:
    import yaml

    from .. import sample
    from ..defects_file import DefectsFileError, read_defects_file

    defects, fermi = {}, None
    for defect, seen_defect in zip(request["defects"], inspection["defects"]):
        dirs, donors = {}, {}
        for state, seen in zip(defect["states"], seen_defect["states"]):
            q = int(seen["charge"]["value"])
            dirs[q] = staged[state["ir_dir"]]
            if state.get("born_from"):
                donors[q] = state["born_from"]
        entry = {"concentration": defect["concentration"]["value"], "dirs": dirs}
        if donors:
            entry["born_from"] = donors
        population = defect["population"]
        if population["kind"] == "single_charge_state":
            entry["dark_charge"] = population["charge"]
        else:
            entry["transition_levels"] = population["levels_eV"]
            fermi = population["fermi_level_eV"]
        defects[defect["name"]] = entry
    content = {"defects": defects}
    if fermi is not None:
        content["dark_fermi_level"] = fermi
    inputs = output_dir / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    path = inputs / "defects.yaml"
    path.write_text(yaml.safe_dump(content, sort_keys=False))
    bundle.file("A-defects-file", "inputs/defects.yaml", "input", "the spec sample defects file this analysis used")
    settings = request["settings"]
    with _Recorder(result, "sample_ir"):
        try:
            file = read_defects_file(path, defect_keys=sample.SAMPLE_DEFECT_KEYS, top_level_keys=sample.SAMPLE_TOP_LEVEL_KEYS)
            mixed = sample.sample_from_file("ir", staged[request["reference"]["ir_dir"]], file,
                                            temperature=request["temperature_K"], max_dropped=settings["max_dropped"],
                                            options={"linewidth_cm1": settings["ir_linewidth_cm1"], "fill": filler,
                                                     "perturbed_radius": None, "refractive_index": None})
            table = sample.visibility_table(mixed, detection_limit=settings["detection_limit_relative"])
        except (ValueError, DefectsFileError, FileNotFoundError) as exc:
            result.add(diagnostic("SCIENTIFIC_GUARD", f"sample: {exc}", step="sample_ir"))
            data["not_analysed"].append({"state": "sample", "reason": "refused by a scientific check"})
            return
    a_sample = bundle.spectrum("A-sample-ir", mixed.sample, "spectra/sample_ir.json",
                               "IR absorption coefficient of the sample, cm^-1 (bulk + defects at their concentrations)")
    a_bulk = bundle.spectrum("A-bulk-ir", mixed.bulk, "spectra/bulk_ir.json", "IR absorption coefficient of the bulk, cm^-1")
    parts = []
    for label, part in mixed.contributions.items():
        safe = label.replace(", q = ", "_q").replace("+", "p").replace("-", "m").replace(" ", "_")
        item = bundle.spectrum(f"A-contribution-{safe}", part, f"spectra/contribution_{safe}.json",
                               f"contribution of {label}: N f dS, cm^-1")
        item["label"] = label
        parts.append(item["id"])
    figure = output_dir / "figures" / "sample_ir.png"
    plotting.plot_sample_spectrum(mixed, filename=str(figure))
    concentrations = ", ".join(f"{n}: {d['defect_concentration_cm-3']:.3g} cm^-3" for n, d in mixed.checks["defects"].items())
    a_fig = bundle.file("A-fig-sample-ir", "figures/sample_ir.png", "figure",
                        f"IR absorption of the sample at {concentrations}, T = {request['temperature_K']:g} K: above, sample "
                        f"and bulk (cm^-1, absolute, not normalised); below, each defect and charge state's contribution. "
                        f"Lorentzian FWHM {settings['ir_linewidth_cm1']:g} cm^-1. Dilute-limit sum of supercell excesses.")
    signal = float(np.abs(mixed.defect_signal).max())
    bulk_max = float(np.abs(mixed.bulk.intensities).max())
    rows = sorted(table["rows"], key=lambda r: -r["defect_signal"])[:5]
    data["sample"] = {
        "largest_defect_signal_cm-1": signal, "bulk_maximum_cm-1": bulk_max,
        "relative_to_bulk_maximum": signal / bulk_max if bulk_max > 0 else None,
        "windows": [{k: r[k] for k in ("xmin", "xmax", "defect_signal", "bulk", "relative_to_bulk", "visible")} for r in rows],
        "windows_from": table["windows_from"], "detection_limit_relative": table["detection_limit"],
        "overlap_probability": mixed.checks["overlap_probability"],
        "defects": {n: {k: d.get(k) for k in ("defect_concentration_cm-3", "supercell_defect_concentration_cm-3",
                                               "fractions", "population")} for n, d in mixed.checks["defects"].items()},
        "scaling": "each contribution is N f dS: linear in the concentration N at fixed fractions f",
        "intensity_units": "cm^-1 (absorption coefficient), absolute",
    }
    detect = table["detection_limit"]
    if detect is None:
        verdict = "Whether it is measurable is unresolved: no detection limit was given."
    else:
        visible = [r for r in rows if r["visible"]]
        verdict = (f"Against the supplied detection limit ({detect:g} of the bulk in each window), {len(visible)} of "
                   f"{len(rows)} windows would show it.")
    findings.append({"id": "F-sample-ir-signal", "type": "observation",
                     "statement": f"At {concentrations}, the largest change the defects make to the IR absorption is "
                                  f"{signal:.3g} cm^-1, {signal / bulk_max:.3g} of the bulk's maximum ({bulk_max:.3g} cm^-1). "
                                  + verdict,
                     "metric": data["sample"]["windows"], "units": "cm^-1, absolute absorption coefficient",
                     "evidence": [a_sample["id"], a_bulk["id"], a_fig["id"], *parts],
                     "limitations": [*_inherited_limitations(data),
                                     "dilute limit: defects independent (overlap probability "
                                     f"{mixed.checks['overlap_probability']:.2g} recorded)",
                                     "no local-field factor; inside the host's reststrahlen band the bulk absorbs "
                                     "strongly and a transmission picture does not apply",
                                     "populations as supplied; not re-solved for charge neutrality"]})
    findings.append({"id": "F-sample-ir-scaling", "type": "interpretation",
                     "statement": "The defect contribution scales linearly with concentration at fixed charge-state "
                                  "fractions; the host spectrum does not change.",
                     "metric": {"rule": "S = S_bulk + sum N f dS"}, "units": None, "evidence": [a_sample["id"]],
                     "limitations": ["holds while the defects do not interact (see overlap probability)"]})


def _provenance(request: dict, plan: Result, staged: dict) -> dict:
    from .. import __version__
    from .._code_identity import code_identity

    inspection = plan.data["inspection"]
    inputs = []
    for defect in inspection["defects"]:
        for state in defect["states"]:
            ir_record = state.get("ir") or {}
            inputs.append({"defect": defect["name"], "path": ir_record.get("path"),
                           "structure_sha256": (ir_record.get("structure") or {}).get("structure_sha256"),
                           "charge": state["charge"], "ispin": (ir_record.get("run_charge") or {}).get("ispin"),
                           "file_hashes": "not computed for the VASP outputs (only the cell fingerprint above)"})
    return {
        "package_version": __version__,
        # The code that ran: where it was imported from and its commit. A
        # version names a release at best, and an editable install's is
        # frozen at install time (_code_identity.py).
        "code": code_identity(),
        "analysed_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "effective_request": {k: v for k, v in request.items() if not k.startswith("_")},
        "defaults_applied": request.get("_defaults_applied"),
        "unresolved": request.get("_unresolved"),
        "inputs": inputs,
        "reference": (inspection.get("reference") or {}).get("structure"),
        "staged_copies": staged,
        "staging_note": "each calculation was copied before parsing (Phonopy writes FORCE_SETS where it reads); "
                        "WAVECAR/CHG*/WAVEDER and similar were not copied",
        "scientific_functions": ["ir.gamma_point_ir_spectrum", "atomic_raman.atomic_raman_spectrum",
                                 "sample.sample_from_file", "sample.visibility_table"],
    }
