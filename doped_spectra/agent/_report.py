"""``report``: a researcher bundle rendered from a saved ``analyse`` result.

Nothing is recomputed. The saved result.json is copied byte for byte, every
artifact it lists is checked against its recorded SHA-256 (a changed file
blocks the report rather than silently describing other numbers), the
figures are redrawn from the saved spectra, and summary.md is written from
the result's own findings and data.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from .._code_identity import describe as _code_line
from ._analyse import require_new_output, sha256_file
from ._schema import Result, diagnostic, to_json


def _spectrum(path: Path):
    from ..core import Spectrum

    raw = json.loads(path.read_text())
    return Spectrum(positions=raw["positions"], intensities=raw["intensities"], kind=raw["kind"], units=raw["units"],
                    is_stick=raw["is_stick"], labels=raw.get("labels"), metadata=raw.get("metadata") or {})


def _fmt(value, spec=".3g") -> str:
    return "not computed" if value is None else format(value, spec)


def _spin_text(spin: dict | None, lead: str) -> str:
    """``NELECT n, NUPDOWN m`` from an inspection's magnetic state, or
    nothing when the headers record no NUPDOWN."""
    if not spin or spin.get("moment") == "not recorded":
        return ""
    nelect = "/".join(str(n) for n in spin["nelect"]) or "?"
    nupdown = "/".join(str(m) for m in spin["nupdown"])
    return f"{lead}NELECT {nelect}, NUPDOWN {nupdown}" + (" (moment free)" if spin["moment"] == "free" else "")


def render_summary(saved: dict, figures: dict[str, str]) -> str:
    """summary.md from a saved result (pure: no file reads)."""
    data = saved.get("data") or {}
    request = (saved.get("provenance") or {}).get("effective_request") or {}
    findings = saved.get("findings") or []
    lines = [f"# {request.get('request_id') or saved.get('request_id')}: what the calculations show", ""]
    lines += ["## The question", "", f"> {data.get('question') or request.get('question') or '(no question supplied)'}", ""]

    status, validity = saved.get("status"), saved.get("scientific_validity")
    sample = data.get("sample")
    lines += ["## Answer in brief", ""]
    if status == "partial":
        lines.append("**This is a partial answer**: some requested parts were not analysed (listed under *What "
                     "remains unknown*).")
    elif status in ("blocked", "unsupported"):
        lines.append(f"**No analysis was possible ({status})**: see *What is missing*. No spectrum was produced.")
    headline = next((f for f in findings if f["id"] == "F-sample-ir-signal"), None) or next(
        (f for f in findings if f["type"] == "observation"), None)
    if headline:
        lines.append(f"- {headline['statement']} [{headline['id']}]")
    lines.append(f"- Scientific validity: **{validity}**"
                 + (" -- the result rests on inputs or methods without validation for this use."
                    if validity == "unvalidated" else
                    " -- valid under the stated assumptions and limitations, not independently validated."
                    if validity == "conditional" else "."))
    main_limit = (headline or {}).get("limitations") or []
    if main_limit:
        lines.append(f"- Main condition: {main_limit[0]}.")
    lines.append("- Uncertainty: not quantified (no convergence study is attached); no confidence figure is given.")
    lines.append("")

    lines += ["## What was calculated", ""]
    for label, summary in (data.get("ir") or {}).items():
        if label == "reference":
            lines.append(f"- Reference (bulk) IR: {summary['modes']} modes, highest at "
                         f"{_fmt(summary['highest_frequency_cm1'], '.1f')} cm^-1.")
            continue
        source = summary.get("mode_source")
        hybrid = summary.get("hybrid")
        extra = (f"; hybrid Hessian, {hybrid['filler']} filler, R = {hybrid['displace_within_ang']:g} A, "
                 f"{hybrid['displaced_atoms']} atoms displaced" if hybrid else "")
        charge = summary.get("charge") or {}
        lines.append(f"- {label}: modes from {source}{extra}; Born charges from {summary.get('born_charges_from')}"
                     f"{_spin_text(summary.get('born_from_magnetic_state'), ' at ')}; charge {charge.get('value')} "
                     f"({charge.get('status')}){_spin_text(summary.get('magnetic_state'), ', ')}.")
    for label, summary in (data.get("modes") or {}).items():
        charge = summary.get("charge") or {}
        highest = summary["frequencies_cm1"][-1] if summary["frequencies_cm1"] else None
        site = summary.get("defect_site")
        most = (f"; most weight on {site['where']}: "
                + ", ".join(f"{m['frequency_cm1']:.1f} cm^-1 ({100 * m['share']:.0f}%)" for m in site["largest"])
                if site else "")
        lines.append(f"- {label}: mode frequencies only, from {summary.get('mode_source')}: {summary['modes']} modes "
                     f"above {summary['drop_below_cm1']:g} cm^-1, highest at {_fmt(highest, '.1f')} cm^-1, "
                     f"{len(summary['imaginary_cm1'])} imaginary{most}; no IR intensities "
                     f"({summary['intensities_missing_because']}); charge {charge.get('value')} ({charge.get('status')})"
                     f"{_spin_text(summary.get('magnetic_state'), ', ')}.")
    for label, summary in (data.get("raman") or {}).items():
        lines.append(f"- Raman {label}: {summary['modes']} modes, {summary['route']}; modes "
                     f"{summary['reused']['modes']}, dielectric derivatives {summary['reused']['dielectric_derivatives']}.")
    lines.append("")

    lines += ["## Findings", ""]
    order = {"observation": 0, "interpretation": 1, "hypothesis": 2, "recommendation": 3}
    for finding in sorted(findings, key=lambda f: order.get(f["type"], 9)):
        evidence = ", ".join(finding.get("evidence") or [])
        lines.append(f"- **{finding['type'].capitalize()}** [{finding['id']}]: {finding['statement']}"
                     + (f" Units: {finding['units']}." if finding.get("units") else "")
                     + (f" Evidence: {evidence}." if evidence else ""))
        for limit in finding.get("limitations") or []:
            lines.append(f"  - Limitation: {limit}")
    lines.append("")

    if sample:
        lines += ["## At the sample's concentrations", ""]
        for name, d in sample["defects"].items():
            pop = d.get("population") or {}
            lines.append(f"- {name}: {_fmt(d.get('defect_concentration_cm-3'))} "
                         f"cm^-3 (the supercell itself is {_fmt(d.get('supercell_defect_concentration_cm-3'))} cm^-3); "
                         f"fractions {d.get('fractions')}; neutrality: {pop.get('neutrality', 'not recorded')}.")
        lines.append(f"- Intensities: {sample['intensity_units']}. {sample['scaling']}.")
        lines.append(f"- Overlap probability (dilute-limit check, a warning not a limit): "
                     f"{_fmt(sample['overlap_probability'], '.2g')}.")
        if sample.get("detection_limit_relative") is None:
            lines.append("- Detectability: **unresolved** -- no detection limit was supplied; the predicted size is "
                         "reported above.")
        lines.append("")

    if figures:
        lines += ["## Figures", ""]
        for artifact_id, (path, caption) in figures.items():
            lines.append(f"![{caption}]({path})")
            lines.append(f"*{caption}* ({artifact_id})")
            lines.append("")

    lines += ["## What remains unknown", ""]
    for item in data.get("not_analysed") or []:
        lines.append(f"- Not analysed: {item['state']} ({item['reason']}).")
    for d in (saved.get("missing_inputs") or []) + [w for w in saved.get("warnings") or []
                                                    if w["code"] not in ("LIBRARY_WARNING",)]:
        lines.append(f"- {d['code']}: {d['message']}" + (f" Remedy: {d['remedy']}" if d.get("remedy") else ""))
    if saved.get("errors"):
        for d in saved["errors"]:
            lines.append(f"- {d['code']}: {d['message']}")
    lines.append("")

    lines += ["## Next step", ""]
    for action in [a for a in saved.get("next_actions") or [] if not a["action"].startswith("spec agent report")][:5]:
        lines.append(f"- {action['action']} ({action['why']})")
    lines.append("")

    library = [w for w in saved.get("warnings") or [] if w["code"] == "LIBRARY_WARNING"]
    lines += ["## Details", "", f"- Package version: {saved.get('package_version')}; analysed at "
              f"{(saved.get('provenance') or {}).get('analysed_at_utc')}.",
              f"- Code: {_code_line((saved.get('provenance') or {}).get('code'))}",
              f"- Reproduce: {(saved.get('provenance') or {}).get('reproduce')}",
              "- Defaults applied: " + json.dumps((saved.get("provenance") or {}).get("defaults_applied")),
              f"- {len(library)} warning(s) from the scientific code, verbatim in result.json (warnings, LIBRARY_WARNING).",
              "- Artifacts: " + ", ".join(f"{a['id']} ({a['path']})" for a in saved.get("artifacts") or []), ""]
    return "\n".join(lines)


def report_result(result_path, output_dir) -> Result:
    """The ``report`` operation."""
    from .. import plotting

    result_path, output_dir = Path(result_path), Path(output_dir)
    out = Result(operation="report", scientific_validity="not_assessed")
    try:
        saved = json.loads(result_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        out.add(diagnostic("PATH_NOT_FOUND", f"cannot read {result_path}: {exc}", field="result"))
        out.status = "invalid"
        return out
    out.request_id = saved.get("request_id")
    out.scientific_validity = saved.get("scientific_validity", "not_assessed")
    if saved.get("operation") != "analyse":
        out.add(diagnostic("INVALID_REQUEST", f"{result_path} is a {saved.get('operation')!r} result, not 'analyse'",
                           field="result"))
        out.status = "invalid"
        return out
    out.extend(require_new_output(output_dir, "report"))
    root = result_path.parent
    for artifact in saved.get("artifacts") or []:
        path = root / artifact["path"]
        if not path.exists() or sha256_file(path) != artifact["sha256"]:
            out.add(diagnostic("ARTIFACT_CHANGED", f"{artifact['path']} is missing or no longer matches the hash "
                               "recorded when it was analysed", field="artifacts",
                               remedy="analyse again into a new directory; a report never describes other numbers"))
    if out.blocked:
        out.status = "blocked"
        return out
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(result_path, output_dir / "result.json")
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(exist_ok=True)
    artifacts = {a["id"]: a for a in saved.get("artifacts") or []}
    figures: dict[str, tuple[str, str]] = {}
    settings = ((saved.get("provenance") or {}).get("effective_request") or {}).get("settings") or {}
    linewidth = settings.get("ir_linewidth_cm1", 5.0)
    reference = _spectrum(root / artifacts["A-ir-reference"]["path"]) if "A-ir-reference" in artifacts else None
    for artifact_id, artifact in artifacts.items():
        if not artifact_id.startswith("A-ir-") or artifact_id == "A-ir-reference":
            continue
        label = artifact_id[len("A-ir-"):]
        spectrum = _spectrum(root / artifact["path"])
        spectra = ({"reference (bulk cell)": reference} if reference is not None else {}) | {label: spectrum}
        name = f"figures/ir_{label}.png"
        plotting.plot_comparison(spectra, fwhm=linewidth, normalise=True, filename=str(output_dir / name))
        caption = artifacts.get(f"A-fig-ir-{label}", {}).get("description", f"IR of {label}")
        figures[f"A-fig-ir-{label}"] = (name, caption)
    if "A-sample-ir" in artifacts:
        from ..sample import SampleSpectrum

        contributions = {a["label"]: _spectrum(root / a["path"])
                         for i, a in artifacts.items() if i.startswith("A-contribution-")}
        mixed = SampleSpectrum(sample=_spectrum(root / artifacts["A-sample-ir"]["path"]),
                               bulk=_spectrum(root / artifacts["A-bulk-ir"]["path"]),
                               contributions=contributions, excess={})
        plotting.plot_sample_spectrum(mixed, filename=str(output_dir / "figures" / "sample_ir.png"))
        figures["A-fig-sample-ir"] = ("figures/sample_ir.png", artifacts["A-fig-sample-ir"]["description"])
    summary = render_summary(saved, figures)
    (output_dir / "summary.md").write_text(summary)
    out.data = {"summary": "summary.md", "rendered_from": {"path": str(result_path.resolve()),
                                                            "sha256": sha256_file(result_path)},
                "figures": {k: v[0] for k, v in figures.items()}, "result_status": saved.get("status"),
                "recomputed": False}
    out.artifacts = [{"id": "R-summary", "path": "summary.md", "kind": "summary",
                      "sha256": sha256_file(output_dir / "summary.md")},
                     {"id": "R-result", "path": "result.json", "kind": "result", "sha256": sha256_file(output_dir / "result.json")}]
    out.findings = saved.get("findings") or []
    out.status = "complete"
    out.provenance = {"rendered_from": out.data["rendered_from"]}
    (output_dir / "report.json").write_text(to_json(out.as_dict()))
    return out
