"""Hands-off bulk-vs-defect analysis across every technique this package
supports, with no manual tuning: ``analyse_defect`` takes whatever
calculation directories are actually available, parses each with its own
technique module, and writes overview + zoom figures plus a
``summary.md`` -- without the caller having to already know which
``fwhm``/``xlim`` shows the interesting physics (see ``windows.py`` for
the two pieces of automatic judgement this removes).

Design
------
This module knows nothing technique-specific beyond "how do I turn this
directory (or pair of directories) into one ``core.Spectrum`` (and,
where meaningful, a reference ``Spectrum`` to diff it against)" -- one
small adapter function per technique, ``_ADAPTERS`` below. Each adapter is
called independently and wrapped in a broad ``try/except``: a missing,
unfinished, or malformed calculation for one technique is recorded in the
returned ``"skipped"`` dict with the reason, never aborts the others (item
1's explicit requirement -- run on XPS alone just as well as on all seven
techniques at once).

Which techniques get a bulk-vs-defect **difference** window (``windows.
interesting_windows``'s reference-diff method) vs. only their own
**outlier-peak** windows (the no-reference method) is a physics decision,
not a uniform default:

- ``ir``, ``raman``, ``optical``, ``photoemission``: diffed directly
  against a bulk calculation of the same technique, when one is given --
  none of these have the "arbitrary per-calculation energy zero" problem
  ``xas.py``'s/``xps.py``'s module docstrings describe (phonon
  frequencies, LOPTICS interband transitions and Fermi-referenced PDOS
  are already on a common, meaningful energy scale between two
  supercells).
- ``nmr``, ``xps``: **never** diffed as raw positions across supercells.
  Both techniques' own internal referencing (``nmr.nmr_shifts``/``xps.
  core_level_shifts`` with ``defect_frac_coords``/``reference_radius``)
  already produces a *shift* spectrum relative to far-from-defect sites
  in the *same* supercell -- exactly the preferred approach per both
  modules' own docstrings, and one that needs no separate bulk
  calculation, no cross-supercell alignment, and no defect-site-picking
  by this module. The resulting shift spectrum is then scanned with the
  outlier method (most sites near zero shift, a genuine defect signature
  standing out from that "main mass" the same way an isolated Raman mode
  or NMR dimer line would). A bulk directory, if given, is used *only* as
  the fallback external reference when ``defect_frac_coords`` isn't
  available.
- ``xas``: **never** diffed, even if a bulk directory is given. Comparing
  raw ICORELEVEL=2 positions across supercells needs a caller-chosen
  far-from-defect reference site in *each* calculation (``xas.
  core_level_shift_from_outcar``) -- there is no automatic way to pick
  that site here, and getting it wrong produces a spurious shift that can
  dwarf the real one (see ``xas.py``'s own module docstring). Only this
  spectrum's own outlier peaks are reported; use ``xas.align_spectra`` +
  ``plotting.plot_xas_comparison`` directly for a real aligned comparison.

Photoluminescence does not fit the bulk-against-defect shape: it compares
two electronic states of one defect. It gets a section of its own
(``_pl_section``) from a ``spec pl setup`` directory, with no bulk
directory and no windows: the four-point table, the Huang-Rhys factors,
the anharmonicity and harmonic-identity diagnostics, the Delta-SCF state
checks, the 1D band and the configuration-coordinate diagram. The
multi-phonon numbers are reported when ``spec pl parse --model multid``
has been run in that directory (they need widths and phonons the report
does not choose); otherwise the section says they are missing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from ._convergence import scf_gate
from .core import Spectrum
from .windows import default_broadening_fwhm, interesting_windows

__all__ = ["TechniqueResult", "analyse_defect"]


@dataclass
class TechniqueResult:
    """One technique's output, in the shape ``windows.interesting_windows``
    and this module's own figure/summary generation need.

    Attributes
    ----------
    kind
        Matches ``core.SpectrumKind`` (``"ir"``, ``"raman"``, ...).
    spectrum
        The ``Spectrum`` to scan -- already the *shift* spectrum for
        ``nmr``/``xps`` (see the module docstring), the defect's own
        spectrum otherwise.
    reference
        The bulk ``Spectrum`` to diff ``spectrum`` against, or ``None`` if
        this technique only gets outlier-peak detection (see the module
        docstring for which is which).
    site_info
        For stick spectra with atomic assignment available (currently
        ``nmr``/``xps`` only): a list parallel to ``spectrum.positions``,
        each entry a dict with whatever of ``site_index``/``species``/
        ``distance_to_defect`` is known. ``None`` if no assignment is
        available for this technique (``_top_lines_in_windows`` then just
        reports positions/intensities).
    """

    kind: str
    spectrum: Spectrum
    reference: Spectrum | None = None
    site_info: list[dict] | None = None


def _adapt_ir(bulk_dir, defect_dir, structure, defect_frac_coords, reference_radius) -> TechniqueResult:
    from . import ir

    spectrum = ir.gamma_point_ir_spectrum(defect_dir)
    reference = ir.gamma_point_ir_spectrum(bulk_dir) if bulk_dir else None
    return TechniqueResult(kind="ir", spectrum=spectrum, reference=reference)


def _adapt_raman(bulk_dir, defect_dir, structure, defect_frac_coords, reference_radius) -> TechniqueResult:
    from . import raman

    spectrum = raman.parse_raman_calculation(defect_dir, structure=structure)
    reference = raman.parse_raman_calculation(bulk_dir, structure=structure) if bulk_dir else None
    return TechniqueResult(kind="raman", spectrum=spectrum, reference=reference)


def _adapt_nmr(bulk_dir, defect_dir, structure, defect_frac_coords, reference_radius) -> TechniqueResult:
    from . import nmr
    from .nmr_validity import VALIDITY_FORCED, worst_validity

    defect_result = nmr.parse_nmr_calculation(defect_dir, structure=structure)
    bulk_result = None
    if defect_frac_coords is not None:
        deltas = nmr.nmr_shifts(
            defect_result, reference=defect_result,
            reference_radius=reference_radius, defect_frac_coords=defect_frac_coords,
        )
    elif bulk_dir:
        # structure=None deliberately: `structure` is the *defect* supercell,
        # while bulk_dir is a separate bulk calculation with its own POSCAR
        # (generate_nmr_calculation always writes one). Forwarding it here
        # would override that fallback with a cell of different site ordering
        # -- and usually a different site count -- so the per-species
        # reference means below would be built from mislabelled species.
        bulk_result = nmr.parse_nmr_calculation(bulk_dir, structure=None)
        deltas = nmr.nmr_shifts(defect_result, reference=bulk_result)
    else:
        raise ValueError(
            "nmr needs either defect_frac_coords (preferred -- internal "
            "referencing, see nmr.nmr_shifts's own docstring for why) or "
            "a bulk directory in bulk_dirs['nmr']"
        )

    # A guard that raises in parse_nmr_calculation but that this path
    # walks around is worth nothing, so the automated report refuses a
    # force=True result outright rather than propagating it: this is the
    # "I don't know where to look yet" entry point, it writes figures and
    # a summary.md that outlive the session, and a physically unvalidated
    # NMR trace sitting among them is exactly the accident nmr_validity.py
    # exists to prevent. analyse_defect turns this into a recorded skip
    # with the reason attached (it deliberately never lets one technique's
    # failure abort the rest), so the report still gets made -- minus the
    # one trace that should not be in it.
    #
    # Same shape as nmr_shifts's refusal to mix two G=0 conventions: the
    # result is available to anyone who calls the API directly and has
    # read the warning, and unavailable to the path that would present it
    # as just another figure.
    validity = defect_result.validity
    if bulk_result is not None:
        validity = worst_validity(validity, bulk_result.validity)
    if validity == VALIDITY_FORCED:
        raise ValueError(
            "nmr result is marked validity='forced': the physical-validity "
            "check in nmr_validity.check_observable was overridden with "
            "force=True, so this observable is not meaningful for the "
            "system the calculation converged to (see the parse-time "
            "warning, and metadata['nmr_validity']). Refusing to put it in "
            "an automated report -- call nmr.parse_nmr_calculation/"
            "nmr_stick_spectrum directly if you need the unvalidated "
            "numbers."
        )

    # Not nmr.nmr_stick_spectrum directly: that drops the NaN (unavailable-
    # shift) sites internally, and this needs the *same* filtering applied
    # to `defect_result.sites` in lockstep, to keep site_info's atomic
    # assignment aligned with `positions` index-for-index.
    finite = np.isfinite(deltas)
    positions = deltas[finite]
    sites = [s for s, keep in zip(defect_result.sites, finite) if keep]

    site_info = []
    for site in sites:
        distance = None
        if defect_frac_coords is not None and structure is not None:
            distance, _ = structure.lattice.get_distance_and_image(
                np.asarray(defect_frac_coords, dtype=float), structure[site.index].frac_coords
            )
            distance = float(distance)
        site_info.append({"site_index": site.index, "species": site.species, "distance_to_defect": distance})

    spectrum = Spectrum(
        positions=positions, intensities=np.ones_like(positions), kind="nmr", units="ppm",
        is_stick=True, metadata={"technique": "NMR", "quantity": "shift"},
    )
    return TechniqueResult(kind="nmr", spectrum=spectrum, reference=None, site_info=site_info)


def _adapt_xps(bulk_dir, defect_dir, structure, defect_frac_coords, reference_radius) -> TechniqueResult:
    from . import xps

    defect_result = xps.parse_xps_calculation(defect_dir, structure=structure)
    levels = sorted({site.level for site in defect_result.sites})
    if not levels:
        raise ValueError(f"No sites parsed from {defect_dir}")

    bulk_result = None
    if defect_frac_coords is None and bulk_dir:
        bulk_result = xps.parse_xps_calculation(bulk_dir, structure=structure)
    elif defect_frac_coords is None:
        raise ValueError(
            "xps needs either defect_frac_coords (preferred -- internal "
            "referencing, see xps.core_level_shifts's own docstring for "
            "why) or a bulk directory in bulk_dirs['xps']"
        )

    positions: list[float] = []
    site_info: list[dict] = []
    for level in levels:
        if defect_frac_coords is not None:
            shifts = xps.core_level_shifts(
                defect_result, defect_result, level,
                reference_radius=reference_radius, defect_frac_coords=defect_frac_coords,
            )
        else:
            shifts = xps.core_level_shifts(defect_result, bulk_result, level)
        for site in defect_result.sites:
            if site.level != level or site.index not in shifts:
                continue
            positions.append(shifts[site.index])
            site_info.append(
                {
                    "site_index": site.index,
                    "species": site.species,
                    "level": level,
                    "distance_to_defect": site.distance_to_defect,
                }
            )

    positions_arr = np.array(positions)
    spectrum = Spectrum(
        positions=positions_arr, intensities=np.ones_like(positions_arr), kind="xps", units="eV",
        is_stick=True, metadata={"technique": "XPS", "quantity": "core_level_shift"},
    )
    return TechniqueResult(kind="xps", spectrum=spectrum, reference=None, site_info=site_info)


def _adapt_xas(bulk_dir, defect_dir, structure, defect_frac_coords, reference_radius) -> TechniqueResult:
    from . import xas

    result = xas.parse_xas_calculation(defect_dir)
    # Deliberately never diffed against bulk_dir, even if given -- see the
    # module docstring for why a raw, unaligned cross-supercell comparison
    # here would be actively misleading, not just conservative.
    return TechniqueResult(kind="xas", spectrum=result["total"], reference=None)


def _adapt_optical(bulk_dir, defect_dir, structure, defect_frac_coords, reference_radius) -> TechniqueResult:
    from . import optical

    spectrum = optical.absorption_coefficient(optical.parse_optical_calculation(defect_dir))
    reference = None
    if bulk_dir:
        reference = optical.absorption_coefficient(optical.parse_optical_calculation(bulk_dir))
    return TechniqueResult(kind="optical", spectrum=spectrum, reference=reference)


def _adapt_photoemission(bulk_dir, defect_dir, structure, defect_frac_coords, reference_radius) -> TechniqueResult:
    from . import photoemission

    defect_vasprun = Path(defect_dir) / "vasprun.xml"
    if bulk_dir:
        bulk_vasprun = Path(bulk_dir) / "vasprun.xml"
        result = photoemission.compare_bulk_defect_pdos(bulk_vasprun, defect_vasprun)
        return TechniqueResult(kind="photoemission", spectrum=result["defect"], reference=result["bulk"])
    spectrum = photoemission.photoemission_spectrum(defect_vasprun)
    return TechniqueResult(kind="photoemission", spectrum=spectrum, reference=None)


_ADAPTERS: dict[str, Callable] = {
    "ir": _adapt_ir,
    "raman": _adapt_raman,
    "nmr": _adapt_nmr,
    "xps": _adapt_xps,
    "xas": _adapt_xas,
    "optical": _adapt_optical,
    "photoemission": _adapt_photoemission,
}


def _make_figures(kind: str, result: TechniqueResult, windows: list[dict], output_dir: Path) -> list[Path]:
    """One ``{kind}_overview.png`` plus one ``{kind}_zoom_<n>.png`` per
    window (in the order ``interesting_windows`` returned them, i.e.
    highest score first) -- ``plotting.plot_comparison`` handles both
    stick and continuous spectra, and both the bulk-vs-defect (two
    labelled traces) and single-spectrum (``nmr``/``xps``/``xas``) cases
    already, so this doesn't need its own per-kind branching.
    """
    import matplotlib.pyplot as plt

    from . import plotting

    spectra = {"defect": result.spectrum}
    bulk_label = None
    if result.reference is not None:
        spectra = {"bulk": result.reference, "defect": result.spectrum}
        bulk_label = "bulk"

    fwhm = default_broadening_fwhm(result.spectrum) if result.spectrum.is_stick else None
    plot_kwargs = {"bulk_label": bulk_label}
    if fwhm is not None:
        plot_kwargs["fwhm"] = fwhm

    figures = []
    overview_path = output_dir / f"{kind}_overview.png"
    ax = plotting.plot_comparison(spectra, filename=overview_path, **plot_kwargs)
    plt.close(ax.figure)
    figures.append(overview_path)

    for i, window in enumerate(windows, start=1):
        zoom_path = output_dir / f"{kind}_zoom_{i}.png"
        ax = plotting.plot_comparison(
            spectra, filename=zoom_path, xlim=(window["xmin"], window["xmax"]), **plot_kwargs
        )
        plt.close(ax.figure)
        figures.append(zoom_path)

    return figures


def _top_lines_in_windows(result: TechniqueResult, windows: list[dict], n: int = 5) -> dict[int, list[str]]:
    """The ``n`` most intense lines/peaks inside each window, formatted
    with atomic assignment (``result.site_info``) when available -- keyed
    by the window's position in ``windows`` (1-based, matching the zoom
    figure numbering) so ``_write_summary`` can print them side by side.
    """
    spectrum = result.spectrum
    if spectrum.is_stick:
        positions, intensities = spectrum.positions, spectrum.intensities
        site_info = result.site_info
    else:
        from scipy.signal import find_peaks

        # Found on |y|, so a signed spectrum's negative peaks count;
        # reported with their sign.
        y = np.abs(spectrum.intensities)
        if y.size == 0 or y.max() <= 0:
            return {}
        peak_idx, _ = find_peaks(y, prominence=0.05 * y.max())
        positions, intensities = spectrum.positions[peak_idx], spectrum.intensities[peak_idx]
        site_info = None  # peak-finding on a continuous curve has no site to assign

    by_window: dict[int, list[str]] = {}
    for w_idx, window in enumerate(windows, start=1):
        mask = (positions >= window["xmin"]) & (positions <= window["xmax"])
        local_indices = np.where(mask)[0]
        if local_indices.size == 0:
            continue
        ranked = local_indices[np.argsort(np.abs(intensities[local_indices]))[::-1][:n]]

        descriptions = []
        for j in ranked:
            desc = f"{positions[j]:.4g} {spectrum.units}"
            if site_info is not None and j < len(site_info):
                info = site_info[j]
                parts = []
                if info.get("species"):
                    parts.append(str(info["species"]))
                if info.get("level"):
                    parts.append(str(info["level"]))
                if info.get("site_index") is not None:
                    parts.append(f"site {info['site_index']}")
                if info.get("distance_to_defect") is not None:
                    parts.append(f"{info['distance_to_defect']:.2f} Å from defect")
                if parts:
                    desc += " (" + ", ".join(parts) + ")"
            descriptions.append(desc)
        by_window[w_idx] = descriptions
    return by_window


_LINEWIDTH_OPTION = {"ir": "linewidth_cm1", "raman": "linewidth_cm1", "nmr": "linewidth", "xps": "linewidth"}


def _sample_section(kind, bulk_dir, defects, options, result, output_dir, threshold, detection_limit,
                    temperature, reference_radius) -> dict:
    """The sample spectrum of ``kind`` at the defects file's concentrations,
    its figure and visibility table (``analyse_defect``'s ``defects``)."""
    from . import plotting, sample
    from .windows import default_broadening_fwhm

    if kind not in sample.TECHNIQUES:
        raise ValueError(f"no spectrum at real concentrations for {kind}")
    if bulk_dir is None:
        raise ValueError(f"needs the bulk: --bulk {kind}=DIR")
    options = dict(options)
    defaults = {}
    if kind in _LINEWIDTH_OPTION and _LINEWIDTH_OPTION[kind] not in options:
        options[_LINEWIDTH_OPTION[kind]] = defaults["linewidth"] = float(default_broadening_fwhm(result.spectrum))
    if kind in ("nmr", "xps", "xas") and "radius" not in options:
        options["radius"] = defaults["radius"] = reference_radius
    for needed in {"nmr": ("species",), "xps": ("species", "level")}.get(kind, ()):
        if needed not in options:
            raise ValueError(f"needs --sample-option {kind}.{needed}=...")
    spectrum = sample.sample_from_file(kind, bulk_dir, defects, temperature=temperature, options=options)
    table = sample.visibility_table(spectrum, detection_limit=detection_limit, threshold=threshold)
    spectrum.sample.metadata.update(visibility=table, report_defaults=defaults)
    figure = output_dir / f"{kind}_sample.png"
    plotting.plot_sample_spectrum(spectrum, filename=str(figure))
    return {"figure": figure, "visibility": table, "checks": spectrum.checks, "defaults": defaults,
            "spectrum": spectrum}


def _sample_lines(entry: dict) -> list[str]:
    section = entry["sample"]
    table, checks = section["visibility"], section["checks"]
    lines = ["### At real concentrations", "", f"Figure: `{section['figure'].name}`", ""]
    for name, record in checks["defects"].items():
        fractions = ", ".join(f"q = {q}: {f:.3g}" for q, f in record["fractions"].items())
        lines.append(f"- {name}: {record['defect_concentration_cm-3']:.3g} cm^-3 ({record['concentration_from']}); "
                     f"{fractions}")
    lines.append(f"- probability of another defect within a perturbed region: {checks['overlap_probability']:.2g}")
    if section["defaults"]:
        lines.append("- defaults used: " + ", ".join(f"{k} {v:g}" for k, v in section["defaults"].items()))
    lines += ["", f"Windows from the {table['windows_from']}; "
              + (table["note"] or "visible against the detection limit given") + ".", "",
              "| window | defect signal | bulk | defects / bulk | visible |", "|---|---|---|---|---|"]
    for row in table["rows"]:
        visible = "—" if row["visible"] is None else ("yes" if row["visible"] else "no")
        lines.append(f"| {row['xmin']:.4g} to {row['xmax']:.4g} | {row['defect_signal']:.3g} | {row['bulk']:.3g} "
                     f"| {row['relative_to_bulk']:.3g} | {visible} |")
    if not table["rows"]:
        lines.append("| no window above the threshold | | | | |")
    lines.append("")
    return lines


def _pl_section(directory, output_dir: Path, defect_frac_coords, allow_unconverged: bool) -> dict:
    """The photoluminescence section (module docstring): figures and the
    lines of ``summary.md``."""
    import json

    import matplotlib.pyplot as plt

    from . import photoluminescence as pl
    from . import pl_workflow, plotting

    directory = Path(directory)
    kind = pl_workflow.transition_kind(directory)
    lines: list[str] = []
    if kind == "path":
        cc = pl.parse_cc_calculation(directory)
        omega = cc["ground"]["effective_frequency_eV"]
        s = pl.huang_rhys_factor(cc["delta_Q_amu_sqrt_angstrom"], omega)
        zpl, diagram = cc["E_ZPL_from_PES_eV"], cc
        lines += ["Sampled path between two geometries, 1D model (parabola fits).", "",
                  "| quantity | value |", "|---|---|",
                  f"| E_ZPL (from the fits) | {zpl:.4f} eV |",
                  f"| dQ | {cc['delta_Q_amu_sqrt_angstrom']:.4f} amu^1/2 A |",
                  f"| hbar Omega, ground / excited | {1000 * omega:.2f} / "
                  f"{1000 * cc['excited']['effective_frequency_eV']:.2f} meV |",
                  f"| S (ground branch) | {s:.3f} |", ""]
        for branch in ("ground", "excited"):
            if cc[branch]["anharmonic"]:
                lines += [f"The {branch} branch is not a parabola (fit residual "
                          f"{cc[branch]['anharmonicity_rms_eV']:.4f} eV): the 1D harmonic model is not reliable here.", ""]
        checks = {}
    else:
        parsed = pl_workflow.parse_four_points(directory, defect_frac_coords=defect_frac_coords,
                                               allow_unconverged=allow_unconverged)
        model, checks = parsed["model"], parsed["checks"]
        zpl, omega, s = model["E_ZPL_eV"], model["hbar_Omega_g_eV"], model["S_em"]
        diagram = plotting.four_point_diagram(model)
        what = ("internal transition by Delta-SCF (constrained occupations)" if kind == "dscf"
                else "transition between two charge states, carrier at a band edge")
        lines += [f"Four points, {what}.", "", f"Zero-phonon line: {model['zpl_source']}.", "",
                  "| quantity | value |", "|---|---|",
                  f"| E_ZPL | {zpl:.4f} eV |", f"| E_abs / E_em | {model['E_abs_eV']:.4f} / {model['E_em_eV']:.4f} eV |",
                  f"| E_FC, ground / excited | {model['E_FC_g_eV']:.4f} / {model['E_FC_e_eV']:.4f} eV |",
                  f"| dQ | {model['delta_Q_amu_sqrt_angstrom']:.4f} amu^1/2 A |",
                  f"| dR | {model['delta_R_angstrom']:.4f} A |",
                  f"| hbar Omega, ground / excited | {1000 * omega:.2f} / {1000 * model['hbar_Omega_e_eV']:.2f} meV |",
                  f"| S_em / S_abs (1D) | {s:.3f} / {model['S_abs']:.3f} |", ""]
        if kind == "dscf":
            character = checks.get("character", {})
            kept = checks["excited_relax"]["occupations_kept_at_every_step"]
            lines += ["State checks: occupations kept at every ionic step of the relaxation: "
                      f"{'yes' if kept else 'NO'}; " + (
                          "orbital character between A_g* and A_e*: " + ", ".join(
                              f"band {o['band']} ({o['spin']}) {o['similarity']:.2f}" for o in character.get("orbitals", []))
                          if character.get("done") else "orbital character NOT compared") + ".", ""]
            flagged = [name for name in ("Ag_star", "Ae_star") if checks[name]["level_ordering"]["flagged"]]
            if flagged:
                lines += [f"Level ordering flagged at {', '.join(flagged)}: levels crossed, or an occupied level "
                          "above an empty one that the excitation did not make.", ""]
            overridden = parsed["metadata"].get("state_checks_overridden") or []
            lines += [f"**Overridden state check**: {item}" for item in overridden] + ([""] if overridden else [])
        lines += ["Absolute energies from a semilocal functional are not predictions; the lineshape is the result.", ""]

    saved = directory / "pl_summary.json"
    multi = json.loads(saved.read_text()).get("multi_phonon") if saved.exists() else None
    if multi:
        identity = multi["harmonic_identity"]
        lines += [f"Multi-phonon model ({multi['route']} route, {multi['mode_record']['modes']} modes): "
                  f"S = {multi['S_total']:.3f}; sum S hbar omega = {identity['sum_S_hbar_omega_eV']:.4f} eV"
                  + (f" against E_FC = {identity['E_FC_eV']:.4f} eV ({identity['difference_eV']:+.4f} eV: "
                     "anharmonicity or inconsistent settings)" if "E_FC_eV" in identity else "") + ".", ""]
        if "routes" in multi:
            lines += [f"Displacement route S = {multi['routes']['S_total_displacements']:.3f}, force route "
                      f"S = {multi['routes']['S_total_forces']:.3f}.", ""]
    else:
        lines += ["No multi-phonon result in this directory: run `spec pl parse --model multid` (it needs the "
                  "final state's phonons and a zero-phonon-line width, which are not chosen here). The band "
                  "below is the 1D model's.", ""]

    spectrum = pl.pl_spectrum(zpl, s, omega)
    figures = []
    for name, draw in (("pl_overview.png", lambda path: plotting.plot_pl_spectrum(spectrum, filename=path)),
                       ("pl_diagram.png", lambda path: plotting.plot_configuration_coordinate_diagram(diagram, filename=path))):
        ax = draw(output_dir / name)
        plt.close(ax.figure)
        figures.append(output_dir / name)
    lines = [f"1D band (0 K, 0.02 eV Gaussian per line): `{figures[0].name}`; diagram: `{figures[1].name}`", ""] + lines
    return {"kind": kind, "spectrum": spectrum, "figures": figures, "lines": lines, "checks": checks}


def _write_summary(techniques: dict[str, dict], skipped: dict[str, str], path: Path, pl_section: dict | None = None) -> None:
    lines = ["# Defect analysis summary", ""]

    if skipped:
        lines.append("## Not analysed")
        lines.append("")
        for kind in sorted(skipped):
            lines.append(f"- **{kind}**: {skipped[kind]}")
        lines.append("")

    if pl_section is not None:
        lines += ["## pl", "", *pl_section["lines"]]

    if not techniques:
        if pl_section is None:
            lines.append("No technique produced a usable spectrum.")
        path.write_text("\n".join(lines) + "\n")
        return

    for kind in sorted(techniques):
        entry = techniques[kind]
        windows: list[dict] = entry["windows"]
        figures: list[Path] = entry["figures"]

        lines.append(f"## {kind}")
        lines.append("")
        lines.append(f"Overview: `{figures[0].name}`")
        lines.append("")

        if not windows:
            lines.append(
                "No windows flagged -- no bulk-vs-defect difference above "
                "threshold, or no outlier peaks found (see windows.py)."
            )
            lines.append("")
            if "sample" in entry:
                lines += _sample_lines(entry)
            continue

        lines.append("| # | window | score | method | figure |")
        lines.append("|---|---|---|---|---|")
        for i, window in enumerate(windows, start=1):
            lines.append(
                f"| {i} | {window['xmin']:.4g} to {window['xmax']:.4g} "
                f"| {window['score']:.3g} | {window['method']} | `{figures[i].name}` |"
            )
        lines.append("")

        top_lines = _top_lines_in_windows(entry["result"], windows)
        for i in sorted(top_lines):
            lines.append(f"Window {i} dominant lines:")
            for desc in top_lines[i]:
                lines.append(f"- {desc}")
            lines.append("")
        if "sample" in entry:
            lines += _sample_lines(entry)

    path.write_text("\n".join(lines) + "\n")


def analyse_defect(
    bulk_dirs: dict[str, str | Path] | None,
    defect_dirs: dict[str, str | Path],
    defect_frac_coords: Sequence[float] | None,
    output_dir: str | Path,
    structure=None,
    reference_radius: float = 6.0,
    threshold: float = 0.05,
    max_zooms: int | None = None,
    defects=None,
    sample_options: dict | None = None,
    detection_limits: dict | None = None,
    temperature: float = 300.0,
    allow_unconverged: bool = False,
) -> dict:
    """Parse every technique with a directory in ``defect_dirs``, detect
    the windows worth a closer look (``windows.interesting_windows``),
    and write overview/zoom figures plus ``output_dir/summary.md`` -- with
    no per-technique ``fwhm``/``xlim`` tuning from the caller.

    Parameters
    ----------
    bulk_dirs
        ``{technique: directory}`` for the bulk/pristine calculations,
        e.g. ``{"ir": "bulk/ir", "raman": "bulk/raman"}``. Optional per
        technique (some don't need one at all -- see the module
        docstring); pass ``None``/``{}`` if none are available (every
        technique then falls back to ``defect_frac_coords``-based internal
        referencing where that applies, or outlier-only detection
        otherwise).
    defect_dirs
        ``{technique: directory}`` for the defect calculations -- the
        only required argument besides ``output_dir``. Any subset of
        ``"ir"``/``"raman"``/``"nmr"``/``"xps"``/``"xas"``/``"optical"``/
        ``"photoemission"``; a technique missing here is simply not
        analysed (not an error).
    defect_frac_coords
        Fractional coordinates of the defect site, for ``nmr``/``xps``'s
        internal referencing and per-site distance-to-defect reporting.
        Required for those two techniques unless a bulk directory is
        given for them instead.
    output_dir
        Where figures and ``summary.md`` are written (created if needed).
    structure
        The defect supercell structure -- needed by ``raman``/``nmr``/
        ``xps`` for species labels and (``nmr``) distance-to-defect; if
        omitted, those still work but with less complete atomic
        assignment in the summary.
    reference_radius
        Forwarded to ``nmr.nmr_shifts``/``xps.core_level_shifts`` for
        internal referencing (radius beyond which a site counts as "far
        from the defect", used as that technique's own reference mean).
    threshold
        Forwarded to ``interesting_windows`` (reference-diff method only).
    max_zooms
        Cap the number of zoom figures/summary rows per technique to the
        top ``max_zooms`` by score. ``None`` (default): every window
        found gets its own figure.
    defects, sample_options, detection_limits, temperature
        A ``--defects`` file (``defects_file.read_defects_file`` with
        ``sample.SAMPLE_DEFECT_KEYS``) whose ``dirs`` name their
        techniques: each technique it has directories for also gets its
        spectrum at those concentrations (``sample.sample_from_file``), a
        ``{kind}_sample.png`` and a visibility table in ``summary.md``,
        "visible" only against ``detection_limits[kind]``.
        ``sample_options[kind]`` go to that technique's builder; the
        linewidth defaults to ``windows.default_broadening_fwhm`` and the
        site radius to ``reference_radius``, both recorded.

    Returns
    -------
    dict with keys ``"techniques"`` (``{kind: {"windows": [...],
    "figures": [Path, ...]}}`` for every technique that was successfully
    analysed -- ``figures[0]`` is always the overview, the rest the zooms
    in the same order as ``"windows"``), ``"skipped"`` (``{kind: reason}``
    for every technique in ``defect_dirs`` that failed to parse or scan,
    with the exception message -- never raised, per the module docstring),
    and ``"summary_path"`` (the written ``summary.md``). A VASP run whose
    SCF stopped at NELM short of EDIFF makes its technique skipped, with
    the reason; ``allow_unconverged=True`` reads it anyway, and the
    result's ``"scf_convergence"`` lists what was let through
    (``_convergence.py``).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    bulk_dirs = bulk_dirs or {}

    techniques: dict[str, dict] = {}
    skipped: dict[str, str] = {}
    gate = scf_gate(allow_unconverged)
    if defects is not None:
        from .sample import dirs_by_technique

        wanted = dirs_by_technique(defects)
        for kind in sorted({k for kinds in wanted.values() for k in kinds} - set(defect_dirs)):
            skipped[f"{kind} at real concentrations"] = (
                f"the defects file has {kind} directories, but there is no --defect {kind}=DIR to analyse")

    for kind, adapter in _ADAPTERS.items():
        if kind not in defect_dirs:
            continue
        try:
            with gate:
                result = adapter(
                    bulk_dirs.get(kind), defect_dirs[kind], structure, defect_frac_coords, reference_radius
                )
            windows = interesting_windows(result.spectrum, reference=result.reference, threshold=threshold)
        except Exception as exc:  # noqa: BLE001 -- one technique's failure must never abort the rest
            skipped[kind] = f"{type(exc).__name__}: {exc}"
            continue

        if max_zooms is not None:
            windows = windows[:max_zooms]

        figures = _make_figures(kind, result, windows, output_dir)
        techniques[kind] = {"result": result, "windows": windows, "figures": figures}
        if defects is not None and any(kind in kinds for kinds in wanted.values()):
            try:
                with gate:
                    techniques[kind]["sample"] = _sample_section(
                        kind, bulk_dirs.get(kind), defects, (sample_options or {}).get(kind, {}), result,
                        output_dir, threshold, (detection_limits or {}).get(kind), temperature, reference_radius,
                    )
            except Exception as exc:  # noqa: BLE001 -- as for the techniques: recorded, never raised
                skipped[f"{kind} at real concentrations"] = f"{type(exc).__name__}: {exc}"

    pl_section = None
    if "pl" in defect_dirs:
        try:
            with gate:
                pl_section = _pl_section(defect_dirs["pl"], output_dir, defect_frac_coords, gate.allow)
        except Exception as exc:  # noqa: BLE001 -- as for the others: recorded, never raised
            skipped["pl"] = f"{type(exc).__name__}: {exc}"

    summary_path = output_dir / "summary.md"
    _write_summary(techniques, skipped, summary_path, pl_section)

    return {
        "techniques": {k: {"windows": v["windows"], "figures": v["figures"],
                           **({"sample": {key: v["sample"][key] for key in ("figure", "visibility", "checks")}}
                              if "sample" in v else {})}
                       for k, v in techniques.items()},
        **({"pl": {"kind": pl_section["kind"], "figures": pl_section["figures"], "checks": pl_section["checks"]}}
           if pl_section is not None else {}),
        "skipped": skipped,
        "summary_path": summary_path,
        **gate.provenance(),
    }
