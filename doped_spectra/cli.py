"""Command-line interface: a single ``spec`` executable
(``[project.scripts]`` in ``pyproject.toml``), not one script per
technique -- one place for ``--help``, one place for shell completion, one
place to keep the CLI's own conventions (``--dry-run``, ``--incar
KEY=VALUE``, ``--verbose``) consistent across all eight techniques rather
than reinvented eight times.

::

    spec <technique> setup   [options]   # write VASP inputs
    spec <technique> parse   [options]   # VASP outputs -> a serialised
                                          # core.Spectrum (JSON)
    spec <technique> plot    [options]   # Spectrum JSON(s) -> a figure
    spec report              [options]   # report.analyse_defect
    spec info                            # what's installed, what's usable

``<technique>`` is one of ``ir``/``raman``/``nmr``/``xps``/``xas``/
``xanes``/``exafs``/``optical``/``photoemission``/``tas``/``pl``.
``optical`` has a fourth stage, ``das``. It turns a defect calculation
and its bulk into the defect's absorption cross-section per defect, or
its differential absorption at a real concentration (``optical.py``'s
module docstring, part 4b).

``xas``/``xanes``/``exafs`` are three front doors onto one technique, not
three implementations of it. ``xanes`` and ``exafs`` are the two spectral
**regions**, which need genuinely different calculations (full multiple
scattering vs. a path expansion -- see ``_feff.py``'s "XANES vs EXAFS"
table), so each presents the defaults and the flags its own region
actually uses; ``xas`` stays the generic entry point that picks the
region with ``--feff-spectrum``. All three are built by one function
(``_add_xas_region_parser``) and run the same three handlers.

Design
------
- **argparse, not a third-party CLI framework** -- already in the stdlib,
  and the same choice this package's own vendored Phonopy-Spectroscopy
  maths (``_vendored/spectroscopy/``, see ``_vendored/README.md``) is
  built around for its own (not vendored here) CLI.
- **``parse`` always writes a plain ``core.Spectrum`` JSON** (positions/
  intensities/kind/units/is_stick/labels/metadata -- ``_write_spectrum_
  json``/``_read_spectrum_json`` below), regardless of which technique-
  specific result type (``NMRResult``, ``XPSResult``, ``DielectricFunction``,
  ...) the underlying Python API actually returns. This is the one
  intermediate format every technique's ``plot`` stage needs to
  understand, rather than eight bespoke serialisations -- ``nmr``/``xps``
  additionally support a "distance" plot mode (their real scientific
  deliverable, see ``plotting.plot_shifts_vs_distance``/
  ``plot_core_level_shifts``) from a second, "rows" JSON.
- **``--dry-run`` is generic, not re-implemented per technique**: every
  ``setup`` handler is written as "call this ``generate_*_calculation``
  with this ``output_dir``" via ``_run_setup``, which redirects
  ``output_dir`` to a throwaway temporary directory and prints the
  resulting file tree instead of the real one when ``--dry-run`` is
  given -- guaranteed to show *exactly* what would be written (it's the
  same code path, not a separate preview implementation that could drift
  from it), and guaranteed to never touch the real target directory.
- **``--incar KEY=VALUE``** is the escape hatch for every INCAR tag this
  CLI doesn't expose its own flag for -- forwarded verbatim into
  whichever ``*_incar_settings`` dict the underlying Python function
  expects (``_parse_incar_overrides``). Values are parsed with
  ``ast.literal_eval`` where possible (so ``--incar ISPIN=2`` gives an
  ``int``, ``--incar LREAL=False`` gives a ``bool``), falling back to the
  raw string otherwise.
- **Errors are not re-worded**: every handler lets exceptions from the
  underlying Python API (``ir._require_phonopy``, ``photoemission.
  _require_galore``, a plain ``FileNotFoundError`` from a missing
  ``--structure``, ...) propagate to ``main``'s own top-level handler,
  which prints the exception's own message (already written to be
  actionable, see each module's own error-message docstrings/comments)
  and returns a non-zero exit code -- never swallowed or replaced with a
  generic "something went wrong".
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import tempfile
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Sequence

import numpy as np

from .core import Spectrum

__all__ = ["main", "build_parser"]


# ---------------------------------------------------------------------------
# Shared helpers -- structure/kpoints/INCAR-override parsing, Spectrum JSON
# round-tripping, and the generic --dry-run mechanism every `setup`
# subcommand is built on.
# ---------------------------------------------------------------------------


class CLIError(Exception):
    """Raised for a CLI-level problem (bad argument combination, etc.) --
    caught in ``main`` exactly like any other exception (same actionable-
    message contract), kept as its own type only so tests can assert on
    it specifically rather than a bare ``Exception``."""


def _add_alignment_args(parser: argparse.ArgumentParser, *, with_outcars: bool) -> None:
    """The ``--alignment*`` family, shared by ``xps parse`` and ``xas
    parse``. Mutually exclusive by construction: they are three ways to
    obtain one number, never three numbers to add up (see
    ``charge.py``)."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--alignment", type=float, default=None, metavar="EV",
        help="Potential alignment C (eV) to put this supercell's energies on the "
             "bulk scale. On a charged cell this (or --alignment-from-entry) is the "
             "only route -- see docs/pitfalls.md",
    )
    group.add_argument(
        "--alignment-from-entry", nargs=2, default=None, metavar=("JSON", "NAME"),
        help="Read C from a charge-corrected doped DefectEntry: the doped JSON and "
             "the entry name (as 'spec list --from-json' prints them)",
    )
    if with_outcars:
        group.add_argument(
            "--alignment-from-outcars", nargs=2, default=None,
            metavar=("DEFECT_OUTCAR", "BULK_OUTCAR"),
            help="Compute C from the far field of two OUTCARs. NEUTRAL cells only: "
                 "on a charged cell this route returns C + <V_model> rather than C "
                 "and is refused. Runs without ICORELEVEL (an EFG, NMR or plain static "
                 "run of each cell): VASP 6.6.0 prints no core potentials in a "
                 "core-level run",
        )


def _resolve_alignment(args: argparse.Namespace, structure, bulk_structure=None):
    """``charge.Alignment`` or ``None`` from whichever ``--alignment*``
    flag was given."""
    from . import charge as charge_module

    if getattr(args, "alignment", None) is not None:
        return charge_module.manual_alignment(
            args.alignment, source="--alignment on the command line"
        )

    pair = getattr(args, "alignment_from_entry", None)
    if pair:
        from .from_doped import load_defect_entries

        json_path, name = pair
        entries = load_defect_entries(json_path)
        if name not in entries:
            raise CLIError(
                f"{name!r} is not in {json_path}. Run 'spec list --from-json "
                f"{json_path}' for the full list."
            )
        return charge_module.potential_alignment_from_entry(entries[name], label=name)

    outcars = getattr(args, "alignment_from_outcars", None)
    if outcars:
        if structure is None:
            raise CLIError(
                "--alignment-from-outcars needs --structure (the defect "
                "supercell) to know which sites lie in the far field"
            )
        if getattr(args, "defect_frac_coords", None) is None:
            raise CLIError(
                "--alignment-from-outcars needs --defect-frac-coords to know "
                "where the far field starts"
            )
        defect_outcar, bulk_outcar = outcars
        if bulk_structure is None:
            bulk_structure = _bulk_structure_beside(bulk_outcar)
        return charge_module.potential_alignment_from_outcars(
            defect_outcar, bulk_outcar, structure, bulk_structure,
            args.defect_frac_coords,
        )
    return None


def _bulk_structure_beside(outcar_path: str):
    """The bulk cell that goes with ``bulk_outcar``, read from a CONTCAR
    or POSCAR sitting next to it -- the standard VASP run-directory
    layout, so this needs no flag of its own."""
    directory = Path(outcar_path).parent
    for name in ("CONTCAR", "POSCAR"):
        candidate = directory / name
        if candidate.exists():
            return _read_structure(str(candidate))
    raise CLIError(
        f"--alignment-from-outcars needs the bulk cell's structure, and "
        f"neither {directory / 'CONTCAR'} nor {directory / 'POSCAR'} "
        "exists. The far-field average is taken per species, so the bulk "
        "calculation's own structure is needed to say which site is which."
    )


def _read_structure(path: str):
    from pymatgen.core import Structure

    return Structure.from_file(path)


def _defect_context_from_args(args: argparse.Namespace, technique: str):
    """The ``--from-json``/``--defect-entry`` route, or ``None`` when the
    user is on the plain file route.

    The two coexist by design: ``--structure`` remains the default and
    needs no ``doped`` install, and this only takes over when a JSON is
    named. ``doped`` is imported lazily inside ``from_doped``, so a user
    without it sees no difference until they ask for this.
    """
    from_json = getattr(args, "from_json", None)
    if not from_json:
        return None

    from .from_doped import (
        defect_context,
        load_defect_entries,
    )

    entries = load_defect_entries(from_json)
    name = getattr(args, "defect_entry", None)
    if not name:
        raise CLIError(
            f"--from-json {from_json} needs --defect-entry NAME to say which "
            f"of its {len(entries)} defects to set up. Run 'spec list "
            f"--from-json {from_json}' to see them."
        )
    if name not in entries:
        close = [k for k in entries if k.startswith(name.rsplit("_", 1)[0])]
        raise CLIError(
            f"{name!r} is not in {from_json}. "
            + (f"Did you mean one of {close}? " if close else "")
            + f"Run 'spec list --from-json {from_json}' for the full list."
        )

    # A relaxed CONTCAR beats the entry's generated supercell when the
    # user supplies both: doped's defect_supercell is the *unrelaxed*
    # cell unless the entry came from parsed calculations, and site
    # order is preserved by relaxation (see from_doped's docstring), so
    # substituting it keeps every index meaningful.
    relaxed = _read_structure(args.structure) if getattr(args, "structure", None) else None
    context = defect_context(entries[name], structure=relaxed)

    calc_type = getattr(args, "calc_type", None)
    try:
        # The waivers go in with the check, so that each refusal is
        # answered by its own flag only -- the same call the Python API
        # makes, so the two cannot drift apart.
        context.check_technique(
            technique,
            calc_type=calc_type,
            allow_charged=getattr(args, "allow_charged", False),
            allow_magnetic=getattr(args, "allow_magnetic", False),
            allow_mixed_theory=getattr(args, "allow_mixed_theory", False),
        )
    except ValueError as exc:
        raise CLIError(str(exc)) from exc
    return context


def _stash_u_sweep_ldau(args: argparse.Namespace, structure) -> None:
    """Build this sweep point's ``LDAU*`` now that the structure -- and
    with it the POTCAR species order -- is known.

    Hooked into ``_setup_structure`` and consumed by
    ``_incar_overrides_with_shortcuts`` because those are the two helpers
    *every* setup handler calls, in that order (checked across all of
    them), so the sweep needs no per-technique wiring and cannot be
    forgotten by a technique added later.
    """
    point = getattr(args, "_u_sweep_point", None)
    if point is None:
        return
    element, u_value = point
    args._u_sweep_ldau = _ldau_settings(structure, element, u_value)


def _setup_structure(args: argparse.Namespace, technique: str):
    """Structure for a ``setup`` subcommand, from whichever route the
    user chose -- and, on the ``doped`` route, the defect coordinates
    they no longer have to type."""
    context = _defect_context_from_args(args, technique)
    _resolve_kpoints(args, context, technique)
    if context is None:
        if not getattr(args, "structure", None):
            raise CLIError(
                "one of --structure or --from-json is required "
                "(--from-json also needs --defect-entry)"
            )
        structure = _read_structure(args.structure)
        _stash_u_sweep_ldau(args, structure)
        return structure

    if (
        getattr(args, "defect_frac_coords", None) is None
        and context.defect_frac_coords is not None
    ):
        args.defect_frac_coords = list(context.defect_frac_coords)
        _vprint(
            args,
            f"(from {context.label}: defect_frac_coords = "
            f"{context.defect_frac_coords}, charge {context.charge_state:+d})",
        )
    args._defect_context = context

    if context.inherited_incar:
        _vprint(
            args,
            "(inherited from the source calculation's INCAR: "
            + ", ".join(f"{k}={v}" for k, v in context.inherited_incar.items())
            + ")",
        )
    _stash_u_sweep_ldau(args, context.structure)
    return context.structure


def _dopant_radius(structure, frac_coords, species: str) -> tuple[float | None, str]:
    """``(radius, "")`` for a sphere around ``frac_coords`` that holds the
    one ``species`` atom and nothing else, or ``(None, why not)``.

    Only defined when that atom is the only ``species`` in the cell and the
    site nearest the defect position: an extrinsic dopant on its own site.
    With more than one, which of them count as near the defect is a
    judgement about how far its perturbation reaches, so not a default.
    """
    absorbers = [i for i, site in enumerate(structure) if site.specie.symbol == species]
    if len(absorbers) != 1:
        return None, (
            f"the cell has {len(absorbers)} {species} atoms, so which of them count as "
            "near the defect is a judgement about how far its perturbation reaches"
            if absorbers else f"the cell has no {species}"
        )
    distances = structure.lattice.get_all_distances([frac_coords], structure.frac_coords)[0]
    order = np.argsort(distances)
    nearest, runner_up = int(order[0]), int(order[1])
    if nearest != absorbers[0]:
        return None, (
            f"the atom nearest the defect position is {structure[nearest].specie.symbol} "
            f"({distances[nearest]:.2f} A away), so {species} is not the atom on the "
            "defect site"
        )
    if distances[runner_up] - distances[nearest] < 1e-3:
        return None, f"another atom is as near the defect position as the {species}"
    return float(distances[nearest] + distances[runner_up]) / 2, ""


def _default_max_radius(
    args: argparse.Namespace, structure, absorber_species: str, backend: str
) -> None:
    """Fill in ``--max-radius`` when ``--from-json`` supplied the defect
    position and the radius is not a choice.

    The VASP and FEFF XAS backends take the two as a pair: absorbers
    within the radius get a calculation each, the rest share one. The
    entry knows the position; the radius is only implied when the absorber
    is the dopant itself, alone in the cell (``_dopant_radius``).
    """
    context = getattr(args, "_defect_context", None)
    if context is None or args.max_radius is not None or args.defect_frac_coords is None:
        return
    from .backends import get_xas_backend

    if not get_xas_backend(backend).REQUIRE_PAIRED_REGION:
        return
    radius, why_not = _dopant_radius(structure, args.defect_frac_coords, absorber_species)
    if radius is None:
        coords = " ".join(f"{c:g}" for c in args.defect_frac_coords)
        raise CLIError(
            f"--from-json gave {context.label}'s defect position ({coords}) but there "
            f"is no --max-radius, and --backend {backend} takes the two together: "
            f"{absorber_species} absorbers within the radius each get their own "
            "calculation, the rest share one representative far-site calculation. "
            f"It was not defaulted because {why_not}. Add --max-radius R (Angstrom); "
            f"a radius past the farthest {absorber_species} keeps every inequivalent "
            "site."
        )
    args.max_radius = radius
    _vprint(
        args,
        f"(--max-radius defaulted to {radius:.3f} A: {absorber_species} is the dopant "
        f"on {context.label}'s site and the only {absorber_species} in the cell)",
    )


def _inherited_incar_settings(
    args: argparse.Namespace, user_settings: dict | None, *, core_hole: bool = False,
    step: str | None = None,
) -> dict | None:
    """Merge the source calculation's physical tags under the user's own.

    Priority, lowest first: this package's technique defaults, then what
    the source calculation decided (ISPIN/MAGMOM/NUPDOWN/LDAU*/ENCUT), then
    the electron count for the entry's charge state (NELECT), then
    anything the user typed with ``--incar``. The middle layers are the
    point: without the first, an NMR INCAR generated for the 24-Fe(II)
    NFPP cell carried no ISPIN at all, so VASP ran it non-spin-polarised
    and returned shieldings for an electronic structure that does not
    exist; without the second, every charged entry ran at the neutral
    electron count. The result is refused when NELECT and NUPDOWN cannot
    both be met with whole electrons (``check_spin_constraint``).

    ``step`` names the calculation when a technique writes several (IR's
    displacements and Born step), so the provenance sidecar keeps each
    one's electron count instead of the last.

    Then ``from_doped.defect_incar_settings``: LDAUPRINT = 0 under +U
    unless typed with ``--incar``.
    """
    context = getattr(args, "_defect_context", None)
    if context is None:
        return user_settings or None

    from .from_doped import check_spin_constraint, defect_incar_settings, drop_nupdown_without_spin

    if not hasattr(args, "_potcar_record"):  # once, though IR asks twice
        try:
            args._potcar_record = context.check_potcar(
                getattr(args, "potcar", None), allow_mismatch=getattr(args, "allow_potcar_mismatch", False))
        except ValueError as exc:
            raise CLIError(str(exc)) from exc
    merged = dict(context.inherited_incar)
    # NELECT between the inherited tags and the user's: it is the charge
    # state in the only form VASP reads, so a charged entry can no longer
    # reach VASP without it (see DefectContext.resolve_electron_count).
    try:
        electrons, provenance = context.resolve_electron_count(
            potcar_path=getattr(args, "potcar", None), user_settings=user_settings
        )
    except ValueError as exc:
        raise CLIError(str(exc)) from exc
    merged.update(electrons)
    merged.update(user_settings or {})
    merged, record = defect_incar_settings(context, merged, _explicit_incar_tags(args, user_settings))
    # IR asks twice (phonon and Born INCARs); the main one is recorded.
    recorded = vars(args).setdefault("_doped_incar_record", {})
    for tag, entry in record.items():
        recorded.setdefault(tag, entry)
    dropped = drop_nupdown_without_spin(merged, user_settings)
    if dropped:
        recorded.setdefault("NUPDOWN", {"value": "removed", "why": dropped, "set_explicitly": False})
    # A core-hole calculation changes the valence count itself, so its
    # NUPDOWN must match ground NELECT +/- CLZ, not the ground count: that
    # check lives with the core-hole setup (backends/vasp.py).
    if not core_hole:
        try:
            check_spin_constraint(merged.get("NELECT"), merged.get("NUPDOWN"), label=context.label,
                                  ispin=merged.get("ISPIN"))
        except ValueError as exc:
            raise CLIError(str(exc)) from exc
    if step is None:
        args._electron_count = provenance
    else:
        counts = getattr(args, "_electron_count", None)
        counts = counts if isinstance(counts, dict) and "source" not in counts else {}
        counts[step] = provenance
        args._electron_count = counts
    if "NELECT" in electrons:
        _vprint(args, f"(NELECT = {electrons['NELECT']:g}: {provenance['source']})")
    return merged or None


def _explicit_incar_tags(args: argparse.Namespace, user_settings: dict | None) -> set[str]:
    """The tags in ``user_settings`` the user typed: all of them except
    what ``--u-sweep`` put there, unless typed with ``--incar`` too."""
    swept = set(getattr(args, "_u_sweep_ldau", None) or {})
    typed = set(_parse_incar_overrides(getattr(args, "incar", None)))
    typed |= set(_parse_incar_overrides(getattr(args, "born_incar", None)))
    return {tag for tag in (user_settings or {}) if tag not in swept or tag in typed}


def _parse_kpoints(spec: str | None):
    """``"gamma"`` (default, matching every technique's own Gamma-only
    default where one exists; also ``None``), three space-separated
    integers for a Gamma-centred mesh, e.g. ``"4 4 4"``, or ``"monkhorst
    4 4 4"``."""
    from pymatgen.io.vasp.inputs import Kpoints

    if spec is None or spec.strip().lower() == "gamma":
        return Kpoints.gamma_automatic((1, 1, 1))
    parts = spec.split()
    make = Kpoints.gamma_automatic
    if len(parts) == 4 and parts[0].lower() in ("monkhorst", "monkhorst-pack", "mp"):
        make, parts = Kpoints.monkhorst_automatic, parts[1:]
    if len(parts) == 3:
        try:
            mesh = tuple(int(p) for p in parts)
        except ValueError:
            parts = None
        else:
            return make(mesh)
    raise CLIError(f"--kpoints must be 'gamma', three integers (e.g. '4 4 4') or 'monkhorst 4 4 4', got {spec!r}")


def _kpoints_spec(record: dict) -> str:
    """``--kpoints`` spelling of a ``from_doped.source_kpoints`` record."""
    mesh = " ".join(str(n) for n in record["mesh"])
    return mesh if record["style"] == "Gamma" else f"monkhorst {mesh}"


def _resolve_kpoints(args: argparse.Namespace, context, technique: str) -> None:
    """Fill ``args.kpoints`` when it was not typed, and record where it came
    from (``args._kpoints_record``, for the provenance sidecar).

    With ``--from-json``, on the VASP route of a technique in
    ``from_doped.KPOINTS_INHERITED_TECHNIQUES``, an untyped mesh is the
    entry's source calculation's: writing Gamma-only for a cell relaxed at
    2x2x2 changed the calculation without saying so. Otherwise the parser's
    fallback (``gamma``, or ``None`` where the technique needs it typed)."""
    if not hasattr(args, "_kpoints_fallback"):
        return  # a parser with no --kpoints of this kind (required, or none)
    from .from_doped import KPOINTS_INHERITED_TECHNIQUES

    typed = vars(args).setdefault("_kpoints_typed", args.kpoints is not None)
    source = getattr(context, "source_kpoints", None) if context is not None else None
    source_text = (f"{' x '.join(str(n) for n in source['mesh'])} {source['style']}" if source else None)
    vasp = getattr(args, "backend", "vasp") == "vasp"
    if typed:
        record = {"value": args.kpoints, "from": "--kpoints"}
        if source_text and _parse_kpoints(args.kpoints).as_dict() != _parse_kpoints(_kpoints_spec(source)).as_dict():
            record["source_calculation"] = f"{source_text} (differs: --kpoints chosen over it)"
    elif source and vasp and technique in KPOINTS_INHERITED_TECHNIQUES and args._kpoints_fallback is not None:
        args.kpoints = _kpoints_spec(source)
        record = {"value": args.kpoints, "from": f"the source calculation's mesh ({source_text}), "
                                                  "doped run_metadata defect_kpoints"}
    else:
        args.kpoints = args._kpoints_fallback
        why = ("the entry records no automatic mesh" if context is not None and not source
               else "not taken from the entry for this technique or backend" if context is not None
               else "no --from-json entry")
        record = {"value": args.kpoints, "from": f"default ({why})"}
    if context is not None:
        args._kpoints_record = record


def _parse_frac_coords(values: Sequence[float] | None):
    if values is None:
        return None
    return [float(v) for v in values]


def _literal_or_str(raw: str):
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return raw


def _float_or_none(raw: str) -> float | None:
    """``argparse`` ``type=`` for a flag whose underlying Python
    parameter is ``float | None`` with a non-``None`` default (e.g.
    ``photoemission_spectrum``'s ``gaussian``) -- ``"none"``/``"None"``
    is how the disabled state is spelled on the command line, since a
    bare absence of the flag means "keep the default", not "pass
    ``None`` through"."""
    if raw.strip().lower() == "none":
        return None
    return float(raw)


def _parse_incar_overrides(items: list[str] | None) -> dict:
    """``["EDIFF=1e-6", "LREAL=False"]`` -> ``{"EDIFF": 1e-6, "LREAL":
    False}`` -- one dict, forwarded verbatim into whichever
    ``*_incar_settings`` parameter the calling handler picks."""
    overrides: dict = {}
    for item in items or []:
        if "=" not in item:
            raise CLIError(f"--incar expects KEY=VALUE, got {item!r}")
        key, _, raw = item.partition("=")
        key = key.strip().upper()
        if not key:
            raise CLIError(f"--incar expects KEY=VALUE, got {item!r}")
        overrides[key] = _literal_or_str(raw.strip())
    return overrides


def _parse_site_scf(items: list[str] | None) -> dict[int, str]:
    """``["site-071=linear", "12=4.5 0 60 0.1 5"]`` -> ``{71: "linear",
    12: "4.5 0 60 0.1 5"}``: a site by its folder's name, as the parse's
    refusal prints it, or by its index. The card itself is checked where
    it is used (``backends.feff.site_scf_cards``)."""
    cards: dict[int, str] = {}
    for item in items or []:
        site, separator, card = item.partition("=")
        site = site.strip()
        digits = site[len("site-"):] if site.startswith("site-") else site
        if not separator or not digits.isdigit():
            raise CLIError(
                "--feff-site-scf expects SITE=CARD, e.g. site-071=linear or 71='4.5 0 100 0.1 20', "
                f"got {item!r}"
            )
        if int(digits) in cards:
            raise CLIError(f"--feff-site-scf names site {int(digits)} more than once")
        cards[int(digits)] = card.strip()
    return cards


def _incar_overrides_with_shortcuts(args: argparse.Namespace) -> dict:
    """``--incar`` overrides, plus the common-case shortcuts (``--encut``,
    ``--ispin``) folded in -- both are just sugar for ``--incar
    ENCUT=...``/``--incar ISPIN=...``, not a separate mechanism, so an
    explicit ``--incar ENCUT=...`` always wins if both are given."""
    overrides = dict(getattr(args, "_u_sweep_ldau", None) or {})
    overrides.update(_parse_incar_overrides(args.incar))
    if getattr(args, "encut", None) is not None:
        overrides.setdefault("ENCUT", args.encut)
    if getattr(args, "ispin", None) is not None:
        overrides.setdefault("ISPIN", args.ispin)
    return overrides


def _vprint(args: argparse.Namespace, message: str) -> None:
    if getattr(args, "verbose", False):
        print(message)


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def _write_spectrum_json(spectrum: Spectrum, path: str | Path) -> None:
    data = {
        "positions": spectrum.positions,
        "intensities": spectrum.intensities,
        "kind": spectrum.kind,
        "units": spectrum.units,
        "is_stick": spectrum.is_stick,
        "labels": spectrum.labels,
        "metadata": spectrum.metadata,
    }
    Path(path).write_text(json.dumps(data, indent=2, default=_json_default))


def _read_spectrum_json(path: str | Path) -> Spectrum:
    data = json.loads(Path(path).read_text())
    return Spectrum(
        positions=data["positions"],
        intensities=data["intensities"],
        kind=data["kind"],
        units=data["units"],
        is_stick=data["is_stick"],
        labels=data.get("labels"),
        metadata=data.get("metadata") or {},
    )


def _write_rows_json(rows: list[dict], path: str | Path) -> None:
    Path(path).write_text(json.dumps(rows, indent=2, default=_json_default))


def _read_rows_json(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text())


# NMRSiteResult's own field names, so a key in the file is a field in the
# Python result rather than a third spelling of the same quantity.
_QUADRUPOLAR_SITE_KEYS = (
    "index", "species", "v_zz", "eta_efg", "c_q_mhz", "quadrupole_moment_mb",
    "quadrupole_splitting_mm_s",
)
_QUADRUPOLAR_UNITS = {
    "v_zz": "V/Angstrom^2",
    "eta_efg": "dimensionless",
    "c_q_mhz": "MHz",
    "quadrupole_moment_mb": "mb",
    # 57Fe Moessbauer, Fe sites only (nmr.mossbauer_quadrupole_splitting_mm_s)
    "quadrupole_splitting_mm_s": "mm/s",
}


def _spread(values: list[float], *, signed: bool) -> dict | None:
    """``min``/``max`` plus a mean: of ``|x|`` for a signed quantity
    (V_zz, C_Q), whose mean over sites can cancel to nothing, and of
    ``x`` itself otherwise (eta, already in [0, 1])."""
    if not values:
        return None
    mean_key, mean = (
        ("mean_abs", float(np.mean(np.abs(values)))) if signed else ("mean", float(np.mean(values)))
    )
    return {"min": float(min(values)), "max": float(max(values)), mean_key: mean}


def _quadrupolar_payload(result) -> dict:
    """``spec nmr parse``'s output for an EFG-only calculation.

    One JSON object, built like the rows JSON (plain dicts,
    ``_json_default`` for numpy), with:

    - ``sites``: one row per atom, keyed by ``NMRSiteResult``'s own field
      names; ``c_q_mhz`` and ``quadrupole_moment_mb`` are ``null`` where
      no moment is known (see ``nmr._parse_efg_sites``), and
      ``quadrupole_splitting_mm_s`` (the 57Fe Moessbauer splitting) is
      ``null`` on every site that is not Fe;
    - ``species``: per species, in POTCAR order, the site count, the
      moment C_Q was computed with, and the min/max/mean of V_zz, eta,
      C_Q and the Moessbauer splitting over its sites (``null`` where a
      species has none);
    - ``units``, ``calc_type`` and the parse's ``metadata``, as in the
      Spectrum JSON.

    Unlike a shielding there is no reference to subtract and nothing to
    broaden: V_zz, eta and C_Q are absolute, per-site numbers, so they
    are written as such rather than forced into a ``Spectrum``.
    """
    sites = [{key: getattr(site, key) for key in _QUADRUPOLAR_SITE_KEYS} for site in result.sites]

    groups: dict[str, list] = {}
    for site in result.sites:
        groups.setdefault(site.species if site.species is not None else "unknown", []).append(site)
    summary = {}
    for species, members in groups.items():
        moments = sorted({m.quadrupole_moment_mb for m in members if m.quadrupole_moment_mb is not None})
        summary[species] = {
            "n_sites": len(members),
            "quadrupole_moment_mb": (moments[0] if len(moments) == 1 else moments or None),
            "v_zz": _spread([m.v_zz for m in members], signed=True),
            "eta_efg": _spread([m.eta_efg for m in members], signed=False),
            "c_q_mhz": _spread([m.c_q_mhz for m in members if m.c_q_mhz is not None], signed=True),
            "quadrupole_splitting_mm_s": _spread(
                [m.quadrupole_splitting_mm_s for m in members if m.quadrupole_splitting_mm_s is not None],
                signed=True,
            ),
        }
    return {
        "calc_type": result.calc_type,
        "units": _QUADRUPOLAR_UNITS,
        "sites": sites,
        "species": summary,
        "metadata": result.metadata,
    }


def _print_dry_run_tree(tmp_root: Path, display_root: str) -> None:
    print(f"DRY RUN -- nothing written. Would create, under {display_root}/:")
    paths = sorted(p for p in tmp_root.rglob("*") if p.is_file())
    if not paths:
        print("  (no files)")
    for path in paths:
        rel = path.relative_to(tmp_root)
        print(f"  {display_root}/{rel}")

    # The physically important file, shown in full -- so e.g. --incar/
    # --encut/--ispin overrides are actually visible in a dry run, not
    # just the fact that *an* INCAR would be written. Deduplicated by
    # *content*, not just the first one found: a technique with more than
    # one distinct INCAR (ir's phonon vs. born_charges, pl's ground vs.
    # excited) would otherwise only ever show whichever sorts first,
    # silently hiding a genuinely different second INCAR (and any
    # override that only applies to it) from the dry run entirely.
    #
    # "PARAMETERS" is the FEFF backend's equivalent (`spec xas setup
    # --backend feff`): the card block that `--corehole`/`--scf-radius`/
    # `--exchange`/`--feff-tag` actually land in, and therefore the one
    # file worth seeing in full for exactly the same reason. `feff.inp`
    # itself is deliberately *not* shown -- it is the concatenation of
    # HEADER+PARAMETERS+POTENTIALS+ATOMS, so for a defect supercell it
    # runs to hundreds of atom lines that would bury the handful of
    # settings the dry run exists to confirm.
    settings_paths = [p for p in paths if p.name in ("INCAR", "PARAMETERS")]
    seen_content: dict[str, Path] = {}
    for path in settings_paths:
        seen_content.setdefault(path.read_text(), path)
    for content, representative in seen_content.items():
        print(f"\n{display_root}/{representative.relative_to(tmp_root)}:")
        for line in content.splitlines():
            print(f"  {line}")


def _write_doped_provenance(args: argparse.Namespace, output_dir: Path, *, wrote_incar: bool = True):
    """Record what came from the source calculation and what came from
    this package's defaults, as a sidecar beside the technique manifest.

    A separate file rather than a new manifest field, because every
    ``generate_*_calculation`` writes its own manifest and the doped
    route is explicitly an adapter -- it must not require editing seven
    modules to add a key none of them can produce on the file route.

    Written whenever the doped route is used, including when nothing was
    inherited: "this entry carried no source INCAR, so every setting is a
    default" is exactly as useful to know afterwards as a list of
    inherited tags, and is the case that produced a silently
    non-spin-polarised NMR run.

    ``wrote_incar``: ``False`` for a backend that writes no INCAR (FEFF,
    GPAW), whose record then says no INCAR tag was used rather than listing
    tags as inherited into a file that does not exist.
    """
    context = getattr(args, "_defect_context", None)
    if context is None:
        return None

    import yaml

    state, reason = context.magnetism
    if wrote_incar:
        incar = {
            "inherited_from_source_calculation": {
                tag: {"value": context.inherited_incar[tag],
                      "why": context.incar_provenance["inherited"][tag]}
                for tag in context.inherited_incar
            },
            "not_inherited": context.incar_provenance.get("skipped", {}),
            "source": context.incar_provenance.get("source"),
            # LDAUPRINT (from_doped.defect_incar_settings): decided for
            # this entry, not copied from its source.
            "set_for_this_entry": getattr(args, "_doped_incar_record", None) or {},
        }
    else:
        incar = {"not_applicable": "no INCAR was written: this backend takes the structure (and its own "
                                   "settings), so none of the source calculation's INCAR tags is used"}
    payload = {
        "defect_entry": context.label,
        "charge_state": context.charge_state,
        "magnetism": {"state": state, "evidence": reason},
        "incar": incar,
        # The charge state as VASP reads it: which NELECT was written (or
        # left to VASP's neutral default) and on what evidence.
        "electron_count": getattr(args, "_electron_count", None),
    }
    if wrote_incar:
        payload["kpoints"] = getattr(args, "_kpoints_record", None)
        payload["potcar"] = getattr(args, "_potcar_record", None) or {"status": "not checked: no POTCAR given"}
    path = Path(output_dir) / "doped_provenance.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, default_flow_style=False))
    return path


# ---------------------------------------------------------------------------
# --u-sweep: the same calculation at several Hubbard U values
# ---------------------------------------------------------------------------

_U_SWEEP_MANIFEST = "u_sweep_manifest.yaml"
_U_SWEEP_SCHEMA_VERSION = 1
# LDAUL per block. A p- or s-block element with a U is not a
# conservative choice, it is a meaningless one, so it is refused rather
# than silently written as -1.
_LDAUL_FOR_BLOCK = {"d": 2, "f": 3}


def _parse_u_sweep(spec: str) -> tuple[str, list[float]]:
    """``"Fe:0,2,4,6"`` -> ``("Fe", [0.0, 2.0, 4.0, 6.0])``.

    One element per sweep on purpose: two swept elements would be a cross
    product, which is a different (and much more expensive) thing to ask
    for and should be asked for explicitly.
    """
    element, separator, values = spec.partition(":")
    element = element.strip()
    if not separator or not element:
        raise CLIError(
            f"--u-sweep expects ELEMENT:U1,U2,... (e.g. 'Fe:0,2,4,6'), got "
            f"{spec!r}. The element is required because LDAUU is a value "
            "per species, so there is no way to guess which one the sweep "
            "is over."
        )
    try:
        parsed = [float(v) for v in values.split(",") if v.strip()]
    except ValueError:
        raise CLIError(f"--u-sweep U values must be numbers, got {values!r}") from None
    if len(parsed) < 2:
        raise CLIError(
            f"--u-sweep needs at least two U values to sweep between, got "
            f"{parsed}. For a single value use --incar LDAUU=..."
        )
    if len(set(parsed)) != len(parsed):
        raise CLIError(f"--u-sweep has repeated U values: {parsed}")
    return element, parsed


def _ldau_settings(structure, element: str, u_value: float) -> dict:
    """``LDAU*`` for one point of the sweep, as per-species lists.

    The lists are built in ``Poscar(structure).site_symbols`` order --
    the order pymatgen itself writes the POSCAR and POTCAR in -- rather
    than from a sorted set or the order the element was named in. Getting
    that wrong applies U to the wrong element and changes nothing
    visible, which is the failure this ordering exists to prevent.
    """
    from pymatgen.core.periodic_table import Element
    from pymatgen.io.vasp.inputs import Poscar

    symbols = Poscar(structure).site_symbols
    if element not in symbols:
        raise CLIError(
            f"--u-sweep is over {element}, which is not in this structure "
            f"({', '.join(symbols)})."
        )
    block = Element(element).block
    if block not in _LDAUL_FOR_BLOCK:
        raise CLIError(
            f"--u-sweep is over {element}, a {block}-block element. "
            "A Hubbard U corrects the self-interaction of localised d or f "
            "states; there is no meaningful LDAUL for anything else."
        )
    orbital = _LDAUL_FOR_BLOCK[block]
    return {
        "LDAU": True,
        "LDAUTYPE": 2,
        "LDAUL": [orbital if s == element else -1 for s in symbols],
        "LDAUU": [u_value if s == element else 0.0 for s in symbols],
        "LDAUJ": [0.0 for _ in symbols],
        "LDAUPRINT": 1,
    }


def _u_sweep_subdir(root: Path, u_value: float) -> Path:
    return root / f"U_{u_value:g}"


def _run_u_sweep_setup(args: argparse.Namespace) -> int:
    """One full technique directory per U value, plus a manifest.

    Re-invokes the technique's own setup handler once per value with a
    copy of ``args`` -- so every technique gets the sweep without a line
    of its own, and what each subdirectory contains is exactly what a
    plain setup at that U would have written.
    """
    import copy as _copy

    element, values = _parse_u_sweep(args.u_sweep)
    root = Path(args.output_dir)
    entries = []
    for u_value in values:
        child = _copy.copy(args)
        child.u_sweep = None  # the child runs as an ordinary setup
        child._u_sweep_point = (element, u_value)
        child.output_dir = str(_u_sweep_subdir(root, u_value))
        status = args.func(child)
        if status:
            return status
        entries.append({"u_eV": u_value, "dir": _u_sweep_subdir(root, u_value).name})

    if args.dry_run:
        return 0

    import yaml

    manifest = {
        "schema_version": _U_SWEEP_SCHEMA_VERSION,
        "provenance": {
            "generated_by": "doped_spectra.cli --u-sweep",
            "element": element,
            "stage": getattr(args, "stage", None),
        },
        "entries": entries,
    }
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / _U_SWEEP_MANIFEST
    with open(manifest_path, "w") as handle:
        yaml.safe_dump(manifest, handle, sort_keys=False)
    print(f"Wrote {len(entries)} U points under {root}/ (manifest: {manifest_path})")
    return 0


def _read_u_sweep_manifest(root: Path) -> dict:
    from ._manifest import read_manifest

    return read_manifest(
        root / _U_SWEEP_MANIFEST,
        _U_SWEEP_SCHEMA_VERSION,
        not_found_hint="run the setup stage with --u-sweep first",
    )


def _run_u_sweep_parse(args: argparse.Namespace) -> int:
    """Parse every U point and collect the spectra into one JSON.

    Each subdirectory is parsed by the technique's own handler, exactly
    as it would be on its own, so the per-point outputs are the ordinary
    ones. The extra deliverable is ``u_sweep_spectra.json``: ``{label:
    Spectrum}`` keyed by U, which is the shape ``plotting.plot_comparison``
    already takes -- the point of a sweep is the overlay, and building it
    by hand from N files is the tedious part.
    """
    import copy as _copy

    root = Path(args.dir)
    manifest = _read_u_sweep_manifest(root)
    element = manifest["provenance"]["element"]

    spectra = {}
    for entry in manifest["entries"]:
        child = _copy.copy(args)
        child.u_sweep = False
        child.dir = str(root / entry["dir"])
        child.output = None  # each point writes its own default-named JSON
        status = args.func(child)
        if status:
            return status
        written = _only_spectrum_json(root / entry["dir"])
        label = f"{element} U = {entry['u_eV']:g} eV"
        spectra[label] = json.loads(written.read_text())

    combined = root / "u_sweep_spectra.json"
    combined.write_text(json.dumps(spectra, indent=2, default=_json_default))
    print(f"Wrote {combined} ({len(spectra)} U points)")
    return 0


def _only_spectrum_json(directory: Path) -> Path:
    """The spectrum JSON a parse handler just wrote into ``directory``.

    Found rather than predicted: each technique names its own default
    output (``ir_spectrum.json``, ``xps_spectrum.json``, ...), and
    hard-coding that mapping here would be a second place to keep in step
    with every handler.
    """
    candidates = sorted(directory.glob("*_spectrum.json"))
    if len(candidates) != 1:
        raise CLIError(
            f"Expected exactly one *_spectrum.json in {directory} after "
            f"parsing it, found {len(candidates)}: "
            f"{[c.name for c in candidates]}. --u-sweep collects whatever "
            "the technique's own parse wrote, so it cannot tell which of "
            "several is the one to collect."
        )
    return candidates[0]


def _dispatch(args: argparse.Namespace) -> int:
    """``_dispatch_command``, with ``--allow-unconverged`` applied to every
    VASP output the command reads (``_convergence.scf_gate``: each parser's
    own gate inherits it, and records what it let through)."""
    from ._convergence import scf_gate

    with scf_gate(getattr(args, "allow_unconverged", False)):
        return _dispatch_command(args)


_ALLOW_UNCONVERGED_HELP = (
    "Read VASP runs whose electronic SCF stopped at NELM short of EDIFF. VASP exits "
    "normally then, so the job looks finished, and they are refused by default. With this "
    "flag they are warned about and listed under scf_convergence in the output "
    "(docs/pitfalls.md, 'VASP exits 0 at NELM')"
)

# FEFF writes xmu.dat after an SCF that ran out of iterations, as VASP
# writes its outputs at NELM: backends/feff.py reads the site's log.
_ALLOW_UNCONVERGED_FEFF_HELP = (
    "Read FEFF sites whose log says the SCF ran out of iterations. FEFF writes the "
    "spectrum anyway and exits 0, and they are refused by default. With this flag they are "
    "warned about and listed under scf_convergence in the output (docs/backends.md)"
)


def _add_allow_unconverged(parser: argparse.ArgumentParser, help: str = _ALLOW_UNCONVERGED_HELP) -> None:
    """``--allow-unconverged`` for a command that reads VASP (or FEFF) output."""
    parser.add_argument("--allow-unconverged", action="store_true", help=help)


def _dispatch_command(args: argparse.Namespace) -> int:
    """``args.func(args)``, or the U sweep around it."""
    sweep = getattr(args, "u_sweep", None)
    if not sweep:
        return args.func(args)
    if getattr(args, "stage", None) == "manifest":
        raise CLIError(
            "--u-sweep does not apply to 'manifest': write the manifest for each "
            "U point's directory separately, with that point's --incar LDAUU=..."
        )
    if getattr(args, "stage", None) == "setup":
        if getattr(args, "backend", None) == "gpaw" and args.command == "optical":
            raise CLIError("GPAW optical response does not support the VASP --u-sweep workflow")
        return _run_u_sweep_setup(args)
    return _run_u_sweep_parse(args)


_FORCE_ISPIN2_ENV = "DOPED_SPECTRA_FORCE_ISPIN2"


def _force_ispin2_source(args: argparse.Namespace) -> str | None:
    """What asked for ``inputs.force_ispin2``, if anything: the flag, or
    the environment variable for a user whose every run needs it (see
    docs/pitfalls.md, "Known issues"). A value that is neither on nor off
    is refused rather than read as either."""
    if getattr(args, "force_ispin2", False):
        return "--force-ispin2"
    raw = os.environ.get(_FORCE_ISPIN2_ENV)
    value = (raw or "").strip().lower()
    if value in ("", "0", "false", "no", "off"):
        return None
    if value in ("1", "true", "yes", "on"):
        return f"{_FORCE_ISPIN2_ENV}={raw}"
    raise CLIError(
        f"{_FORCE_ISPIN2_ENV}={raw!r} is neither on nor off. Set it to 1 to write "
        "ISPIN=2 with MAGMOM = <natoms>*0.0 in every 'spec ... setup', or to 0 (or "
        "unset it) for the default."
    )


def _run_setup(args: argparse.Namespace, setup_callable: Callable[[Path], dict], structure) -> int:
    """Call ``setup_callable(output_dir)`` (a thin closure around the
    real ``generate_*_calculation``) -- redirected to a throwaway
    temporary directory and its resulting file tree printed instead of
    actually being written, if ``--dry-run`` was given. The exact same
    code path either way, so a dry run can never show something
    different from what a real run would actually write.

    ``structure`` is the one being set up. It matters only under
    ``--force-ispin2``/``DOPED_SPECTRA_FORCE_ISPIN2``, which wraps the call
    in ``inputs.force_ispin2`` -- here, once, rather than in each handler.
    It is required anyway so that a new handler cannot forget it.
    """
    from contextlib import nullcontext

    from .inputs import force_ispin2

    source = _force_ispin2_source(args)
    with (force_ispin2(structure, source=source) if source else nullcontext()) as forced:
        if args.dry_run:
            with tempfile.TemporaryDirectory() as tmp:
                setup_callable(Path(tmp))
                _print_dry_run_tree(Path(tmp), args.output_dir)
        else:
            output_dir = Path(args.output_dir)
            info = setup_callable(output_dir)
    # Said even in a dry run, and only when an INCAR actually changed: an
    # environment variable set long ago is easy to forget, and a FEFF or
    # GPAW setup writes no INCAR for it to change.
    forced_note = (
        f"(ISPIN=2 forced by {source}, with MAGMOM = <natoms>*0.0 wherever none "
        "was set -- see docs/pitfalls.md, 'Known issues')"
        if forced is not None and forced.applied
        else None
    )
    if args.dry_run:
        if forced_note:
            print(forced_note)
        return 0

    manifest_path = info.get("manifest_path")
    wrote_incar = output_dir.is_dir() and next(output_dir.rglob("INCAR*"), None) is not None
    sidecar = _write_doped_provenance(args, output_dir, wrote_incar=wrote_incar)
    print(f"Wrote {output_dir}/" + (f" (manifest: {manifest_path})" if manifest_path else ""))
    if sidecar is not None:
        print(f"  inherited-INCAR provenance: {sidecar}")
        decided = {
            tag: entry["value"]
            for tag, entry in (getattr(args, "_doped_incar_record", None) or {}).items()
            if not entry.get("set_explicitly")
        }
        if decided:
            print("  set for this entry: " + ", ".join(f"{t} = {v}" for t, v in decided.items()))
        kpoints = getattr(args, "_kpoints_record", None)
        if wrote_incar and kpoints:
            print(f"  k-points: {kpoints['value']}, from {kpoints['from']}"
                  + (f"; source calculation {kpoints['source_calculation']}" if kpoints.get("source_calculation")
                     else ""))
    if forced_note:
        print(f"  {forced_note}")
    if "nbands" in info:
        _vprint(args, f"(nbands used: {info['nbands']}, recommended: {info.get('recommended_nbands')})")
    return 0


# Techniques whose manifest describes calculation directories a person can
# lay out by hand. IR, Raman and PL are left out: their parse reads the
# displacement set setup generated, which a regenerated manifest cannot
# vouch for.
_MANIFEST_TECHNIQUES = ("nmr", "xps", "xas", "xanes", "exafs", "optical", "photoemission")


def _cmd_manifest(args: argparse.Namespace) -> int:
    """``spec <technique> manifest --dir DIR``: the manifest ``setup``
    would have written for ``DIR``, for a calculation prepared by hand.

    Runs the technique's own setup, with the same flags, into a throwaway
    directory and keeps only its ``*_manifest.yaml`` -- so the manifest is
    exactly setup's, with no second implementation to drift from it.
    Nothing else is written to ``DIR``: its INCAR, KPOINTS and POTCAR are
    the user's.
    """
    import contextlib
    import io
    import shutil

    import yaml

    from ._files import poscar_sha256

    target = Path(args.dir)
    if not target.is_dir():
        raise CLIError(f"--dir {target} is not a directory")

    # The structure the calculation ran on is the one parse checks the
    # manifest against, so it is the default -- also on the doped route,
    # where it stands in for the entry's unrelaxed supercell.
    poscar = target / "POSCAR"
    if not getattr(args, "structure", None):
        if not poscar.exists():
            raise CLIError(
                f"{target} has no POSCAR to take the structure from; pass "
                "--structure (the structure the calculation ran on)"
            )
        args.structure = str(poscar)

    with tempfile.TemporaryDirectory() as tmp:
        args.output_dir = tmp
        args.dry_run = False
        # The throwaway setup's own output and warnings are about inputs
        # that are discarded, not about the calculation in DIR.
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            status = args._setup_func(args)
        if status:
            return status
        written = sorted(Path(tmp).glob("*_manifest.yaml"))
        if not written:
            raise CLIError(f"'spec {args.command} setup' writes no manifest with these flags")

        for path in written:
            manifest = yaml.safe_load(path.read_text())
            missing = sorted({
                entry["dir"] for entry in manifest.get("entries") or []
                if entry.get("dir") not in (None, ".") and not (target / entry["dir"]).is_dir()
            })
            if missing:
                shown = ", ".join(missing[:5]) + (f" and {len(missing) - 5} more" if len(missing) > 5 else "")
                raise CLIError(
                    f"{path.name} for these flags names calculation directories that "
                    f"{target} does not have: {shown}. Name them as setup does, or "
                    "run setup instead."
                )
            recorded = (manifest.get("provenance") or {}).get("poscar_sha256")
            if recorded and poscar.exists():
                from pymatgen.core import Structure

                if poscar_sha256(Structure.from_file(poscar)) != recorded:
                    raise CLIError(
                        f"The structure given is not the one in {poscar}, which is "
                        "what parse checks the manifest against. Leave out "
                        "--structure to use that POSCAR."
                    )

        clashes = [target / path.name for path in written if (target / path.name).exists()]
        if clashes and not args.force:
            raise CLIError(
                f"{clashes[0]} already exists; pass --force to replace it"
            )
        if args.write_dry_run:
            for path in written:
                print(f"DRY RUN -- nothing written. Would write {target / path.name}:")
                for line in path.read_text().splitlines():
                    print(f"  {line}")
            return 0
        for path in written:
            shutil.copyfile(path, target / path.name)
            print(f"Wrote {target / path.name}")
    return 0


def _add_manifest_stages(techniques: argparse._SubParsersAction) -> None:
    """A ``manifest`` stage beside each ``setup`` in ``_MANIFEST_TECHNIQUES``,
    taking exactly setup's flags (``parents=``), so the two cannot drift.

    The parent is a deep copy: ``parents=`` shares action objects, and the
    edits below (``--dry-run``'s dest, hidden help) must not reach setup.
    """
    import copy

    for name in _MANIFEST_TECHNIQUES:
        technique = techniques.choices[name]
        stages = next(a for a in technique._actions if isinstance(a, argparse._SubParsersAction))
        setup = stages.choices["setup"]
        description = (
            "Write the manifest 'setup' would have written, into a calculation "
            "directory prepared by hand, so that 'parse' can read it. Takes the "
            "same flags as setup; only the manifest is written."
        )
        manifest = stages.add_parser(
            "manifest", parents=[copy.deepcopy(setup)], conflict_handler="resolve",
            help="Write setup's manifest into an existing, hand-built calculation directory",
            description=description,
        )
        for action in manifest._actions:
            if "--output-dir" in action.option_strings or "--u-sweep" in action.option_strings:
                action.help = argparse.SUPPRESS
            if "--dry-run" in action.option_strings:
                action.dest = "write_dry_run"
                action.help = "Show the manifest without writing it"
        manifest.add_argument(
            "--dir", required=True,
            help="The existing calculation directory (default structure: its POSCAR)",
        )
        manifest.add_argument("--force", action="store_true", help="Replace a manifest already in --dir")
        manifest.set_defaults(func=_cmd_manifest, _setup_func=setup.get_default("func"), write_dry_run=False)


_FORCE_ISPIN2_HELP = (
    "Write ISPIN=2 with MAGMOM = <natoms>*0.0 into every INCAR that would otherwise "
    "run at ISPIN=1 (MAGMOM is kept if set). The workaround for a VASP 6.6.0 build "
    "whose ISPIN=1 total energies are wrong -- see docs/pitfalls.md, 'Known issues'. "
    "Also on when DOPED_SPECTRA_FORCE_ISPIN2=1"
)


def _add_common_setup_args(
    parser: argparse.ArgumentParser,
    *,
    structure_help: str = "Relaxed structure (POSCAR/CONTCAR/CIF/...)",
    kpoints_required: bool = False,
    kpoints_default: str | None = "gamma",
    include_vasp_flags: bool = True,
) -> None:
    """Shared ``setup`` flags.

    ``include_vasp_flags``: ``False`` for a subcommand with no VASP
    backend to reach at all (``spec exafs setup`` -- the supercell
    core-hole route has no EXAFS path), which drops ``--potcar``/
    ``--kpoints``/``--encut``/``--ispin``/``--incar`` from its help
    rather than offering them and then rejecting them. Their values are
    still put on the namespace via ``set_defaults``, because the handlers
    are shared with the subcommands that do have a VASP backend.

    ``kpoints_required``: for the two techniques whose underlying
    ``generate_*_calculation`` makes ``kpoints`` a **required** argument with
    no Gamma-only default -- ``optical`` (LOPTICS) and ``photoemission``
    (LORBIT=11 PDOS). Both module docstrings are explicit that this
    package's usual Gamma-only default is "wrong, not just imprecise" there,
    because a dielectric function/DOS converges far more slowly with k-point
    density than a total energy does. Supplying ``gamma`` as a CLI default
    silently reintroduced exactly what those two functions refuse to assume,
    and wrote a junk-producing KPOINTS without the user ever choosing it.
    ``--kpoints gamma`` is still accepted -- Gamma-only just has to be asked
    for rather than inherited.
    """
    # Not `required=True` any more: --from-json supplies the structure
    # instead. Exactly one of the two routes has to be present, which
    # _setup_structure enforces with a message naming both -- argparse's
    # mutually-exclusive group would make --structure look optional in
    # the help of every subcommand, and it is still the default route.
    parser.add_argument("--structure", default=None, help=structure_help)
    parser.add_argument(
        "--from-json", default=None, metavar="FILE",
        help="doped JSON (DefectThermodynamics, DefectsGenerator, or a dict of "
             "DefectEntry) to take the structure, defect coordinates, charge "
             "state and bulk reference from, instead of --structure/"
             "--defect-frac-coords. Needs --defect-entry. Give --structure as "
             "well to substitute a relaxed CONTCAR for the entry's own "
             "(unrelaxed) supercell",
    )
    parser.add_argument(
        "--defect-entry", default=None, metavar="NAME",
        help="Which defect in --from-json to set up, e.g. 'v_Cd_0'. "
             "List them with 'spec list --from-json FILE'",
    )
    parser.add_argument(
        "--allow-magnetic", action="store_true",
        help="Skip the entry-level magnetism check on 'nmr setup'. Note this "
             "does NOT by itself produce a shielding run on a magnetic cell: "
             "inputs.nmr_shielding_incar independently refuses ISPIN=2 with "
             "LCHIMAG, and ISPIN=2 is now inherited from the source "
             "calculation. The combination that does something coherent is "
             "--allow-magnetic --incar ISPIN=1, i.e. deliberately asking for "
             "the non-spin-polarised orbital shielding. Only meaningful with "
             "--from-json",
    )
    parser.add_argument(
        "--allow-charged", action="store_true",
        help="Set up a technique this package refuses on a charged supercell "
             "(IR/Raman: DFPT with a jellium background does not give the "
             "physical Born charges). Only meaningful with --from-json, which "
             "is what makes the charge state knowable",
    )
    parser.add_argument(
        "--allow-mixed-theory", action="store_true",
        help="Set up a semilocal calculation on a structure relaxed with a hybrid "
             "functional. Refused by default for nmr (shielding), ir and raman, whose "
             "VASP routes have no hybrid implementation -- see docs/pitfalls.md",
    )
    parser.add_argument(
        "--u-sweep", default=None, metavar="ELEMENT:U1,U2,...",
        help="Write one full input directory per Hubbard U value (e.g. 'Fe:0,2,4,6'), "
             "under --output-dir, plus a manifest the parse stage reads back with its "
             "own --u-sweep. LDAUL/LDAUU/LDAUJ are built in POTCAR species order",
    )
    parser.add_argument("--output-dir", default=".", help="Where to write the inputs (default: current directory)")
    if not include_vasp_flags:
        parser.set_defaults(potcar=None, kpoints="gamma", encut=None, ispin=None, incar=None, force_ispin2=False,
                            allow_potcar_mismatch=False)
        parser.add_argument("--dry-run", action="store_true", help="Show what would be written, without writing it")
        parser.add_argument("--verbose", action="store_true", help="Show derived defaults as they're resolved")
        return

    parser.add_argument("--potcar", default=None, help="POTCAR to copy verbatim into the output directory")
    parser.add_argument(
        "--allow-potcar-mismatch", action="store_true",
        help="With --from-json and --potcar: go ahead although the POTCAR is not the one the entry's "
             "source calculation ran with (another variant or date of an element); refused by "
             "default, recorded when allowed",
    )
    if kpoints_required:
        parser.add_argument(
            "--kpoints", required=True,
            help="Required for this technique, no default: 'gamma' or three integers, "
                 "e.g. '4 4 4'. A dielectric function/DOS converges far more slowly with "
                 "k-point density than a total energy, so Gamma-only has to be chosen "
                 "deliberately here (see optical.py/photoemission.py's module docstrings)",
        )
    else:
        # None until resolved (_resolve_kpoints): with --from-json an untyped
        # mesh is the entry's source calculation's, else this fallback.
        parser.set_defaults(_kpoints_fallback=kpoints_default)
        parser.add_argument(
            "--kpoints", default=None,
            help=("'gamma', three integers for a Gamma-centred mesh (e.g. '4 4 4'), or 'monkhorst 4 4 4'. "
                  "Default: with --from-json, the entry's source calculation's mesh (VASP route), else gamma"
                  if kpoints_default else
                  "VASP requires an explicit mesh: 'gamma' or e.g. '4 4 4'; GPAW uses kpts in its JSON settings"),
        )
    parser.add_argument("--encut", type=float, default=None, help="Shortcut for --incar ENCUT=...")
    parser.add_argument("--ispin", type=int, choices=(1, 2), default=None, help="Shortcut for --incar ISPIN=...")
    parser.add_argument("--force-ispin2", action="store_true", help=_FORCE_ISPIN2_HELP)
    parser.add_argument(
        "--incar", action="append", metavar="KEY=VALUE",
        help="Extra INCAR override, repeatable (e.g. --incar EDIFF=1e-6 --incar LREAL=False)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Show what would be written, without writing it")
    parser.add_argument("--verbose", action="store_true", help="Show derived defaults (NBANDS, ...) as they're resolved")


# Figure sizes/fonts/colours are scaled from whichever preset is in
# force, so that `--font-size 14` keeps the preset's own typography
# *ratios* (labels slightly larger than tick labels, legend slightly
# smaller) instead of collapsing them all onto one number. These are the
# keys that scale with it.
_FONT_SIZE_KEYS = (
    "font.size",
    "axes.labelsize",
    "axes.titlesize",
    "xtick.labelsize",
    "ytick.labelsize",
    "legend.fontsize",
)


def _add_figure_style_args(parser: argparse.ArgumentParser) -> None:
    """The shared figure-customisation group -- defined once here and
    attached to every ``plot`` subcommand (via ``_add_common_plot_args``)
    and to ``spec report``, rather than re-declared per technique.

    Priority, weakest to strongest, and documented in the group's own
    help so it is visible from ``--help``:

        style_file (a doped .mplstyle) < --style-preset < individual flags

    An explicit flag always wins. ``--verbose`` prints what was resolved
    and where each setting came from.
    """
    from ._spectra_style import PRESETS

    group = parser.add_argument_group(
        "figure style",
        "Applied on top of the house style. Priority: an mplstyle file "
        "(Python API only) < --style-preset < these individual flags -- an "
        "explicit flag always wins. --verbose reports what was used.",
    )
    group.add_argument(
        "--transparent", dest="transparent", action="store_true", default=None,
        help="Transparent figure background (the DEFAULT, except under "
             "--style-preset publication), so a figure drops "
             "into a slide or poster with no white rectangle. Note the "
             "trade-off: the ink then has to suit the background it lands "
             "on, and the default ink is charcoal -- correct on light "
             "backgrounds, nearly invisible on a dark slide. Use "
             "--style-preset dark there, which inverts text/axes/ticks to a "
             "light ink and is only useful *with* transparency",
    )
    group.add_argument(
        "--no-transparent", dest="transparent", action="store_false",
        help="Opaque background instead (--facecolor chooses its colour)",
    )
    group.add_argument("--dpi", type=float, default=None, help="Figure and saved-file resolution")
    group.add_argument(
        "--figsize", type=float, nargs=2, metavar=("W", "H"), default=None,
        help="Base figure size in inches. Note 'base': a few plots derive "
             "their own geometry from it rather than using it verbatim (a "
             "stacked comparison doubles the width and grows the height with "
             "the number of traces; a per-species panel plot widens per "
             "panel), so the saved figure can be larger than what is asked "
             "for here -- except under --style-preset publication, where the "
             "width is final and those plots fit themselves to it. "
             "bbox_inches='tight' then trims to the drawn content, so the "
             "file's exact pixel size is not this times the dpi",
    )
    group.add_argument(
        "--font-family", default=None,
        help="Font family (e.g. 'Helvetica'); falls back to the style's own "
             "stack if unavailable, as matplotlib does",
    )
    group.add_argument(
        "--font-size", type=float, default=None,
        help="Base font size (pt). Every other text size scales with it, "
             "keeping the preset's typographic ratios rather than flattening "
             "them",
    )
    group.add_argument(
        "--colors", nargs="+", default=None, metavar="COLOR",
        help="Colour cycle for the plotted series, e.g. --colors '#0072B2' "
             "'#D55E00' or --colors blue orange. Names, hex and any other "
             "matplotlib colour spec are accepted; an unrecognised one is an "
             "error rather than a silent fallback",
    )
    group.add_argument(
        "--facecolor", default=None,
        help="Background colour. Inert while the background is transparent "
             "(the default) -- pass --no-transparent with it",
    )
    group.add_argument("--edgecolor", default=None, help="Figure border colour; same caveat as --facecolor")
    group.add_argument("--grid", dest="grid", action="store_true", default=None, help="Draw a grid")
    group.add_argument("--no-grid", dest="grid", action="store_false", help="No grid (the default)")
    group.add_argument(
        "--format", dest="figure_format", choices=("png", "pdf", "svg"), default=None,
        help="Output format. Inferred from --output's extension when omitted; "
             "given explicitly, it wins (and warns if the extension disagrees)",
    )
    group.add_argument(
        "--style-preset", choices=tuple(PRESETS), default=None,
        help="'paper' (default: single-column geometry, 9pt), 'presentation' "
             "(slide geometry, 14pt, heavier lines), 'dark' (presentation "
             "geometry with the ink inverted for dark backgrounds) or "
             "'publication' (a journal's single column, 3.35 x 2.5 in, 7pt, "
             "600 dpi, Arial/Helvetica, opaque)",
    )


def _figure_overrides_from_args(args: argparse.Namespace):
    """Build a ``plotting.FigureOverrides`` from the figure-style flags,
    or ``None`` if this subcommand has none of them.

    Returns ``None`` rather than an empty override so that a subcommand
    without figure flags (``setup``, ``parse``, ``info``) does not pay
    for importing the plotting stack at all.
    """
    if not hasattr(args, "transparent"):
        return None

    from ._spectra_style import style_rcparams
    from .plotting import DEFAULT_TRANSPARENT, FigureOverrides

    preset = getattr(args, "style_preset", None)
    rcparams: dict = {}
    provenance: list[tuple[str, str]] = []

    def _record(setting: str, value, source: str) -> None:
        provenance.append((f"{setting} = {value!r}", source))

    if preset is not None:
        _record("style_preset", preset, "--style-preset")

    # Everything below is an explicit flag, so it is applied last and
    # wins over both the preset and any style file.
    if args.dpi is not None:
        rcparams["figure.dpi"] = args.dpi
        rcparams["savefig.dpi"] = args.dpi
        _record("dpi", args.dpi, "--dpi")
    if args.figsize is not None:
        rcparams["figure.figsize"] = tuple(args.figsize)
        _record("figsize", tuple(args.figsize), "--figsize (inches)")
    if args.font_family is not None:
        rcparams["font.family"] = args.font_family
        _record("font.family", args.font_family, "--font-family")
    if args.font_size is not None:
        # Scaled from the preset actually in force, so the ratios the
        # style was designed with survive: a 14pt request on the paper
        # preset (9pt base) enlarges labels and legend by the same
        # factor rather than setting every size to 14.
        from ._doped_style import _DEFAULT_PRESET

        base = style_rcparams(preset or _DEFAULT_PRESET)
        factor = args.font_size / float(base["font.size"])
        for key in _FONT_SIZE_KEYS:
            if key in base:
                rcparams[key] = float(base[key]) * factor
        _record(
            "font.size",
            args.font_size,
            f"--font-size (other text sizes scaled x{factor:.3g} to match)",
        )
    if args.colors is not None:
        from cycler import cycler
        from matplotlib.colors import to_rgba

        for colour in args.colors:
            try:
                to_rgba(colour)
            except ValueError as exc:
                raise CLIError(
                    f"--colors: {colour!r} is not a colour matplotlib "
                    f"recognises ({exc}). Use a name ('blue'), a hex string "
                    "('#0072B2') or any other matplotlib colour spec -- "
                    "refusing rather than silently dropping back to the "
                    "default cycle, which would give a figure whose colours "
                    "are not the ones asked for."
                ) from exc
        rcparams["axes.prop_cycle"] = cycler(color=list(args.colors))
        _record("axes.prop_cycle", list(args.colors), "--colors")
    if args.facecolor is not None:
        rcparams["figure.facecolor"] = args.facecolor
        rcparams["savefig.facecolor"] = args.facecolor
        rcparams["axes.facecolor"] = args.facecolor
        _record("facecolor", args.facecolor, "--facecolor")
    if args.edgecolor is not None:
        rcparams["figure.edgecolor"] = args.edgecolor
        rcparams["savefig.edgecolor"] = args.edgecolor
        _record("edgecolor", args.edgecolor, "--edgecolor")
    if args.grid is not None:
        rcparams["axes.grid"] = args.grid
        _record("axes.grid", args.grid, "--grid" if args.grid else "--no-grid")

    transparent = args.transparent
    if transparent is None:
        # The preset in force decides (styled_plot saves with its
        # savefig.transparent); only `publication` differs from the
        # package default, and only then is the preset named as the source.
        from ._doped_style import _DEFAULT_PRESET, _USE_HOUSE_STYLE

        in_force = preset or (_DEFAULT_PRESET if _USE_HOUSE_STYLE else None)
        resolved = (
            DEFAULT_TRANSPARENT
            if in_force is None
            else style_rcparams(in_force)["savefig.transparent"]
        )
        if resolved == DEFAULT_TRANSPARENT:
            _record("transparent", DEFAULT_TRANSPARENT, "default")
        else:
            _record("transparent", resolved, f"preset {in_force!r}")
    else:
        _record("transparent", transparent, "--transparent" if transparent else "--no-transparent")
        rcparams["savefig.transparent"] = transparent

    figure_format = getattr(args, "figure_format", None)
    if figure_format is not None:
        _record("format", figure_format, "--format")
        output = getattr(args, "output", None)
        suffix = Path(output).suffix.lower().lstrip(".") if output else ""
        if suffix and suffix != figure_format:
            warnings.warn(
                f"--format {figure_format} but --output ends in .{suffix}: "
                f"writing {figure_format.upper()} data to a .{suffix} file, "
                "because an explicit flag wins. Rename the output or drop "
                "--format to go by the extension.",
                stacklevel=2,
            )

    if getattr(args, "verbose", False):
        print("(figure style, in the order applied -- later wins:)")
        for setting, source in provenance:
            print(f"    {setting:<44} <- {source}")

    return FigureOverrides(
        preset=preset,
        rcparams=rcparams,
        transparent=transparent,
        savefig_format=figure_format,
        provenance=tuple(provenance),
    )


def _add_common_plot_args(parser: argparse.ArgumentParser, *, include_fwhm: bool = True) -> None:
    """``include_fwhm``: ``False`` for a subcommand where broadening has no
    meaning and is therefore not offered (``spec xanes``/``spec exafs``
    plot -- an already-broadened curve, or a chi(k) whose x axis is not an
    energy at all; see ``_cmd_xas_plot``). ``spec xas plot`` keeps the
    flag, and keeps rejecting it *with the explanation*, since that is the
    command an existing script would be passing it to."""
    parser.add_argument("--input", required=True, help="Spectrum JSON (from 'parse', or 'parse --output')")
    parser.add_argument("--bulk", default=None, help="Optional second Spectrum JSON (bulk/reference) to overlay")
    parser.add_argument("--output", required=True, help="Figure file to write (e.g. spectrum.png)")
    if include_fwhm:
        parser.add_argument("--fwhm", type=float, default=None, help="Broadening width; default: derived from the data (windows.default_broadening_fwhm)")
    else:
        parser.set_defaults(fwhm=None)
    parser.add_argument("--xlim", type=float, nargs=2, metavar=("MIN", "MAX"), default=None, help="Explicit x-axis window")
    parser.add_argument(
        "--label", default=None,
        help="Legend label for --input's trace. Default: derived from what the "
             "spectrum's metadata actually recorded -- 'defect' only if a defect "
             "was recorded at setup, otherwise the input file's stem (see "
             "_default_plot_label). Never assumes a spectrum is a defect one",
    )
    parser.add_argument("--bulk-label", default=None, help="Legend label for --bulk's trace (default: 'bulk')")
    parser.add_argument(
        "--verbose", action="store_true",
        help="Show the auto-derived fwhm, if used, and the figure style actually applied",
    )
    # One definition, every plot subcommand -- see _add_figure_style_args.
    _add_figure_style_args(parser)


def _cmd_plot_generic(args: argparse.Namespace) -> int:
    from . import plotting
    from .windows import default_broadening_fwhm

    spectrum = _read_spectrum_json(args.input)
    label = args.label or _default_plot_label(spectrum, fallback=Path(args.input).stem)
    spectra = {label: spectrum}
    bulk_label = None
    if args.bulk:
        bulk_label = args.bulk_label or "bulk"
        spectra = {bulk_label: _read_spectrum_json(args.bulk), label: spectrum}

    fwhm = args.fwhm
    if fwhm is None and spectrum.is_stick:
        fwhm = default_broadening_fwhm(spectrum)
        _vprint(args, f"(auto fwhm: {fwhm:.4g} {spectrum.units}, from windows.default_broadening_fwhm)")

    kwargs: dict = {"bulk_label": bulk_label}
    if fwhm is not None:
        kwargs["fwhm"] = fwhm
    if args.xlim is not None:
        kwargs["xlim"] = tuple(args.xlim)

    plotting.plot_comparison(spectra, filename=args.output, **kwargs)
    print(f"Wrote {args.output}")
    return 0


# ---------------------------------------------------------------------------
# ir
# ---------------------------------------------------------------------------


def _cmd_ir_setup(args: argparse.Namespace) -> int:
    from . import ir

    structure = _setup_structure(args, "ir")
    kpoints = _parse_kpoints(args.kpoints)
    phonon_overrides = _incar_overrides_with_shortcuts(args)
    # Both steps describe the same cell, so the physics typed once
    # (--incar, --encut, --ispin, a --u-sweep point) reaches the Born
    # step too; --born-incar then overrides on top of it, for that step
    # only (e.g. the neutral-count donor recipe). Before, --incar reached
    # the displacements alone: `--ispin 2` gave a spin-polarised force set
    # and a non-spin-polarised LEPSILON, with nothing to say so.
    born_overrides = {**phonon_overrides, **_parse_incar_overrides(args.born_incar)}
    phonon_incar_settings = _inherited_incar_settings(
        args, phonon_overrides, step="phonon_displacements"
    )
    born_incar_settings = _inherited_incar_settings(args, born_overrides, step="born_charges")

    if args.displace_within is not None and args.defect_frac_coords is None:
        raise CLIError(
            "--displace-within measures its radius from the defect: give "
            "--defect-frac-coords, or --from-json, which supplies it"
        )
    if args.epsilon_method != "lepsilon" and not args.with_epsilon:
        raise CLIError("--epsilon-method chooses how --with-epsilon computes eps: give --with-epsilon too")

    def _setup(output_dir: Path) -> dict:
        info = ir.generate_ir_calculation(
            structure, output_dir,
            distance=args.distance, is_diagonal=not args.no_diagonal, symprec=args.symprec,
            phonon_incar_settings=phonon_incar_settings or None,
            born_incar_settings=born_incar_settings or None,
            kpoints=kpoints, potcar_path=args.potcar,
            displace_within=args.displace_within, defect_frac_coords=args.defect_frac_coords,
            with_epsilon=args.with_epsilon, epsilon_method=args.epsilon_method,
            rattled=args.rattled, rattle_amplitude=args.rattle_amplitude,
        )
        if args.rattled:
            print(f"Rattled statics: {args.rattled}, every atom moved within {args.rattle_amplitude:g} A, "
                  "for training a potential ('spec ir mlip-data').")
        if args.with_epsilon:
            print(f"Every displacement static also computes eps ({args.epsilon_method}), at "
                  f"EDIFF = {info['epsilon']['ediff']:g} ({info['epsilon']['ediff_from']}): the same runs "
                  "give the force constants and d(eps)/du of every displaced atom, for Raman "
                  "('spec raman parse --ir-dir').")
        if args.displace_within is not None:
            n = len(info["displaced_atoms"])
            print(f"Partial Hessian: displacing the {n} atoms within {args.displace_within:g} A of "
                  f"the defect ({len(info['displacement_dirs'])} statics); the other "
                  f"{len(structure) - n} stay fixed, so the frequencies will be those of a "
                  "partial Hessian.")
        return info

    return _run_setup(args, _setup, structure)


def _provider_from_args(args: argparse.Namespace):
    """The force provider ``--backend nep`` takes force constants from.

    Deliberately routed through ``mlip.load_model``, which knows every way
    a model can be named: a GPUMD ``nep.txt`` (recognised by its own
    header), a MACE checkpoint, a name from ``KNOWN_MODELS``, or
    ``module:function``. So ``--backend nep`` is the *route* -- the whole
    cell's force constants from a model rather than from VASP -- and not a
    restriction to NEP models; MACE through the same route is a legitimate
    and sometimes useful thing to ask for. The record travels with the
    provider so the spectrum's provenance names what produced it.

    Only call this after ``_check_model_options``: it loads the model.
    """
    from .backends._providers import AseForceProvider
    from .backends.mlip import load_model

    if not args.model:
        raise CLIError(f"--backend {args.backend} needs --model")
    try:
        calculator, record = load_model(args.model, device=_device(args), head=getattr(args, "model_head", None))
    except ValueError as exc:
        raise CLIError(str(exc)) from None
    provider = AseForceProvider(calculator, name=record.get("name"))
    provider.record = record
    return provider


def _device(args: argparse.Namespace) -> str:
    return getattr(args, "device", None) or "cpu"


def _check_model_options(args: argparse.Namespace, *, fill: str, backend: str) -> None:
    """Refuse every model/filler option that the chosen mode source would
    not use, before anything is loaded or computed. ``fill`` and
    ``backend`` are the mode source: ``--fill`` (what completes a
    ``--displace-within`` calculation) and ``--backend`` (``nep``: the
    whole cell from ``--model``)."""
    if fill != "clamped" and backend != "vasp":
        raise CLIError(
            f"--fill {fill} and --backend {backend} are two mode sources, not a pair: --fill completes the "
            f"atoms a --displace-within run left out, --backend {backend} computes every atom from --model. "
            "Give one"
        )
    if fill != "bulk" and (args.bulk_fc or args.cutoff is not None):
        raise CLIError("--bulk-fc and --cutoff belong to --fill bulk")
    model_route = fill == "mlip" or backend != "vasp"
    if fill != "mlip" and getattr(args, "mlip_relax", False):
        raise CLIError("--mlip-relax belongs to --fill mlip")
    if not model_route and (args.mlip_validation or args.no_conservative_check):
        raise CLIError("--mlip-validation and --no-conservative-check belong to --fill mlip or --backend nep")
    # --model is shared: the potential a filler uses outside R, or the model
    # --backend nep takes the whole cell's force constants from.
    if not model_route and args.model:
        raise CLIError("--model belongs to --fill mlip or --backend nep")
    if getattr(args, "device", None) is not None and not args.model:
        raise CLIError("--device is where --model runs: give --model (with --fill mlip or --backend nep)")
    if getattr(args, "model_head", None) is not None and not args.model:
        raise CLIError("--model-head picks a head of --model: give --model (with --fill mlip or --backend nep)")
    # Both model routes check the model's level of theory against the DFT's.
    if not model_route and getattr(args, "allow_level_mismatch", False):
        raise CLIError("--allow-level-mismatch belongs to --fill mlip or --backend nep")


def _filler_from_args(args: argparse.Namespace, *, directory_check: bool = True):
    """The hybrid-Hessian filler ``--fill`` asks for (``hessian.py``), or
    ``None`` for the clamped partial Hessian. ``directory_check``: refuse a
    filler for a directory that is not a ``--displace-within`` one (off for
    ``spec sample``, whose defects' directories it applies to where they
    are)."""
    from . import ir
    from .hessian import BulkFiller

    fill = getattr(args, "fill", "clamped") or "clamped"
    backend = getattr(args, "backend", "vasp") or "vasp"
    _check_model_options(args, fill=fill, backend=backend)
    if fill == "clamped":
        return None
    directory = getattr(args, "dir", None) or getattr(args, "ir_dir", None)
    if directory_check and not ir.is_partial_hessian_directory(directory):
        raise CLIError(
            f"--fill {fill} completes a 'spec ir setup --displace-within' calculation, and "
            f"{directory} is not one: it has the force constants of every atom already"
        )
    if fill == "bulk":
        if not args.bulk_fc:
            raise CLIError(
                "--fill bulk needs --bulk-fc DIR: the bulk IR calculation whose force constants "
                "describe the atoms outside R ('spec ir setup' on the bulk supercell, or a "
                "VASP IBRION=5-8 run)"
            )
        return BulkFiller(args.bulk_fc, cutoff=args.cutoff)
    if not args.model:
        raise CLIError(
            "--fill mlip needs --model: a potential by name (mace-mpa-0, mattersim-v1-5m, ...), "
            "a model file (a MACE checkpoint, or a GPUMD nep.txt), or module:function"
        )
    from .backends.mlip import load_model
    from .hessian import MLIPFiller

    validation = _validation_from_args(args)
    try:
        calculator, model = load_model(args.model, device=_device(args), head=args.model_head)
    except ValueError as exc:
        raise CLIError(str(exc)) from None
    return MLIPFiller(calculator, model=model, check=not args.no_conservative_check,
                      relax=args.mlip_relax, validation=validation,
                      allow_level_mismatch=args.allow_level_mismatch)


def _validation_from_args(args: argparse.Namespace) -> dict | None:
    if not args.mlip_validation:
        return None
    try:
        return json.loads(Path(args.mlip_validation).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise CLIError(f"--mlip-validation {args.mlip_validation}: {exc}") from None


def _mode_source_from_args(args: argparse.Namespace, directory) -> dict:
    """``gamma_modes``' keywords for the mode source the flags ask for, the
    options checked first and the model loaded last: ``fill`` (a hybrid
    Hessian), or ``backend``/``provider``/``backend_options`` (the whole
    cell from ``--model``), or neither (the directory's own DFT modes)."""
    fill = getattr(args, "fill", "clamped") or "clamped"
    backend = getattr(args, "backend", "vasp") or "vasp"
    _check_model_options(args, fill=fill, backend=backend)
    if backend == "vasp":
        saved, args.dir = getattr(args, "dir", None), directory
        try:
            return {"fill": _filler_from_args(args)}
        finally:
            args.dir = saved
    if not args.model:
        raise CLIError(f"--backend {backend} needs --model")
    validation = _validation_from_args(args)
    return {"backend": backend, "provider": _provider_from_args(args),
            "backend_options": {"validation": validation, "check": not args.no_conservative_check,
                                "allow_level_mismatch": getattr(args, "allow_level_mismatch", False)}}


def _print_hybrid_summary(provenance: dict) -> None:
    """What a hybrid Hessian is, and the two numbers that say whether to
    trust it, wherever its modes are used."""
    hybrid = provenance["hybrid_hessian"]
    n = len(hybrid["displaced_atoms"])
    asr = hybrid["acoustic_sum_rule"]
    largest = max(asr["correction_ev_per_ang2"]["displaced"]["max"],
                  asr["correction_ev_per_ang2"]["outside"]["max"])
    print(f"  Hybrid Hessian ({hybrid['filler']} filler, {n} atoms within "
          f"{hybrid['displace_within_ang']:g} A displaced): {hybrid['note']}")
    print(f"  acoustic sum rule: self-terms corrected by up to {largest:.3g} eV/A^2; rigid "
          f"translations at {', '.join(f'{f:g}' for f in hybrid['acoustic_cm1'])} cm^-1")
    if hybrid["pairs_zeroed"]:
        print(f"  cutoff {hybrid['cutoff_ang']:g} A: {hybrid['pairs_zeroed']} pairs zeroed")
    mlip = hybrid.get("mlip")
    if mlip:
        model = mlip.get("model") or {}
        print(f"  potential: {model.get('name', mlip['calculator'])} (licence: "
              f"{model.get('licence', 'unknown')}); force at the DFT geometry up to "
              f"{mlip['residual_force_max_outside_ev_per_ang']:.3g} eV/A outside R "
              f"({mlip['residual_force_max_ev_per_ang']:.3g} anywhere); validated: {mlip['validated']}")
        relaxed = mlip.get("relaxation_diagnostic")
        if relaxed:
            print(f"  relaxed with the potential: atoms move up to {relaxed['largest_move_ang']:.3g} A "
                  f"(rms {relaxed['rms_move_ang']:.3g} A)")
    rows = (hybrid.get("bulk") or {}).get("dft_rows_against_bulk") or []
    if rows:
        edge = rows[-1]
        print(f"  outermost displaced atom ({edge['species']} {edge['atom']}, "
              f"{edge['distance_ang']:g} A): its DFT row is {edge['relative_difference']:.1%} "
              "from the bulk row")


def _cmd_ir_parse(args: argparse.Namespace) -> int:
    from . import ir

    source = _mode_source_from_args(args, args.dir)
    spectrum = ir.gamma_point_ir_spectrum(
        args.dir, drop_below_cm1=args.drop_below, nac=args.nac, born_from=args.born_from,
        check_eps_ion=not args.no_eps_ion_check, **source,
    )
    output = args.output or str(Path(args.dir) / "ir_spectrum.json")
    _write_spectrum_json(spectrum, output)
    print(f"Wrote {output} ({spectrum.positions.size} modes kept)")
    partial = spectrum.metadata.get("partial_hessian")
    if partial:
        print(f"  Partial Hessian ({len(partial['displaced_atoms'])} atoms within "
              f"{partial['displace_within_ang']:g} A displaced): {partial['note']}")
    if "hybrid_hessian" in spectrum.metadata:
        _print_hybrid_summary(spectrum.metadata)
    check = spectrum.metadata.get("eps_ion_check") or {}
    if "relative_deviation" in check:
        print(f"  eps_ion check ({check['status']}): rebuilt from the modes and Born charges, "
              f"{check['relative_deviation']:.2%} from VASP's")
    return 0


def _add_fill_args(parser: argparse.ArgumentParser) -> None:
    """``--fill``/``--bulk-fc``/``--cutoff``: what describes the atoms
    outside R of a ``--displace-within`` calculation (``hessian.py``)."""
    parser.add_argument(
        "--fill", choices=("clamped", "bulk", "mlip"), default="clamped",
        help="For a --displace-within calculation: what describes the atoms outside R. "
             "'clamped' (default): nothing, they are held fixed (a partial Hessian). 'bulk': "
             "bulk force constants mapped onto the defect cell, a hybrid Hessian of the whole "
             "cell (needs --bulk-fc). 'mlip': an interatomic potential at the DFT geometry "
             "(needs --model)",
    )
    parser.add_argument(
        "--model", default=None, metavar="NAME|PATH|module:function",
        help="The force model of --fill mlip (atoms outside R) or --backend nep (the whole cell): by "
             "name (mace-mpa-0, mace-omat-0, mace-matpes-pbe-0, mace-matpes-r2scan-0, mace-mh-0, mace-mh-1, "
             "mattersim-v1-5m, ...; 'spec info' lists them with the level each was fitted to), a MACE model "
             "file, a GPUMD nep.txt potential, or module:function returning an ASE calculator. Its name, head, "
             "version, weights hash, licence and level are recorded. A force model gives modes only, never "
             "intensities",
    )
    parser.add_argument(
        "--model-head", default=None, metavar="HEAD",
        help="With --model: the head of a multi-head model, required for one (mace-mh-0/1: omat_pbe, "
             "matpes_r2scan, omol)",
    )
    parser.add_argument(
        "--allow-level-mismatch", action="store_true",
        help="--fill mlip or --backend nep: accept a model fitted to another level of theory than the "
             "DFT runs (another functional, or other Hubbard U values), and record the difference; "
             "otherwise it is refused, since the hybrid Hessian's seam at R would join two energy "
             "surfaces, and the whole cell's modes would be of another surface than the cell's own",
    )
    parser.add_argument(
        "--backend", choices=("vasp", "nep"), default="vasp",
        help="Where the force constants come from. 'vasp' (default): this directory's own "
             "finite-displacement or DFPT output. 'nep': the whole cell's force constants from "
             "--model instead -- any force model load_model takes, not only NEP (the name is kept "
             "for compatibility) -- which is what makes a 208-atom cell affordable (6N force calls in "
             "seconds rather than 1,248 statics). Born charges still come from DFT either way. "
             "An alternative to --fill, not a companion: --fill completes the atoms a "
             "--displace-within run left out, --backend nep replaces all of them"
    )
    parser.add_argument("--device", default=None,
                        help="With --model: where it is asked to run (cpu, cuda; default cpu). Recorded as "
                             "requested; a NEP model always runs on the CPU (calorine's CPUNEP) whatever is asked")
    parser.add_argument(
        "--mlip-validation", default=None, metavar="FILE",
        help="--fill mlip or --backend nep: the record 'spec ir mlip-validate' wrote for this model. Only "
             "a passing one for the same weights (by hash), within its recorded charge state and species, "
             "marks the spectrum validated; anything else is recorded with the reason",
    )
    parser.add_argument(
        "--mlip-relax", action="store_true",
        help="--fill mlip: also relax the cell with the potential, as a diagnostic of how far the "
             "DFT geometry is from its minimum (the force constants stay at the DFT geometry)",
    )
    parser.add_argument(
        "--no-conservative-check", action="store_true",
        help="--fill mlip or --backend nep: use the model even if its finite-difference force "
             "constants fail the reciprocity check (Phi_ij = Phi_ji^T, necessary for forces that are an "
             "energy gradient; recorded as bypassed)",
    )
    parser.add_argument(
        "--bulk-fc", default=None, metavar="DIR",
        help="--fill bulk: the bulk IR calculation to take the force constants from ('spec ir "
             "setup' on the supercell doped built the defect from, or a VASP IBRION=5-8 run)",
    )
    parser.add_argument(
        "--cutoff", type=float, default=None, metavar="ANGSTROM",
        help="--fill bulk: zero every pair farther apart than this. Required, below half its "
             "smallest width, when the bulk cell is smaller than the defect cell",
    )


def _add_ir_parser(techniques: argparse._SubParsersAction) -> None:
    ir_parser = techniques.add_parser("ir", help="Infrared spectra (Phonopy phonons + LEPSILON Born charges)")
    stages = ir_parser.add_subparsers(dest="stage", required=True)

    setup = stages.add_parser("setup", help="Write the finite-displacement + LEPSILON VASP inputs")
    _add_common_setup_args(setup)
    setup.add_argument("--distance", type=float, default=0.01, help="Finite-displacement distance (Angstrom)")
    setup.add_argument("--no-diagonal", action="store_true", help="Disable diagonal displacements")
    setup.add_argument("--symprec", type=float, default=1e-5, help="Symmetry tolerance for displacement reduction")
    setup.add_argument("--born-incar", action="append", metavar="KEY=VALUE", help="INCAR override for the born_charges/ LEPSILON calculation only, repeatable -- applied on top of --incar/--encut/--ispin, which reach both steps")
    setup.add_argument(
        "--displace-within", type=float, default=None, metavar="R",
        help="Displace only the atoms within R Angstrom of the defect (+/- x, y, z: six statics "
             "per atom) and keep the rest fixed. The frequencies are then those of a partial "
             "Hessian: the defect's local modes against a clamped crystal. Needs "
             "--defect-frac-coords or --from-json",
    )
    setup.add_argument(
        "--defect-frac-coords", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None,
        help="Defect position, for --displace-within (supplied by --from-json)",
    )
    setup.add_argument(
        "--with-epsilon", action="store_true",
        help="Compute the dielectric tensor in every displacement static too, so the same runs "
             "give d(eps)/du of each displaced atom: Raman for every mode ('spec raman parse "
             "--ir-dir'). Each static then costs a LEPSILON (or LCALCEPS) run, converged to "
             "EDIFF = 1e-6 unless --incar EDIFF=... says otherwise (born_charges/ keeps 1e-8)",
    )
    setup.add_argument(
        "--epsilon-method", choices=("lepsilon", "lcalceps"), default="lepsilon",
        help="With --with-epsilon: how eps is computed, as for 'spec raman setup' "
             "(see inputs.raman_dielectric_incar). lcalceps warns at a --distance below 0.02 A, "
             "where its eps differences were measured to be noise",
    )
    setup.add_argument(
        "--rattled", type=int, default=0, metavar="N",
        help="Also write N force statics of the cell with every atom moved within "
             "--rattle-amplitude, for training an interatomic potential ('spec ir mlip-data'). "
             "Zhou et al. used 40",
    )
    setup.add_argument("--rattle-amplitude", type=float, default=0.04, metavar="ANGSTROM",
                       help="With --rattled: the largest move of each atom (default 0.04 A, Zhou et al.)")
    setup.set_defaults(func=_cmd_ir_setup)

    parse = stages.add_parser("parse", help="Parse a completed calculation into a Spectrum JSON")
    parse.add_argument("--dir", required=True, help="generate_ir_calculation output directory, or a finished VASP IBRION=7/8 (DFPT) or 5/6 run with LEPSILON, whose force constants, Born charges and eps_inf all come from that one run")
    parse.add_argument("--nac", action="store_true", help="Attach the non-analytic-term correction (see gamma_point_ir_spectrum's docstring)")
    parse.add_argument("--born-from", default=None, metavar="DIR", help="Take the Born charges and eps_inf from this IR calculation directory instead of --dir's own born_charges/ -- for a charged cell, whose modes are well defined but whose dielectric response is not (see gamma_point_ir_spectrum's docstring)")
    parse.add_argument("--drop-below", type=float, default=5.0, help="Discard modes below this frequency (cm^-1)")
    _add_fill_args(parse)
    parse.add_argument(
        "--no-eps-ion-check", action="store_true",
        help="For a VASP IBRION=5-8 run: parse even when eps_ion rebuilt from the modes "
             "and Born charges disagrees with VASP's by more than 5%% (recorded, and warned about)",
    )
    parse.add_argument("--output", default=None, help="Spectrum JSON to write (default: <dir>/ir_spectrum.json)")
    parse.add_argument(
        "--u-sweep", action="store_true",
        help="--dir is a --u-sweep root: parse every U point and also write "
             "u_sweep_spectra.json, the {label: Spectrum} overlay",
    )
    _add_allow_unconverged(parse)
    parse.set_defaults(func=_cmd_ir_parse)

    data = stages.add_parser(
        "mlip-data",
        help="Write an extxyz training set and manifest for an interatomic potential, from DFT "
             "runs the workflow already has",
    )
    data.add_argument("--output", required=True, help="Directory for train.xyz, test.xyz and the manifest")
    data.add_argument("--relaxation", action="extend", nargs="+", default=[], metavar="VASPRUN",
                      help="Relaxation vasprun.xml files: every ionic step of each")
    data.add_argument("--ir-dir", action="append", default=[], metavar="DIR",
                      help="A 'spec ir setup' calculation: all of its displacement and rattled statics "
                           "(repeatable). Leave out the one 'spec ir mlip-validate' will check against")
    data.add_argument("--rattled", action="extend", nargs="+", default=[], metavar="VASPRUN",
                      help="Rattled statics' vasprun.xml files, e.g. DIR/rattled_statics/rattle-*/vasprun.xml")
    data.add_argument("--hold-out", type=float, default=0.0,
                      help="Fraction of the statics kept back as test.xyz, for the validation gate")
    data.add_argument("--max-force", type=float, default=2.0,
                      help="Drop frames with any force above this, eV/A (default 2, Turiansky et al.)")
    data.add_argument("--seed", type=int, default=0)
    _add_allow_unconverged(data)
    data.set_defaults(func=_cmd_ir_mlip_data)

    validate = stages.add_parser(
        "mlip-validate",
        help="Check a potential against DFT it has not seen: held-out forces, and its partial "
             "Hessian against the DFT one over the same displaced atoms",
    )
    validate.add_argument("--dir", required=True, help="A finished --displace-within calculation")
    validate.add_argument("--model", required=True, metavar="NAME|PATH|module:function")
    validate.add_argument("--model-head", default=None, metavar="HEAD",
                          help="The head of a multi-head model (mace-mh-0/1); recorded, and the "
                               "validation applies to that head only")
    validate.add_argument("--device", default="cpu")
    validate.add_argument("--held-out", default=None, metavar="XYZ", help="test.xyz from 'spec ir mlip-data'")
    validate.add_argument("--output", default=None, help="Record to write (default: <dir>/mlip_validation.json)")
    validate.add_argument(
        "--ignore-setting", action="append", default=[], metavar="TAG",
        help="Accept a difference in this INCAR tag between --dir's runs and the model's training "
             "data, known to be harmless (e.g. ISPIN, MAGMOM for a non-magnetic cell run at ISPIN=1 "
             "and ISPIN=2 with zero moments); recorded. Repeatable",
    )
    for flag, key, unit in (("--max-force-rmse", "force_rmse_ev_per_ang", "eV/A"),
                            ("--max-frequency-mae", "frequency_mae_cm1", "cm^-1"),
                            ("--max-frequency-error", "frequency_max_cm1", "cm^-1"),
                            ("--min-overlap-median", "overlap_median", ""),
                            ("--min-overlap", "overlap_min", "")):
        validate.add_argument(flag, type=float, default=None, dest=key,
                              help=f"Threshold {unit} (default in backends.mlip.VALIDATION_THRESHOLDS)")
    _add_allow_unconverged(validate)
    validate.set_defaults(func=_cmd_ir_mlip_validate)

    plot = stages.add_parser("plot", help="Plot a Spectrum JSON (optionally vs. a bulk one)")
    _add_common_plot_args(plot)
    plot.set_defaults(func=_cmd_plot_generic)


def _cmd_ir_mlip_data(args: argparse.Namespace) -> int:
    from .backends.mlip import mlip_training_data

    manifest = mlip_training_data(
        args.output, relaxations=args.relaxation, ir_dirs=args.ir_dir, rattled=args.rattled,
        hold_out=args.hold_out, max_force=args.max_force, seed=args.seed,
    )
    frames = manifest["frames"]
    written = [f"{name}.xyz ({frames[name]} frames)" for name in ("train", "test") if frames[name]]
    print(f"Wrote {args.output}/{' and '.join(written)}"
          + f"; charge state {manifest['charge_state']:+d}; {frames['dropped_above_max_force']} frames "
          f"dropped above {manifest['max_force_ev_per_ang']:g} eV/A")
    print(f"  train with: {manifest['train_with']}")
    return 0


def _cmd_ir_mlip_validate(args: argparse.Namespace) -> int:
    from .backends.mlip import load_model, validate_model

    try:
        calculator, model = load_model(args.model, device=args.device, head=args.model_head)
    except ValueError as exc:
        raise CLIError(str(exc)) from None
    thresholds = {key: getattr(args, key) for key in ("force_rmse_ev_per_ang", "frequency_mae_cm1",
                                                      "frequency_max_cm1", "overlap_median", "overlap_min")
                  if getattr(args, key) is not None}
    record = validate_model(calculator, args.dir, held_out=args.held_out, thresholds=thresholds, model=model,
                            ignore_settings=args.ignore_setting)
    output = args.output or str(Path(args.dir) / "mlip_validation.json")
    Path(output).write_text(json.dumps(record, indent=1, default=_json_default))
    print(f"Wrote {output}: validated = {record['validated']}")
    for key, passed in record["checks"].items():
        if key not in record["thresholds"]:
            continue
        value = record.get(key)
        shown = "not checked" if value is None else f"{value:.4g}"
        print(f"  {key}: {shown} ({'pass' if passed else 'FAIL'}, threshold {record['thresholds'][key]:g})")
    overlap = record["training_overlap"]
    if isinstance(overlap, dict):
        print(f"  runs of {args.dir} in the model's training set: {overlap['in_training']} of "
              f"{overlap['runs']} ({'pass' if overlap['in_training'] == 0 else 'FAIL'})")
    else:
        print(f"  training overlap {overlap}")
    settings = record.get("settings_against_training")
    if settings and settings["status"] == "checked":
        shown = ", ".join(settings["differ"]) or "none"
        print(f"  settings that differ from the training data: {shown}"
              + (f" (ignored: {', '.join(settings['ignored'])})" if settings["ignored"] else ""))
    elif settings:
        print(f"  settings against the training data: {settings['status']}")
    return 0


# ---------------------------------------------------------------------------
# xrd: powder diffraction, and the average crystal at real concentrations
# ---------------------------------------------------------------------------


def _debye_waller(items) -> dict:
    out = {}
    for item in items or []:
        element, _, value = item.partition("=")
        try:
            out[element] = float(value)
        except ValueError:
            raise CLIError(f"--debye-waller {item!r}: expected ELEMENT=B (A^2)") from None
    return out


def _read_elastic_tensor(path) -> np.ndarray:
    data = json.loads(Path(path).read_text())
    tensor = np.asarray(data["elastic_gpa"] if isinstance(data, dict) else data, dtype=float)
    if tensor.shape != (6, 6):
        raise CLIError(f"{path}: an elastic tensor must be 6x6 (GPa, Voigt), not {tensor.shape}")
    if not np.allclose(tensor, tensor.T, rtol=1e-6, atol=1e-6):
        raise CLIError(f"{path}: the elastic tensor is not symmetric")
    if np.linalg.eigvalsh(tensor).min() <= 0:
        raise CLIError(f"{path}: the elastic tensor is not positive definite: the crystal would be unstable")
    return tensor


def _elastic_tensor_file_cell(path) -> dict | None:
    """The cell an --elastic-tensor file says its tensor was measured on
    ('cell', as xrd.elastic_tensor_from_strains records it), or None."""
    data = json.loads(Path(path).read_text())
    cell = data.get("cell") if isinstance(data, dict) else None
    if cell is None:
        return None
    lattice = cell.get("lattice_A") if isinstance(cell, dict) else None
    if not isinstance(cell, dict) or (lattice is not None and np.shape(lattice) != (3, 3)):
        raise CLIError(f"{path}: 'cell' must be an object with 'lattice_A' (3x3, A) and 'printed_stress_kB'")
    return {**cell, "from": str(path)}


def _cmd_xrd_pattern(args: argparse.Namespace) -> int:
    from . import xrd
    from .hessian import supercell_matrix

    structure = _read_structure(args.structure)
    defect = None
    if args.bulk_structure:
        bulk = _read_structure(args.bulk_structure)
        try:
            matrix = supercell_matrix(structure.lattice, bulk.lattice)
        except ValueError:
            matrix = None
        if matrix is not None:
            cells = int(round(abs(np.linalg.det(matrix))))
            defect = structure.composition != bulk.composition * cells
    if defect and not args.defect_supercell:
        raise CLIError(
            f"{args.structure} is a defect supercell of {args.bulk_structure} (its composition is not {cells} bulk "
            "cells'). Its pattern is not a sample's: the superlattice reflections come from the periodic order of "
            "defects that no real sample has. For a sample at real concentrations use 'spec xrd sample'; "
            "--defect-supercell draws this cell's pattern anyway, labelled as such."
        )
    pattern = xrd.powder_pattern(
        structure, wavelength=args.wavelength, two_theta_range=tuple(args.two_theta), probe=args.probe,
        debye_waller=_debye_waller(args.debye_waller), defect_supercell=bool(args.defect_supercell),
        metadata={"structure_file": str(args.structure)},
    )
    output = args.output or f"{Path(args.structure).stem}_{args.probe}_pattern.json"
    _write_spectrum_json(pattern, output)
    print(f"Wrote {output}: {pattern.positions.size} reflections, {args.two_theta[0]:g}-{args.two_theta[1]:g} deg")
    if args.defect_supercell:
        print(f"  {pattern.metadata['warning']}")
    order = np.argsort(pattern.intensities)[::-1][:5]
    for k in sorted(order, key=lambda k: pattern.positions[k]):
        print(f"  {pattern.positions[k]:8.3f} deg  {pattern.labels[k]:<12} "
              f"{pattern.intensities[k] / pattern.intensities.max():.3f}")
    return 0


def _cmd_xrd_sample(args: argparse.Namespace) -> int:
    from . import defects_file, sample, xrd

    try:
        file = defects_file.read_defects_file(args.defects, defect_keys=sample.SAMPLE_DEFECT_KEYS,
                                              top_level_keys=sample.SAMPLE_TOP_LEVEL_KEYS)
        for name in file.defects:
            sample.technique_dirs(file, name, "xrd")
    except defects_file.DefectsFileError as exc:
        raise CLIError(str(exc)) from None
    elastic_cell = None
    if args.elastic:
        elastic = xrd.cubic_elastic_constants(*args.elastic)
    elif args.elastic_outcar:
        elastic = xrd.read_elastic_moduli(args.elastic_outcar)
        elastic_cell = xrd.read_elastic_cell(args.elastic_outcar)
    elif args.elastic_tensor:
        elastic = _read_elastic_tensor(args.elastic_tensor)
        elastic_cell = _elastic_tensor_file_cell(args.elastic_tensor)
    else:
        elastic = None
    if args.elastic_cell:
        if elastic is None:
            raise CLIError("--elastic-cell with --no-strain: no elastic constants are used, so there is no cell "
                           "of theirs to compare")
        elastic_cell = xrd.read_elastic_cell(args.elastic_cell)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    patterned, reference, record = xrd.sample_from_defects_file(
        _read_structure(args.bulk_structure), args.bulk_supercell, file, elastic_gpa=elastic,
        stress_sign=args.vasp_stress_sign, allow_charged=args.allow_charged, temperature=args.temperature,
        max_dropped=args.max_dropped, wavelength=args.wavelength, two_theta_range=tuple(args.two_theta),
        probe=args.probe, debye_waller=_debye_waller(args.debye_waller), resolution_deg=args.resolution,
        elastic_cell=elastic_cell,
    )
    _write_spectrum_json(patterned, output / "sample_xrd.json")
    _write_spectrum_json(reference, output / "bulk_xrd.json")
    print(f"Wrote {output / 'sample_xrd.json'} and bulk_xrd.json")
    for label, part in record["per_charge_state"].items():
        print(f"  {label}: {part['superlattice_reflections_dropped']} superlattice reflections of its cell dropped"
              + (f"; relaxation volume {part['relaxation_volume_A3']:+.3g} A^3" if "relaxation_volume_A3" in part
                 else ""))
    if "elastic_tensor_cell" in record:
        print(f"  elastic constants' cell: {record['elastic_tensor_cell']['note']}")
    if record["delta_a_over_a"] is not None:
        print(f"  delta a / a = {record['delta_a_over_a']:+.3e}  ({record['lattice_strain_from']})")
    else:
        print(f"  mean strain {record['mean_strain']}  ({record['lattice_strain_from']})")
    for row in record["strongest_reflections"]:
        verdict = "" if row["visible"] is None else ("  visible" if row["visible"] else "  below the resolution")
        print(f"  ({' '.join(str(i) for i in row['hkl'])}) at {row['two_theta_deg']:.3f} deg: shift "
              f"{row['shift_deg']:+.2e} deg, intensity {row['relative_intensity_change']:+.2e}{verdict}")
    if record["resolution_note"]:
        print(f"  ({record['resolution_note']})")
    return 0


def _cmd_xrd_plot(args: argparse.Namespace) -> int:
    from . import plotting
    from .core import Spectrum

    pattern = _read_spectrum_json(args.input)
    bulk = _read_spectrum_json(args.bulk) if args.bulk else None
    stored = (pattern.metadata or {}).get("bulk_pattern")
    if bulk is None and stored:
        bulk = Spectrum(positions=np.array(stored["positions"]), intensities=np.array(stored["intensities"]),
                        kind="xrd", units="deg", is_stick=True, labels=stored.get("labels"))
    output = args.output or str(Path(args.input).with_suffix(".png"))
    plotting.plot_xrd(pattern, bulk=bulk, filename=output)
    print(f"Wrote {output}")
    if bulk is not None:
        k = int(np.argmax(bulk.intensities))
        near = int(np.argmin(np.abs(pattern.positions - bulk.positions[k])))
        shift = float(pattern.positions[near] - bulk.positions[k])
        theta = np.radians(bulk.positions[k] / 2.0)
        print(f"  strongest reflection {(bulk.labels or [''])[k]} at {bulk.positions[k]:.4f} deg: shift {shift:+.3e} deg "
              f"(relative lattice change {-np.radians(shift) / (2 * np.tan(theta)):+.2e})")
    return 0


def _add_xrd_pattern_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--wavelength", default="CuKa", help="A, or a name: CuKa (default), MoKa, CuKa1, ...")
    parser.add_argument("--two-theta", type=float, nargs=2, default=(10.0, 90.0), metavar=("MIN", "MAX"))
    parser.add_argument("--probe", choices=("xray", "neutron"), default="xray")
    parser.add_argument("--debye-waller", action="append", default=None, metavar="ELEMENT=B",
                        help="Debye-Waller B (A^2), exp(-B s^2) with s = sin(theta)/lambda (repeatable)")


def _add_xrd_parser(techniques: argparse._SubParsersAction) -> None:
    parser = techniques.add_parser(
        "xrd", help="X-ray (or neutron) powder diffraction, and the average crystal at real defect concentrations",
    )
    stages = parser.add_subparsers(dest="stage", required=True)

    pattern = stages.add_parser("pattern", help="The powder pattern of a crystal structure")
    pattern.add_argument("--structure", required=True)
    pattern.add_argument("--bulk-structure", default=None,
                         help="The host, to recognise a defect supercell of it, whose pattern is refused")
    pattern.add_argument("--defect-supercell", action="store_true",
                         help="Draw a defect supercell's pattern anyway, labelled as not a sample's")
    pattern.add_argument("--output", default=None, help="Spectrum JSON to write")
    _add_xrd_pattern_args(pattern)
    pattern.set_defaults(func=_cmd_xrd_pattern)

    sample_stage = stages.add_parser(
        "sample", help="The pattern of the host with its defects at real concentrations: lattice shift (elastic "
                       "dipoles) and amplitudes, to first order in N",
    )
    sample_stage.add_argument("--bulk-structure", required=True, help="The host's crystal (primitive or conventional)")
    sample_stage.add_argument("--bulk-supercell", required=True,
                              help="The pristine supercell's fixed-cell run (OUTCAR), with the defects' settings")
    sample_stage.add_argument(
        "--defects", required=True, metavar="FILE",
        help="The shared --defects file; per defect dirs: {q: DIR} (or {xrd: {q: DIR}}), each a fixed-cell "
             "relaxation with its CONTCAR and OUTCAR",
    )
    elastic = sample_stage.add_mutually_exclusive_group(required=True)
    elastic.add_argument("--elastic", type=float, nargs=3, metavar=("C11", "C12", "C44"),
                         help="Cubic elastic constants, GPa")
    elastic.add_argument("--elastic-outcar", default=None, help="A VASP IBRION = 6, ISIF = 3 OUTCAR of the host")
    elastic.add_argument("--elastic-tensor", default=None, metavar="FILE",
                         help="A JSON file with the host's 6x6 elastic tensor in GPa, Voigt order xx yy zz yz xz xy: "
                              "a bare 6x6 list, or an object with it under 'elastic_gpa' (as "
                              "xrd.elastic_tensor_from_strains is written out; its 'cell' is then compared with "
                              "the host supercell's)")
    elastic.add_argument("--no-strain", action="store_true",
                         help="Leave the lattice unstrained: only the amplitudes change (recorded)")
    sample_stage.add_argument(
        "--elastic-cell", default=None, metavar="FILE",
        help="The cell the elastic constants were measured on, when they do not say: the OUTCAR of the run they "
             "came from (its cell and stress), or a structure file. Compared with the host supercell's and "
             "recorded; --elastic-outcar, and an --elastic-tensor file with 'cell', carry their own",
    )
    sample_stage.add_argument("--vasp-stress-sign", type=int, choices=(-1, 1), default=None,
                              help="Override the sign of VASP's printed stress (default -1, measured: VASP prints pressure; xrd.VASP_STRESS_SIGN); recorded")
    sample_stage.add_argument("--allow-charged", action="store_true",
                              help="Use charged cells' stress, whose pressure is not uniquely defined; recorded")
    sample_stage.add_argument("--resolution", type=float, default=None,
                              help="Your instrument's resolution in 2theta, degrees; none is built in")
    sample_stage.add_argument("--temperature", type=float, default=300.0)
    sample_stage.add_argument("--max-dropped", type=float, default=None)
    sample_stage.add_argument("--output-dir", default=".")
    _add_xrd_pattern_args(sample_stage)
    _add_allow_unconverged(sample_stage)
    sample_stage.set_defaults(func=_cmd_xrd_sample)

    plot = stages.add_parser("plot", help="Plot a pattern, or a sample's against its bulk with a zoom on the "
                                          "strongest reflection")
    plot.add_argument("--input", required=True)
    plot.add_argument("--bulk", default=None, help="A bulk pattern JSON (a sample's carries its own)")
    plot.add_argument("--output", default=None)
    _add_figure_style_args(plot)
    plot.set_defaults(func=_cmd_xrd_plot)


# ---------------------------------------------------------------------------
# sample: spectra at real defect concentrations
# ---------------------------------------------------------------------------

#: The technique-specific ``spec sample`` flags, by argparse name. Which
#: technique takes which, which it needs and the builder option each
#: becomes are its route's (``sample.ROUTES``); the rest are refused. The
#: filler flags (--fill and what goes with it) are checked together by
#: ``_check_model_options``.
_SAMPLE_FLAG_NAMES = {"linewidth": "--linewidth", "refractive_index": "--refractive-index", "fill": "--fill",
                      "bulk_tensors": "--bulk-tensors", "species": "--species", "level": "--level",
                      "radius": "--radius", "component": "--component", "perturbed_radius": "--perturbed-radius",
                      "bulk_fc": "--bulk-fc", "cutoff": "--cutoff", "model": "--model", "device": "--device",
                      "mlip_validation": "--mlip-validation", "mlip_relax": "--mlip-relax",
                      "no_conservative_check": "--no-conservative-check", "model_head": "--model-head",
                      "allow_level_mismatch": "--allow-level-mismatch", "dopant_edge": "--dopant-edge",
                      # paramagnetic_nmr
                      "shift_temperature": "--shift-temperature", "spin": "--spin", "g_electron": "--g-electron",
                      "core_polarisation": "--core-polarisation", "orbital_shift": "--orbital-shift",
                      "orbital_shift_source": "--orbital-shift-source", "bulk_shielding": "--bulk-shielding"}
_SAMPLE_FLAG_NAMES["efg_quantity"] = "--efg-quantity"  # sample.ROUTES["efg"]
_SAMPLE_FLAG_NAMES.update({"dopant_line": "--dopant-line", "reference_compound": "--reference-compound",  # xps
                           "reference_alignment": "--reference-alignment", "reference_be": "--reference-be"})


def _sample_options(args: argparse.Namespace) -> dict:
    """The builder options of ``--technique`` from the flags, refusing
    flags that belong to another technique and missing ones it needs, as
    its route says (``sample.ROUTES``). Every flag accepted here reaches
    the builder; none is dropped."""
    from .sample import ROUTES

    technique = args.technique
    if (getattr(args, "backend", "vasp") or "vasp") != "vasp":
        raise CLIError(
            f"spec sample does not take --backend {args.backend}: whole-cell model modes need one force model "
            "per defect and charge state, which a single --model cannot be. For an MLIP-completed "
            "--displace-within calculation use --fill mlip --model M (the model fills the atoms outside R); "
            "for whole-cell model spectra run 'spec ir parse --backend nep' per state"
        )
    route = ROUTES[technique]
    allowed = set(route.flags)
    given = {key for key in _SAMPLE_FLAG_NAMES
             if getattr(args, key, None) not in (None, False, "clamped") and not (key == "component" and
                                                                                  args.component == "isotropic")}
    stray = sorted(given - allowed)
    if stray:
        # A site route's R (--radius) is its perturbed radius.
        why = (" (their radius R is the perturbed radius: give --radius)" if "perturbed_radius" in stray
               and "radius" in allowed else "")
        raise CLIError(f"{', '.join(_SAMPLE_FLAG_NAMES[k] for k in stray)} do not apply to --technique "
                       f"{technique}{why}")
    standing_in = {route.stands_for[k] for k in route.stands_for if getattr(args, k, None)}
    missing = [_SAMPLE_FLAG_NAMES[k] for k in route.required
               if getattr(args, k, None) is None and k not in standing_in]
    if missing:
        raise CLIError(f"--technique {technique} needs {', '.join(missing)}")
    options: dict = {}
    for flag, option in route.flags.items():
        if option is None:  # a filler's, read by _filler_from_args with --fill
            continue
        if flag == "fill":
            options[option] = _filler_from_args(args, directory_check=False)
            continue
        value = getattr(args, flag, None)
        if flag in route.defaults and not value:
            value = route.defaults[flag]
        options[option] = value
    return options


def _scan_values(scan: list[str]) -> tuple[str, list]:
    from .sample import SCAN_PARAMETERS

    parameter, raw = scan[0], scan[1:]
    if parameter not in SCAN_PARAMETERS:
        raise CLIError(f"--scan {parameter}? The conditions are {', '.join(SCAN_PARAMETERS)}")
    if not raw:
        raise CLIError(f"--scan {parameter} needs values")
    if parameter == "chempot_limit":
        return parameter, raw
    try:
        return parameter, [float(v) for v in raw]
    except ValueError as exc:
        raise CLIError(f"--scan {parameter}: {exc}") from None


def _cmd_sample(args: argparse.Namespace) -> int:
    from . import defects_file, plotting, sample

    if args.technique in sample.NOT_A_SAMPLE_SUM:
        raise CLIError(sample.NOT_A_SAMPLE_SUM[args.technique])
    rules = None
    if args.measured is None:
        stray = [flag for dest, flag in _COMPARE_RULE_FLAGS.items() if getattr(args, dest, None) is not None]
        if stray:
            raise CLIError(f"{', '.join(stray)} are rules of the comparison with a measured spectrum: give --measured")
    else:
        if args.scan:
            raise CLIError("--measured compares one sample spectrum: with --scan, compare a point's "
                           "sample_<technique>_<parameter>_<value>.json with 'spec compare'")
        rules = _compare_rules(args)
    options = _sample_options(args)
    try:
        file = defects_file.read_defects_file(args.defects, defect_keys=sample.SAMPLE_DEFECT_KEYS,
                                              top_level_keys=sample.SAMPLE_TOP_LEVEL_KEYS)
        for name in file.defects:
            sample.technique_dirs(file, name, args.technique)
    except defects_file.DefectsFileError as exc:
        raise CLIError(str(exc)) from None
    technique = args.technique
    scan_parameter, scan_values = _scan_values(args.scan) if args.scan else (None, [])
    if args.scale_defects is not None and scan_parameter != "concentration_scale":
        raise CLIError("--scale-defects names what --scan concentration_scale scales: give that scan")
    if args.scan_labels is not None:
        if not args.scan:
            raise CLIError("--scan-labels label the points of a --scan: give one")
        if len(args.scan_labels) != len(scan_values):
            raise CLIError(f"--scan-labels gives {len(args.scan_labels)} labels for {len(scan_values)} --scan values")
    if scan_parameter == "concentration_scale":
        try:  # a name it cannot scale is a usage error, refused before any spectrum is built
            for value in scan_values:
                file.scaling({"concentration_scale": value, "scaled_defects": args.scale_defects})
        except ValueError as exc:
            raise CLIError(f"--scan concentration_scale: {exc}") from None
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if args.scan:
        parameter, values = scan_parameter, scan_values
        labels = args.scan_labels or [None] * len(values)
        series = parameter == "concentration_scale"
        points = sample.scan(technique, args.bulk, file, parameter, values, temperature=args.temperature,
                             max_dropped=args.max_dropped, options=options,
                             scaled_defects=args.scale_defects if series else None)
        rows, refused = [], 0
        for (value, result), label in zip(points, labels):
            if isinstance(result, sample.RefusedPoint):
                refused += 1
                rows.append({"value": value, **({"label": label} if label is not None else {}), **result.record()})
                continue
            signal = float(np.abs(result.defect_signal).max())
            spectrum_file = f"sample_{technique}_{parameter}_{value}.json"
            rows.append({"value": value, **({"label": label} if label is not None else {}), "defect_signal": signal,
                         "relative_to_bulk_maximum": signal / max(float(np.abs(result.bulk.intensities).max()), 1e-300),
                         "defects": {name: {k: d[k] for k in ("defect_concentration_cm-3", "fractions", "fermi_level_eV", "kind")}
                                     for name, d in result.checks["defects"].items()},
                         "overlap_probability": result.checks["overlap_probability"],
                         "spectrum": spectrum_file})
            if series:
                scaled = next(iter(result.checks["defects"].values()))["population"]["concentration_scale"]
                rows[-1].update({"scaled_defects": scaled["scaled_defects"], "neutrality": scaled["neutrality"]})
            if label is not None:
                result.sample.metadata["scan_label"] = label
            _write_spectrum_json(result.sample, output / spectrum_file)
        (output / f"scan_{technique}_{parameter}.json").write_text(json.dumps(
            {"technique": technique, "parameter": parameter, "points": rows}, indent=1, default=_json_default))
        figure = output / f"scan_{technique}_{parameter}.png"
        if refused == len(points):
            print(f"Scanned {parameter} over {len(values)} values: every point refused (above a supercell's own "
                  f"concentration), so no figure; wrote scan_{technique}_{parameter}.json")
        else:
            plotting.plot_sample_scan(points, parameter, labels=args.scan_labels, filename=str(figure))
            series_figure = output / f"series_{technique}_{parameter}.png"
            plotting.plot_sample_series(points, parameter, labels=args.scan_labels, filename=str(series_figure))
            print(f"Scanned {parameter} over {len(values)} values: wrote {figure}, {series_figure} and "
                  f"scan_{technique}_{parameter}.json"
                  + (f"; {refused} refused (above a supercell's own concentration)" if refused else ""))
        for row in rows:
            point = f"{row['value']}" + (f" ({row['label']})" if "label" in row else "")
            if "refused" in row:
                print(f"  {point}: refused: {row['defect']} at {row['defect_concentration_cm-3']:.3g} cm^-3 is above "
                      f"its supercell's own {row['supercell_defect_concentration_cm-3']:.3g} cm^-3")
            else:
                print(f"  {point}: defect signal {row['relative_to_bulk_maximum']:.3g} of the bulk's maximum")
        return 0

    result = sample.sample_from_file(technique, args.bulk, file, temperature=args.temperature,
                                     max_dropped=args.max_dropped, options=options)
    table = sample.visibility_table(result, detection_limit=args.detection_limit,
                                    absolute_detection_limit=args.absolute_detection_limit, threshold=args.threshold)
    result.sample.metadata["visibility"] = table
    _write_spectrum_json(result.sample, output / f"sample_{technique}.json")
    _write_spectrum_json(result.bulk, output / f"bulk_{technique}.json")
    parts = output / f"contributions_{technique}"
    parts.mkdir(exist_ok=True)
    for label, part in result.contributions.items():
        safe = label.replace(", q = ", "_q").replace("+", "p").replace("-", "m").replace(" ", "_")
        _write_spectrum_json(part, parts / f"{safe}.json")
    (output / f"visibility_{technique}.md").write_text(_visibility_markdown(technique, result, table))
    figure = output / f"sample_{technique}.png"
    plotting.plot_sample_spectrum(result, filename=str(figure))
    print(f"Wrote {output / f'sample_{technique}.json'}, {figure} and visibility_{technique}.md")
    if rules is not None:
        computed_file = output / f"sample_{technique}.json"
        overlay, _, agreed = _write_comparison(
            result.sample, computed_file, args.measured, output,
            f"sample_{technique}_vs_{_file_stem(args.measured)}", rules, computed_label="sample",
            figure_format=getattr(args, "figure_format", None))
        _print_comparison(overlay, agreed)
    for name, record in result.checks["defects"].items():
        fractions = ", ".join(f"q = {q}: {f:.3g}" for q, f in record["fractions"].items())
        print(f"  {name}: {record['defect_concentration_cm-3']:.3g} cm^-3 ({record['concentration_from']}); {fractions}")
    print(f"  probability that a defect has another within its perturbed region: "
          f"{result.checks['overlap_probability']:.2g}")
    if result.checks.get("mean_shift_eV") is not None:  # xps --dopant-line
        reference, absolute = result.checks["reference"], result.checks["mean_binding_energy_eV"]
        print(f"  {reference['element']} {reference['level']}: mean shift {result.checks['mean_shift_eV']:+.3f} eV "
              f"from {reference['formula']} ({reference['reference_dir']})"
              + (f"; binding energy {absolute:.2f} eV" if absolute is not None else ""))
    for row in table["rows"]:
        verdict = "" if row["visible"] is None else ("; visible" if row["visible"] else "; not visible")
        print(f"  {row['xmin']:.4g}-{row['xmax']:.4g} {result.sample.units}: defects {row['relative_to_bulk']:.3g} "
              f"of the bulk{verdict}")
    if table["note"]:
        print(f"  ({table['note']})")
    return 0


def _visibility_markdown(technique: str, result, table: dict) -> str:
    units = result.sample.units
    lines = [f"# {technique}: where the defects show", "",
             f"Windows from the {table['windows_from']} (threshold {table['threshold']:g}); "
             + (table["note"] or (f"detection limit {table['detection_limit']:g} of the bulk"
                                  if table["detection_limit"] is not None else
                                  f"detection limit {table['absolute_detection_limit']:g} "
                                  f"{table['intensity_units'] or ''}")) + ".", "",
             f"| window ({units}) | defect signal | bulk | defects / bulk | visible |", "|---|---|---|---|---|"]
    for row in table["rows"]:
        visible = "—" if row["visible"] is None else ("yes" if row["visible"] else "no")
        lines.append(f"| {row['xmin']:.4g}–{row['xmax']:.4g} | {row['defect_signal']:.3g} | {row['bulk']:.3g} | "
                     f"{row['relative_to_bulk']:.3g} | {visible} |")
    if not table["rows"]:
        lines.append("| no window above the threshold | | | | |")
    return "\n".join(lines) + "\n"


def _add_sample_parser(subparsers: argparse._SubParsersAction) -> None:
    from .sample import TECHNIQUES

    parser = subparsers.add_parser(
        "sample",
        help="A spectrum at real defect concentrations: the bulk plus each defect and charge state at its "
             "concentration (docs/techniques.md)",
    )
    # pl and tas stay accepted so they get their own explanation, but they
    # are not sample mixtures and the help does not list them as such.
    parser.add_argument("--technique", required=True, choices=(*TECHNIQUES, "pl", "tas"),
                        metavar="{" + ",".join(TECHNIQUES) + "}",
                        help="The technique to mix: " + ", ".join(TECHNIQUES) + ". Not 'pl' or 'tas': PL is not "
                             "a sum over defects, and TAS at real concentrations is 'spec tas defect --defects "
                             "FILE' (both are refused here with that explanation)")
    parser.add_argument("--bulk", required=True, help="The bulk calculation of that technique")
    parser.add_argument(
        "--defects", required=True, metavar="FILE",
        help="The --defects file of 'spec tas defect' (YAML/JSON): per defect a concentration or a doped block, "
             "and dirs: {q: DIR} (or dirs: {technique: {q: DIR}}); for IR, optionally born_from: {q: DIR}, the "
             "neutral Born-charge donor of each charged state; paths relative to the file (docs/cookbook.md)",
    )
    parser.add_argument("--temperature", type=float, default=300.0, help="Measurement temperature, K")
    parser.add_argument("--max-dropped", type=float, default=None,
                        help="How much of a defect may sit in charge states with no directory before it is refused "
                             "(default 1e-3; recorded)")
    parser.add_argument("--linewidth", type=float, default=None,
                        help="IR, Raman (cm^-1), NMR (ppm), XPS (eV), Moessbauer (mm/s), EFG (MHz, or none "
                             "for eta): FWHM of every line, Lorentzian")
    parser.add_argument("--refractive-index", type=float, default=None,
                        help="IR: the host's refractive index at these wavenumbers (default sqrt(eps_inf); recorded)")
    parser.add_argument("--species", default=None, help="NMR, XPS, EFG: the element observed")
    parser.add_argument("--level", default=None, help="XPS: the core level, e.g. 3d")
    parser.add_argument("--efg-quantity", default=None, choices=("c_q", "eta"),
                        help="EFG: the site distribution of |C_Q| (MHz, the default) or of eta (dimensionless)")
    parser.add_argument("--radius", type=float, default=None,
                        help="NMR, XPS, XAS, Moessbauer, EFG: the sites within R of the defect are its own (A, default 6; XAS: "
                             "at most the setup's --max-radius)")
    parser.add_argument("--dopant-edge", default=None, metavar="ELEMENT",
                        help="XAS: the edge of a dopant the host has not (e.g. Ti): the average over every dopant "
                             "absorber, weighted by concentration; no bulk term, no excess")
    parser.add_argument("--dopant-line", default=None, metavar="ELEMENT",
                        help="XPS: the --level line of a dopant the host has not (e.g. Mo), averaged per dopant atom "
                             "and weighted by concentration, on an axis of shifts from --reference-compound; no bulk "
                             "term, no excess; stands for --species")
    parser.add_argument("--reference-compound", default=None, metavar="DIR",
                        help="XPS --dopant-line: the 'spec xps setup' run of a compound of that element (MoO2, "
                             "MoO3), at the defect cells' settings (functional, U, ENCUT, POTCARs: checked)")
    parser.add_argument("--reference-alignment", type=float, default=None, metavar="EV",
                        help="XPS --dopant-line: the reference compound's potential alignment C, as the defects "
                             "file's alignment: two crystals share no far field, so it is given, not computed (0: "
                             "each cell's own average potential); recorded")
    parser.add_argument("--reference-be", type=float, default=None, metavar="EV",
                        help="XPS --dopant-line: the reference's measured binding energy at --level (e.g. 229.0), "
                             "for absolute binding energies, recorded beside the shifts")
    parser.add_argument("--perturbed-radius", type=float, default=None,
                        help="For the overlap check: the radius each defect perturbs (A; default half its "
                             "supercell's smallest width, or --radius)")
    parser.add_argument("--component", default="isotropic", help="UV-Vis, EELS: the dielectric component")
    parser.add_argument("--bulk-tensors", default=None, help="Raman, atomic route: the bulk's tensors (as raman parse)")
    para = parser.add_argument_group(
        "paramagnetic_nmr", "Fermi-contact + orbital shifts by the Curie law (docs/paramagnetic.md); --bulk and each "
        "state's dirs are hyperfine (LHYPERFINE) runs; per state, spin: {q: S} and shielding_dirs: {q: DIR}; "
        "for mixed centres, group_spins: {q: {GROUP: S}}, flip_dirs: {q: {GROUP: DIR}} and group_sites")
    para.add_argument("--shift-temperature", type=float, default=None, metavar="K",
                      help="paramagnetic_nmr: the temperature the shifts are measured at (no default: they go as "
                           "1/T; --temperature is the defects' own)")
    para.add_argument("--spin", type=float, default=None, metavar="S",
                      help="paramagnetic_nmr: S of the host's magnetic centres, and of a state's without spin: {q: S}")
    para.add_argument("--g-electron", type=float, default=None, metavar="G", help="paramagnetic_nmr: electron g-factor")
    para.add_argument("--core-polarisation", choices=("yes", "no"), default=None,
                      help="paramagnetic_nmr: add VASP's core term A_1c to A_tot")
    para.add_argument("--orbital-shift", type=float, default=None, metavar="PPM",
                      help="paramagnetic_nmr: the species' orbital shift (0 with --orbital-shift-source omitted is "
                           "the usual honest answer)")
    para.add_argument("--orbital-shift-source", default=None, metavar="TEXT",
                      help="paramagnetic_nmr: where --orbital-shift came from (required even when it is 0)")
    para.add_argument("--bulk-shielding", default=None, metavar="DIR",
                      help="paramagnetic_nmr: the bulk's shielding (LCHIMAG) run, for each atom's orbital shift "
                           "against the bulk's mean, with shielding_dirs for every state")
    limits =parser.add_mutually_exclusive_group()
    limits.add_argument("--detection-limit", type=float, default=None,
                        help="Smallest change a measurement resolves, as a fraction of the bulk in each window")
    limits.add_argument("--absolute-detection-limit", type=float, default=None,
                        help="Smallest change a measurement resolves, in the spectrum's own units")
    parser.add_argument("--threshold", type=float, default=0.05, help="Window threshold (windows.interesting_windows)")
    parser.add_argument("--scan", nargs="+", default=None, metavar="CONDITION VALUE",
                        help="annealing_temperature T1 T2 ..., chempot_limit L1 L2 ..., dark_fermi_level E1 E2 ..., "
                             "or concentration_scale S1 S2 ...: a concentration series, each fixed total times S "
                             "with neutrality re-solved at them (a point above a supercell's own concentration is "
                             "recorded as refused)")
    parser.add_argument("--scale-defects", nargs="+", default=None, metavar="DEFECT",
                        help="With --scan concentration_scale: the defects whose totals scale (file names or doped's; "
                             "default every doped fixed_concentrations total, or without one every file "
                             "concentration). A defect doped solves freely is refused")
    parser.add_argument("--scan-labels", nargs="+", default=None, metavar="LABEL",
                        help="One label per --scan value (x=0.01 x=0.05 ...), recorded with each point and drawn")
    parser.add_argument("--output-dir", default=".")
    compare = parser.add_argument_group(
        "against a measured spectrum", "With --measured, also compare_sample_<technique>_vs_<measured>.png and .json "
        "(as 'spec compare'; docs/measured.md). The rules below need --measured")
    compare.add_argument("--measured", default=None, metavar="SIDECAR",
                         help="A measured spectrum's YAML sidecar (measured.read_measured), read in the sample's units")
    _add_compare_rule_args(compare, sample=True)
    _add_fill_args(parser)
    _add_figure_style_args(parser)
    _add_allow_unconverged(parser)
    parser.set_defaults(func=_cmd_sample)


# ---------------------------------------------------------------------------
# compare: a computed spectrum against a measured one
# ---------------------------------------------------------------------------

#: The comparison's rule flags (dest: flag), shared by 'spec compare' and 'spec sample --measured'.
_COMPARE_RULE_FLAGS = {
    "align": "--align", "shift": "--shift", "edge_windows": "--edge-windows", "peak_window": "--peak-window",
    "computed_peak_window": "--computed-peak-window", "normalise": "--normalise", "host_window": "--host-window",
    "tolerance": "--tolerance", "prominence": "--prominence", "troughs": "--troughs", "x_range": "--x-range",
}


def _add_compare_rule_args(parser, *, sample: bool = False) -> None:
    """The stated rules of ``measured.agreement``, as flags. Defaults are
    applied in ``_compare_rules``, so ``spec sample`` can tell a flag given
    without --measured."""
    from .measured import ALIGNMENTS, NORMALISATIONS

    parser.add_argument("--align", choices=ALIGNMENTS, default=None,
                        help="How the computed spectrum is moved onto the measured axis (default none): a stated "
                             "--shift, the edges' half steps (--edge-windows), or the highest points in "
                             "--peak-window. Nothing is fitted")
    parser.add_argument("--shift", type=float, default=None, help="--align shift: the shift, in x units")
    parser.add_argument("--edge-windows", type=float, nargs=4, default=None,
                        metavar=("PRE_START", "PRE_END", "POST_START", "POST_END"),
                        help="--align edge_half_step, --normalise edge_step: the pre- and post-edge windows, as "
                             "offsets from the steepest rise (x units)")
    parser.add_argument("--peak-window", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                        help="--align reference_peak: the window of the peak that meets its partner (measured axis)")
    parser.add_argument("--computed-peak-window", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                        help="--align reference_peak: the computed peak's window on its own axis, if elsewhere")
    parser.add_argument("--normalise", choices=NORMALISATIONS, default=None,
                        help="How each side is scaled (default max: by its own largest magnitude over the "
                             "compared range)")
    parser.add_argument("--host-window", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                        help="--normalise host_peak: the host peak's window on the measured axis")
    parser.add_argument("--tolerance", type=float, default=None,
                        help="The largest |x_computed - x_measured| of a matched peak pair, in x units"
                             + (" (needed with --measured)" if sample else " (required)"))
    parser.add_argument("--prominence", type=float, default=None,
                        help="Peaks: scipy find_peaks prominence as a fraction of each side's range (default 0.05)")
    parser.add_argument("--troughs", action="store_true", default=None, help="Match minima as well as maxima")
    parser.add_argument("--x-range", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                        help="Compare only there (measured axis)")


def _compare_rules(args: argparse.Namespace) -> dict:
    """``measured.agreement``'s keywords from the rule flags, with its defaults."""
    if args.tolerance is None:
        raise CLIError("a comparison needs --tolerance: the largest |x_computed - x_measured| of a matched peak "
                       "pair, in x units (no default: it is the measurement's resolution, not the package's)")
    windows = None
    if args.edge_windows is not None:
        windows = {"pre": tuple(args.edge_windows[:2]), "post": tuple(args.edge_windows[2:])}
    return {"tolerance": args.tolerance, "alignment": args.align or "none", "shift": args.shift,
            "edge_windows": windows,
            "peak_window": None if args.peak_window is None else tuple(args.peak_window),
            "computed_peak_window": None if args.computed_peak_window is None else tuple(args.computed_peak_window),
            "normalisation": args.normalise or "max",
            "host_window": None if args.host_window is None else tuple(args.host_window),
            "prominence": 0.05 if args.prominence is None else args.prominence, "troughs": args.troughs,
            "x_range": None if args.x_range is None else tuple(args.x_range)}


def _file_stem(path) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", Path(path).stem)


def _write_comparison(computed: Spectrum, computed_file, sidecar, output: Path, name: str, rules: dict, *,
                      fwhm: float | None = None, lineshape: str = "lorentzian", computed_label: str = "computed",
                      measured_label: str = "measured", xlim=None, figure_format: str | None = None) -> tuple:
    """``compare_<name>.<format>`` and ``compare_<name>.json`` in ``output``:
    the measured spectrum read in the computed one's units (exact
    conversions only, measured.convert_x), a stick spectrum broadened by
    the stated ``fwhm``, then ``measured.agreement`` by ``rules`` and the
    overlay. Returns ``(figure, record, result)``."""
    import hashlib

    from . import plotting
    from ._code_identity import code_identity
    from .measured import agreement, broaden, canonical_x_units, caption, read_measured, residual

    units = canonical_x_units(computed.units)
    if units != computed.units:
        computed = Spectrum(positions=computed.positions, intensities=computed.intensities, kind=computed.kind,
                            units=units, is_stick=computed.is_stick, labels=computed.labels,
                            metadata=computed.metadata)
    measured = read_measured(sidecar, x_units=units)
    if measured.kind != computed.kind:
        raise CLIError(f"{sidecar} is a measured {measured.kind!r} spectrum and {computed_file} a computed "
                       f"{computed.kind!r} one: compare a spectrum with its own kind")
    if computed.is_stick and fwhm is None:
        raise CLIError(f"{computed_file} is a stick spectrum: give --fwhm (and --lineshape) to broaden it by a "
                       "stated width (nothing here chooses one)")
    if not computed.is_stick and fwhm is not None:
        raise CLIError(f"{computed_file} is already a curve: --fwhm would smear it twice")
    if fwhm is not None:
        computed = broaden(computed, fwhm=fwhm, shape=lineshape, measured=measured,
                           shift=rules["shift"] if rules["alignment"] == "shift" else 0.0)
    result = agreement(computed, measured, **rules)
    output.mkdir(parents=True, exist_ok=True)
    figure = output / f"compare_{name}.{figure_format or 'png'}"
    plotting.plot_measured_overlay(computed, measured, result=result, computed_label=computed_label,
                                   measured_label=measured_label, xlim=xlim, filename=str(figure))
    computed_record = {"file": str(computed_file), "kind": computed.kind, "units": computed.units,
                       "quantity": (computed.metadata or {}).get("quantity"),
                       "broadening": (computed.metadata or {}).get("broadening") if fwhm is not None else None}
    if computed_file is not None and Path(computed_file).is_file():
        computed_record["file_sha256"] = hashlib.sha256(Path(computed_file).read_bytes()).hexdigest()
    measured_record = {key: measured.metadata.get(key) for key in (
        "sidecar", "file", "file_sha256", "technique", "source", "conditions", "x_units_in_file", "x_conversion",
        "quantity", "intensity_units", "y_per_x", "y_jacobian_applied")}
    residuals = {}
    for at in ("aligned", "zero_shift"):
        x, y = residual(result, at)
        residuals[at] = {"x": x, "measured_minus_computed": y}
    record = {"name": name, "figure": figure.name, "units": result.units, "computed": computed_record,
              "measured": measured_record, "caption": caption(result), "agreement": result.as_dict(),
              "residual": residuals, "code": code_identity()}
    (output / f"compare_{name}.json").write_text(json.dumps(record, indent=1, default=_json_default))
    return figure, record, result


def _print_comparison(figure: Path, result) -> None:
    from .plotting import _overlay_metrics_line

    shift = f"shift {result.alignment['shift']:+.4g} {result.units}"
    print(f"Wrote {figure} and {figure.with_suffix('.json').name}")
    print(f"  {_overlay_metrics_line(shift, result.aligned)}")
    print(f"  {_overlay_metrics_line('no shift', result.zero_shift)}")


def _cmd_compare(args: argparse.Namespace) -> int:
    path = Path(args.computed)
    try:
        computed = _read_spectrum_json(path)
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError):
        raise CLIError(f"{path}: not a spectrum JSON (positions, intensities, kind, units, is_stick), as the "
                       "package writes from 'parse', 'spec sample' or a scan point") from None
    name = args.name or f"{_file_stem(path)}_vs_{_file_stem(args.measured)}"
    figure, _, result = _write_comparison(
        computed, path, args.measured, Path(args.output_dir), name, _compare_rules(args), fwhm=args.fwhm,
        lineshape=args.lineshape, computed_label=args.computed_label, measured_label=args.measured_label,
        xlim=args.xlim, figure_format=args.figure_format)
    _print_comparison(figure, result)
    return 0


def _add_compare_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "compare",
        help="A computed spectrum over a measured one, with the residual and the agreement at the stated "
             "alignment and at zero shift (docs/measured.md)",
    )
    parser.add_argument("--computed", required=True, metavar="FILE",
                        help="A spectrum JSON the package wrote: sample_<technique>.json, a per-state parse, or a "
                             "scan point")
    parser.add_argument("--measured", required=True, metavar="SIDECAR",
                        help="The measured spectrum's YAML sidecar (docs/measured.md); read in the computed "
                             "spectrum's units, by exact conversions only")
    _add_compare_rule_args(parser)
    parser.add_argument("--fwhm", type=float, default=None,
                        help="A stick spectrum only (a per-state parse): broaden each stick to this FWHM, x units "
                             "(required for one, refused for a curve)")
    parser.add_argument("--lineshape", choices=("lorentzian", "gaussian"), default="lorentzian",
                        help="With --fwhm: the line shape (default lorentzian)")
    parser.add_argument("--name", default=None,
                        help="Writes compare_<name>.png and .json (default <computed stem>_vs_<measured stem>)")
    parser.add_argument("--output", dest="output_dir", default=".", metavar="DIR", help="Directory to write to")
    parser.add_argument("--computed-label", default="computed", help="Legend label of the computed spectrum")
    parser.add_argument("--measured-label", default="measured", help="Legend label of the measured spectrum")
    parser.add_argument("--xlim", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                        help="x window (default the measured range, or --x-range)")
    _add_figure_style_args(parser)
    parser.set_defaults(func=_cmd_compare)


# ---------------------------------------------------------------------------
# raman
# ---------------------------------------------------------------------------


def _build_mode_filter(args: argparse.Namespace, structure):
    """A ``mode_filter(index, freq_cm1) -> bool`` from the common
    "frequency window + defect-localisation" pattern documented in
    ``raman.generate_raman_displacements``'s own docstring -- the
    ``mode_filter`` parameter itself is an opaque callable in the Python
    API, so this is the CLI's own translation of the *documented common
    case* into flags, not the full generality of an arbitrary callable.
    ``None`` (no filtering beyond the default acoustic/imaginary cut) if
    none of the filtering flags were given.
    """
    if args.freq_min is None and args.freq_max is None and args.defect_frac_coords is None:
        return None, None

    freq_min = args.freq_min if args.freq_min is not None else 0.0
    freq_max = args.freq_max if args.freq_max is not None else float("inf")
    description_parts = [f"{freq_min:g}-{freq_max:g} cm^-1" if freq_max != float("inf") else f">= {freq_min:g} cm^-1"]

    site_indices = None
    if args.defect_frac_coords is not None:
        from .geometry import sites_within

        radius = 5.0 if args.localization_radius is None else args.localization_radius
        min_weight = 0.3 if args.min_weight is None else args.min_weight
        site_indices = sites_within(structure, args.defect_frac_coords, radius)
        description_parts.append(
            f"localization_ratio(sites within {radius:g} Ang of defect) > {min_weight:g}"
        )

    def _mode_filter(index: int, freq_cm1: float) -> bool:
        if not (freq_min <= freq_cm1 <= freq_max):
            return False
        if site_indices is not None:
            from .phonons import localization_ratio

            eigendisplacement = args.__eigendisplacements__[index]
            if localization_ratio(eigendisplacement, site_indices) <= min_weight:
                return False
        return True

    return _mode_filter, " AND ".join(description_parts)


def _require_mode_cell(ir_dir, structure, ir_flag: str, what: str) -> None:
    """Refuse a structure that is not the cell the modes were computed on:
    same atom count, same species in the same order, same lattice
    (component by component, as the Born-charge donor check), and the same
    positions within ``ir.MODE_CELL_POSITION_TOLERANCE_ANG``. Equal counts
    alone do not make two cells the same: the eigendisplacements are
    applied per atom, by index."""
    from . import ir

    try:
        ir.require_same_cell(ir.mode_cell(ir_dir), structure, f"{ir_flag} {ir_dir}", what)
    except ValueError as exc:
        raise CLIError(str(exc)) from None


def _check_localisation_flags(args: argparse.Namespace) -> None:
    """--localization-radius and --min-weight shape the localisation cut,
    which only exists with --defect-frac-coords."""
    if args.defect_frac_coords is None:
        given = [flag for flag, key in (("--localization-radius", "localization_radius"),
                                        ("--min-weight", "min_weight")) if getattr(args, key) is not None]
        if given:
            raise CLIError(f"{', '.join(given)} set the localisation cut, which needs --defect-frac-coords")


def _print_model_summary(provenance: dict) -> None:
    """The whole-cell model route's checks, wherever its modes are used."""
    record = provenance[provenance["backend"]]
    model = record.get("model") or {}
    raw = record.get("raw") or {}
    print(f"  Whole-cell model modes: {model.get('name', record.get('provider'))} "
          f"(device {model.get('device_effective', 'unknown')}); {record['n_force_calls_total']} force calls")
    print(f"  raw reciprocity {raw.get('largest_asymmetry_ev_per_ang2', float('nan')):.3g} eV/A^2 "
          f"({record['reciprocity_check']['status']}); raw acoustic sum rule "
          f"{raw.get('acoustic_sum_rule_residual_ev_per_ang2', float('nan')):.3g} eV/A^2; residual force "
          f"{record['residual_force_max_ev_per_ang']:.3g} eV/A")
    print(f"  charge: {record['charge_check']['status']}; validated: {record['validated']} "
          f"({record['validation_status']})")


def _cmd_raman_setup(args: argparse.Namespace) -> int:
    from . import ir, raman

    structure = _setup_structure(args, "raman")
    kpoints = _parse_kpoints(args.kpoints)
    raman_incar_settings = _inherited_incar_settings(args, _incar_overrides_with_shortcuts(args))

    _check_localisation_flags(args)
    # Same cell first (cheap), then the mode-source options, and only then
    # is a model loaded or a Hessian built.
    _require_mode_cell(args.ir_dir, structure, "--ir-dir", "the structure being set up")
    freqs_cm1, eigendisplacements, mode_source = ir.gamma_modes(
        args.ir_dir, **_mode_source_from_args(args, args.ir_dir))
    args.__eigendisplacements__ = eigendisplacements  # threaded into the mode_filter closure
    mode_filter, mode_filter_description = _build_mode_filter(args, structure)
    _vprint(args, f"({freqs_cm1.size} Gamma-point modes available from {args.ir_dir}, "
                  f"{mode_source['mode_source'].replace('_', ' ')})")
    if mode_source["mode_source"] == "partial_hessian":
        print(f"Modes from a partial Hessian ({args.ir_dir}): "
              f"{mode_source['partial_hessian']['note']}")
    if mode_source["mode_source"] == "hybrid_hessian":
        print(f"Modes from a hybrid Hessian ({args.ir_dir}):")
        _print_hybrid_summary(mode_source)
    if mode_source.get("backend", "vasp") != "vasp":
        _print_model_summary(mode_source)

    def _setup(output_dir: Path) -> dict:
        return raman.generate_raman_calculation(
            structure, freqs_cm1, eigendisplacements, output_dir,
            step=args.step, mode_filter=mode_filter, mode_filter_description=mode_filter_description,
            raman_incar_settings=raman_incar_settings or None, kpoints=kpoints, potcar_path=args.potcar,
            epsilon_method=args.epsilon_method, mode_source=mode_source,
        )

    return _run_setup(args, _setup, structure)


#: The flags of the tensor-model route only: the displacement step and the
#: mode filter it evaluates eps for (``tensor_raman_spectrum``).
_TENSOR_ROUTE_FLAGS = (("--step", "parse_step"), ("--freq-min", "freq_min"), ("--freq-max", "freq_max"),
                       ("--defect-frac-coords", "defect_frac_coords"),
                       ("--localization-radius", "localization_radius"), ("--min-weight", "min_weight"))


def _refuse_given(args: argparse.Namespace, flags, why: str) -> None:
    given = [flag for flag, key in flags if getattr(args, key, None) not in (None, False)]
    if given:
        raise CLIError(f"{', '.join(given)} {why}")


def _cmd_raman_parse(args: argparse.Namespace) -> int:
    from . import raman

    backend = getattr(args, "backend", "vasp") or "vasp"
    if backend != "vasp":
        return _raman_parse_from_tensor_model(args, backend)
    if args.tensor_model:
        raise CLIError("--tensor-model belongs to --backend nep")
    if bool(args.dir) == bool(args.ir_dir):
        raise CLIError(
            "give --dir (a 'spec raman setup' directory, per-mode Raman) or --ir-dir (a "
            "'spec ir setup --with-epsilon' directory: every mode from atomic Raman tensors, "
            "or with --projection from the bulk's Gamma modes)"
        )
    _refuse_given(args, _TENSOR_ROUTE_FLAGS,
                  "belong to --backend nep (a tensor model evaluated at chosen modes); a DFT route parses "
                  "the eps runs that were set up, for the modes chosen at setup")
    if args.ir_dir:
        return _raman_parse_from_ir(args)
    if args.projection or args.bulk_tensors or args.fill != "clamped" or args.bulk_fc or args.modes_from:
        raise CLIError("--projection, --bulk-tensors, --modes-from and --fill go with --ir-dir, not --dir")
    _refuse_given(args, (("--model", "model"), ("--device", "device"), ("--mlip-validation", "mlip_validation"),
                         ("--mlip-relax", "mlip_relax"), ("--no-conservative-check", "no_conservative_check"),
                         ("--cutoff", "cutoff"), ("--projection-threshold", "projection_threshold")),
                  "do not apply to --dir: its modes were fixed at 'spec raman setup'")
    structure = _read_structure(args.structure) if args.structure else None
    spectrum = raman.parse_raman_calculation(args.dir, structure=structure)
    output = args.output or str(Path(args.dir) / "raman_spectrum.json")
    _write_spectrum_json(spectrum, output)
    print(f"Wrote {output} ({spectrum.positions.size} modes)")
    return 0


def _raman_parse_from_tensor_model(args: argparse.Namespace, backend: str) -> int:
    """``spec raman parse --backend nep``: eps at the +/-Q displacements from
    a rank-2 TNEP model instead of two LEPSILON runs per mode.

    Two independent choices. The **response** is always the tensor model
    (``--tensor-model``). The **modes** are one of:

    - the IR calculation's own DFT modes (default);
    - the whole cell from a force model (``--model``, no ``--fill``);
    - a hybrid Hessian (``--fill bulk --bulk-fc DIR`` or ``--fill mlip
      --model M``) of a ``--displace-within`` calculation.

    ``--model`` with ``--fill bulk`` is refused: it would name a second mode
    source. DFT modes with a model susceptibility is the useful
    intermediate, and the one to validate first.
    """
    from . import ir, raman
    from .backends.nep import load_nep_model

    if not args.ir_dir:
        raise CLIError(
            f"--backend {backend} needs --ir-dir: the IR calculation whose cell and modes the "
            "Raman tensors are computed for"
        )
    if args.dir:
        raise CLIError(f"--dir is a 'spec raman setup' directory of LEPSILON runs, which "
                       f"--backend {backend} replaces; give --ir-dir alone")
    if args.projection or args.bulk_tensors:
        raise CLIError(
            f"--projection and --bulk-tensors describe the atoms a DFT eps run did not cover; "
            f"--backend {backend} evaluates every displaced cell with the model instead"
        )
    _refuse_given(args, (("--projection-threshold", "projection_threshold"),),
                  "goes with --projection, not with a tensor model")
    _refuse_given(args, (("--structure", "structure"),),
                  "is the POSCAR-hash check of a --dir route; the tensor route takes the cell from --ir-dir")
    if not args.tensor_model:
        raise CLIError(
            f"--backend {backend} needs --tensor-model: the rank-2 TNEP model that gives eps. "
            "--model, if given, is the force model the modes come from -- a NEP model declares "
            "one role, so these are two files"
        )
    _check_localisation_flags(args)
    fill = args.fill or "clamped"
    if fill == "bulk" and args.model:
        raise CLIError("--model with --fill bulk names two sources for the atoms outside R: give --fill bulk "
                       "--bulk-fc DIR, or --fill mlip --model M, or --model alone for whole-cell model modes")
    modes_dir = args.modes_from or args.ir_dir
    # Mode source: the hybrid filler, the whole-cell model, or DFT. Every
    # option is checked before the tensor model or a force model is loaded.
    mode_backend = backend if (args.model and fill == "clamped") else "vasp"
    _check_model_options(args, fill=fill, backend=mode_backend)
    if fill != "clamped" and not ir.is_partial_hessian_directory(modes_dir):
        raise CLIError(f"--fill {fill} completes a 'spec ir setup --displace-within' calculation, and "
                       f"{modes_dir} is not one")

    tensor_provider, tensor_record = load_nep_model(args.tensor_model)
    if "susceptibility" not in tuple(getattr(tensor_provider, "provides", ())):
        raise CLIError(
            f"--tensor-model {args.tensor_model} is a {tensor_record.get('model_type')} model and gives "
            f"{tuple(getattr(tensor_provider, 'provides', ())) or 'no dielectric quantity'}; Raman needs "
            "the susceptibility of a rank-2 (polarizability) TNEP model. A force model is not a "
            "susceptibility provider, and a rank-1 dipole model is not a rank-2 response"
        )
    saved_backend, args.backend = args.backend, mode_backend
    try:
        source = _mode_source_from_args(args, modes_dir)
    finally:
        args.backend = saved_backend
    freqs, vectors, mode_metadata = ir.gamma_modes(modes_dir, **source)
    structure = ir.mode_cell(modes_dir)

    # The same frequency/localisation filter 'spec raman setup' builds, from
    # the same flags: a model being cheap is a reason to afford more modes,
    # not a reason to stop recording which were chosen and why.
    args.__eigendisplacements__ = vectors
    mode_filter, mode_filter_description = _build_mode_filter(args, structure)

    spectrum = raman.tensor_raman_spectrum(
        structure, freqs, vectors, tensor_provider, step=0.01 if args.parse_step is None else args.parse_step,
        mode_filter=mode_filter, mode_filter_description=mode_filter_description,
        metadata={"backend": backend, "modes_from": str(modes_dir), "response_source": "tensor_model",
                  **mode_metadata},
    )
    output = args.output or str(Path(args.ir_dir) / "raman_spectrum.json")
    _write_spectrum_json(spectrum, output)
    print(f"Wrote {output} ({spectrum.positions.size} modes)")
    print(f"  eps from {tensor_record['name']} ({tensor_record['model_type']}, "
          f"{tensor_record['weights_sha256'][:12]})")
    print(f"  modes from {mode_metadata['mode_source']} ({modes_dir})")
    if "hybrid_hessian" in mode_metadata:
        _print_hybrid_summary(mode_metadata)
    if mode_metadata.get("backend", "vasp") != "vasp":
        _print_model_summary(mode_metadata)
    return 0


def _raman_parse_from_ir(args: argparse.Namespace) -> int:
    """``spec raman parse --ir-dir``: every mode, from atomic Raman tensors
    or by projection (atomic_raman.py)."""
    from . import atomic_raman

    _refuse_given(args, (("--structure", "structure"),),
                  "is the POSCAR-hash check of a --dir route; --ir-dir's own manifest fixes the cell")
    # --fill completes the calculation the modes come from; _filler_from_args
    # reads that directory from args.dir.
    args.dir = args.modes_from or args.ir_dir
    fill = _filler_from_args(args)
    if args.projection:
        if args.modes_from:
            raise CLIError("--modes-from goes with the atomic route; --projection takes the modes of --ir-dir")
        if not args.bulk_tensors:
            raise CLIError(
                "--projection needs --bulk-tensors DIR: the bulk 'spec ir setup --with-epsilon' "
                "calculation whose Gamma modes and Raman tensors the modes are projected onto"
            )
        spectrum = atomic_raman.projected_raman_spectrum(
            args.ir_dir, args.bulk_tensors, fill=fill,
            threshold=0.8 if args.projection_threshold is None else args.projection_threshold,
        )
    else:
        _refuse_given(args, (("--projection-threshold", "projection_threshold"),), "goes with --projection")
        spectrum = atomic_raman.atomic_raman_spectrum(
            args.ir_dir, fill=fill, bulk_tensors=args.bulk_tensors, modes_from=args.modes_from,
        )
    output = args.output or str(Path(args.ir_dir) / "raman_spectrum.json")
    _write_spectrum_json(spectrum, output)
    md = spectrum.metadata
    print(f"Wrote {output} ({spectrum.positions.size} modes; {md['raman_route']})")
    if "hybrid_hessian" in md:
        _print_hybrid_summary(md)
    sum_rule = md.get("sum_rule")
    if sum_rule:
        print(f"  Raman sum rule ({sum_rule['status']}): sum_a d(eps)/du_a is "
              f"{sum_rule['relative']:.2%} of the largest atomic tensor")
    tensors = md.get("atomic_tensors") or {}
    if "signal_to_noise" in tensors:
        print(f"  eps signal over noise: median {tensors['signal_to_noise']['median']:.3g}")
    missing = md.get("not_described") or []
    if missing:
        shown = ", ".join(f"{m['frequency_cm1']:.1f} ({m['captured_weight']:.2f})" for m in missing[:8])
        more = f" and {len(missing) - 8} more" if len(missing) > 8 else ""
        print(f"  NOT DESCRIBED by the projection, left out of the spectrum: {len(missing)} modes, "
              f"cm^-1 (captured weight): {shown}{more}")
    return 0


def _add_raman_parser(techniques: argparse._SubParsersAction) -> None:
    raman_parser = techniques.add_parser("raman", help="Raman spectra (finite-difference d(eps)/dQ)")
    stages = raman_parser.add_subparsers(dest="stage", required=True)

    setup = stages.add_parser("setup", help="Write the +/-step LEPSILON VASP inputs for the selected modes")
    _add_common_setup_args(setup)
    setup.add_argument("--ir-dir", required=True, help="Where the modes come from: a completed 'spec ir setup' directory, or a finished VASP IBRION=7/8 (DFPT) or 5/6 run")
    _add_fill_args(setup)
    setup.add_argument("--step", type=float, default=0.01, help="Normal-coordinate displacement step")
    setup.add_argument(
        "--epsilon-method", choices=("lepsilon", "lcalceps"), default="lepsilon",
        help="How eps is computed at each displaced geometry. 'lepsilon' (default): DFPT, one "
             "linear-response step, no finite-difference error, not for hybrids, and slow on large "
             "magnetic DFT+U cells. 'lcalceps': finite electric fields, several SCF runs in a field "
             "instead, often cheaper on a large cell and fine with hybrids, at the cost of a "
             "finite-difference error set by EFIELD_PEAD (see inputs.raman_dielectric_incar)",
    )
    setup.add_argument("--freq-min", type=float, default=None, help="Minimum mode frequency to include (cm^-1)")
    setup.add_argument("--freq-max", type=float, default=None, help="Maximum mode frequency to include (cm^-1)")
    setup.add_argument("--defect-frac-coords", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None, help="Defect site (fractional) for the localisation cut")
    setup.add_argument("--localization-radius", type=float, default=None, help="Radius (Angstrom) defining 'near the defect' for the localisation cut (default 5; needs --defect-frac-coords)")
    setup.add_argument("--min-weight", type=float, default=None, help="Minimum localization_ratio to include a mode (default 0.3; needs --defect-frac-coords)")
    _add_allow_unconverged(setup)
    setup.set_defaults(func=_cmd_raman_setup)

    parse = stages.add_parser("parse", help="Parse a completed calculation into a Spectrum JSON")
    parse.add_argument("--dir", default=None, help="generate_raman_calculation output directory (per-mode Raman)")
    parse.add_argument(
        "--ir-dir", default=None,
        help="A 'spec ir setup --with-epsilon' calculation instead: Raman for every mode, from the "
             "atomic Raman tensors its displacement statics give (atomic_raman.py)",
    )
    parse.add_argument(
        "--bulk-tensors", default=None, metavar="DIR",
        help="With --ir-dir: a bulk 'spec ir setup --with-epsilon' finite-displacement calculation, "
             "whose atomic Raman tensors describe the atoms outside R (and, with --projection, "
             "whose Gamma modes the modes are projected onto)",
    )
    parse.add_argument(
        "--projection", action="store_true",
        help="With --ir-dir and --bulk-tensors: project each mode onto the bulk's Gamma modes "
             "(Hashemi et al. 2019) instead, which needs no eps from --ir-dir. Modes it cannot "
             "describe are listed and left out",
    )
    parse.add_argument(
        "--modes-from", default=None, metavar="DIR",
        help="With --ir-dir: take the modes from this IR calculation of the same cell (a full "
             "finite-displacement or DFPT run), and the Raman tensors from --ir-dir's eps runs",
    )
    parse.add_argument(
        "--projection-threshold", type=float, default=None,
        help="With --projection: the captured weight below which a mode is not described (default 0.8)",
    )
    _add_fill_args(parse)
    parse.add_argument(
        "--tensor-model", default=None, metavar="PATH",
        help="--backend nep: the rank-2 TNEP model (nep.in's model_type 2) that gives eps at each "
             "+/-Q displacement, in place of two LEPSILON runs per mode. A separate file from "
             "--model on purpose: a NEP model declares one role in its own header, so the "
             "potential that gives the modes and the susceptibility model that gives eps are "
             "always two models (backends/nep.py)",
    )
    parse.add_argument(
        "--step", type=float, default=None, dest="parse_step",
        help="--backend nep: the normal-coordinate displacement for the central difference "
             "(the same meaning as 'spec raman setup --step')",
    )
    parse.add_argument("--freq-min", type=float, default=None, help="--backend nep: minimum mode frequency to include (cm^-1)")
    parse.add_argument("--freq-max", type=float, default=None, help="--backend nep: maximum mode frequency to include (cm^-1)")
    parse.add_argument("--defect-frac-coords", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None, help="--backend nep: defect site (fractional) for the localisation cut")
    parse.add_argument("--localization-radius", type=float, default=None, help="--backend nep: radius (Angstrom) defining 'near the defect' for the localisation cut (default 5; needs --defect-frac-coords)")
    parse.add_argument("--min-weight", type=float, default=None, help="--backend nep: minimum localization_ratio to include a mode (default 0.3; needs --defect-frac-coords)")
    parse.add_argument("--structure", default=None, help="Undisplaced structure, for a POSCAR-hash integrity check")
    parse.add_argument("--output", default=None, help="Spectrum JSON to write (default: <dir>/raman_spectrum.json)")
    parse.add_argument(
        "--u-sweep", action="store_true",
        help="--dir is a --u-sweep root: parse every U point and also write "
             "u_sweep_spectra.json, the {label: Spectrum} overlay",
    )
    _add_allow_unconverged(parse)
    parse.set_defaults(func=_cmd_raman_parse)

    plot = stages.add_parser("plot", help="Plot a Spectrum JSON (optionally vs. a bulk one)")
    _add_common_plot_args(plot)
    plot.set_defaults(func=_cmd_plot_generic)


# ---------------------------------------------------------------------------
# nmr
# ---------------------------------------------------------------------------


def _elements_that_can_carry_a_moment(structure) -> list[str]:
    """d- and f-block elements present, minus group 12 (Zn, Cd, Hg), whose
    d10 shell is closed in every compound this package targets -- naming
    Cd on every CdTe setup would teach users to ignore the warning."""
    return sorted({
        site.specie.symbol for site in structure
        if getattr(site.specie, "block", None) in ("d", "f")
        and getattr(site.specie, "group", None) != 12
    })


def _warn_if_shielding_magnetism_unknown(args: argparse.Namespace, structure, incar_settings) -> None:
    """The ``--structure`` route's counterpart of the doped route's
    magnetic guard: there is no source INCAR to read, so nothing can be
    refused, but an LCHIMAG run with no ISPIN on a cell that *can* carry a
    moment is exactly the silent wrong answer docs/pitfalls.md describes
    (VASP defaults to ISPIN=1, and the parse-time guard then sees a
    non-spin-polarised run and accepts it). Say so, without claiming to
    know: low-spin Fe(II) is diamagnetic."""
    if getattr(args, "_defect_context", None) is not None:
        return  # the doped route has its own guard (from_doped.check_nmr_setup)
    if getattr(args, "calc_type", None) not in (None, "shielding"):
        return
    if "ISPIN" in {str(key).upper() for key in (incar_settings or {})}:
        return  # set deliberately (ISPIN=2 is refused by nmr_shielding_incar)
    elements = _elements_that_can_carry_a_moment(structure)
    if not elements:
        return
    warnings.warn(
        f"Setting up an LCHIMAG (orbital shielding) calculation with no ISPIN for a "
        f"structure containing {', '.join(elements)}, which can carry a local moment. "
        "That is not a determination -- low-spin Fe(II) and plenty of other d-block "
        "chemistry is diamagnetic -- but if this system is magnetic, VASP will run it "
        "non-spin-polarised (ISPIN=1 is its default), the parse-time guard will see a "
        "non-magnetic calculation and accept it, and the shieldings will describe an "
        "electronic structure that does not exist. For a magnetic system use "
        "--calc-type hyperfine (+ efg); see docs/nmr_validity.md.",
        stacklevel=2,
    )


def _cmd_nmr_setup(args: argparse.Namespace) -> int:
    from . import nmr

    structure = _setup_structure(args, "nmr")
    kpoints = _parse_kpoints(args.kpoints)
    incar_settings = _inherited_incar_settings(args, _incar_overrides_with_shortcuts(args))
    quad_efg = args.quad_efg
    _warn_if_shielding_magnetism_unknown(args, structure, incar_settings)

    # Refused up front rather than left to generate_nmr_calculation, so a
    # missing flag reads as a missing flag instead of as a library error two
    # frames down.
    ngyromag = args.ngyromag
    if args.calc_type == "hyperfine":
        if args.magnetic_order is None:
            raise CLIError(
                "--calc-type hyperfine needs --magnetic-order. It has no default: the "
                "magnetic order decides whether the result can be rescaled into the "
                "paramagnetic regime at all (docs/paramagnetic.md)."
            )
        if ngyromag is None:
            # From the species, through the package's own sourced table --
            # never VASP's NTYP*1.0 default, which is a placeholder.
            try:
                ngyromag = nmr.ngyromag_for(structure)
            except NotImplementedError as exc:
                from pymatgen.io.vasp.inputs import Poscar

                raise CLIError(
                    f"{exc} On the command line, pass --ngyromag with one value per "
                    f"species in POTCAR order ({' '.join(Poscar(structure).site_symbols)})."
                ) from exc
            _vprint(args, f"(NGYROMAG from nmr.GYROMAGNETIC_RATIOS_MHZ_PER_T: {ngyromag})")
    elif args.ngyromag is not None or args.magnetic_order is not None:
        raise CLIError("--ngyromag and --magnetic-order apply to --calc-type hyperfine only")

    def _setup(output_dir: Path) -> dict:
        return nmr.generate_nmr_calculation(
            structure, output_dir, calc_type=args.calc_type, quad_efg=quad_efg,
            incar_settings=incar_settings or None, kpoints=kpoints, potcar_path=args.potcar,
            ngyromag=ngyromag, magnetic_order=args.magnetic_order,
        )

    return _run_setup(args, _setup, structure)


def _group_options(args: argparse.Namespace) -> dict | None:
    """``--group-spin``, ``--flip`` and ``--group-sites`` as ``{group:
    value}`` dicts, or ``None`` when none is given (the single-S model)."""
    given = {flag: getattr(args, attr, None) or [] for flag, attr in
             (("--group-spin", "group_spin"), ("--flip", "flip"), ("--group-sites", "group_sites"))}
    if not any(given.values()):
        return None
    parsed = {}
    for flag, items in given.items():
        values = {}
        for item in items:
            group, separator, value = item.partition("=")
            if not separator or not group.strip() or not value.strip():
                raise CLIError(f"{flag} expects GROUP=VALUE, got {item!r}")
            if group.strip() in values:
                raise CLIError(f"{flag} gives group {group.strip()!r} twice")
            values[group.strip()] = value.strip()
        parsed[flag] = values
    if not parsed["--group-spin"]:
        raise CLIError("--flip and --group-sites need --group-spin GROUP=S for every group of magnetic centres")
    single = [flag for flag, value in (("--spin", args.spin), ("--n-magnetic-centres", args.n_magnetic_centres),
                                       ("--s-z-cell", args.s_z_cell)) if value is not None]
    if single:
        raise CLIError(f"{', '.join(single)} belong to the single-S conversion; with --group-spin each group of "
                       "centres has its own S, the centres are counted from the OUTCAR and <S_z> is each "
                       "calculation's own")
    try:
        spins = {group: float(value) for group, value in parsed["--group-spin"].items()}
    except ValueError as exc:
        raise CLIError(f"--group-spin expects GROUP=S with S a number: {exc}") from None
    return {"group_spins": spins, "flip_dirs": parsed["--flip"], "group_sites": parsed["--group-sites"] or None}


def _missing_paramagnetic_flags(args: argparse.Namespace, needed_by: str) -> None:
    """Refuse a contact-shift conversion with any of its inputs unsaid,
    naming all of them at once. With ``--group-spin`` (one S per group of
    centres), ``--spin`` and ``--n-magnetic-centres`` do not apply."""
    required = {
        "--g-electron": args.g_electron,
        "--temperature": args.temperature,
        "--core-polarisation/--no-core-polarisation": args.core_polarisation,
        "--orbital-shift": args.orbital_shift,
        "--orbital-shift-source": args.orbital_shift_source,
    }
    if _group_options(args) is None:
        required.update({"--spin": args.spin, "--n-magnetic-centres": args.n_magnetic_centres})
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise CLIError(
            f"{needed_by} needs " + ", ".join(sorted(missing)) + ". None of "
            "them has a default: every one changes the answer and none can be "
            "read off the calculation (see paramagnetic.py). If the orbital "
            "term was not computed -- which is the usual case, LCHIMAG cannot "
            "do a magnetic system -- say so with --orbital-shift 0 "
            "--orbital-shift-source omitted."
        )


def _cmd_nmr_parse_paramagnetic(args: argparse.Namespace) -> int:
    """``--paramagnetic``: hyperfine couplings -> contact shifts -> a
    Spectrum. Split out rather than threaded through the referencing path
    because it shares none of it -- there is no sigma_ref to subtract."""
    from . import nmr

    _missing_paramagnetic_flags(args, "--paramagnetic")
    for flag, value in (("--reference", args.reference),
                        ("--defect-frac-coords", args.defect_frac_coords)):
        if value is not None:
            raise CLIError(
                f"{flag} does not apply with --paramagnetic: a contact shift "
                "is already an absolute displacement from the diamagnetic "
                "position, so there is no reference shielding to subtract."
            )

    structure = _read_structure(args.structure) if args.structure else None
    result = nmr.parse_nmr_calculation(args.dir, structure=structure)
    return _write_paramagnetic_spectrum(args, result)


def _cmd_nmr_parse_hyperfine(args: argparse.Namespace, result) -> int:
    """A hyperfine-only calculation reached without ``--paramagnetic``:
    it has no shielding to reference, so it goes to the contact shifts
    ``--paramagnetic`` would have produced -- the same conversion, the
    same required inputs. Referencing flags are ignored with a warning,
    as for an EFG-only run."""
    if args.rows_output:
        raise CLIError(
            f"--rows-output writes the shift-vs-distance table of a referenced "
            f"shielding, but {args.dir} is a hyperfine (LHYPERFINE) calculation with no "
            "shielding. Drop --rows-output: its contact shifts go to --output."
        )
    _missing_paramagnetic_flags(
        args,
        f"{args.dir} is a hyperfine (LHYPERFINE) calculation with no shielding, so it "
        "is turned into contact shifts as with --paramagnetic, which",
    )
    ignored = [flag for flag, value in (("--reference", args.reference),
                                        ("--defect-frac-coords", args.defect_frac_coords))
               if value is not None]
    if ignored:
        warnings.warn(
            f"{' and '.join(ignored)} ignored: {args.dir} is a hyperfine calculation, "
            "and a contact shift is already an absolute displacement from the "
            "diamagnetic position -- there is no reference shielding to subtract.",
            stacklevel=2,
        )
    return _write_paramagnetic_spectrum(args, result)


def _write_paramagnetic_spectrum(args: argparse.Namespace, result) -> int:
    from . import nmr

    groups = _group_options(args)
    if groups is not None:
        # One S per group of centres, separated by spin-flip pairs
        # (paramagnetic_flip.py). Each flip is read on its own POSCAR, so
        # that the pair check compares two cells rather than one twice.
        flips = {group: nmr.parse_nmr_calculation(directory) for group, directory in groups["flip_dirs"].items()}
        spectrum = nmr.paramagnetic_stick_spectrum(
            result,
            group_spins=groups["group_spins"],
            group_sites=groups["group_sites"],
            flips=flips,
            flip_labels={"reference": str(args.dir), **groups["flip_dirs"]},
            g_electron=args.g_electron,
            temperature_k=args.temperature,
            include_core_polarisation=args.core_polarisation,
            orbital_shift_ppm=args.orbital_shift,
            orbital_shift_source=args.orbital_shift_source,
            law=args.curie_law,
            theta_k=args.theta,
            chi_molar_m3_per_mol=args.chi_molar,
            mu_eff_bohr=args.mu_eff,
        )
        spectrum.metadata["paramagnetic"]["flip_dirs"] = dict(groups["flip_dirs"])
    else:
        spectrum = nmr.paramagnetic_stick_spectrum(
            result,
            spin=args.spin,
            g_electron=args.g_electron,
            temperature_k=args.temperature,
            n_magnetic_centres=args.n_magnetic_centres,
            include_core_polarisation=args.core_polarisation,
            orbital_shift_ppm=args.orbital_shift,
            orbital_shift_source=args.orbital_shift_source,
            law=args.curie_law,
            s_z_cell=args.s_z_cell,
            theta_k=args.theta,
            chi_molar_m3_per_mol=args.chi_molar,
            mu_eff_bohr=args.mu_eff,
        )
    output = args.output or str(Path(args.dir) / "nmr_spectrum.json")
    _write_spectrum_json(spectrum, output)
    print(f"Wrote {output}")
    if not spectrum.metadata["paramagnetic"]["complete"]:
        _vprint(args, "(orbital term omitted -- this is the contact shift only, "
                      "recorded as complete=false in the spectrum metadata)")
    return 0


def _cmd_nmr_parse_quadrupolar(args: argparse.Namespace, result) -> int:
    """An EFG-only calculation (LEFG without LCHIMAG): there is no
    shielding, so nothing to reference and no shift spectrum -- the
    per-site quadrupolar parameters are the result (``_quadrupolar_
    payload`` describes the file)."""
    if args.rows_output:
        raise CLIError(
            f"--rows-output writes the shift-vs-distance table, but {args.dir} is an "
            "EFG-only calculation (no chemical shielding), so there are no shifts to "
            "tabulate. Drop --rows-output: the quadrupolar parameters go to --output."
        )
    ignored = [flag for flag, value in (("--reference", args.reference),
                                        ("--defect-frac-coords", args.defect_frac_coords))
               if value is not None]
    if ignored:
        warnings.warn(
            f"{' and '.join(ignored)} ignored: {args.dir} is an EFG-only calculation "
            "(no chemical shielding), and referencing applies to shieldings only -- "
            "V_zz, eta and C_Q are absolute.",
            stacklevel=2,
        )

    payload = _quadrupolar_payload(result)
    output = args.output or str(Path(args.dir) / "nmr_quadrupolar.json")
    Path(output).write_text(json.dumps(payload, indent=2, default=_json_default))
    with_cq = sum(site["c_q_mhz"] is not None for site in payload["sites"])
    print(
        f"Wrote {output} ({len(payload['sites'])} sites, EFG only -- no shielding to "
        f"reference; C_Q on {with_cq})"
    )
    return 0


def _cmd_nmr_parse(args: argparse.Namespace) -> int:
    from . import nmr

    if getattr(args, "paramagnetic", False):
        return _cmd_nmr_parse_paramagnetic(args)

    # Checked before doing any actual (possibly slow, possibly fallible
    # for unrelated reasons) parsing -- a bad flag combination should
    # fail fast with its own clear message, not get masked by whatever
    # unrelated OUTCAR-parsing error happens to come first. Up here, not
    # down at the --rows-output block: it depends on nothing but the flags
    # themselves, and leaving it there meant `nmr parse --rows-output`
    # without them re-parsed every OUTCAR, wrote nmr_spectrum.json, printed
    # "Wrote ...", and only *then* exited 2 -- half the requested output
    # left behind.
    if args.rows_output and (not args.structure or args.defect_frac_coords is None):
        raise CLIError("--rows-output needs both --structure and --defect-frac-coords")

    structure = _read_structure(args.structure) if args.structure else None
    result = nmr.parse_nmr_calculation(args.dir, structure=structure)

    # Referencing is only needed for a chemical shift, and whether there is
    # a shielding to shift is a property of the calculation: an LEFG run
    # without LCHIMAG has none, nor has an LHYPERFINE one. So the check that
    # the flags above could not make waits for the parse -- but still runs
    # before anything is written.
    has_shielding = any(site.sigma_iso_ppm is not None for site in result.sites)
    if not has_shielding and any(site.v_zz is not None for site in result.sites):
        return _cmd_nmr_parse_quadrupolar(args, result)
    if not has_shielding and result.calc_type == "hyperfine":
        return _cmd_nmr_parse_hyperfine(args, result)
    if args.defect_frac_coords is None and not args.reference:
        raise CLIError("nmr parse needs either --defect-frac-coords (internal referencing) or --reference (a bulk directory)")

    # An explicit --reference selects the referencing mode and wins when
    # --defect-frac-coords is given too. The two flags are not alternatives:
    # a defect position is needed for the --rows-output distance table in
    # *either* mode, so letting --defect-frac-coords decide meant the bulk
    # directory the user explicitly asked for was silently never opened, and
    # an externally-referenced distance table was unreachable. Passing
    # --defect-frac-coords alongside --reference is harmless: nmr_shifts
    # ignores it (and reference_radius) whenever `reference is not result`,
    # so it only feeds the geometry below.
    if args.reference:
        # structure=None deliberately: `structure` is the *defect* supercell
        # (see --structure's help), while args.reference is a separate *bulk*
        # directory. Passing it here would override parse_nmr_calculation's
        # own root/POSCAR fallback (generate_nmr_calculation always writes
        # one) with a cell that has different site ordering -- and often a
        # different site count -- silently mislabelling every reference
        # species, so nmr_shifts' per-species means would mix elements.
        reference = nmr.parse_nmr_calculation(args.reference, structure=None)
    else:
        reference = result

    spectrum = nmr.nmr_stick_spectrum(
        result, reference=reference, reference_radius=args.reference_radius,
        defect_frac_coords=args.defect_frac_coords,
    )
    # Built before anything is written, as in xps parse: a failure inside
    # shifts_vs_distance (a species with no reference sites, say) must not
    # leave nmr_spectrum.json behind as though the run had half-succeeded.
    rows = (
        nmr.shifts_vs_distance(
            result, structure, args.defect_frac_coords,
            # reference is result itself in the internal-referencing case;
            # shifts_vs_distance spells that as reference=None.
            reference=reference if reference is not result else None,
            reference_radius=args.reference_radius,
        )
        if args.rows_output
        else None
    )

    output = args.output or str(Path(args.dir) / "nmr_spectrum.json")
    _write_spectrum_json(spectrum, output)
    print(f"Wrote {output} ({spectrum.positions.size} sites)")

    if rows is not None:
        _write_rows_json(rows, args.rows_output)
        print(f"Wrote {args.rows_output} ({len(rows)} rows)")
    return 0


def _cmd_nmr_plot(args: argparse.Namespace) -> int:
    if args.mode == "spectrum":
        return _cmd_plot_generic(args)

    from . import plotting

    rows = _read_rows_json(args.input)
    plotting.plot_shifts_vs_distance(rows, filename=args.output)
    print(f"Wrote {args.output}")
    return 0


def _add_nmr_parser(techniques: argparse._SubParsersAction) -> None:
    nmr_parser = techniques.add_parser("nmr", help="NMR chemical shieldings (LCHIMAG), EFG (LEFG) or hyperfine couplings (LHYPERFINE)")
    stages = nmr_parser.add_subparsers(dest="stage", required=True)

    setup = stages.add_parser("setup", help="Write the LCHIMAG, LEFG or LHYPERFINE VASP inputs")
    _add_common_setup_args(setup)
    setup.add_argument("--calc-type", choices=("shielding", "efg", "hyperfine"), default="shielding")
    setup.add_argument("--quad-efg", type=float, nargs="+", default=None, metavar="Q", help="Nuclear quadrupole moments (mb), --calc-type efg only")
    setup.add_argument(
        "--ngyromag", type=float, nargs="+", default=None, metavar="MHZ_PER_T",
        help="--calc-type hyperfine only: gyromagnetic ratios in MHz/T, one per species in "
             "POTCAR order. Default: from the structure's species via nmr.ngyromag_for "
             "(nmr.GYROMAGNETIC_RATIOS_MHZ_PER_T), which refuses a species it has no "
             "sourced value for -- give them here then. Never left to VASP, whose default "
             "silently scales every reported coupling by a placeholder and prints a "
             "normal-looking table of meaningless MHz",
    )
    setup.add_argument(
        "--magnetic-order", choices=("FM", "AFM", "other"), default=None,
        help="--calc-type hyperfine only: the magnetic arrangement this cell was set up in. "
             "Required, and recorded in the manifest, because only an FM cell can be rescaled "
             "into the paramagnetic regime (see docs/paramagnetic.md) and nothing downstream "
             "can work out which one it was",
    )
    setup.set_defaults(func=_cmd_nmr_setup)

    parse = stages.add_parser(
        "parse", help="Parse a completed calculation into a (referenced) Spectrum JSON, optionally also a distance-table JSON"
    )
    parse.add_argument("--dir", required=True, help="generate_nmr_calculation output directory")
    parse.add_argument("--structure", default=None, help="The defect supercell structure")
    parse.add_argument("--defect-frac-coords", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None, help="Defect position: selects internal referencing (preferred, see nmr.nmr_shifts's docstring) unless --reference is also given, and supplies the geometry for --rows-output in either mode")
    parse.add_argument("--reference", default=None, help="A separate bulk calculation directory; takes precedence over --defect-frac-coords for referencing")
    parse.add_argument("--reference-radius", type=float, default=6.0, help="Internal-referencing radius (Angstrom); ignored when --reference is given")
    parse.add_argument("--output", default=None, help="Spectrum JSON to write (default: <dir>/nmr_spectrum.json). For an EFG-only calculation (LEFG without LCHIMAG), which needs no referencing, the quadrupolar-parameters JSON instead (default: <dir>/nmr_quadrupolar.json)")
    parse.add_argument("--rows-output", default=None, help="Also write a distance-table JSON (needs --structure and --defect-frac-coords), for 'plot --mode distance'. Shieldings only")
    # Paramagnetic mode. Everything here is required together and nothing
    # is defaulted, because paramagnetic.contact_shift defaults none of it
    # either -- see that module's "Nothing has a default".
    pnmr = parse.add_argument_group(
        "paramagnetic (--paramagnetic)",
        "Turn a calc_type='hyperfine' directory into contact shifts. Not "
        "referenced against anything: a contact shift is already an absolute "
        "displacement, so --reference/--defect-frac-coords do not apply. A "
        "hyperfine-only directory takes this route without --paramagnetic too.",
    )
    pnmr.add_argument("--paramagnetic", action="store_true", help="Build the spectrum from Fermi-contact shifts instead of orbital shieldings")
    pnmr.add_argument("--spin", type=float, default=None, metavar="S", help="S of the magnetic centre, e.g. 2 for high-spin Fe(II) (NFPP), 2.5 for high-spin Fe(III) -- not of the observed nucleus")
    pnmr.add_argument("--g-electron", type=float, default=None, metavar="G", help="Electron g-factor (not defaulted to 2: for a real ion it is not exactly 2, and the spin-only assumption should be stated by whoever makes it)")
    pnmr.add_argument("--temperature", type=float, default=None, metavar="K", help="Temperature the shift is wanted at")
    pnmr.add_argument("--n-magnetic-centres", type=int, default=None, metavar="N", help="Aligned magnetic centres in the cell; cross-checked against <S_z>/S and refused on mismatch")
    pnmr.add_argument("--core-polarisation", action=argparse.BooleanOptionalAction, default=None, help="Add VASP's A_1c core term to A_tot. Required either way: VASP excludes it from A_tot, and its own tutorial calls it a significant portion of the Fermi contact term")
    pnmr.add_argument("--orbital-shift", type=float, default=None, metavar="PPM", help="The orbital (chemical-shielding) part, in ppm. LCHIMAG cannot compute it for a magnetic system, so 0 with --orbital-shift-source omitted is the usual honest answer")
    pnmr.add_argument("--orbital-shift-source", default=None, metavar="TEXT", help="Where --orbital-shift came from, e.g. 'omitted', 'LCHIMAG on an analogous diamagnetic compound', or a reference. Required even when it is 0")
    pnmr.add_argument("--curie-law", choices=("curie", "curie_weiss", "susceptibility", "mu_eff"), default="curie", help="Which Curie form (default: curie)")
    pnmr.add_argument("--theta", type=float, default=None, metavar="K", help="Weiss constant, for --curie-law curie_weiss")
    pnmr.add_argument("--chi-molar", type=float, default=None, metavar="M3_PER_MOL", help="Measured molar susceptibility (SI), for --curie-law susceptibility -- the form to prefer when a measurement exists")
    pnmr.add_argument("--mu-eff", type=float, default=None, metavar="MU_B", help="Effective moment, for --curie-law mu_eff")
    pnmr.add_argument("--s-z-cell", type=float, default=None, metavar="SZ", help="Override <S_z>; by default half the converged total magnetisation this calculation's own OUTCAR reports")
    # Mixed centres (paramagnetic_flip.py): one S per group, separated by
    # spin-flip pairs. Replaces --spin/--n-magnetic-centres/--s-z-cell.
    pnmr.add_argument("--group-spin", action="append", default=None, metavar="GROUP=S", help="Mixed magnetic centres: S of one group of centres, repeatable (e.g. Fe=2 Ti=0.5). Replaces --spin and --n-magnetic-centres; --dir is the reference calculation")
    pnmr.add_argument("--flip", action="append", default=None, metavar="GROUP=DIR", help="A hyperfine run of --dir's cell, single point, with GROUP's centres reversed; one per group but one (the remainder), repeatable")
    pnmr.add_argument("--group-sites", action="append", default=None, metavar="GROUP=SITES", help="A group's centres: a species symbol, or comma-separated 0-based site indices (default: the species the group is named after; a species group takes the centres no index group claims)")
    parse.add_argument(
        "--u-sweep", action="store_true",
        help="--dir is a --u-sweep root: parse every U point and also write "
             "u_sweep_spectra.json, the {label: Spectrum} overlay",
    )
    _add_allow_unconverged(parse)
    parse.set_defaults(func=_cmd_nmr_parse)

    plot = stages.add_parser("plot", help="Plot a Spectrum JSON, or a distance-table JSON (--mode distance)")
    plot.add_argument("--mode", choices=("spectrum", "distance"), default="spectrum")
    _add_common_plot_args(plot)
    plot.set_defaults(func=_cmd_nmr_plot)


# ---------------------------------------------------------------------------
# xps
# ---------------------------------------------------------------------------


def _cmd_xps_setup(args: argparse.Namespace) -> int:
    from . import xps

    structure = _setup_structure(args, "xps")
    kpoints = _parse_kpoints(args.kpoints)
    if args.method == "final_state" and args.absorber_species:
        _default_max_radius(args, structure, args.absorber_species, "vasp")
    incar_settings = _inherited_incar_settings(
        args, _incar_overrides_with_shortcuts(args), core_hole=args.method == "final_state"
    )

    def _setup(output_dir: Path) -> dict:
        return xps.generate_xps_calculation(
            structure, output_dir, method=args.method, absorber_species=args.absorber_species,
            level=args.level, potcar_path=args.potcar, cl_z=args.cl_z, core_hole_method=args.core_hole_method,
            defect_frac_coords=args.defect_frac_coords, max_radius=args.max_radius,
            incar_settings=incar_settings or None, kpoints=kpoints,
        )

    return _run_setup(args, _setup, structure)


def _refuse_unaligned_charged_xps(directory: str) -> None:
    """Refuse a cross-supercell XPS comparison on a charged cell that was
    given no alignment. Best-effort on the *detection* -- a directory
    whose charge cannot be read keeps the old behaviour -- but strict once
    the charge is known to be non-zero."""
    from .charge import charge_from_outcar

    outcar = Path(directory) / "OUTCAR"
    if not outcar.exists():
        return
    try:
        charge = charge_from_outcar(outcar)
    except (ValueError, FileNotFoundError):
        return
    if charge == 0:
        return
    raise CLIError(
        f"{outcar} is a charged supercell (q = {charge:+d}), and --reference "
        "compares it against a separate calculation that does not share its "
        "energy zero. On a charged cell that offset is of order a volt while "
        "the core-level shifts being reported are of order 0.1 eV, so the "
        "result would not be noisy, it would be wrong. Pass --alignment EV, "
        "or --alignment-from-entry JSON NAME with a charge-corrected doped "
        "entry. --alignment-from-outcars is not an option here: on a charged "
        "cell the far-field average returns C + <V_model>, not C (see "
        "docs/pitfalls.md)."
    )


def _cmd_xps_parse(args: argparse.Namespace) -> int:
    from . import xps

    # Checked before doing any actual parsing -- see nmr's identical
    # check for why (fail fast, don't mask a bad flag combination behind
    # an unrelated OUTCAR-parsing error).
    if args.defect_frac_coords is None and not args.reference:
        raise CLIError("xps parse needs either --defect-frac-coords (internal referencing) or --reference (a bulk directory)")

    structure = _read_structure(args.structure) if args.structure else None
    # Left out unless given, so the library's defaults stay the single
    # source of truth for values whose justification lives next to them.
    tolerances = {
        name: value
        for name, value in (("electron_count_tol_e", args.electron_count_tol),
                            ("magnetisation_tol_mu_b", args.magnetisation_tol))
        if value is not None
    }
    result = xps.parse_xps_calculation(
        args.dir, levels=args.levels, structure=structure, **tolerances,
    )

    alignment = _resolve_alignment(args, structure)
    # Cross-supercell referencing on a charged cell with no alignment is
    # refused, not warned about: the artefact is of order a volt and the
    # shifts being reported are of order 0.1 eV. The charge is deduced
    # from this directory's own OUTCAR; a directory where it cannot be
    # deduced keeps today's behaviour (xps.core_level_shifts' warning).
    if args.reference and alignment is None:
        _refuse_unaligned_charged_xps(args.dir)

    # An explicit --reference wins over --defect-frac-coords -- see nmr
    # parse's identical block for why (core_level_shifts ignores
    # defect_frac_coords/reference_radius whenever `reference is not result`,
    # exactly as nmr_shifts does, so the two flags compose).
    if args.reference:
        # structure=None deliberately: `structure` is the *defect* supercell,
        # while args.reference is a separate *bulk* directory with its own
        # POSCAR. Forwarding it here defeated the POSCAR-hash integrity check
        # (guaranteed mismatch warning on every external-reference run) and
        # would supply species labels from the wrong cell.
        reference = xps.parse_xps_calculation(args.reference, structure=None, **tolerances)
    else:
        reference = result

    levels = sorted({site.level for site in result.sites})
    positions, intensities = [], []
    unreferenced: dict[str, list[str]] = {}
    unreferenced_sites = []
    for level in levels:
        shifts = xps.core_level_shifts(
            result, reference, level, reference_radius=args.reference_radius,
            defect_frac_coords=args.defect_frac_coords,
            alignment_shift=alignment if alignment is not None else 0.0,
        )
        skipped = sorted({
            str(site.species) for site in result.sites
            if site.level == level and site.index not in shifts
        })
        if skipped:
            unreferenced[level] = skipped
        unreferenced_sites += _unreferenced_xps_sites(result, level, shifts, alignment)
        for site in result.sites:
            if site.level != level or site.index not in shifts:
                continue
            positions.append(shifts[site.index])
            intensities.append(site.multiplicity)
    if not positions:
        raise CLIError(
            "No site could be referenced: none of the species in "
            f"{args.dir} has a reference site at the same level"
            + (f" in {args.reference}" if args.reference else " far from the defect")
            + ". Check that the reference is the same host."
        )

    spectrum = Spectrum(
        positions=positions, intensities=intensities, kind="xps", units="eV", is_stick=True,
        metadata={
            "technique": "XPS", "quantity": "core_level_shift",
            # Species with no reference at a level (a dopant, typically):
            # their shifts are undefined and left out of the sticks, not set
            # to zero; their sites are kept with their binding energies.
            **({"unreferenced_species": unreferenced, "unreferenced_sites": unreferenced_sites}
               if unreferenced else {}),
            **(alignment.as_metadata() if alignment is not None else {}),
        },
    )
    # Built before anything is written, so an unusable --rows-output
    # combination fails with its own message instead of leaving a spectrum
    # JSON behind and *then* erroring out.
    rows = _xps_distance_rows(args, result, reference, structure, levels, alignment) if args.rows_output else None

    output = args.output or str(Path(args.dir) / "xps_spectrum.json")
    _write_spectrum_json(spectrum, output)
    # unreferenced_sites holds one entry per (site, level): a dopant site
    # with two levels is one site, two binding energies.
    kept_sites = sorted({(row["site_index"], row["species"]) for row in unreferenced_sites})
    kept_levels = sorted({row["level"] for row in unreferenced_sites})
    print(f"Wrote {output} ({spectrum.positions.size} (site, level) shifts"
          + (f"; {len(kept_sites)} unreferenced site(s) ({', '.join(sorted({s for _, s in kept_sites}))} at "
             f"{', '.join(kept_levels)}: {len(unreferenced_sites)} (site, level) binding energies) kept in its "
             "metadata" if unreferenced_sites else "") + ")")

    if rows is not None:
        _write_rows_json(rows, args.rows_output)
        print(f"Wrote {args.rows_output} ({len(rows)} rows)")
    return 0


def _unreferenced_xps_sites(result, level: str, shifts: dict, alignment=None) -> list[dict]:
    """The sites of ``level`` with no shift (a species the reference has
    not: a dopant), with their binding energies, minus the core eigenvalue
    as ``xps.parse_xps_calculation`` reads it, flagged ``referenced:
    False``: not comparable with a measured binding energy on their own
    (xps.py, part 1), but what a dopant's line is made from."""
    out = []
    for site in result.sites:
        if site.level != level or site.index in shifts:
            continue
        row = {"site_index": int(site.index), "species": str(site.species), "level": level,
               "multiplicity": int(site.multiplicity), "binding_energy_eV": float(site.binding_energy_eV),
               "referenced": False}
        if alignment is not None:  # the shifts' own alignment, on the same energies
            row["aligned_binding_energy_eV"] = float(site.binding_energy_eV) + float(alignment.delta_v_eV)
        out.append(row)
    return out


def _xps_distance_rows(args, result, reference, structure, levels: list[str], alignment=None) -> list[dict]:
    """Per-site (distance, shift) rows for every parsed level, computed
    geometrically via ``xps.shifts_vs_distance``.

    Deliberately *not* built from the manifest's per-entry
    ``distance_to_defect``: those are only populated when ``generate_xps_
    calculation`` itself was given ``--defect-frac-coords``, so filtering
    on them silently wrote an empty table (``Wrote rows.json (0 rows)``,
    exit 0) for any calculation set up without them -- and the follow-up
    ``xps plot --mode distance`` then died with ``No rows given``. The
    structure and defect position available at parse time are enough to
    compute the distances directly, which is what ``nmr parse`` already
    does via ``nmr.shifts_vs_distance``.
    """
    from . import xps

    # --structure if given, else the POSCAR parse_xps_calculation read from
    # the calculation directory; --defect-frac-coords if given, else the
    # position recorded in the manifest at setup time.
    rows_structure = structure if structure is not None else result.structure
    frac_coords = args.defect_frac_coords
    if frac_coords is None:
        frac_coords = result.metadata.get("defect_frac_coords")
    if rows_structure is None or frac_coords is None:
        raise CLIError(
            "--rows-output needs a structure and a defect position: pass "
            "--structure (or parse a directory that still has its POSCAR) "
            "and --defect-frac-coords (or set the calculation up with them)"
        )

    from .geometry import distance_table

    rows: list[dict] = []
    for level in levels:
        referenced = xps.shifts_vs_distance(
            result, rows_structure, frac_coords, level,
            # reference is result itself in the internal-referencing
            # case; shifts_vs_distance spells that as reference=None.
            reference=reference if reference is not result else None,
            reference_radius=args.reference_radius,
            # The spectrum's own alignment: without it a charged cell's
            # table sat C away from its spectrum, with no warning but
            # core_level_shifts' generic one.
            alignment_shift=alignment if alignment is not None else 0.0,
        )
        rows.extend(referenced)
        # A species with no reference (a dopant) keeps its rows, with its
        # binding energy and no shift, flagged: 'xps plot' leaves them out.
        kept = _unreferenced_xps_sites(result, level, {row["site_index"] for row in referenced}, alignment)
        if kept:
            table = distance_table(rows_structure, frac_coords, [s["site_index"] for s in kept],
                                   [s["species"] for s in kept], [s["binding_energy_eV"] for s in kept],
                                   value_key="binding_energy_eV")
            extra = {s["site_index"]: s for s in kept}
            for row in table:
                rows.append({**row, **extra[row["site_index"]], "shift_eV": None})
    return rows


def _cmd_xps_plot(args: argparse.Namespace) -> int:
    if args.mode == "spectrum":
        return _cmd_plot_generic(args)

    from . import plotting

    # A site with no reference (a dopant) has a binding energy and no
    # shift: it is in the table, not on a plot of shifts.
    rows = [row for row in _read_rows_json(args.input) if row.get("referenced", True)]
    plotting.plot_core_level_shifts(rows, filename=args.output)
    print(f"Wrote {args.output}")
    return 0


def _add_xps_parser(techniques: argparse._SubParsersAction) -> None:
    xps_parser = techniques.add_parser("xps", help="XPS core-level shifts (ICORELEVEL=1 or 2)")
    stages = xps_parser.add_subparsers(dest="stage", required=True)

    setup = stages.add_parser("setup", help="Write the ICORELEVEL=1 (default) or =2 VASP inputs")
    _add_common_setup_args(setup)
    setup.add_argument("--method", choices=("initial_state", "final_state"), default="initial_state")
    setup.add_argument("--absorber-species", default=None, help="Required for --method final_state")
    setup.add_argument("--level", default=None, help="AO label, e.g. '3d' -- required for --method final_state")
    setup.add_argument("--cl-z", type=float, default=1.0, help="Core-hole charge (--method final_state)")
    setup.add_argument(
        "--core-hole-method", choices=("xch", "fch"), default="xch",
        help="--method final_state: xch keeps the excited electron (conduction band), fch "
             "removes it (compensating background). A NELECT given with --incar (or by "
             "--from-json) is the cell's GROUND-state count; the core-hole count is derived",
    )
    setup.add_argument("--defect-frac-coords", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None)
    setup.add_argument("--max-radius", type=float, default=None, help="Truncate far sites to one representative beyond this radius (needs --defect-frac-coords)")
    setup.set_defaults(func=_cmd_xps_setup)

    parse = stages.add_parser("parse", help="Parse a completed calculation into a (referenced) Spectrum JSON, optionally also a distance-table JSON")
    parse.add_argument("--dir", required=True, help="generate_xps_calculation output directory")
    parse.add_argument("--structure", default=None)
    parse.add_argument("--levels", nargs="+", default=None, help="AO labels to keep (default: every level present)")
    parse.add_argument("--defect-frac-coords", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None, help="Defect position: selects internal referencing unless --reference is also given, and supplies the geometry for --rows-output in either mode")
    parse.add_argument("--reference", default=None, help="A separate bulk calculation directory; takes precedence over --defect-frac-coords for referencing")
    parse.add_argument("--reference-radius", type=float, default=6.0)
    parse.add_argument("--output", default=None)
    parse.add_argument("--rows-output", default=None, help="Also write a distance-table JSON, for 'plot --mode distance'")
    parse.add_argument(
        "--electron-count-tol", type=float, default=None, metavar="ELECTRONS",
        help="How far a final density may drift from its own OUTCAR's NELECT, and "
             "how far a multi-site set's members may disagree, before the parse is "
             "refused (default: 1e-2 electrons). Raise it only once you have "
             "established the spread is physical -- see docs and the refusal message",
    )
    parse.add_argument(
        "--magnetisation-tol", type=float, default=None, metavar="MU_B",
        help="How far the sites of one final_state set may disagree about the total "
             "magnetisation they converged to before the parse is refused "
             "(default: 5e-2 muB)",
    )
    _add_alignment_args(parse, with_outcars=True)
    parse.add_argument(
        "--u-sweep", action="store_true",
        help="--dir is a --u-sweep root: parse every U point and also write "
             "u_sweep_spectra.json, the {label: Spectrum} overlay",
    )
    _add_allow_unconverged(parse)
    parse.set_defaults(func=_cmd_xps_parse)

    plot = stages.add_parser("plot", help="Plot a Spectrum JSON, or a distance-table JSON (--mode distance)")
    plot.add_argument("--mode", choices=("spectrum", "distance"), default="spectrum")
    _add_common_plot_args(plot)
    plot.set_defaults(func=_cmd_xps_plot)


# ---------------------------------------------------------------------------
# xas
# ---------------------------------------------------------------------------


def _cmd_xas_setup(args: argparse.Namespace) -> int:
    from . import xas

    structure = _setup_structure(args, "xas")

    gpaw_args = {
        "gpaw_settings": None,
        "gpaw_core_hole": getattr(args, "gpaw_core_hole", 0.5),
        "gpaw_fwhm": getattr(args, "gpaw_fwhm", 0.5),
        "gpaw_dks_energies": None,
    }
    for flag in ("gpaw_settings", "gpaw_dks_energies"):
        filename = getattr(args, flag, None)
        if filename is not None:
            if args.backend != "gpaw":
                raise CLIError(f"--{flag.replace('_', '-')} requires --backend gpaw")
            with open(filename) as stream:
                value = json.load(stream)
            if not isinstance(value, dict):
                raise CLIError(f"--{flag.replace('_', '-')} must contain a JSON object")
            gpaw_args[flag] = {int(k): v for k, v in value.items()} if flag == "gpaw_dks_energies" else value
    if args.backend != "gpaw" and (gpaw_args["gpaw_core_hole"] != 0.5 or gpaw_args["gpaw_fwhm"] != 0.5):
        raise CLIError("--gpaw-core-hole and --gpaw-fwhm require --backend gpaw")

    if args.backend == "gpaw":
        if args.kpoints != "gamma":
            raise CLIError("For GPAW, set kpts in --gpaw-settings instead of --kpoints")
        context = getattr(args, "_defect_context", None)
        if context is not None:
            if context.charge_state != 0 or context.magnetism[0] == "magnetic":
                raise CLIError("GPAW XAS currently supports neutral, non-magnetic defect entries only")
            if context.inherited_incar:
                _vprint(args, "(GPAW uses --gpaw-settings; source INCAR settings are not translated)")

        def _setup_gpaw(output_dir: Path) -> dict:
            return xas.generate_xas_calculation(
                structure, args.potcar, args.absorber_species, output_dir,
                backend="gpaw", edge=args.edge,
                defect_frac_coords=args.defect_frac_coords, max_radius=args.max_radius,
                cl_z=args.cl_z, method=args.method, nbands=args.nbands,
                incar_settings=_incar_overrides_with_shortcuts(args) or None,
                cluster_radius=args.cluster_radius, corehole=args.corehole,
                exchange=args.exchange, scf_radius=args.scf_radius,
                feff_spectrum=args.feff_spectrum,
                feff_tags=_parse_incar_overrides(args.feff_tag) or None,
                feff_site_scf=_parse_site_scf(args.feff_site_scf) or None,
                **gpaw_args,
            )

        return _run_setup(args, _setup_gpaw, structure)

    if args.backend == "feff":
        # Every VASP-only flag is rejected rather than ignored, matching
        # generate_xas_calculation's own contract (a silently unused
        # physical setting is how a spectrum ends up wrong with nothing
        # warning about it). --kpoints is not checked here because
        # _add_common_setup_args always supplies a default for it.
        vasp_only = {
            "--potcar": args.potcar,
            "--nbands": args.nbands,
            "--incar/--encut/--ispin": _incar_overrides_with_shortcuts(args) or None,
        }
        given = sorted(flag for flag, value in vasp_only.items() if value)
        if args.cl_z != 1.0:
            given.append("--cl-z")
        if args.method != "xch":
            given.append("--method")
        if given:
            # `spec xanes setup` defaults to --backend feff while `spec xas
            # setup` defaults to --backend vasp, so the same --potcar can be
            # rejected on one and required on the other -- say which default
            # is in force rather than leaving the user to infer it.
            note = ""
            if getattr(args, "default_backend", "vasp") == "feff":
                note = (
                    ". This subcommand defaults to --backend feff; pass "
                    "--backend vasp for the supercell core-hole route those "
                    "flags belong to"
                )
            raise CLIError(
                f"--backend feff does not use {', '.join(sorted(given))} "
                "(VASP-only flags) -- FEFF builds its own potentials from "
                "atomic numbers and sets its energy grid from the XANES/EXAFS "
                f"card, so there is no POTCAR, NBANDS or INCAR in the picture{note}"
            )

        _default_max_radius(args, structure, args.absorber_species, "feff")
        # FEFF takes no INCAR: what a doped entry's source calculation did
        # about spin goes in as a fact for the manifest, and a warning.
        context = getattr(args, "_defect_context", None)

        site_scf = _parse_site_scf(args.feff_site_scf)

        def _setup_feff(output_dir: Path) -> dict:
            info = xas.generate_xas_calculation(
                structure, None, args.absorber_species, output_dir, edge=args.edge,
                defect_frac_coords=args.defect_frac_coords, max_radius=args.max_radius,
                backend="feff", cluster_radius=args.cluster_radius, corehole=args.corehole,
                exchange=args.exchange, scf_radius=args.scf_radius,
                feff_spectrum=args.feff_spectrum,
                feff_tags=_parse_incar_overrides(args.feff_tag) or None,
                source_magnetism=context.magnetism if context is not None else None,
                feff_site_scf=site_scf or None,
            )
            for entry in info["entries"]:
                if "scf_why" in entry:
                    print(f"{entry['dir']}: SCF {entry['scf']} ({entry['scf_why']})")
            return info

        return _run_setup(args, _setup_feff, structure)

    kpoints = _parse_kpoints(args.kpoints)
    if not args.potcar:
        raise CLIError("xas setup requires --potcar (needed to split out the absorber species)")
    _default_max_radius(args, structure, args.absorber_species, "vasp")
    incar_settings = _inherited_incar_settings(
        args, _incar_overrides_with_shortcuts(args), core_hole=True
    )

    feff_only = {
        "--cluster-radius": args.cluster_radius is not None,
        "--corehole": args.corehole != "FSR",
        "--exchange": args.exchange is not None,
        "--scf-radius": args.scf_radius is not None,
        "--feff-spectrum": args.feff_spectrum != "XANES",
        "--feff-tag": bool(args.feff_tag),
        "--feff-site-scf": bool(args.feff_site_scf),
    }
    given_feff = sorted(flag for flag, was_given in feff_only.items() if was_given)
    if given_feff:
        raise CLIError(
            f"--backend vasp does not use {', '.join(given_feff)} "
            "(FEFF-only flags) -- pass --backend feff to use them"
        )

    def _setup(output_dir: Path) -> dict:
        return xas.generate_xas_calculation(
            structure, args.potcar, args.absorber_species, output_dir, edge=args.edge, cl_z=args.cl_z,
            method=args.method, defect_frac_coords=args.defect_frac_coords, max_radius=args.max_radius,
            nbands=args.nbands, incar_settings=incar_settings or None, kpoints=kpoints,
        )

    return _run_setup(args, _setup, structure)


def _apply_alignment(spectrum, alignment):
    """Shift a Spectrum by ``alignment`` and stamp its provenance.

    Applied, not merely recorded: every downstream reader
    (``plot_comparison``, ``report``, the JSON) uses ``positions``
    directly, so a Spectrum that recorded a shift without taking it would
    misreport its own axis.
    """
    existing = spectrum.metadata.get("alignment_shift_eV")
    if spectrum.metadata.get("aligned") and existing is not None:
        raise CLIError(
            f"This spectrum already carries an energy alignment of "
            f"{existing:+.4f} eV (alignment_method="
            f"{spectrum.metadata.get('alignment_method')!r}); applying a "
            f"second one of {alignment.delta_v_eV:+.4f} eV would double it. "
            "The two are the same quantity by different routes, not two "
            "corrections. Re-parse without --alignment, or drop the one "
            "already recorded."
        )
    shifted = spectrum.shifted(alignment.delta_v_eV)
    shifted.metadata.update(alignment.as_metadata())
    return shifted


def _cmd_xas_parse(args: argparse.Namespace) -> int:
    from . import xas

    # Left out unless given, so the library's defaults stay the single
    # source of truth. Absent entirely on the FEFF-only exafs subcommand,
    # which reaches no VASP directory to check.
    tolerances = {
        name: value
        for name, value in (
            ("electron_count_tol_e", getattr(args, "electron_count_tol", None)),
            ("magnetisation_tol_mu_b", getattr(args, "magnetisation_tol", None)),
        )
        if value is not None
    }
    result = xas.parse_xas_calculation(args.dir, **tolerances)
    alignment = _resolve_alignment(args, None)
    if alignment is not None:
        result = {
            **result,
            "total": _apply_alignment(result["total"], alignment),
            "sites": {
                idx: _apply_alignment(spectrum, alignment)
                for idx, spectrum in result["sites"].items()
            },
        }
    spectrum = result["total"]
    _require_matching_region(args, spectrum)
    output = args.output or str(Path(args.dir) / "xas_spectrum.json")
    _write_spectrum_json(spectrum, output)
    print(f"Wrote {output}")
    # Backend-dependent, and not cosmetically so: a FEFF spectrum really
    # is already on an absolute energy scale, so telling the user to go
    # align it would be wrong (see xas.py's "Two backends" section).
    if spectrum.metadata.get("backend") == "gpaw":
        _vprint(args, spectrum.metadata["alignment_note"])
    elif spectrum.metadata.get("aligned"):
        _vprint(
            args,
            f"({spectrum.metadata.get('backend', 'vasp')} backend: energies are already "
            "absolute, no cross-calculation alignment needed -- but FEFF's absolute edge "
            "position still carries its own systematic error vs. experiment)",
        )
    else:
        _vprint(
            args,
            "(not aligned against a bulk calculation -- see xas.align_spectra/"
            "plotting.plot_xas_comparison for a proper cross-supercell comparison)",
        )
    return 0


def _require_matching_region(args: argparse.Namespace, spectrum: Spectrum) -> None:
    """Refuse ``spec exafs parse`` on a XANES directory, and vice versa.

    ``parse_xas_calculation`` dispatches on the manifest, so it happily
    reads whichever region the directory was actually set up for -- which
    is right for ``spec xas parse`` (the generic entry point, and the
    reason there is no ``--feff-spectrum`` flag on ``parse`` at all). But
    a user who typed ``spec exafs parse`` has stated which region they
    think they are holding, and quietly handing them mu(E) instead of
    chi(k) would send a mislabelled Spectrum JSON downstream, where the
    only thing standing between it and a plausible-looking figure is
    ``plot``'s own ``kind`` check. Named regions therefore assert; the
    generic one (``region=None``) does not.
    """
    region = getattr(args, "region", None)
    if region is None:
        return
    expected = "exafs" if region == "EXAFS" else "xas"
    if spectrum.kind == expected:
        return
    other = "xanes" if expected == "exafs" else "exafs"
    quantity = "chi(k)" if expected == "exafs" else "mu(E)"
    raise CLIError(
        f"{args.dir} was not set up for {region}: its manifest gives a "
        f"kind={spectrum.kind!r} spectrum, not the {quantity} "
        f"kind={expected!r} this command is for. Parse it with 'spec "
        f"{other} parse' (or 'spec xas parse', which takes either), or "
        f"re-run 'spec {region.lower()} setup' -- the two regions need "
        "different FEFF machinery, so one directory cannot serve both"
    )


def _default_plot_label(spectrum: Spectrum, fallback: str | None = None) -> str:
    """Legend label for a plotted spectrum, from what its metadata
    actually recorded -- never the blanket ``"defect"`` the plot commands
    used to hardcode.

    ``parse_xas_calculation`` stamps ``metadata["is_defect_calculation"]``
    with whether a defect position/truncation radius was recorded at
    setup, which is a fact about the manifest rather than a guess about
    the structure. A bulk reference calculation (neither recorded) was
    still being labelled ``"defect"`` in the legend, which is exactly the
    kind of thing that reaches a figure caption unnoticed -- and did:
    two host-material photoemission figures went into a talk captioned
    "defect".

    The order, most specific first:

    - a defect recorded in the manifest -> ``"defect"``;
    - else ``fallback`` if the caller has something better (the CLI
      passes the input file's stem, which is whatever the user named the
      spectrum they are plotting);
    - else whatever the metadata *does* identify -- an XAS absorber and
      edge (``"Te K"``), or a photoemission regime (``"alka"``);
    - else the spectrum's own ``kind``, and only then ``"spectrum"``.

    Every branch after the first is bland but **true**, which is the
    point: a wrong label is worse than an unspecific one, and
    ``--label``/``--bulk-label`` override all of them.

    Note what this deliberately does *not* do: infer "defect" from the
    structure, or from the presence of ``--bulk``. A spectrum parsed
    without a manifest (photoemission reads a bare ``vasprun.xml``) has
    no way to know, and guessing is how the caption got written in the
    first place.
    """
    metadata = spectrum.metadata or {}
    if metadata.get("is_defect_calculation"):
        return "defect"
    if fallback is not None:
        return fallback
    species, edge = metadata.get("absorber_species"), metadata.get("edge")
    if species and edge:
        return f"{species} {edge}"
    if species:
        return str(species)
    regime = metadata.get("regime")
    if regime:
        return str(regime)
    return str(spectrum.kind) if spectrum.kind else "spectrum"


def _xas_default_label(spectrum: Spectrum, fallback: str | None = None) -> str:
    """Backwards-compatible alias -- see ``_default_plot_label``."""
    return _default_plot_label(spectrum, fallback)


def _cmd_xas_plot(args: argparse.Namespace) -> int:
    """XAS plots go through ``plotting.plot_xas_comparison``, not the
    generic ``plot_comparison`` path every other technique uses.

    Two reasons, both specific to ICORELEVEL=2 spectra (see ``xas.py``'s
    module docstring):

    * ``plot_xas_comparison`` applies ``xas.require_aligned``, which warns
      when a spectrum carries no recorded energy alignment. Routing XAS
      through ``plot_comparison`` meant ``spec xas plot --bulk`` silently
      produced exactly the raw, unaligned cross-supercell overlay that
      ``plot_xas_comparison``/``plot_xas_vs_distance`` refuse to make
      quietly and that ``report._adapt_xas`` declines to plot at all --
      with the only hint hidden behind ``xas parse --verbose``.
    * An XAS spectrum is already a dense, CH_SIGMA-broadened curve, so it
      must not be re-broadened; ``--fwhm`` has no meaning here, and is
      rejected rather than silently ignored.

    The CLI has no alignment step of its own (``xas.align_spectra`` is
    Python-API only), so the warning is expected on a plain ``spec xas
    parse`` -> ``spec xas plot`` run of a **VASP** calculation -- which is
    the point: that comparison genuinely isn't meaningful yet. A FEFF
    -backed spectrum (``--backend feff`` at setup) is parsed already
    stamped as aligned, because ``xmu.dat``'s energies really are absolute
    (see ``xas.py``'s "Two backends"), so it plots without the warning and
    without needing an alignment step that would have nothing to do.
    """
    from . import plotting

    if args.fwhm is not None:
        raise CLIError(
            "xas plot does not take --fwhm: an ICORELEVEL=2 spectrum is "
            "already a dense, CH_SIGMA-broadened curve (see xas.py's module "
            "docstring), so broadening it again would double-smear it"
        )

    if args.mode in ("exafs-k", "exafs-r"):
        return _cmd_xas_plot_exafs(args)

    spectrum = _read_spectrum_json(args.input)
    # Which backend produced this curve is a fact about the calculation,
    # recorded at parse -- hence no --backend flag here, and hence worth
    # printing under --verbose: it decides how much the absolute edge
    # position can be trusted (see docs/backends.md).
    _vprint(args, f"({(spectrum.metadata or {}).get('backend', 'vasp')} backend, from the spectrum's own metadata)")
    label = args.label or _xas_default_label(spectrum)
    spectra = {label: spectrum}
    bulk_label = None
    if args.bulk:
        bulk_spectrum = _read_spectrum_json(args.bulk)
        bulk_label = args.bulk_label or _xas_default_label(bulk_spectrum, fallback="bulk")
        if bulk_label == label:
            # Same dict key would silently drop one of the two traces.
            bulk_label = f"{bulk_label} (--bulk)"
        spectra = {bulk_label: bulk_spectrum, label: spectrum}

    kwargs: dict = {"bulk_label": bulk_label}
    if args.xlim is not None:
        kwargs["xlim"] = tuple(args.xlim)

    plotting.plot_xas_comparison(spectra, filename=args.output, **kwargs)
    print(f"Wrote {args.output}")
    return 0


def _cmd_xas_plot_exafs(args: argparse.Namespace) -> int:
    """``spec xas plot --mode exafs-k|exafs-r``.

    Split out of ``_cmd_xas_plot`` rather than branching inside it: the
    EXAFS views take a different quantity (chi(k), not mu(E)), a
    different set of options (k-weighting and the transform window), and
    -- for the R view -- an optional structure to read shell distances
    from. Sharing one function would have meant a body that is mostly
    two disjoint halves.
    """
    from . import plotting

    _exafs_spectrum = _read_spectrum_json(args.input)
    spectra = {
        args.label
        or _default_plot_label(_exafs_spectrum, fallback=Path(args.input).stem): _exafs_spectrum
    }
    if args.bulk:
        bulk_label = args.bulk_label or "bulk"
        spectra = {bulk_label: _read_spectrum_json(args.bulk), **spectra}
    else:
        bulk_label = None

    for label, spectrum in spectra.items():
        if spectrum.kind != "exafs":
            raise CLIError(
                f"--mode {args.mode} needs an EXAFS chi(k) spectrum, but "
                f"{label!r} has kind={spectrum.kind!r}. Parse a directory set "
                "up with 'spec exafs setup' (or 'spec xas setup --backend feff "
                "--feff-spectrum EXAFS') -- a XANES run gives mu(E), which has "
                "no k axis to transform."
            )

    k_range = tuple(args.k_range) if args.k_range else (3.0, 15.0)
    common = {
        "bulk_label": bulk_label,
        "k_weight": args.k_weight,
        "k_range": k_range,
        "window": args.window,
        "dk": args.dk,
    }
    if args.xlim is not None:
        common["xlim"] = tuple(args.xlim)

    if args.mode == "exafs-k":
        plotting.plot_exafs_k(spectra, show_window=args.show_window, filename=args.output, **common)
    else:
        shells = None
        if args.shells_structure:
            if args.shells_site is None:
                raise CLIError("--shells-structure needs --shells-site (the absorbing site index)")
            from .geometry import neighbour_shells

            shells = neighbour_shells(
                _read_structure(args.shells_structure), args.shells_site, r_max=args.shells_rmax
            )
            _vprint(args, f"({len(shells)} coordination shell(s) within {args.shells_rmax} A)")
        plotting.plot_exafs_r(spectra, shells=shells, filename=args.output, **common)

    print(f"Wrote {args.output}")
    return 0


# XANES and EXAFS are two *regions* of one absorption spectrum. The point
# this text exists to make is that they are not two accuracy levels of one
# calculation: they need different FEFF machinery (see `_feff.py`'s "XANES
# vs EXAFS" table), so a run configured for one is wrong -- plausibly,
# silently wrong -- in the other's region, and there is no third mode that
# is "both, less accurately". Shown as the epilog of all three front doors
# and of their `setup` stages, because the mistake is reachable from any
# of them.
_XAS_REGION_EPILOG = """\
XANES and EXAFS are two REGIONS of one absorption spectrum, not two
accuracy levels of one calculation:

  spec xanes   Near the edge (~50-150 eV above it). The photoelectron is
               slow, its mean free path is long and multiple scattering is
               strong, so the scattering problem is solved exactly inside
               a sphere -- FEFF's FMS card, no path expansion. The
               observable is mu(E), sensitive to site symmetry, oxidation
               state and empty-state structure.
  spec exafs   Far above the edge, out to k ~ 20 A^-1. The photoelectron
               is fast, its mean free path is short, and single plus
               few-leg scattering dominates, so the same problem is solved
               as a path expansion -- FEFF's RPATH card, no FMS -- which
               also yields the per-path decomposition EXAFS fitting needs.
               The observable is chi(k), and its Fourier transform
               chi(R), where distances and coordination numbers live.
  spec xas     The generic entry point over both regions. VASP, FEFF and
               GPAW are available for XAS; FEFF also provides EXAFS through
               --feff-spectrum XANES|EXAFS. GPAW currently supports K edges.

Neither region is an approximation of the other, and no single spectrum
is the sum of the two -- FMS and RPATH are different physics, not a speed
knob with the same answer at either end. Run the region you want to look
at; to prepare both, run both setups into separate output directories.

Backends (--backend, on setup):
  vasp   A periodic supercell with an explicit core hole (ICORELEVEL=2):
         periodic images of the core hole to converge away, and currently
         problematic here -- the real CdTe fixture's spectrum comes out
         essentially empty (docs/xas-diagnosis.md). No EXAFS route at all.
  feff   A finite real-space cluster in multiple scattering: no POTCAR,
         no NBANDS, no k-mesh, and no periodic image of the core hole.
         Better XANES, and the only route to EXAFS. Needs the FEFF binary
         to *run* (not a pip dependency -- see 'spec info' and
         docs/tutorial.md section 4); writing inputs and parsing output
         work without it.

See docs/backends.md (backends), docs/exafs.md (EXAFS and the Fourier
transform's conventions), docs/xas-diagnosis.md (the VASP route's
problem).
"""

_XAS_REGION_HELP = {
    None: "X-ray absorption, generic entry point (either region, either backend)",
    "XANES": "XANES: the near-edge region, mu(E) by full multiple scattering (FMS)",
    "EXAFS": "EXAFS: far above the edge, chi(k)/chi(R) by path expansion (RPATH), FEFF only",
}

_XAS_REGION_DESCRIPTION = {
    None: (
        "X-ray absorption, generic entry point: pick the spectral region with "
        "--feff-spectrum XANES|EXAFS and the backend with --backend vasp|feff. "
        "'spec xanes' and 'spec exafs' run this same code with each region's own "
        "defaults, flags and help."
    ),
    "XANES": (
        "XANES -- the near-edge region of an absorption spectrum: full multiple "
        "scattering (FEFF's FMS card) over a short window above the edge, read "
        "back as mu(E). Defaults to --backend feff, the better of the two routes "
        "for this region; --backend vasp gives the supercell core-hole "
        "(ICORELEVEL=2) calculation instead."
    ),
    "EXAFS": (
        "EXAFS -- the region far above the edge: a path expansion (FEFF's RPATH "
        "card) out to k ~ 20 A^-1, read back as chi(k) and Fourier-transformed to "
        "chi(R), where first-shell distances and coordination numbers are read. "
        "FEFF only -- the VASP supercell core-hole route has no EXAFS path."
    ),
}


def _add_xas_region_parser(
    techniques: argparse._SubParsersAction, name: str, *, region: str | None
) -> None:
    """Build ``spec xas`` (``region=None``), ``spec xanes``
    (``region="XANES"``) or ``spec exafs`` (``region="EXAFS"``).

    One builder and one set of handlers behind all three subcommands: the
    regions differ in their **defaults**, in **which flags are worth
    showing**, and in **help text** -- never in which code runs. The
    handlers stay region-agnostic and read what they need off the
    namespace (``feff_spectrum``, ``mode``, and the ``region``/
    ``default_backend`` markers ``set_defaults`` puts there), so adding a
    region here cannot fork the physics.

    What each region actually changes, against ``spec xas``:

    - ``--backend``: ``xanes`` defaults to ``feff`` (the better route for
      this region) with ``vasp`` still available; ``exafs`` accepts only
      ``feff``, because the supercell core-hole route computes no path
      expansion and so has no EXAFS to give.
    - ``--feff-spectrum``: not offered by either -- the subcommand *is*
      the region.
    - VASP-only flags (``--potcar``/``--kpoints``/``--incar``/
      ``--nbands``/``--cl-z``/``--method``): shown by ``xanes``, not shown
      at all by ``exafs``.
    - ``plot --mode``: not offered by ``xanes`` (mu(E) is a XANES
      spectrum's only view); ``exafs`` offers ``exafs-k`` (default) and
      ``exafs-r``.
    - ``plot --fwhm``: not offered by either (nothing to broaden);
      ``spec xas plot`` keeps it, and keeps rejecting it with the reason.
    - ``parse``: each named region refuses a directory set up for the
      other, rather than quietly writing the other quantity.

    ``spec xas`` keeps every flag and every default it had, so existing
    scripts and every documented command line still behave identically.
    """
    from .backends import available_backends

    is_generic = region is None
    feff_only = region == "EXAFS"
    default_backend = "vasp" if is_generic else "feff"

    xas_parser = techniques.add_parser(
        name,
        help=_XAS_REGION_HELP[region],
        description=_XAS_REGION_DESCRIPTION[region],
        epilog=_XAS_REGION_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    stages = xas_parser.add_subparsers(dest="stage", required=True)

    if is_generic:
        setup_help = "Write XAS inputs for VASP, FEFF clusters or GPAW K-edge calculations"
    elif feff_only:
        setup_help = "Write the FEFF EXAFS (RPATH) cluster inputs, one directory per inequivalent absorber"
    else:
        setup_help = "Write XANES inputs: FEFF clusters (default), VASP core holes or GPAW K edges"

    setup = stages.add_parser(
        "setup",
        help=setup_help,
        description=setup_help,
        epilog=_XAS_REGION_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_common_setup_args(setup, include_vasp_flags=not feff_only)
    if feff_only:
        setup.add_argument(
            "--backend", choices=available_backends("exafs"), default="feff",
            help="FEFF only -- spelled out rather than implied because the "
                 "restriction is physical, not an omission: the VASP supercell "
                 "core-hole route's energy grid comes from how many empty bands "
                 "converged, not from a k_max, and it computes no path expansion, "
                 "so it has no EXAFS to give ('spec xas setup --backend vasp "
                 "--feff-spectrum EXAFS' is rejected there too). FEFF = finite "
                 "real-space cluster, multiple scattering, no periodic image of "
                 "the core hole (see docs/backends.md)",
        )
    else:
        setup.add_argument(
            "--backend", choices=available_backends("xas" if is_generic else "xanes"), default=default_backend,
            help=f"(default: {default_backend}) 'vasp': periodic supercell with an "
                 "explicit core hole, ICORELEVEL=2 -- periodic images of the hole to "
                 "converge away, and currently problematic here (docs/xas-diagnosis.md). "
                 "'feff': a finite real-space cluster in multiple scattering -- no "
                 "POTCAR/NBANDS/k-mesh, no periodic core-hole image, better XANES, and "
                 "the only route to EXAFS (see docs/backends.md). "
                 "'gpaw': K-edge transition-potential XAS in finite-difference mode "
                 "(see docs/gpaw.md)",
        )
    setup.add_argument(
        "--absorber-species", required=True,
        help="Species of the absorbing atom (e.g. Te) -- one calculation per "
             "inequivalent site of that species",
    )
    setup.add_argument(
        "--edge", default="K",
        help="X-ray edge (default: K). VASP takes combined spin-orbit labels "
             "(K, L1, L23, M45); FEFF distinguishes L2/L3" if not feff_only else
             "X-ray edge in FEFF's own notation (default: K; K, L1, L2, L3, M1, ...)",
    )
    if feff_only:
        # No VASP backend reachable from this subcommand, so its flags are
        # not offered at all rather than offered and then rejected. The
        # shared handler still reads them off the namespace.
        setup.set_defaults(cl_z=1.0, method="xch", nbands=None)
    else:
        setup.add_argument("--gpaw-settings", metavar="JSON", help="GPAW only: calculator settings JSON file (h, nbands, kpts, xc, ...)")
        setup.add_argument("--gpaw-core-hole", type=float, choices=(0.5, 1.0), default=0.5,
                           help="GPAW only: 1s core-hole occupation removed (default: 0.5)")
        setup.add_argument("--gpaw-fwhm", type=float, default=0.5,
                           help="GPAW only: Gaussian FWHM in eV (default: 0.5)")
        setup.add_argument("--gpaw-dks-energies", metavar="JSON",
                           help="GPAW only: JSON object mapping calculated site indices to DKS transition energies in eV")
        setup.add_argument("--cl-z", type=float, default=1.0, help="VASP backend only: core-hole charge")
        setup.add_argument(
            "--method", choices=("xch", "fch"), default="xch",
            help="VASP backend only. xch: the excited electron stays, in the conduction band; "
                 "fch: it leaves and a background compensates. A NELECT given with --incar "
                 "(or by --from-json) is the cell's GROUND-state count; the core-hole count "
                 "(+CLZ for xch) is derived from it",
        )
        setup.add_argument("--nbands", type=int, default=None, help="VASP backend only. Default: a generous estimate from the neutral electron count (see vasp_electrons.resolve_nbands)")
    setup.add_argument(
        "--defect-frac-coords", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None,
        help="Defect position in fractional coordinates of --structure, used with "
             "--max-radius to skip absorbers too far away to be affected by it",
    )
    setup.add_argument(
        "--max-radius", type=float, default=None,
        help="Only set up absorbers within this distance (Angstrom) of "
             "--defect-frac-coords; farther sites are recorded in the manifest but "
             "not calculated. With --from-json it is filled in when the absorber "
             "is the dopant on the defect site and alone in the cell",
    )
    setup.add_argument(
        "--cluster-radius", type=float, default=None,
        help=(
            "Radius (Angstrom) of the cluster cut around each absorber -- this "
            "backend's main convergence parameter (default: 10.0, pymatgen's own). "
            "Every path RPATH sums stays within its own half-path length of the "
            "absorber, so the default radius exactly matches RPATH's default 10 A "
            "and a smaller one silently truncates the outer shells EXAFS exists to "
            "measure; raise the two together (--feff-tag RPATH=12 --cluster-radius 12) "
            "if you need longer paths"
            if feff_only else
            "FEFF backend only: radius (Angstrom) of the cluster cut around each "
            "absorber -- this backend's main convergence parameter (default: 10.0). "
            "A XANES run solves the scattering exactly only inside FMS's own radius "
            "(7.5 A by default), so atoms between that and the cluster edge enter "
            "through the potentials rather than the FMS matrix"
        ),
    )
    setup.add_argument(
        "--corehole", default="FSR", choices=("FSR", "RPA", "NONE", "NOHOLE"),
        help=("Core-hole treatment" if feff_only else "FEFF backend only: core-hole treatment")
             + " -- FSR (default, final-state rule, full core hole), RPA (screened), "
               "NONE/NOHOLE (no core hole)",
    )
    setup.add_argument(
        "--exchange", type=float, nargs="+", default=None, metavar="V",
        help=("Replaces" if feff_only else "FEFF backend only: replaces")
             + " FEFF's EXCHANGE card, e.g. --exchange 0 0.0 0.0 2 "
               "(the default: Hedin-Lundqvist self-energy)",
    )
    setup.add_argument(
        "--scf-radius", type=float, default=None,
        help=("Self-consistency" if feff_only else "FEFF backend only: self-consistency")
             + " cluster radius (Angstrom), the first field of FEFF's SCF card "
               "(default: 4.5)",
    )
    if is_generic:
        setup.add_argument(
            "--feff-spectrum", default="XANES", choices=("XANES", "EXAFS"),
            help="FEFF backend only: which spectral region to compute, i.e. which "
                 "FEFF modules run and which card sets the grid -- XANES (default, "
                 "FMS) or EXAFS (RPATH). 'spec xanes' and 'spec exafs' are the same "
                 "choice with the rest of each region's defaults attached",
        )
    else:
        # Fixed by which subcommand was typed: this *is* the region.
        setup.set_defaults(feff_spectrum=region)
    setup.add_argument(
        "--feff-tag", action="append", metavar="TAG=VALUE",
        help=(
            "Extra feff.inp card, repeatable -- the FEFF-side equivalent of "
            "--incar. This region's own knobs live here: --feff-tag EXAFS=18 "
            "(k_max in A^-1, default 20), --feff-tag RPATH=12 (longest half-path "
            "in A, default 10 -- raise --cluster-radius with it)"
            if feff_only else
            "FEFF backend only: extra feff.inp card, repeatable -- the FEFF-side "
            "equivalent of --incar (e.g. --feff-tag FMS=9.0, the "
            "full-multiple-scattering radius). A XANES setup leaves out pymatgen's "
            "LDOS card (never read, most of the run time): --feff-tag "
            "LDOS='-30. 15. .1' puts it back"
        ),
    )
    setup.add_argument(
        "--feff-site-scf", action="append", metavar="SITE=CARD",
        help=("An" if feff_only else "FEFF backend only: an")
             + " SCF card for one site, repeatable; the other sites keep the folder's. SITE is the "
               "site's folder or index (site-071 or 71), CARD a whole card ('4.5 0 100 0.1 20') or "
               "'linear': the folder's card with 20 iterations of linear mixing before Broyden, for "
               "a site whose SCF stopped on bad counts. The manifest records each site's card",
    )
    setup.set_defaults(func=_cmd_xas_setup, region=region, default_backend=default_backend)

    parse_help = "Parse a completed calculation into a Spectrum JSON"
    if not is_generic:
        parse_help += " (refuses a directory set up for the other region)"
    parse = stages.add_parser("parse", help=parse_help, description=parse_help)
    parse.add_argument(
        "--dir", required=True,
        help="generate_xas_calculation output directory -- the backend *and* the "
             "spectral region are read back from its manifest, so there is no "
             "--backend or --feff-spectrum flag here",
    )
    parse.add_argument("--output", default=None, help="Where to write the Spectrum JSON (default: <dir>/xas_spectrum.json)")
    parse.add_argument(
        "--verbose", action="store_true",
        help="Report which backend wrote the directory, and whether its energies "
             "still need an alignment step",
    )
    if not feff_only:
        # A FEFF or GPAW directory has no OUTCAR to check, so these only
        # ever bite on --backend vasp -- but the exafs subcommand cannot
        # reach that backend at all, and is not offered flags it would
        # always ignore (same rule as its VASP-only setup flags).
        parse.add_argument(
            "--electron-count-tol", type=float, default=None, metavar="ELECTRONS",
            help="VASP directories only: how far a site's final density may drift from "
                 "its own OUTCAR's NELECT, and how far the sites may disagree, before "
                 "the parse is refused (default: 1e-2 electrons)",
        )
        parse.add_argument(
            "--magnetisation-tol", type=float, default=None, metavar="MU_B",
            help="VASP directories only: how far the sites may disagree about the total "
                 "magnetisation they converged to before the parse is refused "
                 "(default: 5e-2 muB)",
        )
    _add_alignment_args(parse, with_outcars=False)
    parse.add_argument(
        "--u-sweep", action="store_true",
        help="--dir is a --u-sweep root: parse every U point and also write "
             "u_sweep_spectra.json, the {label: Spectrum} overlay",
    )
    _add_allow_unconverged(
        parse,
        _ALLOW_UNCONVERGED_FEFF_HELP if feff_only
        else _ALLOW_UNCONVERGED_HELP + ". The same for FEFF sites whose log says the SCF ran "
                                       "out of iterations (docs/backends.md)",
    )
    parse.set_defaults(func=_cmd_xas_parse, region=region)

    if is_generic:
        plot_help = "Plot a Spectrum JSON (optionally vs. a bulk one); XANES mu(E) or EXAFS chi(k)/chi(R)"
    elif feff_only:
        plot_help = "Plot k^n chi(k) (--mode exafs-k, default) or |chi(R)| (--mode exafs-r), optionally vs. a bulk one"
    else:
        plot_help = "Plot mu(E) from a Spectrum JSON, optionally against a bulk one"
    plot = stages.add_parser("plot", help=plot_help, description=plot_help)
    if is_generic:
        plot.add_argument(
            "--mode", choices=("xas", "exafs-k", "exafs-r"), default="xas",
            help="'xas' (default): mu(E), the XANES view. 'exafs-k': k^n chi(k). "
                 "'exafs-r': |chi(R)|, the Fourier transform where shell distances "
                 "are read (see docs/exafs.md)",
        )
    elif feff_only:
        plot.add_argument(
            "--mode", choices=("exafs-k", "exafs-r"), default="exafs-k",
            help="'exafs-k' (default): k^n chi(k), what FEFF computed. 'exafs-r': "
                 "|chi(R)|, its Fourier transform, where shell distances and "
                 "coordination numbers are read (see docs/exafs.md)",
        )
    else:
        # mu(E) is the only view a XANES spectrum has: no k axis to weight,
        # nothing to transform. A --mode flag with one choice would only
        # suggest otherwise.
        plot.set_defaults(mode="xas")
    _add_common_plot_args(plot, include_fwhm=is_generic)
    if is_generic or feff_only:
        exafs_prefix = "" if feff_only else "EXAFS modes: "
        plot.add_argument(
            "--k-weight", type=int, default=2,
            help=f"{exafs_prefix}the n in k^n chi(k) (default: 2)",
        )
        plot.add_argument(
            "--k-range", type=float, nargs=2, metavar=("KMIN", "KMAX"), default=None,
            help=f"{exafs_prefix}transform/window range in A^-1 (default: 3 15)",
        )
        plot.add_argument(
            "--window", default="hanning", choices=("hanning", "kaiser", "rect"),
            help=f"{exafs_prefix}apodisation window (default: hanning, the EXAFS standard)",
        )
        plot.add_argument(
            "--dk", type=float, default=1.0,
            help=f"{exafs_prefix}width (A^-1) of the window taper at each end (default: 1.0)",
        )
        plot.add_argument(
            "--show-window", action="store_true",
            help="--mode exafs-k only: shade the transform window over the spectrum",
        )
        plot.add_argument(
            "--shells-structure", default=None,
            help="--mode exafs-r only: structure file to read crystallographic shell "
                 "distances from, for peak assignment (needs --shells-site)",
        )
        plot.add_argument(
            "--shells-site", type=int, default=None,
            help="--mode exafs-r only: absorbing site index in --shells-structure",
        )
        plot.add_argument(
            "--shells-rmax", type=float, default=6.0,
            help="--mode exafs-r only: farthest shell to mark, Angstrom (default: 6.0)",
        )
    plot.set_defaults(func=_cmd_xas_plot, region=region)


def _add_xas_parser(techniques: argparse._SubParsersAction) -> None:
    _add_xas_region_parser(techniques, "xas", region=None)


def _add_xanes_parser(techniques: argparse._SubParsersAction) -> None:
    _add_xas_region_parser(techniques, "xanes", region="XANES")


def _add_exafs_parser(techniques: argparse._SubParsersAction) -> None:
    _add_xas_region_parser(techniques, "exafs", region="EXAFS")


# ---------------------------------------------------------------------------
# optical
# ---------------------------------------------------------------------------


def _cmd_optical_setup(args: argparse.Namespace) -> int:
    from . import optical

    if args.backend == "vasp" and args.kpoints is None:
        raise CLIError("--backend vasp requires explicit --kpoints (for example '4 4 4')")
    gpaw_options = {}
    for flag in ("gpaw_settings", "gpaw_response_settings"):
        filename = getattr(args, flag, None)
        if filename is not None:
            if args.backend != "gpaw":
                raise CLIError(f"--{flag.replace('_', '-')} requires --backend gpaw")
            with open(filename) as stream:
                value = json.load(stream)
            if not isinstance(value, dict):
                raise CLIError(f"--{flag.replace('_', '-')} must contain a JSON object")
            gpaw_options[flag] = value
    structure = _setup_structure(args, "optical")
    if args.backend == "gpaw":
        if args.kpoints is not None:
            raise CLIError("For GPAW, set kpts in --gpaw-settings instead of --kpoints")
        context = getattr(args, "_defect_context", None)
        if context is not None:
            if context.charge_state != 0 or context.magnetism[0] == "magnetic":
                raise CLIError("GPAW optical response currently supports neutral, non-magnetic entries only")
            if context.inherited_incar:
                _vprint(args, "(GPAW uses --gpaw-settings; source INCAR settings are not translated)")
        kpoints = None
        incar_settings = _incar_overrides_with_shortcuts(args)
    else:
        kpoints = _parse_kpoints(args.kpoints)
        incar_settings = _inherited_incar_settings(args, _incar_overrides_with_shortcuts(args))

    def _setup(output_dir: Path) -> dict:
        return optical.generate_optical_calculation(
            structure, output_dir, kpoints, nbands=args.nbands, potcar_path=args.potcar,
            nedos=args.nedos, cshift=args.cshift, incar_settings=incar_settings or None,
            backend=args.backend, **gpaw_options,
        )

    return _run_setup(args, _setup, structure)


def _cmd_optical_parse(args: argparse.Namespace) -> int:
    from . import optical

    diel = optical.parse_optical_calculation(
        args.dir, local_field_effects=getattr(args, "local_field_effects", None),
    )
    quantity = {
        "absorption": optical.absorption_coefficient,
        "eels": optical.energy_loss_function,
        "reflectivity": optical.reflectivity,
    }[args.quantity](diel, component=args.component)
    output = args.output or str(Path(args.dir) / f"optical_{args.quantity}.json")
    _write_spectrum_json(quantity, output)
    print(f"Wrote {output}")
    return 0


def _cmd_optical_das(args: argparse.Namespace) -> int:
    from . import optical

    lfe = getattr(args, "local_field_effects", None)
    defect = optical.parse_optical_calculation(args.defect, local_field_effects=lfe)
    bulk = optical.parse_optical_calculation(args.bulk, local_field_effects=lfe)
    result = optical.absorption_cross_section(
        defect, bulk, defects_per_cell=args.defects_per_cell, component=args.component,
        volume_A3=args.volume, metadata={"defect_dir": str(args.defect), "bulk_dir": str(args.bulk)},
    )
    md = result.metadata
    _vprint(args, f"(supercell defect concentration {md['supercell_defect_concentration_cm-3']:.3g} cm^-3; "
                  f"chord vs dilute-limit slope {md['supercell_nonlinearity']:.1%} of the peak, "
                  f"at {md['supercell_nonlinearity_at_eV']:.2f} eV)")
    if args.concentration is not None:
        result = optical.defect_absorption(result, args.concentration)
    name = "optical_defect_absorption.json" if args.concentration is not None else "optical_cross_section.json"
    output = args.output or str(Path(args.defect) / name)
    _write_spectrum_json(result, output)
    print(f"Wrote {output}")
    return 0


def _cmd_optical_plot(args: argparse.Namespace) -> int:
    """``_cmd_plot_generic`` for every optical quantity except the three
    differences (optical.py's module docstring, part 4b). Those go to
    ``plot_differential_absorption``, which keeps their absolute size and
    sign; ``plot_comparison`` would normalise and stack them."""
    from .plotting import _DIFFERENTIAL_ABSORPTION_YLABELS

    spectrum = _read_spectrum_json(args.input)
    if spectrum.metadata.get("quantity") not in _DIFFERENTIAL_ABSORPTION_YLABELS:
        return _cmd_plot_generic(args)
    if args.bulk:
        raise CLIError(
            f"{args.input} is already a difference against a bulk calculation "
            f"({spectrum.metadata['quantity']}); --bulk has nothing to add to it"
        )
    if args.fwhm is not None:
        raise CLIError(f"{args.input} is a continuous curve; --fwhm does not apply to it")
    from . import plotting

    label = args.label or _default_plot_label(spectrum, fallback=Path(args.input).stem)
    plotting.plot_differential_absorption(
        {label: spectrum}, xlim=tuple(args.xlim) if args.xlim is not None else None,
        filename=args.output,
    )
    print(f"Wrote {args.output}")
    return 0


def _add_optical_parser(techniques: argparse._SubParsersAction) -> None:
    from .backends import available_backends

    optical_parser = techniques.add_parser("optical", help="UV-Vis absorption / reflectivity / EELS (VASP or GPAW)")
    stages = optical_parser.add_subparsers(dest="stage", required=True)

    setup = stages.add_parser("setup", help="Write VASP LOPTICS inputs or GPAW RPA response scripts")
    _add_common_setup_args(setup, kpoints_default=None)
    setup.add_argument("--backend", choices=available_backends("optical"), default="vasp")
    setup.add_argument("--gpaw-settings", metavar="JSON",
                       help="GPAW calculator settings JSON; explicit kpts mesh required")
    setup.add_argument("--gpaw-response-settings", metavar="JSON",
                       help="GPAW RPA response JSON (frequencies, eta, ecut, ...); q=0 only")
    setup.add_argument("--nbands", type=int, default=None, help="Default: a generous estimate (see vasp_electrons.resolve_nbands) -- needs --potcar")
    setup.add_argument("--nedos", type=int, default=3000)
    setup.add_argument("--cshift", type=float, default=0.1)
    setup.set_defaults(func=_cmd_optical_setup)

    parse = stages.add_parser("parse", help="Parse a completed calculation into a Spectrum JSON")
    parse.add_argument("--dir", required=True, help="generate_optical_calculation output directory")
    parse.add_argument("--quantity", choices=("absorption", "eels", "reflectivity"), default="absorption")
    parse.add_argument("--local-field-effects", action=argparse.BooleanOptionalAction, default=None,
                       help="Select GPAW export with/without local-field effects (default: with); "
                            "VASP LOPTICS supports only without")
    parse.add_argument("--component", default="isotropic", help="'isotropic' (default), 'xx', 'yy', or 'zz'")
    parse.add_argument("--output", default=None)
    parse.add_argument(
        "--u-sweep", action="store_true",
        help="--dir is a --u-sweep root: parse every U point and also write "
             "u_sweep_spectra.json, the {label: Spectrum} overlay",
    )
    _add_allow_unconverged(parse)
    parse.set_defaults(func=_cmd_optical_parse)

    das = stages.add_parser(
        "das",
        help="A defect's absorption cross-section per defect (cm^2), or its differential "
             "absorption at --concentration (cm^-1), from defect and bulk calculations",
    )
    das.add_argument("--defect", required=True, help="Defect-supercell calculation directory (one charge state)")
    das.add_argument("--bulk", required=True, help="Bulk-supercell calculation directory: the cell the defect was made from")
    das.add_argument(
        "--concentration", type=float, default=None, metavar="CM-3",
        help="Write the defect's absorption at this concentration, N*sigma in cm^-1, "
             "instead of the cross-section sigma in cm^2",
    )
    das.add_argument("--defects-per-cell", type=int, default=1, help="Defects in the supercell (default: 1)")
    das.add_argument("--component", default="isotropic", help="'isotropic' (default), 'xx', 'yy', or 'zz'")
    das.add_argument("--volume", type=float, default=None, metavar="A3",
                     help="Supercell volume; default: from the defect calculation's POSCAR")
    das.add_argument("--local-field-effects", action=argparse.BooleanOptionalAction, default=None,
                     help="GPAW exports only, as for 'parse'")
    das.add_argument("--output", default=None,
                     help="Default: <defect>/optical_cross_section.json (or optical_defect_absorption.json)")
    das.add_argument("--verbose", action="store_true",
                     help="Show the supercell's own defect concentration and how linear it is")
    _add_allow_unconverged(das)
    das.set_defaults(func=_cmd_optical_das)

    plot = stages.add_parser("plot", help="Plot a Spectrum JSON (optionally vs. a bulk one)")
    _add_common_plot_args(plot)
    plot.set_defaults(func=_cmd_optical_plot)


# ---------------------------------------------------------------------------
# photoemission
# ---------------------------------------------------------------------------


def _cmd_photoemission_setup(args: argparse.Namespace) -> int:
    from . import photoemission

    structure = _setup_structure(args, "photoemission")
    kpoints = _parse_kpoints(args.kpoints)
    incar_settings = _inherited_incar_settings(args, _incar_overrides_with_shortcuts(args))

    def _setup(output_dir: Path) -> dict:
        return photoemission.generate_pdos_calculation(
            structure, output_dir, kpoints, nbands=args.nbands, potcar_path=args.potcar,
            nedos=args.nedos, incar_settings=incar_settings or None,
        )

    return _run_setup(args, _setup, structure)


def _cmd_photoemission_parse(args: argparse.Namespace) -> int:
    from . import photoemission

    vasprun_path = args.vasprun or str(Path(args.dir) / "vasprun.xml")
    spectrum = photoemission.photoemission_spectrum(
        vasprun_path, weighting=args.weighting, align_to_efermi=not args.no_align, occupied_only=not args.include_unoccupied,
        gaussian=args.gaussian, lorentzian=args.lorentzian, xmin=args.xmin, xmax=args.xmax,
        spin_resolved=args.spin_resolved,
    )
    output = args.output or str(Path(args.dir) / "photoemission_spectrum.json")
    _write_spectrum_json(spectrum, output)
    print(f"Wrote {output}")
    return 0


def _add_photoemission_parser(techniques: argparse._SubParsersAction) -> None:
    pe_parser = techniques.add_parser("photoemission", help="Valence-band photoemission (UPS/XPS/HAXPES via Galore)")
    stages = pe_parser.add_subparsers(dest="stage", required=True)

    setup = stages.add_parser("setup", help="Write the LORBIT=11 PDOS VASP inputs")
    _add_common_setup_args(setup, kpoints_required=True)
    setup.add_argument("--nbands", type=int, default=None, help="Default: a generous estimate (see vasp_electrons.resolve_nbands) -- needs --potcar")
    setup.add_argument("--nedos", type=int, default=3000)
    setup.set_defaults(func=_cmd_photoemission_setup)

    parse = stages.add_parser("parse", help="Parse a completed calculation into a Spectrum JSON")
    parse.add_argument("--dir", required=True, help="Directory containing vasprun.xml")
    parse.add_argument("--vasprun", default=None, help="Explicit vasprun.xml path (default: <dir>/vasprun.xml)")
    parse.add_argument("--weighting", default="alka", help="'alka' (XPS, default), 'he2' (UPS), 'yeh_haxpes', or a beam energy in keV")
    parse.add_argument("--no-align", action="store_true", help="Do not align to E_F")
    parse.add_argument("--include-unoccupied", action="store_true", help="Do not truncate to the occupied side")
    parse.add_argument(
        "--xmin", type=float, default=None,
        help="Lower energy bound (eV, original vasprun.xml convention -- before E_F alignment/binding-energy flip). "
             "Also silences the semi-core-DOS warning by restricting the window to the genuine valence band "
             "(see photoemission_spectrum's docstring); default: Galore auto-ranges with a 5%% pad",
    )
    parse.add_argument("--xmax", type=float, default=None, help="Upper energy bound (eV), same convention as --xmin")
    parse.add_argument("--gaussian", type=_float_or_none, default=0.3, help="Gaussian broadening FWHM (eV); 'none' disables it (default: 0.3)")
    parse.add_argument("--lorentzian", type=_float_or_none, default=None, help="Lorentzian broadening FWHM (eV) (default: none)")
    parse.add_argument(
        "--spin-resolved", action="store_true",
        help="Also write each spin channel's spectrum (metadata 'intensities_by_spin'). The total is "
             "their sum either way, and 'spin_treatment' in the metadata says so; needs an ISPIN = 2 run",
    )
    parse.add_argument("--output", default=None)
    parse.add_argument(
        "--u-sweep", action="store_true",
        help="--dir is a --u-sweep root: parse every U point and also write "
             "u_sweep_spectra.json, the {label: Spectrum} overlay",
    )
    parse.set_defaults(func=_cmd_photoemission_parse)

    plot = stages.add_parser("plot", help="Plot a Spectrum JSON (optionally vs. a bulk one)")
    _add_common_plot_args(plot)
    plot.set_defaults(func=_cmd_plot_generic)


# ---------------------------------------------------------------------------
# tas (transient absorption)
# ---------------------------------------------------------------------------


def _cmd_tas_setup(args: argparse.Namespace) -> int:
    from . import tas

    if getattr(args, "from_json", None):
        raise CLIError(
            "spec tas setup is for the bulk host: its occupation model needs a clean gap "
            "between a full valence band and an empty conduction band, which a defect "
            "supercell's in-gap states break. A defect enters 'spec tas defect' through "
            "its charge states' cross-sections ('spec optical das'), never as a supercell "
            "run through this model (tas.py's module docstring, part 6). Set this up on "
            "the bulk cell with --structure."
        )
    structure = _setup_structure(args, "tas")
    kpoints = _parse_kpoints(args.kpoints)
    incar_settings = _incar_overrides_with_shortcuts(args)

    def _setup(output_dir: Path) -> dict:
        return tas.generate_tas_calculation(
            structure, output_dir, kpoints, nbands=args.nbands, potcar_path=args.potcar,
            nedos=args.nedos, cshift=args.cshift, incar_settings=incar_settings or None,
        )

    return _run_setup(args, _setup, structure)


def _cmd_tas_parse(args: argparse.Namespace) -> int:
    from . import tas

    transitions = tas.parse_tas_calculation(
        args.dir, vasprun_name=args.vasprun, waveder_name=args.waveder,
        check_against_vasp=not args.no_vasp_check, allow_spin_polarised=args.allow_spin_polarised,
    )
    spectrum = tas.transient_absorption(
        transitions, args.temperature, args.carrier_density, hole_density=args.hole_density,
        dark_fermi_level=args.dark_fermi_level, sigma=args.sigma, cshift=args.cshift,
        band_gap=args.band_gap, energy_range=(args.emin, args.emax),
        quasi_fermi_levels=args.quasi_fermi_levels, band_window_eV=args.band_window,
    )
    check = transitions.metadata.get("dielectric_self_check") or {}
    if check.get("compared"):
        _vprint(args, f"(WAVEDER self-check: rebuilt eps2 within "
                      f"{check['max_relative_deviation_eps2']:.1e} of VASP's own)")
    if args.dark_fermi_level is not None:
        _vprint(args, _background_summary(spectrum.metadata))
    _vprint(args, _quasi_fermi_summary(spectrum.metadata))
    output = args.output or str(Path(args.dir) / "tas_spectrum.json")
    _write_spectrum_json(spectrum, output)
    print(f"Wrote {output}")
    return 0


def _quasi_fermi_summary(md: dict) -> str:
    def level(value):
        return "none (no carriers)" if value is None else f"{value:+.3f} eV"

    return (f"(mu_e - CBM = {level(md['electron_quasi_fermi_minus_cbm_eV'])}, "
            f"VBM - mu_h = {level(md['vbm_minus_hole_quasi_fermi_eV'])})")


def _background_summary(md: dict) -> str:
    return (f"(dark Fermi level {md['dark_fermi_level_eV']:.3f} eV above the VBM: background "
            f"n_0 = {md['dark_electron_density_cm-3']:.3g}, p_0 = {md['dark_hole_density_cm-3']:.3g} cm^-3)")


def _charge_map(pairs: list[list[str]] | None, flag: str, convert) -> dict:
    """``[["-1", "0.3"], ["+1", "x.json"]]`` -> ``{-1: convert("0.3"), ...}``.

    Charge and value are two words, not ``Q=VALUE``, because argparse would
    read ``-1=0.3`` as an option; ``-1`` on its own it takes as a number.
    """
    mapping: dict = {}
    for charge, value in pairs or []:
        try:
            key = int(charge)
        except ValueError:
            raise CLIError(f"{flag} expects a charge state (an integer such as -1, 0, +2), got {charge!r}") from None
        if key in mapping:
            raise CLIError(f"{flag} gives charge state {charge} twice")
        try:
            mapping[key] = convert(value)
        except ValueError as exc:
            raise CLIError(f"{flag} {charge} {value}: {exc}") from None
    return mapping


_SINGLE_DEFECT_FLAGS = (
    ("--cross-section", "cross_section"), ("--dark-charge", "dark_charge"),
    ("--dark-fermi-level", "dark_fermi_level"), ("--doped-thermodynamics", "doped_thermodynamics"),
    ("--defect", "defect"), ("--defect-concentration", "defect_concentration"),
    ("--electron-capture", "electron_capture"), ("--hole-capture", "hole_capture"),
    ("--transition-level", "transition_level"), ("--light-population", "light_population"),
    ("--chempot-limit", "chempot_limit"), ("--annealing-temperature", "annealing_temperature"),
    ("--bulk-dos", "bulk_dos"), ("--gap-tolerance", "gap_tolerance"),
)
_DEFECT_FILE_KEYS = {"concentration", "dark_charge", "transition_levels", "doped_name", "cross_sections",
                     "electron_capture", "hole_capture", "light_populations"}


def _defects_file(args: argparse.Namespace, host, *, kinetics: bool) -> SimpleNamespace:
    """Several defect species from --defects FILE (YAML or JSON), resolved
    as the single-defect flags resolve one: their dark states, cross-
    sections and capture coefficients, sharing one dark Fermi level.
    Paths in the file are relative to it. The file is read by
    ``defects_file``, the loader ``spec sample`` shares."""
    from . import defects_file, srh, tas

    stray = [flag for flag, attr in _SINGLE_DEFECT_FLAGS if getattr(args, attr, None) not in (None, [])]
    if stray:
        raise CLIError(f"--defects describes every defect, so {', '.join(stray)} do not go with it")
    try:
        file = defects_file.read_defects_file(args.defects, defect_keys=_DEFECT_FILE_KEYS)
    except defects_file.DefectsFileError as exc:
        raise CLIError(str(exc)) from None
    path = file.path

    species, cross_sections, light, records = [], {}, {}, {}
    any_capture = any_light = False
    fermi_levels = set()
    for name, settings in file.defects.items():
        try:
            cross = file.charges(settings.get("cross_sections"), "cross_sections", name,
                                 convert=lambda v: _read_spectrum_json(file.resolve_path(v)))
            if not cross:
                raise CLIError(f"{path}: {name} needs cross_sections")
            electron_capture = file.charges(settings.get("electron_capture"), "electron_capture", name)
            hole_capture = file.charges(settings.get("hole_capture"), "hole_capture", name)
            light_populations = file.charges(settings.get("light_populations"), "light_populations", name)
            capture = bool(electron_capture or hole_capture)
            if kinetics and light_populations:
                raise CLIError(f"{path}: {name}: light_populations are for 'tas defect'; the kinetics compute them")
            if capture and light_populations:
                raise CLIError(f"{path}: {name} has both capture coefficients and light_populations")
            any_capture |= capture
            any_light |= not capture
            links = set(electron_capture) | {q + 1 for q in hole_capture}
            keep = (links | {q - 1 for q in links} if capture else set(cross)) if file.thermo is not None else None
            state = file.dark_state(name, temperature=args.temperature, keep=keep,
                                    links=links if capture else None, host_band_gap_eV=host.band_gap_eV)
        except defects_file.DefectsFileError as exc:
            raise CLIError(str(exc)) from None
        dark, concentration = state.dark, state.concentration_cm3
        if state.source == "doped":
            fermi_levels.add(round(state.fermi_level_eV, 12))
            records[name] = state.record
        if kinetics and not capture:
            raise CLIError(f"{path}: {name} needs electron_capture and hole_capture: the kinetics follow "
                           "its populations from them")
        species.append(srh.DefectSpecies(name, concentration, dark, electron_capture or None, hole_capture or None))
        cross_sections[name] = cross
        light[name] = light_populations
    if any_capture and any_light:
        raise CLIError(f"{path}: either every defect has capture coefficients (their shared SRH steady "
                       "state) or none does (light_populations), not a mixture: the defects share the carriers")
    dark_fermi_level = file.dark_fermi_level
    if file.thermo is not None:
        if len(fermi_levels) > 1:  # pragma: no cover - one thermodynamics gives one Fermi level
            raise CLIError(f"{path}: doped gave the defects different Fermi levels: {sorted(fermi_levels)}")
        dark_fermi_level = fermi_levels.pop()
    background = None if dark_fermi_level is None else tas.dark_carrier_densities(host, args.temperature,
                                                                                  dark_fermi_level)
    _vprint(args, "(defects: " + "; ".join(
        f"{sp.name} at {sp.concentration_cm3:.3g} cm^-3, dark "
        + (f"q = {srh._charge_label(sp.dark)}" if isinstance(sp.dark, int) else ", ".join(
            f"q = {srh._charge_label(q)}: {f:.3g}" for q, f in sorted(sp.dark.items())))
        for sp in species) + ")")
    return SimpleNamespace(species=species, cross_sections=cross_sections, light=light, capture=any_capture,
                           dark_fermi_level=dark_fermi_level, background=background,
                           metadata={"doped_dark_states": records} if records else None)


def _tas_defect_inputs(args: argparse.Namespace, *, defect: bool = True) -> SimpleNamespace:
    """What `tas defect` and `tas kinetics` share: the host, the defect's
    cross-sections and capture coefficients, and its dark state, resolved
    from --dark-charge, --dark-fermi-level (+ --transition-level) or
    --doped-thermodynamics. With ``defect`` False (a bulk-only `tas
    kinetics`) only --dark-fermi-level, for the host's background, is
    meaningful."""
    from . import srh, tas

    if defect and not args.cross_section:
        raise CLIError("Give the defect's --cross-section for each charge state, or --defects FILE for several")
    if args.doped_thermodynamics is None:
        stray = [flag for flag, value in (("--defect", args.defect), ("--chempot-limit", args.chempot_limit),
                                          ("--annealing-temperature", args.annealing_temperature),
                                          ("--bulk-dos", args.bulk_dos)) if value is not None]
        if stray:
            raise CLIError(f"{', '.join(stray)} only go with --doped-thermodynamics")
        if defect and args.dark_charge is None and args.dark_fermi_level is None:
            raise CLIError(
                "Give the defect's dark state: --dark-charge, --dark-fermi-level (with "
                "--transition-level), or --doped-thermodynamics"
            )
        if defect and args.defect_concentration is None:
            raise CLIError("--defect-concentration is needed, unless --doped-thermodynamics gives it")
    else:
        if not defect:
            raise CLIError("--doped-thermodynamics describes a defect: give its --cross-section too")
        if args.dark_charge is not None:
            raise CLIError("--doped-thermodynamics gives the dark state, so --dark-charge does not go with it")
        if args.transition_level:
            raise CLIError("--doped-thermodynamics gives the transition levels, so --transition-level does not go with it")
        if args.defect is None:
            raise CLIError("--doped-thermodynamics needs --defect: the defect's name in it, without a charge (v_Cd)")
    if not defect:
        stray = [flag for flag, value in (("--dark-charge", args.dark_charge),
                                          ("--defect-concentration", args.defect_concentration),
                                          ("--transition-level", args.transition_level or None))
                 if value is not None]
        if stray:
            raise CLIError(f"{', '.join(stray)} describe a defect: give its --cross-section too")

    host = tas.parse_tas_calculation(
        args.host, vasprun_name=args.vasprun, waveder_name=args.waveder,
        check_against_vasp=not args.no_vasp_check, allow_spin_polarised=args.allow_spin_polarised,
    )
    cross_sections = {q: _read_spectrum_json(path)
                      for q, path in _charge_map(args.cross_section, "--cross-section", str).items()}
    electron_capture = _charge_map(args.electron_capture, "--electron-capture", float)
    hole_capture = _charge_map(args.hole_capture, "--hole-capture", float)
    levels = _charge_map(args.transition_level, "--transition-level", float)
    capture = bool(electron_capture or hole_capture)
    links = set(electron_capture) | {q + 1 for q in hole_capture}
    dark, dark_fermi_level, defect_concentration = args.dark_charge, args.dark_fermi_level, args.defect_concentration
    metadata = None
    if not defect:
        pass  # the host alone: --dark-fermi-level, if any, only sets its background
    elif args.doped_thermodynamics is not None:
        from . import from_doped

        state = from_doped.dark_defect_state(
            args.doped_thermodynamics, args.defect, temperature=args.temperature,
            fermi_level=args.dark_fermi_level, annealing_temperature=args.annealing_temperature,
            limit=args.chempot_limit, bulk_dos=args.bulk_dos,
        )
        tolerance = from_doped.HOST_GAP_TOLERANCE_EV if args.gap_tolerance is None else args.gap_tolerance
        mismatch = state.check_host_gap(host.band_gap_eV, tolerance=tolerance)
        # Only the charge states this calculation follows: the chain the
        # capture coefficients link, or else those with cross-sections.
        state = state.restricted_to(links | {q - 1 for q in links} if capture else set(cross_sections))
        dark, dark_fermi_level = state.populations, state.fermi_level_eV
        if defect_concentration is None:
            defect_concentration = state.defect_concentration_cm3
            if defect_concentration is None:
                raise CLIError(
                    "doped gives the defect no concentration without chemical potentials: use a "
                    "thermodynamics file that has them, or give --defect-concentration"
                )
        metadata = {"doped_dark_state": {**state.summary(), "host_band_gap_eV": host.band_gap_eV,
                                         "band_gap_mismatch_eV": mismatch}}
        _vprint(args, f"(doped: {state.defect} at {defect_concentration:.3g} cm^-3, dark Fermi level "
                      f"{state.fermi_level_eV:.3f} eV above the VBM ({state.metadata['fermi_level_from']}); "
                      + ", ".join(f"q = {srh._charge_label(q)}: {f:.3g}" for q, f in sorted(dark.items())) + ")")
    elif dark_fermi_level is not None:
        if not levels or (capture and set(levels) != links):
            wanted = ", ".join(f"({srh._charge_label(q)}/{srh._charge_label(q - 1)})" for q in sorted(links, reverse=True))
            raise CLIError(
                "--dark-fermi-level spreads the dark defect over its charge states by their "
                "transition levels, so it needs --transition-level "
                + (f"for each link the capture coefficients make, and no others: {wanted}" if capture
                   else "for each link of the chain")
            )
        dark = srh.equilibrium_populations(levels, dark_fermi_level, args.temperature)
        _vprint(args, "(dark state: " + ", ".join(f"q = {srh._charge_label(q)}: {f:.3g}"
                                                  for q, f in sorted(dark.items())) + ")")
    elif levels and not capture:
        raise CLIError(
            "--transition-level needs --electron-capture/--hole-capture (it checks where their "
            "capture-only steady state holds) or --dark-fermi-level (it spreads the dark state)"
        )
    return SimpleNamespace(host=host, cross_sections=cross_sections, electron_capture=electron_capture,
                           hole_capture=hole_capture, levels=levels, capture=capture, dark=dark,
                           dark_fermi_level=dark_fermi_level, defect_concentration=defect_concentration,
                           metadata=metadata)


def _cmd_tas_defect(args: argparse.Namespace) -> int:
    from . import srh, tas

    if args.defects:
        return _tas_defects_from_file(args)
    populations = _charge_map(args.light_population, "--light-population", float)
    if populations and (args.electron_capture or args.hole_capture):
        raise CLIError(
            "Give either --light-population (the populations themselves) or "
            "--electron-capture/--hole-capture (the SRH steady state they come from), not both"
        )
    inputs = _tas_defect_inputs(args)
    host, cross_sections, levels, capture = inputs.host, inputs.cross_sections, inputs.levels, inputs.capture
    electron_capture, hole_capture, metadata = inputs.electron_capture, inputs.hole_capture, inputs.metadata
    dark, dark_fermi_level, defect_concentration = inputs.dark, inputs.dark_fermi_level, inputs.defect_concentration
    if capture:
        if dark_fermi_level is None:
            thermal = tas.thermal_emission_densities(host, args.temperature, levels) if levels else None
            populations = srh.steady_state_trapping(
                defect_concentration, dark, args.carrier_density,
                electron_capture, hole_capture, thermal_densities=thermal,
            )
        else:
            background = tas.dark_carrier_densities(host, args.temperature, dark_fermi_level)
            populations = srh.steady_state_trapping(
                defect_concentration, dark, args.carrier_density,
                electron_capture, hole_capture, background=background,
            )
        lifetime = populations.pair_lifetime_s
        _vprint(args, "(SRH steady state" + (", with thermal emission" if populations.emission else "") + ": "
                + ", ".join(f"q = {srh._charge_label(q)}: {f:.3g}" for q, f in sorted(populations.populations.items()))
                + f"; recombination {populations.recombination_rate_cm3_s:.3g} cm^-3 s^-1"
                + (f", pair lifetime {lifetime:.3g} s)" if lifetime else ")"))
    spectrum = tas.defect_transient_absorption(
        host, cross_sections, defect_concentration, dark, populations,
        args.temperature, args.carrier_density, dark_fermi_level=dark_fermi_level,
        sigma=args.sigma, cshift=args.cshift, energy_range=(args.emin, args.emax),
        quasi_fermi_levels=args.quasi_fermi_levels, band_window_eV=args.band_window, metadata=metadata,
    )
    md = spectrum.metadata
    if dark_fermi_level is not None:
        _vprint(args, _background_summary(md))
    _vprint(args, f"(captured per cm^3: {md['electrons_captured_cm-3']:.3g} electrons, "
                  f"{md['holes_captured_cm-3']:.3g} holes; free: n = {md['free_electron_density_cm-3']:.3g}, "
                  f"p = {md['free_hole_density_cm-3']:.3g})")
    _vprint(args, _quasi_fermi_summary(md))
    output = args.output or str(Path(args.host) / "tas_defect_spectrum.json")
    _write_spectrum_json(spectrum, output)
    print(f"Wrote {output}")
    return 0


def _tas_defects_from_file(args: argparse.Namespace) -> int:
    """`tas defect --defects FILE`: several species sharing the carriers."""
    from . import srh, tas

    host = tas.parse_tas_calculation(args.host, vasprun_name=args.vasprun, waveder_name=args.waveder,
                                     check_against_vasp=not args.no_vasp_check,
                                     allow_spin_polarised=args.allow_spin_polarised)
    inputs = _defects_file(args, host, kinetics=False)
    light = inputs.light
    if inputs.capture:
        light = srh.shared_steady_state_trapping(inputs.species, args.carrier_density, background=inputs.background)
        _vprint(args, "(SRH steady state, shared: " + "; ".join(
            f"{name}: " + ", ".join(f"q = {srh._charge_label(q)}: {f:.3g}" for q, f in sorted(state.populations.items()))
            for name, state in light.species.items())
            + f"; recombination {light.recombination_rate_cm3_s:.3g} cm^-3 s^-1)")
    spectrum = tas.defects_transient_absorption(
        host, inputs.species, inputs.cross_sections, light, args.temperature, args.carrier_density,
        dark_fermi_level=inputs.dark_fermi_level, sigma=args.sigma, cshift=args.cshift,
        energy_range=(args.emin, args.emax), quasi_fermi_levels=args.quasi_fermi_levels,
        band_window_eV=args.band_window, metadata=inputs.metadata,
    )
    md = spectrum.metadata
    _vprint(args, f"(captured per cm^3: {md['electrons_captured_cm-3']:.3g} electrons, "
                  f"{md['holes_captured_cm-3']:.3g} holes; free: n = {md['free_electron_density_cm-3']:.3g}, "
                  f"p = {md['free_hole_density_cm-3']:.3g})")
    output = args.output or str(Path(args.host) / "tas_defect_spectrum.json")
    _write_spectrum_json(spectrum, output)
    print(f"Wrote {output}")
    return 0


def _cmd_tas_kinetics(args: argparse.Namespace) -> int:
    from . import kinetics, tas

    start, stop = args.delays
    if not 0 < start < stop:
        raise CLIError(f"--delays MIN MAX needs 0 < MIN < MAX (s), got {start:g} {stop:g}")
    if args.defects:
        host = tas.parse_tas_calculation(args.host, vasprun_name=args.vasprun, waveder_name=args.waveder,
                                         check_against_vasp=not args.no_vasp_check,
                                         allow_spin_polarised=args.allow_spin_polarised)
        inputs = _defects_file(args, host, kinetics=True)
        trajectory = kinetics.pump_probe_kinetics(
            args.carrier_density, np.geomspace(start, stop, args.n_delays), species=inputs.species,
            background=inputs.background, radiative=args.radiative, auger_electron=args.auger_electron,
            auger_hole=args.auger_hole)
        return _write_tas_map(args, host, trajectory, inputs.cross_sections, inputs.dark_fermi_level,
                              inputs.metadata)
    defect = bool(args.cross_section)
    if defect and not (args.electron_capture and args.hole_capture):
        raise CLIError("The defect's populations across delays come from its capture coefficients: "
                       "give --electron-capture and --hole-capture")
    if not defect and (args.electron_capture or args.hole_capture):
        raise CLIError("Capture coefficients describe a defect: give its --cross-section too")
    if not defect and not (args.radiative or args.auger_electron or args.auger_hole):
        raise CLIError("Nothing recombines: give a defect (--cross-section and its capture "
                       "coefficients), or --radiative/--auger-electron/--auger-hole")
    delays = np.geomspace(start, stop, args.n_delays)

    inputs = _tas_defect_inputs(args, defect=defect)
    host = inputs.host
    background = (None if inputs.dark_fermi_level is None
                  else tas.dark_carrier_densities(host, args.temperature, inputs.dark_fermi_level))
    band = dict(radiative=args.radiative, auger_electron=args.auger_electron, auger_hole=args.auger_hole)
    if defect:
        trajectory = kinetics.pump_probe_kinetics(
            args.carrier_density, delays, defect_concentration=inputs.defect_concentration, dark=inputs.dark,
            electron_capture=inputs.electron_capture, hole_capture=inputs.hole_capture,
            background=background, **band)
    else:
        trajectory = kinetics.pump_probe_kinetics(args.carrier_density, delays, background=background, **band)
    return _write_tas_map(args, host, trajectory, inputs.cross_sections or None, inputs.dark_fermi_level,
                          inputs.metadata)


def _write_tas_map(args: argparse.Namespace, host, trajectory, cross_sections, dark_fermi_level, metadata) -> int:
    from . import tas

    delays = trajectory.delays_s
    _vprint(args, f"(pairs left: {trajectory.pairs_cm3[0]:.3g} cm^-3 at {delays[0]:.3g} s, "
                  f"{trajectory.pairs_cm3[-1]:.3g} at {delays[-1]:.3g} s; charge conserved to "
                  f"{trajectory.metadata['charge_residual']:.1e})")
    tas_map = tas.transient_absorption_kinetics(
        host, trajectory, args.temperature, cross_sections,
        dark_fermi_level=dark_fermi_level, sigma=args.sigma, cshift=args.cshift,
        energy_range=(args.emin, args.emax), quasi_fermi_levels=args.quasi_fermi_levels,
        band_window_eV=args.band_window,
    )
    if metadata:
        tas_map.metadata.update(metadata)
    output = args.output or str(Path(args.host) / "tas_kinetics_map.json")
    Path(output).write_text(json.dumps(tas_map.to_dict(), default=_json_default))
    print(f"Wrote {output}")
    return 0


def _cmd_tas_plot(args: argparse.Namespace) -> int:
    from . import plotting

    data = json.loads(Path(args.input).read_text())
    if data.get("quantity") == "transient_absorption_map":
        from .tas import TASMap

        tas_map = TASMap.from_dict(data)
        xlim = tuple(args.xlim) if args.xlim is not None else None
        if args.trace_energy:
            plotting.plot_tas_kinetics(tas_map, args.trace_energy, normalise=args.normalise,
                                       filename=args.output)
        else:
            plotting.plot_tas_map(tas_map, xaxis=args.xaxis, xlim=xlim, filename=args.output)
        print(f"Wrote {args.output}")
        return 0
    if args.trace_energy:
        raise CLIError("--trace-energy is for a TAS map ('tas kinetics'), not a single spectrum")
    spectrum = _read_spectrum_json(args.input)
    plotting.plot_tas(
        spectrum, components=args.components, band_pairs=args.band_pairs,
        xaxis=args.xaxis, xlim=tuple(args.xlim) if args.xlim is not None else None,
        label=args.label, filename=args.output,
    )
    print(f"Wrote {args.output}")
    return 0


def _add_tas_defect_args(parser: argparse.ArgumentParser, *, kinetics: bool) -> None:
    """The flags `tas defect` and `tas kinetics` share: the host, the
    defect, its dark state, and the host term's numerics."""
    parser.add_argument("--host", required=True, help="The bulk host's TAS calculation (as 'parse --dir')")
    parser.add_argument("--vasprun", default=None, help="vasprun file name in --host (default: vasprun.xml, else vasprun.xml.gz)")
    parser.add_argument("--waveder", default="WAVEDER", help="WAVEDER file name in --host (default: WAVEDER)")
    parser.add_argument(
        "--cross-section", action="append", nargs=2, metavar=("CHARGE", "JSON"),
        help="A charge state's per-defect cross-section, from 'spec optical das'; repeatable, "
             "e.g. --cross-section 0 q0.json --cross-section -1 qm1.json"
             + (". Leave out, with the capture coefficients, for the host alone" if kinetics else ""),
    )
    parser.add_argument(
        "--defects", default=None, metavar="FILE",
        help="Instead of the single-defect flags: several defect species sharing the carriers, from a "
             "YAML or JSON file (docs/techniques.md shows one). Each has its concentration, dark state, "
             "cross-sections and capture coefficients"
             + ("" if kinetics else " or light_populations"),
    )
    parser.add_argument("--defect-concentration", type=float, default=None, metavar="CM-3",
                        help="The defect's concentration, all charge states together. With "
                             "--doped-thermodynamics, default: doped's")
    dark = parser.add_mutually_exclusive_group()
    dark.add_argument("--dark-charge", type=int, help="The defect's charge state with the pump off")
    dark.add_argument(
        "--dark-fermi-level", type=float, metavar="EV",
        help="Instead of --dark-charge: the Fermi level with the pump off, eV above the host's "
             "VBM on its own energy scale (doped's equilibrium Fermi level, say, placed on it). "
             "The dark defect is spread over its charge states in equilibrium, by "
             "--transition-level; the host holds background carriers; and the SRH steady "
             "state includes thermal emission (srh.py, part 3). With --doped-thermodynamics, "
             "it replaces the Fermi level doped would solve for",
    )
    parser.add_argument(
        "--doped-thermodynamics", default=None, metavar="JSON",
        help="Instead: a doped DefectThermodynamics JSON, which gives the dark Fermi level (solved "
             "by doped unless --dark-fermi-level is given), the defect's charge-state fractions "
             "with degeneracy factors, and its concentration. Needs --defect. The TAS host must be "
             "on doped's functional's energy scale (--gap-tolerance)",
    )
    parser.add_argument("--defect", default=None, metavar="NAME",
                        help="With --doped-thermodynamics: the defect's name there, without a charge (v_Cd)")
    parser.add_argument("--chempot-limit", default=None, metavar="LIMIT",
                        help="With --doped-thermodynamics: the chemical potential limit, e.g. CdTe-Te")
    parser.add_argument(
        "--annealing-temperature", type=float, default=None, metavar="K",
        help="With --doped-thermodynamics: solve for the quenched Fermi level, with the defect "
             "concentrations frozen in at this temperature and re-equilibrated at --temperature. "
             "Default: the equilibrium one at --temperature",
    )
    parser.add_argument("--bulk-dos", default=None, metavar="VASPRUN",
                        help="With --doped-thermodynamics: the bulk DOS doped solves the Fermi level "
                             "with, if the file carries none")
    parser.add_argument(
        "--gap-tolerance", type=float, default=None, metavar="EV",
        help="With --doped-thermodynamics: how far the host's band gap may differ from doped's "
             "(default 0.05 eV). For a k-point mesh that misses an indirect edge, not for two functionals",
    )
    if not kinetics:
        parser.add_argument(
            "--light-population", action="append", nargs=2, metavar=("CHARGE", "FRACTION"),
            help="Fraction of the defects in CHARGE with the pump on; repeatable. The dark state "
                 "keeps the rest: --light-population -1 0.3 means 30%% have captured an electron. "
                 "With --dark-fermi-level there is no one dark state, so name them all",
        )
    parser.add_argument(
        "--electron-capture", action="append", nargs=2, metavar=("CHARGE", "CM3_S"),
        help=("Electron capture coefficient of CHARGE (to CHARGE-1), cm^3/s, e.g. from nonrad; "
              "repeatable. With --hole-capture, "
              + ("they drive the defect's populations across delays" if kinetics else
                 "instead of --light-population: the populations are the SRH steady state (srh.py)")),
    )
    parser.add_argument(
        "--hole-capture", action="append", nargs=2, metavar=("CHARGE", "CM3_S"),
        help="Hole capture coefficient of CHARGE (to CHARGE+1), cm^3/s; repeatable",
    )
    parser.add_argument(
        "--transition-level", action="append", nargs=2, metavar=("CHARGE", "EV"),
        help="The (CHARGE/CHARGE-1) level, eV above the host's VBM on its own energy scale; "
             "repeatable. With --dark-fermi-level, one per link: they spread the dark state, "
             "and so set the emission rates. Without it they only check where the capture-only "
             "SRH steady state holds",
    )
    parser.add_argument("--temperature", type=float, default=300.0, help="K (default: 300)")
    parser.add_argument("--sigma", type=float, default=0.1, help="Gaussian width for the host term (eV; default: 0.1)")
    parser.add_argument("--cshift", type=float, default=None, help="Kramers-Kronig complex shift for the host term (eV)")
    parser.add_argument("--emin", type=float, default=0.0, help="Lowest photon energy kept (eV, default: 0)")
    parser.add_argument("--emax", type=float, default=5.0, help="Highest photon energy kept (eV, default: 5)")
    parser.add_argument("--quasi-fermi-levels", choices=("eigenvalues", "dos"), default="eigenvalues")
    parser.add_argument("--band-window", type=float, default=None, help="As 'parse'")
    parser.add_argument("--no-vasp-check", action="store_true", help="As 'parse'")
    parser.add_argument("--allow-spin-polarised", action="store_true", help="As 'parse'")


def _add_tas_parser(techniques: argparse._SubParsersAction) -> None:
    tas_parser = techniques.add_parser(
        "tas", help="Transient absorption of a bulk semiconductor (LOPTICS WAVEDER; PyTASER's method)",
    )
    stages = tas_parser.add_subparsers(dest="stage", required=True)

    setup = stages.add_parser("setup", help="Write the LOPTICS + LVEL VASP inputs")
    _add_common_setup_args(
        setup, structure_help="Relaxed bulk structure (a primitive cell is the usual choice)",
        kpoints_required=True,
    )
    setup.add_argument("--nbands", type=int, default=None, help="Default: a generous estimate (see vasp_electrons.resolve_nbands) -- needs --potcar")
    setup.add_argument("--nedos", type=int, default=3000)
    setup.add_argument("--cshift", type=float, default=0.1)
    setup.set_defaults(func=_cmd_tas_setup)

    parse = stages.add_parser("parse", help="A completed calculation plus pump conditions -> a TAS Spectrum JSON")
    parse.add_argument("--dir", required=True, help="Directory containing vasprun.xml(.gz) and WAVEDER")
    parse.add_argument("--vasprun", default=None, help="vasprun file name in --dir (default: vasprun.xml, else vasprun.xml.gz)")
    parse.add_argument("--waveder", default="WAVEDER", help="WAVEDER file name in --dir (default: WAVEDER)")
    parse.add_argument(
        "--carrier-density", type=float, required=True, metavar="CM-3",
        help="Photoexcited electrons (= holes) per cm^3, e.g. 1e19. No default: it is set by "
             "the pump fluence and the delay, which only you know",
    )
    parse.add_argument("--hole-density", type=float, default=None, metavar="CM-3",
                       help="Holes per cm^3, when they differ from --carrier-density (electrons); default: equal")
    parse.add_argument(
        "--dark-fermi-level", type=float, default=None, metavar="EV",
        help="The Fermi level with the pump off, eV above the VBM on this calculation's energy "
             "scale. The dark state then holds background carriers, and --carrier-density and "
             "--hole-density are the pump's excess over them. Default: none (an undoped host)",
    )
    parse.add_argument("--temperature", type=float, default=300.0, help="K (default: 300)")
    parse.add_argument("--band-gap", type=float, default=None, help="Scissor every conduction band to this gap (eV) before anything is computed")
    parse.add_argument("--sigma", type=float, default=0.1, help="Gaussian width of each transition (eV, VASP's SIGMA convention; default: 0.1)")
    parse.add_argument("--cshift", type=float, default=None, help="Kramers-Kronig complex shift (eV); default: the calculation's CSHIFT")
    parse.add_argument("--emin", type=float, default=0.0, help="Lowest photon energy kept (eV, default: 0)")
    parse.add_argument("--emax", type=float, default=5.0, help="Highest photon energy kept (eV, default: 5)")
    parse.add_argument(
        "--quasi-fermi-levels", choices=("eigenvalues", "dos"), default="eigenvalues",
        help="'eigenvalues' (default): the k-point states hold exactly --carrier-density. "
             "'dos': PyTASER's route, solved on the smeared DOS (warns when that is off)",
    )
    parse.add_argument("--band-window", type=float, default=None, help="Keep only bands within this of E_F (eV), as PyTASER's +/-6 eV does; default: every band")
    parse.add_argument("--no-vasp-check", action="store_true", help="Skip rebuilding VASP's own eps2 from the WAVEDER (tas.parse_tas_calculation's self-check)")
    parse.add_argument(
        "--allow-spin-polarised", action="store_true",
        help="Read an ISPIN = 2 run, which is refused by default: no spin-polarised WAVEDER has been "
             "checked against VASP here. Warns, and records it in the spectrum's metadata",
    )
    parse.add_argument("--output", default=None, help="Default: <dir>/tas_spectrum.json")
    parse.add_argument("--verbose", action="store_true", help="Show the self-check result and the quasi-Fermi levels")
    parse.add_argument(
        "--u-sweep", action="store_true",
        help="--dir is a --u-sweep root: parse every U point and also write "
             "u_sweep_spectra.json, the {label: Spectrum} overlay",
    )
    _add_allow_unconverged(parse)
    parse.set_defaults(func=_cmd_tas_parse)

    defect = stages.add_parser(
        "defect",
        help="TAS of the host with a defect in it: the host's TAS at the free carrier densities, "
             "plus the defect's charge states' cross-sections (tas.py, part 6)",
    )
    _add_tas_defect_args(defect, kinetics=False)
    defect.add_argument("--carrier-density", type=float, required=True, metavar="CM-3",
                        help="Electron-hole pairs per cm^3 the pump made, before any were captured")
    defect.add_argument("--output", default=None, help="Default: <host>/tas_defect_spectrum.json")
    defect.add_argument("--verbose", action="store_true", help="Show the dark state, the SRH steady state, and the captured and free carrier densities")
    _add_allow_unconverged(defect)
    defect.set_defaults(func=_cmd_tas_defect)

    kinetics = stages.add_parser(
        "kinetics",
        help="TAS across pump-probe delays: the carriers and the defect integrated in time after "
             "the pulse, and one spectrum per delay (kinetics.py; tas.py, part 7)",
    )
    _add_tas_defect_args(kinetics, kinetics=True)
    kinetics.add_argument("--carrier-density", type=float, required=True, metavar="CM-3",
                          help="Electron-hole pairs per cm^3 the pulse left at t = 0")
    kinetics.add_argument("--delays", type=float, nargs=2, required=True, metavar=("MIN", "MAX"),
                          help="Delays to report, s, log-spaced, e.g. 1e-12 1e-6")
    kinetics.add_argument("--n-delays", type=int, default=25, help="How many delays (default: 25)")
    kinetics.add_argument("--radiative", type=float, default=0.0, metavar="CM3_S",
                          help="Band-to-band radiative coefficient B (cm^3/s; default: 0)")
    kinetics.add_argument("--auger-electron", type=float, default=0.0, metavar="CM6_S",
                          help="Auger coefficient for eeh (cm^6/s; default: 0)")
    kinetics.add_argument("--auger-hole", type=float, default=0.0, metavar="CM6_S",
                          help="Auger coefficient for hhe (cm^6/s; default: 0)")
    kinetics.add_argument("--output", default=None, help="Default: <host>/tas_kinetics_map.json")
    kinetics.add_argument("--verbose", action="store_true", help="Show the dark state and how many pairs are left")
    _add_allow_unconverged(kinetics)
    kinetics.set_defaults(func=_cmd_tas_kinetics)

    plot = stages.add_parser("plot", help="Plot a TAS Spectrum JSON (the total and its channels), or a TAS map from 'tas kinetics'")
    plot.add_argument("--input", required=True, help="TAS Spectrum JSON (from 'tas parse')")
    plot.add_argument("--output", required=True, help="Figure file to write (e.g. tas.png)")
    plot.add_argument("--xaxis", choices=("energy", "wavelength"), default="energy", help="Photon energy in eV (default) or wavelength in nm")
    plot.add_argument(
        "--components", action=argparse.BooleanOptionalAction, default=None,
        help="Draw the four channels (bleach, stimulated emission, hole/electron absorption) "
             "under the total. Default: yes, unless --band-pairs is given",
    )
    plot.add_argument("--band-pairs", type=int, default=0, metavar="N", help="Draw the N largest band-to-band contributions instead (default: 0)")
    plot.add_argument("--xlim", type=float, nargs=2, metavar=("MIN", "MAX"), default=None, help="Explicit x-axis window, in --xaxis units")
    plot.add_argument("--label", default=None, help="Legend label for the total")
    plot.add_argument(
        "--trace-energy", type=float, action="append", default=None, metavar="EV",
        help="For a TAS map ('tas kinetics'): draw delta alpha against delay at this probe "
             "energy instead of the map; repeatable",
    )
    plot.add_argument("--normalise", action="store_true", help="With --trace-energy: scale each trace to its largest magnitude")
    plot.add_argument("--verbose", action="store_true", help="Show the figure style actually applied")
    _add_figure_style_args(plot)
    plot.set_defaults(func=_cmd_tas_plot)


# ---------------------------------------------------------------------------
# pl (photoluminescence)
# ---------------------------------------------------------------------------


def _pl_static_ground(args: argparse.Namespace) -> int:
    """``--transition dscf --stage ground``: a spin-polarised static of the
    relaxed ground state that keeps its WAVECAR, which the constrained
    runs start from and doped's relaxations rarely keep."""
    from pymatgen.io.vasp.inputs import Poscar

    from ._files import copy_potcar_if_needed
    from .inputs import cc_static_incar

    structure = _setup_structure(args, "pl")
    kpoints = _parse_kpoints(args.kpoints)
    settings = _inherited_incar_settings(args, _incar_overrides_with_shortcuts(args)) or {}
    if int(settings.get("ISPIN", 2)) != 2:
        raise CLIError(
            "A Delta-SCF excitation empties an orbital of one spin channel, so the ground state must run with "
            "ISPIN = 2 (closed shells with MAGMOM = N*0). Drop the ISPIN = 1."
        )
    settings = {"MAGMOM": [0.0] * len(structure), **settings, "ISPIN": 2, "LWAVE": True, "LORBIT": 11}

    def _setup(output_dir: Path) -> dict:
        directory = output_dir / "ground"
        directory.mkdir(parents=True, exist_ok=True)
        Poscar(structure).write_file(directory / "POSCAR")
        cc_static_incar(user_incar_settings=settings).write_file(directory / "INCAR")
        kpoints.write_file(directory / "KPOINTS")
        if args.potcar:
            copy_potcar_if_needed(args.potcar, directory / "POTCAR")
        if args.phonons != "none":
            _pl_phonons(args, structure, settings, kpoints, output_dir)
        return {"output_dir": output_dir}

    status = _run_setup(args, _setup, structure)
    print("Next: run ground/, then 'spec pl setup --transition dscf --stage excited --output-dir "
          f"{args.output_dir} --excitation ...' (band indices are in ground/OUTCAR).")
    return status


def _pl_phonons(args: argparse.Namespace, structure, settings: dict, kpoints, output_dir: Path) -> None:
    from . import pl_workflow

    if args.displace_within is not None and args.defect_frac_coords is None:
        raise CLIError("--displace-within measures its radius from the defect: give --defect-frac-coords "
                       "(--from-json supplies it).")
    phonon_settings = {key: value for key, value in settings.items() if key not in ("LWAVE", "LORBIT")}
    info = pl_workflow.generate_final_state_phonons(
        structure, output_dir / "phonons", incar_settings=phonon_settings, kpoints=kpoints,
        potcar_path=args.potcar, displace_within=args.displace_within, defect_frac_coords=args.defect_frac_coords,
        distance=args.distance,
    )
    print(f"Phonons of the final state: {len(info['displacement_dirs'])} displacement statics under phonons/"
          + (f", the atoms within {args.displace_within:g} A of the defect only" if args.displace_within else "")
          + ("; parse with --bulk-phonons DIR to embed them in a larger cell" if args.phonons == "embedded" else "")
          + ".")


def _pl_excitation(args: argparse.Namespace):
    tokens = args.excitation
    if tokens is None:
        return None
    if len(tokens) == 1:
        return tokens[0]
    if len(tokens) == 3:
        try:
            return tokens[0], int(tokens[1]), int(tokens[2])
        except ValueError:
            pass
    raise CLIError("--excitation takes 'homo-lumo:up' / 'homo-lumo:down', or SPIN FROM_BAND TO_BAND "
                   "(e.g. --excitation down 126 127; bands counted from 1 as in the OUTCAR).")


def _pl_dscf_stage(args: argparse.Namespace) -> int:
    """The stages of ``dscf.py`` that read an earlier stage's output. Under
    ``--dry-run`` they run on a copy of what they read, without WAVECARs,
    so every check is made and nothing is written."""
    import shutil

    from . import dscf

    root = Path(args.output_dir)
    user = _parse_incar_overrides(args.incar)

    def run(target: Path, copy_wavecar: bool) -> dict:
        if args.dscf_stage == "excited":
            ground_dir = Path(args.ground_dir) if args.ground_dir else root / "ground"
            return dscf.generate_dscf_excited(
                ground_dir, target, _pl_excitation(args),
                occupations=args.occupations, algo=args.algo, allow_spin_flip=args.allow_spin_flip,
                nsw=args.nsw, potcar_path=args.potcar, user_incar_settings=user or None,
                copy_wavecar=copy_wavecar, allow_magnetic=args.allow_magnetic,
            )
        if args.dscf_stage == "statics":
            return dscf.generate_dscf_statics(target, user_incar_settings=user or None, copy_wavecar=copy_wavecar)
        return dscf.generate_dscf_check(target, copy_wavecar=copy_wavecar)

    if (args.excitation is None) == (args.occupations is None) and args.dscf_stage == "excited":
        raise CLIError("--stage excited needs the excitation: --excitation ... or --occupations FILE, one of them.")
    try:
        if not args.dry_run:
            info = run(root, True)
            print(f"Wrote {', '.join(str(d) for d in info['stage_dirs'])} (manifest: {info['manifest_path']})")
            return 0
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "root"
            if args.dscf_stage == "excited":
                copy.mkdir()
            else:
                shutil.copytree(root, copy, ignore=shutil.ignore_patterns("WAVECAR*", "CHG*", "vasprun.xml*", "PROCAR*"))
            before = {p for p in copy.rglob("*") if p.is_file()}
            run(copy, False)
            new = Path(tmp) / "new"
            for path in sorted(p for p in copy.rglob("*") if p.is_file() and p not in before):
                (new / path.relative_to(copy)).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(path, new / path.relative_to(copy))
            _print_dry_run_tree(new, args.output_dir)
            print("(WAVECARs are copied by the real run, not listed here.)")
        return 0
    except (ValueError, FileNotFoundError) as exc:
        raise CLIError(str(exc)) from exc


def _pl_setup_charge(args: argparse.Namespace) -> int:
    import copy

    from . import pl_workflow
    from .from_doped import _load_thermodynamics, charge_transition, load_defect_entries

    if not (args.from_json and args.defect_entry and args.excited_entry):
        raise CLIError(
            "--transition charge takes the two charge states from doped: --from-json FILE --defect-entry NAME "
            "(the state after the emission) --excited-entry NAME (the state before it)."
        )
    ground_args, excited_args = copy.copy(args), copy.copy(args)
    ground_args.structure = args.ground_structure
    excited_args.structure, excited_args.defect_entry = args.excited_structure, args.excited_entry
    ground = _setup_structure(ground_args, "pl")
    excited = _setup_structure(excited_args, "pl")
    kpoints = _parse_kpoints(ground_args.kpoints)
    overrides = _incar_overrides_with_shortcuts(args)
    ground_settings = _inherited_incar_settings(
        ground_args, {**overrides, **_parse_incar_overrides(args.ground_incar)}) or {}
    excited_settings = _inherited_incar_settings(
        excited_args, {**overrides, **_parse_incar_overrides(args.excited_incar)}) or {}
    # A neutral entry gets no NELECT from the guards (VASP's default is right for it). Here both
    # counts are written out, so that each static says which charge state it is and the parse can check.
    if args.potcar:
        from .vasp_electrons import neutral_nelect

        for settings, structure, state_args in ((ground_settings, ground, ground_args),
                                                (excited_settings, excited, excited_args)):
            if "NELECT" not in settings:
                settings["NELECT"] = neutral_nelect(structure, args.potcar) - state_args._defect_context.charge_state
    # The sidecar and the messages of _run_setup describe the final state.
    for name in ("_defect_context", "_doped_incar_record", "_kpoints_record", "_electron_count", "_potcar_record"):
        if hasattr(ground_args, name):
            setattr(args, name, getattr(ground_args, name))
    args.defect_frac_coords = ground_args.defect_frac_coords

    # A hybrid source: doped drops its hybrid tags from the inherited INCAR, so the statics would be
    # semilocal while the two relaxed energies taken from doped are hybrid. E_FC would then subtract
    # energies of two functionals. Refused unless every point runs at one level.
    hybrid = {ctx.label: ctx.hybrid_tags for ctx in (ground_args._defect_context, excited_args._defect_context)
              if ctx.is_hybrid_source}
    hybrid_record = None
    if hybrid:
        typed = {key for key, value in overrides.items() if key in ("LHFCALC", "HFSCREEN", "AEXX")}
        listed = "; ".join(f"{label}: {', '.join(tags)}" for label, tags in hybrid.items())
        if "LHFCALC" in typed and args.all_four:
            hybrid_record = f"hybrid source ({listed}); all four points run with the hybrid tags given by --incar"
        elif "LHFCALC" in typed:
            raise CLIError(
                f"The entries were computed with a hybrid functional ({listed}) and the hybrid tags were given, but "
                "the two relaxed points would still be doped's own energies, from runs this setup cannot check "
                "against the new statics. Add --all-four, so that all four points run with the same INCAR."
            )
        elif args.allow_mixed_theory and args.all_four:
            hybrid_record = (f"hybrid source ({listed}); all four points run SEMILOCAL on the hybrid geometries "
                             "(--allow-mixed-theory): a consistent energy surface, not the source's")
        else:
            raise CLIError(
                f"The entries were computed with a hybrid functional ({listed}). doped does not carry hybrid tags "
                "into an INCAR, so the cross statics would be semilocal while the two relaxed energies taken from "
                "doped are hybrid: the Franck-Condon shifts would subtract energies of two functionals. Either give "
                "the hybrid tags (--incar LHFCALC=True --incar HFSCREEN=0.2 ..., as the source ran) with --all-four, "
                "or --all-four --allow-mixed-theory to run all four points semilocally on these geometries."
            )
    zpl = None
    if hasattr(_load_thermodynamics(args.from_json), "all_entries"):
        try:
            zpl = charge_transition(args.from_json, args.defect_entry, args.excited_entry)
        except ValueError as exc:
            raise CLIError(str(exc)) from exc
    relaxed = None
    if not args.all_four:
        entries = load_defect_entries(args.from_json)
        try:
            relaxed = {"Ag": float(entries[args.defect_entry].sc_entry.energy),
                       "Ae_star": float(entries[args.excited_entry].sc_entry.energy)}
        except (AttributeError, TypeError):
            raise CLIError(
                "These entries carry no supercell energy (they were not parsed from calculations), so the two "
                "relaxed points must be run: add --all-four."
            ) from None

    def _setup(output_dir: Path) -> dict:
        try:
            info = pl_workflow.generate_charge_transition(
                ground, excited, output_dir, ground_incar_settings=ground_settings,
                excited_incar_settings=excited_settings, kpoints=kpoints, potcar_path=args.potcar, zpl=zpl,
                relaxed_energies=relaxed, all_four=args.all_four,
                labels={"ground": args.defect_entry, "excited": args.excited_entry},
                defect_frac_coords=args.defect_frac_coords, level_of_theory=hybrid_record,
            )
        except ValueError as exc:
            raise CLIError(str(exc)) from exc
        if args.phonons != "none":
            _pl_phonons(args, ground, ground_settings or {}, kpoints, output_dir)
        return info

    status = _run_setup(args, _setup, ground)
    if zpl is None:
        print("No zero-phonon line: --from-json is not a DefectThermodynamics. Give it at parse time (--e-zpl).")
    else:
        print(f"Zero-phonon line {zpl['E_ZPL_eV']:.3f} eV: {zpl['level']} {zpl['level_above_vbm_eV']:.3f} eV above "
              f"the VBM, carrier at the {zpl['band_edge']} (gap {zpl['band_gap_eV']:.3f} eV; from doped).")
        for name, others in zpl["competing_configurations"].items():
            for other in others:
                print(f"  note: {other['name']} is another configuration of {name}'s charge state, "
                      f"{other['formation_energy_minus_named_eV']:+.3f} eV from it. {name} is the one used.")
        for name, lowest in zpl["is_lowest"].items():
            if not lowest:
                print(f"  note: {name} is not the lowest configuration of its charge state.")
    if not args.all_four:
        print("Ag and Ae_star take the relaxations' own energies from doped. They are only comparable with the "
              "new statics if those run with the same code, settings and POTCARs; --all-four runs them instead.")
    return status


def _cmd_pl_setup(args: argparse.Namespace) -> int:
    if args.transition == "charge":
        return _pl_setup_charge(args)
    if args.transition == "dscf":
        if args.dscf_stage is None:
            raise CLIError("--transition dscf is set up in stages: --stage ground, excited, statics or check.")
        return _pl_static_ground(args) if args.dscf_stage == "ground" else _pl_dscf_stage(args)

    from . import photoluminescence as pl

    if not (args.ground_structure and args.excited_structure):
        raise CLIError(
            "The sampled path (--transition path, the default) needs --ground-structure and "
            "--excited-structure. For four points instead of a path: --transition dscf or charge."
        )
    ground = _read_structure(args.ground_structure)
    excited = _read_structure(args.excited_structure)
    kpoints = _parse_kpoints(args.kpoints)
    shared_overrides = _incar_overrides_with_shortcuts(args)
    ground_incar_settings = {**shared_overrides, **_parse_incar_overrides(args.ground_incar)}
    excited_incar_settings = {**shared_overrides, **_parse_incar_overrides(args.excited_incar)}

    def _setup(output_dir: Path) -> dict:
        return pl.generate_cc_calculation(
            ground, excited, output_dir, n_points=args.n_points, q_range=tuple(args.q_range),
            ground_incar_settings=ground_incar_settings or None, excited_incar_settings=excited_incar_settings or None,
            kpoints=kpoints, potcar_path=args.potcar,
        )

    return _run_setup(args, _setup, ground)


def _pl_summary(parsed: dict, factors: dict | None, loaded: dict | None, comparison: dict | None) -> dict:
    """What ``pl_summary.json`` holds: the four-point table, the per-atom
    relaxation, the checks, and the multi-phonon diagnostics."""
    model, four = parsed["model"], parsed["four_points"]
    summary = {
        "four_point_model": {key: value for key, value in model.items() if np.ndim(value) == 0},
        "per_atom": {
            "species": [site.specie.symbol for site in four.ground_structure],
            "delta_R_angstrom": model["delta_R_per_atom"],
            **{key: model[key] for key in ("forces_Ae_per_atom", "forces_Ag_star_per_atom", "distance_from_defect")
               if key in model},
        },
        "checks": parsed["checks"],
        "metadata": parsed["metadata"],
    }
    if comparison is not None:
        summary["four_point_against_sampled_path"] = comparison
    if factors is not None:
        summary["multi_phonon"] = {key: value for key, value in factors.items()
                                   if key not in ("energies_eV", "S", "delta_Q", "localisation_ratio")}
        summary["phonons"] = loaded["record"]
    return summary


def _pl_print_model(model: dict) -> None:
    print(f"E_ZPL {model['E_ZPL_eV']:.4f} eV   E_abs {model['E_abs_eV']:.4f}   E_em {model['E_em_eV']:.4f}   "
          f"E_FC,g {model['E_FC_g_eV']:.4f}   E_FC,e {model['E_FC_e_eV']:.4f}")
    print(f"dQ {model['delta_Q_amu_sqrt_angstrom']:.4f} amu^1/2 A   dR {model['delta_R_angstrom']:.4f} A   "
          f"hbar Omega_g {1000 * model['hbar_Omega_g_eV']:.2f} meV   hbar Omega_e {1000 * model['hbar_Omega_e_eV']:.2f} meV   "
          f"S_em {model['S_em']:.3f}   S_abs {model['S_abs']:.3f}")
    print(f"(zero-phonon line: {model['zpl_source']})")


def _cmd_pl_parse(args: argparse.Namespace) -> int:
    from . import photoluminescence as pl
    from . import pl_workflow

    try:
        kind = pl_workflow.transition_kind(args.dir)
    except FileNotFoundError as exc:
        raise CLIError(str(exc)) from exc
    temperatures = args.temperature
    output = args.output or str(Path(args.dir) / "pl_spectrum.json")

    def write_all(spectra: dict[float, Spectrum]) -> None:
        _write_spectrum_json(spectra[temperatures[0]], output)
        print(f"Wrote {output}")
        if len(spectra) > 1:
            for temperature, spectrum in spectra.items():
                path = Path(output).with_name(f"{Path(output).stem}_{temperature:g}K.json")
                _write_spectrum_json(spectrum, path)
                print(f"Wrote {path}")

    if kind == "path":
        if args.model == "multid":
            raise CLIError(
                f"{args.dir} is a sampled path, which gives the 1D model only. The multi-phonon model needs the "
                "four points: 'spec pl setup --transition dscf' or '--transition charge'."
            )
        cc_result = pl.parse_cc_calculation(args.dir, anharmonicity_threshold=args.anharmonicity_threshold)
        branch = cc_result[args.frequency_branch]
        effective_frequency_eV = branch["effective_frequency_eV"]
        huang_rhys = pl.huang_rhys_factor(cc_result["delta_Q_amu_sqrt_angstrom"], effective_frequency_eV)
        e_zpl = args.e_zpl if args.e_zpl is not None else cc_result["E_ZPL_from_PES_eV"]
        _vprint(
            args,
            f"(delta_Q={cc_result['delta_Q_amu_sqrt_angstrom']:.4g} amu^0.5 Ang, "
            f"hbar*Omega={effective_frequency_eV:.4g} eV from the {args.frequency_branch} branch, "
            f"S={huang_rhys:.4g}, E_ZPL={e_zpl:.4g} eV)",
        )
        for branch_name in ("ground", "excited"):
            if cc_result[branch_name]["anharmonic"]:
                print(f"warning: the {branch_name} branch's harmonic fit looks anharmonic (see parse_cc_calculation's docstring)", file=sys.stderr)
        write_all({temperature: pl.pl_spectrum(
            e_zpl, huang_rhys, effective_frequency_eV, temperature=temperature,
            gaussian_fwhm_eV=args.gaussian_fwhm, n_max=args.n_max, xmin=args.xmin, xmax=args.xmax,
            npoints=args.npoints,
        ) for temperature in temperatures})
        return 0

    try:
        parsed = pl_workflow.parse_four_points(
            args.dir, e_zpl=args.e_zpl,
            zpl_source="--e-zpl on the command line" if args.e_zpl is not None else None,
            defect_frac_coords=args.defect_frac_coords, radius=args.radius,
            allow_state_mismatch=args.allow_state_mismatch, allow_unconverged=args.allow_unconverged,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise CLIError(str(exc)) from exc
    model = parsed["model"]
    _pl_print_model(model)
    statics = pl_workflow.static_directories(args.dir)
    combined = dict(statics)
    if args.model == "multid":
        phonons_dir = Path(args.phonons_dir) if args.phonons_dir else Path(args.dir) / "phonons"
        if phonons_dir.is_dir():  # a missing one is load_modes's to explain
            combined["defect phonons"] = phonons_dir
        if args.bulk_phonons:
            combined["bulk phonons"] = Path(args.bulk_phonons)
    try:
        settings = pl_workflow.check_consistent_settings(
            combined, spin_settings_equivalent=args.spin_settings_equivalent) if combined else None
    except (ValueError, FileNotFoundError) as exc:
        raise CLIError(str(exc)) from exc
    if settings is not None:
        functional = next(iter(settings["runs"].values()))["functional"]
        print(f"Functional: {functional}. The transition energy is a total-energy difference at this level"
              + ("" if "hybrid" in functional.lower() else
                 "; from a semilocal functional the band's position is not a prediction. Its shape is the result")
              + ".")
        for message in settings["spin_differences_declared_equivalent"]:
            print(f"  declared equivalent (--spin-settings-equivalent): {message}")
    if args.defect_frac_coords is None and parsed["metadata"].get("defect_frac_coords") is not None:
        args.defect_frac_coords = parsed["metadata"]["defect_frac_coords"]  # the setup's, from the entry
    comparison = None
    if args.cc_dir:
        comparison = pl.compare_four_point_with_fit(
            model, pl.parse_cc_calculation(args.cc_dir, anharmonicity_threshold=args.anharmonicity_threshold))
        for branch_name, row in comparison.items():
            print(f"{branch_name} branch: hbar Omega {1000 * row['hbar_Omega_four_point_eV']:.2f} meV from four "
                  f"points, {1000 * row['hbar_Omega_fit_eV']:.2f} meV from the sampled path "
                  f"({100 * row['relative_difference']:+.1f}%: anharmonicity along the path)")

    factors = loaded = None
    sizes: list[dict] = []
    if args.model == "1d":
        use = ("S_em", "hbar_Omega_g_eV") if args.process == "emission" else ("S_abs", "hbar_Omega_e_eV")
        if args.process == "absorption":
            raise CLIError("The 1D model here is the emission band (pl_spectrum). For absorption use --model multid.")
        spectra = {temperature: pl.pl_spectrum(
            model["E_ZPL_eV"], model[use[0]], model[use[1]], temperature=temperature,
            gaussian_fwhm_eV=args.gaussian_fwhm, n_max=args.n_max, xmin=args.xmin, xmax=args.xmax,
            npoints=args.npoints,
            metadata={"model": "1D, four points", "transition": model["transition"], "zpl_source": model["zpl_source"],
                      **{key: parsed["metadata"][key] for key in ("energies_eV", "sources") if key in parsed["metadata"]}},
        ) for temperature in temperatures}
    else:
        from . import lineshape

        if args.zpl_width is None and args.inhomogeneous_width is None:
            raise CLIError(
                "The multi-phonon lineshape needs a width for the zero-phonon line, and none is assumed: "
                "--zpl-width EV (Lorentzian, every line) or --inhomogeneous-width EV (Gaussian, whole band). "
                "--broadening EV smooths the phonon sideband only."
            )
        n_defect = len(parsed["four_points"].ground_structure)
        targets: list = [None]
        if args.embed_into is not None:
            targets = [pl_workflow.embed_multiples(n_defect, into=args.embed_into)]
        elif args.embed_atoms is not None:
            targets = sorted({pl_workflow.embed_multiples(n_defect, atoms=n) for n in args.embed_atoms},
                             key=lambda m: m[0] * m[1] * m[2])
        radii = None if args.radii is None else (args.radii[0], args.radii[1] if len(args.radii) > 1 else None)
        try:
            for multiples in targets:  # ascending: the largest target gives the spectrum
                loaded = pl_workflow.load_modes(
                    args.phonons_dir or Path(args.dir) / "phonons", bulk_phonons=args.bulk_phonons,
                    multiples=multiples, radii=radii, defect_frac_coords=args.defect_frac_coords,
                    max_atoms=args.max_atoms, allow_unconverged=args.allow_unconverged,
                )
                factors = pl_workflow.huang_rhys(
                    parsed, loaded, process=args.process, route=args.route,
                    defect_frac_coords=args.defect_frac_coords,
                    equal_mode_approximation=args.equal_mode_approximation, allow_soft_modes=args.allow_soft_modes,
                )
                sizes.append({"target": list(multiples) if multiples else [1, 1, 1],
                              "atoms": loaded["record"]["phonon_atoms"], "S_total": factors["S_total"],
                              "route": factors["route"], "embedded": loaded["record"]["embedded"]})
            spectra = {temperature: lineshape.multiphonon_spectrum(
                model["E_ZPL_eV"], factors, zpl_width_eV=args.zpl_width or 0.0,
                broadening_fwhm_eV=args.broadening, inhomogeneous_fwhm_eV=args.inhomogeneous_width or 0.0,
                temperature=temperature, process=args.process,
                equal_mode_approximation=args.equal_mode_approximation,
                metadata={"transition": model["transition"], "zpl_source": model["zpl_source"],
                          "phonons": loaded["record"]},
            ) for temperature in temperatures}
        except (ValueError, FileNotFoundError, ImportError) as exc:
            raise CLIError(str(exc)) from exc
        identity = factors["harmonic_identity"]
        print(f"S = {factors['S_total']:.3f} from {len(factors['S'])} modes of {loaded['record']['phonon_atoms']} "
              f"atoms ({factors['route']} route); sum S hbar omega = {identity['sum_S_hbar_omega_eV']:.4f} eV"
              + (f", E_FC = {identity['E_FC_eV']:.4f} eV ({identity['difference_eV']:+.4f})" if "E_FC_eV" in identity else ""))
        if "routes" in factors:
            print(f"  displacement route S = {factors['routes']['S_total_displacements']:.3f}, force route "
                  f"S = {factors['routes']['S_total_forces']:.3f}")
        if len(sizes) > 1:
            print("S against the size of the phonon cell:")
            for row in sizes:
                print(f"  {row['atoms']:6d} atoms ({'x'.join(str(n) for n in row['target'])}): S = {row['S_total']:.3f}")
            last, before = sizes[-1]["S_total"], sizes[-2]["S_total"]
            print(f"  last step {last - before:+.3f} ({100 * (last - before) / last:+.1f}%). The spectrum is the "
                  "largest cell's; judge the convergence from the trend, not from one step.")
        elif not loaded["record"]["embedded"]:
            print(f"  note: S is that of the {loaded['record']['phonon_atoms']}-atom defect cell alone. Couplings to "
                  "long-wavelength and, in a polar host, LO phonons converge slowly with cell size: embed "
                  "(--bulk-phonons DIR --embed-atoms N1 N2 ...) and watch S before trusting the sideband.")
        spectral_path = Path(output).with_name("pl_huang_rhys.json")
        _write_spectrum_json(lineshape.spectral_function(factors), spectral_path)
        print(f"Wrote {spectral_path}")

    write_all(spectra)
    summary_path = Path(output).with_name("pl_summary.json")
    summary = _pl_summary(parsed, factors, loaded, comparison)
    if settings is not None:
        summary["settings_of_the_runs_combined"] = settings
    if sizes:
        summary["S_against_cell_size"] = sizes
    summary_path.write_text(json.dumps(summary, indent=2, default=_json_default))
    print(f"Wrote {summary_path}")
    return 0


def _cmd_pl_plot(args: argparse.Namespace) -> int:
    from . import plotting

    if args.what == "spectrum":
        if not args.input:
            raise CLIError("--what spectrum (the default) plots one Spectrum JSON: give --input.")
        return _cmd_plot_generic(args)
    if not args.dir:
        raise CLIError(f"--what {args.what} reads the files 'spec pl parse' wrote: give --dir.")
    root = Path(args.dir)
    kwargs = {"xlim": tuple(args.xlim)} if args.xlim is not None else {}
    if args.what == "diagram":
        from . import photoluminescence as pl
        from . import pl_workflow

        if pl_workflow.transition_kind(root) == "path":
            plotting.plot_configuration_coordinate_diagram(pl.parse_cc_calculation(root), filename=args.output)
        else:
            summary = _pl_read_summary(root)
            plotting.plot_configuration_coordinate_diagram(
                plotting.four_point_diagram(summary["four_point_model"]), filename=args.output)
    elif args.what == "lineshapes":
        paths = sorted(root.glob("pl_spectrum_*K.json"), key=lambda p: float(p.stem.rsplit("_", 1)[1][:-1]))
        paths = paths or [root / "pl_spectrum.json"]
        if not paths[0].exists():
            raise CLIError(f"No pl_spectrum*.json in {root}: run 'spec pl parse' first.")
        spectra = {}
        for path in paths:
            spectrum = _read_spectrum_json(path)
            spectra[f"{spectrum.metadata.get('temperature_K', 0):g} K"] = spectrum
        plotting.plot_pl_lineshapes(spectra, filename=args.output, **kwargs)
    elif args.what == "spectral-function":
        path = root / "pl_huang_rhys.json"
        if not path.exists():
            raise CLIError(f"No {path}: it is written by 'spec pl parse --model multid'.")
        plotting.plot_huang_rhys_spectral_function(_read_spectrum_json(path), fwhm_meV=args.fwhm,
                                                   filename=args.output, **kwargs)
    else:
        summary = _pl_read_summary(root)
        if "distance_from_defect" not in summary["per_atom"]:
            raise CLIError("The summary has no distances from the defect: parse again with --defect-frac-coords.")
        plotting.plot_relaxation_vs_distance(summary["per_atom"], filename=args.output)
    print(f"Wrote {args.output}")
    return 0


def _pl_read_summary(root: Path) -> dict:
    path = root / "pl_summary.json"
    if not path.exists():
        raise CLIError(f"No {path}: run 'spec pl parse' on a dscf or charge transition first.")
    return json.loads(path.read_text())


def _add_pl_parser(techniques: argparse._SubParsersAction) -> None:
    pl_parser = techniques.add_parser(
        "pl", help="Photoluminescence: 1D configuration-coordinate model, or the multi-phonon lineshape")
    stages = pl_parser.add_subparsers(dest="stage", required=True)

    setup = stages.add_parser("setup", help="Write the inputs of a transition")
    setup.add_argument(
        "--transition", choices=("path", "dscf", "charge"), default="path",
        help="path (default): static points along the line between two structures. dscf: an internal "
             "transition by constrained occupations, in --stage steps. charge: a transition between two "
             "charge states doped has relaxed (--from-json, --defect-entry, --excited-entry)",
    )
    setup.add_argument("--ground-structure", default=None,
                       help="path: the ground geometry. charge: a relaxed CONTCAR to use in place of the "
                            "ground entry's own supercell")
    setup.add_argument("--excited-structure", default=None, help="As --ground-structure, for the excited state")
    setup.add_argument("--structure", default=None, help="dscf --stage ground: the relaxed ground-state structure")
    setup.add_argument("--from-json", default=None, metavar="FILE",
                       help="doped JSON to take structures, charge states and INCAR settings from")
    setup.add_argument("--defect-entry", default=None, metavar="NAME",
                       help="The defect entry: for charge, the state AFTER the emission (the final state)")
    setup.add_argument("--excited-entry", default=None, metavar="NAME",
                       help="charge: the entry of the state BEFORE the emission; its charge differs by one")
    setup.add_argument("--all-four", action="store_true",
                       help="charge: also write statics for the two relaxed points (Ag, Ae_star) instead of "
                            "taking their energies from doped. Needed for the force route in a larger cell "
                            "only if the cross statics are missing; safest when the relaxations ran with "
                            "another code version or ISPIN")
    setup.add_argument("--stage", dest="dscf_stage", choices=("ground", "excited", "statics", "check"), default=None,
                       help="dscf: which stage to write. Each reads the output of the one before")
    setup.add_argument("--ground-dir", default=None,
                       help="dscf --stage excited: the finished ground-state run (default: <output-dir>/ground)")
    setup.add_argument("--excitation", nargs="+", default=None, metavar="SPEC",
                       help="dscf: 'homo-lumo:down', or SPIN FROM_BAND TO_BAND (bands from 1)")
    setup.add_argument("--occupations", default=None, metavar="FILE",
                       help="dscf: a file with FERWE and FERDO lines, instead of --excitation")
    setup.add_argument("--algo", choices=("All", "Damped"), default="All", help="dscf: ALGO of the constrained runs")
    setup.add_argument("--allow-spin-flip", action="store_true", help="dscf: allow occupations that change the moment")
    setup.add_argument("--nsw", type=int, default=200, help="dscf: NSW of the excited-state relaxation")
    setup.add_argument("--phonons", choices=("none", "defect", "embedded"), default="none",
                       help="Also write displacement runs for the phonons of the final state, under phonons/ "
                            "(charge, or dscf --stage ground). embedded: the same runs, to be embedded in a "
                            "larger cell at parse time")
    setup.add_argument("--displace-within", type=float, default=None, metavar="R",
                       help="--phonons: displace only the atoms within R Angstrom of the defect")
    setup.add_argument("--defect-frac-coords", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    setup.add_argument("--distance", type=float, default=0.01, help="--phonons: displacement in Angstrom")
    setup.add_argument("--allow-charged", action="store_true", help=argparse.SUPPRESS)
    setup.add_argument("--allow-magnetic", action="store_true",
                       help="dscf --stage excited: go ahead on a host with d or f moments of 0.5 mu_B or more "
                            "(refused by default: not a validated case); recorded")
    setup.add_argument("--allow-mixed-theory", action="store_true",
                       help="charge, hybrid entries, with --all-four: run all four points semilocally on the "
                            "hybrid geometries; recorded")
    setup.add_argument("--allow-potcar-mismatch", action="store_true",
                       help="With --from-json and --potcar: go ahead although the POTCAR is not the source's")
    setup.add_argument("--output-dir", default=".")
    setup.add_argument("--potcar", default=None)
    setup.set_defaults(_kpoints_fallback="gamma")
    setup.add_argument("--kpoints", default=None,
                       help="'gamma', three integers, or 'monkhorst 4 4 4'. Default: with --from-json the entry's "
                            "source mesh, else gamma")
    setup.add_argument("--encut", type=float, default=None)
    setup.add_argument("--ispin", type=int, choices=(1, 2), default=None)
    setup.add_argument("--force-ispin2", action="store_true", help=_FORCE_ISPIN2_HELP)
    setup.add_argument("--incar", action="append", metavar="KEY=VALUE", help="Applied to both branches")
    setup.add_argument("--ground-incar", action="append", metavar="KEY=VALUE", help="Ground-branch-only override, repeatable")
    setup.add_argument("--excited-incar", action="append", metavar="KEY=VALUE", help="Excited-branch-only override, repeatable")
    setup.add_argument("--n-points", type=int, default=7)
    setup.add_argument("--q-range", type=float, nargs=2, default=(-0.5, 1.5), metavar=("QMIN", "QMAX"))
    setup.add_argument("--dry-run", action="store_true")
    setup.add_argument("--verbose", action="store_true")
    setup.set_defaults(func=_cmd_pl_setup)

    parse = stages.add_parser("parse", help="Parse a completed transition into PL Spectrum JSON")
    parse.add_argument("--dir", required=True, help="The 'spec pl setup' output directory")
    parse.add_argument("--model", choices=("1d", "multid"), default="1d",
                       help="1d: one effective mode. multid: every phonon mode of the final state (needs phonons)")
    parse.add_argument("--process", choices=("emission", "absorption"), default="emission")
    parse.add_argument("--frequency-branch", choices=("ground", "excited"), default="ground", help="Sampled path: which branch's effective frequency to use (see pl_spectrum's docstring)")
    parse.add_argument("--e-zpl", type=float, default=None, help="The zero-phonon-line energy (eV). Sampled path: overrides the fit's. charge: required when the setup had no DefectThermodynamics")
    parse.add_argument("--temperature", type=float, nargs="+", default=[0.0], help="Kelvin, one or several (default: 0)")
    parse.add_argument("--anharmonicity-threshold", type=float, default=None)
    parse.add_argument("--cc-dir", default=None,
                       help="A sampled-path directory of the same two geometries: its fit is reported beside the "
                            "four-point model")
    parse.add_argument("--defect-frac-coords", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                       help="The defect's position: distances for the relaxation plot, and the centre of --radius "
                            "and --radii")
    parse.add_argument("--radius", type=float, default=None,
                       help="dscf: compare the constrained orbitals' character on the atoms within this of the defect")
    parse.add_argument("--allow-state-mismatch", action="store_true",
                       help="dscf: read on past a failed state check (character, PROCAR, static against relaxation); recorded")
    parse.add_argument("--allow-unconverged", action="store_true", help="Read runs whose SCF stopped at NELM; recorded")
    parse.add_argument("--phonons-dir", default=None, help="multid: the final state's phonons (default: <dir>/phonons)")
    parse.add_argument("--bulk-phonons", default=None, metavar="DIR",
                       help="multid: a bulk IR directory, to embed the defect's force constants in a larger cell "
                            "or to complete a --displace-within calculation")
    target = parse.add_mutually_exclusive_group()
    target.add_argument("--embed-into", type=int, nargs=3, default=None, metavar=("N1", "N2", "N3"),
                        help="multid: the target cell, in defect cells")
    target.add_argument("--embed-atoms", type=int, nargs="+", default=None, metavar="N",
                        help="multid: the smallest n x n x n target with at least N atoms. Several values: S is "
                             "reported for each size, and the spectrum is the largest's")
    parse.add_argument("--spin-settings-equivalent", action="store_true",
                       help="The runs combined differ in ISPIN or in whether a moment is set, and were shown to "
                            "give the same forces: go ahead; recorded")
    parse.add_argument("--radii", type=float, nargs="+", default=None, metavar="R",
                       help="multid embedding: R_d [R_b] in Angstrom. Within R_d of the defect the defect cell's "
                            "force constants; pairs farther apart than R_b are zero")
    parse.add_argument("--max-atoms", type=int, default=None, help="multid embedding: allow a target this large")
    route = parse.add_mutually_exclusive_group()
    route.add_argument("--force-route", dest="route", action="store_const", const="force",
                       help="multid: Huang-Rhys factors from the forces (the only route in a larger cell)")
    route.add_argument("--displacement-route", dest="route", action="store_const", const="displacement",
                       help="multid: from the displacements (the transition's own cell only)")
    parse.set_defaults(route=None)
    parse.add_argument("--zpl-width", type=float, default=None, metavar="EV",
                       help="multid: Lorentzian full width of every line. No default")
    parse.add_argument("--broadening", type=float, default=0.0, metavar="EV",
                       help="multid: Gaussian FWHM applied to the Huang-Rhys spectral function (the sideband only)")
    parse.add_argument("--inhomogeneous-width", type=float, default=None, metavar="EV",
                       help="multid: Gaussian FWHM on the whole band, zero-phonon line included")
    parse.add_argument("--equal-mode-approximation", action="store_true",
                       help="multid absorption: use the ground state's phonons for the excited state; recorded")
    parse.add_argument("--allow-soft-modes", action="store_true",
                       help="multid: leave out modes below 5 cm^-1 that are not translations instead of refusing; recorded")
    parse.add_argument("--gaussian-fwhm", type=float, default=0.02, help="1d: instrumental broadening FWHM (eV) applied to every vibronic line (default: 0.02)")
    parse.add_argument("--n-max", type=int, default=None, help="1d: max phonon quanta summed over; default: derived from the Huang-Rhys factor S (see pl_spectrum's docstring)")
    parse.add_argument(
        "--xmin", type=float, default=None,
        help="1d: output energy grid lower bound (eV); default: derived from E_ZPL/effective_frequency_eV/n_max. "
             "If pl_spectrum reports 'Resolved xmin >= xmax', an explicit --xmin/--xmax/--n-max is how to fix it",
    )
    parse.add_argument("--xmax", type=float, default=None, help="1d: output energy grid upper bound (eV), same convention as --xmin")
    parse.add_argument("--npoints", type=int, default=2000, help="1d: number of points on the output energy grid (default: 2000)")
    parse.add_argument("--output", default=None)
    parse.add_argument("--verbose", action="store_true")
    parse.add_argument(
        "--u-sweep", action="store_true",
        help="--dir is a --u-sweep root: parse every U point and also write "
             "u_sweep_spectra.json, the {label: Spectrum} overlay",
    )
    parse.set_defaults(func=_cmd_pl_parse)

    plot = stages.add_parser("plot", help="Plot a PL spectrum, or what 'spec pl parse' wrote in a directory")
    plot.add_argument("--what", choices=("spectrum", "lineshapes", "spectral-function", "relaxation", "diagram"),
                      default="spectrum",
                      help="spectrum: one Spectrum JSON (--input). From --dir: lineshapes at every temperature "
                           "parsed, the Huang-Rhys spectral function coloured by localisation, dR and dF against "
                           "distance from the defect, or the configuration-coordinate diagram")
    plot.add_argument("--input", default=None, help="Spectrum JSON, for --what spectrum")
    plot.add_argument("--dir", default=None, help="The parsed directory, for every other --what")
    plot.add_argument("--bulk", default=None, help=argparse.SUPPRESS)
    plot.add_argument("--bulk-label", default=None, help=argparse.SUPPRESS)
    plot.add_argument("--output", required=True, help="Figure file to write")
    plot.add_argument("--fwhm", type=float, default=None,
                      help="spectral-function: Gaussian FWHM in meV of the curve drawn over the sticks (none without it)")
    plot.add_argument("--xlim", type=float, nargs=2, metavar=("MIN", "MAX"), default=None)
    plot.add_argument("--label", default=None)
    plot.add_argument("--verbose", action="store_true")
    _add_figure_style_args(plot)
    plot.set_defaults(func=_cmd_pl_plot)


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def _parse_dir_map(items: list[str] | None, flag: str, valid: Sequence[str] | None = None) -> dict:
    """``["xps=some/dir", "nmr=other/dir"]`` -> ``{"xps": "some/dir", ...}``.

    ``valid``, when given, is the set of technique names the caller can
    actually do something with; anything else is rejected here rather than
    accepted and then quietly ignored downstream (``analyse_defect``
    iterates its *own* adapter table and simply never visits a key it
    doesn't recognise, so a typo -- or a real technique with no adapter,
    like ``pl`` -- produced neither an error nor a "skipped" entry, just a
    summary with nothing in it and exit 0).
    """
    mapping: dict = {}
    for item in items or []:
        if "=" not in item:
            raise CLIError(f"expected TECHNIQUE=DIR, got {item!r}")
        technique, _, directory = item.partition("=")
        technique = technique.strip()
        if valid is not None and technique not in valid:
            raise CLIError(
                f"{flag} {technique!r} is not a technique 'spec report' can "
                f"analyse -- choose from: {', '.join(sorted(valid))}"
            )
        mapping[technique] = directory.strip()
    return mapping


def _cmd_report(args: argparse.Namespace) -> int:
    from .report import _ADAPTERS, analyse_defect

    # PL has a section of its own (report._pl_section), not an adapter: no bulk to diff against.
    defect_dirs = _parse_dir_map(args.defect, "--defect", valid=(*_ADAPTERS, "pl"))
    if not defect_dirs:
        raise CLIError("spec report needs at least one --defect TECHNIQUE=DIR")
    bulk_dirs = _parse_dir_map(args.bulk, "--bulk", valid=_ADAPTERS)
    # A --bulk for a technique with no --defect can never be consulted
    # (analyse_defect only ever looks up bulk_dirs[kind] for a kind that is
    # in defect_dirs), so it is the same silent no-op as an unrecognised
    # key -- say so instead of accepting it.
    unusable_bulk = sorted(set(bulk_dirs) - set(defect_dirs))
    if unusable_bulk:
        raise CLIError(
            f"--bulk given for {', '.join(repr(k) for k in unusable_bulk)} "
            "without a matching --defect, so it would never be used -- add "
            f"--defect {unusable_bulk[0]}=DIR, or drop the --bulk"
        )
    structure = _read_structure(args.structure) if args.structure else None
    defects, sample_options, limits = _report_sample_args(args)

    result = analyse_defect(
        bulk_dirs or None, defect_dirs, args.defect_frac_coords, args.output_dir,
        structure=structure, reference_radius=args.reference_radius, threshold=args.threshold,
        max_zooms=args.max_zooms, defects=defects, sample_options=sample_options, detection_limits=limits,
        temperature=args.temperature,
    )

    for kind in sorted(result["techniques"]):
        entry = result["techniques"][kind]
        print(f"{kind}: {len(entry['windows'])} window(s) -- {entry['figures'][0]}")
        if "sample" in entry:
            print(f"  at real concentrations: {entry['sample']['figure']}, "
                  f"{len(entry['sample']['visibility']['rows'])} window(s) in summary.md")
        for i, window in enumerate(entry["windows"], start=1):
            _vprint(
                args,
                f"  zoom {i}: [{window['xmin']:.4g}, {window['xmax']:.4g}] "
                f"score={window['score']:.3g} ({window['method']}) -- {entry['figures'][i]}",
            )
    if "pl" in result:
        print(f"pl: {result['pl']['kind']} transition -- {result['pl']['figures'][0]}")
    for kind in sorted(result["skipped"]):
        print(f"{kind}: skipped -- {result['skipped'][kind]}", file=sys.stderr)

    print(f"Summary: {result['summary_path']}")

    if result["skipped"]:
        # Non-zero so a wrapper script or CI job cannot read "spec report
        # succeeded" off a run where a technique the user explicitly asked
        # for produced no analysis at all. analyse_defect deliberately never
        # raises (one technique's failure must not abort the rest, see
        # report.py), and everything that did work is still written --
        # figures, summary.md, the lines above -- but the exit code has to
        # reflect that the request was not fully satisfied. Only ever
        # populated for techniques that *were* requested: analyse_defect
        # skips unrequested ones by `continue`, without recording them.
        # Exit 1 (an error out of the API this CLI calls into), not 2 (a
        # usage error -- the flags were fine).
        total = len(result["skipped"]) + len(result["techniques"])
        print(
            f"error: {len(result['skipped'])} of {total} requested "
            f"technique(s) produced no analysis "
            f"({', '.join(sorted(result['skipped']))}) -- see the reasons "
            "above",
            file=sys.stderr,
        )
        return 1
    return 0


def _report_sample_args(args: argparse.Namespace):
    """``(defects file, {kind: options}, {kind: detection limit})`` from
    ``spec report --defects ... --sample-option ... --detection-limit``."""
    from . import defects_file, sample

    options: dict[str, dict] = {}
    limits: dict[str, float] = {}
    if not args.defects:
        if args.sample_option or args.detection_limit:
            raise CLIError("--sample-option and --detection-limit go with --defects")
        return None, None, None
    try:
        file = defects_file.read_defects_file(args.defects, defect_keys=sample.SAMPLE_DEFECT_KEYS,
                                              top_level_keys=sample.SAMPLE_TOP_LEVEL_KEYS)
        sample.dirs_by_technique(file)
    except defects_file.DefectsFileError as exc:
        raise CLIError(str(exc)) from None
    for item in args.sample_option or []:
        key, _, value = item.partition("=")
        kind, _, option = key.partition(".")
        if not value or not option or kind not in sample.TECHNIQUES:
            raise CLIError(f"--sample-option {item!r}: expected TECHNIQUE.KEY=VALUE, TECHNIQUE one of "
                           f"{', '.join(sample.TECHNIQUES)}")
        option = {"linewidth": "linewidth_cm1"}.get(option, option) if kind in ("ir", "raman") else option
        try:
            options.setdefault(kind, {})[option] = float(value)
        except ValueError:
            options.setdefault(kind, {})[option] = value
    for item in args.detection_limit or []:
        kind, _, value = item.partition("=")
        try:
            limits[kind] = float(value)
        except ValueError:
            raise CLIError(f"--detection-limit {item!r}: expected TECHNIQUE=FRACTION") from None
    return file, options, limits


def _add_report_parser(subparsers: argparse._SubParsersAction) -> None:
    report = subparsers.add_parser("report", help="Automated bulk-vs-defect analysis across every available technique")
    report.add_argument(
        "--defect", action="append", required=True, metavar="TECHNIQUE=DIR",
        help="Repeatable, e.g. --defect xps=defect/xps --defect nmr=defect/nmr",
    )
    report.add_argument("--bulk", action="append", default=None, metavar="TECHNIQUE=DIR", help="Repeatable, same shape as --defect")
    report.add_argument("--defect-frac-coords", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None)
    report.add_argument("--structure", default=None, help="The defect supercell structure (for species labels / nmr distance-to-defect)")
    report.add_argument("--output-dir", default=".", help="Where to write figures and summary.md (default: current directory)")
    report.add_argument("--reference-radius", type=float, default=6.0)
    report.add_argument("--threshold", type=float, default=0.05)
    report.add_argument("--max-zooms", type=int, default=None)
    report.add_argument(
        "--defects", default=None, metavar="FILE",
        help="A --defects file whose dirs name their techniques (dirs: {ir: {0: DIR}}): each such technique "
             "also gets its spectrum at those concentrations and a visibility table in summary.md",
    )
    report.add_argument("--temperature", type=float, default=300.0, help="With --defects: measurement temperature, K")
    report.add_argument("--sample-option", action="append", default=None, metavar="TECHNIQUE.KEY=VALUE",
                        help="With --defects: an option of that technique's sample spectrum, e.g. ir.linewidth=4, "
                             "xps.species=Te, xps.level=3d (repeatable)")
    report.add_argument("--detection-limit", action="append", default=None, metavar="TECHNIQUE=FRACTION",
                        help="With --defects: the smallest change the measurement resolves, relative to the bulk "
                             "(repeatable); without one nothing is called visible")
    report.add_argument("--verbose", action="store_true")
    # `report` writes figures too, so the same flags apply -- and the
    # transparent default reaches them either way, via styled_plot.
    _add_figure_style_args(report)
    _add_allow_unconverged(report)
    report.set_defaults(func=_cmd_report)


# ---------------------------------------------------------------------------
# info
# ---------------------------------------------------------------------------


def _dependency_status(display_name: str, import_name: str, require_callable) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        installed_version = version(import_name)
    except PackageNotFoundError:
        installed_version = None

    try:
        require_callable()
    except ImportError as exc:
        status = "MISSING" if installed_version is None else "BROKEN"
        # The *whole* message, not just its first line. Both _require_phonopy
        # and _require_galore put the actionable half on line 2 onwards (the
        # pip command; galore's two pkg_resources workarounds), so truncating
        # here dropped precisely the part that tells the user what to do --
        # most visibly in the BROKEN/pkg_resources case, which ended on a
        # bare "Two workarounds:" with nothing after it. Continuation lines
        # are indented to the width of the status prefix; the messages carry
        # their own relative indentation, which this preserves.
        detail, *rest = str(exc).splitlines()
        head = f"[{status}] {display_name} ({installed_version or 'not installed'}) -- {detail}"
        return "\n".join([head, *(f"{' ' * 10}{line}" for line in rest)])
    return f"[OK]      {display_name} {installed_version}"


# FEFF binaries, in the order a machine that has one is likely to name
# it. Deliberately not "rdinp" or another FEFF *module* name: those exist
# on a machine with a half-installed FEFF too, and would report as a
# working backend.
_FEFF_BINARY_NAMES = ("feff", "feff10", "feff9", "feff8")


def _feff_status() -> str:
    """Whether a FEFF binary is on ``PATH`` -- reported separately from the
    pip-installable dependencies above because FEFF is not one of them.

    It is an external Fortran code with its own licence question (see
    ``docs/backends.md``), not a Python package, so
    ``_dependency_status``'s importlib.metadata/pip-install answer has
    nothing to say about a missing one. Its absence is also only half
    -blocking, which the message has to make clear rather than just
    printing ``[MISSING]``: writing ``feff.inp`` and parsing ``xmu.dat``/
    ``chi.dat`` is pure pymatgen, so ``setup`` and ``parse`` work fine on
    a machine with no FEFF -- which is the normal split between a laptop
    and the cluster that actually runs it.
    """
    import shutil

    for candidate in _FEFF_BINARY_NAMES:
        found = shutil.which(candidate)
        if found:
            return f"[OK]      FEFF binary ({candidate}) {found}"
    return (
        "[MISSING] FEFF binary (not on PATH) -- not a pip dependency: an external "
        "Fortran code.\n"
        "          Source: github.com/times-software/feff10 (check its licence "
        "yourself before\n"
        "          use -- see docs/backends.md), or a container image (see\n"
        "          examples/feff_bluebear_submit.sh for a working Apptainer "
        "invocation).\n"
        "          Only needed to *run* the FEFF backend: 'spec xanes/exafs setup' "
        "and 'parse'\n"
        "          need no FEFF binary at all."
    )


def _cmd_info(args: argparse.Namespace) -> int:
    from . import __version__
    from ._code_identity import code_identity, describe
    from .backends import available_backends, get_capabilities
    from .ir import _require_phonopy
    from .photoemission import _require_galore

    print(f"doped-spectra {__version__}")
    print(f"  {describe(code_identity())}")
    print()
    print(_dependency_status("phonopy", "phonopy", _require_phonopy))
    print(_dependency_status("galore", "galore", _require_galore))
    print(_feff_status())
    from .backends.mlip import mlip_status

    print("Interatomic potentials for '--fill mlip' and '--backend nep' (optional; 'mlip' extra or pip install mattersim):")
    for line in mlip_status():
        print(f"  {line}")
    print()
    from .backends.nep import nep_status

    print("GPUMD's neuroevolution potentials, NEP and TNEP (optional; 'nep' extra). Loading and")
    print("evaluating a model needs calorine only, and runs on the CPU (CPUNEP) whatever --device")
    print("asks; GPUMD's own CUDA binaries are only for training and MD, which this package does")
    print("not run -- see backends/nep.py:")
    for line in nep_status():
        print(f"  {line}")
    print()
    from .backends import ROUTES

    print("IR and Raman routes (implemented: setup and parse; 'needs' is to run the parse here;")
    print("'evidence' is what has been checked, not a validation of your system):")
    for route in ROUTES:
        print(f"  {route.technique}: modes from {route.modes}; response from {route.response}")
        needs = ", ".join(route.requires) + (", a trained model you supply" if route.model_input else "")
        print(f"    {route.command} -- needs {needs}; evidence ({route.evidence}): {route.validation}")
    print()
    print("Implemented backend capabilities (setup and parse):")
    for name in available_backends():
        capability = get_capabilities(name)
        print(f"  {name}: {', '.join(capability.techniques)}")
        for limitation in capability.limitations:
            print(f"    {limitation}")
    print()
    print("Techniques needing phonopy ('phonons' extra): ir, raman")
    print("Techniques needing galore ('photoemission' extra): photoemission")
    print("Core dependencies only: nmr, xps, xas/xanes/exafs, optical, tas, pl (pl needs doped>=3.2.1)")
    print("Workflow families: ten complete (IR, Raman, NMR, XPS, XAS/XANES/EXAFS, UV-Vis/EELS,")
    print("  photoemission, PL, TAS, XRD) plus the partial Mossbauer observable. That counts commands;")
    print("  scientific validation is per route, above, and per material.")
    print("  ... but the XAS family's FEFF backend needs the external FEFF binary above")
    print("      to *run* (setup and parse do not); its VASP backend needs no extra code,")
    print("      and is currently problematic -- see docs/xas-diagnosis.md.")
    print("  GPAW XAS and optical/EELS: setup/parse need no GPAW; running the generated")
    print("      scripts requires GPAW, ASE and PAW datasets on the compute host")
    print("      (docs/gpaw.md and docs/gpaw-optical.md).")
    print()
    print('The Python extras this checks:  pip install -e ".[all]"  (phonons, photoemission, magres,')
    print('  notebooks, tests). Not included: mlip (mace-torch), nep (calorine), MatterSim, and the')
    print('  external engines -- VASP, FEFF, GPAW -- which are installed and licensed separately.')
    return 0


def _add_info_parser(subparsers: argparse._SubParsersAction) -> None:
    info = subparsers.add_parser("info", help="Which optional dependencies are present, which techniques are usable")
    info.set_defaults(func=_cmd_info)


def _cmd_list(args: argparse.Namespace) -> int:
    """``spec list --from-json FILE`` -- what to pass to --defect-entry.

    Exists because ``--defect-entry`` needs a name the user has no way to
    guess: doped's names carry the charge state (``v_Cd_0`` vs
    ``v_Cd_-2``) and, for interstitials, a site descriptor
    (``Cd_i_Td_Te2.81_0``).
    """
    from .from_doped import load_defect_entries, summarise_entries

    try:
        entries = load_defect_entries(args.from_json)
    except (ValueError, ImportError) as exc:
        raise CLIError(str(exc)) from exc

    rows = summarise_entries(entries)
    if args.charge is not None:
        rows = [r for r in rows if r["charge_state"] == args.charge]
    if not rows:
        print(f"no defect entries in {args.from_json}" + (
            f" with charge {args.charge:+d}" if args.charge is not None else ""))
        return 0

    width = max(len(r["name"]) for r in rows)
    print(f"{'name':<{width}}  {'charge':>6}  {'sites':>5}  {'wyckoff':>7}  calculation")
    print("-" * (width + 38))
    for row in rows:
        # "calculation" says what the file actually records -- an entry
        # straight out of DefectsGenerator has no output attached -- and
        # is deliberately not called "converged", which this cannot know.
        if row["has_calculation"]:
            energy = row["energy_eV"]
            state = f"parsed (E = {energy:.3f} eV)" if energy is not None else "parsed"
        else:
            state = "generated only (no output)"
        if row["is_shallow"]:
            state += "  [shallow/PHS]"
        print(
            f"{row['name']:<{width}}  {row['charge_state']:>+6d}  "
            f"{row['n_sites'] if row['n_sites'] is not None else '?':>5}  "
            f"{row['wyckoff'] or '-':>7}  {state}"
        )
    print()
    print(f"{len(rows)} entries. Pass one to --defect-entry, e.g.:")
    print(f"    spec nmr setup --from-json {args.from_json} "
          f"--defect-entry {rows[0]['name']} --output-dir nmr/")
    return 0


def _add_list_parser(subparsers: argparse._SubParsersAction) -> None:
    listing = subparsers.add_parser(
        "list",
        help="List the defects in a doped JSON, with charge and whether output is attached",
    )
    listing.add_argument("--from-json", required=True, metavar="FILE",
                         help="doped JSON written by DefectsGenerator/DefectThermodynamics")
    listing.add_argument("--charge", type=int, default=None,
                         help="Show only this charge state")
    listing.set_defaults(func=_cmd_list)


# ---------------------------------------------------------------------------
# Top-level parser and entry point
# ---------------------------------------------------------------------------

_TECHNIQUE_BUILDERS = (
    _add_ir_parser,
    _add_raman_parser,
    _add_nmr_parser,
    _add_xps_parser,
    _add_xas_parser,
    _add_xanes_parser,
    _add_exafs_parser,
    _add_optical_parser,
    _add_photoemission_parser,
    _add_tas_parser,
    _add_pl_parser,
    _add_xrd_parser,
)


_SHOW_ALL_WARNINGS_HELP = (
    "Show dependency deprecation warnings too. By default the CLI hides "
    "FutureWarning/DeprecationWarning raised outside this package -- "
    "someone else's migration timetable, which the user cannot act on -- "
    "and reports how many were hidden"
)


def _add_warning_flag_everywhere(parser: argparse.ArgumentParser) -> None:
    """Add ``--show-all-warnings`` to the top-level parser and to every
    leaf subparser, so it works wherever it is typed.

    ``default=argparse.SUPPRESS`` on the subparsers is the point: with a
    normal ``default=False`` the subparser's default overwrites a value
    already set by the top-level parser, so ``spec --show-all-warnings
    nmr setup`` would silently lose the flag. SUPPRESS means the
    attribute is simply not set when absent, leaving the outer value
    intact.
    """
    parser.add_argument(
        "--show-all-warnings", action="store_true", help=_SHOW_ALL_WARNINGS_HELP
    )

    def _recurse(node: argparse.ArgumentParser) -> None:
        for action in node._actions:
            if isinstance(action, argparse._SubParsersAction):
                for sub in action.choices.values():
                    if any(
                        "--show-all-warnings" in (a.option_strings or [])
                        for a in sub._actions
                    ):
                        continue
                    sub.add_argument(
                        "--show-all-warnings",
                        action="store_true",
                        default=argparse.SUPPRESS,
                        help=_SHOW_ALL_WARNINGS_HELP,
                    )
                    _recurse(sub)

    _recurse(parser)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spec", description="doped-spectra command-line interface -- see 'spec info' first if something isn't working."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for builder in _TECHNIQUE_BUILDERS:
        builder(subparsers)
    _add_manifest_stages(subparsers)

    _add_report_parser(subparsers)
    _add_sample_parser(subparsers)
    _add_compare_parser(subparsers)
    _add_info_parser(subparsers)
    _add_list_parser(subparsers)
    from .agent._cli import add_agent_parser

    add_agent_parser(subparsers)
    _add_warning_flag_everywhere(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    # Agg, not whatever interactive backend matplotlib would otherwise try
    # to autodetect (and fail to find on a headless machine, e.g. "Could
    # not find the Qt platform plugin 'wayland'") -- every plotting path
    # this CLI has (plot/report) only ever saves to a file, never displays
    # interactively, and this must happen before the first `import
    # matplotlib.pyplot` anywhere (plotting.py's/report.py's own, done
    # lazily inside their functions) for `use()` to actually take effect.
    import matplotlib

    matplotlib.use("Agg")

    parser = build_parser()
    args = parser.parse_args(argv)

    # Warning routing is installed here and nowhere else: it is a CLI
    # presentation choice, and a library that rewrites its consumer's
    # warnings filters on import is one you cannot put in a pipeline.
    # A context manager so repeated main() calls in one interpreter --
    # which is exactly how the test suite drives this -- leave no
    # residue.
    from ._cli_output import WarningRouter, format_error

    with WarningRouter(show_all=getattr(args, "show_all_warnings", False)) as router:
        try:
            # Applied around the one call, not inside each plot handler:
            # styled_plot is already the single place the style is resolved
            # and the file written, so this needs exactly one hook.
            overrides = _figure_overrides_from_args(args)
            if overrides is None:
                status = _dispatch(args)
            else:
                from .plotting import figure_overrides

                with figure_overrides(overrides):
                    status = _dispatch(args)
        except CLIError as exc:
            # A CLI-level problem (bad flag combination, etc.), not a VASP/
            # physics one -- exit 2, matching argparse's own usage-error
            # convention (a missing --structure also exits 2, via argparse
            # itself) rather than 1 (any other exception, from the underlying
            # Python API this CLI just calls into unchanged).
            print(format_error(str(exc)), file=sys.stderr, end="")
            status = 2
        except Exception as exc:  # noqa: BLE001 -- top-level CLI boundary: print, don't traceback-dump
            print(format_error(str(exc)), file=sys.stderr, end="")
            status = 1

        # After the command's own output, so it is the last thing on
        # screen rather than a line scrolled past before the work began.
        if router.note:
            print(router.note, file=sys.stderr)
    return status


if __name__ == "__main__":
    sys.exit(main())
