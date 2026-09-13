"""Adapter from ``doped``'s ``DefectEntry`` to this package's setup/parse
arguments -- a convenience layer, never a required one.

Why a separate module
---------------------
Every ``generate_*_calculation`` in this package takes a ``Structure``
and, where it needs one, plain ``defect_frac_coords``. That is
deliberate: someone with a CONTCAR and no ``doped`` install must keep
working exactly as before. So nothing here changes those signatures.
This module only *produces* those arguments from a ``DefectEntry``,
which already knows every one of them.

``doped`` is imported lazily, inside the functions that need it, so that
importing ``doped_spectra`` never requires it.

What a DefectEntry replaces, concretely
---------------------------------------
The command this exists to shorten::

    spec nmr setup --structure CONTCAR --defect-frac-coords 0.5 0.5 0.5

``sc_defect_frac_coords`` is *exactly* the triple typed there, so the
substitution is direct rather than approximate. ``defect_supercell`` is
the structure, ``bulk_supercell`` the reference, ``charge_state`` the
charge nothing in this package could previously know, and ``name`` the
label ``_doped_style.format_defect_name`` formats.

Site indexing: checked, not assumed
------------------------------------
The brief for this module flagged that ``doped``'s site ordering and
``Structure.from_file(CONTCAR)``'s might differ, and that a mismatch
needs a remapping rather than a hopeful assumption. Checked against
``doped`` 3.2.1, generating v_Cd, Te_Cd, v_Te and two interstitials in
CdTe, writing each ``defect_supercell`` to a POSCAR and reading it back:

* **Site order round-trips intact** -- species sequence and fractional
  coordinates identical -- for vacancies, substitutions *and*
  interstitials (the case most likely to append a site out of order).
* ``defect_supercell`` is **grouped by species**, so it is already in a
  shape a POSCAR/POTCAR pairing can use.

So no index remapping is needed, and this module does not invent one.
Two caveats that *are* real and are handled:

1. **Oxidation states.** ``bulk_supercell`` comes back decorated
   (``Cd2+``, a pymatgen ``Species``) while ``defect_supercell`` and
   ``sc_entry.structure`` carry plain ``Element``. A structure read from
   a CONTCAR is never decorated, so a bulk reference taken straight from
   ``doped`` would compare unequal to the same structure loaded from
   disk, species by species. ``defect_context`` strips them
   (``remove_oxidation_states``) so both routes produce the same thing.
   This is why ``bulk_structure`` here is not simply
   ``entry.bulk_supercell``.
2. **Relaxed vs unrelaxed.** ``defect_supercell`` is the *generated*
   supercell. If the user has since relaxed it (with
   ``ShakeNBreak``/VASP), their CONTCAR carries the relaxed coordinates
   and this does not. Site *order* is preserved by VASP, so indices
   still line up, but distances do not. Pass ``structure=`` to
   ``defect_context`` to substitute the relaxed structure while keeping
   everything else from the entry -- and see ``for_calculation``'s
   ``structure`` argument, which does the same thing in one step.

Where doped already does something, and this package should not
----------------------------------------------------------------
Three overlaps were checked so they are documented rather than
duplicated:

* ``DefectEntry.get_eigenvalue_analysis`` (needs a bulk ``vasprun``/
  ``PROCAR``) reports band-edge and in-gap **single-particle
  eigenvalues**, their orbital character and localisation, via
  ``pydefect``. This package's ``photoemission`` module computes a
  **spectrum**: a projected DOS weighted by photoionisation
  cross-sections for a given photon source. They answer different
  questions -- "which states exist and how localised are they" versus
  "what would an instrument measure" -- so they are complementary.
  Use ``doped``'s for the level diagram; use this package's for the
  spectrum. Neither is reimplemented here.
* ``DefectEntry.is_shallow`` (same ``pydefect`` analysis) is a useful
  *warning* source: a perturbed-host state is delocalised, so the
  strongly local signatures this package looks for -- a dimer stretch,
  a core-level shift on one atom -- are not expected. ``defect_context``
  surfaces it as ``is_shallow`` when it can be read without extra files,
  and leaves it ``None`` rather than guessing when it cannot.
* ``DefectEntry.plot_site_displacements`` plots displacement against
  distance-to-defect, which resembles this package's
  ``shifts_vs_distance`` views. **Their distance conventions differ by
  default**: doped's takes ``relaxed_distances=False``, i.e. distances
  in the *unrelaxed* structure, while ``geometry.distance_table`` uses
  whatever structure it is handed, which in this package's workflows is
  the relaxed one. Comparing the two plots x-axis to x-axis without
  setting ``relaxed_distances=True`` compares different quantities.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

__all__ = [
    "DefectContext",
    "defect_context",
    "load_defect_entries",
    "for_calculation",
    "summarise_entries",
    "CHARGED_CELL_UNSUPPORTED",
]

# Techniques whose VASP route is not valid on a charged supercell.
# Previously documented as a caveat in inputs.born_charges_incar and
# never checkable, because nothing in this package knew the charge.
# A DefectEntry does, so this is the first guard that can actually fire.
CHARGED_CELL_UNSUPPORTED: dict[str, str] = {
    "ir": (
        "IR intensities need Born effective charges from DFPT (LEPSILON), "
        "and DFPT on a charged supercell relies on a compensating jellium "
        "background whose interaction with the lattice response is not "
        "well defined -- the Born charges it returns are not the "
        "physical ones"
    ),
    "raman": (
        "Raman intensities come from the same LEPSILON/LPEAD dielectric "
        "response as IR, so a charged supercell has the same jellium "
        "problem"
    ),
}


@dataclass(frozen=True)
class DefectContext:
    """Everything this package's setup/parse functions need, extracted
    from one ``DefectEntry``.

    Deliberately plain types -- ``Structure``, a coordinate triple, an
    int, a str -- so that a caller can pass these straight into the
    existing functions, and so that nothing downstream has to know
    ``doped`` exists.
    """

    structure: Any  # pymatgen Structure: the defect supercell
    bulk_structure: Any | None  # pymatgen Structure, oxidation states stripped
    defect_frac_coords: tuple[float, float, float] | None
    charge_state: int
    label: str  # doped's own name, e.g. "v_Cd_0"
    formatted_label: str  # format_defect_name output, for figures
    equivalent_sites: tuple[tuple[float, float, float], ...] = ()
    wyckoff: str | None = None
    is_shallow: bool | None = None
    entry_name: str | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def is_charged(self) -> bool:
        return self.charge_state != 0

    def check_technique(self, technique: str) -> None:
        """Raise if this defect's charge state makes ``technique``'s VASP
        route invalid.

        Fails loudly rather than warning: the affected quantities (Born
        charges, dielectric response) come back as plausible numbers, so
        a warning would be attached to a result that looks fine.
        """
        if not self.is_charged:
            return
        reason = CHARGED_CELL_UNSUPPORTED.get(technique)
        if reason is None:
            return
        raise ValueError(
            f"{self.label} has charge state {self.charge_state:+d}, and "
            f"{technique} is not valid on a charged supercell: {reason}. "
            "Compute it on the neutral defect (or the pristine cell) and "
            "state the approximation -- see inputs.born_charges_incar. "
            "Pass allow_charged=True to override if you have a reason to."
        )


def _require_doped(what: str):
    try:
        import doped  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised by hand
        raise ImportError(
            f"{what} needs `doped` installed (pip install doped). This is "
            "the convenience route only -- every generate_*_calculation in "
            "this package still takes a plain Structure and coordinates, "
            "so the file-based route works without it."
        ) from exc


def _strip_oxidation_states(structure):
    """A copy with oxidation states removed, or the original if it has
    none -- see the module docstring, "Oxidation states"."""
    if structure is None:
        return None
    copy = structure.copy()
    try:
        copy.remove_oxidation_states()
    except Exception:  # pragma: no cover - pymatgen raises nothing here today
        return structure
    return copy


def _safe_is_shallow(entry) -> bool | None:
    """``entry.is_shallow`` if it can be read for free, else ``None``.

    It is a ``pydefect`` eigenvalue analysis behind a property, and it
    needs calculation outputs that a freshly generated entry does not
    have. ``None`` means "not determined", which is honest; guessing
    ``False`` would read as "not shallow".
    """
    try:
        return bool(entry.is_shallow)
    except Exception:
        return None


def defect_context(entry, *, structure=None) -> DefectContext:
    """Extract a :class:`DefectContext` from a ``doped`` ``DefectEntry``.

    ``structure``: substitute a relaxed supercell (e.g.
    ``Structure.from_file("CONTCAR")``) while taking everything else --
    coordinates, charge, bulk reference, name -- from the entry. Site
    order is preserved by VASP relaxation (see the module docstring), so
    indices still correspond; use this whenever the entry's own
    ``defect_supercell`` is the unrelaxed generated cell, which it is
    unless the entry was parsed from finished calculations.
    """
    _require_doped("defect_context")
    from ._doped_style import format_defect_name

    supercell = structure if structure is not None else entry.defect_supercell
    if supercell is None:
        raise ValueError(
            f"{getattr(entry, 'name', entry)!r} carries no defect_supercell "
            "and no structure= was given -- nothing to set a calculation up "
            "from. Pass structure=Structure.from_file('CONTCAR')."
        )

    coords = getattr(entry, "sc_defect_frac_coords", None)
    if coords is None and getattr(entry, "defect_supercell_site", None) is not None:
        coords = entry.defect_supercell_site.frac_coords
    frac = tuple(float(x) for x in coords) if coords is not None else None

    equivalent = tuple(
        tuple(float(x) for x in site.frac_coords)
        for site in getattr(entry, "equivalent_supercell_sites", []) or []
    )

    name = getattr(entry, "name", None) or "defect"
    return DefectContext(
        structure=_strip_oxidation_states(supercell),
        bulk_structure=_strip_oxidation_states(getattr(entry, "bulk_supercell", None)),
        defect_frac_coords=frac,
        charge_state=int(getattr(entry, "charge_state", 0)),
        label=name,
        formatted_label=format_defect_name(name),
        equivalent_sites=equivalent,
        wyckoff=getattr(entry, "wyckoff", None),
        is_shallow=_safe_is_shallow(entry),
        entry_name=getattr(entry, "entry_id", None) or name,
        metadata={
            "doped_name": name,
            "charge_state": int(getattr(entry, "charge_state", 0)),
            "wyckoff": getattr(entry, "wyckoff", None),
            "degeneracy_factors": dict(getattr(entry, "degeneracy_factors", {}) or {}),
        },
    )


def load_defect_entries(path: str | Path) -> dict[str, Any]:
    """``{name: DefectEntry}`` from a ``doped`` JSON file.

    Tolerant about what is in the file, because ``doped`` writes several
    shapes and a user should not have to know which they have:

    * a ``DefectThermodynamics`` -> its ``defect_entries``;
    * a ``DefectsGenerator`` -> its ``defect_entries``;
    * a plain ``dict`` of entries -> itself;
    * a ``list`` of entries -> keyed by each entry's ``name``;
    * a single ``DefectEntry`` -> a one-item dict.

    Loaded through ``monty.serialization.loadfn``, which is what
    ``doped`` serialises with.
    """
    _require_doped("load_defect_entries")
    from monty.serialization import loadfn

    obj = loadfn(str(path))

    for attribute in ("defect_entries",):
        if hasattr(obj, attribute):
            obj = getattr(obj, attribute)
            break

    if isinstance(obj, dict):
        entries = obj
    elif isinstance(obj, (list, tuple)):
        entries = {getattr(e, "name", str(i)): e for i, e in enumerate(obj)}
    elif hasattr(obj, "charge_state"):  # a single DefectEntry
        entries = {getattr(obj, "name", "defect"): obj}
    else:
        raise ValueError(
            f"{path} did not contain anything recognisable as doped defect "
            f"entries (got {type(obj).__name__}). Expected a "
            "DefectThermodynamics, a DefectsGenerator, a dict/list of "
            "DefectEntry, or one DefectEntry."
        )

    bad = [k for k, v in entries.items() if not hasattr(v, "charge_state")]
    if bad:
        raise ValueError(
            f"{path}: {len(bad)} item(s) are not DefectEntry objects "
            f"(e.g. {bad[0]!r} is {type(entries[bad[0]]).__name__}). "
            "Was this file written by doped?"
        )
    return dict(entries)


def summarise_entries(entries: dict[str, Any]) -> list[dict]:
    """One row per entry for ``spec list``: name, charge, and whether it
    carries finished calculation output.

    Whether output is attached is reported as what is actually knowable
    from the file, and **not** as "converged", which a JSON cannot say.

    The test is ``bulk_entry is not None`` or a non-empty
    ``calculation_metadata``. Checked against doped 3.2.1 rather than
    assumed, because the obvious test is wrong: a freshly generated
    entry's ``sc_entry_energy`` is ``0.0``, not ``None``, so
    "has an energy" marks every generated entry as parsed. A generated
    entry has ``bulk_entry = None``, ``calculation_metadata = {}`` and
    ``corrections = {}``; a parsed one has all three.
    """
    rows = []
    for name, entry in entries.items():
        parsed = (
            getattr(entry, "bulk_entry", None) is not None
            or bool(getattr(entry, "calculation_metadata", None))
        )
        energy = None
        if parsed:
            try:
                energy = entry.sc_entry_energy
            except Exception:
                energy = None
        supercell = getattr(entry, "defect_supercell", None)
        rows.append(
            {
                "name": name,
                "charge_state": int(getattr(entry, "charge_state", 0)),
                "wyckoff": getattr(entry, "wyckoff", None),
                "n_sites": len(supercell) if supercell is not None else None,
                "has_calculation": parsed,
                "energy_eV": energy,
                "is_shallow": _safe_is_shallow(entry),
            }
        )
    return sorted(rows, key=lambda r: (r["name"].rsplit("_", 1)[0], r["charge_state"]))


def for_calculation(
    entry,
    generate: Callable,
    *,
    technique: str | None = None,
    structure=None,
    allow_charged: bool = False,
    **kwargs,
):
    """Call any ``generate_*_calculation`` with the arguments a
    ``DefectEntry`` already carries.

    Only fills in what the target function actually accepts, by
    inspecting its signature -- ``defect_frac_coords`` goes to
    ``generate_xas_calculation``/``generate_xps_calculation`` and is
    silently not passed to ``generate_nmr_calculation``, which does not
    take it (NMR uses the coordinates at *parse* time instead). Anything
    passed explicitly in ``kwargs`` wins, so this never overrides a
    deliberate choice.

    ``technique`` (e.g. ``"ir"``) enables the charge-state guard; it is
    inferred from the function's module when not given.
    """
    import inspect

    context = defect_context(entry, structure=structure)

    if technique is None:
        module = getattr(generate, "__module__", "") or ""
        technique = module.rsplit(".", 1)[-1]
    if not allow_charged:
        context.check_technique(technique)

    parameters = inspect.signature(generate).parameters
    supplied = {"structure": context.structure}
    if "defect_frac_coords" in parameters and context.defect_frac_coords is not None:
        supplied["defect_frac_coords"] = context.defect_frac_coords

    for key, value in supplied.items():
        kwargs.setdefault(key, value)

    if context.is_shallow:
        warnings.warn(
            f"{context.label} is flagged shallow (perturbed host state) by "
            "doped's eigenvalue analysis. Its wavefunction is delocalised, "
            "so the strongly local signatures this package looks for -- a "
            "localised vibrational mode, a core-level shift on one atom -- "
            "are not expected to be large. The calculation is still set up; "
            "this is about what to expect from it.",
            stacklevel=2,
        )
    return generate(**kwargs)
