"""The ``--defects FILE`` of ``spec tas defect``, ``spec tas kinetics``,
``spec sample`` and ``spec report``: several defect species, each with a
concentration and a dark state, in one YAML or JSON file. One loader for
all of them; each command adds the keys it needs (``cross_sections`` for
TAS, ``dirs`` for a sample spectrum) and refuses every other.

A defect's dark state, the fraction of it in each charge state, comes
from exactly one of:

- a top-level ``doped:`` block: ``from_doped.dark_defect_state`` at one
  Fermi level for every defect, given (``dark_fermi_level``) or solved
  by doped, in equilibrium or quenched from ``annealing_temperature``;
- a top-level ``dark_fermi_level`` with the defect's
  ``transition_levels``: ``srh.equilibrium_populations``;
- the defect's ``dark_charge``: all of it in that one state.

The concentration is the file's ``concentration``, or doped's when the
file gives none. Paths are relative to the file.

What a concentration override means
-----------------------------------
doped's charge-state fractions come from a Fermi level. When doped
*solved* that Fermi level (no ``dark_fermi_level``: charge neutrality, in
equilibrium or frozen in from ``annealing_temperature``), it did so at its
own defect totals. A file ``concentration`` then replaces the total of
that one species **without re-solving**: the fractions stay those of
doped's neutral state, and the mixture is an externally imposed
population, not a charge-neutral one. That is allowed -- it is how a
measured concentration is used -- but it is recorded
(``population["neutrality"] == "externally_imposed"``) and warned about,
never labelled as solved. **To re-solve neutrality at a measured total**,
name it under ``doped: fixed_concentrations`` (``{doped name: cm^-3}``,
with ``annealing_temperature``): those totals are held through the anneal
and the quench, the Fermi level and every charge-state fraction follow
(``from_doped.anneal_with_fixed_totals``), and a defect so fixed takes
that concentration. ``DarkState.population`` records the
concentration's source and units, the Fermi level's source and
convention, the measurement and annealing temperatures, equilibrium
against frozen-in totals, whether neutrality was solved, imposed or not
checked, and the population dropped with charge states that have no
data.
 Every refusal of the
file's structure is a ``DefectsFileError``; the CLI reports those as
usage errors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

TOP_LEVEL_KEYS = {"defects", "dark_fermi_level", "doped"}
DOPED_KEYS = {"thermodynamics", "chempot_limit", "annealing_temperature", "bulk_dos", "gap_tolerance",
              "fixed_concentrations"}
COMMON_DEFECT_KEYS = {"concentration", "dark_charge", "transition_levels", "doped_name"}

#: How much of a defect may sit in charge states the caller has no data for
#: before it refuses: ``DarkDefectState.restricted_to``'s default.
MAX_DROPPED = 1e-3

__all__ = [
    "DefectsFileError",
    "DefectsFile",
    "DarkState",
    "read_defects_file",
    "restrict_populations",
    "MAX_DROPPED",
]


class DefectsFileError(ValueError):
    """The file itself is wrong: an unknown key, a missing setting, two
    sources for one dark state."""


@dataclass(frozen=True)
class DarkState:
    """One defect's concentration and dark state, and where they came
    from: ``dark`` is a charge state (``dark_charge``) or ``{q: fraction}``
    summing to 1; ``record`` is doped's summary where doped gave them."""

    name: str
    concentration_cm3: float
    dark: int | dict[int, float]
    source: str  # "doped" | "transition_levels" | "dark_charge"
    fermi_level_eV: float | None = None
    concentration_from: str = "file"
    record: dict | None = None
    #: What the concentration and fractions mean (module docstring, "What a
    #: concentration override means").
    population: dict | None = None

    def fractions(self) -> dict[int, float]:
        """``{q: fraction}`` whichever the source."""
        return {int(self.dark): 1.0} if isinstance(self.dark, int) else dict(self.dark)


@dataclass
class DefectsFile:
    """A parsed ``--defects`` file: its defects' raw settings, checked for
    unknown keys, and what they share."""

    path: Path
    defects: dict[str, dict]
    dark_fermi_level: float | None = None
    doped: dict | None = None
    thermo: Any = None
    extra: dict = field(default_factory=dict)

    @property
    def base(self) -> Path:
        return self.path.parent

    def resolve_path(self, value) -> Path:
        """A path in the file, relative to the file (absolute paths stay)."""
        return self.base / str(value)

    def charges(self, mapping, what: str, name: str, convert: Callable = float) -> dict[int, Any]:
        """``{q: convert(value)}`` from a charge-keyed mapping: YAML int keys
        and JSON string keys ("0", "-1", "+1") alike."""
        try:
            return {int(q): convert(v) for q, v in (mapping or {}).items()}
        except (TypeError, ValueError, AttributeError) as exc:
            raise DefectsFileError(f"{self.path}: {name}'s {what} must map charge states to values: {exc}") from None

    def dark_state(
        self,
        name: str,
        *,
        temperature: float,
        keep: set[int] | None = None,
        links: set[int] | None = None,
        max_dropped: float = MAX_DROPPED,
        host_band_gap_eV: float | None = None,
        overrides: dict | None = None,
    ) -> DarkState:
        """The concentration and dark state of ``name``.

        ``keep``: the charge states the caller has data for; with doped, or
        with transition levels, the rest are dropped if they hold no more
        than ``max_dropped`` of the defect, and refused otherwise.
        ``links``: with ``dark_fermi_level``, the (q/q-1) levels the caller
        needs (TAS with capture coefficients). ``host_band_gap_eV``: check
        doped's gap against the host's (TAS). ``overrides``: doped settings
        that replace the file's (``annealing_temperature``, ``chempot_limit``,
        ``dark_fermi_level``), for a scan."""
        settings = self.defects[name]
        overrides = overrides or {}
        concentration = settings.get("concentration")
        concentration = None if concentration is None else float(concentration)
        dark_fermi_level = overrides.get("dark_fermi_level", self.dark_fermi_level)
        if self.thermo is not None:
            from . import from_doped

            if "dark_charge" in settings or "transition_levels" in settings:
                raise DefectsFileError(f"{self.path}: with 'doped', {name}'s dark state comes from doped: "
                                       "drop its dark_charge and transition_levels")
            doped = {**self.doped, **{k: v for k, v in overrides.items() if k != "dark_fermi_level"}}
            state = from_doped.dark_defect_state(
                self.thermo, str(settings.get("doped_name", name)), temperature=temperature,
                fermi_level=dark_fermi_level, annealing_temperature=doped.get("annealing_temperature"),
                limit=doped.get("chempot_limit"),
                bulk_dos=None if doped.get("bulk_dos") is None else str(self.resolve_path(doped["bulk_dos"])),
                fixed_concentrations=doped.get("fixed_concentrations"),
            )
            gap = {}
            if host_band_gap_eV is not None:
                tolerance = doped.get("gap_tolerance", from_doped.HOST_GAP_TOLERANCE_EV)
                mismatch = state.check_host_gap(host_band_gap_eV, tolerance=float(tolerance))
                gap = {"host_band_gap_eV": host_band_gap_eV, "band_gap_mismatch_eV": mismatch}
            if keep is not None:
                state = state.restricted_to(keep, max_dropped=max_dropped)
            record = {**state.summary(), **gap}
            fixed = record.get("fixed_concentrations_cm-3") or {}
            if concentration is not None and state.defect in fixed and \
                    abs(concentration - fixed[state.defect]) <= 1e-9 * fixed[state.defect]:
                concentration = None  # the total neutrality was solved at: nothing is imposed
            concentration_from = "file" if concentration is not None else "doped"
            solved = record.get("fermi_level_from") in ("equilibrium", "quenched")
            if concentration is not None and solved:
                import warnings

                warnings.warn(
                    f"{name}: the file's concentration ({concentration:.3g} cm^-3) replaces doped's total "
                    f"({state.defect_concentration_cm3:.3g} cm^-3) after doped solved charge neutrality at its "
                    "own totals; the Fermi level and charge-state fractions are NOT re-solved, so this is an "
                    "externally imposed population, not a charge-neutral state (recorded). To solve neutrality "
                    "at a measured total, name it under doped: fixed_concentrations.",
                    stacklevel=3,
                )
            if concentration is None:
                concentration = state.defect_concentration_cm3
            dark, source, fermi_level = state.populations, "doped", state.fermi_level_eV
            population = {
                "concentration_source": ("file: externally imposed" if concentration_from == "file" else
                                         f"doped ({record.get('fermi_level_from')})"),
                "doped_concentration_cm-3": state.defect_concentration_cm3,
                "fractions_source": "doped formation energies at the Fermi level below",
                "fermi_level_source": f"doped: {record.get('fermi_level_from')}",
                "totals": (f"frozen in at the annealing temperature, with {', '.join(sorted(fixed))} fixed there "
                           "and after the quench" if fixed else
                           "frozen in at the annealing temperature" if record.get("fermi_level_from") == "quenched"
                           else "equilibrium at the measurement temperature" if solved else
                           "at an imposed Fermi level"),
                "annealing_temperature_K": record.get("annealing_temperature_K"),
                "neutrality": ("externally_imposed: total replaced after doped solved neutrality; not re-solved"
                               if concentration_from == "file" and solved else
                               "solved at the fixed totals" if fixed else
                               "solved by doped" if solved else "not checked: the Fermi level was given"),
            }
            if fixed:
                population["fixed_concentrations_cm-3"] = dict(fixed)
        elif dark_fermi_level is not None:
            from . import srh

            if "doped_name" in settings:
                raise DefectsFileError(f"{self.path}: {name}'s doped_name needs a 'doped' block")
            levels = self.charges(settings.get("transition_levels"), "transition_levels", name)
            if "dark_charge" in settings:
                raise DefectsFileError(f"{self.path}: with dark_fermi_level, {name}'s dark state comes from its "
                                       "transition_levels: drop its dark_charge")
            if not levels or (links is not None and set(levels) != links):
                raise DefectsFileError(f"{self.path}: with dark_fermi_level, {name} needs transition_levels "
                                       "for each link of its chain")
            dark = srh.equilibrium_populations(levels, float(dark_fermi_level), temperature)
            record = None
            if keep is not None:
                dark, dropped = restrict_populations(dark, keep, max_dropped, name)
                record = {"dropped_charge_states": dropped} if dropped else None
            source, fermi_level, concentration_from = "transition_levels", float(dark_fermi_level), "file"
            population = {"concentration_source": "file", "fractions_source": "srh.equilibrium_populations",
                          "fermi_level_source": "file: dark_fermi_level", "totals": "given",
                          "neutrality": "not checked: the Fermi level was given"}
        else:
            if "doped_name" in settings:
                raise DefectsFileError(f"{self.path}: {name}'s doped_name needs a 'doped' block")
            if "transition_levels" in settings:
                raise DefectsFileError(f"{self.path}: {name}'s transition_levels need a dark_fermi_level (or a "
                                       "'doped' block); with a dark_charge they would not be used")
            if "dark_charge" not in settings:
                raise DefectsFileError(f"{self.path}: {name} needs a dark_charge (or give the file a "
                                       "dark_fermi_level and transition_levels, or a 'doped' block)")
            dark, source, fermi_level, record, concentration_from = (
                int(settings["dark_charge"]), "dark_charge", None, None, "file")
            population = {"concentration_source": "file", "fractions_source": "file: dark_charge (all of it)",
                          "fermi_level_source": None, "totals": "given",
                          "neutrality": "not checked: one charge state given"}
            if keep is not None and dark not in keep:
                raise DefectsFileError(f"{self.path}: {name} sits in q = {dark:+d} in the dark, and there is no "
                                       "data for that charge state")
        if concentration is None:
            raise DefectsFileError(f"{self.path}: {name} needs a concentration (doped gives none without "
                                   "chemical potentials)")
        if concentration <= 0:
            raise DefectsFileError(f"{self.path}: {name}'s concentration must be positive, got {concentration:g}")
        dropped = (record or {}).get("dropped_charge_states") or {}
        population = {
            **population,
            "concentration_units": "cm^-3 (defects of this species, every charge state)",
            "measurement_temperature_K": temperature,
            "fermi_level_convention": "eV above the VBM, on doped's (or the file's) energy scale",
            "dropped_charge_states": dropped,
            "dropped_fraction": float(sum(dropped.values())),
            "max_dropped": max_dropped if keep is not None else None,
        }
        return DarkState(name=name, concentration_cm3=concentration, dark=dark, source=source,
                         fermi_level_eV=fermi_level, concentration_from=concentration_from, record=record,
                         population=population)


def restrict_populations(populations: dict[int, float], keep, max_dropped: float, name: str):
    """``populations`` restricted to ``keep`` and renormalised, as
    ``DarkDefectState.restricted_to`` does for doped's: refused when more
    than ``max_dropped`` of the defect would be dropped. Returns the
    populations and the dropped ``{label: fraction}``."""
    from .srh import _charge_label

    keep = {int(q) for q in keep}
    missing = sorted(keep - set(populations))
    if missing:
        raise ValueError(f"{name} has no charge state(s) {', '.join(_charge_label(q) for q in missing)} in its "
                         f"chain of transition levels; its charge states are "
                         f"{', '.join(_charge_label(q) for q in sorted(populations, reverse=True))}")
    dropped = {q: f for q, f in populations.items() if q not in keep}
    lost = sum(dropped.values())
    if lost > max_dropped:
        raise ValueError(
            f"In the dark, {lost:.3g} of the {name} defects sit in charge state(s) "
            f"{', '.join(_charge_label(q) for q in sorted(dropped, reverse=True))}, outside the ones kept, more "
            f"than max_dropped={max_dropped:g}. Include those states, or raise max_dropped knowingly."
        )
    kept = {q: populations[q] / (1.0 - lost) for q in keep}
    return kept, {_charge_label(q): f for q, f in sorted(dropped.items(), reverse=True)}


def read_defects_file(path: str | Path, *, defect_keys: set[str] = frozenset(),
                      top_level_keys: set[str] = frozenset()) -> DefectsFile:
    """Read and check ``path`` (YAML or JSON): the top level, the ``doped``
    block, and each defect's keys against ``COMMON_DEFECT_KEYS`` and the
    caller's ``defect_keys``. doped's thermodynamics are loaded once. The
    caller's ``top_level_keys`` are allowed too, and returned in
    ``extra``."""
    import yaml

    path = Path(path)
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get("defects"), dict) or not data["defects"]:
        raise DefectsFileError(f"{path}: expected a mapping with a 'defects' mapping of name: settings")
    allowed = TOP_LEVEL_KEYS | set(top_level_keys)
    extra = set(data) - allowed
    if extra:
        raise DefectsFileError(f"{path}: unknown key(s) {sorted(extra)}; expected {', '.join(sorted(allowed, key=_order))}")
    known = COMMON_DEFECT_KEYS | set(defect_keys)
    defects = {}
    for name, settings in data["defects"].items():
        settings = settings or {}
        if not isinstance(settings, dict):
            raise DefectsFileError(f"{path}: {name}'s settings must be a mapping")
        unknown = set(settings) - known
        if unknown:
            raise DefectsFileError(f"{path}: unknown key(s) for {name}: {sorted(unknown)}; expected {sorted(known)}")
        defects[str(name)] = settings
    doped, thermo = data.get("doped"), None
    if doped is not None:
        if not isinstance(doped, dict) or "thermodynamics" not in doped:
            raise DefectsFileError(f"{path}: 'doped' needs at least 'thermodynamics', the DefectThermodynamics JSON")
        unknown = set(doped) - DOPED_KEYS
        if unknown:
            raise DefectsFileError(f"{path}: unknown key(s) under 'doped': {sorted(unknown)}")
        fixed = doped.get("fixed_concentrations")
        if fixed is not None:
            try:  # YAML reads 1e17 as a string, so float() rather than a type check
                doped = {**doped, "fixed_concentrations": {str(name): float(value) for name, value in fixed.items()}}
            except (AttributeError, TypeError, ValueError):
                raise DefectsFileError(
                    f"{path}: 'fixed_concentrations' under 'doped' maps doped's defect names to concentrations "
                    f"in cm^-3 (v_Cd: 1e17), got {fixed!r}") from None
        from . import from_doped

        thermo = from_doped._load_thermodynamics(path.parent / str(doped["thermodynamics"]))
        strangers = sorted(set(doped.get("fixed_concentrations") or {}) - set(thermo.defect_names))
        if strangers:
            raise DefectsFileError(
                f"{path}: 'fixed_concentrations' under 'doped' names {', '.join(strangers)}, not in the "
                f"DefectThermodynamics; it has {', '.join(thermo.defect_names)}")
    dark_fermi_level = None if data.get("dark_fermi_level") is None else float(data["dark_fermi_level"])
    return DefectsFile(path=path, defects=defects, dark_fermi_level=dark_fermi_level, doped=doped, thermo=thermo,
                       extra={key: data[key] for key in top_level_keys if key in data})


def _order(key: str) -> tuple:
    """The top-level keys in the order the error message has always listed them."""
    return (["defects", "dark_fermi_level", "doped"].index(key) if key in TOP_LEVEL_KEYS else 3, key)
