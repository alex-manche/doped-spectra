# Using a `doped` `DefectEntry` instead of typing coordinates

This is a **shortcut, not a requirement**. Every `generate_*_calculation`
in this package still takes a plain `Structure` and, where it needs them,
plain `defect_frac_coords` — someone with a CONTCAR and no `doped`
install keeps working exactly as before, and nothing in the existing
modules imports `doped`.

## The command this replaces

```bash
# before: the coordinate is typed by hand, though doped already knows it
spec nmr setup --structure CONTCAR --defect-frac-coords 0.5 0.5 0.5 --output-dir nmr/

# after
spec list --from-json defects.json           # what can I pass?
spec nmr setup --from-json defects.json --defect-entry v_Cd_0 --output-dir nmr/
```

`sc_defect_frac_coords` on a `DefectEntry` is *exactly* the triple typed
after `--defect-frac-coords`, so the substitution is direct. The entry
also supplies the structure, the bulk reference, the charge state, and
the name that `format_defect_name` turns into a figure label.

Both routes coexist. Give **both** `--from-json` and `--structure` to
take a relaxed CONTCAR while keeping the entry's coordinates, charge and
name — which is what you want whenever the entry came out of
`DefectsGenerator` rather than out of parsed calculations, since
`defect_supercell` is the *unrelaxed* cell in that case.

## Site indexing: checked, not assumed

The obvious risk is that `doped`'s site ordering and
`Structure.from_file(CONTCAR)`'s differ, which would silently invalidate
every site index in a distance-to-defect plot. Checked against **doped
3.2.1**, generating `v_Cd`, `v_Te`, `Te_Cd` and two interstitials in
CdTe, writing each `defect_supercell` to a POSCAR and reading it back:

- **site order round-trips intact** — species sequence and fractional
  coordinates identical — including for interstitials, the case most
  likely to append a site out of order;
- `defect_supercell` is already **grouped by species**, so it is in a
  shape POSCAR/POTCAR pairing can use.

So there is no index remapping, because none is needed. Two real
differences *are* handled:

| | `defect_supercell` | `bulk_supercell` | `Structure.from_file(CONTCAR)` |
|---|---|---|---|
| species type | `Element` (`Cd`) | **`Species` (`Cd2+`)** | `Element` (`Cd`) |

`bulk_supercell` comes back oxidation-state-decorated, so a bulk
reference taken straight from `doped` compares unequal, species by
species, to the same structure loaded from disk.
`from_doped.defect_context` strips them, which is why `bulk_structure`
is not simply `entry.bulk_supercell`.

The second difference is relaxed-vs-unrelaxed coordinates, above: site
*order* survives a VASP relaxation, so indices still line up, but
distances do not.

## What the charge state unlocks

`inputs.born_charges_incar` has documented since the beginning that DFPT
on a *charged* supercell is delicate — the compensating jellium
background's interaction with the lattice response is not well defined,
so the Born charges it returns are not the physical ones. Nothing could
enforce it, because nothing in this package knew the charge state.

A `DefectEntry` does, so `spec ir setup --from-json ... --defect-entry
v_Cd_-2` now **refuses**, and so does `raman` (same LEPSILON/LPEAD
response). It raises rather than warns: the affected quantities come
back as plausible numbers, so a warning would be attached to a result
that looks fine. `--allow-charged` overrides it.

Techniques that are unaffected are deliberately *not* guarded — an NMR
shielding is a property of the converged density and is fine on a
charged cell. Guarding everything would be as wrong as guarding nothing.

## Where `doped` already does something — use `doped`

Three overlaps were checked so they are documented rather than
duplicated.

**`DefectEntry.get_eigenvalue_analysis` vs `photoemission.py`.** Not
redundant: doped reports **single-particle eigenvalues**, their orbital
character and localisation (via `pydefect`), which answers "which states
exist and how localised are they". This package computes a **spectrum** —
a projected DOS weighted by photoionisation cross-sections for a given
photon source — which answers "what would an instrument measure". Use
doped's for the level diagram, this one for the spectrum. Neither is
reimplemented here.

**`DefectEntry.is_shallow`.** A perturbed-host state is delocalised, so
the strongly local signatures this package looks for — a dimer stretch,
a core-level shift on one atom — are not expected to be large.
`from_doped` surfaces it as a warning when the entry carries the
`pydefect` analysis needed to read it, and reports `None` rather than
`False` when it does not: "not determined" and "not shallow" are
different statements.

**`DefectEntry.plot_site_displacements` vs `geometry.distance_table`.**
Their distance conventions **differ by default**: doped's takes
`relaxed_distances=False`, i.e. distances in the *unrelaxed* structure,
while `distance_table` uses whatever structure it is handed — the
relaxed one, in this package's workflows. Comparing the two plots
x-axis to x-axis without passing `relaxed_distances=True` compares
different quantities.

## API

```python
from doped_spectra.from_doped import (
    load_defect_entries,   # a doped JSON -> {name: DefectEntry}
    defect_context,        # DefectEntry -> DefectContext (plain types)
    for_calculation,       # DefectEntry + any generate_* -> the calculation
    summarise_entries,     # the rows behind `spec list`
)
```

`for_calculation` inspects the target function's signature and passes
only what it accepts — `defect_frac_coords` reaches
`generate_xas_calculation` and is correctly *not* passed to
`generate_nmr_calculation`, which does not take it (NMR uses the
coordinates at parse time). Anything you pass explicitly wins, so the
adapter fills gaps and never overrides a deliberate choice.
