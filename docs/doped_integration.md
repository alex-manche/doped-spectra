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
that looks fine. `--allow-charged` overrides it — that refusal and no
other: an entry refused for two reasons (charged *and* parsed from a
hybrid, say) lists both, and needs `--allow-charged --allow-mixed-theory`.
Before this change `--allow-charged` alone waved such an entry through.

Techniques that are unaffected are deliberately *not* guarded — an NMR
shielding is a property of the converged density and is fine on a
charged cell. Guarding everything would be as wrong as guarding nothing.

The refusal is a **setup**-side guard, and it is not the end of the story
— so it no longer reads like one. For IR it now spells out the way
forward: set up with `--allow-charged` and run only the displacements,
take the Born charges from a donor (this cell's own POSCAR, `NELECT` at
the neutral count, single-point LEPSILON, no relaxation), and parse with
`spec ir parse --born-from`. See
[`pitfalls.md`](pitfalls.md#charged-cell-ir-what-you-can-still-do) for
what that does and does not buy you.

The two techniques share a reason and no longer share advice, which is the
point: Raman's refusal says explicitly that IR's way out does **not**
transfer. Raman intensities come from dε/dQ, so which cell gets displaced
is decided at setup — there is no parse-time flag that could rescue it,
and offering one would be a wrong answer.

The parse half also has a guard of its own that needs no `DefectEntry` at
all — the acoustic sum rule on the Born charges, which lands near the
cell's net charge rather than zero when LEPSILON ran on a charged cell.

## What the corrections unlock — and what they do not

A parsed, charge-corrected `DefectEntry` carries two dicts.
`corrections` is a flat `{method: energy_eV}` holding the **total**
finite-size correction, `E_Madelung + q·C`. That is the wrong quantity
for a spectrum and it cannot be un-summed, so `doped_spectra.charge`
never reads it.

`corrections_metadata` keeps the two terms apart, and the alignment
constant `C` is in there: `mean_alignments` for FNV
(`pymatgen.analysis.defects.corrections.freysoldt` builds it as the mean
over axes and *then* multiplies by `q`), `average_potential_diff` on the
`pydefect_ExtendedFnvCorrection` object for Kumagai's eFNV. That is what
`charge.potential_alignment_from_entry` reads, and what
`spec xps parse --alignment-from-entry` reaches.

Neither dict is populated routinely. `doped` fills them only when the
entry came from **parsed calculations**, its **charge state is non-zero**
(no finite-size correction is applied to a neutral defect at all), a
**dielectric constant** was supplied, and the LOCPOTs or OUTCARs the
correction needs were present. An entry from `DefectsGenerator` has
neither. So an empty `corrections_metadata` is the normal case, not an
anomaly, and the error message says so.

One trap worth naming: doped writes an error estimate alongside each
correction, under the same key plus `_error`. A reader that raises on
every unrecognised key — which is the right instinct, since a new doped
correction method must not be silently ignored — has to skip those first,
or it fires on almost every genuinely corrected entry.

## What the source calculation's INCAR unlocks

The same INCAR that supplies `ISPIN`/`MAGMOM`/`LDAU*`/`ENCUT` also says
which *functional* produced the structure, and that turns a second caveat
into a guard: `nmr` (shielding), `ir` and `raman` are **refused** on an
entry parsed from a hybrid calculation, with `--allow-mixed-theory` as the
override. See [`pitfalls.md`](pitfalls.md#a-hybrid-structure-probed-by-a-semilocal-route)
for which routes are affected, which are deliberately not, and why the
reverse direction is only a warning.

Both guards share a blind spot worth stating once: they read
`calculation_metadata["run_metadata"]["defect_incar"]`, which `doped`
populates only for entries parsed from finished output. A generated entry
has no INCAR and the `--structure` route has no entry, so neither the
charge nor the functional is knowable there.



An entry parsed from finished output carries the INCAR that produced it,
at `calculation_metadata["run_metadata"]["defect_incar"]`. Two things
follow.

### Propagation: don't regenerate what the source already decided

The same principle already applied to the POTCAR. This package's INCARs
carry only what a *technique* needs plus a numerics base —
`inputs._BASE` sets no `ISPIN`, no `MAGMOM`, no `LDAU*`, no `ENCUT` —
because nothing here could previously know the system's electronic
structure. On the `doped` route these are now inherited, **below** any
`--incar` override:

| Tag | Why it travels |
|---|---|
| `GGA`, `METAGGA` | The functional. Absent, VASP takes the POTCAR's own (PBE), so a PBEsol or r²SCAN source would be probed at another functional than its structure was relaxed at. A meta-GGA is carried with a warning: no route here has been run at one, and VASP's DFPT (`LEPSILON`) may not accept it |
| `ISPIN` | Absent, VASP silently uses 1 — a different electronic structure, not a coarser one |
| `MAGMOM` | Selects which magnetic state the SCF converges to |
| `NUPDOWN` | A fixed total moment is a constraint on the state |
| `ENCUT` | Left unset VASP takes the POTCAR's `ENMAX` |
| `LDAU`, `LDAUTYPE`, `LDAUL`, `LDAUU`, `LDAUJ` | +U changes the electronic structure outright |
| `LMAXMIX` | VASP ties it to the `LDAU` block (4 for *d*, 6 for *f*) |

And what deliberately does **not**, because a static property
calculation is not the relaxation that produced the structure:

- **relaxation control** (`IBRION`, `NSW`, `ISIF`, `EDIFFG`, `POTIM`) —
  meaningless here, and each technique sets its own;
- **numerics this package chooses per technique** (`EDIFF`, `NELM`,
  `PREC`, `ALGO`, `LREAL`, mixing) — NMR uses `EDIFF=1e-8`, tighter than
  a relaxation's;
- **smearing** (`ISMEAR`, `SIGMA`) — a relaxation's `ISMEAR=-5` is wrong
  for several of these;
- **output flags** (`LWAVE`, `LCHARG`, `LORBIT`, `NEDOS`, `LDAUPRINT`);
- **parallelisation** (`NCORE`, `NPAR`, `KPAR`) — machine-specific, and
  `NCORE` is forced to 1 on the PEAD/LEPSILON routes.

**`NELECT` is in neither list**: it is not a preference to carry or drop,
it is the charge state, in the only form VASP reads. It used to be listed
as "not propagated" — and nothing else wrote it, so every calculation set
up from a charged entry ran at the **neutral** electron count, a different
defect, with nothing in the output to say so. It is now resolved for every
calculation of the entry's own cell, in this order:

1. an explicit `--incar NELECT=...` wins (it is how the IR Born donor is
   run at the neutral count on purpose); with `--potcar`, a value that
   disagrees with neutral(POTCAR) − q warns;
2. the source calculation's own `NELECT`, if the cell is the same one —
   with `--potcar` it is checked against neutral(POTCAR) − q, and a
   mismatch is **refused**: it means the source ran at another charge
   state than its entry claims (e.g. a charged state run with the neutral
   count), so its structure and energy describe another defect;
3. neutral(POTCAR) − q, when `--potcar` is given;
4. otherwise a neutral cell keeps VASP's default count and a **charged
   one is refused** — pass `--potcar` or `--incar NELECT=...`.

Where the number came from is recorded under `electron_count` in
`doped_provenance.yaml`. For the core-hole routes (`spec xas`, `spec xps
--method final_state`) this `NELECT` is the *ground-state* count: the
core-hole count is derived from it (+CLZ for XCH, unchanged for FCH), see
[`pitfalls.md`](pitfalls.md#electron-count-and-fixed-moment).

**`NUPDOWN` is carried, and checked.** A fixed moment has to be reachable
with whole electrons, so a `NUPDOWN` whose parity differs from the
`NELECT` it ends up with is refused (VASP would leave half an electron in
each spin channel and run). And because `doped` writes `NUPDOWN` = 0 or 1
from the electron-count parity — right for a non-magnetic host, wrong for
a ferromagnet, where it pins the total moment near zero and can quench the
local moments — an inherited `NUPDOWN` far from the inherited `MAGMOM`
total **warns**: the source calculation itself may describe a collapsed
magnetic state.

`LDAUPRINT` is not inherited but **set to 0** wherever +U is on, unless
you pass it with `--incar`. At `LDAUPRINT = 2` VASP prints the occupation
matrix of every +U atom at every electronic step: a 208-atom DFT+U
supercell wrote 15 million lines (2.2 GB) of OUTCAR in 66 ionic steps.

Two cases warn rather than guess. A **hybrid-functional** source
(`LHFCALC`/`HFSCREEN`/`AEXX`) is neither carried nor silently dropped:
`LCHIMAG`'s GIPAW linear response is a semilocal implementation and
`LEPSILON` is not compatible with hybrids at all, so the inputs written
here are not at the source's level of theory and you should decide that
deliberately. A **`MAGMOM` whose length does not match the target
structure** is dropped while `ISPIN` is kept — a moment list for another
cell is a different magnetic state, not a coarser input — and says so
loudly, because keeping neither would reintroduce the silent
non-spin-polarised run.

Every setup on this route writes **`doped_provenance.yaml`** beside the
technique manifest, listing what was inherited (with the reason), what
was not (with the reason), what was set for the entry
(`set_for_this_entry`: `LDAUPRINT`, with the value it replaced), and the
`electron_count`. It is a sidecar rather than a manifest field because
the file route cannot produce it, and the adapter must not force seven
modules to grow a key.

### The setup-time magnetism guard

`nmr_validity` refuses `LCHIMAG` on a magnetic system by reading a
**finished OUTCAR**, so it cannot help before the run. With the source
INCAR available it can: `ISPIN=2` with non-zero `MAGMOM` means magnetic
*on the source calculation's own authority*, and `spec nmr setup`
refuses.

**No element list is consulted, deliberately.** "Contains Fe, therefore
magnetic" is wrong often enough to be dangerous — low-spin Fe(II) is
diamagnetic, as is plenty of d-block chemistry in a strong field. What is
decidable is narrower and firmer: what the calculation that produced this
structure was told to do. `ISPIN=2` with an all-zero `MAGMOM` is read as
non-magnetic, since that is how a deliberate non-magnetic check is run;
`ISPIN=2` with no `MAGMOM` at all is `unknown`, not magnetic, unless the
electron count decides it: a fixed net moment (`NUPDOWN` other than 0)
or an odd `NELECT` is at least one unpaired electron, so magnetic.
(`NUPDOWN = 0` decides nothing: an antiferromagnet has it too.)

Only the shielding route is refused — the EFG is a ground-state
charge-density property and is fine on a magnet, and hyperfine *requires*
one. With no source INCAR the guard degrades to a warning that names what
it cannot determine.

`--allow-magnetic` skips this entry-level check, but note it does not by
itself produce a shielding run on a magnetic cell:
`inputs.nmr_shielding_incar` independently refuses `ISPIN=2` with
`LCHIMAG`, and `ISPIN=2` is now inherited. The coherent combination is
`--allow-magnetic --incar ISPIN=1` — deliberately asking for the
non-spin-polarised orbital term. (That existing guard had never been able
to fire on this route before, because `ISPIN` was never set.)

`ISPIN=1` also drops an inherited `NUPDOWN` (with no spin channels a fixed
moment means nothing; one typed with `--incar` is kept), and an odd
`NELECT` at `ISPIN=1` is refused: the odd electron would sit in a
half-filled band. Such a defect is paramagnetic, and its NMR is the
contact-shift route (`--calc-type hyperfine`), not LCHIMAG.

### The k-mesh and the POTCAR

The entry also records the source calculation's `KPOINTS`
(`run_metadata["defect_kpoints"]`) and its POTCARs
(`run_metadata["defect_potcar_symbols"]`, each one's TITEL).

- **k-mesh.** For IR, Raman, NMR, XPS and VASP XAS, an untyped `--kpoints`
  is the source's own automatic mesh (Gamma-centred or Monkhorst-Pack);
  before, it was Gamma-only whatever the source used, which on the group's
  Li2NiO3 entries (2x2x2) changed the calculation without a word. A typed
  `--kpoints` wins, and the record says what it replaced. Optical,
  photoemission and TAS still ask for the mesh, on purpose: their spectra
  converge far more slowly with k than the source's total energy did.
  Where it came from goes to `doped_provenance.yaml` (`kpoints`) and to
  the console.
- **POTCAR.** A `--potcar` whose TITEL for an element differs from the
  source's (another variant, or another date of the same one) is
  **refused**: another pseudopotential is another energy surface, so the
  entry's relaxed structure is not its minimum. Variants with the same
  ZVAL (Ni 06Sep2000 and Ni 02Aug2007) pass the NELECT check, so nothing
  else would notice. `--allow-potcar-mismatch` proceeds, recorded under
  `potcar` in `doped_provenance.yaml`.

A backend that writes no INCAR (FEFF, GPAW) records that none of the
source's INCAR tags is used, rather than listing them as inherited.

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
