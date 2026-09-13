# Pitfalls actually hit while developing this package

Moved here from `docs/tutorial.md` so it can be linked directly from the
README without pulling in the whole tutorial. Real problems.

## Which VASP binary to run is not a property of the k-mesh

**`vasp_gam` is not the right binary merely because the k-mesh is
Gamma-only.** That inference is the natural one, it is what a submission
script tends to encode, and it is wrong for heavy elements.

`LZORA` — VASP 6.6.0's scalar-relativistic chemical shieldings, which
`spec nmr setup` turns on automatically for any species with **Z ≥ 37**
(`inputs.HEAVY_ELEMENT_Z_THRESHOLD`) — **requires `vasp_std` even at a
single Gamma point.** VASP's own `LZORA` page states the requirement
flatly: *"The tag requires use of vasp_std."* (The usual explanation is
that `vasp_gam` is the build specialised to real wavefunctions at Gamma
while ZORA needs complex arithmetic; the wiki states the requirement
without giving the reason, so treat the mechanism as the likely one and
the requirement as the fact.) Either way it is **a VASP constraint, not
a choice this package makes** — nothing here can relax it.

Which elements: Z ≥ 37 is Rb and heavier, so **Cd (48), Te (52), Nb
(41)** — and this package's own CdTe target — are affected. **Iron is
not**: Z = 26, comfortably below, so an Fe calculation still gets
`vasp_gam` at Gamma. Worth stating because "heavy element" invites the
wrong mental list, and NFPP (Na, Fe, P, O) contains nothing above the
threshold.

**The manifest is the source of truth, not the KPOINTS file.** Every
`spec nmr setup` writes both:

```yaml
provenance:
  vasp_binary: vasp_std
  vasp_binary_reason: "LZORA is set, which 'requires use of vasp_std'
    (VASP wiki), so a single Gamma point does not qualify for vasp_gam here"
```

Read those two fields in a submission script rather than deriving the
binary from the k-mesh. `vasp_binary_reason` exists precisely so that an
unexpected `vasp_std` on a Gamma-only cell can be explained where it is
found, at submission time, instead of being re-derived from the tag
table on a Friday afternoon. (`LSOSHIFT`, the spin-orbit contribution to
a shielding, similarly requires `vasp_ncl`.)

**The trade-off, if `vasp_gam` really is wanted:**
`nmr_shielding_incar(relativistic="none")` (or `--incar LZORA=False`)
restores exactly the pre-6.6.0 inputs, and with them the `vasp_gam`
dispatch — at the cost of the scalar-relativistic corrections. For light
elements that is a fair trade. **For Cd and Te it is not**: the NMR
shielding of a heavy nucleus depends on those corrections, which is the
whole reason the threshold exists. Use it to reproduce an
already-published calculation that predates 6.6.0, not to make a job
script simpler.

## DFPT Born charges on a charged supercell

`LEPSILON` with a charged defect supercell relies on a compensating
jellium background whose interaction with the lattice response is not
well defined, so the Born effective charges it returns are **not the
physical ones** — and they look perfectly reasonable. Compute IR/Raman
intensities on the neutral defect (or the pristine cell) and state the
approximation.

This was documented and unenforceable for most of the package's life,
because nothing here knew a supercell's charge state. Driving setup from
a `doped` `DefectEntry` supplies it, and `spec ir setup --from-json ...`
now **refuses** a charged entry (`--allow-charged` overrides) — see
[`docs/doped_integration.md`](doped_integration.md). On the plain
`--structure` route the charge is still unknown and still uncheckable.

## What surprises people in production

In roughly the order they tend to bite:

- **`NCORE` must be `1` for LEPSILON/PEAD calculations** (IR's Born
  charges, Raman's dielectric finite differences). VASP's linear-response
  machinery for these specific calculation types doesn't support VASP's
  usual band/orbital parallelisation the normal way — leave `NCORE`
  (or `NPAR`) at VASP's default there, and only add it back for
  everything else via `--incar NCORE=4` (or whatever suits your
  machine).
- **Over-parallelising makes the SCF diverge, not just run out of
  memory.** Too many MPI ranks per k-point/band for a given cell size is
  a real, observed failure mode that looks like a physics problem
  (oscillating/non-converging electronic steps) but is a parallelisation
  one — if a calculation that should be routine refuses to converge, try
  fewer cores before touching `EDIFF`/`ALGO`/mixing parameters.
- **Under-converged `NBANDS` silently empties a spectrum, not just makes
  it noisier.** A real, observed case: an XAS (ICORELEVEL=2) calculation
  left at VASP's ground-state-default `NBANDS` produced a spectrum that
  was 998/1000 exactly zero — an absorption spectrum literally *is* the
  matrix element into empty conduction-band states, so too few of them
  means almost no spectrum at all, not a "close enough" approximation of
  the right one. `spec xas setup`/`spec optical setup`/`spec
  photoemission setup` all default `NBANDS` generously for exactly this
  reason (`vasp_electrons.resolve_nbands`) — check the value with
  `--verbose` rather than assuming VASP's own default is fine here.
- **Semi-core POTCARs can silently dominate a photoemission spectrum.**
  A `_pv`/`_sv` POTCAR's semi-core states (e.g. Fe 3p) can have an
  enormous photoionisation cross-section and swamp the whole spectrum
  even though they're occupied and physically uninteresting for a
  valence-band comparison — `occupied_only=True` (the default) doesn't
  catch this (they *are* occupied, just implausibly deep). If the
  dominant peak in a photoemission spectrum looks suspiciously deep and
  narrow, check `--include-unoccupied`/an explicit `--xmin`/`--xmax`
  before trusting it (`spec photoemission parse --xmin ...`).
- **Phonopy's native unit is THz, not cm⁻¹.** Every function in this
  package that returns frequencies converts to cm⁻¹ before handing them
  back (`phonons.THZ_TO_CM1`) — but if you're working with Phonopy
  objects directly (outside this package's own API), a frequency array
  that looks suspiciously small for a solid's phonon spectrum is very
  likely still in THz. `phonons._warn_if_looks_like_thz`'s docstring has
  the full reasoning and a real, previously-hit failure mode from mixing
  the two.

See [`tutorial.md`](tutorial.md) section 5 ("Adapting this to your own
material") for what else changes when moving off CdTe, and
[`design.md`](design.md)/[`techniques.md`](techniques.md) for the
architectural reasoning behind several of the fixes above (e.g. why
`resolve_nbands` exists, why a Gamma-only k-mesh is rejected outright for
`optical`/`photoemission`).
