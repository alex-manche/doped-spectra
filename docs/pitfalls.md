# Pitfalls actually hit while developing this package

Moved here from `docs/tutorial.md` so it can be linked directly from the
README without pulling in the whole tutorial. Real problems, in the order
they tend to bite:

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
