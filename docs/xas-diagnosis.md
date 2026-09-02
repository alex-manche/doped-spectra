# XAS diagnosis: why the SCH spectrum comes out empty

Status: **diagnostic only, no production code changed**. This documents
VASP-wiki/tutorial research done to explain why `xas.py`'s supercell
core-hole (SCH) spectrum on the real `tests/data/CdTe_bulk_XAS_TeK_OUTCAR`
fixture is 998/1000 exactly zero (the other 2 points ~5e-9, numerical
noise) even after raising `NBANDS` to 864 and moving to a 2x2x2 k-mesh.
See `scripts/xas_diagnostics/` for the primitive-cell test matrix this
research motivates.

## Sources

Fetched directly against the current (2026) VASP wiki/tutorial site, not
recalled from training data:

- [`ICORELEVEL`](https://vasp.at/wiki/ICORELEVEL)
- [`CH_LSPEC`](https://www.vasp.at/wiki/index.php/CH_LSPEC)
- [`CH_SIGMA`](https://vasp.at/wiki/CH_SIGMA)
- [`CH_NEDOS`](https://www.vasp.at/wiki/index.php/CH_NEDOS)
- [`Supercell core-hole calculations`](https://www.vasp.at/wiki/index.php/Supercell_core-hole_calculations) (the tutorial page, MgO K-edge example)
- [`Supercell core-hole theory`](https://vasp.at/wiki/Supercell_core-hole_theory) (the formula)
- [`XANES in Diamond`](https://www.vasp.at/wiki/index.php/XANES_in_Diamond) (worked example, C K-edge)
- [`Part 1: X-ray absorption spectrum of LiCl`](https://www.vasp.at/tutorials/latest/xas/part1/) (current official tutorial, Cl K-edge, with real convergence-tested INCARs and a `py4vasp` post-processing notebook)

## Direct confirmation against the real fixture already in this repo

Before getting to the wiki research: the exact mechanism below is not
just plausible from reading VASP's documentation, it is **directly
visible in `tests/data/CdTe_bulk_XAS_TeK_OUTCAR`**, already in this
repository, no new VASP run needed:

```bash
awk '/frequency dependent IMAGINARY DIELECTRIC FUNCTION/{flag=1; next}
     /^ *$/{if (flag) exit}
     flag' tests/data/CdTe_bulk_XAS_TeK_OUTCAR | tail -n +3 > /tmp/spectrum.txt
wc -l /tmp/spectrum.txt                                                  # 1000
awk '{s=$2+$3+$4+$5+$6+$7; if (s!=0) print NR, $0}' /tmp/spectrum.txt    # which rows are non-zero
```

Result: the grid runs from **28459.17 eV to 31644.63 eV** — a span of
**3185.5 eV over 1000 points, i.e. ~3.19 eV per grid point** — and only
rows **994 and 995** (out of 1000) have any non-zero value at all
(~1.9e-9 and ~2.9e-9), sitting at 31625.50 and 31628.69 eV, right at the
very top of the range. This is exactly the mechanism point 1-2 below
predicts: the grid's span is set by the *computed* eigenvalue range (not
by anything related to the physically interesting ~50 eV near-edge
window), the real Te K edge sits right at the very top of that range,
and a 3.19 eV/point resolution is nowhere near fine enough to resolve
~50 eV of near-edge structure -- there is room for at most ~16 grid
points across that whole window, and apparently only 2 of `CH_NEDOS`'s
1000 points land on any transition weight at all with the tags that
produced this fixture.

This also reveals a second, compounding problem, not just the grid
resolution: the *highest* energy this particular run's `NBANDS` actually
reaches is only ~19 eV above the apparent edge onset (31644.6 vs.
~31625-31628) -- **not** the ~50 eV window needed to compare against a
real XANES spectrum. So `NBANDS` may need to go even higher than 864 to
reach a useful window above threshold, at the same time as `CH_NEDOS`
needs to go up by roughly two orders of magnitude to resolve it once
it's there -- fixing only one of the two would still leave a
mostly-empty or badly under-resolved spectrum. (This single data point
can't rule out that the true edge/absorption onset is somewhat lower
than 31625 eV with intensity too small to show at this resolution to see
-- exactly the ambiguity the diagnostic script's `CH_NEDOS` sweep is
built to resolve.)

## What's confirmed (VASP wiki/tutorial research)

**1. The SCH spectrum is a sum of delta functions at `ω = ε_ck - ε_core`,
binned onto a fixed `CH_NEDOS`-point grid.** The theory page gives the
formula directly:

> ε₂(ω) ∝ Σ_{c,k} δ(ε_ck - ε_core - ω) · |M^core→ck|²

`ε_core` is one fixed number (the absorber's own core-level eigenvalue,
deeply negative). `ε_ck` ranges over every *computed* conduction-band
state up to `NBANDS`. So the grid's implicit span (lowest ω to highest ω)
is set directly by the spread of computed band eigenvalues -- **not** by
anything related to how wide the physically interesting near-edge
structure actually is. `CH_NEDOS` divides *that whole span* into a fixed
number of points, wherever it ends up.

**2. `NBANDS` controls how far above threshold the grid extends, and
plane-wave/PAW bands keep climbing roughly quadratically once you ask for
more of them.** The Diamond tutorial states this directly: "the required
number of bands depends on the number of electrons in the system **and
the energy range**", and warns that a larger supercell "requires an
adjustment of the NBANDS variable" for the same reason. Put the two facts
from (1) and (2) together and the mechanism is direct: **raising `NBANDS`
without also raising `CH_NEDOS` stretches the same fixed number of grid
points over a wider energy span, making the resolution *worse*, not
better.** Going from `NBANDS=346` to `NBANDS=864` (per the bug this
project already fixed for the too-few-empty-bands problem) plausibly made
this specific symptom *worse*, not better -- consistent with the spectrum
still being empty after that fix, not almost-fixed.

**3. This is a much bigger problem for a K-edge at 31.6 keV than for the
edges in every official example.** MgO Mg K-edge (~1305 eV), diamond C
K-edge (~284 eV), LiCl Cl K-edge (~2822 eV) are all one to two orders of
magnitude shallower than Te K (~31.6 keV). The near-edge structure width
that actually matters is still only ~50 eV in all four cases (this
project's own docstring already cites that number, and the LiCl notebook
literally plots a final window of `[-3, 8]` eV around the aligned edge) --
but the ratio (useful window) / (`ε_core`, and hence the rough scale of
the grid `CH_NEDOS` has to cover) is far worse for Te K than for any tag
default tuned against a shallow-edge example.

**4. The current official tutorial (2026) uses `CH_NEDOS=5000`, not the
default 1000** -- for a shallower edge (Cl K, 2822 eV) than ours. This
project's `inputs.xas_sch_incar` currently leaves `CH_NEDOS` at VASP's own
default (1000), reasoning at the time that "VASP's own stated default" was
good enough -- checked directly now against a real, current worked
example and it evidently isn't, even at a shallower edge than Te K.

**5. `CH_AMPLIFICATION` scales with supercell size, and this project
never sets it.** The LiCl tutorial's INCARs use `CH_AMPLIFICATION` = 8,
27, 64 for 2x2x2 (16 atoms), 3x3x3 (54 atoms), 4x4x4 (128 atoms)
supercells -- exactly `N_cells` (2³, 3³, 4³). `xas_sch_incar` leaves this
at VASP's default (1.0) unconditionally, which the wiki text itself calls
optional ("not important... can rescale a posteriori instead"), so this
is very unlikely to be *the* cause of an all-zero spectrum (it's a
uniform intensity multiplier, it can't turn real structure into exact
zero) -- but it is a real, separate gap worth fixing regardless.

**6. `CH_SIGMA`'s wiki-recommended value (≤0.001 eV, broaden yourself in
post-processing) contradicts every official tutorial's own INCAR (all use
0.3, matching this project's current default).** Noted as an open
tension, not resolved here -- see "Not confirmed" below.

**7. A real, separate landmine, not (as far as this diagnosis can tell)
the cause here but worth fixing regardless: OUTCAR/`vaspout.h5` and
`vasprun.xml` report the SCH spectrum's energy axis on *different*
conventions.** Per the `CH_LSPEC` page: energies are "with respect to the
energy levels of the core electron of interest" in OUTCAR/`vaspout.h5`,
but "with respect to the highest occupied bands (without the core hole)"
in `vasprun.xml`. This project only ever parses OUTCAR
(`dielectric.read_frequency_dependent_dielectric_function`, via
pymatgen's `Outcar.read_freq_dielectric`), so this specific landmine isn't
currently live -- but it means nobody should ever "simplify" this parser
to use `vasprun.xml` instead without re-deriving the ~31.6 keV offset by
hand. Worth a one-line warning comment in `xas.py` regardless of what this
diagnosis concludes.

**8. The official tutorial's own post-processing uses `py4vasp`
(VASP's own Python package, reading `vaspout.h5`), not a hand-rolled
OUTCAR parser** -- `sc.dielectric_function.plot("Im(XAS)")`. This project
uses pymatgen's OUTCAR parser instead. Both should read the *same*
underlying data (OUTCAR and `vaspout.h5` are two serialisations of the
same run), so this is very unlikely to explain an all-zero spectrum by
itself -- flagged as a lower-priority alternative worth trying only if
the `CH_NEDOS`/`NBANDS` fix below doesn't fully resolve it, since it would
also decouple "is this a parsing problem" from "is this a VASP output
problem" cleanly.

## Not confirmed

- **No exact formula for the grid's numeric min/max was found written
  down anywhere** in the wiki text (checked `ICORELEVEL`, `CH_NEDOS`,
  `CH_LSPEC`, the tutorial, and the theory page directly) -- but the
  *behaviour* itself is no longer a hypothesis: see "Direct confirmation"
  above, which shows the actual span (28459-31645 eV, ~3.19 eV/point) in
  the real fixture already in this repo. What's still open is only the
  precise *rule* (does the span start at `ε_core` itself, at the lowest
  occupied band, or somewhere else? does the top track `NBANDS`'s highest
  eigenvalue exactly, or something derived from it?) -- the diagnostic
  script's `CH_NEDOS`/`NBANDS` sweep is built to pin that rule down by
  checking whether the grid's step size scales the way each hypothesis
  predicts when one tag changes and not the other.
- **Whether `CH_SIGMA=0.3` (every tutorial's actual value) or `≤0.001`
  (the wiki's stated recommendation) is right for *this* pipeline.** This
  project reads VASP's own already-broadened OUTCAR column directly (no
  separate post-processing broadening step) -- the `≤0.001`
  recommendation is explicitly for people who intend to re-broaden
  themselves afterwards, which is not what `xas.py` does. Using `0.3`
  (matching every tutorial's actual choice, not just its adjacent prose)
  is probably right for how this project actually consumes the column,
  but this is a judgement call, not a confirmed fact -- variant `06` in
  the diagnostic script checks this directly against the same `CH_NEDOS`.
- **Isotropic averaging convention** (`(xx+yy+zz)/3` for a cubic
  absorber environment): still not re-confirmed against `py4vasp`'s
  `"Im(XAS)"` selection internals -- this diagnosis did not resolve
  whether that label does anything beyond what this project's
  `dielectric.isotropic_average` already does. Not believed to be the
  cause of exact zeros (a wrong linear combination would give a wrong
  *value*, not a systematically empty spectrum) but not independently
  checked either.
- **6.6.1+ changelog** was not checked (this module's own docstring
  already flags this; unchanged by this diagnosis).

## Is the SCH approach itself wrong?

**No** -- on everything found here, `ICORELEVEL=2`/SCH is still VASP's
own current (2026), actively-maintained, recommended route for a
supercell XAS spectrum (a whole new official multi-part tutorial exists
for it), and nothing suggests VASP 6.6 moved the spectrum somewhere else
or requires an undocumented extra tag to produce it at all. What this
diagnosis does suggest is **structurally wrong** is this project's
specific *parametrisation* for a deep K-edge:

1. `CH_NEDOS` left at VASP's default (1000) is very unlikely to ever be
   enough for a 31.6 keV edge, even before touching `NBANDS` -- every
   real official example for a *shallower* edge already uses more.
2. `resolve_nbands`'s "generously large, doubled/tripled NELECT/2"
   heuristic (`vasp_electrons.NBANDS_MULTIPLIER`, shared with `optical.py`
   /`photoemission.py`) is very likely the **wrong model for XAS
   specifically**: LOPTICS/PDOS need many empty bands because their
   whole spectrum lives in that occupied-to-empty energy range; SCH's
   *useful* energy range is a fixed ~50 eV window above threshold
   regardless of system size, so "generous" `NBANDS` only stretches
   `CH_NEDOS`'s fixed grid across a much wider (and largely irrelevant)
   span. Sharing one heuristic across all three techniques was reasonable
   when it was written and nothing had contradicted it yet -- it looks
   wrong now, specifically for XAS.

Neither of these is "abandon the supercell method" -- they're "this
project's chosen defaults for `CH_NEDOS`/`NBANDS` need to be revisited for
deep edges", which is exactly the kind of thing the diagnostic script
below is built to pin down with real VASP output before touching
`inputs.xas_sch_incar`/`vasp_electrons.resolve_nbands`.
