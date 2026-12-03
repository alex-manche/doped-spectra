# Paramagnetic NMR: contact shifts, and transferable pathway constants

For a paramagnet the observed shift is dominated by the Fermi contact
interaction with unpaired electrons. The orbital response `LCHIMAG`
computes does not contain it at all — and VASP refuses `LCHIMAG` on a
magnetic system anyway, which is why
[`nmr_validity.md`](nmr_validity.md)'s table sends a magnetic insulator
to `HYPERFINE` instead of `SHIELDING`.

Two things are built on top of that:

1. **[One calculation → a spectrum](#1-one-calculation-to-a-spectrum).**
   `A_iso` from one ferromagnetically ordered cell, rescaled into the
   paramagnetic regime by a Curie law.
2. **[Several calculations → transferable constants](#2-several-calculations-to-pathway-constants).**
   The same cell in several spin arrangements, decomposed into
   per-bond-pathway hyperfine contributions that recombine for
   arrangements nobody calculated.

---

## 1. One calculation to a spectrum

```bash
spec nmr setup --structure relaxed.cif --calc-type hyperfine \
    --magnetic-order FM --output-dir fe-hyperfine
# run VASP, then:
spec nmr parse --dir fe-hyperfine --paramagnetic \
    --spin 2.5 --g-electron 2.0023 --temperature 300 \
    --n-magnetic-centres 4 --core-polarisation \
    --orbital-shift 0 --orbital-shift-source omitted
```

`NGYROMAG` comes from the structure's species, one ratio per species in
POTCAR order from `nmr.GYROMAGNETIC_RATIOS_MHZ_PER_T` (derived from the
sourced moments in `nmr.NUCLEAR_MOMENTS`). A species the table does not
cover is refused, and `--ngyromag` then supplies the ratios by hand;
nothing is left to VASP's own `NGYROMAG` default, a placeholder 1.0.
`ISPIN=2` is written always and cannot be overridden.

`--paramagnetic` takes no `--reference` and no `--defect-frac-coords`: a
contact shift is already an absolute displacement from the diamagnetic
position, so there is no reference shielding to subtract. On a
hyperfine-only directory, `spec nmr parse` takes this route even without
`--paramagnetic`, and asks for the conversion inputs below rather than
for a shielding reference; there, `--reference` and `--defect-frac-coords`
are ignored with a warning.

**Nothing has a default**, and the CLI names every missing flag at once.
`spin`, `g_electron`, `temperature`, `n_magnetic_centres`,
`core-polarisation` and the orbital term all change the answer, none can
be read off the calculation, and a plausible default produces a number
that looks like a result. See `paramagnetic.py`'s module docstring.

The one thing that *is* resolved for you is **⟨S_z⟩**, because it is not
a modelling choice: VASP normalises the coupling it prints by the whole
cell's ⟨S_z⟩, and what that was is in the OUTCAR. It is taken as half the
converged total magnetisation, and `--s-z-cell` overrides it. The
spectrum records which of the two happened.

### The factor that hides

`A_ion = A_VASP × ⟨S_z⟩ / S` — a **multiplication**. Dividing by `2⟨S_z⟩`
instead gives the same answer in a one-centre cell (where `2⟨S_z⟩ = 1`)
and a factor of four in a two-centre one, which is how such a slip
survives inspection. The convention was settled by two real hydrogen
calculations, not assumed (`scripts/nmr_sz_convention/`), and both of
them are carried through the whole pipeline in
`tests/test_paramagnetic_pipeline.py` — same atom, two cells VASP
normalises differently, one shift.

### Four Curie laws

`--curie-law curie` (default), `curie_weiss` (needs `--theta`),
`susceptibility` (needs `--chi-molar`) or `mu_eff` (needs `--mu-eff`).
**Prefer the measured susceptibility when there is one**: the Curie forms
assume a spin-only, non-interacting moment, which is exactly the
assumption a susceptibility measurement replaces.

### What the spectrum says about itself

`metadata["paramagnetic"]` carries every input, including
`orbital_shift_source` and `complete`. `LCHIMAG` cannot compute an
orbital shielding for a magnetic system, so `--orbital-shift 0
--orbital-shift-source omitted` is usually the honest answer — and
`complete: false` means a later reader can never mistake the curve for a
total shift that included one.

### One S for every centre: mixed centres are not described

The conversion has one `--spin` and treats every magnetic centre as that
spin, aligned with the rest. That is right for a host of identical
centres, and wrong for a cell with a dopant whose spin differs from
theirs, or that sits antiparallel to them, such as a Ti or Mo dopant
among the Fe(II) centres of NFPP. Each centre *i* enters as
`a_i × m_i × (S + 1)`, where `m_i` is its spin in the calculation,
instead of `a_i × S_i(S_i + 1)`. So a centre with spin `S'`:

- contributes with its weight off by `(S' + 1)/(S + 1)`;
- if it was antiparallel in the calculation, also contributes with the
  wrong sign, since in the paramagnetic regime every centre's spin
  follows the field.

Working around the refusal with, say, `--n-magnetic-centres 23
--s-z-cell 46` for 23 Fe(II) centres runs the conversion, but carries
both errors for the dopant's share of each shift. Shifts at nuclei
coupled mainly to the host centres are the least affected.

`spec nmr parse` warns when the OUTCAR's local moments show more than
one kind of centre: more than one species or sign among sites above
0.5 μB, or moments more than 0.5 μB apart. When such a cell also fails
the `<S_z>/S = n` check it is refused, and the message names the flip
input below. The spectrum records the centres it saw
(`magnetic_centres`, `mixed_magnetic_centres`) and the single-S model
itself (`single_spin_model`) in `metadata["paramagnetic"]`.

### Mixed centres: one S per group, from spin-flip pairs

In the paramagnetic regime every centre's thermal spin follows the field
on its own, so the contact shift at nucleus *n* is a sum over centres
*i*, each with its own spin:

```
delta_n = sum_i a_{n,i} S_i(S_i + 1) g_e mu_B / (3 k_B T gamma_n/2pi)
```

`a_{n,i}` is the coupling (MHz) of nucleus *n* to centre *i* per unit
spin of that centre. A calculation gives, once VASP's normalisation by
the cell's total ⟨S_z⟩ is undone in that calculation,

```
U_n = A_VASP,n <S_z>_cell = sum_i a_{n,i} m_i
```

with `m_i = ±S_i` the S_z of centre *i* in that calculation. One such sum
cannot say how much of `U_n` came from which centre. Put the centres into
**groups** *g* (the dopant; the host Fe(II); an Fe(III) hole), each
sharing one `S_g` and, in the reference calculation, one direction
`s_g = ±1`, and write `c_{n,g} = sum_{i in g} a_{n,i}`. Then

```
U_n(config) = sum_g s_g(config) S_g c_{n,g}
U_n(ref) - U_n(flip d) = 2 s_d S_d c_{n,d}        (= 2 a_{n,d} m_d for one centre)
```

A calculation of the same cell with group *d* reversed isolates *d*'s
share; G groups need the reference and **one flip per group but one**
(the remainder). The shift is

```
delta_n = sum_g c_{n,g} / (gamma_n/2pi) * g_e mu_B S_g(S_g + 1) / (3 k_B T)
```

For a single group with no flip, `c_{n,g} = A_VASP <S_z>/S`, which is
`A_ion` above, so the single-S conversion comes back exactly.

**Sign.** A group set antiparallel in the reference enters the solve with
`s_g = -1`, and its term in the shift has the sign of `c_{n,g}` alone:
every centre follows the field. Today's single-S model would have given
that group `a × m × (S + 1)`, with the reference's sign.

The solve is `hyperfine_pathways`' additive model with one "pathway" per
group: the same design matrix, rank check (`check_separable`) and
least-squares solve with residuals (`solve_pathways`), one nucleus at a
time. Flipping every group is allowed: the extra row checks additivity,
and its residual is recorded (`max_residual_mhz` refuses a fit above a
bound in the Python API).

```bash
spec nmr parse --dir ti-ref --paramagnetic \
    --group-spin Fe=2 --group-spin Ti=0.5 --flip Ti=ti-flip \
    --g-electron 2.0023 --temperature 300 --core-polarisation \
    --orbital-shift 0 --orbital-shift-source omitted
# an Fe(III) hole by site index (0-based); the other Fe stay in "Fe":
#   --group-spin hole=2.5 --group-sites hole=17 --flip hole=hole-flip
```

A group is the species it is named after, unless `--group-sites` gives a
species or 0-based site indices; a species group takes the centres no
index group claims. `--group-spin` replaces `--spin`,
`--n-magnetic-centres` and `--s-z-cell` (refused together). In
`spec sample --technique paramagnetic_nmr`, per charge state:

```yaml
Ti_Fe:
  dirs: {paramagnetic_nmr: {0: ti-ref}}
  group_spins: {0: {Fe: 2, Ti: 0.5}}
  flip_dirs: {0: {Ti: ti-flip}}
  group_sites: {0: {hole: [17]}}     # optional
```

**What to run, per defect state.** The reference: the relaxed defect
cell, `LHYPERFINE`, every centre with its intended moment (the dopant
antiparallel if that is its ground state). Then, for every group but one,
a single point (`IBRION = -1`, `NSW = 0`) on the **same** POSCAR with
that group's `MAGMOM` reversed and everything else unchanged: same
INCAR, k-points, `NGYROMAG`, U, functional and `LORBIT` (the local
moments are what the pair checks read). `NUPDOWN` is not needed; if
set, it must be each run's own total moment (`2 sum_g s_g n_g S_g` for
that arrangement), never the reference's copied into a flip, which
would fight the flip. Each run must keep a positive net moment, so flip
the smaller group, not the host. For a dopant among identical host ions
that is two calculations per state: the reference and the dopant flip.

**Refused**: a group whose centres point both ways in the reference; a
magnetic centre (local moment ≥ 0.5 μB) in no group; a flip that is not
the reference with exactly that group reversed (any centre's sign wrong,
or a moment changed by more than 0.5 μB); a flip on a different cell
(atoms, order, lattice or positions beyond 1e-3 Å); a run whose converged
⟨S_z⟩ is not `sum_g s_g n_g S_g` within 0.05; a run with a net ⟨S_z⟩ that
is not positive; groups left with no flip beyond the remainder; and
`--curie-law susceptibility` or `mu_eff`.

`metadata["paramagnetic"]` records the groups (sites, S, direction in
the reference), `couplings_per_unit_spin_mhz` per nucleus per group,
each calculation's ⟨S_z⟩, the flip pair checks, the residual and the
model; each site record carries its contact shift per group.

**Assumptions**:

- **isotropic contact only**: the dipolar tensor is not used;
- **no pseudo-contact term**: it needs a g-tensor VASP does not compute;
- **Curie regime**: `curie`, or `curie_weiss` with one Weiss constant
  for every group. A measured susceptibility or μ_eff is the whole
  material's and does not divide between groups, so those laws are
  refused here;
- **groups uncoupled for S(S+1)**: each centre's thermal ⟨S_z⟩ is its
  own free-spin Curie value;
- **additivity**: a flip changes the coupling only through the flipped
  group's spin, with no change in how spin is transferred;
- VASP's ⟨S_z⟩ normalisation is the cell's **net** spin (VASP wiki,
  `LHYPERFINE`), also for a cell with an antiparallel group. The hydrogen
  experiment settled it on ferromagnetic cells with `NUPDOWN` set
  (`scripts/nmr_sz_convention/`); the ⟨S_z⟩ check above guards each run,
  and a three-H cell with one H flipped and no `NUPDOWN` would settle the
  ferrimagnetic case directly (net ⟨S_z⟩ = 1/2, against 3/2 if VASP
  summed magnitudes).

---

## 2. Several calculations to pathway constants

One ferromagnetic cell gives one number, which is enough when the cell
you calculated is the cell you care about. It stops being enough the
moment the material is disordered: every cation arrangement is a
different cell, and a nucleus's shift depends on which arrangement its
neighbours are in.

The contact coupling is, to a good approximation, additive over the
magnetic centres around a nucleus:

```
A_X  =  sum_i  s_i * a_p(X,i)
```

`s_i` is centre `i`'s spin direction (±1) in the calculation that was
run; `a_p` is the contribution of one M–X interaction of *pathway type*
`p`. A 90° M–O–X superexchange-like pathway and a 180° one transfer very
different amounts of spin, which is exactly why they have to be
separated. Run several spin arrangements, and the relation becomes a
linear system in the `a_p`.

```python
from doped_spectra.hyperfine_pathways import (
    classify_pathways, spin_configurations,
    generate_pathway_calculation, parse_pathway_calculation, predict_coupling,
)

pathways = classify_pathways(
    structure, nucleus_indices=[0], centre_indices=[3, 4],
    classifier="bridging_angle",   # or "distance"
    max_distance_a=5.0, anion_cutoff_a=2.5,
)
configurations = spin_configurations(n_centres=2, mode="single_flip")

generate_pathway_calculation(
    structure, "pathways", pathways=pathways,
    nucleus_indices=[0], centre_indices=[3, 4],
    configurations=configurations, ngyromag=[16.546, -5.774, 1.382],
    magmom_centre_mu_b=4.2,
)
# run VASP in each config-* directory, then:
parsed = parse_pathway_calculation(
    "pathways", structure=structure, include_core_polarisation=True,
)
parsed["solution"].constants_mhz      # {"Fe-120-180deg": 5.0, "Fe-0-120deg": -1.2}
predict_coupling(parsed["solution"], parsed["pathways"], 0, [3, 4], [-1, -1])
```

### The rank check runs before the calculations

Whether a set of configurations can separate a set of pathways depends on
the design matrix alone — the configurations and the classification — and
not on any number VASP will produce. So it is checked in
`generate_pathway_calculation`, **before a single file is written**.

A rank-deficient set does not fail loudly on its own: least squares
returns an answer in which the pathways it cannot tell apart have been
averaged into each other, with nothing in the output saying so. Refusing
at setup is the difference between reading that message now and
discovering it after the cluster time is spent.

### Classification is a choice, so it is an argument

`"bridging_angle"` follows the literature: for each (nucleus, centre)
pair, find the anions bonded to both and bin the M–anion–X angle — the
90/180 distinction *is* an angle. `"distance"` bins by M–X separation,
which is cruder but needs no anion sublattice. Neither is a default: they
group different pairs together, and which grouping is right is a
statement about the material.

A pair with no shared anion is **skipped rather than binned**, and
recorded in `pathways.details["unbridged_pairs"]`: a silently dropped
neighbour becomes a pathway constant that quietly absorbs it.

### Two guards at parse time

- **A configuration that collapsed back.** A flipped centre that fell
  into the ferromagnetic solution writes a perfectly normal OUTCAR, and
  the fit absorbs the difference into the constants. Every centre's
  converged moment sign is checked against the arrangement its manifest
  says it was set up for. `NUPDOWN` is deliberately never written —
  constraining the total moment would fight the flip — so this check is
  the thing standing between you and a silently wrong constant.
- **Additivity itself.** `max_residual_mhz` refuses a fit whose largest
  residual exceeds it. The model *says* a coupling is a signed sum over
  neighbours; a residual far above the numerical noise says it is not,
  for this material at this level of theory. Left as `None`, the fit
  comes back with its residuals for you to judge.

### Functional choice

The contact coupling samples the spin density at the nucleus, so it is
more sensitive than a total energy to `ENCUT`, `EDIFF`, the k-mesh *and*
the functional. GGA+U typically underestimates the spin transfer onto the
ligand, and hybrids are the common choice in this literature.
`LHFCALC` is therefore **not** rejected for hyperfine calculations
(unlike `LCHIMAG`, where GIPAW linear response cannot support it), and
this package picks no functional for you: that choice changes the answer
and belongs in the write-up.

---

## Still out of scope

Unchanged from [`nmr_validity.md`](nmr_validity.md) §6, and worth
repeating because the pathway work does not touch any of it:

- **Pseudo-contact / dipolar shift.** The dipolar tensor is parsed
  (`NMRSiteResult.a_dipolar_tensor_mhz`) but converting it into a shift
  needs a **g-tensor**, which VASP does not compute. For high-spin
  d5 (L = 0) this is small; for Co(II) or a lanthanide it is not, and
  that is the strongest argument for a second code rather than a gap in
  this one.
- **Zero-field splitting**, **Knight shift / metals**, **J-coupling**.
- **A CLI for the pathway workflow.** Deliberate for now: it needs site
  indices, cutoffs and a classification choice per material, which is a
  Python-API shape rather than a flag shape. The contact-shift half
  (§1) *is* on the CLI.
