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
0.5 μB, or moments more than 0.5 μB apart. The spectrum records the
centres it saw (`magnetic_centres`, `mixed_magnetic_centres`) and the
single-S model itself (`single_spin_model`) in `metadata["paramagnetic"]`.
A per-centre treatment, with an S and a coupling for each centre, is
future work.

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
