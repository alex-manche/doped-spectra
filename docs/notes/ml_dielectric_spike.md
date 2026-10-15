# ML dielectric response: a spike on MACE-Field

2026-10-15. **Verdict: no-go as a route for now; go for a small measured
comparison, prepared and not yet run.**

## The question

IR needs Born charges and Raman needs d(eps)/du. Both come from DFT
dielectric runs, and for Raman those runs are most of the cost
(`docs/techniques.md`). Could a machine-learned model give them for the
atoms outside R, where the bulk's tensors or the projection serve now?

The candidate is MACE-Field: B. A. A. Martin, A. M. Ganose, V. Kapil, T.
Li and K. T. Butler, "General learning of the electric response of
inorganic materials", arXiv:2508.17870, PRX Intelligence 1, 013006 (2026).

## What it is

One electric enthalpy E(R, field), learned by a MACE network with the
field fed into each layer. Its derivatives give the polarisation, the Born
charges Z* = dP/dR and the susceptibility chi = dP/dfield, so eps_inf =
1 + chi/eps0. It does not output d(chi)/du, which Raman needs, but finite
differences of chi give it, as for VASP's eps.

It was trained on MP-Dielectric, DFPT at GGA-PBE (the paper gives about
5,300 entries in one place and about 6,000 materials in another), and on
MP-Ferroelectric. The CdTe runs here are PBE too.

## What is public (checked 2026-10-15)

- **The paper**: CC BY 4.0.
- **The code**: github.com/mdi-group/mace-field, a fork of MACE. Its
  `LICENSE.md` is the MIT text with the ACEsuit copyright, cut short
  before the warranty paragraph, which is why GitHub reports no licence
  it recognises. It installs under MACE's own name, `mace-torch`, so it
  replaces the official MACE in an environment and cannot sit beside the
  `mlip` extra. Its merge into MACE is ACEsuit/mace pull request 1177, open
  since 2025-09-12, last updated 2026-05-06.
- **The weights**, as GitHub release assets of mace-field:
  - `MACEField-MH-0-omat-dielectric.model` (36 MB, release 1.0.2): the
    foundation model. Its backbone is MACE's multihead `mace-mh-1`, which
    MACE distributes under the Academic Software License. Fine-tuned
    weights inherit it: not MIT.
  - `mace-field-mp-0b3-medium.model` (37 MB, release 1.0.1): from
    MACE-MP-0b3, whose release sits in MACE's MIT-licensed foundations
    repository. No licence is stated for the fine-tuned file itself.
  - Single-material models (BaTiO3, SiO2) and earlier cross-chemistry
    ones (release v1.0).
- **The paper's data and scripts**: github.com/mdi-group/2025-04-mace-field,
  with no licence file.

## What the paper does not show

- **Defects.** The authors say it does not resolve site-dependent
  internal fields at defects, surfaces or interfaces. Nothing is tested on
  a defect.
- **Error numbers.** The text gives parity plots for Z* and chi, and no
  mean errors.
- **Raman.** The alpha-quartz Raman comes from finite differences of the
  polarisability along normal modes, and the paper puts most of its Raman
  error on those derivatives: the very quantity this package would take
  from it.

## The comparison, prepared

`scripts/ml_dielectric_spike/compare.py` compares any calculator that
returns `becs` and `polarizability` (MACE-Field's names) with DFT, and
`tests/test_ml_dielectric_spike.py` checks it on a stand-in whose answers
are known.

| quantity | DFT reference | status |
|---|---|---|
| bulk CdTe Z*, eps_inf | `tests/data/CdTe_bulk_IR`: Z* = ±2.335, eps_inf = 8.72 | ready |
| bulk CdTe d(eps)/du | `studies/2026-10-15_vCd0_atomic_raman/runs/bulk_eps`, 2 LEPSILON runs | prepared, not run |
| v_Cd(0) Z* | the full IR run's `born_charges/` on BlueBEAR | path not yet given |
| v_Cd(0) d(eps)/du | the same folder's 168 runs, 28 atoms within 6 Å | prepared, not run |

**What it needs**: PyTorch and mace-field from git in a scratch
environment, and one model file. The MP-0b3-based file keeps an MIT
lineage; the MH-0 file is the better-trained one and is ASL. Neither is
installed or downloaded: both wait for a yes.

**What it costs**: minutes on a CPU. Z* and eps_inf take one evaluation of
each cell; d(eps)/du takes six per atom, 12 for the bulk and 168 for
v_Cd(0).

**The bar for "go"**, written before any number:

- Z* within 5% of DFT, on the bulk and on the four Te next to the
  vacancy: IR intensity goes as Z*², so about 10% on a line;
- d(eps)/du within 5% for the bulk atoms and the two dimer atoms: Raman
  intensity goes as its square, so about 10%, the tolerance of the
  atomic-Raman check on the dimer line;
- eps_inf within 10%, reported.

## Verdict

- **No-go as a route now.** Not tested on defects by its authors, no
  published errors for Z* or chi, an unmerged fork that would replace the
  MACE the `mlip` engine uses, and the better foundation weights are ASL.
- **Go for the comparison.** It is cheap and its references exist or are
  prepared. If v_Cd(0) meets the bar, two uses follow, safest first: the
  model's d(eps)/du for the atoms outside R, in place of the bulk's
  tensors; then for the atoms near the defect too, which would turn the
  `--with-epsilon` displacement runs back into plain force statics. On
  64-atom CdTe a LEPSILON run took 5.2 core-h and a static 0.82
  (`docs/techniques.md`).
- **Look again** when pull request 1177 merges into MACE: then it installs
  with the `mlip` extra.
