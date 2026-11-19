# doped-spectra

![doped-spectra logo](assets/logo.png)

Simulated spectroscopy (IR, Raman, NMR, XAS, XPS, UV-Vis/EELS, valence-band
photoemission, photoluminescence, and transient absorption)
of doped/defective solids from VASP
(written and tested against 6.6.0), with FEFF/GPAW XAS and GPAW optical/EELS backends, designed to interoperate with
[doped](https://github.com/SMTG-Bham/doped): take the relaxed bulk and
defect supercells that `doped` produces, generate the spectroscopy inputs,
parse the outputs, and compare pristine vs. doped spectra. Each technique
is its own module with the same `setup` -> `parse` -> `plot` shape, wired
identically whether called from Python, the `spec` CLI, or a notebook.

Two real results, straight out of the pipeline — a neutral cadmium
vacancy v$_{Cd}^0$ in CdTe (its two under-coordinated Te neighbours relax
into a **Te-Te dimer**), and a second, unrelated material to show the
package is not built around one system:

<p align="center"><img src="assets/spectra/ir_raman_vCd0.png" width="100%"><br><sub><b>IR and Raman, the same frequency window.</b> Bulk CdTe puts all of its IR activity on one triply-degenerate mode at 139.3 cm⁻¹, the other 186 exactly silent (a T<sub>d</sub> selection rule). The defect's Te-Te dimer stretch at 153.6 cm⁻¹ instead dominates the Raman spectrum — a homopolar bond barely moves the dipole, but strongly modulates the polarizability.</sub></p>

<p align="center"><img src="assets/spectra/photoemission_Na4Fe3PO4_2P2O7.png" width="58%"><br><sub><b>Valence-band photoemission of Na₄Fe₃(PO₄)₂(P₂O₇), Al Kα.</b> One <code>LORBIT=11</code> calculation, weighted by photoionisation cross-sections: occupied Fe 3d at 0.71 eV binding energy carries the whole spectrum, with the O 2p / P valence band spread over 3-12 eV beneath it.</sub></p>

Both are regenerated from real calculation output by
[`examples/readme_gallery.py`](examples/readme_gallery.py) (provenance,
and what is not shipped here, in
[`assets/spectra/README.md`](assets/spectra/README.md)). The **analysis**
views — mode character, XPS/NMR shift-vs-distance — are unreadable
without their explanation, so they sit with it in
[`examples/CdTe/walkthrough.ipynb`](examples/CdTe/walkthrough.ipynb)
instead of here.

### One defect, five spectroscopies

- **IR**: no new peak — bulk's one triply-degenerate active mode (total
  intensity 8.76) redistributes over ~180 defect modes (8.08, conserved to
  ~8%): symmetry breaking, not a new line.
- **Raman**: the Te-Te dimer stretch at **153.6 cm⁻¹** dominates, 89% of that
  mode's weight sitting on the two dimer atoms, and is IR-silent.
- **XPS**: the two dimer Te atoms shift **+0.53 / -0.47 eV** off the bulk 3d
  line — a chemical shift, not a whole new peak.
- **NMR**: the dimer sites diverge by a combined **~42,000 ppm**, against
  every far-from-defect site within a few hundred ppm of zero.
- **Photoemission**: the dimer's dangling-bond state sits occupied **inside
  the band gap** — invisible in the bulk PDOS at that energy.

## Install

```bash
pip install -e ".[all]"
spec info   # what's installed, what's usable -- run this first
```

`[all]` is the lightweight Python set: `phonons` (phonopy), `photoemission`
(Galore, GPL v3), `magres` (ASE), `notebooks` and `tests`. It does **not**
include the interatomic-potential extras (`mlip`: mace-torch and PyTorch;
`nep`: calorine; MatterSim by hand) or any external engine -- VASP, FEFF and
GPAW are installed and licensed separately, on the machine that runs them.
`spec setup`/`parse` need none of the engines; `spec info` says which routes
can run here. The core floors include `doped>=3.2.1` (PL configuration
coordinates) and `pydefect>=0.10.1` (eFNV corrections stored in doped's
JSON); an older environment fails with that diagnosis, not a traceback.

Every supported workflow, stage by stage (setup, running the engine
yourself, parse, plot), with real flags: [`docs/cookbook.md`](docs/cookbook.md).

GPAW K-edge XAS: `spec xanes setup --backend gpaw --structure relaxed.cif
--absorber-species O --output-dir oxygen-xas`. Run the generated scripts
on a GPAW host, then use the usual `parse` and `plot` commands. GPAW is a
separate compute-host installation; see [the GPAW guide](docs/gpaw.md)
for supported systems, PAW datasets, convergence and energy alignment.

GPAW optical absorption and EELS are also available through `spec optical setup
--backend gpaw`; see [the optical/EELS guide](docs/gpaw-optical.md) for
calculator settings, local-field choices and the supported q=0 scope.

## Quickstart

From a relaxed structure to a spectrum, no Python required:

```bash
spec ir setup --structure CONTCAR --output-dir ir/   # write VASP inputs
#  ... run VASP yourself ...
spec ir parse --dir ir/ --output ir/spectrum.json     # VASP output -> Spectrum JSON
spec ir plot --input ir/spectrum.json --output ir.png
```

`spec <technique> --help` (`ir`/`raman`/`nmr`/`xps`/`xas`/`xanes`/`exafs`/
`optical`/`photoemission`/`tas`/`pl`) lists every stage and flag; `--incar
KEY=VALUE` (repeatable) forwards any INCAR tag the CLI doesn't have its own
flag for; `--dry-run` shows exactly what `setup` would write without writing
it.

`xanes` and `exafs` are the two X-ray absorption **regions** as their own
subcommands — different calculations (full multiple scattering vs. a path
expansion), not two accuracy levels — each with that region's own defaults
and flags; `xas` remains the generic entry point over both. Running FEFF
needs the external FEFF binary, which is **not** a pip dependency
([tutorial section 4](docs/tutorial.md#4-xas-the-feff-backend-and-why-its-worth-installing)).

## How it fits together

![doped-spectra workflow: set up calculations, run and parse, bulk vs defect, report and compare](assets/workflow.svg)

The figure picks up where [`doped`](https://github.com/SMTG-Bham/doped)'s own
workflow figure stops -- relaxed bulk and defect supercells -- and carries on
to a spectrum that can be put next to an experiment. Regenerate it with
`python scripts/workflow_figure.py`; only the SVG is versioned, and
`--png` renders one locally (inkscape, 192 dpi) for slides or a paper.

The same flow in text (you supply the structures and the compute; this package
writes the inputs and reads the outputs), then where that lives in the code:

```
relaxed bulk + defect supercells (doped, ShakeNBreak, or your own relaxation)
  └─▶ spec <technique> setup  ─▶  VASP / FEFF inputs or GPAW scripts + manifest
        │     (built the inputs by hand? spec <technique> manifest --dir DIR)
        └─▶ [ you run VASP / FEFF / GPAW on your own cluster ]
              └─▶ spec <technique> parse  ─▶  core.Spectrum (JSON)
                    ├─▶ spec <technique> plot   one figure, house style
                    └─▶ spec report             all techniques ─▶ summary.md

doped_spectra/                    grouped below by role
├── core.py            Spectrum: positions / intensities / kind / units / metadata
├── cli.py             the single `spec` executable over everything here
├── per technique — all the same shape: generate_*_calculation, parse_*_calculation
│   ├── ir.py raman.py            Phonopy phonons + Born charges; d(eps)/dQ
│   ├── nmr.py xps.py             LCHIMAG / LEFG; core-level shifts (ICORELEVEL)
│   ├── xas.py                    shared XAS workflow and analysis
│   ├── backends/                 VASP | FEFF | GPAW I/O + capability registry
│   ├── exafs.py                  chi(k) ─▶ |chi(R)|, IFEFFIT-convention transform
│   ├── optical.py                LOPTICS dielectric function, sub-gap absorption
│   ├── photoemission.py          LORBIT=11 PDOS × Galore cross-sections
│   ├── tas.py                    WAVEDER transient absorption (PyTASER's method)
│   ├── srh.py kinetics.py        a defect under the pump: SRH snapshot; across delays
│   ├── photoluminescence.py      1D configuration-coordinate model: sampled path, four points
│   ├── dscf.py pl_workflow.py    ΔSCF on VASP in stages; charge-state transitions; spec pl
│   └── lineshape.py embedding.py multi-phonon lineshape; defect phonons in a larger cell
└── shared, so the techniques cannot drift apart
    ├── inputs.py _manifest.py    every INCAR written; setup ─▶ parse handoff
    ├── geometry.py phonons.py    neighbour shells; which atoms a mode lives on
    ├── windows.py plotting.py    where the differences are; one house style
    └── report.py                 every technique at once ─▶ figures + summary.md
```

## Technique status

Ten complete workflow families (IR, Raman, NMR, XPS, XAS/XANES/EXAFS,
UV-Vis/EELS, photoemission, PL, TAS, XRD) plus the partial Mössbauer
observable (the ⁵⁷Fe quadrupole splitting from the EFG; no full Mössbauer
spectrum). That counts implemented commands; the evidence for each is a
separate column, and is not a validation of your material.

IR and Raman modes and responses come from separate, recorded sources. The
modes: DFT (full, partial or hybrid with `--fill bulk|mlip`), or the whole
cell from any force model (`--backend nep --model M` -- MACE, MatterSim, a
NEP potential or `module:function`; the name is kept for compatibility). A
force model never gives intensities: IR Born charges come from DFT (the
cell's own, or a neutral donor), Raman response from DFT eps, atomic
d(eps)/du, the bulk's tensors, or a rank-2 TNEP model (`--tensor-model`).
`spec info` lists every route with what it needs and its evidence.

| Technique | VASP route | Status |
|---|---|---|
| IR | Phonopy phonons + LEPSILON Born charges | Pinned against real VASP 6.6.0 (Z\*=+2.335, eps_inf=8.72, one 139.3 cm⁻¹ T2 mode); ISPIN=1 and ISPIN=2 reruns give identical forces and Born charges; for a large defect cell, displace only the atoms near the defect and fill the rest from bulk force constants or an interatomic potential, a hybrid Hessian of the whole cell (about 150 statics instead of 1,248 for a 208-atom NFPP defect at 4 Å) ([`docs/techniques.md`](docs/techniques.md#a-hybrid-hessian-dft-near-the-defect-bulk-or-a-potential-elsewhere)); the potential is checked against DFT it has not seen before a spectrum is marked validated; on the real v_Cd(0), DFT within 5.1 Å (96 of its 378 statics) and bulk force constants outside put the Te–Te dimer stretch within 0.05 cm⁻¹ of the full run, though the IR spectrum is not converged by 6 Å; no potential tried so far is validated as the filler: on bulk CdTe MACE-MPA-0 alone is 2.1 cm⁻¹ from DFT on average and 6.8 at worst, and the gate over the atoms within 3 Å fails (mean 2.04 cm⁻¹ against 2.0); fine-tuned on v_Cd(0) it passes the gate at 5.1 Å but misses the tolerance on the dimer's weight (0.771 at 3 Å and 0.864 at 5.1 Å, against the full run's 0.891 and a tolerance of 0.02); as downloaded, it fails every screen on two oxychalcogenides from the group's store and on doped NFPP ([`docs/techniques.md`](docs/techniques.md#the-mlip-filler-a-potential-for-the-far-field)) |
| Raman | Finite-diff d(eps)/dQ, vendored Phonopy-Spectroscopy maths | Wired end-to-end incl. mode-character targeting; or every mode at once, from atomic Raman tensors of the IR displacement runs (`spec ir setup --with-epsilon`), with bulk tensors outside R, or by projection onto bulk Γ modes, which names the modes it cannot describe ([`docs/techniques.md`](docs/techniques.md#raman-for-every-mode-from-the-ir-displacement-runs)); checked against a real VASP 6.6.0 output (CdTe v_Cd neutral, 63 atoms, 9 selected modes, 32–154 cm⁻¹). The strongest line, 153.6 cm⁻¹, lies inside the bulk phonon band (bulk maximum 157.3 cm⁻¹ in the same 64-atom cell; bulk TO 139.3 cm⁻¹): consistent with a zone-boundary optical mode folded to Γ by the supercell and made Raman-active by the vacancy |
| NMR | LCHIMAG shielding, LEFG quadrupolar | Shielding pinned against a real VASP 6.6.0 OUTCAR, and identical in an ISPIN=2 rerun (< 0.01 ppm); EFG (LEFG) parsing pinned against real VASP 6.6.0 output too (NFPP bulk LEFG with `QUAD_EFG` set — `LEFG` without `QUAD_EFG` still has no real fixture); `spec nmr parse` reads an EFG-only run without referencing, as it did the 17 real EFG runs of doped NFPP (PBE+U, 208 atoms); `spec sample` has no route for EFG parameters, and no measured coupling is compared yet |
| Paramagnetic NMR | VASP **LHYPERFINE** contact couplings | Curie-law contact shifts and transferable per-bond-pathway constants; [scope, guards and the <S_z> convention](docs/paramagnetic.md) |
| XAS / EXAFS | VASP core hole, **FEFF** clusters or **GPAW** K-edge transition potential | Shared `Spectrum`/manifest contract; [GPAW scope and validation](docs/gpaw.md); FEFF EXAFS gives chi(k) plus a k->R transform ([`docs/exafs.md`](docs/exafs.md)); the VASP fixture's spectrum is empty, and not from `NBANDS` alone: it stayed empty at `NBANDS` 864 on a 2×2×2 mesh, with `CH_NEDOS` and `CH_AMPLIFICATION` the open suspects ([`docs/xas-diagnosis.md`](docs/xas-diagnosis.md)) |
| XPS | Core-level shifts (ICORELEVEL=1/2) | Initial-state pinned against a real OUTCAR; final-state untested, and a ΔSCF energy from its runs needs ISPIN=2 on one VASP 6.6.0 build, whose ISPIN=1 total energies are wrong: setup warns, `--force-ispin2` avoids it ([known issue](docs/pitfalls.md#known-issues)) |
| UV-Vis / EELS | VASP LOPTICS or GPAW RPA dielectric response | Shared optical analysis; [GPAW workflow, scope and validation](docs/gpaw-optical.md); checked against a complete real VASP 6.6.0 LOPTICS run (CdTe, 64 atoms, Γ-centred 2×2×2): eps1(0) = 9.43 vs the DFPT independent-particle head 8.99 (5 %), absorption onset ~0.54 eV (5 % of max) for a 0.68 eV gap with CSHIFT = 0.1. The coarse k-point sampling makes eps2 spiky: the parser is validated, the spectrum itself is not converged; per-defect absorption cross-sections and differential absorption (`spec optical das`), independent of the supercell size |
| Transient absorption (TAS) | LOPTICS `WAVEDER` matrix elements, pump-on vs pump-off occupations (PyTASER's method) | Bulk host, plus defects in the dilute limit (`spec tas defect`, from the charge states' cross-sections, with charge balance); reproduces PyTASER to 1e-7 where the two agree, and every parse rebuilds VASP's own eps2 from the WAVEDER as a self-check; defect populations given, or from capture coefficients as an SRH steady state, with thermal emission when a dark Fermi level is given, and that dark state can come from doped's `DefectThermodynamics`; across pump-probe delays, from rate equations, as a delay-energy map (`spec tas kinetics`); and with several defect species sharing the carriers (`--defects`) ([`docs/techniques.md`](docs/techniques.md#tas-pytasers-method-natively-and-where-it-departs)) |
| Photoemission (UPS/XPS/HAXPES) | Projected DOS (LORBIT=11) via Galore | Wired for all three regimes; run against a real Na₄Fe₃(PO₄)₂(P₂O₇) `LORBIT=11` calculation (the gallery figure above, which is what surfaced the unoccupied-side and semi-core POTCAR pitfalls), though no PDOS fixture is small enough to ship in-repo |
| Automated bulk-vs-defect analysis | Post-processing layer over every technique above | Validated on synthetic + real-matching (v$_{Cd}^0$) scenarios |
| X-ray / neutron diffraction | Structure factors (pymatgen's conventions); elastic dipoles from fixed-cell relaxation stresses | Patterns reproduce pymatgen's XRD and neutron calculators to 1e-11; a defect supercell's pattern refused unless asked for; the average crystal at real concentrations: lattice shift and peak shifts against a resolution you give, excess amplitudes at the bulk's reflections. The sign of VASP's printed stress is measured (VASP 6.6.0 prints pressure, so `xrd.VASP_STRESS_SIGN = -1`; run 2026-10-17), and charged cells are refused by default ([`docs/techniques.md`](docs/techniques.md#xrd-the-average-crystal-not-the-supercell)) |
| Spectra at real defect concentrations | Post-processing: the bulk plus each defect and charge state at its concentration (doped's, or given) | `spec sample`: UV-Vis, IR in absolute units, Raman (relative), photoemission, NMR, XPS and XAS; a visibility table against detection limits you give, and scans over annealing temperature and chemical potentials; checked on known answers, and run on real defects for doped NFPP (PBE+U, x = 0.05, P(overlap) 0.25–0.49, so far from the dilute limit the sum assumes): UV-Vis, XPS with each site against its own bulk site, and 18 FEFF XANES sums at the host edges; none is compared with a measured spectrum yet ([`docs/techniques.md`](docs/techniques.md#spectra-at-real-defect-concentrations)) |
| Photoluminescence | 1D configuration-coordinate model (sampled path, or four points from ΔSCF or two charge states); multi-phonon lineshape from the defect's phonons, embedded in a larger cell if wanted (Lumabi's method, on VASP) | Wired end to end (`spec pl`), checked against AbiPy's Lumabi on identical inputs and on exact models; one ΔSCF run on VASP 6.6.0 so far (NV⁻ in diamond at Γ: `vasp_std` keeps the occupations, `vasp_gam` does not), setups and guards checked on five real doped datasets, and **no real defect phonons through the lineshape yet** ([pitfalls](docs/pitfalls.md#photoluminescence-a-run-that-finishes-in-the-wrong-state)). Total energies are wrong at ISPIN=1 on one VASP 6.6.0 build: setup warns, `--force-ispin2` avoids it ([known issue](docs/pitfalls.md#known-issues)) |

Full per-technique detail (what's pinned, what's open, why each design
choice): [`docs/techniques.md`](docs/techniques.md).

## Where to go next

- **For AI agents and scripts**: `spec agent capabilities|inspect|plan|prepare|analyse|report|gap`, a
  JSON interface with versioned requests and results and a researcher report from the same data:
  [`docs/agent.md`](docs/agent.md).
- **Cookbook**, every workflow stage by stage with real flags (parsed by
  the test suite): [`docs/cookbook.md`](docs/cookbook.md). What has not been
  validated against real engines, and how it would be:
  [`docs/validation_protocols.md`](docs/validation_protocols.md).
- **Full tutorial**, with a complete real-numbers CdTe walkthrough:
  [`docs/tutorial.md`](docs/tutorial.md).
- **Interactive notebooks** (run on test fixtures, no VASP needed):
  [`examples/`](examples/) — start with
  [`00_quickstart.ipynb`](examples/00_quickstart.ipynb).
- **Driving it from a `doped` `DefectEntry`** instead of typing structures
  and coordinates (`spec list`, `--from-json`/`--defect-entry`, the
  site-indexing check, and which `doped` analyses *not* to duplicate):
  [`docs/doped_integration.md`](docs/doped_integration.md).
- **VASP pitfalls** hit while developing this package (`NCORE`, `NBANDS`,
  semi-core POTCARs, THz vs. cm⁻¹): [`docs/pitfalls.md`](docs/pitfalls.md).
  It opens with **known issues**: a VASP 6.6.0 build whose `ISPIN=1` total
  energies are wrong, and `--force-ispin2`, the setup switch that avoids it.
- **Architecture and design decisions** (module contract, plotting/style
  mechanism): [`docs/design.md`](docs/design.md).
- **Licence details** (this package is MIT; Galore, an optional dependency,
  is GPL v3): [`docs/licence.md`](docs/licence.md).
- **EXAFS** (chi(k), the Fourier transform and its conventions, why peaks
  are not bond lengths): [`docs/exafs.md`](docs/exafs.md).
- **Measured spectra** (reading one with its units, source and checksum;
  comparing a computed spectrum with it by stated rules, nothing fitted):
  [`docs/measured.md`](docs/measured.md).
- **Installing FEFF** (not a pip dependency: source, licence caveat, an
  Apptainer recipe, and what the CdTe test case actually gains from it):
  [tutorial section 4
  ](docs/tutorial.md#4-xas-the-feff-backend-and-why-its-worth-installing).
- **Roadmap**: [`docs/roadmap.md`](docs/roadmap.md).
- **Development/testing setup** (dependency policy, lock file, CI):
  [`docs/dev.md`](docs/dev.md).
- **Test-data provenance** (real VASP output fixtures under `tests/data/`):
  [`tests/data/README.md`](tests/data/README.md).
