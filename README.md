# doped-spectra

![doped-spectra logo](assets/logo.png)

Simulated spectroscopy of doped and defective solids. doped-spectra takes the
relaxed bulk and defect supercells that [doped](https://github.com/SMTG-Bham/doped)
produces, writes the inputs for VASP, FEFF or GPAW, and turns the outputs into
spectra you can compare between the pristine and defective material, and with
experiment. Written and tested against VASP 6.6.0.

<p align="center"><img src="assets/spectra/ir_raman_vCd0.png" width="100%"><br><sub><b>The neutral Cd vacancy in CdTe.</b> Its two Te neighbours relax into a Te–Te dimer, whose stretch at 153.6 cm⁻¹ dominates the Raman spectrum but is IR-silent: a homopolar bond barely moves the dipole, but strongly modulates the polarizability.</sub></p>

## What it simulates

| Family | Techniques | Engines |
|---|---|---|
| Vibrational | IR, Raman | VASP + Phonopy; machine-learned potentials for large cells |
| Magnetic resonance | NMR shielding and EFG, paramagnetic NMR, ⁵⁷Fe quadrupole splitting | VASP |
| X-ray and photoemission | XANES, EXAFS, XPS, valence-band UPS/XPS/HAXPES | VASP, FEFF, GPAW |
| Optical | UV-Vis, EELS, transient absorption, photoluminescence | VASP, GPAW |
| Diffraction | X-ray and neutron powder patterns | pymatgen (VASP stresses for defect strain) |

Beyond single spectra:

- **Defects at real concentrations.** `spec sample` adds each defect and charge
  state to the bulk spectrum at the concentration doped predicts (or one you
  give), and scans annealing temperature and chemical potentials.
- **Large defect cells, cheaper.** For IR and Raman, displace only the atoms
  near the defect and fill the rest of the Hessian from bulk force constants or
  a machine-learned potential (MACE, NEP), checked against DFT it has not seen.
  Raman tensors can also come from a tensorial NEP model.
- **Comparison with experiment.** Read a measured spectrum with its units and
  source, and compare it with a computed one by stated rules, with nothing
  fitted ([docs/measured.md](docs/measured.md)).

What has been validated against real calculations, technique by technique, is
in [docs/techniques.md](docs/techniques.md).

## Install

```bash
git clone https://github.com/alex-manche/doped-spectra.git
cd doped-spectra
pip install -e ".[all]"
spec info   # which routes can run on this machine
```

`[all]` installs the lightweight Python extras. Machine-learned potentials are
separate extras (`[mlip]` for MACE, `[nep]` for NEP), and VASP, FEFF and GPAW
are installed and licensed on the machine that runs them. `setup` and `parse`
need none of the engines.

## Quickstart

Every technique follows the same steps, from the `spec` command line, Python or
a notebook:

```bash
spec ir setup --structure CONTCAR --output-dir ir/   # write the VASP inputs
#  ... run VASP yourself ...
spec ir parse --dir ir/ --output ir/spectrum.json     # VASP output -> Spectrum JSON
spec ir plot --input ir/spectrum.json --output ir.png
```

Swap `ir` for `raman`, `nmr`, `xps`, `xanes`, `exafs`, `optical`,
`photoemission`, `tas` or `pl`. `spec <technique> --help` lists the flags,
`--dry-run` shows what `setup` would write, and `spec report` compares bulk and
defect across every technique at once. To start from a doped `DefectEntry`
instead of a structure file, see
[docs/doped_integration.md](docs/doped_integration.md).

## How it fits with doped

![doped's defect workflow (generate defects, perform and process, formation energies, thermodynamics), with doped-spectra adding a Spectroscopies step after thermodynamics](assets/doped_workflow_spectroscopies.gif)

doped-spectra adds one step to [doped](https://github.com/SMTG-Bham/doped)'s
workflow: from the relaxed supercells to a spectrum you can put next to a
measurement.

## Documentation

The [tutorial](docs/tutorial.md) walks through CdTe with real numbers, the
[cookbook](docs/cookbook.md) covers every workflow stage by stage, and the
[notebooks](examples/) run on the test data without VASP.

## Licence

MIT. The optional photoemission dependency, Galore, is GPL v3
([details](docs/licence.md)).
