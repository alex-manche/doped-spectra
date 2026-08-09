# doped-spectroscopy

Simulated spectroscopy (IR, Raman, NMR, XAS) of doped/defective solids from
VASP (≥ 6.6.1), designed to interoperate with
[doped](https://github.com/SMTG-Bham/doped): take the relaxed defect
supercells that doped produces, generate the spectroscopy inputs, parse the
outputs, and compare pristine vs doped spectra.

**Status: private prototype.** First test system: CdTe (the doped tutorial
material — v_Cd, Te_Cd, Cd_i, ...).

## Design

Each technique lives in its own module and follows the same contract:

```
inputs.py     ->  INCAR sets per technique (doped-style overridable defaults)
<technique>.py ->  workflow helpers + parse to a common `Spectrum` object
plotting.py   ->  pristine-vs-doped stacked/overlaid comparisons
```

| Technique | VASP route | Module | Status |
|-----------|------------|--------|--------|
| IR | Phonopy phonons + LEPSILON Born charges | `ir.py` | setup (`generate_ir_calculation`) + parse (`parse_force_sets`/`parse_born_charges`/`gamma_point_ir_spectrum`) wired; needs pinning against a real VASP 6.6.x `vasprun.xml` |
| Raman | Finite-diff d(eps)/dQ via vendored Phonopy-Spectroscopy maths | `raman.py` | array layer (`generate_raman_displacements`/`collect_dielectric_tensors`/`raman_spectrum`) + setup/parse layer (`generate_raman_calculation` writes `raman_manifest.yaml` for `parse_raman_calculation` to reload, mirroring `ir.py`'s `phonopy_disp.yaml`) wired; mode filtering via `phonons.localization_ratio`/`participation_ratio`/`sites_within`; needs pinning against a real VASP 6.6.x `vasprun.xml` (same status as IR) |
| NMR | LCHIMAG shieldings, LEFG quadrupolar | `nmr.py` | INCAR sets done; OUTCAR parser to pin against real output |
| XAS | Supercell core-hole (ICORELEVEL=2) | `xas.py` | site enumeration + absorber reordering done; POSCAR/POTCAR writer TODO |

## Licence

This package is MIT throughout, to stay compatible with a possible upstream
contribution to doped. Phonopy-Spectroscopy (Skelton group) is also MIT, so
its Raman finite-difference maths (displacement generation, activity-tensor
derivative, scalar averaging) is **vendored**, not installed as a separate
dependency: see [`doped_spectroscopy/_vendored/spectroscopy/`
](doped_spectroscopy/_vendored/spectroscopy/), with the original licence
text in [`doped_spectroscopy/_vendored/LICENSE`
](doped_spectroscopy/_vendored/LICENSE) and full provenance (origin repo,
commit hash, exactly what was and wasn't vendored and why, modifications
made) in [`doped_spectroscopy/_vendored/README.md`
](doped_spectroscopy/_vendored/README.md). Every vendored file also carries
its own attribution header. Vendoring MIT code this way doesn't change
doped-spectroscopy's own licence — it stays MIT.

## Roadmap

1. **IR on pristine CdTe supercell** — validates the whole Phonopy chain
   (2 TO/LO modes, trivially checkable against literature).
2. **IR on v_Cd / Te_Cd neutral** — first "influence of the defect" result:
   activated modes, local vibrational modes.
3. **Raman** — same phonons, + dielectric finite differences via the
   vendored Phonopy-Spectroscopy maths; mode filtering by defect
   localisation.
4. **XAS** — Te and Cd K/L edges, site loop with distance-to-defect
   truncation; energy alignment scheme.
5. **NMR** — ¹²⁵Te/¹¹³Cd shifts vs distance-to-defect.
6. Charged defects (jellium caveats), configurational averaging, and a
   `doped` `DefectEntry`-native API once the file-level API is stable.

## Dev quickstart

```bash
pip install -e ".[phonons,tests]"
pytest
```
