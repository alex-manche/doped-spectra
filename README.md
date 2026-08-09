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
| Raman | Finite-diff d(eps)/dQ via Phonopy-Spectroscopy | `raman.py` | external-dependency detection; wrappers TODO |
| NMR | LCHIMAG shieldings, LEFG quadrupolar | `nmr.py` | INCAR sets done; OUTCAR parser to pin against real output |
| XAS | Supercell core-hole (ICORELEVEL=2) | `xas.py` | site enumeration + absorber reordering done; POSCAR/POTCAR writer TODO |

## Licence note (decide before v0.1)

This package is MIT to stay compatible with a possible upstream contribution
to doped. Phonopy-Spectroscopy (Skelton group) is therefore treated as an
**external optional dependency** (install the fork separately), not vendored.
If we ever vendor its code, this repo must switch licence — keep the boundary
clean.

## Roadmap

1. **IR on pristine CdTe supercell** — validates the whole Phonopy chain
   (2 TO/LO modes, trivially checkable against literature).
2. **IR on v_Cd / Te_Cd neutral** — first "influence of the defect" result:
   activated modes, local vibrational modes.
3. **Raman** — same phonons, + dielectric finite differences via the
   Phonopy-Spectroscopy fork; mode filtering by defect localisation.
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
