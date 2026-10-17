# A universal potential on real CdTe force constants

`check.py` puts MACE-MPA-0 through the `mlip` engine (`backends/mlip.py`,
`--fill mlip`) against the DFT force constants of
`tests/data/CdTe_bulk_IR` (64 atoms, VASP 6.6.0, PBE, ENCUT = 450 eV), and
on the relaxed v_Cd(0) cell. It needs `pip install "doped-spectra[mlip]"`
(PyTorch and mace-torch); MACE downloads the MACE-MPA-0 weights (MIT) on
first use.

```bash
python check.py --output result.json      # about 20 minutes on a laptop CPU
```

Run on 2026-10-15 (mace-torch 0.3.16, torch 2.14.1 CPU, Intel i5-10210U, 4
threads, weights SHA-256
75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638):

| | result |
|---|---|
| guard, float64, 64 and 216 atoms: force-constant asymmetry | 4.1×10⁻⁵, 4.8×10⁻⁵ eV/Å² |
| guard, float32, 64 and 216 atoms | 2.5×10⁻⁴, 1.4×10⁻⁴ eV/Å² |
| forces against −dE/dx, float32, 64 and 216 atoms | 0.0021, 0.016 eV/Å |
| float32 Γ modes against float64 | 0.015 cm⁻¹ at most |
| one force call, 64 atoms, float64 | 0.83 s |
| Γ modes, the potential alone, against DFT | 2.1 cm⁻¹ mean, 6.8 largest; 139.3 → 138.4 |
| DFT within 3 Å of a Cd, the potential outside | 1.7 mean, 6.1 largest |
| DFT within 5 Å | 1.5 mean, 5.1 largest |
| validation gate, 5 atoms within 3 Å | fails: mean 2.04 cm⁻¹ against 2.0 |
| v_Cd(0): force at the DFT geometry | 0.52 eV/Å (dimer atoms), 0.09 beyond 5.1 Å |
| v_Cd(0) relaxed with it | dimer 2.83 → 4.10 Å; atoms move up to 0.70 Å |

The DFT displacement runs of the gate are written from the DFT force
constants by the tests' own helper (`tests/_harmonic.py`), so they hold the
DFT rows exactly; its held-out frames are the fixture's two displaced
statics.
