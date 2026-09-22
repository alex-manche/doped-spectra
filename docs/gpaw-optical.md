# GPAW optical absorption and EELS

The optical workflow supports `backend="gpaw"` alongside VASP LOPTICS.
It uses GPAW's plane-wave ground state and **RPA dielectric response in
the long-wavelength limit (q→0)**. Absorption in cm⁻¹, the dimensionless
EELS loss function, and reflectivity use the same `DielectricFunction`
and `Spectrum` analysis as VASP.

The implemented scope is **neutral, nonmagnetic, ordered, 3D periodic
structures**, PBE/LDA ground states, and Cartesian x/y/z response.
Unlike the GPAW XAS route, optical calculations can have metallic
occupations; the response includes intraband transitions by default.
Charged or spin-polarized hosts, reduced-dimensional polarizabilities,
finite-q EELS, hybrid functionals, BSE excitons and non-RPA kernels are
not implemented. GPAW can do more than this wrapper currently exposes.

## Setup and execution

GPAW, ASE and PAW datasets are needed on the compute host. Setup and
parsing work without GPAW. The generated runner has been exercised with
GPAW 26.7.0 using the legacy plane-wave calculator.

Create `calculator.json`, choosing a k mesh explicitly:

```json
{
  "mode": {"name": "pw", "ecut": 400},
  "xc": "PBE",
  "kpts": [4, 4, 4],
  "nbands": -60,
  "occupations": {"name": "fermi-dirac", "width": 0.01}
}
```

These values are starting points, not converged settings for every material.
`nbands=-60` asks GPAW for 60 extra empty bands. Positive values specify
the total band count. `kpts` currently accepts a list of three positive
mesh integers. A single Gamma point is accepted with a warning.

Optionally create `response.json`:

```json
{
  "ecut": 80,
  "eta": 0.1,
  "frequencies": [0.1, 0.2, 0.5, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30],
  "hilbert": false,
  "intraband": true,
  "rate": 0.1
}
```

The deliberately short grid above illustrates the format; use a much denser
grid for a spectrum. All energies and broadenings are in eV. The response
`ecut` controls the dielectric matrix, independently of the ground-state
plane-wave cutoff. Without a response file, the grid runs from 0.1 to 30 eV
in 0.1 eV steps, with `ecut=50`, `eta=0.1`, `rate=0.1`, `intraband=true`,
`hilbert=false` and `nblocks=1`.

A GPAW nonlinear grid is also accepted, for example
`{"type":"nonlinear","domega0":0.05,"omega2":10,"omegamax":30}`.
`hilbert=true` requires this nonlinear form. It includes zero frequency;
for metals use a positive explicit grid to avoid the divergent DC dielectric
response. Optional response `nbands` must include empty states and cannot
exceed the number stored in the ground-state calculation.

```bash
spec optical setup --backend gpaw --structure relaxed.cif \
    --gpaw-settings calculator.json --gpaw-response-settings response.json \
    --output-dir optical-gpaw

# On the GPAW compute host:
python optical-gpaw/run_gpaw_optical.py

spec optical parse --dir optical-gpaw --quantity absorption
spec optical parse --dir optical-gpaw --quantity eels --component xx
spec optical plot --input optical-gpaw/optical_eels.json --output eels.png
```

`--dry-run` previews setup. Neutral doped entries can supply the structure
through `--from-json` / `--defect-entry`; source INCAR settings are not
translated. VASP settings such as `--potcar`, `--incar`, `--nbands`,
`--kpoints`, and `--u-sweep` are rejected on the GPAW route. Use the GPAW
JSON settings for band counts and k meshes. Existing VASP commands still
require an explicit `--kpoints` choice.

The runner performs SCF, fully diagonalizes the plane-wave Hamiltonian
to obtain the requested empty states, writes `optical.gpw` with
wavefunctions, and evaluates all three response directions. Setup fixes
band and domain parallelization to one for full diagonalization; k-point
parallelization can be configured. MPI execution is not yet validated here.

## Local fields, units and provenance

`dielectric.npz` contains the energy grid, three complex Cartesian
responses both with and without local-field effects, the GPAW version,
and the setup fingerprint. Parsing checks the fingerprint against both
the JSON inputs and `optical_manifest.yaml`, rejects malformed data and
stale exports, and needs neither GPAW nor the large `.gpw` file.

GPAW parsing defaults to **with local-field effects**. Select the other
export without recomputing:

```bash
spec optical parse --dir optical-gpaw --quantity eels --no-local-field-effects
```

VASP LOPTICS parsing provides the independent-particle response without
local-field effects and rejects `--local-field-effects`. Match this choice
when comparing engines. Backend, response settings, local-field choice
and q vector are preserved in the resulting `Spectrum` JSON.

Absorption is computed from the complex refractive index, and EELS as
`Im(-1/epsilon)`. The `xx`, `yy` and `zz` components use their corresponding
Cartesian responses. The existing `isotropic` convention first averages
the dielectric diagonal and then derives the requested quantity; it is an
approximation, not an orientational average of the nonlinear absorption or
loss function. Off-diagonal tensor components are **not computed** and are
stored as NaN in the Python dielectric container, with explicit metadata.
Derived spectra use only the computed diagonal and contain finite values.

## Python API

```python
from doped_spectra.optical import (
    generate_optical_calculation, parse_optical_calculation,
    absorption_coefficient, energy_loss_function,
)

generate_optical_calculation(
    structure, "optical-gpaw", backend="gpaw",
    gpaw_settings={"kpts": [4, 4, 4], "nbands": -60},
    gpaw_response_settings={"ecut": 80, "eta": 0.1},
)
# Run run_gpaw_optical.py on the compute host, then:
diel = parse_optical_calculation("optical-gpaw", local_field_effects=True)
absorption = absorption_coefficient(diel)
eels_x = energy_loss_function(diel, component="xx")
```

## Validation and convergence

Unit tests cover settings, malformed/stale exports, independent analytical
formulas, local-field selection, metadata, CLI setup/parse/plot, and the
generated runner's API contract. Opt-in real silicon and aluminum calculations
check execution and compare the shared EELS formula directly with GPAW's
`get_eels_spectrum()` for both local-field choices:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DOPED_SPECTRA_RUN_GPAW_TEST=1 \
    python -m pytest -q tests/test_optical_gpaw.py
```

These coarse calculations are smoke tests, not converged spectral benchmarks.
Converge the ground-state cutoff, k mesh, empty bands, response cutoff,
frequency grid and broadening for the material and energy window. PBE/LDA
band-gap errors and the absence of excitonic effects remain physical
limitations; matching software outputs does not validate peak positions
against experiment.

The implementation follows GPAW's [dielectric-response tutorial](https://gpaw.readthedocs.io/tutorialsexercises/opticalresponse/dielectric_response/dielectric_response.html),
[response theory](https://gpaw.readthedocs.io/documentation/tddft/dielectric_response.html),
and [`DielectricFunction` API](https://gpaw.readthedocs.io/_modules/gpaw/response/df.html).
