# GPAW K-edge XAS / XANES

`backend="gpaw"` adds a periodic transition-potential route to the shared
XAS workflow. It writes one calculation per inequivalent absorber, keeps
the original structure/site indices, and combines exported spectra with
the same multiplicities and distance truncation as VASP and FEFF.

The initial supported scope is **K edges, non-magnetic closed-shell hosts,
and neutral defect charge states**, using the legacy finite-difference
calculator with PBE or LDA. Half and full core holes are available. This
is separate from the [GPAW optical absorption/EELS workflow](gpaw-optical.md).
GPAW IR, Raman, NMR and EXAFS remain unsupported. For XAS, L edges,
metallic occupations, magnetic/charged hosts, PW/LCAO and Haydock recursion
are not implemented. Unsupported calculator choices are rejected; the
generated runner also checks that the converged electron count matches the
requested core hole and that no state above GPAW's XAS band cutoff is
occupied.

## Setup, run, parse, plot

Writing inputs and parsing exports require only doped-spectra's core
dependencies. On the compute host, separately install GPAW, ASE and the
standard PAW datasets, following the [GPAW installation instructions
](https://gpaw.readthedocs.io/install.html). GPAW is not installed by
`doped-spectra[all]`: it needs a suitable compiled scientific environment.
Written against the **GPAW 26.7.0** API. The scripts use
`GPAW(..., legacy_gpaw=True)` and `gpaw.xas.XAS`, following
the [current GPAW XAS tutorial
](https://gpaw.readthedocs.io/tutorialsexercises/opticalresponse/xas/xas.html).

For example, for an oxygen K edge:

```bash
spec xanes setup --backend gpaw --structure relaxed.cif \
    --absorber-species O --output-dir oxygen-xas

# On a GPAW host. Each script locates its own inputs, independent of cwd.
for site in oxygen-xas/site-*; do
    python "$site/generate_setup.py"   # serial atomic PAW dataset generation
    python "$site/run_gpaw.py"         # SCF, empty bands and XAS export
done

spec xanes parse --dir oxygen-xas
spec xanes plot --input oxygen-xas/xas_spectrum.json --output oxygen-xas.png
```

`spec xas setup --backend gpaw` is equivalent. The existing defaults
remain VASP for `xas`, FEFF for `xanes`, and FEFF only for `exafs`.
Use `--dry-run` to inspect the files. `--from-json` / `--defect-entry` can
supply a neutral doped entry; use a relaxed structure override when that
entry only contains an unrelaxed generated supercell. Source INCAR
settings are not translated into GPAW settings.

Each site contains `gpaw_input.json`, `generate_setup.py`, and
`run_gpaw.py`. The first script generates an element-specific `hch1s`
or `fch1s` dataset in that directory. The second applies it to **only the
selected atomic index**, runs SCF with all requested bands converged,
writes `gpaw.txt` and `xas.gpw` (including wavefunctions), then exports
`xas.npz`. The export contains energies in eV and three Cartesian
polarisation curves; parsing averages `(xx + yy + zz) / 3`. It records
the GPAW version and checks the input fingerprint to reject stale exports.
The spectra are already broadened; do not apply stick broadening again.

PAW generation must succeed for the chosen element/core shell, and the
resulting dataset must be validated. Input generation alone does not
establish that a dataset is suitable for a particular material or deep edge.

## Convergence and calculator settings

Defaults are starting values: `h=0.2` Å, Gamma sampling, `nbands=-40`
(40 extra empty bands), PBE, and a half core hole. Converge the supercell
size, grid spacing, k mesh and number of empty bands for the spectral
window of interest. A large defect supercell can require many more bands.

Pass a JSON file with `--gpaw-settings`, for example:

```json
{"h": 0.18, "nbands": -100, "kpts": [2, 2, 2], "xc": "PBE"}
```

Use `--gpaw-core-hole 1.0` for a full hole or `--gpaw-fwhm 0.7` for a
Gaussian FWHM of 0.7 eV. `convergence.bands="all"` is required: converging
only occupied bands is insufficient for this method. Band and k-point
parallelisation are fixed to one; GPAW domain parallelisation remains
available. GPAW's `charge=0` follows its transition-potential convention;
no compensating excited electron is added by this wrapper. This is not
the VASP `method="xch"` workflow. The generated core hole changes the
core charge even though the input host has a neutral defect charge state.

VASP/FEFF options (`--potcar`, `--incar`, `--nbands`, `--kpoints`,
`--corehole`, etc.) are rejected on the GPAW route. Put GPAW's `nbands`
and `kpts` in its JSON settings instead. Calculator objects are not
serialised; the settings must be JSON-compatible.

## Energy reference and chemical shifts

Without DKS references, GPAW is called with `dks=0`: each site's first
transition defines its own zero. Spectra and their total carry
`aligned=False`; parsing warns. Neither a comparison with bulk nor a shift
applied to that total can recover the missing *site-dependent* chemical
shifts.

**A `dks=0` spectrum is not a usable line shape.** GPAW weights every
transition by its shifted energy (`f ~ eps_n + dks - min(eps_n)` in
`gpaw/xas.py`), so `dks=0` does not merely move the axis: near-edge
intensities are scaled by a relative energy of a few eV instead of the true
absolute threshold of hundreds of eV, and the first transition comes out
exactly zero. The distortion cannot be undone afterwards, because undoing
it needs the absolute energy that is missing in the first place. Treat the
unaligned output as an interface check, and supply DKS energies for any
spectrum that will be interpreted.

To align before averaging, calculate the DKS transition energy separately
for **each calculated absorber**: the full-core-excited minus ground-state
total energy, including GPAW's atomic reference energies. The linked GPAW
tutorial describes the separate spin-polarised excited-state calculation,
occupations and reference-energy terms. doped-spectra does not perform
those extra calculations automatically. Supply their results in eV as a
JSON object keyed by original site index:

```json
{"4": 532.77, "7": 533.12}
```

Pass it with `--gpaw-dks-energies dks.json` at setup. Keys must match all
calculated sites in the manifest; truncated far sites use their
representative's reference. Values are passed to GPAW's spectrum routine
itself, since they can affect oscillator strengths as well as the axis.
The parser then records `alignment_method="gpaw_dks"` and combines the
full shifted energy ranges with zero extension outside each site's grid.
Changing references requires regenerating and rerunning the scripts.
Calculated absolute thresholds still have systematic errors relative to
experiment, and different backends need consistent physical assumptions.

## Python and doped integration

```python
from doped_spectra.xas import generate_xas_calculation, parse_xas_calculation

# structure is a relaxed pymatgen Structure, including one obtained from doped.
generate_xas_calculation(
    structure, None, "O", "oxygen-xas", backend="gpaw",
    gpaw_settings={"h": 0.18, "nbands": -100, "kpts": [2, 2, 2]},
    gpaw_core_hole=0.5, gpaw_fwhm=0.5,
)
# Run the generated scripts on the GPAW host, then:
result = parse_xas_calculation("oxygen-xas")
total, sites = result["total"], result["sites"]
```

For a relaxed `.gpw` file, use GPAW's `restart` and
`pymatgen.io.ase.AseAtomsAdaptor.get_structure(atoms)` in an environment
with GPAW installed, then pass that structure to the API. The CLI's
`--structure` accepts pymatgen-readable structure files, not `.gpw`.

This complements [doped's basic GPAW support, merged on 20 September 2026
](https://github.com/SMTG-Bham/doped/pull/149). It does not depend on its
new relaxation classes: the shared boundary is the relaxed structure and
defect metadata. GPAW's GPL source is not vendored by doped-spectra.

## Validation status

`tests/test_xas_gpaw.py` exercises input generation, the generated runner
through API doubles, malformed/stale exports, per-site DKS alignment,
weighted averaging, distance truncation and CLI setup/parse/plot.
The runner's occupation guard is covered against the electron counts a
transition-potential calculation actually produces (`nvalence - core_hole`,
with the deficit on the highest occupied band), including a degenerate VBM
that splits it and a metallic case that must still be refused.

Most tests use synthetic spectra. The opt-in execution test also generates
the oxygen 1s PAW dataset and runs a real isolated H2O calculation through
the generated scripts. Its coarse grid and six extra bands make it an
execution check, not a converged spectral benchmark. **It has not been run
since the occupation guard was corrected** -- that guard rejected every
core-hole calculation, so no end-to-end GPAW XAS run can have succeeded
before the fix. Run it before relying on this route:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DOPED_SPECTRA_RUN_GPAW_TEST=1 \
    python -m pytest -q tests/test_xas_gpaw.py
```

A material-specific convergence study is still needed before treating
a solid's generated spectrum as validated physics; MPI execution has not
been benchmarked here.
