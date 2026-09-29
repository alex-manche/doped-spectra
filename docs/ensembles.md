# Configuration ensembles and structural diagnostics

`doped_spectra.ensemble` combines existing spectra with explicit populations
or equilibrium weights for comparable configurations. `pair_distribution`
counts periodic neighbours and `diffraction` calculates powder XRD from
structures. All three use existing core dependencies. There is no PEARS,
DScribe, or dynasor installation requirement; diffraction imports pymatgen's
XRD calculator only when used.

## Average spectra with known populations

```python
from doped_spectra import average_spectra

# s_a and s_b are Spectrum objects from the existing technique parsers.
mean = average_spectra([s_a, s_b], weights=[0.7, 0.3])
```

Weights are finite, nonnegative populations and are normalized to sum to one.
Relative concentrations from `doped` can therefore be supplied, provided the
spectra use the corresponding intensity basis. For example, site fractions
weight spectra per absorbing site; configuration fractions weight spectra
per configuration. The function returns a population average, not an
absolute concentration-scaled signal. Inputs with zero population are saved
in provenance but do not constrain the result's grid or physical metadata.

For continuous spectra on different grids, choose a shared domain explicitly:

```python
import numpy as np

mean = average_spectra([s_a, s_b], [0.7, 0.3], grid=np.linspace(1.0, 4.0, 1001))
```

Linear interpolation is allowed only inside every contributing spectrum's
domain. Without `grid`, continuous grids must be identical. There is no
automatic trimming, extrapolation, or zero padding. Signed signals such as
transient absorption retain their signs and amplitudes.

Stick spectra retain every line, weighted and sorted, including labels.
Broadening the combined sticks is equivalent to broadening each contributor
with the same kernel and summing. Sticks and continuous curves cannot be
mixed in a single call; convert to a common representation first.

The API checks kinds, axis units, and recorded quantity, intensity basis,
intensity units, normalization and energy-reference conventions. It cannot
infer missing metadata or establish whether two calculations are physically
comparable. Set a common intensity basis and reference before averaging.
`Spectrum.normalised()` now records peak normalization so a mixture of raw
and peak-normalized results is rejected; older files may lack that record.
For meaningful populations, average raw compatible intensities and normalize
only the final result for display. An average of optical reflectivities is
a mean of the supplied observables, not an effective-medium optical model.

XAS contributors must already have `metadata['aligned'] = True`, e.g. from
`xas.align_spectra`. For EXAFS, average signed **chi(k)** before the Fourier
transform. Averaging its magnitude **|chi(R)|** loses interference and is
rejected. Source metadata is deep-copied into `mean.metadata['ensemble']`,
along with weights and interpolation provenance; the first member's defect
name or charge state is not assigned to the whole ensemble.

## Equilibrium populations of comparable configurations

```python
from doped_spectra import boltzmann_weights, thermal_average_spectra

weights = boltzmann_weights([0.0, 0.1], temperature=300, degeneracies=[1, 1])
# Approximately [0.97953, 0.02047]. Energies are total eV, NOT eV/atom.

mean = thermal_average_spectra(
    [s_a, s_b], energies_eV=[0.0, 0.1], temperature=300,
    degeneracies=[1, 1],
)
```

The weights are `g_i exp(-E_i / kT) / Z`, evaluated after subtracting the
minimum energy for numerical stability. Temperature must be greater than
zero. Degeneracies default to one and must be positive. The thermal wrapper
records energies, temperature, degeneracies and the total-energy convention.

Use total energies or total free energies of states with the same
composition, atom count, charge and comparable calculation settings. The
array API cannot check those assumptions. Per-atom energies produce the
wrong configuration populations. For different defect species or charge
states, obtain populations from a defect-thermodynamics calculation with
appropriate chemical potentials, Fermi level and degeneracies, then pass
those populations to `average_spectra`.

Equilibrium weights are not a kinetic model of quenched/trapped defects.
Equilibrium MD snapshots normally have equal weights: their sampling already
encodes the thermal distribution, so do not apply another Boltzmann factor.

## Periodic pair distributions

```python
from pymatgen.core import Structure
from doped_spectra.pair_distribution import (
    radial_distribution, average_radial_distribution,
)

structure = Structure.from_file('CONTCAR')
rdf = radial_distribution(
    structure, r_max=8.0, bin_size=0.05, species_pair=('Cd', 'Te'),
)
# rdf.radii: shell midpoints in angstrom
# rdf.g_r: dimensionless Te distribution around Cd
# rdf.coordination: cumulative Te neighbours per Cd, at rdf.bin_edges[1:]

# Omit species_pair for the total RDF. Average using known populations:
mean_rdf = average_radial_distribution(
    [structure, structure], weights=[0.7, 0.3], r_max=8.0,
)
```

All periodic images inside the cutoff are included, even when the cutoff
exceeds the cell dimensions. A one-atom cell therefore has neighbours. Only
the zero-distance self pair is excluded by the neighbour-list construction.
Identical-species pairs are counted in both directions; their partial RDF
equals the total RDF in a one-element crystal. Exact spherical shell volumes
are used, including the final shorter bin when needed. Structures must be
ordered and periodic in three dimensions, and requested species must exist.

Each structure's RDF is normalized by its own target species number density.
Ensemble averaging combines these individually normalized observables and
coordination numbers. It does not infer volume fractions. These are geometric
diagnostics, **not scattering-weighted experimental PDFs** or EXAFS transforms.

## Optional powder XRD workflow

```python
from doped_spectra.diffraction import xrd_spectrum
from doped_spectra.plotting import plot_comparison

xrd = xrd_spectrum(structure, wavelength='CuKa', two_theta_range=(5, 90))
plot_comparison({'structure': xrd}, fwhm=0.15, shape='gaussian', filename='xrd.png')
```

The result is a stick `Spectrum` with kind `xrd` and axis units `degree`
(2-theta). Calculate one spectrum per configuration, then use the same
ensemble functions. Match wavelength and angular range across members.

This uses pymatgen's unscaled intensities and divides by cell volume squared,
giving an invariant relative scale for equivalent supercell representations.
Individual patterns are not rescaled to a maximum of 100 before averaging.
This convention is not an absolute cross section or a quantitative phase
fraction calibration. Symmetry refinement is disabled so defect distortions
are retained. Element-specific Debye-Waller B factors in angstrom squared
can be supplied through `debye_waller_factors`; no thermal factors are inferred.

The model covers static powder Bragg diffraction, not diffuse scattering,
texture, crystallite-size effects or instrument physics. A trajectory average
of these Bragg patterns is not a full finite-temperature scattering model.
X-ray/neutron scattering-weighted PDF and trajectory structure factors remain
outside this implementation, pending validation of their normalization and
finite-Q/finite-size behaviour against an established scattering engine.

## Command line

```bash
spec ensemble --inputs a.json b.json --weights 0.7 0.3 --output mean.json
spec ensemble --inputs a.json b.json --energies 0 0.1 --temperature 300 --output thermal.json
# Optional: --degeneracies 1 2; --grid common_axis.txt (one position per line)

spec rdf --structure CONTCAR --species-pair Cd Te --r-max 8 --output rdf.json
spec xrd calculate --structure CONTCAR --wavelength CuKa --output xrd.json
spec xrd plot --input xrd.json --fwhm 0.15 --output xrd.png
```

Ensemble and XRD outputs use the existing Spectrum JSON format and plotting
commands. RDF JSON contains radii, bin edges, `g_r`, coordination and metadata.
Plot an averaged spectrum using its technique's existing plot command.
