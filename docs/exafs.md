# EXAFS with the FEFF backend

XANES and EXAFS are the same experiment at different distances from the
edge, but they are not the same calculation, and they do not produce the
same kind of object. This page covers what changes between the two, what
conventions the Fourier transform here uses (there are several in the
literature, and they disagree), and how to run the whole thing.

End to end, defect against bulk:

```bash
spec exafs setup --structure vCd0_CONTCAR --absorber-species Te \
    --cluster-radius 8.0 \
    --output-dir vCd0/exafs --defect-frac-coords 0 0 0 --max-radius 6.0
spec exafs setup --structure bulk_CONTCAR --absorber-species Te \
    --cluster-radius 8.0 --output-dir bulk/exafs
#  ... examples/feff_bluebear_submit.sh on each ...
spec exafs parse --dir vCd0/exafs --output vCd0_chi.json
spec exafs parse --dir bulk/exafs --output bulk_chi.json

spec exafs plot --input vCd0_chi.json --bulk bulk_chi.json \
    --output chi_k.png --k-weight 2                 # --mode exafs-k, the default
spec exafs plot --mode exafs-r --input vCd0_chi.json --bulk bulk_chi.json \
    --output chi_r.png --shells-structure vCd0_CONTCAR --shells-site 35
```

Nothing downstream of `parse` had to be taught about EXAFS: the result is
an ordinary `Spectrum`, and `--mode` selects a view of it.

`spec exafs` is this region's own subcommand -- FEFF-only (the VASP
supercell core-hole route has no path expansion, so no EXAFS), with the
region fixed, `--mode exafs-k` as its default view, and VASP's flags not
offered at all. The generic form is unchanged and still equivalent:

```bash
spec xas setup --backend feff --feff-spectrum EXAFS ...
spec xas parse --dir vCd0/exafs --output vCd0_chi.json
spec xas plot  --mode exafs-k --input vCd0_chi.json --output chi_k.png
```

One difference beyond the defaults: `spec exafs parse` refuses a directory
that was set up for XANES (and `spec xanes parse` an EXAFS one), instead of
writing the other quantity into a Spectrum JSON that then looks entirely
plausible. `spec xas parse`, being generic, still takes either.

## 1. XANES vs EXAFS: different physics, different FEFF machinery

| | XANES | EXAFS |
|---|---|---|
| Range above the edge | ~50–150 eV | hundreds of eV, to k ≈ 15–20 Å⁻¹ |
| Photoelectron | low energy, long mean free path | high energy, short mean free path |
| Scattering treated by | **`FMS`** — full multiple scattering | **`RPATH`** — path expansion |
| FEFF card | `XANES` | `EXAFS` |
| Sensitive to | site symmetry, oxidation state, empty-state structure | distances, coordination numbers, disorder |
| Natural output | μ(E) | χ(k), then \|χ(R)\| |

`FMS` inverts the full scattering matrix over the cluster; `RPATH` sums
scattering paths up to a maximum half-path length. This is not a speed
knob with the same answer at either end — it changes what the calculation
is. At low photoelectron energy the multiple-scattering series converges
slowly or not at all, so XANES needs the matrix inversion; at high energy
single and few-leg paths dominate, and the path expansion is both correct
and far cheaper. Using one where the other belongs gives a plausible
spectrum that is wrong in a way no convergence test will reveal.

`generate_xas_calculation(..., feff_spectrum="EXAFS")` selects
`MPEXAFSSet`, which sets `EXAFS`/`RPATH` and drops `FMS`. The defaults
were checked against `pymatgen`'s shipped `MPEXAFSSet.yaml` rather than
assumed; `tests/test_exafs.py` asserts on the generated `PARAMETERS`
file, so a change in pymatgen's defaults fails a test here rather than
silently changing the physics.

**Cluster radius should generally go up, not down, when moving to
EXAFS.** The path expansion is cheap per path, but the paths reach
further: a cluster sized for XANES truncates the outer shells that carry
the distance information EXAFS exists to give. `RPATH` costs much less
than `FMS` at the same radius, so this is usually affordable.

## 2. What `parse` returns for an EXAFS run

`kind="exafs"`, `units="A^-1"`, positions are k in Å⁻¹ — **not** energies.
The dispatch is on the manifest (`provenance.feff_spectrum`), so the same
`spec xas parse` command serves both.

### χ(k), not μ(E)

The FEFF output directory contains both `chi.dat` and `xmu.dat`. This
code prefers **`chi.dat`**, falling back to `xmu.dat`'s `wavenumber`/`chi`
columns, and records which was used in `metadata["chi_source"]`.

`chi.dat` is what `ff2chi` writes as the direct result of the path
summation, already tabulated against k on FEFF's own uniform k grid.
`xmu.dat`'s χ column is the same quantity re-tabulated onto the energy
grid, so recovering χ(k) from it means reading the k column and accepting
a non-uniform k spacing that then has to be interpolated. Both give the
same physics; `chi.dat` involves one fewer resampling. The fallback
exists because a run configured for both outputs, or an older/trimmed
output directory, may not have `chi.dat`.

### Alignment does not apply

The VASP backend has a real alignment problem (each core-hole supercell
has its own absolute energy zero). In k-space the question does not
arise: k is measured from each calculation's own edge, so spectra from
different runs are already on a common axis. `metadata["aligned"]` is
`True` with `alignment_method="not_applicable_k_space"`, rather than
claiming an alignment procedure that was never run.

## 3. The Fourier transform, and its conventions

`doped_spectra.exafs.fourier_transform` takes a k-space `Spectrum` and
returns an R-space one (`units="A"`). Three conventions have to be
pinned down, and different EXAFS packages pin them differently — a
transform with the wrong one produces a smooth, entirely plausible
\|χ(R)\| whose peaks are at the wrong distances.

**Kernel: e^(2ikR).** The factor of 2 is the out-and-back path of the
photoelectron. With a plain e^(ikR) every peak lands at twice its
distance. `tests/test_exafs.py` pins this against an analytic case: a
pure `sin(2kR₀)` must give a single peak at R₀, checked at R₀ = 1.5, 2.83
and 4.2 Å.

**Normalisation: kstep/√π**, on a uniform k grid of `kstep = 0.05` Å⁻¹
zero-padded to `nfft = 2048`, giving `ΔR = π/(nfft·kstep) = 0.0307` Å.
These are the IFEFFIT/Larch/Athena values, chosen so that peak positions
and amplitudes here are directly comparable with an Athena analysis of
measured data rather than off by an arbitrary scale.

**Window: a "sill" Hanning** — half-height exactly at `k_range`'s ends,
flat between `kmin + dk/2` and `kmax - dk/2`, as in IFEFFIT. `kaiser` is
a Bessel bell over the whole range (Larch's own construction; a Kaiser
window has no flat region by definition), and `rect` is a hard cutoff,
kept mostly to demonstrate the side lobes that motivate windowing at all.

The implementation is `numpy.fft` with these conventions written down and
tested, not a re-derivation. It was cross-checked against
[xraylarch](https://xraypy.github.io/xraylarch/) during development:
identical R grid, identical peak position, \|χ(R)\| agreeing to 1.8 × 10⁻³
relative (the residual traced to Larch snapping window boundaries onto
grid points with a truncating `int()`). Larch is *not* a dependency — it
is a heavy install for one well-defined integral — but it is the right
thing to check against, and the right thing to use for real fitting.

Original method: Sayers, Stern & Lytle, *Phys. Rev. Lett.* **27**, 1204
(1971).

### Peaks are not bond lengths

\|χ(R)\| peaks sit roughly 0.2–0.5 Å **below** the true distances, because
the scattering phase shift is not removed. Correcting it requires a
model of the phase for that absorber/scatterer pair — i.e. a fit, which
this module does not do. So:

- `metadata["phase_corrected"]` is `False`, always, and recorded.
- `plot_exafs_r` prints the caveat on the figure itself, not just in the
  docstring.
- `--shells-structure` marks *crystallographic* distances from
  `geometry.neighbour_shells`, as reference lines to compare against.
  They are drawn dashed and labelled as what they are; they are not
  fitted to the peaks, and a peak sitting slightly inside its marker is
  the expected behaviour, not a discrepancy.

Every transform parameter (`k_weight`, `k_range`, `window`, `dk`,
`convention`) is stored in the output spectrum's metadata, because none
of it is recoverable from the curve afterwards.

## 4. Plotting

```python
from doped_spectra.exafs import fourier_transform
from doped_spectra.plotting import plot_exafs_k, plot_exafs_r

plot_exafs_k({"v$_{Cd}^0$": chi, "bulk": chi_bulk}, k_weight=2, show_window=True)
plot_exafs_r({"v$_{Cd}^0$": chi, "bulk": chi_bulk}, shells=shells)
```

`plot_exafs_k` plots k^n·χ(k) — the weighting is applied to what is
drawn, and named in the y-axis label, so the figure states its own
convention. `plot_exafs_r` accepts either k-space input (transforming it
internally with the given options) or an already-transformed spectrum,
and refuses a mixture of the two, since overlaying a k axis and an R axis
on one set of axes produces a figure that is simply false.

Both use the house style (`docs/plotting.md`), and both reject a
`kind="xas"` spectrum: plotting μ(E) as though it were χ(k) is the one
mistake in this area that produces a completely believable figure.

## 5. What to look for in the CdTe test case

The v_Cd(0) supercell relaxes to a Te–Te dimer at ~2.83 Å across the
vacancy. In bulk CdTe there is no Te–Te contact at that distance. So the
Te-edge \|χ(R)\| for the defect should carry a first-shell contribution
near 2.83 Å (appearing somewhat lower, per the phase shift above) that
the bulk reference does not — the signature of the reconstruction, in the
observable an EXAFS measurement actually reports.
