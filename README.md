# doped-spectroscopy

Simulated spectroscopy (IR, Raman, NMR, XAS, XPS, UV-Vis/EELS, valence-band
photoemission, photoluminescence) of doped/defective solids from
VASP (≥ 6.6.1), designed to interoperate with
[doped](https://github.com/SMTG-Bham/doped): take the relaxed defect
supercells that doped produces, generate the spectroscopy inputs, parse the
outputs, and compare pristine vs doped spectra.

**Status: private prototype.** First test system: CdTe (the doped tutorial
material — v_Cd, Te_Cd, Cd_i, ...).

**New to this package? Start with [`docs/tutorial.md`](docs/tutorial.md)**
— installation, a complete CdTe walkthrough with real numbers, and a
pitfalls section written from what actually went wrong while developing
this package (`NCORE` for LEPSILON, under-converged `NBANDS` silently
emptying a spectrum, THz vs cm⁻¹, ...).

### Command line

Every technique also works without writing any Python, via a single
`spec` executable (`pyproject.toml`'s `[project.scripts]`,
`doped_spectroscopy/cli.py`):

```bash
spec info                                          # what's installed, what's usable -- run this first
spec ir setup --structure CONTCAR --output-dir ir/  # write VASP inputs
#  ... run VASP yourself ...
spec ir parse --dir ir/ --output ir/spectrum.json   # VASP output -> Spectrum JSON
spec ir plot --input ir/spectrum.json --output ir.png
spec report --defect xps=defect/xps --defect-frac-coords 0 0 0 \
    --structure defect_CONTCAR --output-dir report/   # automatic bulk-vs-defect
                                                        # analysis, no manual fwhm/xlim
```

`spec <technique> --help` (`ir`/`raman`/`nmr`/`xps`/`xas`/`optical`/
`photoemission`/`pl`) lists every stage and flag; `--incar KEY=VALUE`
(repeatable) forwards any INCAR tag the CLI doesn't have its own flag
for; `--dry-run` shows exactly what `setup` would write without writing
it. See the tutorial above for a full walkthrough.

## Design

Each technique lives in its own module and follows the same contract:

```
inputs.py     ->  INCAR sets per technique (doped-style overridable defaults)
<technique>.py ->  workflow helpers + parse to a common `Spectrum` object
plotting.py   ->  pristine-vs-doped stacked/overlaid comparisons
```

| Technique | VASP route | Module | Status |
|-----------|------------|--------|--------|
| IR | Phonopy phonons + LEPSILON Born charges | `ir.py` | setup (`generate_ir_calculation`, now also writing `ir_manifest.yaml` for `vasp_binary` provenance) + parse (`parse_force_sets`/`parse_born_charges`/`gamma_point_ir_spectrum`) wired; **pinned against a real VASP 6.6.0 calculation** (`tests/data/CdTe_bulk_IR/`, CdTe bulk 64 atoms) — Z*(Cd) = +2.335 (isotropic), eps_inf = 8.72, exactly one triply-degenerate IR-active mode (139.3 cm⁻¹, intensity 2.92) with the other 186 modes exactly IR-silent (zinc-blende T2 selection rule); `parse_born_charges` gained an `OUTCAR` fallback (`pymatgen.io.vasp.outputs.Outcar.read_lepsilon()`) alongside its original `vasprun.xml` path, since the real fixture ships an `OUTCAR` for the Born-charges step |
| Raman | Finite-diff d(eps)/dQ via vendored Phonopy-Spectroscopy maths | `raman.py` | array layer (`generate_raman_displacements`/`collect_dielectric_tensors`/`raman_spectrum`) + setup/parse layer (`generate_raman_calculation` writes `raman_manifest.yaml` for `parse_raman_calculation` to reload, mirroring `ir.py`'s `phonopy_disp.yaml`) wired; mode filtering via `phonons.localization_ratio`/`participation_ratio`/`geometry.sites_within`, plus **mode-character analysis** (`phonons.mode_character`/`rank_modes_by_character`/`geometry.find_shortest_pair`, `raman.character_filter`) — see the note below for why frequency/localisation alone aren't enough; needs pinning against a real VASP 6.6.x `vasprun.xml` (same status IR was in before the fixture above) |
| NMR | LCHIMAG shieldings, LEFG quadrupolar | `nmr.py` | setup (`generate_nmr_calculation`, writing `nmr_manifest.yaml`) + parse (`parse_nmr_calculation` -> `NMRResult`) wired for both routes; referencing (`nmr_shifts`, internal/self or absolute) and the distance-to-defect analysis (`shifts_vs_distance` + `plotting.plot_shifts_vs_distance`) done; **shielding (LCHIMAG) parsing is pinned against a real VASP 6.6.0 `OUTCAR`** (`tests/data/CdTe_bulk_LCHIMAG_OUTCAR`, CdTe bulk 64 atoms) via a hand-rolled parser of VASP's own "CSA tensor" block — this replaced pymatgen's `Outcar.read_chemical_shielding()`, which crashes (`IndexError`) against real output; EFG (LEFG) still goes through pymatgen and is **still unverified against real output** (no real LEFG `OUTCAR` available yet — see `nmr.py`'s module docstring) |
| XAS | Supercell core-hole (ICORELEVEL=2) | `xas.py` | setup (`generate_xas_calculation`, writing split-absorber `POSCAR`/`POTCAR` + `xas_manifest.yaml`, with distance-to-defect truncation) + parse (`parse_xas_calculation` -> per-site + multiplicity-weighted total `Spectrum`) + mandatory energy alignment (`align_spectra`; `plotting.plot_xas_comparison`/`plot_xas_vs_distance` warn rather than silently plot unaligned spectra) wired; **written and tested against VASP 6.6.0**, and a real `ICORELEVEL=2` `OUTCAR` (`tests/data/CdTe_bulk_XAS_TeK_OUTCAR`) confirmed the parser reads real output cleanly but also surfaced a real bug: left at VASP's ground-state-default `NBANDS`, the spectrum was 998/1000 exactly zero (too few empty conduction-band states) — `generate_xas_calculation` now defaults `NBANDS` generously via `resolve_nbands` (shared with `optical.py`, not duplicated) and warns on a Gamma-only k-mesh too, both documented in the module docstring; see `tests/data/README.md` for the fixture's full story and what's still *not* pinned (real spectrum values, since this specific fixture's spectrum isn't physically meaningful) |
| XPS | Core-level eigenvalues: `ICORELEVEL=1` (initial-state, one cheap calc) or `ICORELEVEL=2` (final-state, core-hole per site) | `xps.py` | setup (`generate_xps_calculation`) + parse (`parse_xps_calculation` -> `XPSResult`) wired for both routes; the `final_state` route *calls* `xas.generate_xas_calculation` directly rather than re-implementing the supercell-core-hole machinery (site enumeration, split-absorber `POSCAR`/`POTCAR`, distance truncation) a second time. Built around **core-level shifts**, not absolute binding energies (`core_level_shifts`/`shifts_vs_distance` + `plotting.plot_core_level_shifts`) — see the note below and `xps.py`'s module docstring part 1; also **written and tested against VASP 6.6.0**, and `ICORELEVEL=1` (initial-state) is now **pinned against a real OUTCAR** (`tests/data/CdTe_bulk_ICORELEVEL1_OUTCAR`: identical core levels across every site of a species, Cd 3d = 387.5652 eV, Te 3d = 551.7828 eV) — `ICORELEVEL=2` (final-state) is not yet separately pinned |
| UV-Vis / EELS | Frequency-dependent dielectric function (`LOPTICS`) | `optical.py` | setup (`generate_optical_calculation`, `NBANDS`/k-mesh treated as convergence parameters, not cosmetic defaults — see the note below) + parse (`parse_optical_calculation` -> `DielectricFunction`) wired; absorption coefficient/reflectivity/EELS loss function (`absorption_coefficient`/`reflectivity`/`energy_loss_function`) all derived from the same parsed tensor via `dielectric.py` (shared with `xas.py`'s SCH intensities, not duplicated); the deliverable is **sub-gap absorption** from defect in-gap states (`subgap_absorption` + `plotting.plot_subgap_absorption`) — independent-particle approximation only, no excitons (BSE not implemented, see `optical.py`'s module docstring part 6); **written and tested against VASP 6.6.0** |
| Photoemission (valence band, UPS/XPS/HAXPES) | Projected DOS (`LORBIT=11`) weighted by photoionisation cross-sections via [Galore](https://github.com/SMTG-UCL/galore) (Scanlon Materials Theory Group) | `photoemission.py` | setup (`generate_pdos_calculation`, required dense k-mesh, `ISMEAR=-5`→`0` fallback on a Gamma-only mesh) + parse (`photoemission_spectrum`, delegating to `galore.process_pdos` — called directly, not reimplemented) wired for all three regimes (`REGIMES`: UPS `"he2"`, XPS `"alka"`, HAXPES `"yeh_haxpes"` or an arbitrary keV via the Scofield fit); the deliverable is **`compare_bulk_defect_pdos`** (bulk-vs-defect overlay + in-gap excess weight, mirroring `optical.subgap_absorption`'s excess-vs-bulk pattern) plus an atom-subset projection (`atom_subset_photoemission_spectrum`, e.g. a defect's own dimer atoms — composed from pymatgen's per-site DOS + Galore's own broadening/weighting primitives, since Galore's own file-reading shortcut only groups by whole element, see `photoemission.py`'s module docstring part 4); plotting via `plotting.plot_photoemission_comparison`/`plot_photoemission_regimes`. **`occupied_only=True` (default)** truncates the DOS to the occupied side (before broadening/weighting, not after — see the module docstring) since UPS/XPS/HAXPES can never show unoccupied states — a real bug caught on Na4Fe3(PO4)2(P2O7) (PBE+U gap 3.0 eV), where the naive spectrum's dominant peak was an empty, in-gap minority-spin Fe 3d state; invisible on CdTe's own narrow ~0.7 eV gap, which is why it went unnoticed there. A related, separate pitfall on the same system: semi-core POTCARs (`_pv`/`_sv`) can leave enormous-cross-section semi-core states (e.g. Fe 3p) dominating the whole spectrum — `occupied_only` doesn't catch this (they're occupied, just implausibly deep), so an explicit `xmin`/`xmax` window is needed; a heuristic warning fires when no `xmin` is given and suspiciously deep density is present. **Not the same physics as XPS above** — that module is core levels, this one is the valence band under a given photon source (see `photoemission.py`'s module docstring part 0 and `xps.py`'s cross-reference). Galore is an **optional** dependency (`pip install "doped-spectroscopy[photoemission]"`) and is **GPL v3, not MIT** — never vendored, only imported at runtime if installed (see `photoemission.py`'s module docstring part 1); citation: Jackson, A. J. et al., Galore, https://github.com/SMTG-UCL/galore; cross-sections from Yeh, J.J. and Lindau, I. (1985), *At. Data Nucl. Data Tables* 32, 1-155, and J. H. Scofield (1973), LLNL Report UCRL-51326. No `tests/data/` fixture has a usable PDOS `vasprun.xml` yet — see the named TODO in `tests/test_photoemission.py` |
| Automated bulk-vs-defect analysis (no manual `fwhm`/`xlim` tuning) | — (post-processing layer over every technique above) | `report.py` / `windows.py` | `analyse_defect(bulk_dirs, defect_dirs, defect_frac_coords, output_dir, ...)` parses whatever technique directories are actually given (any subset of `ir`/`raman`/`nmr`/`xps`/`xas`/`optical`/`photoemission` — a missing one is skipped, not an error, so it works identically whether all seven or just one is available) and writes `{technique}_overview.png` + `{technique}_zoom_<n>.png` figures plus a `summary.md` (windows found, their score, and up to 5 dominant lines per window with atomic assignment — species/site index/distance-to-defect — where available). The two pieces of judgement this removes from the caller: **`windows.interesting_windows(spectrum, reference=None, threshold=0.05, ...)`** finds the regions actually worth looking at — a connected-region bulk-vs-defect difference above `threshold` when a reference `Spectrum` is given (`ir`/`raman`/`optical`/`photoemission`, none of which have a cross-supercell energy-zero problem), or IQR-outlier peak detection on the spectrum's own peaks otherwise (`nmr`/`xps`, whose *internal* referencing already produces a shift spectrum with no separate bulk `Spectrum` to diff against — see `report.py`'s module docstring for exactly which technique gets which method and why, including why `xas` deliberately never gets the bulk-diff method even if a bulk directory is given); and **`windows.default_broadening_fwhm(spectrum)`** picks a technique-appropriate broadening width from the spectrum's own peak spacing/spread (a fraction of the median nearest-neighbour spacing or the position spread, whichever is smaller, clipped to a per-technique physically-reasonable instrumental range) instead of one hardcoded number that happens to suit XPS (`~0.15 eV`) or NMR (`~200 ppm`) but not the other. Photoluminescence is out of scope (it compares ground/excited states of the *same* defect, not a bulk/defect pair — call `plotting.plot_configuration_coordinate_diagram` directly). Both functions are independently public/testable; validated on synthetic known-answer cases (a single line moved in an otherwise-identical massif → exactly one window, centred on it) and on scenarios built to match real, previously hand-identified v_Cd(0)/CdTe results (Te 3d XPS shoulders at -0.47/+0.53 eV, NMR dimer shifts at +18000/-25000 ppm, the 153.6 cm⁻¹ Raman mode) |
| Photoluminescence (1D configuration-coordinate model) | Static-energy points along the ground↔excited linear path (`doped.utils.configurations.get_path_structures`, extrapolation included) → parabolic PES fits → 1D Franck-Condon lineshape | `photoluminescence.py` | physics core (`delta_Q` — delegates to `doped.utils.configurations.get_dQ`, a hard dependency, not reimplemented; `huang_rhys_factor`/`relaxation_energy`; `effective_frequency` — a `numpy.polyfit` parabola fit, verified to reproduce `nonrad.ccd.get_omega_from_PES` exactly) wired; setup/parse (`generate_cc_calculation` + `parse_cc_calculation`, the latter flagging a branch whose harmonic fit residual is large relative to one vibrational quantum) wired; the PL lineshape (`pl_spectrum`) implements the standard single-effective-mode, harmonic, linearly-coupled Franck-Condon progression, **including the exact closed-form finite-temperature thermal generating function** (Bessel-function based, not the cheaper `S·coth` broadening-only approximation) for "population of initial vibrational levels, Boltzmann distribution" — verified numerically (Σ weights = 1 at every T; T→0 limit reproduces the plain Poissonian formula); plotting via `plotting.plot_configuration_coordinate_diagram` (the canonical two-parabola figure) and `plotting.plot_pl_spectrum`. **`nonrad` (MIT, `pip install nonrad`) was investigated but deliberately not made a runtime dependency** — its `ccd.py` utilities are small, easily-reproduced (and reproduced-and-verified here) functions; its genuinely hard-to-reproduce value (electron-phonon coupling, non-radiative capture *rates*) is out of scope for this module by design — see `photoluminescence.py`'s module docstring part 0. **Limits, stated explicitly**: 1D/single-effective-mode/harmonic — breaks down for strongly anharmonic or multi-mode-coupled defects, for which `CarrierCapture.jl` (not reimplemented) is the appropriate tool; a real, published example of exactly this failure mode is cited directly (Kavanagh et al., *ACS Energy Lett.* 6, 1533 (2021), CdTe's own V_Cd metastable Te-dimer↔tetrahedral transformation). No non-radiative capture rates are computed (use `nonrad`/`CarrierCapture.jl` directly). Validation against Kavanagh et al.'s Zenodo CC-diagram data (DOI [10.5281/zenodo.4541602](https://doi.org/10.5281/zenodo.4541602)) is a named TODO — checked directly: not already present anywhere in this environment, and the archive is 4.8 GB, not fetched here; citations: Alkauskas, Yan & Van de Walle, *Phys. Rev. B* 90, 075202 (2014); Alkauskas et al., *New J. Phys.* 16, 073026 (2014); Turiansky et al. (`nonrad`), *Comput. Phys. Commun.* 267, 108056 (2021); Kim, Park & Walsh (`CarrierCapture.jl`), https://github.com/WMD-group/CarrierCapture.jl |

NMR has two first-rank routes, not a primary/secondary split — which one
applies depends on the nucleus, not on maturity: **CdTe** itself (¹¹³Cd,
¹²⁵Te — both spin-1/2) has no quadrupole moment at all, so the shielding
route (LCHIMAG) is the *only* one that ever applies to the host lattice;
**CdTe:Cl** (³⁵Cl, spin-3/2, substituting on the Te site) is quadrupolar, so
the EFG route (LEFG) applies there instead, and is a defect-only signal by
symmetry — a perfect zinc-blende site sits on a T_d point, which forces the
EFG tensor to vanish exactly, so any nonzero EFG at/near a Cl_Te is directly
a measure of how much the local defect environment (e.g. pairing with a Cd
vacancy into the compensated "A-center", V_Cd-Cl_Te) breaks that symmetry.
See `nmr.py`'s module docstring for the full picture, and
`nmr.QUAD_EFG_MOMENTS`/`nmr.quad_efg_for` for the quadrupole-moment lookup
(Cl plus a couple of common III-V-adjacent dopants) the EFG route needs.

**NMR shielding parsing is now pinned against real VASP 6.6.0 output, not
just synthetic/regex-matched fixtures.** A real LCHIMAG `OUTCAR`
(`tests/data/CdTe_bulk_LCHIMAG_OUTCAR`) showed that pymatgen's
`Outcar.read_chemical_shielding()` doesn't match actual VASP output at all
— it expects a "valence only" sub-table that isn't there, and
`Outcar.__init__` calls it unconditionally the moment it sees `LCHIMAG=T`,
so even constructing `Outcar()` on a real shielding OUTCAR used to crash.
`nmr.py` now parses VASP's own "CSA tensor (J. Mason...)" block directly as
text instead. Two things worth knowing if you use this: (1) VASP reports
**both** an EXCLUDING-G=0 and an INCLUDING-G=0 convention side by side for
every site — `NMRResult`/`NMRSiteResult` expose both explicitly (default:
including G=0), and `nmr_shifts` refuses to reference two results that used
different conventions, since the G=0 term is a sample-shape-dependent
additive constant that only cancels when both sides agree; (2) EFG (LEFG)
parsing still goes through pymatgen and is *not* similarly verified — no
real LEFG `OUTCAR` was available to check whether `read_nmr_efg` has the
same class of bug, so treat it as unverified until one is added under
`tests/data/`. See `nmr.py`'s module docstring for the full story.

XAS's `ICORELEVEL=2` tags (`CLNT`/`CLN`/`CLL`/`CLZ`, `CH_LSPEC`/`CH_SIGMA`/
`CH_NEDOS`/`CH_AMPLIFICATION`) were checked against the VASP wiki and are
believed correct for **6.6.0**, which `xas.py` was written and tested
against; they were *not* separately re-checked against a 6.6.1 changelog,
so treat 6.6.1 (or later) as unverified until someone runs it and checks
back against `xas.py`'s module docstring ("What's confirmed vs not").

**XAS needs a generous NBANDS and a real k-mesh, for the same reason
UV-Vis/EELS does.** An X-ray absorption spectrum is the matrix element into
*empty* conduction-band states — leaving `NBANDS` at VASP's ground-state
default silently starves it exactly the way `LOPTICS` does (see the
UV-Vis/EELS note below), which is what a real `ICORELEVEL=2` `OUTCAR`
(`tests/data/CdTe_bulk_XAS_TeK_OUTCAR`) demonstrated directly: left at the
default (`NBANDS=346` for `NELECT=577`, only ~57 unoccupied bands), the
spectrum came back 998/1000 exactly zero. `xas.resolve_nbands` (shared with
`optical.generate_optical_calculation`, not duplicated) now computes a
generous default the same way for both, and `generate_xas_calculation`
warns if the k-mesh in use resolves to a single Gamma point too — see
`tests/data/README.md` for the full fixture story.

**Which VASP binary a calculation needs is now derivable, not guessed.**
`vasp_binary.vasp_binary_for(kpoints, incar)` returns `"vasp_gam"` for a
single Gamma-centered k-point (~2x faster, ~half the memory of `vasp_std`
at that same point — real-valued vs. complex wavefunctions), `"vasp_ncl"`
if `LSORBIT`/`LNONCOLLINEAR` is set, else `"vasp_std"`; every technique's
`generate_*_calculation` records the result as `vasp_binary` in its own
manifest (`ir_manifest.yaml`'s two steps get one each) so a submission
script can read it straight out rather than defaulting to `vasp_std`
everywhere and paying the `vasp_gam` penalty on every Gamma-only
calculation, which is most of them in this package. Only the binary
*name* is returned — no install path is assumed, since that varies by HPC
site.

**Sorting Raman-candidate modes by frequency is not enough — you have to
project onto the atomic motif you actually care about.** Motivated by a
real result on neutral v_Cd in CdTe: the Te-Te dimer's stretch mode sits at
153.6 cm⁻¹ with 89% of the mode's weight on the two dimer atoms, while the
*highest*-frequency modes nearby (173.5, 167.3 cm⁻¹) turn out to be carried
by Cd atoms 5.4 Å from the defect — picking the top few modes by frequency
would pick exactly the wrong ones. `phonons.mode_character(eigendisplacement,
structure, atom_indices)` decomposes a chosen pair's *relative* motion
(`u_b - u_a`) into components parallel (`stretch`) and perpendicular
(`bend`) to the equilibrium bond axis, each a genuine fraction in `[0, 1]`
of the pair's own relative-motion norm (`stretch + bend == 1` whenever
there's any relative motion at all; both `0` for a rigid translation, where
there's none to decompose) — `weight` is `phonons.localization_ratio`,
reused, not reimplemented. `phonons.rank_modes_by_character` sweeps *every*
mode (not just a frequency-sorted top-N) and sorts by whichever character
component matters; `geometry.find_shortest_pair` auto-detects a candidate
dimer (`find_shortest_pair(structure, species="Te")`) instead of requiring
its site indices by hand. `raman.character_filter` turns this into a
ready-made `mode_filter` for `raman.generate_raman_displacements`/
`generate_raman_calculation` — the thing that actually makes Raman
tractable on a low-symmetry defect cell: out of 186+ modes, target the ones
that carry the defect rather than trying (or guessing which) to do them all.

**Getting Gamma-point frequencies/eigendisplacements from a `Phonopy`
object is one call, not a hand-rolled conversion.** `phonons.
gamma_eigendisplacements(phonon)` returns `(freqs_cm1, eigendisplacements)`
already in the units/shape every consumer above expects (cm⁻¹, `(nmodes,
natoms, 3)` real mass-weighted) — built on `phonons.
frequencies_and_eigenvectors_at_q` (Phonopy's modern `run_qpoints
(with_eigenvectors=True)`, falling back to the now-deprecated
`get_frequencies_with_eigenvectors` only for a Phonopy install too old to
have `run_qpoints`). Skipping the THz→cm⁻¹ step by hand is a real, silent
failure mode — `character_filter`'s `freq_range` and `generate_raman_
displacements`/`generate_raman_calculation`'s default frequency filter all
test against cm⁻¹, so THz values (~33x smaller) can silently retain zero
modes with no error; a warning now fires whenever a frequency array's
maximum looks implausibly low for a solid's Gamma-point optical branches.

**XPS reports shifts, not absolute binding energies, on purpose.** A
periodic-cell calculation has no vacuum level, and PAW core-level
eigenvalues aren't the same kind of well-defined observable a measured
XPS binding energy is — so `xps.py`'s raw `binding_energy_eV` numbers are
*not* comparable to a literature/experimental XPS table for any element,
full stop. What's physically meaningful (between sites, or between
supercells once aligned via `xas.core_level_shift_from_outcar` — reused,
not reimplemented) is the **core-level shift**, and the whole module is
built around that: `core_level_shifts`/`shifts_vs_distance` +
`plotting.plot_core_level_shifts` are the actual deliverable, the same way
`nmr.py` is built around `nmr_shifts` rather than raw `sigma_iso`. See
`xps.py`'s module docstring (parts 1, 4 and 5) for the full reasoning and
for what this module explicitly does *not* attempt to reproduce
(photoionisation cross-sections, Shirley background, spin-orbit
splitting — no simulated XPS lineshape is claimed).

**UV-Vis/EELS needs a real k-mesh and a lot of empty bands, unlike every
other module here.** `optical.py`'s `generate_optical_calculation`
deliberately breaks from this package's usual Gamma-only/occupied-bands
defaults: optical absorption converges far more slowly with k-point
density than a total-energy calculation, and `LOPTICS` needs "roughly
doubled or tripled" `NBANDS` (VASP wiki) since unoccupied conduction
states carry the whole spectrum — `kpoints` is a required argument (no
silent Gamma-only fallback) and `nbands` is either computed generously
from the POTCAR's electron count or checked against a too-low floor with
a warning, never silently accepted as-is. The scientific payoff is
**sub-gap absorption**: a defect state inside the (PBE-underestimated, see
`optical.py`'s module docstring part 5) gap shows up as parasitic
below-gap absorption, directly relevant to CdTe as a photovoltaic
absorber (`subgap_absorption`/`plotting.plot_subgap_absorption`).
Independent-particle/RPA only (`LOPTICS`) — no excitons, no local-field
effects; VASP's `ALGO=BSE`/`ALGO=TDHF` would add those but are
deliberately not implemented, only documented as future work (`optical.py`
part 6).

## Figures

`plotting.py` is styled to match `doped`'s own figures, so a `doped`
transition-level diagram and one of this package's spectra read as coming
from the same package, not a third-party tool bolted on next to it (see
`_doped_style.py`'s module docstring for the full mechanism):

- The exact style-application pattern `doped` itself uses (identical in
  `thermodynamics.py`/`corrections.py`/`utils/displacements.py`/`utils/
  eigenvalues.py`) — `plt.style.use(style_file)` followed by `with plt.
  style.context(style_file):`, a deliberate double call that's `doped`'s
  own documented Jupyter workaround, reproduced as-is rather than "fixed"
  — applied via a single decorator (`_doped_style.styled_plot`), not
  duplicated into every `plot_*` function. Every function takes
  `style_file=None` (same docstring as `doped`: *"Path to a mplstyle file
  to use for the plot. If None (default), uses the default doped style"*)
  and `filename=None` (saves the figure there if given).
- Two style families, matching which of `doped`'s own two mplstyle files a
  plot is conceptually closest to: `doped.mplstyle` (compact 3.5x3.5in
  spectra — IR/Raman/NMR/XAS comparisons, sub-gap absorption, mode
  character) and `displacement.mplstyle` (`doped`'s own displacement
  -analysis style, used here for the shift-vs-distance-to-defect panels).
- `doped.utils.plotting`'s own `get_colormap`/`get_linestyles`/
  `get_legend_font_size`/`format_defect_name` are reused as-is (not
  reimplemented) — `format_defect_name` in particular for every
  defect-labelled legend entry (`"v_Cd_0"` → `$V_{Cd}^{0}$`), and the same
  bulk-vs-defect colour convention (bulk black/dashed, defect(s) from
  `get_colormap`) is used across every technique's comparison plot.
- Everything degrades cleanly to plain `matplotlib` defaults if `doped`
  isn't importable — the style (and the label/colour utilities) is a
  visual nicety, never a hard requirement for a plot to be produced.

**New: `plot_mode_character`** — frequency (x) vs. character on a chosen
atomic motif (y), point size proportional to IR intensity. This is the
figure that would have immediately shown neutral v_Cd's Te-Te dimer
stretch mode at 153.6 cm⁻¹ (89% of the mode's weight on the two dimer
atoms) among its ~186 other Gamma-point modes, instead of requiring a
console table scan (`phonons.rank_modes_by_character`, which builds the
table this plots):

```python
from doped_spectroscopy.geometry import find_shortest_pair
from doped_spectroscopy.phonons import gamma_eigendisplacements, rank_modes_by_character
from doped_spectroscopy.plotting import plot_mode_character

# gamma_eigendisplacements does the Phonopy raw-eigenvector -> mass-weighted
# real eigendisplacement conversion AND the THz -> cm^-1 unit conversion in
# one place -- both used to be hand-rolled per caller, and a skipped
# THz -> cm^-1 step is a real, silent failure mode (character_filter/
# generate_raman_displacements/generate_raman_calculation's frequency-window
# checks all silently retain zero modes if fed THz instead of cm^-1; a
# warning now fires if a frequency array looks suspiciously THz-scale).
freqs_cm1, eigendisplacements = gamma_eigendisplacements(phonon)

dimer_i, dimer_j, _ = find_shortest_pair(structure, species="Te")
table = rank_modes_by_character(freqs_cm1, eigendisplacements, structure, [dimer_i, dimer_j])

# Full per-mode IR intensities (not just the ones ir.gamma_point_ir_spectrum
# keeps after its drop_below_cm1 cut) -- see ir.ir_spectrum_from_arrays.
ir_intensities = ir_spectrum_from_arrays(
    freqs_cm1, eigendisplacements, born_charges, drop_below_cm1=-1e9
).intensities

ax = plot_mode_character(table, ir_intensities=ir_intensities, filename="mode_character.png")
```

`plot_comparison` (IR/Raman/NMR), `plot_shifts_vs_distance`/`plot_core_
level_shifts` (NMR/XPS shift-vs-distance — two thin technique-specific
wrappers around one shared implementation, not two near-duplicate ones),
`plot_xas_comparison`/`plot_xas_vs_distance` and `plot_subgap_absorption`
(optical) all follow the same contract: `ax=`/`axes=` to compose into an
existing multi-panel figure, a returned `Axes`/array of `Axes`, no default
title, axis labels always carrying units.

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

[Galore](https://github.com/SMTG-UCL/galore) (also Scanlon Materials
Theory Group, used by `photoemission.py`) is **GPL v3, not MIT** —
despite the shared research lineage with Phonopy-Spectroscopy above, it
is *not* vendored: it's an optional runtime dependency only (the
`"photoemission"` extra, `pip install "doped-spectroscopy[photoemission]"`),
imported lazily and never bundled with this package, which is the normal,
licence-compatible way to combine an MIT package with an optional GPL
tool — see `photoemission.py`'s module docstring part 1 for the full
reasoning. Citation: A. J. Jackson et al., *Galore*,
https://github.com/SMTG-UCL/galore; photoionisation cross-sections from
Yeh, J.J. and Lindau, I. (1985), *Atomic Data and Nuclear Data Tables*
32, 1-155, and J. H. Scofield (1973), Lawrence Livermore National
Laboratory Report No. UCRL-51326.

## Roadmap

1. **IR on pristine CdTe supercell** — validates the whole Phonopy chain
   (2 TO/LO modes, trivially checkable against literature).
2. **IR on v_Cd / Te_Cd neutral** — first "influence of the defect" result:
   activated modes, local vibrational modes.
3. **Raman** — same phonons, + dielectric finite differences via the
   vendored Phonopy-Spectroscopy maths; mode filtering by defect
   localisation.
4. **XAS** — Te and Cd K edges on CdTe bulk + v_Cd; the site loop,
   distance-to-defect truncation and energy alignment scheme are wired
   (`xas.py`) and need running against a real VASP 6.6.0 build next.
5. **NMR** — ¹¹³Cd/¹²⁵Te shielding shifts vs distance-to-defect for the host
   lattice; ³⁵Cl EFG (Cq, eta) for the CdTe:Cl A-center (V_Cd-Cl_Te) once
   that defect exists in this project.
6. **XPS** — Cd 3d / Te 3d,4d core-level shifts vs distance-to-defect
   around v_Cd, cheap initial-state (`ICORELEVEL=1`) first, final-state
   (`ICORELEVEL=2`, reusing `xas.py`'s core-hole machinery) where
   screening/relaxation turns out to matter.
7. **UV-Vis/EELS** — bulk CdTe absorption edge as a sanity check
   (converge `NBANDS`/k-mesh first), then v_Cd sub-gap absorption from the
   defect's in-gap states (`optical.py`).
8. **Valence-band photoemission (UPS/XPS/HAXPES)** — bulk CdTe PDOS as a
   sanity check (dense k-mesh convergence, same caveat as UV-Vis/EELS),
   then v_Cd bulk-vs-defect in-gap states and the Te-Te dimer's own
   atom-subset contribution (`photoemission.py`, via Galore).
9. **Photoluminescence (1D configuration-coordinate model)** — v_Cd
   ground/excited-state PES branches, effective-mode frequency fit,
   Huang-Rhys factor, and the emission lineshape (`photoluminescence.py`),
   cross-checked against `nonrad.ccd`'s formulas; pin against Kavanagh et
   al.'s published CC-diagram data once the (4.8 GB) Zenodo archive is
   fetched.
10. Charged defects (jellium caveats), configurational averaging, and a
    `doped` `DefectEntry`-native API once the file-level API is stable.
11. **Automated bulk-vs-defect analysis** (`report.analyse_defect` +
    `windows.interesting_windows`/`default_broadening_fwhm`) — run on
    whatever technique directories are actually available with no manual
    `fwhm`/`xlim` tuning; validated against the same v_Cd(0)/CdTe results
    (Te 3d XPS shoulders, NMR dimer shifts, 153.6 cm⁻¹ Raman mode) used
    throughout this README. Next: pin the outlier-detection threshold/IQR
    multiplier defaults against a wider set of real (not just synthetic)
    bulk/defect pairs once more of items 1-9 above have real fixtures.

## Dev quickstart

```bash
pip install -e ".[all]"
pytest
```

`"[all]"` is the canonical "everything" extra (`phonons` + `photoemission`
+ `tests` -- Phonopy, Galore, ``nonrad``, ``pytest``/``pytest-cov``, ...),
so the full test suite actually runs, not a partial subset that silently
skips whatever extra happens to be missing. Every dependency (core and
optional) has an explicit version floor in `pyproject.toml`, each with its
own comment explaining why that specific floor -- some (`pymatgen`,
`doped`, `galore`) because an older version is known not to have an API
this package needs; others (`numpy`, `matplotlib`, `scipy`, `pyyaml`,
`pytest`) a reasonable, Python-3.10-compatible floor without a specific
verified requirement behind it. `pymatgen` and `galore[vasp]` deliberately
have **no upper bound**: pinning one is a losing game against packages
whose own eager/broken code (not this package's) can break on the *next*
release either way -- see `doped_spectroscopy/_outcar.py`'s and
`photoemission.py`'s module docstrings for two real examples, and how
this package routes around each instead of chasing a moving version
target.

**Reproducing an exact, known-good environment** (e.g. matching CI on a
different machine, or a fresh HPC environment): `requirements-lock.txt`
pins every package (direct and transitive) that the full test suite
(`"[all]"`) was last verified against -- see that file's own header for
the exact commands to install from it or regenerate it. `pyproject.toml`'s
bounds stay flexible (this is a library, meant to install alongside other
packages' own requirements) -- the lock file is the complementary,
CI/dev-only tool for "does this environment actually match the one the
tests were last verified in", not a replacement for those bounds.

**For CI**: set `DOPED_SPEC_REQUIRE_ALL_EXTRAS=1` to make the whole test
session fail immediately (before a single test runs) if any optional
dependency isn't actually importable, rather than letting the affected
tests quietly skip -- see `tests/conftest.py`. The symptom this avoids: a
test run reporting "6 skipped" here and "32 skipped" there, from two
environments that silently drifted apart, with no record of *which*
modules either run actually exercised.

```bash
DOPED_SPEC_REQUIRE_ALL_EXTRAS=1 pytest
```
