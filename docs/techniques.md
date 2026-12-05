# Technique status

The README has a condensed, one-line-per-technique version of the table
below for a quick overview. This is the full per-technique detail: what's
wired up, what's pinned against real VASP output, and what's still open
-- plus the deep-dive notes further down that don't fit either table.

| Technique | VASP route | Module | Status |
|-----------|------------|--------|--------|
| IR | Phonopy phonons + LEPSILON Born charges | `ir.py` | setup (`generate_ir_calculation`, now also writing `ir_manifest.yaml` for `vasp_binary` provenance) + parse (`parse_force_sets`/`parse_born_charges`/`gamma_point_ir_spectrum`) wired; **pinned against a real VASP 6.6.0 calculation** (`tests/data/CdTe_bulk_IR/`, CdTe bulk 64 atoms) — Z*(Cd) = +2.335 (isotropic), eps_inf = 8.72, exactly one triply-degenerate IR-active mode (139.3 cm⁻¹, intensity 2.92) with the other 186 modes exactly IR-silent (zinc-blende T2 selection rule); ISPIN=1 and ISPIN=2 reruns give identical forces and Born charges; `parse_born_charges` gained an `OUTCAR` fallback (`pymatgen.io.vasp.outputs.Outcar.read_lepsilon()`) alongside its original `vasprun.xml` path, since the real fixture ships an `OUTCAR` for the Born-charges step; **charged cells**: `born_charge_sum` checks the acoustic sum rule on every parse (an integer-scale signal that LEPSILON ran on a charged cell), and `born_from=` / `--born-from` takes the Born charges + eps_inf from a *separate* IR directory (charged-cell modes + neutral-cell Z\*), refusing any donor whose atom count, species sequence or lattice differs — see [`pitfalls.md`](pitfalls.md); **large defect cells**: `--displace-within R` displaces only the atoms near the defect, and `--fill bulk` completes the rest of the cell from bulk force constants, a hybrid Hessian (see below) |
| Raman | Finite-diff d(eps)/dQ via vendored Phonopy-Spectroscopy maths | `raman.py` | array layer (`generate_raman_displacements`/`collect_dielectric_tensors`/`raman_spectrum`) + setup/parse layer (`generate_raman_calculation` writes `raman_manifest.yaml` for `parse_raman_calculation` to reload, mirroring `ir.py`'s `phonopy_disp.yaml`) wired; mode filtering via `phonons.localization_ratio`/`participation_ratio`/`geometry.sites_within`, plus **mode-character analysis** (`phonons.mode_character`/`rank_modes_by_character`/`geometry.find_shortest_pair`, `raman.character_filter`) — see below for why frequency/localisation alone aren't enough; **checked against a real VASP 6.6.0 output** (CdTe v_Cd neutral, 63 atoms, 9 selected modes, 32–154 cm⁻¹; not a `tests/data/` fixture). The strongest line, 153.6 cm⁻¹, lies inside the bulk phonon band (bulk maximum 157.3 cm⁻¹ in the same 64-atom cell; bulk TO 139.3 cm⁻¹): consistent with a zone-boundary optical mode folded to Γ by the supercell and made Raman-active by the vacancy |
| NMR | LCHIMAG shieldings, LEFG quadrupolar | `nmr.py` | setup (`generate_nmr_calculation`, writing `nmr_manifest.yaml`) + parse (`parse_nmr_calculation` -> `NMRResult`) wired for both routes; referencing (`nmr_shifts`, internal/self or absolute) and the distance-to-defect analysis (`shifts_vs_distance` + `plotting.plot_shifts_vs_distance`) done; **shielding (LCHIMAG) parsing is pinned against a real VASP 6.6.0 `OUTCAR`** (`tests/data/CdTe_bulk_LCHIMAG_OUTCAR`, CdTe bulk 64 atoms) via a hand-rolled parser of VASP's own "CSA tensor" block — this replaced pymatgen's `Outcar.read_chemical_shielding()`, which crashes (`IndexError`) against real output; an ISPIN=2 rerun gives identical shieldings (< 0.01 ppm); EFG (LEFG) parsing goes through pymatgen and is **pinned against a real VASP 6.6.0 `OUTCAR`** too (`tests/data/NFPP_bulk_LEFG_OUTCAR`, NFPP bulk 208 atoms, `QUAD_EFG` set — see `tests/data/README.md`); only the `LEFG`-without-`QUAD_EFG` layout still lacks a real fixture. `spec nmr parse` now reads an EFG-only run without referencing (it used to demand shielding-referencing flags, then fail in `nmr_shifts`) — and read the 17 real EFG runs of doped NFPP that way (PBE+U, 208 atoms; see "Run on real defects" under [Spectra at real defect concentrations](#spectra-at-real-defect-concentrations)) |
| XAS | Supercell core-hole (ICORELEVEL=2) | `xas.py` | setup (`generate_xas_calculation`, writing split-absorber `POSCAR`/`POTCAR` + `xas_manifest.yaml`, with distance-to-defect truncation) + parse (`parse_xas_calculation` -> per-site + multiplicity-weighted total `Spectrum`) + mandatory energy alignment (`align_spectra`; `plotting.plot_xas_comparison`/`plot_xas_vs_distance` warn rather than silently plot unaligned spectra) wired; **written and tested against VASP 6.6.0**, and a real `ICORELEVEL=2` `OUTCAR` (`tests/data/CdTe_bulk_XAS_TeK_OUTCAR`) confirmed the parser reads real output cleanly, though its spectrum is 998/1000 exactly zero. The run was left at VASP's ground-state-default `NBANDS` (too few empty conduction-band states), so `generate_xas_calculation` now defaults `NBANDS` generously via `resolve_nbands` (shared with `optical.py`, not duplicated) and warns on a Gamma-only k-mesh too, both documented in the module docstring. **`NBANDS` is not the whole cause**: the spectrum stayed empty at `NBANDS` 864 on a 2×2×2 mesh, and `CH_NEDOS` and `CH_AMPLIFICATION` are the open suspects ([`xas-diagnosis.md`](xas-diagnosis.md)); see `tests/data/README.md` for the fixture's full story and what's still *not* pinned (real spectrum values, since this specific fixture's spectrum isn't physically meaningful). **A second backend, `backend="feff"`, is also wired** (`_feff.py`, via `pymatgen.io.feff`): a finite real-space cluster per absorber instead of a periodic supercell, so no core-hole periodic images, no POTCAR/NBANDS/k-mesh, and `xmu.dat` energies that are already absolute (hence stamped `aligned=True`, unlike the VASP route) -- everything technique-level (site enumeration, distance truncation, manifest, multiplicity weighting, the returned `Spectrum`) is shared between the two, see `docs/backends.md`. On the CLI the two spectral *regions* are their own front doors -- `spec xanes` (FMS, mu(E)) and `spec exafs` (RPATH, chi(k)/chi(R)), both over the same handlers as the generic `spec xas` -- and `spec info` reports whether a FEFF binary is actually present, since FEFF is not a pip dependency (see `docs/tutorial.md` section 4); **potential alignment** (`charge.py`): `--alignment` / `--alignment-from-outcars` (neutral cells) / `--alignment-from-entry` (charged, via a doped entry's `corrections_metadata`), with the route chosen by the cell's charge rather than by the user — see [`pitfalls.md`](pitfalls.md#potential-alignment-on-a-charged-supercell) |
| XPS | Core-level eigenvalues: `ICORELEVEL=1` (initial-state, one cheap calc) or `ICORELEVEL=2` (final-state, core-hole per site) | `xps.py` | setup (`generate_xps_calculation`) + parse (`parse_xps_calculation` -> `XPSResult`) wired for both routes; the `final_state` route *calls* `xas.generate_xas_calculation` directly rather than re-implementing the supercell-core-hole machinery (site enumeration, split-absorber `POSCAR`/`POTCAR`, distance truncation) a second time. Built around **core-level shifts**, not absolute binding energies (`core_level_shifts`/`shifts_vs_distance` + `plotting.plot_core_level_shifts`) — see below and `xps.py`'s module docstring part 1; also **written and tested against VASP 6.6.0**, and `ICORELEVEL=1` (initial-state) is now **pinned against a real OUTCAR** (`tests/data/CdTe_bulk_ICORELEVEL1_OUTCAR`: identical core levels across every site of a species, Cd 3d = 387.5652 eV, Te 3d = 551.7828 eV) — `ICORELEVEL=2` (final-state) is not yet separately pinned, and a ΔSCF binding energy from those runs is a total-energy difference, wrong at ISPIN=1 on one VASP 6.6.0 build: `generate_xps_calculation` warns when it would write ISPIN=1, and `--force-ispin2` avoids it (see [`pitfalls.md`](pitfalls.md#known-issues)); **potential alignment** (`charge.py`): `--alignment` / `--alignment-from-outcars` (neutral cells) / `--alignment-from-entry` (charged, via a doped entry's `corrections_metadata`), with the route chosen by the cell's charge rather than by the user — see [`pitfalls.md`](pitfalls.md#potential-alignment-on-a-charged-supercell) |
| UV-Vis / EELS | Frequency-dependent dielectric function (`LOPTICS`) | `optical.py` | setup (`generate_optical_calculation`, `NBANDS`/k-mesh treated as convergence parameters, not cosmetic defaults — see below) + parse (`parse_optical_calculation` -> `DielectricFunction`) wired; absorption coefficient/reflectivity/EELS loss function (`absorption_coefficient`/`reflectivity`/`energy_loss_function`) all derived from the same parsed tensor via `dielectric.py` (shared with `xas.py`'s SCH intensities, not duplicated); the deliverable is **sub-gap absorption** from defect in-gap states (`subgap_absorption` + `plotting.plot_subgap_absorption`), and, independent of the supercell, the **per-defect absorption cross-section** (`absorption_cross_section`, `defect_absorption` at a real concentration, `spec optical das`, `plotting.plot_differential_absorption`) — independent-particle approximation only, no excitons (BSE not implemented, see `optical.py`'s module docstring part 6); **written and tested against VASP 6.6.0**, and **checked against a complete real VASP 6.6.0 LOPTICS run** (CdTe, 64 atoms, Γ-centred 2×2×2; not a `tests/data/` fixture): eps1(0) = 9.43 against the DFPT independent-particle head 8.99 (5 %), and an absorption onset of ~0.54 eV (5 % of max) for a 0.68 eV gap with CSHIFT = 0.1. The coarse k-point sampling makes eps2 spiky: the parser is validated, the spectrum itself is not converged |
| Transient absorption (TAS) | Ground-state `LOPTICS` (+ `LVEL`): the `WAVEDER`'s interband matrix elements, re-weighted with pump-on and pump-off occupations | `tas.py` | setup (`generate_tas_calculation`, `inputs.tas_incar`: LOPTICS + LVEL, symmetry left on, required k-mesh) + parse (`parse_tas_calculation` -> `OpticalTransitions`, which **rebuilds VASP's own LOPTICS eps2 from the WAVEDER on every parse and refuses a mismatch above 1%**) + `transient_absorption(transitions, temperature, carrier_density)` -> a signed `Spectrum(kind="tas")` of Delta alpha in cm^-1, decomposed exactly into bleach / stimulated emission / hole / electron absorption and into band pairs, plus `plotting.plot_tas`. The method is PyTASER's (Aggarwal et al., JOSS 9, 5999 (2024)), reimplemented rather than wrapped; PyTASER is a test-only reference, reproduced to 1e-7 where the two agree. **Bulk host**, with defects added in the dilute limit (`defect_transient_absorption`, `spec tas defect`: the host at the free-carrier densities plus the charge states' cross-sections). Pinned against PyTASER's own VASP 6.3.0 CdTe fixtures (`tests/data/CdTe_prim_LOPTICS/`); VASP 6.6.x's WAVEDER is not yet checked |
| Photoemission (valence band, UPS/XPS/HAXPES) | Projected DOS (`LORBIT=11`) weighted by photoionisation cross-sections via [Galore](https://github.com/SMTG-UCL/galore) (Scanlon Materials Theory Group) | `photoemission.py` | setup (`generate_pdos_calculation`, required dense k-mesh, `ISMEAR=-5`→`0` fallback on a Gamma-only mesh) + parse (`photoemission_spectrum`, delegating to `galore.process_pdos` — called directly, not reimplemented) wired for all three regimes (`REGIMES`: UPS `"he2"`, XPS `"alka"`, HAXPES `"yeh_haxpes"` or an arbitrary keV via the Scofield fit); the deliverable is **`compare_bulk_defect_pdos`** (bulk-vs-defect overlay + in-gap excess weight, mirroring `optical.subgap_absorption`'s excess-vs-bulk pattern) plus an atom-subset projection (`atom_subset_photoemission_spectrum`, e.g. a defect's own dimer atoms — composed from pymatgen's per-site DOS + Galore's own broadening/weighting primitives, since Galore's own file-reading shortcut only groups by whole element, see `photoemission.py`'s module docstring part 4); plotting via `plotting.plot_photoemission_comparison`/`plot_photoemission_regimes`. **`occupied_only=True` (default)** truncates the DOS to the occupied side (before broadening/weighting, not after — see the module docstring) since UPS/XPS/HAXPES can never show unoccupied states — a real bug caught on Na4Fe3(PO4)2(P2O7) (PBE+U gap 3.0 eV), where the naive spectrum's dominant peak was an empty, in-gap minority-spin Fe 3d state; invisible on CdTe's own narrow ~0.7 eV gap, which is why it went unnoticed there. A related, separate pitfall on the same system: semi-core POTCARs (`_pv`/`_sv`) can leave enormous-cross-section semi-core states (e.g. Fe 3p) dominating the whole spectrum — `occupied_only` doesn't catch this (they're occupied, just implausibly deep), so an explicit `xmin`/`xmax` window is needed (`spec photoemission parse --xmin ... --xmax ...`); a heuristic warning fires when no `xmin` is given and suspiciously deep density is present. **Not the same physics as XPS above** — that module is core levels, this one is the valence band under a given photon source (see `photoemission.py`'s module docstring part 0 and `xps.py`'s cross-reference). Galore is an **optional** dependency (`pip install "doped-spectra[photoemission]"`) and is **GPL v3, not MIT** — never vendored, only imported at runtime if installed (see `photoemission.py`'s module docstring part 1); citation: Jackson, A. J. et al., Galore, https://github.com/SMTG-UCL/galore; cross-sections from Yeh, J.J. and Lindau, I. (1985), *At. Data Nucl. Data Tables* 32, 1-155, and J. H. Scofield (1973), LLNL Report UCRL-51326. No `tests/data/` fixture has a usable PDOS `vasprun.xml` yet — see the named TODO in `tests/test_photoemission.py` |
| Automated bulk-vs-defect analysis (no manual `fwhm`/`xlim` tuning) | — (post-processing layer over every technique above) | `report.py` / `windows.py` | `analyse_defect(bulk_dirs, defect_dirs, defect_frac_coords, output_dir, ...)` parses whatever technique directories are actually given (any subset of `ir`/`raman`/`nmr`/`xps`/`xas`/`optical`/`photoemission` — a missing one is skipped, not an error, so it works identically whether all seven or just one is available) and writes `{technique}_overview.png` + `{technique}_zoom_<n>.png` figures plus a `summary.md` (windows found, their score, and up to 5 dominant lines per window with atomic assignment — species/site index/distance-to-defect — where available). The two pieces of judgement this removes from the caller: **`windows.interesting_windows(spectrum, reference=None, threshold=0.05, ...)`** finds the regions actually worth looking at — a connected-region bulk-vs-defect difference above `threshold` when a reference `Spectrum` is given (`ir`/`raman`/`optical`/`photoemission`, none of which have a cross-supercell energy-zero problem), or IQR-outlier peak detection on the spectrum's own peaks otherwise (`nmr`/`xps`, whose *internal* referencing already produces a shift spectrum with no separate bulk `Spectrum` to diff against — see `report.py`'s module docstring for exactly which technique gets which method and why, including why `xas` deliberately never gets the bulk-diff method even if a bulk directory is given); and **`windows.default_broadening_fwhm(spectrum)`** picks a technique-appropriate broadening width from the spectrum's own peak spacing/spread (a fraction of the median nearest-neighbour spacing or the position spread, whichever is smaller, clipped to a per-technique physically-reasonable instrumental range) instead of one hardcoded number that happens to suit XPS (`~0.15 eV`) or NMR (`~200 ppm`) but not the other. Photoluminescence is out of scope (it compares ground/excited states of the *same* defect, not a bulk/defect pair — call `plotting.plot_configuration_coordinate_diagram` directly). Both functions are independently public/testable; validated on synthetic known-answer cases (a single line moved in an otherwise-identical massif → exactly one window, centred on it) and on scenarios built to match real, previously hand-identified v_Cd(0)/CdTe results (Te 3d XPS shoulders at -0.47/+0.53 eV, NMR dimer shifts at +18000/-25000 ppm, the 153.6 cm⁻¹ Raman mode) |
| Photoluminescence (1D configuration-coordinate model) | Static-energy points along the ground↔excited linear path (`doped.utils.configurations.get_path_structures`, extrapolation included) → parabolic PES fits → 1D Franck-Condon lineshape | `photoluminescence.py` | physics core (`delta_Q` — delegates to `doped.utils.configurations.get_dQ`, a hard dependency, not reimplemented; `huang_rhys_factor`/`relaxation_energy`; `effective_frequency` — a `numpy.polyfit` parabola fit, verified to reproduce `nonrad.ccd.get_omega_from_PES` exactly) wired; setup/parse (`generate_cc_calculation` + `parse_cc_calculation`, the latter flagging a branch whose harmonic fit residual is large relative to one vibrational quantum) wired; the PES is fitted to total energies, which are wrong at ISPIN=1 on one VASP 6.6.0 build, so `generate_cc_calculation` warns when it would write ISPIN=1 and `--force-ispin2` avoids it (see [`pitfalls.md`](pitfalls.md#known-issues)); the PL lineshape (`pl_spectrum`) implements the standard single-effective-mode, harmonic, linearly-coupled Franck-Condon progression, **including the exact closed-form finite-temperature thermal generating function** (Bessel-function based, not the cheaper `S·coth` broadening-only approximation) for "population of initial vibrational levels, Boltzmann distribution" — verified numerically (Σ weights = 1 at every T; T→0 limit reproduces the plain Poissonian formula); plotting via `plotting.plot_configuration_coordinate_diagram` (the canonical two-parabola figure) and `plotting.plot_pl_spectrum`. **`nonrad` (MIT, `pip install nonrad`) was investigated but deliberately not made a runtime dependency** — its `ccd.py` utilities are small, easily-reproduced (and reproduced-and-verified here) functions; its genuinely hard-to-reproduce value (electron-phonon coupling, non-radiative capture *rates*) is out of scope for this module by design — see `photoluminescence.py`'s module docstring part 0. **Limits, stated explicitly**: 1D/single-effective-mode/harmonic — breaks down for strongly anharmonic or multi-mode-coupled defects, for which `CarrierCapture.jl` (not reimplemented) is the appropriate tool; a real, published example of exactly this failure mode is cited directly (Kavanagh et al., *ACS Energy Lett.* 6, 1533 (2021), CdTe's own V_Cd metastable Te-dimer↔tetrahedral transformation). No non-radiative capture rates are computed (use `nonrad`/`CarrierCapture.jl` directly). Validation against Kavanagh et al.'s Zenodo CC-diagram data (DOI [10.5281/zenodo.4541602](https://doi.org/10.5281/zenodo.4541602)) is a named TODO — checked directly: not already present anywhere in this environment, and the archive is 4.8 GB, not fetched here; citations: Alkauskas, Yan & Van de Walle, *Phys. Rev. B* 90, 075202 (2014); Alkauskas et al., *New J. Phys.* 16, 073026 (2014); Turiansky et al. (`nonrad`), *Comput. Phys. Commun.* 267, 108056 (2021); Kim, Park & Walsh (`CarrierCapture.jl`), https://github.com/WMD-group/CarrierCapture.jl; **Four points and many modes** (Lumabi's method on VASP, see "PL from four points" below): `four_point_model` from a ΔSCF run (`dscf.py`) or from two charge states doped has relaxed (`pl_workflow.py`, `from_doped.charge_transition`); the multi-phonon lineshape (`lineshape.py`) from the defect's phonons, optionally embedded in a larger cell (`embedding.py`); `spec pl setup --transition {path,dscf,charge}`, `spec pl parse --model {1d,multid}`, `spec pl plot --what ...`, a section in `spec report`. Checked against AbiPy's `DeltaSCF`, `Lineshape` and `Embedded_phonons` on identical inputs and against exact spring models; **not yet run on VASP ΔSCF output or on real defect phonons** |

Not rows of their own above, but documented separately:

- **Paramagnetic NMR** — VASP `LHYPERFINE` contact couplings turned into
  Curie-law contact shifts, per-group shifts for mixed centres from
  spin-flip pairs, plus transferable per-bond-pathway constants
  (`paramagnetic.py`, `paramagnetic_flip.py`, `hyperfine_pathways.py`): see
  [`paramagnetic.md`](paramagnetic.md). This is the NMR route for a
  magnetic insulator, where `LCHIMAG` is the wrong quantity
  ([`nmr_validity.md`](nmr_validity.md)).
- **GPAW backends** — K-edge XAS/XANES by transition potential
  ([`gpaw.md`](gpaw.md)) and optical absorption/EELS by RPA
  ([`gpaw-optical.md`](gpaw-optical.md)); both limited to neutral,
  non-magnetic cells, which the `--from-json` route enforces.

## NMR: two first-rank routes, not a primary/secondary split

Which route applies depends on the nucleus, not on maturity: **CdTe**
itself (¹¹³Cd, ¹²⁵Te — both spin-1/2) has no quadrupole moment at all, so
the shielding route (LCHIMAG) is the *only* one that ever applies to the
host lattice; **CdTe:Cl** (³⁵Cl, spin-3/2, substituting on the Te site) is
quadrupolar, so the EFG route (LEFG) applies there instead, and is a
defect-only signal by symmetry — a perfect zinc-blende site sits on a T_d
point, which forces the EFG tensor to vanish exactly, so any nonzero EFG
at/near a Cl_Te is directly a measure of how much the local defect
environment (e.g. pairing with a Cd vacancy into the compensated
"A-center", V_Cd-Cl_Te) breaks that symmetry. See `nmr.py`'s module
docstring for the full picture, and `nmr.QUAD_EFG_MOMENTS`/
`nmr.quad_efg_for` for the quadrupole-moment lookup (Cl plus a couple of
common III-V-adjacent dopants) the EFG route needs.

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
parsing still goes through pymatgen, and a real LEFG `OUTCAR`
(`tests/data/NFPP_bulk_LEFG_OUTCAR`, 208 atoms) showed it does *not* have
the same class of bug: the parsed tensors reproduce VASP's raw block on
every site. The one EFG case with no real file behind it is an LEFG run
without `QUAD_EFG`, covered only by a fixture derived from that one. See
`nmr.py`'s module docstring for the full story.

**An EFG-only calculation needs no referencing.** `spec nmr parse` asks
for `--defect-frac-coords` or `--reference` only when there is a shielding
to turn into a shift. An LEFG run without LCHIMAG has none, so it is
parsed without either flag (both are ignored, with a warning, if given;
`--rows-output` is refused) and writes `<dir>/nmr_quadrupolar.json` (or
`--output`) instead of a shift spectrum. The file holds `sites`, one row
per atom keyed by `NMRSiteResult`'s own field names (`index`, `species`,
`v_zz` in V/Å², `eta_efg`, `c_q_mhz`, `quadrupole_moment_mb`; the last two
`null` where no moment is known), `species`, a summary per species in
POTCAR order (`n_sites`, the moment C_Q was computed with, `min`/`max`
and `mean_abs` of V_zz and C_Q, `min`/`max`/`mean` of η), plus `units`,
`calc_type` and the parse's `metadata`. Without a structure, species are
read from the OUTCAR header. C_Q is VASP's own when `QUAD_EFG` was set,
and comes from `nmr.QUAD_EFG_MOMENTS` otherwise. Spin-1/2 species get
none, quietly; a species with no known moment gets a warning. An OUTCAR
carrying both a CSA block and an EFG table is still read as a shielding
calculation, and its EFG is not parsed.

**Fe sites also get the ⁵⁷Fe Mössbauer quadrupole splitting**,
`quadrupole_splitting_mm_s`, in mm/s:
ΔE_Q = ½ eQV_zz √(1 + η²/3) for the 14.4 keV I = 3/2 state (Q = 160 mb),
as a Doppler velocity at E_γ = 14.4129 keV. It is computed from V_zz,
whether or not `QUAD_EFG` was set, and is signed like V_zz; a zero-field
powder spectrum measures |ΔE_Q|. It is a Mössbauer observable, kept apart
from C_Q: ⁵⁷Fe's I = ½ ground state has no NMR C_Q, which is why
`QUAD_EFG_MOMENTS["Fe"]` stays `None`. On the NFPP fixture the 24
high-spin Fe(II) sites give 2.93–3.29 mm/s.

## XAS: version scope and NBANDS/k-mesh

XAS's `ICORELEVEL=2` tags (`CLNT`/`CLN`/`CLL`/`CLZ`, `CH_LSPEC`/`CH_SIGMA`/
`CH_NEDOS`/`CH_AMPLIFICATION`) were checked against the VASP wiki and are
believed correct for **6.6.0**, which `xas.py` was written and tested
against; they were *not* separately re-checked against a 6.6.1 changelog,
so treat 6.6.1 (or later) as unverified until someone runs it and checks
back against `xas.py`'s module docstring ("What's confirmed vs not").

**The core-hole electron count.** XCH (default) runs at the ground count
plus `CLZ`, FCH at the ground count. For a neutral XCH cell `NELECT` is left
to VASP, whose default already includes the `CLZ`; whenever `NELECT` has to
be written (FCH, or any charged cell) it is written in full, because an
explicit `NELECT` replaces VASP's automatic increase rather than being
increased. A `NELECT` passed in is read as the ground-state count. Earlier
versions wrote FCH as `neutral − CLZ`, one electron short — sources and
the OUTCAR evidence in [`pitfalls.md`](pitfalls.md#electron-count-and-fixed-moment).

**XAS needs a generous NBANDS and a real k-mesh, for the same reason
UV-Vis/EELS does.** An X-ray absorption spectrum is the matrix element into
*empty* conduction-band states — leaving `NBANDS` at VASP's ground-state
default silently starves it exactly the way `LOPTICS` does (see UV-Vis/EELS
below), which is what a real `ICORELEVEL=2` `OUTCAR`
(`tests/data/CdTe_bulk_XAS_TeK_OUTCAR`) demonstrated directly: left at the
default (`NBANDS=346` for `NELECT=577`, only ~57 unoccupied bands), the
spectrum came back 998/1000 exactly zero. `xas.resolve_nbands` (shared with
`optical.generate_optical_calculation`, not duplicated) now computes a
generous default the same way for both, and `generate_xas_calculation`
warns if the k-mesh in use resolves to a single Gamma point too — see
`tests/data/README.md` for the full fixture story.

**More bands did not fill that spectrum.** Rerun at `NBANDS=864` on a
2×2×2 mesh, it is still 998/1000 zero
([`xas-diagnosis.md`](xas-diagnosis.md)). What is left:

- **The grid.** The fixture's 1,000 points span 28,459–31,645 eV, 3.19 eV
  apart, and only rows 994 and 995 are non-zero. The package writes
  `CH_NEDOS` at VASP's default, 1,000; VASP's own tutorial uses 5,000. More
  bands stretch the same points over a wider span.
- **`CH_AMPLIFICATION`**, which the tutorial scales with the number of
  cells (8, 27, 64) and the package never sets.
- **Not tested yet.** `scripts/xas_diagnostics/` holds nine 2-atom
  variants, seconds each, that change `CH_NEDOS`, `NBANDS`, `CH_SIGMA` and
  the k-mesh one at a time. They have not been run, so no default has
  changed. Until they are, treat a VASP XAS spectrum from this package as
  unvalidated; the FEFF route does not have this problem.

## Which VASP binary a calculation needs is now derivable, not guessed

`vasp_binary.vasp_binary_for(kpoints, incar)` returns `"vasp_gam"` for a
single Gamma-centered k-point (~2x faster, ~half the memory of `vasp_std`
at that same point — real-valued vs. complex wavefunctions), `"vasp_ncl"`
if `LSORBIT`/`LNONCOLLINEAR` is set, `"vasp_std"` at Gamma when `LZORA`
or `LEPSILON` is set (`vasp_gam` refuses both), else `"vasp_std"`; every technique's
`generate_*_calculation` records the result as `vasp_binary` in its own
manifest (`ir_manifest.yaml`'s two steps get one each) so a submission
script can read it straight out rather than defaulting to `vasp_std`
everywhere and paying the `vasp_gam` penalty on every Gamma-only
calculation, which is most of them in this package. Only the binary
*name* is returned — no install path is assumed, since that varies by HPC
site.

## Calculations prepared by hand: `spec <technique> manifest`

`parse` reads what `setup` recorded in its manifest: the sites and their
multiplicities for XPS and XAS, the magnetic order for paramagnetic NMR,
the structure's hash for every technique. A directory prepared outside
`setup`, such as a bulk reference from an earlier project, has no manifest,
so `parse` refuses it or cannot do the paramagnetic step.

`spec <technique> manifest --dir DIR` writes the manifest `setup` would
have written for `DIR`, and nothing else. It takes the same flags as
`setup` and runs `setup` into a throwaway directory, so the two cannot
disagree. The structure defaults to `DIR/POSCAR`, which is what `parse`
checks the manifest against. It refuses a different `--structure`, a
manifest that names per-site directories `DIR` does not have, and an
existing manifest unless `--force` is given. Pass the `--kpoints` and
`--incar` tags the calculation actually used: the manifest records the
VASP binary they imply.

```bash
spec xps manifest --dir bulk_by_hand/
spec nmr manifest --dir nfpp_bulk/ --calc-type hyperfine --magnetic-order FM
```

Available for `nmr`, `xps`, `xas`/`xanes`/`exafs`, `optical` and
`photoemission`. IR, Raman and PL are left out: their `parse` reads the
displacement set `setup` generated, which a regenerated manifest cannot
vouch for, so set those up with `setup`.

## IR from one VASP run: DFPT (IBRION=7/8) with LEPSILON

`spec ir parse --dir DIR` also reads a finished VASP IBRION=7/8 (DFPT)
or 5/6 run with `LEPSILON`. The force constants, the Born charges and
eps_inf then all come from that one directory:

- the force constants from `vasprun.xml`'s Hessian, or failing that the
  OUTCAR's `SECOND DERIVATIVES` block, through Phonopy's own readers;
- the structure from the run's POSCAR;
- the Born charges and eps_inf as for any LEPSILON run.

Everything downstream is shared with the finite-displacement route.

Such a run also prints the ionic dielectric tensor. The parse rebuilds it
from the modes and Born charges it has just read, as
eps_ion = e²/(ε₀ V u) Σₘ zₘ zₘᵀ/ωₘ² with zₘ = Σₐ Z*ₐ·Xₘ,ₐ, and refuses the
parse if the two differ by more than 5% (Frobenius norm): the modes and the
Born charges would then not be describing the same calculation.
`--no-eps-ion-check` parses anyway, with a warning. The comparison is
recorded in the spectrum's metadata as `eps_ion_check`. On real CdTe the
sum over all 192 modes reproduces the zinc-blende closed form,
N(Z*e)²/(ε₀Vμω_TO²) = 3.30, to 10⁻⁶. A hand check on NFPP (104 atoms,
DFT+U) agreed with VASP to 0.6%: diag(5.21, 4.55, 4.66) against
diag(5.23, 4.58, 4.69).

The same directory is a mode source for Raman: `spec raman setup --ir-dir`
takes either a `spec ir setup` directory or a DFPT run, and refuses modes
for a cell with a different number of atoms. `--born-from` takes either
kind of directory too.

## Local modes of a defect: `spec ir setup --displace-within R`

A full finite-displacement set for a 208-atom P1 defect cell is over 1200
statics (± x, y, z for every atom). The modes that identify the defect sit
mostly on the dopant and its first shell, and those need about 40.
`--displace-within R` displaces only the atoms within R Å of the defect
(from `--defect-frac-coords` or `--from-json`), ± along x, y and z, and
keeps every other atom fixed. `born_charges/` is unchanged.

The parse builds the partial Hessian of the displaced atoms,
Φ₍ₐα₎,₍bβ₎ = −(F_bβ(+) − F_bβ(−))/2d, from the forces on those atoms
alone, mass-weights it and diagonalises it. This gives 3 modes per
displaced atom, with zero motion on the fixed ones.

These are **the frequencies of a partial Hessian**: the defect's local
modes against a clamped crystal, not the modes of the whole cell. A mode
that couples strongly to the region outside R comes out stiffer than it
is, and the acoustic sum rule does not apply. Grow R until the lines you
care about stop moving. This is stated wherever the frequencies go:
- the setup and parse output say so;
- the IR spectrum's metadata carries `mode_source: partial_hessian` and a
  `partial_hessian` record with the radius, the atoms and the note;
- `spec raman setup --ir-dir` on such a directory prints the note and
  records the mode source in its manifest and spectrum.

With every atom inside R the partial Hessian is the full one, and the
spectrum matches the finite-displacement route (checked on CdTe).
`--nac` is refused on this route, because it needs force constants for
the atoms held fixed.

## A hybrid Hessian: DFT near the defect, bulk or a potential elsewhere

The `--displace-within` runs give more than the partial Hessian uses.
Each `vasprun.xml` holds the forces on every atom, so each pair of runs
gives a whole row of the force constants. Only the block between two
atoms outside R is missing. `--fill` says what fills it:

| `--fill` | the block between the atoms outside R | the modes |
|---|---|---|
| `clamped` (default) | nothing: those atoms are held fixed | 3 per displaced atom, against a clamped crystal |
| `bulk` | bulk force constants mapped onto the defect cell (`--bulk-fc DIR`) | all 3N of the cell |
| `mlip` | an interatomic potential, at the DFT geometry | all 3N of the cell |

```bash
spec ir parse --dir vCd0/ir --fill bulk --bulk-fc bulk/ir
spec raman setup --structure vCd0_CONTCAR --ir-dir vCd0/ir --fill bulk --bulk-fc bulk/ir ...
```

The bulk filler is the embedding of Razinkovas et al., PRB 104, 045303
(2021), Sec. V. The mlip filler is the "hybrid phonons" of Sharma et al.,
arXiv:2505.01403, Sec. II F, Eq. 6; it takes any ASE calculator
(`hessian.MLIPFiller`, or `--fill mlip --model`, in the next section).
`hessian.py` puts the matrix together in this order:

- a pair farther apart than `--cutoff` is zero, whatever its source;
- a pair involving a displaced atom takes the DFT value;
- every other pair takes the filler's;
- the result is symmetrised, and the acoustic sum rule is restored: on
  the self-terms, Φ_ii = −Σ_(j≠i) Φ_ij, and through the pairs for the part
  a symmetric self-term cannot take (below).

Two departures from the papers, both deliberate:

- Sharma et al.'s Eq. 6 takes the DFT value where the *displaced* atom
  is near the defect, which is not symmetric. Here every pair touching a
  displaced atom takes the DFT value, both ways round.
- Razinkovas et al. restore only the diagonal (αα) components of each
  self-term. Here the whole 3×3 block is set to the symmetric part of the
  sum. Without that, a vacancy's neighbour outside R keeps half of its
  bond to the missing atom: K/2 in xy for a bond along [110], in the
  tests' spring network.
- That leaves the antisymmetric part of each row sum, which no symmetric
  self-block can take. It vanishes in diamond, their case, where every
  pair has an inversion centre between its atoms, and not in zinc-blende
  CdTe or Pna2₁ NFPP: in the real CdTe force constants, 0.27 of the
  0.49 eV/Å² between second-neighbour Cd is antisymmetric. On a
  translation-invariant model of v_Cd built from them, R = 3 Å (the 12
  second neighbours outside) left the rigid translations at 1.8i cm⁻¹,
  and 0.5i at R = 5 Å. So the remainder is removed by the smallest change
  to the pairs already present, weighted by their size: a graph-Laplacian
  solve that keeps the matrix symmetric, leaves zero pairs zero and makes
  every row sum vanish. On that model the change is at most 0.035 eV/Å²,
  the rigid translations go to zero, and at R = 5 Å the optical modes
  match the model's to 0.07 cm⁻¹ (0.17 cm⁻¹ without the change).

**What the bulk filler checks.** It refuses rather than fill in a wrong
number:

- the defect cell must be the bulk supercell doped built it from, or an
  integer supercell of a smaller bulk cell, in the same orientation;
- doped names the defect (`get_defect_type_site_idxs_and_unrelaxed_structure`).
  A vacancy's missing atom, a substituent and an interstitial must lie
  inside R. A complex is refused;
- every atom outside R maps to a bulk site of its species
  (`get_site_mapping_indices`) within 0.5 Å, doped's own
  `displacement_tol`, and `check_atom_mapping_far_from_defect` passes;
- from a smaller bulk cell, every pair that takes a bulk value must be
  shorter than half that cell's smallest perpendicular width. Past it, a
  periodic cell's force constant is the sum over two or more images of
  the pair. For NFPP that is restrictive. Its 104-atom cell is
  6.49 × 10.61 × 18.0 Å (Pna2₁, from `tests/data/NFPP_bulk_LEFG_OUTCAR`),
  so under the 208-atom cell its force constants can describe pairs up
  to 3.24 Å apart, about the first shell. Bulk force constants in the
  208-atom cell itself have no such limit.

**What a spectrum from this route records** (`mode_source:
hybrid_hessian`, and a `hybrid_hessian` block):

- the filler, R, the displaced atoms, the cutoff and how many pairs it
  zeroed;
- the sum-rule correction, for the displaced atoms and for the rest; the
  antisymmetric remainder and the pair correction that removed it (a
  large remainder says the defect changed a pair that reaches outside R);
  and what is left of the sum rule;
- the three rigid translations in cm⁻¹, warned about past 5 cm⁻¹: above
  the default `--drop-below`, they would show in the spectrum;
- a note in place of the partial Hessian's: these are the modes of the
  whole cell, with the far field described as bulk, or by the potential,
  instead of held fixed;
- for the bulk filler: the bulk directory and its hash, the supercell
  matrix, the defect doped found, the largest site-mapping distance, and
  how far each displaced atom's DFT row is from the bulk row of its site
  (`dft_rows_against_bulk`). That list says whether R is large enough: at
  the edge of R the two rows should agree to a few per cent. `spec ir
  parse` prints the outermost one.

**`--nac`** is refused with the clamped and mlip fillers, and with the
bulk filler once the cutoff has zeroed any pair. Phonopy's correction
subtracts the dipole-dipole tail from the supercell force constants
before adding the macroscopic field back. Clamped atoms have no force
constants, a cutoff removes the tail, and the universal potentials are
local, with no long-range electrostatics. Only the bulk filler without a
cutoff carries a tail everywhere, as the finite-displacement route does.
At a bare Γ point `--nac` does not change the spectrum on any route, so
nothing is lost by refusing it.

**Checked on known answers** (`tests/test_hessian.py`):

- with every atom inside R, all three fillers reproduce the
  finite-displacement spectrum of the real 64-atom CdTe cell;
- bulk CdTe embedded into itself gives the bulk modes to 10⁻³ cm⁻¹ for
  R = 2 Å and R = 5 Å (one atom and seventeen displaced);
- spring networks with a stiffened bond or a vacancy give each filler's
  exact answer, from the same cell and from a bulk cell half the size,
  and three modes lie within 1 cm⁻¹ of zero.

**On the real v_Cd(0).** The full finite-displacement run is 378 ISPIN = 2
statics (BlueBEAR, `cdte_ir/pbe/v_Cd_0/_IR`). `scripts/vCd0_hybrid_hessian/`
keeps the 168 within 6 Å and the full result as
`tests/data/CdTe_vCd0_IR_near`, and `convergence.py` gives:

| R (Å) | atoms / statics | filler | dimer stretch (cm⁻¹) | weight on the dimer | IR L1 difference (3 cm⁻¹ Gaussian) |
|---|---|---|---|---|---|
| 3 | 4 / 24 | clamped | 49.63 (another mode) | 1.000 | 0.99 |
| 3 | 4 / 24 | bulk | refused: two Cd sit 0.51 and 0.57 Å off their bulk sites | | |
| 5.1 | 16 / 96 | clamped | 153.52 | 0.893 | 0.99 |
| 5.1 | 16 / 96 | bulk | 153.61 | 0.895 | 0.46 |
| 5.5 | 26 / 156 | bulk | 153.63 | 0.847 | 0.32 |
| 6 | 28 / 168 | bulk | 153.62 | 0.853 | 0.31 |
| full | 63 / 378 | | 153.58 | 0.891 | 0 |

- With the bulk filler the dimer stretch is within 0.05 cm⁻¹ of the full
  result from 5.1 Å, and the three translations are at zero.
- Its weight on the two Te is not monotonic in R. The line sits among
  CdTe's optical phonons, where it mixes with bulk-like modes, and small
  changes move that mixing. This is our reading, not a test.
- The IR spectrum is not converged by 6 Å: half to a third of its L1
  difference remains. The bulk-like modes far from the vacancy are only
  as good as the bulk force constants there.
- `tests/test_vcd0_hybrid_scripts.py` pins these numbers.

### What it costs

Statics per defect state against R. Each is one VASP run with forces.

| R (Å) | v_Cd(0), 63 atoms: atoms / statics | v_Cd(0) core-h | NFPP, 208 atoms, around an Fe: atoms / statics | NFPP core-h, at the measured rate |
|---|---|---|---|---|
| 3 | 4 / 24 | 20–39 | 7–9 / 42–54 | 450–1,800 |
| 3.5 | 4 / 24 | 20–39 | 16–17 / 96–102 | 1,030–3,410 |
| 4 | 4 / 24 | 20–39 | 25–27 / 150–162 | 1,600–5,410 |
| 5 | 16 / 96 | 79–157 | 41–43 / 246–258 | 2,630–8,620 |
| 6 | 28 / 168 | 138–276 | 70–75 / 420–450 | 4,490–15,030 |
| full | 63 / 378 | 310–620 | 208 / 1,248 | 13,350–41,680 |

- **The counts** are from the bulk geometries in `tests/data`: the
  64-atom CdTe cell around one Cd site, and NFPP around each of its 24 Fe
  sites (`NFPP_bulk_LEFG_OUTCAR`). At 4 Å around an Fe there are 13 O,
  3–5 Fe (the centre included), 3–5 Na and 5–6 P: the cost plan's
  numbers.
- **A relaxed defect can move them, and set a floor on R.** In the relaxed
  v_Cd(0) cell (`tests/data/CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR`) two of the
  twelve second-shell Cd moved 0.51 and 0.57 Å from their bulk sites, out
  to 5.00 and 5.08 Å. Below R = 5.1 Å the bulk filler refuses that cell,
  as it should: those two are not bulk. R = 5.1 Å holds the 4 Te and all
  12 Cd, 96 statics; 5.5 Å, 26 atoms; 6 Å, 28. Every atom beyond 5.1 Å sits
  within 0.25 Å of its bulk site.
- **NFPP** is costed at 10.7–33.4 core-h per displacement static, both
  measured on the three dopant cells (next table): the median run and the
  mean of all 126, failed attempts included. The whole array cost the
  mean. The cost plan's 23–35 core-h, used here before, matches the mean
  and is two to three times the median. The bulk static in `tests/data`,
  `NFPP_bulk_LEFG_OUTCAR`, took 23.4 core-h (3,006 s on 28 cores,
  ISPIN=2).
- **CdTe** is costed at 0.82–1.64 core-h per static. 0.82 is measured: a
  64-atom static, `CdTe_bulk_ICORELEVEL1_OUTCAR`, took 123 s on 24 cores
  at ISPIN=1, 33 SCF steps to EDIFF = 1e-8. New runs go at ISPIN=2
  (`docs/pitfalls.md`, "Known issues"). The real v_Cd(0) statics, at
  ISPIN=2, took 1.73 core-h each (median of 378; the extraction script
  reads their timings), just above that range.
- **Every route also needs one Born-charge LEPSILON run.** On 64-atom
  CdTe that took 5.2 core-h (`CdTe_bulk_IR/born_charges/OUTCAR`, 1,560 s
  on 12 cores). On NFPP it is not measured: no dielectric run has
  finished on a 208-atom cell. The cost plan's 45–280 core-h (a twentieth
  of its 900–5,600 for 20 LEPSILON runs) is too low, going by what has
  run (next table).
- **The bulk force constants are paid once per material**, not per
  defect: 2 statics for zinc-blende CdTe, by symmetry
  (`tests/data/CdTe_bulk_IR/`). For NFPP's 208-atom cell, Phonopy finds 8
  symmetry operations at `--symprec 0.01` and generates 156
  displacements, 1,670–5,210 core-h at the defect cells' rate. At the
  default `--symprec 1e-5` the relaxed cell keeps only 2 operations, and
  624. The 104-atom DFPT run costs nothing more, with its 3.24 Å limit.
- The mlip filler needs no extra DFT beyond fitting or checking the
  potential: the next section has its cost.

**Measured on NFPP.** 208 atoms, PBE+U, ISPIN=2, Γ only, 72 cores on
BlueBEAR, from `sacct` and the OUTCAR timings. The runs are on the
`feat/nfpp-spectra` branch, under `studies/2026-10-23_nfpp_tier1` and
`studies/2026-10-24_nfpp_irloc_rerun`.

| run | median core-h | range | runs |
|---|---|---|---|
| displacement static, chained from the reference WAVECAR (EDIFF 1e-8) | 9.2 | 4.2–22.9 | 104 |
| displacement static from scratch with ALGO = All, where chaining failed | 76 | 25–190 | 22 |
| every displacement static, failed attempts included | 10.7 (mean 33.4) | | 126; 4,213 core-h in all |
| reference cell to EDIFF 1e-8 | 56–61 (Mo 142, with its NELM retry) | | 3 |
| XPS static (ALGO = All, EDIFF 1e-6, from scratch) | 46 | 23–92 | 17 |
| EFG static | 29 | 19–132 | 17 |
| hyperfine, two stages | 25 | 18–90 | 17 |
| optical, two stages with LOPTICS | 185 (stage 2, ALGO = Exact, alone 111) | 123–389 | 17 |
| a static that stopped unconverged at NELM = 200 (56 cores) | 108 | 96–127 | 129; 13,703 core-h in all |

- **A displacement is cheap only when it starts from the reference
  WAVECAR.** From scratch these cells converge only with ALGO = All, at
  eight times the cost.
- **An unconverged static costs more than a converged one and gives
  nothing.** The first array ran the default algorithm; 123 of its 126
  displacement statics stopped at NELM. `spec ir parse` now refuses such a
  run ([`pitfalls.md`](pitfalls.md#vasp-exits-0-at-nelm)).
- **No dielectric run has finished on these cells.** The three
  Born-charge donors have no gap at PBE+U, so only their ground states ran,
  at 98–315 core-h each. One LCALCEPS run on the 104-atom host was
  cancelled at 688 core-h, before its first field direction finished; its
  README extrapolates 1,500–2,000 core-h a run. The 104-atom DFPT run
  (IBRION 8) took 9,860 core-h.
- The 17 cells' XPS, EFG, hyperfine and optical runs cost 6,227 core-h in
  all, reruns included.

## The mlip filler: a potential for the far field

`--fill mlip --model M` takes the block between the atoms outside R from
an interatomic potential, by central differences of its forces at the DFT
geometry (`backends/mlip.py`, `hessian.MLIPFiller`):

```bash
spec ir parse --dir vCd0/ir --fill mlip --model mace-mpa-0
spec ir parse --dir vCd0/ir --fill mlip --model vCd0_0.model --mlip-validation vCd0_0.validation.json
```

It is a force engine only: modes, never intensities. Born charges still
come from the DFT LEPSILON run (`born_charges/`, or a neutral donor). The
Raman response comes from the displacement runs' own d(eps)/du, with
`--bulk-tensors` for the atoms outside R, from the projection, or from a
rank-2 tensor model (`spec raman parse --backend nep --tensor-model T`, any
of these mode sources). `--nac` is refused (previous section).

The same models also give the **whole cell** (`--backend nep --model M`,
any model `--model` takes, despite the name). The two routes share one set
of checks (`doped_spectra/_model_checks.py`): the charge state of *every*
displacement run (from NELECT and the POTCAR valences; unknown when a run
does not carry them, and refused when runs disagree); the model's training
charge against it (a known mismatch is refused; anything unchecked warns and
is recorded as unchecked, never as compatible); the finite-difference
reciprocity check, measured on the raw force constants before any
symmetrisation (necessary for forces that are an energy gradient, not a
proof that they are one); residual forces at the DFT geometry; the raw
acoustic-sum-rule residual before its restoration; and the validation
status (`not_run`, `passed`, `failed`, `different_weights`,
`identity_unverifiable` when only names can be compared, `out_of_scope` when
the validation's charge state or species do not cover this cell).

**Compatibility change.** A `--mlip-validation` record now marks a spectrum
validated only when the weights hash matches on both sides. A
`module:function` factory has no file to hash, so a record for it reads
`identity_unverifiable` and `validated: false`, where it used to pass on
the name. Records written before this version carry no `scope`; they are
used, with a note that their charge and species were not checked.

**Which model.** `--model` takes a name, a MACE model file or
`module:function` returning an ASE calculator. It is loaded lazily, in
float64. The name, how it was loaded, the package version, the weights'
SHA-256 and the licence go into the spectrum's metadata. The licences of
the weights differ, and `docs/licence.md` lists them: MACE-MP-0,
MACE-MPA-0 and MatterSim-v1 are MIT; MACE-OMAT-0 and the multihead MACE
models are under the Academic Software License. A file this package does
not know is recorded as `unknown`, not guessed.

- Loew et al. (arXiv:2412.16551) found MatterSim-v1 the most accurate of
  the universal potentials they tested for phonons. Models that predict
  forces directly, not as the energy's gradient (ORB, eqV2-M), gave poor
  phonons, often imaginary.
- Sharma et al. (arXiv:2505.01403, Table I): over 791 defects, MatterSim-
  v1-5M and MACE-MPA-0 gave the lowest Huang–Rhys errors, mean absolute
  error 0.8 and 1.0.
- `pip install "doped-spectra[mlip]"` installs MACE (mace-torch, MIT).
  It is not in `all`: it pulls in PyTorch. MatterSim is `pip install
  mattersim`; its README asks for Python ≥ 3.12, newer than this
  package's environments.

**The guard.** Forces without curl have a symmetric Jacobian: the force
constant between (i, α) and (j, β) is the same whichever is displaced.
Before use, six pairs are measured both ways round, ±0.01 Å, on a cell
rattled by up to 0.05 Å: an atom's own block across two directions, and
an atom and a neighbour within 3.5 Å. Beyond 0.01 eV/Å² the model is
refused (`--no-conservative-check` overrides, and the record says so).

- MACE-MPA-0 differs by 4×10⁻⁵ eV/Å² in float64 and 1–3×10⁻⁴ in float32,
  on 64-atom and 216-atom CdTe. A curl of 1 eV/Å², in the tests, is
  refused.
- 0.01 eV/Å² moves a 140 cm⁻¹ mode of a 1 eV/Å² bond by at most 0.7
  cm⁻¹, a third of the validation gate's 2 cm⁻¹ mean.
- Energies are not used, because they carry rounding that force
  differences do not. In float32, MACE-MPA-0's forces differ from its own
  −dE/dx by 0.0021 eV/Å on 64 atoms and 0.016 eV/Å on 216, yet its float32
  force constants give the float64 Γ modes to 0.015 cm⁻¹. A first version
  of this guard compared forces with −dE/dx and would have refused that
  model on the larger cell.

**The geometry.** The force constants are taken at the DFT geometry, so
they fit the DFT rows they sit next to. That geometry is not the
potential's minimum. Its forces there are recorded, and warned about
above 0.05 eV/Å on the atoms outside R, whose force constants it gives:
on a 3 eV/Å² bond that puts its minimum about 0.02 Å away. On v_Cd(0),
MACE-MPA-0's forces reach 0.52 eV/Å on the two dimer atoms, inside R,
and 0.09 eV/Å beyond 5.1 Å. Sharma et al. found that relaxing with the potential mattered for
phonons from the potential alone. `--mlip-relax` does that relaxation
(BFGS, to 0.01 eV/Å) and reports how far the atoms move, without using it.

**One potential per charge state.** A potential has no notion of
charge. The training data records its charge state, from NELECT and the
POTCARs' valences. A fine-tuned model that carries that record
(`<model>.training.yaml`, next to the model file) is refused on a cell
of another charge state.

**Training data.** `spec ir mlip-data` writes `train.xyz`, `test.xyz`
and a manifest from runs the workflow has:

```bash
spec ir setup --structure CONTCAR --displace-within 5.1 --defect-frac-coords X Y Z --rattled 50 --force-ispin2
spec ir mlip-data --output vCd0_0_data --relaxation relax/vasprun.xml \
    --ir-dir vCd0/ir --hold-out 0.2
```

- every ionic step of a relaxation, dropping frames with a force above
  2 eV/Å, as Turiansky et al. (arXiv:2508.09113) did;
- the `--displace-within` statics;
- rattled statics: `spec ir setup --rattled N` moves every atom
  uniformly within 0.04 Å, Zhou et al.'s recipe (arXiv:2509.00498), 40
  per defect. `ir.write_rattled_statics` writes them on their own.

It refuses runs that differ in functional, U, ENCUT, ISPIN or MAGMOM,
NELECT or POTCARs: the tags `from_doped` carries from a source
calculation, its hybrid tags, GGA and METAGGA. It refuses ISPIN = 1 runs
of VASP 6.6.0, whose total energies are wrong on one build
(`docs/pitfalls.md`). Energies are e_fr_energy, the free energy VASP's
forces are derivatives of. Held-out frames come from the statics only:
neighbouring steps of a relaxation are near copies of each other.

**Fine-tuning** happens outside this package, on a GPU. The manifest
carries a MACE command, with the flags of the MACE documentation's
fine-tuning example and the hyperparameters of Turiansky et al.:
learning rate 0.001, batch size 1, float64, forces weighted 10 times the
energy, up to 500 epochs, stress weight 0.

```bash
mace_run_train --name=vCd0_0 --foundation_model=medium-mpa-0 --multiheads_finetuning=False \
  --train_file=train.xyz --valid_fraction=0.1 --test_file=test.xyz \
  --energy_key=REF_energy --forces_key=REF_forces --stress_key=REF_stress \
  --energy_weight=1.0 --forces_weight=10.0 --stress_weight=0.0 --E0s=estimated \
  --lr=0.001 --weight_decay=0.0 --scaling=rms_forces_scaling --batch_size=1 \
  --max_num_epochs=500 --ema --ema_decay=0.999 --amsgrad --clip_grad=1.0 \
  --default_dtype=float64 --device=cuda --seed=3
```

The foundation model sets the licence of the result. MACE-MPA-0 keeps it
MIT; Turiansky et al. started from MACE-OMAT-0, which is ASL. Copy
`mlip_data_manifest.yaml` next to the model as `<model>.training.yaml`.

**The validation gate.** `spec ir mlip-validate --dir D --model M
--held-out test.xyz` compares the model with DFT it has not seen:

| check | default | why |
|---|---|---|
| force RMSE on held-out frames | ≤ 20 meV/Å | three times the 4–7 meV/Å Zhou et al. report for a defect-specific model |
| partial-Hessian frequencies, model against DFT over the same displaced atoms | mean ≤ 2 cm⁻¹, largest ≤ 5 cm⁻¹ | about the width of a room-temperature Raman line |
| overlap of each DFT mode with the model's modes within 5 cm⁻¹ | median ≥ 0.95, lowest ≥ 0.8 | 90% of the motion the same, for the median mode |
| `D`'s runs in the model's training set, by hash | none | a model is not validated on its own training data |
| `D`'s settings against the training data's (the tags `mlip-data` compares) | the same | DFT of another functional, U, ENCUT, spin, charge or POTCAR is another reference |

Each threshold has a flag. `--ignore-setting TAG` accepts a difference
known to be harmless, and records it: ISPIN = 1 against ISPIN = 2 with
zero moments, in a non-magnetic cell, gives the same forces (to 10⁻⁴
eV/Å in CdTe, `docs/pitfalls.md`). Only a model inside every one gives a spectrum
marked `validated: true`, and only with `--mlip-validation` pointing at
the record for the same weights. Without held-out frames the model is
not validated. A foundation model carries no training record, so the
last two checks are not made: validate it on runs it cannot have seen.

**Checked on known answers** (`tests/test_mlip.py`, `tests/test_hessian.py`):
a harmonic calculator with exact force constants gives each spring
network's exact modes, and the exact Raman spectrum with the bulk
tensors. It passes the gate, and the same calculator 20% stiffer fails
it. A calculator whose forces have a curl is refused; one whose energies
are rounded as float32 rounds them is not. Training data is checked on
edited copies of a real 6.6.0 run.

**Run on a real potential:** MACE-MPA-0 (mace-torch 0.3.16, float64, on a
CPU), against the real CdTe force constants of `tests/data/CdTe_bulk_IR`
(`scripts/mlip_foundation_cdte/check.py`):

| | Γ modes from DFT: mean | largest | DFT 139.3 cm⁻¹ mode |
|---|---|---|---|
| the potential alone | 2.1 cm⁻¹ | 6.8 cm⁻¹ | 138.4 cm⁻¹ |
| DFT within 3 Å of a Cd (5 atoms), the potential outside | 1.7 | 6.1 | 138.6 |
| DFT within 5 Å (17 atoms), the potential outside | 1.5 | 5.1 | 138.6 |

- The gate over the 5 atoms within 3 Å fails, narrowly: a mean of 2.04
  cm⁻¹ against 2.0 (largest 2.5, overlaps 1.000). Its held-out frames here,
  the fixture's two displaced statics, test little: their forces are
  near zero, and the RMSE is 0.2 meV/Å. Rattled statics are what the gate
  needs.
- On v_Cd(0), relaxing with it opens the Te–Te dimer from 2.83 Å to 4.10 Å
  and moves atoms up to 0.70 Å. A universal potential need not know a
  defect's own bonding: keep the defect inside R, where the DFT rows are,
  or fine-tune.
- Not run: MatterSim (it needs Python ≥ 3.12).

**Fine-tuned on v_Cd(0)** (`studies/2026-10-15_vCd0_mlip/`, 2026-10-18):
MACE-MPA-0 fine-tuned on one A100 with 40 rattled ISPIN = 2 statics (0.04
Å), 10 held out. Its force RMSE on the held-out statics is 0.7 meV/Å. The
check against the full 378-static result, criteria written before the run:

| filler outside R | R | dimer stretch (cm⁻¹) | weight on the dimer |
|---|---|---|---|
| full finite displacement | | 153.58 | 0.891 |
| fine-tuned | 3 Å | 153.56 | 0.771 |
| fine-tuned | 5.1 Å | 153.57 | 0.864 |
| MACE-MPA-0 | 3 Å | 153.17 | 0.630 |
| MACE-MPA-0 | 5.1 Å | 153.53 | 0.859 |
| bulk | 5.1 Å | 153.61 | 0.895 |

- The fine-tuned model passes the gate at 5.1 Å (forces, frequencies,
  mode overlaps). MACE-MPA-0 fails it on all four.
- The dimer stretch is within 0.02 cm⁻¹ at both R, and the translations
  are at zero.
- **It fails on the dimer's weight**: 0.12 low at 3 Å, 0.027 at 5.1 Å,
  against a tolerance of 0.02. Fine-tuning closes more than half of
  MACE-MPA-0's gap at 3 Å.
- The tolerance was tighter than the route itself: DFT rows with the bulk
  filler give 0.847 and 0.853 at 5.5 and 6 Å (previous section).
- **Where the bulk filler is accepted, use it**: at 5.1 Å it is closer
  than the potential. At 3 Å, where it is refused, the potential gives
  the frequency but not the mode's shape.
- Training on the region further out, not only on rattles of the defect
  cell, is the next thing to try; it is not done.
- A model trained on a GPU loads only on a GPU: check it there
  (`--device cuda`).

**As downloaded, on three other systems** (MACE-MPA-0, an A100 on
BlueBEAR, job 60706188, 2026-11-04; the outputs are on BlueBEAR, not in
this repository). It fails every screen:

| system | result |
|---|---|
| an 11-atom oxychalcogenide from the group's store, whole cell | 4 modes below −20 cm⁻¹; 0.60 eV/Å left on the atoms at the DFT geometry |
| a second one, whole cell | modes 43.7 cm⁻¹ from DFT on average, 138.7 at worst (screen: 5 and 15) |
| NFPP bulk, 208 atoms, whole cell | refused by the reciprocity guard: 0.0231 eV/Å² against 0.01 |
| NFPP with Ti, Nb, Mo on Fe: the gate | force RMSE 98.6, 89.8, 98.0 meV/Å (20); frequencies 56.7, 42.2, 18.1 cm⁻¹ on average (2); overlaps 0 |

- For NFPP the gate also names a level mismatch: the model's training
  data used other U values for Fe and the dopant than the PBE+U runs.
- So no potential is validated as the filler on any system yet. On CdTe
  the fine-tuned one is the nearest.

### Which model, which head, and which level of theory

`--model` takes a name, a MACE model file or `module:function`; `spec info`
lists the names with the level each was fitted to. MACE's multi-head
models, `mace-mh-0` and `mace-mh-1`, need `--model-head`: `omat_pbe`,
`matpes_r2scan` or `omol`. Their release notes name no default, so none is
assumed.

The hybrid Hessian joins the model's force constants to the DFT rows at R,
so the two should be one energy surface. The whole-cell route has no seam,
but its cell was relaxed, and its Born charges computed, at the DFT's
level, so the same holds for it. The levels, from the datasets' methods
sections:

| model, or head | fitted to |
|---|---|
| MACE-MP-0, MACE-MPA-0 (MPtrj; sAlex not checked) | PBE+U, the Materials Project's U |
| MACE-OMAT-0, MH `omat_pbe` (OMat24, Sec. 4.2) | PBE+U, the Materials Project's U (MPRelaxSet) |
| MACE-MATPES-PBE-0 (MatPES, Table S6) | PBE, no U |
| MACE-MATPES-R2SCAN-0, MH `matpes_r2scan` | r2SCAN, no U |
| MatterSim, MH `omol` | not known here |

The parse reads the DFT runs' functional and per-element U from their
INCAR (or vasprun.xml), and refuses a model fitted to another one unless
`--allow-level-mismatch` is given, which records the difference
(`training_level` in the spectrum's record). `--fill mlip` and
`--backend nep` both do this. A model of unknown level is recorded as not
checked. `spec ir mlip-validate`
records the comparison and measures what it does.

On NFPP (PBE+U, U(Fe) = 4.0 eV) every named model differs: the
Materials Project's U(Fe) is 5.3 eV, and an r2SCAN head also changes the
functional. That is what the gate is for. A model can score well against
its own functional's phonons and still sit on another energy surface from
the DFT it is joined to.

The heads of a multi-head model share their weights, so a validation
record applies to its head only.

### What it costs

| step | v_Cd(0), 63 atoms, R = 5.1 Å | NFPP, 208 atoms, R = 4 Å |
|---|---|---|
| displacement statics (needed by every filler) | 96, 79–157 core-h | 150–162, 1,600–5,410 core-h |
| rattled statics, 40 to train and 10 held out | 50, 41–82 core-h | 50, 540–1,670 core-h |
| relaxation steps | already run | already run |
| fine-tuning | under 1 GPU-h | under 1 GPU-h |
| force calls per parse: 1 + 6 per atom outside R, + up to 24 for the guard | up to 307 | up to 1,123 |

- The core-h per static are the hybrid Hessian's (previous section):
  0.82–1.64 for 63-atom CdTe, 10.7–33.4 for 208-atom NFPP. The NFPP rate
  is measured on single displacements chained from the reference WAVECAR.
  Whether a rattled cell converges from it as well is not measured.
- **On a CPU**, one MACE-MPA-0 force call on 64-atom CdTe took 0.83 s
  (float64, an Intel i5-10210U laptop with 4 threads): a v_Cd(0) parse at
  R = 5.1 Å is about 4 minutes. For 208 atoms, *estimated* linear in the
  atoms, about 50 minutes.
- **GPU time is not measured here.** Turiansky et al. report fine-tuning
  "less than an hour" on one GPU (an NVIDIA A100), and about two minutes
  for a model's whole dynamical matrix.
- Against the bulk filler: the potential costs 50 statics per charge
  state, where bulk force constants are paid once per material (156
  statics for NFPP's 208-atom cell). The potential has no
  half-cell-width limit, which keeps NFPP's 104-atom bulk force
  constants to 3.24 Å.
- A foundation model needs no training statics, only held-out frames
  (`spec ir mlip-data --hold-out 1` writes every static as test.xyz) and
  the gate.

## Raman: LEPSILON or LCALCEPS at each displaced geometry

Raman intensities come from d(ε)/dQ, a difference between dielectric tensors
at displaced geometries. `spec raman setup --epsilon-method` chooses how
each ε is computed:

| | `lepsilon` (default) | `lcalceps` |
|---|---|---|
| Method | DFPT: one linear-response step | ε as the derivative of the polarisation in small finite fields (Berry phase) |
| Cost per geometry | One SCF plus the response; very slow on large magnetic DFT+U cells (several days per structure on 104-atom NFPP) | Several SCF runs in a field, often the cheaper trade on a large cell |
| Accuracy | No finite-difference error in ε | A finite-difference error set by the field size (`EFIELD_PEAD`, VASP's default unless set with `--incar`); the field must not close the gap |
| Hybrid functionals | Not supported by VASP | Supported |

Both go through VASP's PEAD routines, so `NCORE = 1` is forced either way.
Every displaced geometry of one calculation uses the same method, since a
difference between two methods' tensors would be meaningless. The manifest
records the method and the parsed spectrum reports it as `epsilon_method`.
An LCALCEPS `vasprun.xml` stores ε as `epsilon_scf`, which the parse reads
as it reads LEPSILON's `epsilon`.

## Raman for every mode, from the IR displacement runs

Per-mode Raman displaces the cell along one mode at a time: two
dielectric runs per mode, chosen in advance. `spec ir setup --with-epsilon`
makes every displacement static a LEPSILON (or, with `--epsilon-method
lcalceps`, LCALCEPS) run as well, so the same runs give the force
constants and, for each displaced atom a and direction β,
∂ε/∂u_aβ = (ε(+u) − ε(−u))/2u. The Raman tensor of *any* mode m is then

    α′_m = V/(4π) Σ_aβ (∂ε/∂u_aβ) X_m,aβ

with X the mass-weighted eigendisplacements: the chain rule along the
displacement raman.py uses, with its V/(4π). `atomic_raman.py` does this.

```bash
spec ir setup --structure vCd0_CONTCAR --output-dir vCd0/ir_near \
    --displace-within 5 --defect-frac-coords 0 0 0 --with-epsilon
spec ir setup --structure CdTe_prim --kpoints "6 6 6" --output-dir bulk/eps --with-epsilon
# ... run both ...
spec raman parse --ir-dir vCd0/ir_near --fill bulk --bulk-fc bulk/ir --bulk-tensors bulk/eps
```

- **The atoms outside R** take bulk atomic Raman tensors (`--bulk-tensors`):
  from `spec ir setup --with-epsilon` on a bulk cell, with Phonopy's
  symmetry-reduced displacements. Each displaced atom's tensor is fitted
  to its runs and their images under its site symmetry, which also fills
  in a direction Phonopy displaced one way only. It is carried to the
  equivalent sites by the space group (a rank-3 tensor: all three indices
  rotate), rescaled by V_bulk/V_defect because ε is a cell average, and
  mapped onto the defect cell with the bulk filler's site map and its
  refusals. In primitive CdTe that is 2 runs.
- **Clamped modes need none of that**: they move the displaced atoms only.
- **`--modes-from DIR`** takes the modes from another calculation of the
  same cell, a full finite-displacement or DFPT run, and the tensors from
  `--ir-dir`. A cell with other atoms or another order is refused.
- **The sum rule** Σ_a ∂ε/∂u_a = 0 (a rigid translation changes no ε) is
  checked on every parse, like `born_charge_sum`, and warned about past
  10% of the largest atomic tensor. A charged cell does not break it: the
  compensating background is uniform. It is the sharpest test that R is
  large enough. On the model below, R = 3.5 Å left it at 20% with the
  intensities still within 1.3% of the strongest line, and R = 5 Å at
  10⁻⁵.
- **The noise is measured in the runs.** Each ± pair gives an odd part,
  the signal, and an even part, ε₀ plus an O(u²) curvature plus noise. The
  scatter of the even parts is an upper bound on the noise; a median
  signal-to-noise below 3 warns. On the noiseless model it is about 100,
  set by the curvature at u = 0.01 Å.

**The displacement, measured.** On 64-atom bulk CdTe at ISPIN = 2
(`studies/2026-10-15_eps_displacement_noise/`, 2026-10-18), dε_yz/du_x
from ± pairs:

| method | EDIFF | u (Å) | dε_yz/du_x (Å⁻¹) | noise | signal-to-noise |
|---|---|---|---|---|---|
| LEPSILON | 1e-8 | 0.005 | 0.04123 | 7.5e-5 | 550 |
| LEPSILON | 1e-8 | 0.01 | 0.04123 | 1.7e-5 | 2,420 |
| LEPSILON | 1e-8 | 0.02 | 0.04122 | 3.7e-5 | 1,130 |
| LEPSILON | 1e-8 | 0.04 | 0.04116 | 9.5e-6 | 4,330 |
| LEPSILON | 1e-6 | 0.005 | 0.04123 | 4.9e-4 | 84 |
| LEPSILON | 1e-6 | 0.01 | 0.04123 | 6.1e-4 | 68 |
| LEPSILON | 1e-6 | 0.02 | 0.04122 | 8.4e-4 | 49 |
| LEPSILON | 1e-6 | 0.04 | 0.04116 | 2.6e-4 | 157 |
| LCALCEPS | 1e-8 | 0.01 | 0.03838 | 0.034 | 1.1 |
| LCALCEPS | 1e-8 | 0.02 | 0.03831 | 0.012 | 3.4 |

- **The defaults are 0.01 Å and EDIFF = 1e-6** on the `--with-epsilon`
  statics (`ir.WITH_EPSILON_EDIFF`; the force-only statics and
  `born_charges/` keep 1e-8). At 0.01 Å, EDIFF = 1e-6 gives the dε/du of
  1e-8 to five figures and the same forces to 2e-6 eV/Å (the moved Cd's
  force constants to 1.5e-4 eV/Å², 3e-5 of its self term), and the eight
  runs took 104 core-h against 180. What it costs is noise: 6e-4 Å⁻¹ on
  each component instead of 2e-5, a signal-to-noise of 68 instead of
  2,420. That clears the bar the study set before the run (30) on CdTe's
  0.041 Å⁻¹; a defect mode whose atomic tensors are much weaker wants
  `--incar EDIFF=1e-8`, which the setup records (`ediff`, `ediff_from` in
  the manifest). One non-magnetic cell was measured; the parse's own
  signal-to-noise is the check on any other.
- **LCALCEPS at these displacements is mostly noise**, and 7% below
  LEPSILON, so the setup warns at a `--distance` below 0.02 Å
  (`ir.LCALCEPS_MIN_DISTANCE_ANG`). At 0.02 Å it is 3.4 times the noise,
  just above the parse's warning level, and nothing larger was measured.
  Those four runs used `vasp_gam`; the others `vasp_std`.
- The twenty tensors are a fixture
  (`tests/data/CdTe_eps_displacement_noise.json`), and the table is
  recomputed from them in `tests/test_atomic_raman.py`.

**What it costs.** Six dielectric runs per displaced atom, against two per
mode for per-mode Raman, so per-mode Raman stays cheaper for up to
3 × (displaced atoms) modes. On v_Cd(0) at R = 5 Å: 96 LEPSILON runs,
≈ 500 core-h at the 5.2 core-h a 64-atom CdTe LEPSILON took at ISPIN=1
(`CdTe_bulk_IR/born_charges/OUTCAR`; *about twice that* at the ISPIN=2 new
runs need), against ≈ 94 core-h for the 9 modes done per mode. On NFPP at
R = 4 Å it is 150–162 dielectric runs, against 20 for 10 modes. Their cost
is not measured: no dielectric run has finished on a 208-atom NFPP cell,
and what has run puts one far above the cost plan's 45–280 core-h
("Measured on NFPP", above). At the 1,500–2,000 core-h extrapolated for
the 104-atom host, 150 runs are over 225,000 core-h. It pays when more
modes are wanted than that, or when nobody knows in advance which modes
carry the defect: then it gives all of them, and IR, from one set of runs.

**Without any defect DFT: projection onto bulk Γ modes.** `spec raman
parse --ir-dir D --projection --bulk-tensors B` follows Hashemi et al.,
Phys. Rev. Materials 3, 023806 (2019), arXiv:1902.02143, Eqs. 7–8. Each
mode j is projected onto the bulk primitive cell's Γ modes, folded into
the cell: w_ij = ⟨e_i^PC|e_j⟩ over the cell's atoms, signed, and
R_j = Σ_i w_ij R_i^PC. Only the bulk's tensors are needed.

- It cannot describe a mode built on a bond the bulk does not have, on a
  defect site, or a folded zone-boundary mode the defect made Raman-active.
  Each mode's captured weight, Σ_i w_ij²/N_cells, is recorded; below 0.8
  (`--projection-threshold`) the mode is listed under `not_described` and
  left out of the spectrum. It is never given a silently small intensity.
- On a model of v_Cd with a 2.83 Å Te–Te dimer, the strongest line is the
  dimer stretch, and its captured weight is 0.00: the projection lists it.
  The TO-like lines (captured 0.83–0.86) come out within 4–10% of the
  atomic tensors'. For Zn on a Cd site, a mass change only, the TO triplet
  keeps 0.976 and agrees to 1.6%.
- It needs the bulk's Γ optical modes apart from the folded ones. With a
  nearly flat optical branch the same vacancy mixed them: no optical mode
  kept more than 0.70, and nothing was described.

**Checked on known answers** (`tests/test_atomic_raman.py`, with a
bond-polarisability model whose ε is an exact function of the geometry):
the T2 Raman tensor of bulk CdTe from atomic tensors matches raman.py's
per-mode d(ε)/dQ to 2 × 10⁻⁵; the symmetry fit recovers the model's
tensors on all 64 atoms of the supercell from 2 displacements; the v_Cd
dimer model's spectrum, DFT tensors within 5 Å and bulk ones outside,
matches the exact one to 2 × 10⁻⁵.

**On the relaxed v_Cd(0) geometry itself** (a bond-polarisability model
on the real cell, against the model's exact spectrum): the bulk tensors
refuse R < 5.1 Å, for the two displaced Cd. From 5.1 Å the strong lines,
the dimer's among them, are within 2%, but the sum rule warns (17.4% at
5.1 Å, 14.8% at 5.5, 8.4% at 6.0) and the worst weak line is 30%, 26% and
13% off. The atoms bonded to the two displaced Cd are not bulk-like
either. So the sum rule is worth reading before the weak lines are.

**On real v_Cd(0) output** (`studies/2026-10-15_vCd0_atomic_raman/`,
2026-10-18). DFT tensors from LEPSILON runs within R, bulk tensors
outside, the modes of the full 378-static run, against the 9 per-mode
lines. Each cell is the atomic route's intensity over the per-mode one:

| mode (cm⁻¹) | per-mode | R = 5.1 Å | 5.5 Å | 6 Å |
|---|---|---|---|---|
| 32.34 | 108.3 | 2.19 | 1.68 | 0.80 |
| 42.96 | 78.1 | 0.65 | 0.66 | 0.72 |
| 60.29 | 70.3 | 1.22 | 1.09 | 1.12 |
| 102.28 | 26.1 | 0.00 | 0.005 | 0.045 |
| 111.12 | 242.8 | 1.27 | 0.71 | 0.92 |
| 122.42 | 7.1 | 0.28 | 0.16 | 0.19 |
| 123.88 | 26.6 | 1.56 | 1.06 | 0.96 |
| 124.58 | 0.03 | 58 | 18 | 10 |
| 153.58 (dimer) | 2,334 | 0.81 | 0.85 | 0.96 |
| dimer / strongest other (9.61) | | 6.11 | 10.86 | 10.03 |
| sum rule | | 50% | 86% | 47% |
| verdict | | FAIL | FAIL (top three differ) | **PASS** |

- **At 6 Å it passes the criterion set before the run**: the dimer over
  the strongest other line within 10% (4% here), the top three in order.
  168 runs, against 18 for the 9 lines per mode.
- That criterion tests the strong lines only. The weak ones are still off
  by factors (102 cm⁻¹ at 5%, 124.6 cm⁻¹ ten times too strong), and the
  convergence is not monotonic: 5.5 Å fails.
- **The sum rule misses by 47% at 6 Å**, where the bond-polarisability
  model gave 8%. Noise does not explain it: these runs are at 0.01 Å and
  EDIFF = 1e-8.

**Why: in this 63-atom cell no atom is bulk-like**
(`studies/2026-10-15_vCd0_atomic_raman/sum_rule.py`). With each atom
outside R on its site's bulk tensor, the residual splits exactly into the
bulk tensors summed over every site (minus the missing Cd's tensor) and
the vacancy's change D = T_DFT − T_bulk to each DFT atom's tensor:

- **The bulk tensors are right.** They sum to 0.85% over their own cell.
  Their norm, 0.101 Å⁻¹, is √6 times the 0.04123 Å⁻¹ the noise study
  measured independently in the same cell.
- **The vacancy changes every DFT atom's tensor, and the change does not
  decay with distance:**

  | atoms | distance (Å) | \|T_DFT\| / \|T_bulk\| |
  |---|---|---|
  | the four Te around the vacancy (two form the dimer) | 2.1–2.6 | 6.8–7.7 |
  | second-shell Cd | 4.5–5.1 | 1.9–3.6 |
  | Te | 5.3–5.7 | 1.7–2.7 |

- So the 35 atoms outside 6 Å cannot be bulk-like either. Their bulk
  tensors are wrong by as much, and no R inside this cell closes the sum
  rule. The cumulative change swings between −1.5 and +3.4 times what it
  must reach, shell by shell, instead of converging.
- In a 13.1 Å cell, an atom 6 Å from the vacancy is nearly halfway to the
  vacancy's next image.
- **The runs are consistent.** Atoms the vacancy makes equivalent get
  equal tensors (the four Te at 5.3–5.4 Å: 0.177 Å⁻¹ each), and the
  dimer line comes out at 0.955 of its per-mode intensity. An overall
  scale error would show there, squared.
- **Ruled out:**
  - **A defect state:** the vacancy cell is closed-shell, its gap 0.704 eV
    against the bulk's 0.668, ε∞ 8.53 against 8.72, and no partly
    occupied state.
  - **One tensor added to every far atom,** signed by its charge or not: it
    explains 3–5% of the changes beyond 4 Å.
  - **The relaxation of each atom:** atoms 0.05–0.06 Å off their bulk sites
    change by 1.4 to 2.6 times the bulk tensor.
- **The change decays, but not to bulk within the cell**
  (`studies/2026-10-18_vCd0_far_atom_tensors/`, 2026-10-19). The two
  atoms furthest from the vacancy, 12 more LEPSILON runs:

  | atom | distance (Å) | \|T − T_bulk\| / \|T_bulk\| |
  |---|---|---|
  | Te, 5.3–5.7 Å (the R = 6 Å runs) | 5.3–5.7 | 1.4–2.6 |
  | Te 51 | 8.56 | 0.48 |
  | Cd 0 | 11.28, equidistant from the vacancy and its image | 0.44 |

  The criterion, written before the runs, called below 0.2 bulk-like and
  above 0.5 not: both are in between.
- **The change is in what cubic symmetry forbids.** The defect cell is mm2,
  the dimer along [1̄1̄0], the twofold axis along z. For Te 51 the bulk
  components of the x and y displacements are kept to 1% (0.0408 against
  0.0412 Å⁻¹). The change is in the z displacement, which now moves ε_xx,
  ε_yy and ε_zz, and in components zero in the bulk. So the far change is
  the defect's lowered symmetry felt across the cell, not each atom's
  local geometry. A long-range coupling to the dimer, which is 7.8 times
  as polarisable, fits; it is not proven.
- **For this cell**: the bulk tensors outside R are wrong by 45% even at
  the furthest atom, so no R closes the sum rule. The strong lines,
  carried by atoms inside R, are reliable. For the weak lines, per-mode
  Raman (2 runs per line) is cheaper than DFT tensors for all 63 atoms
  (198 more runs). Whether a larger cell reaches bulk-like atoms is not
  known.
- **What it means for the 6 Å pass**: the dimer line rests on the dimer
  Te, which are inside R and DFT. The weak lines, made of motion further
  out, take the wrong bulk tensors, which is why they are off by factors.
  For this cell, correct weak lines need DFT tensors for all 63 atoms
  (210 more LEPSILON runs), or a larger cell.

## Sorting Raman-candidate modes by frequency is not enough

You have to project onto the atomic motif you actually care about.
Motivated by a real result on neutral v_Cd in CdTe: the Te-Te dimer's
stretch mode sits at 153.6 cm⁻¹ with 89% of the mode's weight on the two
dimer atoms, while the *highest*-frequency modes nearby (173.5, 167.3
cm⁻¹) turn out to be carried by Cd atoms 5.4 Å from the defect — picking
the top few modes by frequency would pick exactly the wrong ones.
`phonons.mode_character(eigendisplacement, structure, atom_indices)`
decomposes a chosen pair's *relative* motion (`u_b - u_a`) into components
parallel (`stretch`) and perpendicular (`bend`) to the equilibrium bond
axis, each a genuine fraction in `[0, 1]` of the pair's own relative-motion
norm (`stretch + bend == 1` whenever there's any relative motion at all;
both `0` for a rigid translation, where there's none to decompose) —
`weight` is `phonons.localization_ratio`, reused, not reimplemented.
`phonons.rank_modes_by_character` sweeps *every* mode (not just a
frequency-sorted top-N) and sorts by whichever character component
matters; `geometry.find_shortest_pair` auto-detects a candidate dimer
(`find_shortest_pair(structure, species="Te")`) instead of requiring its
site indices by hand. `raman.character_filter` turns this into a
ready-made `mode_filter` for `raman.generate_raman_displacements`/
`generate_raman_calculation` — the thing that actually makes Raman
tractable on a low-symmetry defect cell: out of 186+ modes, target the ones
that carry the defect rather than trying (or guessing which) to do them all.

This is exactly the case `examples/02_mode_character.ipynb` walks through
interactively.

## Getting Gamma-point frequencies/eigendisplacements from a `Phonopy` object

One call, not a hand-rolled conversion. `phonons.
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

## XPS reports shifts, not absolute binding energies, on purpose

A periodic-cell calculation has no vacuum level, and PAW core-level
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

Each species is referenced against its own sites at the same level, so a
**dopant** has no reference: a bulk cell does not contain it, and in a
self-referenced cell its only site is the defect. Its shift is left out
of the sticks, with a warning, and listed under `unreferenced_species` in
the spectrum's metadata; the host species are referenced as usual. Its
sites are kept, under `unreferenced_sites`, with their binding energies
(minus the core eigenvalue, as parsed: NFPP's Ti 2p 436.04, Nb 3d 191.59,
Mo 3d 214.38 eV), `aligned_binding_energy_eV` when an alignment is given,
and `referenced: false`; `--rows-output` keeps their rows the same way,
with `shift_eV: null`, and `xps plot --mode distance` leaves them out. A
level only the dopant has (Nb's or Mo's 3d, in a host with no 3d) is
handled the same way. Until this version they were dropped from both,
while the warning said they were kept. A dopant's own line at a
concentration is `spec sample --dopant-line` (below). A reference that
shares no species with the defect cell at all is refused, and so is a
self-referencing radius that reaches every site.

## UV-Vis/EELS needs a real k-mesh and a lot of empty bands

Unlike every other module here. `optical.py`'s `generate_optical_calculation`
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

The parse reads the dielectric function from OUTCAR, and VASP 6.6.0
prints it there on fewer energies than the run used: on NFPP's runs, 300
rows for `NEDOS = 3000`, every 10th point, 0.17 eV apart in the bulk cell
and 0.31 eV in the defect cells against `CSHIFT = 0.1`. Every point is in
`vasprun.xml`, which is not read for optics. `spec optical parse` warns
with both counts and the step, and the result's metadata keeps them as
`outcar_energy_grid`; a peak position read off such a spectrum is known
no better than the step.


## DAS: a cross-section per defect, not the supercell's excess

A defect supercell's extra absorption (`subgap_absorption`'s excess) is
taken at the supercell's own defect concentration: ~4.6e20 cm^-3 for one
defect in 64 CdTe atoms. It therefore changes with the cell.
`optical.absorption_cross_section` gives what does not: the absorption per
defect, sigma(E) in cm^2. That is the dilute-limit slope d alpha / d N,
`V (4 pi E / hc) Im[(eps_defect - eps_bulk) / (2 sqrt(eps_bulk))]`, from
one ground-state LOPTICS run per charge state plus the bulk supercell. It
needs no WAVEDER and no alignment.

- **A real sample.** `defect_absorption(sigma, N)` is the defect's
  differential absorption at a real concentration, N sigma, in cm^-1.
  `differential_absorption` is PyTASER's two-system DAS.
- **Supercell convergence.** The supercell's own difference, V (alpha_d -
  alpha_b), is only a chord to its own concentration. How far it is from
  the slope is recorded as a convergence check, warned about above 20%.
  On a synthetic model it is 0.3% at 2000 A^3, growing roughly as 1/V.
- **Mismatched energy grids.** Defect and bulk runs get different LOPTICS
  grids, so the bulk is resampled onto the defect's with a cubic spline.
  Linear interpolation next to a sharp host peak made errors of 55% of
  the signal.
- **What this feeds.** These are the sigma_q in the defect-TAS
  superposition (`docs/roadmap.md`, item 13).

## TAS: PyTASER's method, natively, and where it departs

`tas.py` computes transient absorption the way PyTASER does: the
ground-state interband matrix elements from one LOPTICS `WAVEDER`,
re-weighted with pump-off occupations (full valence band, empty conduction
band) and pump-on ones (electrons and holes at quasi-Fermi levels, at a
given temperature and carrier density). Then Delta alpha = alpha(on) -
alpha(off). The module docstring's part 2 lists every departure from
PyTASER, each measured on PyTASER's own CdTe fixture and pinned by a test.
Two of them change the numbers materially:

- **Quasi-Fermi levels on the k-point eigenvalues, not the smeared DOS.**
  PyTASER's DOS route puts the electron level 0.158 eV below the CBM, in
  the SIGMA tail of the Gamma-point state. The occupations then applied to
  the actual k-point states hold a tenth of the requested electrons and a
  twentieth of the holes at 300 K, and almost none at 77 K, so the
  spectrum's amplitude is off by the same factors. Here both densities
  equal the requested one by construction; `quasi_fermi_levels="dos"` keeps
  PyTASER's route, with a warning.
- **Neither `ISYM=0` nor, usually, `LVEL` is required.** The isotropic
  response is invariant under the point group, so irreducible k-points
  give the same spectrum (8 k-points against 36, same TAS to 5e-5). Only
  pymatgen's `DielectricFunctionCalculator` refuses symmetry. Without
  LVEL the WAVEDER is an NBANDS x NELECT block, but it is Hermitian, so it
  still holds every pair touching those bands. Parsing checks coverage for
  each calculation. `inputs.tas_incar` sets LVEL anyway and leaves
  symmetry on.

The channels (bleach, stimulated emission, hole absorption, electron
absorption) and band pairs sum to Delta alpha *exactly*: each part's Delta
eps is divided by the one denominator sqrt(eps_on) + sqrt(eps_off). A
first-order expansion's residual would grow with density, to 18% at
1e20 cm^-3 on the fixture.

**A spin-polarised host is refused.** Every check above was made on
`ISPIN = 1` output. The model carries the spin index throughout, but no
spin-polarised `WAVEDER` has been compared with VASP's own eps2, so the
order of its two spin blocks is pymatgen's assumption rather than
something measured. `spec tas parse`, `defect` and `kinetics` therefore
stop on `ISPIN = 2` and say why. `--allow-spin-polarised`
(`allow_spin_polarised=True`) reads the run anyway: it warns, writes
`spin_polarised: not validated ...` into the spectrum's metadata, and
leaves the eps2 self-check as the only evidence that the file was read
correctly, so keep `--no-vasp-check` off with it. A non-magnetic cell
that was merely run with `ISPIN = 2` is better rerun with `ISPIN = 1`.
`LNONCOLLINEAR`/`LSORBIT` runs are refused with no waiver.

**Defects: added to the host, never run through it.** A defect
supercell's in-gap states need occupations of their own, set by capture
rather than by a quasi-Fermi level. Its defect concentration, ~4-5e20
cm^-3 for one defect in 64 CdTe atoms, also exceeds typical TAS carrier
densities, so inside this model the defect level would soak up every
photo-excited carrier. `spec tas setup` refuses `--from-json` for that
reason.

Defects enter instead through `tas.defect_transient_absorption` (`spec
tas defect`), a dilute-limit superposition:

- the bulk TAS at the free-carrier densities;
- plus N_X sum_q Delta f_q sigma_q: the per-defect cross-sections of the
  charge states (`spec optical das`), weighted by how the pump shifts the
  populations.

Charge balance takes the captured carriers out of the bands. The
populations are either given, or come from the capture coefficients
through `srh.steady_state_trapping` (`--electron-capture`,
`--hole-capture`): a Shockley-Read-Hall steady state, solved with the
charge balance.

- Without a dark Fermi level it is capture-only. Given the transition
  levels, it warns where thermal emission would compete.
- With one (`--dark-fermi-level`, and `--transition-level` for each link),
  the host holds background carriers, and the dark defect is spread over
  its charge states in equilibrium. Thermal emission is included, at the
  rates detailed balance with that dark state sets, so with the pump off
  nothing changes and nothing recombines (`docs/roadmap.md`, item 13).
- Or the dark state comes from doped (`--doped-thermodynamics`,
  `--defect`). That gives the Fermi level, at equilibrium or quenched from
  an `--annealing-temperature`; the charge-state fractions, with
  degeneracy factors; and the concentration. The TAS host then has to be
  on doped's functional: its gap must match doped's to 0.05 eV.

**Across pump-probe delays.** `spec tas kinetics`
(`kinetics.pump_probe_kinetics`, then `tas.transient_absorption_kinetics`)
integrates the carriers and the defect in time after the pulse: capture
and emission at the defect, and radiative (B) and Auger recombination in
the bands. It then computes the TAS at each delay, giving the delay-energy
map a TAS experiment measures, with `spec tas plot --trace-energy` for the
kinetic traces. It reproduces the closed-form radiative and Auger decays
and the low-injection SRH lifetime. Where trapping is fast it settles to
the single-delay SRH snapshot, and where it is not, at early delays or for
a defect that empties slowly, it does not.

**Several defect species.** Real samples have several kinds of defect,
which share the carriers: each sees the n and p the others leave. `--defects
FILE` on `spec tas defect` and `spec tas kinetics` takes them all
(`srh.shared_steady_state_trapping`, `tas.defects_transient_absorption`,
`kinetics.pump_probe_kinetics(species=...)`). Paths in the file are
relative to it:

```yaml
dark_fermi_level: 0.3          # or a doped: block, as below; or neither, with a dark_charge each
defects:
  v_Cd:
    concentration: 1.0e16
    transition_levels: {0: 0.48, -1: 0.22}
    cross_sections: {0: vCd_0.json, -1: vCd_m1.json, -2: vCd_m2.json}
    electron_capture: {0: 1.0e-8, -1: 1.0e-9}
    hole_capture: {-1: 1.0e-7, -2: 1.0e-6}
  Te_Cd:
    concentration: 3.0e15
    transition_levels: {2: 0.21, 1: 0.34}
    cross_sections: {2: TeCd_p2.json, 1: TeCd_p1.json, 0: TeCd_0.json}
    electron_capture: {2: 1.0e-8, 1: 1.0e-8}
    hole_capture: {1: 1.0e-7, 0: 1.0e-7}
```

With a `doped:` block (`thermodynamics`, `chempot_limit`,
`annealing_temperature`, `bulk_dos`, `gap_tolerance`,
`fixed_concentrations`) in place of `dark_fermi_level`, every defect's dark
state and concentration come from doped, at one Fermi level. Every defect has capture coefficients (their
shared SRH steady state) or none does (`light_populations`, for `tas
defect` only). The file is read by `defects_file.py`, which `spec sample`
shares (next section). It refuses a key it would not use: `transition_levels`
with neither `dark_fermi_level` nor a `doped:` block, and `doped_name`
without a `doped:` block.

Each defect may also give `kind: intrinsic` or `kind: extrinsic`. Without
it, `spec sample` infers the kind from the defect's doped-style name (its
`doped_name` if given) and the host's elements (doped's bulk supercell, or
the `--bulk` directory's POSCAR, CONTCAR or vasprun.xml): a vacancy `v_X`
is intrinsic; a substitution `A_B` or an interstitial `A_i` is extrinsic
when `A` is not a host element, intrinsic otherwise (an antisite, a
self-interstitial). A `kind` that contradicts the host, or any other value,
is refused, naming the defect. When the host or the name's form is unknown,
a given `kind` is kept unchecked and an absent one is `null`. The kind is
recorded per defect in `checks.defects` of `sample_<technique>.json` and in
each point of a scan's JSON.

## Spectra at real defect concentrations

A defect supercell holds one defect: 63-atom CdTe holds 4.5×10²⁰ cm⁻³.
Quenched from 873 K at the Te-rich limit, doped puts v_Cd at 2.9×10¹⁵
cm⁻³ (`tests/data/CdTe_doped_thermo`). `spec sample` turns per-defect
results into what such a sample shows (`sample.py`):

  S_sample = S_bulk + Σ_X Σ_q N_X f_{X,q} ΔS_{X,q}

- N_X is the concentration of defect X (cm⁻³), f_{X,q} the fraction of it
  in charge state q.
- ΔS_{X,q} is the **per-defect excess**: the defect supercell's spectrum
  minus the bulk's for the same volume, per defect, in physical units. It
  is the dilute-limit slope, as `optical.absorption_cross_section` is for
  UV-Vis (previous sections).

```bash
spec sample --technique ir --bulk bulk/ir --defects defects.yaml --linewidth 4 \
    --fill bulk --bulk-fc bulk/ir --detection-limit 0.01
spec sample --technique ir --bulk bulk/ir --defects defects.yaml --linewidth 4 \
    --fill bulk --bulk-fc bulk/ir --scan annealing_temperature 600 700 800 900
```

**What the populations mean** is recorded per defect
(`checks.defects.<X>.population`): the concentration's source and units
(cm⁻³, every charge state), the Fermi level's source, the measurement and
annealing temperatures, equilibrium against frozen-in totals, the population
dropped with charge states that have no data, and whether neutrality was
*solved by doped*, *solved at the fixed totals*, *externally imposed*, or
*not checked*. A file `concentration` given while doped solves the Fermi
level replaces doped's total without re-solving it: this is warned about
and recorded as `externally_imposed`, not as a charge-neutral state. Before
this version it was silent; the numbers are unchanged.

**A dopant at its measured concentration** goes under the doped block
instead, `fixed_concentrations: {v_Cd: 1.0e17}` (doped's defect names,
cm⁻³, every charge state together; `annealing_temperature` is needed).
Those totals are held during the anneal and after the quench, and the Fermi
level is solved with them there at both: the other defects freeze in at the
Fermi level the dopant gives the anneal, and the charge-state fractions are
the neutral ones. In Te-rich CdTe at 873 K, V_Cd held at 10¹⁷ cm⁻³ (35 times
its own total) lowers the anneal's Fermi level by 0.246 eV and freezes in
696 times more of each 2+ donor. doped 3.2.1 itself fixes a concentration
only after the anneal and only through py-sc-fermi; this is
`from_doped.anneal_with_fixed_totals`, on doped's public concentrations and
carrier densities. It returns doped's own anneal and quench when the total
fixed is doped's own (to 10⁻⁷ eV), and agrees with the py-sc-fermi route to
10⁻⁷ eV and 7 × 10⁻⁷ of every total. The limit: a fixed defect does not
crowd the free ones off its site (doped's site competition is the one of
its unscaled concentrations), an error of the order of its site fraction.

**Charged IR states and their Born charges** (new): `born_from: {q: DIR}`
per defect names the neutral-count donor of each charged state, relative to
the file, checked as `spec ir parse --born-from` checks one (same atoms,
order and lattice; a donor known to be charged refused) and recorded in each
excess (`born_charges`). A charged state with none warns that it uses its
own LEPSILON. `born_from` is IR only, not for q = 0, and not with
`larger_dirs`. Every line of a stage-by-stage example is in
[`cookbook.md`](cookbook.md#spectra-at-real-concentrations-spec-sample).

**The defects file** is `spec tas defect`'s, with a directory per charge
state:

```yaml
doped:
  thermodynamics: CdTe_thermo.json.gz
  chempot_limit: CdTe-Te
  annealing_temperature: 873        # quenched; leave out for equilibrium
  # fixed_concentrations: {v_Cd: 1.0e17}   # held at 873 K and after, neutrality solved with it
defects:
  v_Cd:
    dirs: {0: vCd0/ir, -1: vCd-1/ir, -2: vCd-2/ir}
  Te_Cd:
    concentration: 1.0e16           # overrides doped's without re-solving, recorded
    dirs: {2: TeCd+2/ir, 1: TeCd+1/ir, 0: TeCd0/ir}
```

- Concentrations and fractions come from `from_doped.dark_defect_state`:
  in equilibrium, or quenched from `annealing_temperature`, at a
  chemical-potential limit, at a given (`dark_fermi_level`) or solved
  Fermi level. doped's documentation calls the quenched ("frozen defect")
  approach the more valid default when an annealing temperature is known.
- Without doped, `concentration` with `dark_charge`, or `dark_fermi_level`
  with `transition_levels`, as for TAS.
- A charge state with no directory is dropped if it holds no more than
  `--max-dropped` of the defect (default 10⁻³), and refused otherwise.
- Other keys: `configurations: {q: doped entry}`, `defect_frac_coords`,
  `alignment: {q: eV}` (XPS, XAS), and `larger_dirs` with a top-level
  `larger_bulk` for a second supercell size. Over several techniques
  (`spec report`), `dirs: {ir: {0: DIR}, xps: {0: DIR}}`.

**What ΔS is, technique by technique:**

| technique | ΔS per defect | S_bulk |
|---|---|---|
| UV-Vis | `absorption_cross_section`, cm² | α, cm⁻¹ |
| EELS | V (ε_defect − ε_bulk), cm³, complex: summed as ε, then the loss taken (below) | −Im(1/ε_bulk) |
| IR | each mode's integrated absorption on a Lorentzian, defect cell less bulk, cm² | α, cm⁻¹ |
| Raman | activity relative to the bulk's strongest line, per volume | relative |
| photoemission | weighted PDOS from `compare_bulk_defect_pdos`, defect cell less bulk | per cm³ |
| NMR, XPS | each site within R moved from its own bulk site's line to its shift; an atom the cell has not, its line taken away | the bulk's sites' lines, area one |
| XAS | each absorber within R, its spectrum less its own bulk site's; an absorber the cell has not, its bulk site's spectrum taken away | per absorber |

Each row is one entry of `sample.ROUTES`: its builder, whether it gives
lines (summed on the union of their ranges) or a continuous spectrum (on
the range all of them cover), and the `spec sample` flags it takes, needs,
and passes on. The CLI reads its flags and refusals from there, so a new
technique is one entry. The site sum takes another line shape
(`site_excess_from_rows(line=...)`, area one; recorded as `line_shape`),
and the absorber sum keeps the kind and units of its spectra: χ(k) summed
absorber by absorber stays χ(k) in Å⁻¹, a sum of μ(E) with χ(k) is
refused, and so is an energy alignment of χ(k), which a change of E0 does
not shift rigidly.

- **Raman** gives relative intensities only. An absolute cross-section
  needs the laser frequency and resonance.
- **EELS: sum ε, then take the loss.** The loss −Im(1/ε) is not linear in
  N; ε is. `spec sample --technique eels` (`sample.eels_excess`) builds
  ΔQ = V (ε_defect − ε_bulk) on the bulk's energies, the defect's ε
  splined onto them as for the UV-Vis cross-section, and
  `sample.transformed` gives −Im(1/(ε_bulk + Σ N f ΔQ)), with the rule of
  `optical.energy_loss_function` (`optical.loss_function`) and no
  broadening beyond the runs' own CSHIFT or η. `--component` as for UV-Vis.
  The contributions written are the scaled per-defect losses,
  N f V (L(ε_defect) − L(ε_bulk)); `non_additivity` (sample metadata, and
  a summary in `checks`) is the sample less the bulk and those: what
  summing the loss itself would get wrong. It falls with N at first
  order, as the defect signal does, so relative to the signal it need not
  vanish. Refused when either run has no real part of ε. The directories
  are the LOPTICS (or GPAW) runs, under `dirs: {eels: ...}` or bare
  charge states. `sample.transformed` takes any transform in
  `sample.TRANSFORMS` (a route's `transform`), with the linear quantity in
  each spectrum's `metadata["linear"]`.
- **NMR, XPS, XAS** are site-resolved: the fraction of nuclei or absorbers
  a defect affects is N n_R / n_species, recorded. Sites beyond R are
  taken as the bulk's; one shifted by more than half a linewidth is
  warned about. A charged XPS or XAS cell needs its alignment, as the
  parses refuse one without.
- **XAS: each absorber against its own,** in the same way: where the bulk's
  absorbers are several inequivalent sites, each of the defect cell's is
  paired with its own bulk site (`pair_sites`, so the bulk XAS must be set
  up on the supercell the defect cell was made from, and is refused
  otherwise), and its excess is its spectrum less that site's. Where they
  are all one site (CdTe), that site is every absorber's own, and the bulk
  may be any cell of the host.
- **XAS at a dopant's own edge** (`spec sample --technique xas
  --dopant-edge Ti`): the host has no Ti, Nb or Mo site, so there is no
  bulk spectrum and no excess per host absorber (the host-edge route
  would divide by zero host absorbers, and now refuses, pointing here).
  The sample's edge is the average over every dopant absorber:
  Σ_X Σ_q N_X f_{X,q} Σ_sites μ_site / Σ_X Σ_q N_X f_{X,q} n_X, with n_X
  the atoms of the element in X's cell, read from its structure and
  checked against the sites' multiplicities. A cell with two dopants
  counts both; doubling every concentration leaves the edge unchanged.
  The bulk term is zero and the result says so in its `notes`. A defect
  whose cell has no such atom adds to neither sum and is refused by name
  (leave it out of the file); so is an element the host has, which is a
  host edge (`sample.dopant_edge_average`, `DopantEdgeError`).
- **XPS of a dopant's own line** (`spec sample --technique xps --level 3d
  --dopant-line Mo --reference-compound moo2/xps --reference-alignment 0
  [--reference-be 229.0]`; `--dopant-line` stands for `--species`): the
  same average as the dopant edge, per dopant atom, of each atom's line
  (a Lorentzian of FWHM `--linewidth`, area one) at its shift from a
  reference compound of the element (MoO₂, MoO₃) set up with `spec xps
  setup` at the same settings:

    ΔE = (BE_atom + C_q) − (⟨BE⟩_ref + C_ref)

  BE is minus the core eigenvalue, as `xps.py` parses it, and ⟨BE⟩_ref
  the reference's mean over its atoms of the element. C_q is the defect
  cell's alignment from the defects file (`alignment: {q: eV}`), applied
  as for a host line (added to the binding energies, as `spec xps parse
  --alignment` does; a charged cell needs one). C_ref is the reference
  compound's, in the same convention, and has to be given: a host line is
  referenced to the host's own sites, but two crystals share no far field,
  so no alignment between them can be computed here. `--reference-alignment
  0` takes each cell's own average electrostatic potential as its zero, as
  VASP does, and is recorded as given; it is an approximation of order the
  difference of the two compounds' mean potentials, which nothing here
  measures. With `--reference-be`, the reference's measured binding energy
  at that level, BE_ref,exp + ΔE is reported as each atom's absolute
  binding energy and as the sample's mean (`checks.mean_binding_energy_eV`,
  beside `mean_shift_eV`, the concentration-weighted mean over dopant
  atoms); the spectrum's axis stays ΔE. A comparison with a measured
  spectrum (`spec sample --measured`, `spec compare`, `measured.agreement`)
  puts the line on E + ΔE first, so a measured line overlays it with no
  alignment; without `--reference-be` it needs a stated alignment rule
  ([`measured.md`](measured.md)). The reference's path, formula,
  mean, site spread, alignment and settings are recorded. Refused
  (`sample.DopantLineError`): an element the host has (a host line), one
  in neither host nor cell, no reference or one without the element or the
  level, no `--reference-alignment`, `--species` another element, the
  reference flags without `--dopant-line`, and a reference run at other
  settings than the defect cell: another functional, U on an element both
  have, ENCUT (one set and one at its POTCARs' default included), POTCAR
  of an element both have (from the POTCAR or the OUTCAR's echo of it),
  XPS method, or core-hole charge or treatment (the rules of
  `pl_workflow.check_consistent_settings`). Spin is not compared: it is
  the compound's own physics. What neither run records (no ENCUT in
  either, as `spec xps setup` writes none by default; no POTCAR) is listed
  under `not_compared` and warned about. A reference whose sites of the
  element spread by more than half the linewidth (several oxidation
  states) is warned about. Tests: `tests/test_sample_dopant_xps.py`.
- **Lines on one grid** (XPS, NMR, paramagnetic NMR, Mössbauer, EFG):
  every excess and the bulk are drawn again on the sum's grid
  (`Route.common_grid`). Each builder's own grid reaches its lines' range
  plus 20 linewidths, and padded with zeros onto a wider sum's grid a
  substitution's excess left the Lorentzian tails of the line it takes
  away unsubtracted: on NFPP the summed Fe 2p area was off by
  2.6–4.5 × 10⁻⁵ from 1 − [dopant]/[Fe]. It now equals it to rounding
  (`tests/test_sample.py`). The site routes had the same fault, and the
  bulk line too, taken from whichever defect came first: on NFPP it
  differed from the exact sum of its lines by 6.4 × 10⁻⁴ of its maximum
  for ⁵⁷Fe Mössbauer (zero past the first builder's range) and
  1.9 × 10⁻³ for ²³Na |C_Q| (0.1 MHz Lorentzians interpolated linearly).
  Every line is now drawn on the sum's grid
  (`tests/test_sample_common_grid.py`). IR and Raman still draw each
  defect's modes on its own grid and interpolate: their builders take
  `grid_cm1`, and drawing again would compute the phonons, or run the
  filler, twice.
- **NMR, XPS: each site against its own.** A host's inequivalent sites
  of one species sit at different shifts: NFPP's 15 O sites span 1.82 eV
  of O 1s. So the bulk's line is its sites' lines, each at its shift
  against the species' mean over atoms, and the defect cell's atoms are
  paired with their own bulk sites by position (`geometry.pair_sites`:
  one to one, least total displacement, minimum image; refused for two
  cells that are not one supercell). Each site within R moves from its
  own bulk site's line to its shift. A bulk atom with no partner (a
  vacancy of the species, or the site a substitution took) takes its
  line away, and one beyond R is refused. Against one line at zero, each
  site's shift would carry its own site's offset into the defect signal:
  on NFPP, O 1s sites more than 8 Å from Ti_Fe sit at −0.60 to +1.25 eV
  against the species mean, and at −0.12 to −0.05 eV against their own
  sites. A bulk set up on its inequivalent sites reports one per group,
  with the group's size; each atom takes its group's value, and a
  grouping that symmetry (symprec 0.01) cannot reproduce is refused.
- **NMR across two cells** carries the difference of their G=0 terms in
  every shift. On the real CdTe pair in `tests/data` it is 369.2 ppm
  (821.8 in the bulk, 452.7 in v_Cd(0)), recorded as
  `g0_offset_in_shifts_ppm`. In that v_Cd(0) cell, Te 5.4 Å from the
  vacancy is shifted by 10⁴ ppm too, so R = 5.1 Å (the four nearest Te)
  leaves part of the cell's response out, and the warning says so.
- **Paramagnetic NMR** (`--technique paramagnetic_nmr`): the same site
  sum, with each atom at its paramagnetic shift instead of a shielding
  difference. `--bulk` and each state's `dirs` are hyperfine
  (LHYPERFINE) runs, and each atom's shift is its Fermi-contact shift
  at `--shift-temperature` by the Curie law (`paramagnetic.contact_shift`:
  A_ion = A_VASP ⟨S_z⟩/S, B_hf = A_ion/(γ/2π), δ_FC = B_hf g_e μ_B
  S(S+1)/(3 k_B T)) plus `--orbital-shift` (with
  `--orbital-shift-source`, as `spec nmr parse --paramagnetic`).
  `--spin` is S of the host's centres and of every state without its
  own `spin: {q: S}` in the defects file; the number of centres is the
  OUTCAR's local moments above 0.5 μB, checked against ⟨S_z⟩/S. With
  `--bulk-shielding` and `shielding_dirs: {q: DIR}` (LCHIMAG runs of the
  same atoms), each atom also gets its orbital shift against the bulk's
  mean. The shifts are absolute, not referenced. Defect atoms within R
  replace their own bulk sites' lines, as for NMR. Every line is one
  atom's, so the sum is linear in N with no transform after it; the
  excess records `non_additivity` as zero. Refused: a missing
  temperature (no default, the shift goes as 1/T), a non-hyperfine run,
  and a closed-shell state given as paramagnetic (S = 0, or a converged
  magnetisation below 0.5 μB). A closed-shell **bulk** is a diamagnetic
  host, its contact shifts zero. The single-spin model of
  `nmr.paramagnetic_shifts` applies: one S per cell, all centres aligned
  ([`paramagnetic.md`](paramagnetic.md)). A state whose centres are not
  alike (a dopant with its own S, or antiparallel to the host) takes
  `group_spins: {q: {GROUP: S}}`, `flip_dirs: {q: {GROUP: DIR}}` (the
  same cell with that group's spins reversed, one per group but one) and
  optionally `group_sites: {q: {GROUP: species or [indices]}}`: each
  group then enters with its own S(S+1), every centre along the field
  (`paramagnetic_flip.py`, paramagnetic.md "Mixed centres"). Without
  them such a state is refused, naming `flip_dirs`. Tests:
  `tests/test_sample_paramagnetic_nmr.py` and
  `tests/test_paramagnetic_spin_flip.py`, on stand-in cells.
- **TAS** at real concentrations already is `spec tas defect --defects`,
  with the same file: it needs the host and the pump. **PL** is not a sum
  over defects: concentration scales its intensity, not its shape. `spec
  sample` refuses both, and says so.
- **IR or Raman from a `--displace-within` run** needs a filler: with the
  clamped partial Hessian's few modes, "the cell less the bulk" means
  nothing, and it is refused.

**IR in absolute units.** One damped oscillator per mode, in a medium of
index n (SI):

  ∫ α dν̃ = N |z_m|² e² / (12 n c² ε₀ u)

with z_m = Σ_a Z*_a·X_m,a in e/√amu, as `ionic_dielectric_tensor` takes
it, for a randomly oriented or cubic sample. It follows from the
oscillator sum rule, ∫ ω ε″ dω = πA/2 whatever the damping, with
A = N|z_m|²e²/(3ε₀u) and α = ωε″/(nc). Two tests hold it: its static
limit, Σ A_m/ω_m², is the orientation average of `ionic_dielectric_tensor`
to 10⁻¹²; and integrating α of the full oscillator model, κ from √ε, gives
it to 0.2%. n is the host's at those wavenumbers, by default √ε∞ of the
bulk's Born-charge run, recorded. Two limits:

- inside the host's reststrahlen band the bulk itself absorbs
  10⁴–10⁵ cm⁻¹ (CdTe's TO line: 4.6×10⁴ cm⁻¹ at its peak with a 3 cm⁻¹
  linewidth, in the tests), so a dilute-perturbation transmission picture
  does not apply there;
- the Lorentz local-field factor is not included.

**Checks, in the metadata:**

- N_X V_cell > 1 is refused: the sample would be more concentrated than
  the supercell, and its result extrapolated.
- The defects are independent only while their perturbed regions do not
  overlap. The probability that a defect has another within its region,
  P = 1 − exp(−Σ_X N_X V_R,X), is recorded and warned about above 0.05: the
  sum leaves out what the defects do to each other, a term of that order.
  V_R is the sphere of `--perturbed-radius`, by default half the defect
  supercell's smallest width, since the calculation says nothing past it
  (the site radius R for NMR, XPS, XAS).
- A charge state with several configurations in doped within 3 kT of the
  lowest (each holding at least e⁻³, 5%, of it) is refused unless
  `configurations` names the one its spectrum is. At the annealing
  temperature for a quenched sample. doped also lists some configurations
  as defects of their own (CdTe's `Te_i_Td_Te2.83_a` and `_b`); those are
  not detected, and each is a defect in the file.
- Two supercell sizes: the larger's excess is built too and the largest
  difference recorded, relative to it. For IR at Γ the two are different
  samplings of the dispersion, so expect them to differ.

**Outputs:** the sample spectrum, the bulk, each defect and charge state's
contribution, a figure, and a visibility table. Its windows are
`windows.interesting_windows` of the sample against the bulk; at real
concentrations none may pass the 5% threshold, and the windows are then
the supercell's own, which the table says. In each: the defect signal, the
bulk, their ratio. "Visible" only against `--detection-limit` (relative to
the bulk) or `--absolute-detection-limit`, which the user gives: none is
built in. `--scan` repeats the sum over annealing temperatures,
chemical-potential limits or Fermi levels, with the excesses built once,
and draws the defect signal against the condition
(`scan_<technique>_<parameter>.png`). Beside it, `series_<technique>_<parameter>.png`
(`plotting.plot_sample_series`) overlays the sample spectrum at every
point, the bulk dashed, coloured along the parameter on a sequential
colormap (viridis; the colourbar's ticks are the values, or
`--scan-labels`), with the excess (sample − bulk) at each point in a
panel below. Refused points are not drawn; a note under the figure names
them and the defect that refused them.

**A concentration series** (new): `--scan concentration_scale 0.2 1 2`
multiplies fixed totals by each factor, `--scale-defects` names which
(file or doped names; default every `fixed_concentrations` total, or
without a doped block every file `concentration`), and `--scan-labels
"x=0.01" "x=0.05" "x=0.10"` labels the points. Where doped solves the Fermi
level, neutrality is re-solved at the scaled totals
(`anneal_with_fixed_totals`), so the defects left free follow the dopant:
in Te-rich CdTe, V_Cd held at 3 × 10¹⁷ instead of 10¹⁷ cm⁻³ lowers the
anneal's Fermi level by 53 meV, and the 2+ donor Te_i freezes in
exp(2 ΔE_F / kT) = 4.1 times more. Scale 1 is the unscaled sample, number
for number. A defect doped solves freely cannot be scaled (its total
would not be the one neutrality was solved at): name it under
`fixed_concentrations`. Without a doped block, or at a given Fermi level,
the file concentrations scale alone. A point where a defect is above its
supercell's own concentration is kept in the scan JSON as `refused`, with
the defect, both concentrations and why, and marked on the figure; scans
over the other conditions still stop there, as before.

**In the report:** `spec report --defects FILE` adds, for each technique
the file has directories for, its sample figure and table to
`summary.md`. The linewidth defaults to the report's own broadening and
R to `--reference-radius`, both recorded; `--sample-option
TECHNIQUE.KEY=VALUE` sets either, and the species and level of NMR and
XPS. The report's IR sample cannot take a filler: give it full
finite-displacement or DFPT runs.

**Checked on known answers** (`tests/test_sample.py`): N → 0 gives the
bulk; the excess is linear in N; a defect split into two identical halves
gives the same spectrum, and a negligible species changes nothing; the IR
formula against the oscillator model and `ionic_dielectric_tensor`; on a
spring network, a stiffened bond only moves IR intensity between modes,
as the sum rule says it must; the NMR site fraction on synthetic shifts;
Raman against the bulk's strongest line; concentrations and fractions
against doped's own `get_fermi_level_and_concentrations` on
`tests/data/CdTe_doped_thermo`, to 10⁻⁶; the NMR route on the real bulk
and v_Cd(0) shieldings; and each refusal. On a host with two O sites, 4
and 8, 1 eV apart (through `spec xps setup` manifests and ICORELEVEL
OUTCARs): a defect cell whose sites all sit where their bulk sites do
gives no excess, where one line at zero gave one; one site moved by
0.3 eV moves exactly one atom's line from its own site; a vacancy takes
exactly one atom's line away, at its site; and where every atom of the
species is one site, the result is the one-line route's. `pair_sites`
finds each atom's own site in a shuffled, relaxed cell, and the vacancy
and the substituted site.

**Mössbauer and EFG at concentration** (`spec sample --technique
mossbauer` and `--technique efg`, `sample.quadrupole_excess`). Both read
LEFG runs with `nmr.parse_nmr_calculation` and follow the NMR site route:
each atom is one line of area one, the atoms within `--radius` of the
defect move from their own bulk site's line to their own
(`geometry.pair_sites`), and an atom the defect cell does not have (a
vacancy, or the site a substitution took) takes its line away. Counting
atoms is linear in N, so the sum leaves no remainder other than the
defects' overlap.

- `mossbauer` (⁵⁷Fe only). Each Fe atom is a zero-field powder doublet
  with its lines at ±|ΔE_Q|/2 mm/s (`nmr.mossbauer_quadrupole_splitting_mm_s`,
  Q = 160 mb, E_γ = 14.4129 keV), half the area on each line. A site's
  area is its share of the Fe atoms. This assumes the same ⁵⁷Fe abundance
  and the same Lamb–Mössbauer factor at every site, and a thin absorber.
  **The isomer shift is not computed and is set to zero.** Every doublet
  is centred at 0 mm/s, and every excess records `isomer_shift_mm_s: 0`
  and says so in `notes`. A measured spectrum therefore matches only in
  its splittings, not in its centre shifts. `--linewidth` is the FWHM of
  each line, in mm/s.
- `efg` (`--species`, `--efg-quantity c_q|eta`). The site-weighted
  distribution of |C_Q| (MHz; a powder sees only its magnitude) or of η
  (dimensionless): one Lorentzian of FWHM `--linewidth` per atom. It is a
  distribution of parameters, not an NMR lineshape.
- Refused: Fe in `efg` (57Fe has no quadrupolar NMR state; use
  `mossbauer`), a species with no quadrupolar isotope
  (`QUAD_EFG_MOMENTS` None, such as P, Cd or Te), any atom with no C_Q
  (no moment known) or no splitting, and any species other than Fe in
  `mossbauer`. Checked in `tests/test_sample_mossbauer_efg.py`: the doublet
  positions from a hand-computed V_zz, the area fractions, a removed and a
  moved Fe, the |C_Q| and η distributions, the concentration-scale-1 point
  equal to the unscaled sum, and each refusal.

**Run on real defects: doped NFPP.** Ti, Nb and Mo on Fe and the Na
vacancy: 16 defect states and the bulk, 208 atoms each, PBE+U, summed at
x = 0.05 in the reducing and the oxidising limit. The runs and
their results are on the `feat/nfpp-spectra` branch
(`studies/2026-10-23_nfpp_tier1`, `studies/2026-10-23_nfpp_xas`).
None is compared with a measured spectrum yet.

- **These samples are not dilute.** P(overlap) is 0.12–0.26 for UV-Vis and
  0.25–0.49 at R = 6 Å for XPS and XANES, against the 0.05 the sum warns
  at. The spectra are the independent-defect model past where it holds.
- **UV-Vis.** The oxidising samples gain a band at 1.0–1.4 eV, about five
  times the bulk's tail there, from the neutral Na vacancy. Nb's reducing
  sample has a band at 1.9–2.6 eV from Nb on Fe.
- **XPS**, each site against its own bulk site. The Na 1s, P 2p and O 1s
  lines move by at most 16 meV and change by 2–8% of the bulk's peak. The
  oxidising Fe 2p line gains a shoulder at +4.6 eV, 2.2–2.4% of the line:
  the Fe that holds the neutral Na vacancy's hole. It is an initial-state
  shift, so a measured one would be smaller.
- **XANES** (FEFF), the 18 sums at the host edges. The largest change in
  each sample, as a fraction of the bulk's maximum:

  | sample | Na K | P K | Fe K |
  |---|---|---|---|
  | Ti, reducing | 1.9% | 0.5% | 2.1% |
  | Ti, oxidising | 4.3% | 1.5% | 2.8% |
  | Nb, reducing | 2.0% | 1.1% | 2.1% |
  | Nb, oxidising | 5.6% | 3.3% | 3.2% |
  | Mo, reducing | 1.9% | 0.9% | 2.0% |
  | Mo, oxidising | 4.2% | 1.9% | 2.7% |

  FEFF gives each site its own energy window, shifted by up to 0.6 eV, so
  the sum keeps the range every site has: it trimmed 0.46 eV at the bottom
  and 1.13 eV at the top. Mo's Na and Fe sums needed 22 sites rerun
  ([`backends.md`](backends.md#when-a-site-gives-up-on-bad-counts)).
- **EFG.** `spec nmr parse` read all 17 cells. `spec sample` now has the
  `mossbauer` and `efg` routes (below), but they have not been run on these
  cells yet, so they are not summed. The ⁵⁷Fe quadrupole
  splittings are 2.45–3.46 mm/s, except for one Fe in each neutral
  Na-vacancy cell at 0.83 and 0.85 mm/s: the same Fe as the XPS shoulder.

**Against a measured spectrum.** `spec sample ... --measured SIDECAR
--tolerance T [--align RULE ...]` also writes
`compare_sample_<technique>_vs_<measured>.png` and `.json`. The figure is the
measured spectrum, the computed sum over it after the stated alignment and
normalisation, and the residual below. Above it are the agreement metrics at the
stated shift and at zero shift. Under it are the source, the DOI and the rules.
`spec compare --computed FILE --measured SIDECAR` does the same for any
spectrum JSON the package writes: a sample, a scan point, or a per-state
parse (sticks broadened by a stated `--fwhm`). The rules are
`measured.agreement`'s, and nothing is fitted ([`measured.md`](measured.md)).

**Not done:** a comparison of a real sample sum with a measured spectrum
(none has been made yet); routes for EXAFS
(the site-resolved pattern of XAS, on χ(k)); a visibility table or scan
for TAS; Raman absolute cross-sections; and the local field.

## XRD: the average crystal, not the supercell

A powder pattern is easy to compute. Making it say something about dilute
defects is the work: at 10¹⁶–10¹⁹ cm⁻³ the Bragg intensities barely
change, and what a diffractometer can see is the lattice parameter moving.
So `xrd.py` gives that shift, against a resolution you supply, a clear
place. **The pattern of a defect supercell is not a sample's**: its
superlattice reflections come from the periodic order of defects that a
real sample does not have. `spec xrd pattern` refuses one it can recognise
(give `--bulk-structure`), and `--defect-supercell` draws it labelled as
such.

```bash
spec xrd pattern --structure CdTe_conventional.cif --wavelength CuKa --two-theta 10 90
spec xrd sample --bulk-structure CdTe_conventional.cif --bulk-supercell bulk/relax --defects defects.yaml \
    --elastic-outcar elastic/OUTCAR --resolution 0.005
spec xrd plot --input sample_xrd.json
```

**Patterns and structure factors.** `structure_factors` returns complex
F_hkl, vectorised, with pymatgen's atomic scattering parameters,
occupancies, Debye–Waller factor exp(−B s²) with s = sin θ/λ, and its
Lorentz-polarisation factor. Neutrons take pymatgen's coherent scattering
lengths. Bulk CdTe reproduces `XRDCalculator().get_pattern(structure,
scaled=False)` and `NDCalculator` to 10⁻¹¹, with and without Debye–Waller
factors and partial occupancy, and a hexagonal cell gets the same
four-index families. The indices are those of the cell given: pass the
conventional cell for conventional labels. Not included: anomalous
dispersion (f′, f″), which matters near an absorption edge of an element
in the sample; absorption; extinction; preferred orientation; and the
neutron lengths are pymatgen's real ones, so an absorbing nucleus such as
Cd is not treated as one.

**The lattice parameter, from the elastic dipole** (Clouet, Varvenne &
Jourdan, arXiv:1802.04062, Eq. 33). A fixed-cell relaxation leaves a
residual stress, and P_ij = −V (σ_ij^defect − σ_ij^bulk), the bulk being the
same supercell with the same settings so that the Pulay stress cancels.
The relaxation volume tensor is ΔV_ij = S_ijkl P_kl, and at concentrations
N_X the mean strain is ε̄_ij = Σ_X N_X S_ijkl P_kl^X; in a cubic host,
δa/a = N ΔV/3 with ΔV = Tr P/(3B).

- The two runs must match in ENCUT, PREC, ISPIN, functional and U, and
  have the same cell; anything else is refused.
- **ISPIN = 1 runs of this VASP 6.6.0 build are refused.** Their stress is
  wrong: every CdTe fixture here prints about 2,144 kB (214 GPa).
- **The sign of VASP's printed stress is measured, not assumed.**
  Pressure must rise on compression, so the compressed of two cells prints
  the larger mean if VASP prints pressure (`xrd.measure_stress_sign`). On
  VASP 6.6.0 at ISPIN = 2 it does: primitive CdTe at 0.99 a0 against
  1.01 a0 (`studies/2026-10-15_xrd_stress_sign/`, run 2026-10-17). At
  a0 the print, +13.27 kB, agrees with −dE/dV from the three energies,
  +14.58 kB. So `xrd.VASP_STRESS_SIGN` is −1; `--vasp-stress-sign`
  overrides it, recorded.
- Elastic constants are given (`--elastic C11 C12 C44`, cubic), read
  from a VASP IBRION = 6, ISIF = 3 OUTCAR ("TOTAL ELASTIC MODULI", whose
  rows VASP orders XX YY ZZ XY YZ ZX; they are put in Voigt order), or
  read from a JSON file (`--elastic-tensor`: the 6×6 in GPa, Voigt order,
  as `xrd.elastic_tensor_from_strains` builds it from ± strained statics
  when IBRION = 6 is too expensive). Cubic constants for a non-cubic host
  are warned about: that is an isotropic approximation. `--no-strain`
  leaves the lattice alone and keeps the amplitudes.
- **The cell the constants were measured on is compared with the defects'
  host supercell.** The constants are that cell's, and the stresses are
  the host's. `--elastic-outcar` carries its cell and stress, and so does
  an `--elastic-tensor` file written from `elastic_tensor_from_strains`
  (its `cell`); for constants that come without one, `--elastic-cell`
  names the OUTCAR of the run they came from, or a structure file. The
  record's `elastic_tensor_cell` has both cells, the integer supercell
  matrix between them, the strain from one to the other, the volume
  change and the pressure difference, and above 0.5% linear strain it
  warns. That threshold is a choice, not a measurement. NFPP is the case
  this was written for: its tensor was measured on the DFPT cell (18.39 ×
  10.77 × 6.60 Å), its defects sit in a host of 18.00 × 10.61 × 6.49 Å,
  and the two are 2.1% and 5.9 GPa apart. How far that moves the constants
  is not estimated. Constants given without a cell are not compared, and
  the record says so; a host that is not an integer supercell of the
  constants' cell in the same orientation gets lengths, angles and
  pressures recorded, and no strain.

**Charged defects.** The pressure of a charged periodic cell is not
uniquely defined (Bruneval, Varvenne, Crocombette & Clouet, PRB 91,
024107 (2015)), so neither is its elastic dipole. q ≠ 0 is refused unless
`--allow-charged`, which records the caveat. **This matters often**:
doped's fractions frequently make a charged state the majority. On the
CdTe fixture, v_Cd quenched from 873 K at the Te-rich limit is 96.5%
neutral (E_F = 0.33 eV), but at E_F = 0.40 eV 88% of it is v_Cd(−2).
Bruneval's correction is on the roadmap.

**Static displacements and occupancy, to first order in N.**
ΔF_X(G) = F_defect cell(G) − F_bulk cell(G) at the bulk's reciprocal-lattice
points only, after aligning the defect cell onto the tiled bulk (its
origin may be anywhere). The supercell matrix comes from the two cells; a
non-integer one is refused. The defect cell's superlattice reflections are
dropped and counted (6,876 within 90° for a 64-atom CdTe cell with Cu Kα).
Per bulk cell, F(G) = F_bulk(G) + Σ_X N_X V_bulk ΔF_X(G). For an unrelaxed
vacancy this is exactly a fractional-occupancy model, to 10⁻¹². **Diffuse
(Huang) scattering is not included**, nor terms beyond first order in N.

**Peak shifts.** Δ(2θ) = −2 tan θ ε_G, ε_G the strain along G. `spec xrd
sample` prints δa/a and Δ(2θ) for the five strongest reflections, and calls
a shift visible only against `--resolution`, which you give; no
instrument number is built in. `spec xrd plot` overlays sample and bulk,
zooms on the strongest reflection wide enough that a relative change of
10⁻⁴ shows, and prints the shift.

**What it costs**: nothing beyond the fixed-cell relaxations doped already
runs, the bulk supercell with their settings, and one IBRION = 6 run of the
primitive cell for the elastic constants. The sign measurement cost
2–4 core-h (estimate; `studies/2026-10-15_xrd_stress_sign/`).

**Measured on CdTe** (same runs; PBE, ENCUT 450 eV, ISPIN = 2, the
fixtures' a0 = 6.5434 Å):

| quantity | value |
|---|---|
| C11, C12, C44 (GPa), IBRION = 6 | 52.5, 35.8, 19.2 |
| B (GPa), from the C's / from E(V) | 41.4 / 41.8 |

These are at the fixtures' a0, where the cell is under +13 kB, not at
PBE's own lattice parameter. No experimental comparison is quoted here.

v_Cd(0), 63 atoms at Γ against the 64-atom bulk at Γ: Tr P = −14.79 eV,
relaxation volume −19.11 Å³, δa/a = −6.4 × 10⁻⁷ at 10¹⁷ cm⁻³. Γ only, as
the relaxation was run; the 2×2×2 pair (stage 2) is not run.

**Checked on known answers** (`tests/test_xrd.py`): pymatgen's X-ray and
neutron patterns; a pristine supercell gives n F_prim at the bulk's
reflections and zero at the others; the unrelaxed-vacancy identity, also
with the cell's origin moved; the shift formula against the exact Bragg
angles of strained cells (isotropic, uniaxial, shear); Vegard linearity;
the cubic relaxation volume; the dipole, its refusals and the sign
measurement on synthetic OUTCARs and on the real CdTe pair; the
elastic-moduli reader, on the real IBRION = 6 OUTCAR; and `spec xrd`
end to end.

**Not done**: v_Cd(0)'s dipole is Γ only, and its OUTCARs are not
fixtures; diffuse scattering; anomalous dispersion; Bruneval's correction for charged
cells.

## PL from four points: Lumabi's method, on VASP

Lumabi (Bouquiaux *et al.*, JOSS 11, 9145 (2026)) computes
phonon-resolved luminescence with ABINIT. Its method is being brought to
VASP in packages. **Done so far: the four-point 1D model and the ΔSCF
stages (P1a), the multi-phonon lineshape (P1b), and the embedding of
force constants into a larger cell (P1c), and `spec pl` with the doped
route, the plots and the report section (P2a), and the guards across
calculations (P2b; [`pitfalls.md`](pitfalls.md), "Photoluminescence").**
A worked example on a model with exact answers is
[`examples/05_photoluminescence.ipynb`](../examples/05_photoluminescence.ipynb).
Not done: any run on real VASP output (the validation package). No ΔSCF run of VASP has been parsed yet, and the
lineshape has not been run on real defect phonons; see "What is not
validated" below.

### The four points

A_g and A_e are the ground state at the ground and excited geometries;
A_g* and A_e* the excited state at the same two. "Excited" and "ground"
are the initial and final states of the emission. From the AbiPy Book's
theory page, Eqs. 28-29 and 43-48 (`photoluminescence.four_point_model`):

- E_abs = E(A_g*) − E(A_g); E_em = E(A_e*) − E(A_e); E_ZPL = E(A_e*) − E(A_g);
- E_FC,e = E(A_g*) − E(A_e*); E_FC,g = E(A_e) − E(A_g);
- ΔQ² = Σ_a m_a |R_e,a − R_g,a|², with pymatgen's atomic masses;
- Ω² = 2 E_FC / ΔQ² for each state; S_em = E_FC,g / ħΩ_g, S_abs = E_FC,e / ħΩ_e.

This is the harmonic limit of the sampled path that `spec pl` already
fits. On two quadratic surfaces the two give the same Ω and S;
`compare_four_point_with_fit` reports their difference on real ones,
which measures anharmonicity along the path. A Franck-Condon shift that
is not positive is refused: the "relaxed" geometry is then not that
state's minimum.

Two kinds of transition give the same four points:

- `dscf`: an internal transition in one charge state, by constrained
  occupations (`dscf.py`);
- `charge`: a transition between charge states q and q − 1 with the
  carrier at a band edge (Alkauskas *et al.*, PRL 109, 267401 (2012)). The
  two geometries are the two relaxed charge states. Total energies of
  different charge states are never subtracted; the ZPL is doped's
  transition level against the band edge (`charge_transition_zpl`), and
  the doped route that fetches it is still to be written (P2a).

Checked against Lumabi itself: on the NV⁻ files AbiPy ships (63 atoms),
every energy, ΔQ and ΔR agree with `abipy.lumi.deltaSCF.DeltaSCF` to
rounding, and ħΩ and S to 1.4 × 10⁻⁸, the two codes' values of ħ and the
atomic mass unit.

### The ABINIT → VASP map

Each VASP entry was read on the VASP wiki on 2026-11-10, unless it says
otherwise.

| Lumabi step | ABINIT mechanism | VASP equivalent | Notes |
|---|---|---|---|
| Constrained occupations (LumiWork) | occupations given per band and spin | `ISMEAR = -2` with `FERWE` (up) and `FERDO` (down), one value per band per k-point, band index fastest; `NBANDS` written explicitly | If VASP raises NBANDS for the parallel layout it stops on the FERWE count and prints the NBANDS it used. Run on a number of ranks that divides NBANDS. Written run-length encoded (`125*1 1*0 1*1 65*0`), as the wiki's example is |
| Keeping the excited state | ABINIT's own handling | `LDIAG = .FALSE.` with `ALGO = All` (default here) or `Damped`; restart from the ground-state WAVECAR | The wiki allows LDIAG = .FALSE. with Damped and All only, and says All "tends to reorder" during the minimisation. It also says LDIAG = .FALSE. was broken from 5.4.1 to 6.4. Xiong & Hautier (arXiv:2505.04748) found that 6.2.1 dropped the constraint during a relaxation and that 6.4.2/6.4.3 did not converge, with HSE06. **6.6.0 is untested here** |
| Four-point outputs | `GSR.nc`, `HIST.nc` | `OUTCAR`: energy, forces, and the eigenvalues and occupations of *every* ionic step; `PROCAR` for the character of the orbitals | pymatgen keeps the last step's eigenvalues only, so `dscf.read_outcar_run` reads the OUTCAR itself |
| Inputs generated as the flow runs | AbiPy flow | staged setup: `generate_dscf_excited`, then `generate_dscf_statics` once the relaxation's CONTCAR exists | doped-spectra prepares, the user submits. The statics stage checks the relaxation before writing anything |
| Bulk phonons on a dense q-mesh, folded | DFPT at any q (DDB), interpolated | VASP DFPT (`IBRION = 7/8`) is Γ-only. Bulk force constants come from a supercell (finite displacements, or Γ DFPT in a supercell) and `Phonopy.ph2ph` Fourier-interpolates them to the q-points commensurate with the target cell (`embedding.bulk_in_target_cell`) | A real difference between the codes. The bulk force constants reach half the width of the supercell they were computed in; beyond it the interpolation adds nothing. The record gives that range |
| Defect phonons in a small cell | DFPT or finite differences | *not wired (P2a)*: the existing finite-displacement IR setup, full or `--displace-within R` | |
| Interchange format | phonopy objects | phonopy objects | `lineshape.PhononModes.from_phonopy`; the package's own modes (`ir.gamma_modes`) go in through `from_eigendisplacements`. `embedding.embed_force_constants` returns a Phonopy object |

### ΔSCF in stages

```python
from doped_spectra import dscf

dscf.generate_dscf_excited("v_X_0/vasp_std", "pl", ("down", 126, 127))   # or "homo-lumo:down"
# ... run pl/excited_relax ...
dscf.generate_dscf_statics("pl")        # refuses if the relaxation left the state
# ... run pl/Ag, pl/Ag_star, pl/Ae_star, pl/Ae ...
result = dscf.parse_dscf_calculation("pl", defect_frac_coords=[0.5, 0.5, 0.5], radius=3.0)
result["model"]["E_ZPL_eV"], result["model"]["S_em"]
```

The ground run must be spin-polarised and at the Γ point. A k-mesh is
refused unless occupations are given for every k-point; "HOMO → LUMO" is
refused when either level is degenerate, because which orbital is meant is
then the user's choice. NUPDOWN is not written with `ISMEAR = -2`; the
electron count and the moment of the occupations are checked instead, and
a spin flip needs `allow_spin_flip=True`.

A_g* is run as a static although the relaxation's first ionic step has
the same geometry and occupations: PROCAR exists for the last ionic step
only, and the character check needs the orbitals at the ground geometry.
The two energies are compared.

The parse refuses: a changed NBANDS, an unconverged SCF, a relaxation that
ran out of steps, occupations that differ from the ones asked for at any
ionic step, a static more than 2 meV from the relaxation at the same
geometry, and a constrained orbital whose atomic weights changed between
A_g* and A_e* (cosine similarity below 0.8, a provisional threshold).
`allow_state_mismatch=True` reads on and records what failed. It reports,
without refusing, eigenvalues out of index order near the changed bands
and every occupied level above an empty one.

`generate_dscf_check` prepares Xiong & Hautier's test: orbitals sorted by
eigenvalue, occupations to match, restart with `LDIAG = .TRUE.`; a run
already converged at its first step confirms the state.

### The multi-phonon lineshape

`lineshape.py`, from Alkauskas *et al.*, New J. Phys. 16, 073026 (2014)
and Jin *et al.*, Phys. Rev. Materials 5, 084603 (2021). With e_ν the
orthonormal eigenvectors at Γ of the final electronic state, and
ΔR = R_e − R_g:

- from displacements: ΔQ_ν = Σ_a √m_a e_ν,a · ΔR_a;
- from forces: ΔQ_ν = ∓ ω_ν⁻² Σ_a (F_a / √m_a) · e_ν,a. The sign is minus
  for the ground-state force at the excited geometry (A_e, F = −K_g ΔR)
  and plus for the excited-state force at the ground geometry (A_g*,
  F = +K_e ΔR), so that ΔQ_ν is the projection of ΔR either way;
- S_ν = ω_ν ΔQ_ν² / 2ħ, S = Σ S_ν, S(ħω) = Σ S_ν δ(ħω − ħω_ν);
- G(τ) = exp[s(τ) − s(0)], s(τ) = Σ_ν S_ν [(n_ν + 1) e^{−iω_ν τ} + n_ν e^{+iω_ν τ}],
  with n_ν the Bose occupation; A(ε) is its Fourier transform with a
  Lorentzian of full width `zpl_width_eV`. ε is the energy given to the
  lattice. Emission is ∝ E³ A(E_ZPL − E), absorption ∝ E A(E − E_ZPL),
  each at unit area.

```python
from doped_spectra import lineshape as ls

modes = ls.PhononModes.from_phonopy(phonon)                # the defect cell, as one unit
mapping = ls.map_onto_phonon_cell(dscf_structure, modes.structure)
factors = ls.huang_rhys_factors(modes, delta_R=model["delta_R_vectors"], forces=four_points.forces_Ae,
                                forces_at="Ae", mapping=mapping, e_fc_eV=model["E_FC_g_eV"])
band = ls.multiphonon_spectrum(model["E_ZPL_eV"], factors, zpl_width_eV=0.001,
                               broadening_fwhm_eV=0.006, temperature=300)
```

Emission uses the phonons of the ground state and the force at A_e.
Absorption uses the excited state's phonons and the force at A_g*;
with ground-state phonons it needs `equal_mode_approximation=True`, which
is recorded.

Displacements are refused when the phonon cell is not the ΔSCF cell. In a
larger cell only the forces are used, on the atoms the small cell maps to
and zero elsewhere. A mapping that fails or is ambiguous is refused.

Three widths, all the caller's, all recorded: `zpl_width_eV` (Lorentzian,
every line), `broadening_fwhm_eV` (Gaussian on S(ħω): smooths the sideband
and leaves the zero-phonon line alone), `inhomogeneous_fwhm_eV` (Gaussian
on the whole band). There is no default.

The three rigid translations are found by their overlap with a uniform
shift and excluded. Any other mode below 5 cm⁻¹, or imaginary, is refused:
the forces route divides by ω², so S_ν grows as ω⁻³. 5 cm⁻¹ is the
tolerance the hybrid Hessian already uses for a rigid translation.
`allow_soft_modes=True` drops such modes and records them.

Every result carries: Σ S_ν ħω_ν against the four-point E_FC (the harmonic
identity; the difference measures anharmonicity or inconsistent
settings), the two routes side by side when both are given, the
localisation ratio β_ν = N / IPR_ν of each mode, and the time grid with
the change at its last refinement.

Checked: one mode gives the Poisson progression at T = 0 and the Bessel
closed form at finite T; A integrates to 1 and its mean is Σ S_ν ħω_ν at
any T; on a spring network with exact force constants the two routes
agree to rounding and the harmonic identity is exact. On harmonic
surfaces the many-mode S is *below* the 1D S of the same pair of
geometries, because S = ΔQ² ⟨ω⟩ / 2ħ and the 1D model uses √⟨ω²⟩.

Against Lumabi, with the same Phonopy object and the same ΔR and ΔF (NV⁻
geometry and forces from AbiPy's data, synthetic force constants): S_ν
and S agree to 10⁻⁷, S(ħω) to 10⁻⁴, and A and L at 0 and 300 K to
2 × 10⁻⁴ of the peak, once four conventions are matched:

- AbiPy's `w` is a Gaussian FWHM in meV on the whole band:
  `inhomogeneous_fwhm_eV` here, not `broadening_fwhm_eV`;
- AbiPy's `lamb` gives a Lorentzian of full width `lamb / π` meV;
- AbiPy's `A_hw` is not normalised, and its integral changes with
  temperature; the comparison is at unit area;
- AbiPy's localisation ratio is 3N Σ e⁴ over the 3N Cartesian
  components, which depends on the orientation of the axes. Here it is
  the per-atom form of Alkauskas *et al.*, N Σ_a |e_a|⁴.

### Embedding into a larger cell

`embedding.py`: defect force constants near the defect, bulk force
constants elsewhere, in a target cell of any size (Alkauskas *et al.*
2014; Razinkovas *et al.*, PRB 104, 045303 (2021), Sec. V). It is the
hybrid Hessian taken to a larger cell, on the same code: the bulk source,
the site mapping with doped's tools and its refusals, the symmetrisation,
the cutoff and the acoustic sum rule are `hessian.py`'s. With the target
equal to the defect cell and `pair_rule="either"` it returns
`assemble_hybrid_force_constants` exactly (tested to 10⁻¹⁰).

```python
from doped_spectra import embedding, lineshape as ls

embedded = embedding.embed_force_constants(
    defect_phonon, "bulk_ir_dir", defect_frac_coords, r_defect=3.0, r_bulk=6.0, target=(3, 3, 3))
modes = ls.PhononModes.from_phonopy(embedded.phonon)
factors = ls.huang_rhys_factors(modes, forces=four_points.forces_Ae, forces_at="Ae", mapping=embedded.mapping())
```

For each pair of atoms, in this order: farther apart than `r_bulk` (R_b),
zero; both within `r_defect` (R_d) of the defect, the defect cell's
value; otherwise the bulk value. R_d is a distance from the defect in the
defect cell, R_b a distance between the two atoms. `pair_rule="either"`
takes the defect value when one of the two is within R_d, the hybrid
Hessian's rule, which needs only the rows of a `--displace-within` run.

Two limits, both from the defect cell being periodic, and neither applies
when the target is the defect cell itself:

- R_d must be below half the cell's smallest perpendicular width;
- a pair that takes a defect value must be closer than that half width,
  because the cell's force constant for a more distant pair is that of a
  nearer image. Two atoms within R_d can be 2 R_d apart, so either R_d is
  below a quarter of the width or R_b is below half of it. Razinkovas
  *et al.* use the second (5.6 Å and 7 Å in a 14.2 Å cell). Lumabi's
  automatic radius, the inscribed sphere with no second radius, is
  refused here.

The embedded cell is the pristine target cell with every mapped
defect-cell atom at its relaxed position, the unoccupied bulk sites
removed, and the atoms with no bulk site added. A substituent keeps the
bulk force constants of the site it sits on for its far pairs; an
interstitial has none. A defect site outside R_d is refused, and the
record gives the largest distance between an atom and its bulk site.

Polar hosts: with Born charges and a dielectric tensor on the bulk
object, the non-analytic term enters the interpolation at every
commensurate q ≠ 0. Nothing is added at q = 0, where a periodic cell has
no macroscopic field. On the real CdTe force constants in this repository
(64 atoms) embedded in 128, the top mode is 157.3 cm⁻¹ without the term
and 161.7 with it; the TO modes at 139.3 are in both.

Cost: dense diagonalisation, (3N)³ operations and 3 (3N)² doubles: 0.5 GB
at 1500 atoms, 3.6 GB at 4096. Above 4000 atoms it is refused unless
`max_atoms` is raised.

Checked: bulk force constants interpolated into a larger cell are the
exact ones of a nearest-neighbour spring model; pristine into pristine
gives the bulk modes folded to Γ for any R_d; a substituent, a vacancy and
an interstitial embedded into cells of 1, 2 and 8 defect cells give that
model's force constants in the target cell to 10⁻⁸; three translations at
zero; the Huang-Rhys factor of a fixed force moves less at each step
from 63 to 511 to 1727 atoms.

Against Lumabi's `Embedded_phonons`, on the same two Phonopy objects with
R_d = `rc_2`: frequencies agree to 10⁻³ cm⁻¹, and S and the localisation
ratios with them, when the force constants' row sums have no off-diagonal
part. Otherwise the two sum rules differ: AbiPy corrects the α = α
components of the self-terms and leaves the translations at up to
3 cm⁻¹; here the whole self-block is set and they are at zero. AbiPy's
`rc_1` did not behave as a cutoff on the pair separation on the test
lattice (it removed nearest-neighbour bonds and produced modes at
246i cm⁻¹), so it was set out of reach and `r_bulk` has no AbiPy
counterpart in the tests.

### From the command line

A transition between two charge states doped has relaxed. `--defect-entry`
is the state after the emission, `--excited-entry` the state before it:

```bash
spec pl setup --transition charge --from-json thermo.json \
    --defect-entry v_Cd_-1 --excited-entry v_Cd_0 --ispin 2 --potcar POTCAR \
    --phonons defect --output-dir pl
# run pl/Ag_star, pl/Ae and pl/phonons/phonon_displacements/disp-*
spec pl parse --dir pl                                     # 1D model, four points
spec pl parse --dir pl --model multid --zpl-width 0.001 --broadening 0.006 --temperature 10 300
spec pl parse --dir pl --model multid --zpl-width 0.001 \
    --bulk-phonons bulk_ir --embed-into 3 3 3 --radii 3.0 6.0     # embedded: the force route
spec pl plot --what lineshapes --dir pl --output band.png          # or spectral-function, relaxation, diagram
spec report --defect pl=pl --output-dir report
```

- Only the two cross statics are written: `Ag_star` (the initial charge at
  the final geometry) and `Ae` (the final charge at the initial one). The
  two relaxed points take doped's own supercell energies, which is only
  right if the new statics run with the same code, settings and POTCARs;
  `--all-four` runs them instead.
- The zero-phonon line is doped's: the difference of the two named
  entries' formation energies at E_F = 0, charge corrections included,
  against the band edge the carrier comes from. On doped's CdTe example,
  v_Cd ε(0/−1) is 0.483 eV above the VBM, so electron capture by v_Cd(0)
  has E_ZPL = 1.016 eV in a 1.499 eV gap. Without a `DefectThermodynamics`
  the line must be given at parse time (`--e-zpl`), and is recorded as
  given.
- The entries used are the ones named. Other configurations of either
  charge state within 0.1 eV are printed and recorded; none is chosen for
  you.
- Each state's INCAR is inherited from its entry, with NELECT from the
  charge-state guards, written for both states so that the parse can check
  which charge each static ran at. Any other tag that differs between the
  two is refused: on the CdTe example the neutral entry ran with ISPIN = 1
  and the charged one did not say, so `--ispin 2` has to be given for
  both.
- doped's two relaxations need not list their atoms in the same order or
  image (in the CdTe example the vacancy is at the origin in one cell and
  at the centre in the other). The excited cell is re-indexed onto the
  ground one with doped's `orient_s2_like_s1`, and the manifest records
  the largest displacement before and after (11.2 Å and 0.78 Å there).
- `--phonons defect` (or `embedded`) writes the displacement runs of the
  final state under `phonons/`, with that state's NELECT and no Born step;
  `--displace-within R` displaces only the atoms near the defect, and the
  parse then needs `--bulk-phonons`.

An internal transition by ΔSCF, in stages (each reads the one before;
`--dry-run` makes every check and writes nothing):

```bash
spec pl setup --transition dscf --stage ground  --from-json thermo.json --defect-entry NAME --output-dir pl
spec pl setup --transition dscf --stage excited --output-dir pl --excitation down 126 127
spec pl setup --transition dscf --stage statics --output-dir pl
spec pl setup --transition dscf --stage check   --output-dir pl     # optional
spec pl parse --dir pl --defect-frac-coords 0.5 0.5 0.5 --radius 3.0
```

The sampled path (`--ground-structure`, `--excited-structure`) is still
the default of `spec pl setup` and parses as before. `spec pl parse
--cc-dir DIR` puts its fit beside the four-point model.

`spec pl parse` writes `pl_spectrum.json` (and one file per temperature
when several are given), `pl_huang_rhys.json` (multid) and
`pl_summary.json`: the four-point table, each atom's displacement and
force with its distance from the defect, the state checks, and the
multi-phonon diagnostics. The multi-phonon model needs a width for the
zero-phonon line and has no default: `--zpl-width`, or
`--inhomogeneous-width`. A band of which less than half lies at positive
photon energy is refused: the relaxation energy then exceeds the
transition energy and there is no such band.

`spec report --defect pl=DIR` gives PL a section of its own (no bulk to
compare with): the four-point table, the state checks, the 1D band and the
diagram, and the multi-phonon numbers when `spec pl parse --model multid`
has been run in that directory.

### What is not validated

- `spec pl` has been run end to end on written outputs only: doped's real
  CdTe thermodynamics for the entries and the level, a spring model for
  the statics' energies and forces and for the phonons.
- The embedding has been run on spring models and on bulk CdTe only, not
  on a real defect.
- The lineshape has been run on synthetic phonons only. Its first real
  case is CdTe v_Cd(0), whose full Hessian exists (P3b).

- No constrained-occupation run of VASP 6.6.0 has been made. The OUTCAR
  reader is tested on this repository's real OUTCARs; the ΔSCF checks on
  files written by the tests in the same format.
- The manifest names `vasp_std`: whether `vasp_gam` honours FERWE/FERDO
  is not known.
- `reorder_wavecar` has never seen a WAVECAR written by VASP.
- The 0.8 and 2 meV thresholds are estimates, to be set from the NV⁻
  pilot.
- Not modelled at all: excitonic effects beyond ΔSCF, Herzberg-Teller
  terms, Duschinsky rotation, Jahn-Teller dynamics.

## Figure colours: by defect kind

Every figure with one line per defect or defect state colours it by the
defect's kind (`_spectra_style.KIND_COLORS`, `kind_color(kind, index)`):

| kind | colours (in order) |
|---|---|
| intrinsic | blues, from Okabe & Ito's `#0072B2`: `#0072B2 #08306B #4A5FD9 #1F8FBF #2A4D80 #6A7FB8` |
| extrinsic | oranges, from Okabe & Ito's vermilion `#D55E00`: `#D55E00 #8C3800 #D97700 #B5651D #C4320A #7A4A1F` |
| unknown | greys: `#555555 #1F1F1F #919191 #393939 #727272 #000000` |
| bulk | dashed, in the figure's existing bulk colour (charcoal in comparisons, muted grey in sample figures) |

The n-th defect of a kind takes the n-th colour of that kind; a seventh
repeats the first. Each colour is at least 3:1 against white (WCAG 2.1,
non-text contrast) and any two of one kind are at least 10 apart in CIE
L\*a\*b\*; `tests/test_kind_colours.py` checks both.

Where the kind comes from: in sample figures, from the sample's own
record (`checks["defects"][name]["kind"]`, set from the defects file);
elsewhere, and for a sample defect with no recorded kind, from the label
with `defects_file.defect_kind` and the `host_elements=` the caller gives.
A vacancy is intrinsic in any host; `A_B` and `A_i` need the host, and
without it they are unknown and grey, never guessed. Passing `colormap=`
explicitly turns this off for that figure.

Functions coloured this way: `plot_comparison`, `plot_xas_comparison`,
`plot_photoemission_comparison`, `plot_exafs_k`, `plot_exafs_r`,
`plot_differential_absorption`, `plot_subgap_absorption` (its one defect)
and the contributions panel of `plot_sample_spectrum`, whose legend lists
intrinsic, then extrinsic, then unknown; the sample curve there is
charcoal, so no kind colour stands for the total. Figures whose colour
means something else keep their own: `plot_sample_series` (the scan
parameter), `plot_xas_vs_distance` (distance), `plot_tas` (channels),
`plot_tas_kinetics` (probe energies), `plot_pl_lineshapes`
(temperatures), `plot_relaxation_vs_distance` (species),
`plot_huang_rhys_spectral_function` (localisation), and the single-curve
plots (`plot_pl_spectrum`, `plot_mode_character`, `plot_sample_scan`,
`plot_xrd`, `plot_configuration_coordinate_diagram`,
`plot_photoemission_regimes`, the shift-vs-distance panels).

