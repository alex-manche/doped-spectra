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
| NMR | LCHIMAG shieldings, LEFG quadrupolar | `nmr.py` | setup (`generate_nmr_calculation`, writing `nmr_manifest.yaml`) + parse (`parse_nmr_calculation` -> `NMRResult`) wired for both routes; referencing (`nmr_shifts`, internal/self or absolute) and the distance-to-defect analysis (`shifts_vs_distance` + `plotting.plot_shifts_vs_distance`) done; needs pinning against real VASP 6.6.x LCHIMAG/LEFG `OUTCAR`s (same status as IR/Raman's `vasprun.xml`) |
| XAS | Supercell core-hole (ICORELEVEL=2) | `xas.py` | setup (`generate_xas_calculation`, writing split-absorber `POSCAR`/`POTCAR` + `xas_manifest.yaml`, with distance-to-defect truncation) + parse (`parse_xas_calculation` -> per-site + multiplicity-weighted total `Spectrum`) + mandatory energy alignment (`align_spectra`; `plotting.plot_xas_comparison`/`plot_xas_vs_distance` warn rather than silently plot unaligned spectra) wired; **written and tested against VASP 6.6.0** specifically (see `xas.py`'s module docstring for what was and wasn't independently confirmed against the wiki, and pin against a real 6.6.0 `OUTCAR` before trusting it — let alone 6.6.1) |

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

XAS's `ICORELEVEL=2` tags (`CLNT`/`CLN`/`CLL`/`CLZ`, `CH_LSPEC`/`CH_SIGMA`/
`CH_NEDOS`/`CH_AMPLIFICATION`) were checked against the VASP wiki and are
believed correct for **6.6.0**, which `xas.py` was written and tested
against; they were *not* separately re-checked against a 6.6.1 changelog,
so treat 6.6.1 (or later) as unverified until someone runs it and checks
back against `xas.py`'s module docstring ("What's confirmed vs not").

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
4. **XAS** — Te and Cd K edges on CdTe bulk + v_Cd; the site loop,
   distance-to-defect truncation and energy alignment scheme are wired
   (`xas.py`) and need running against a real VASP 6.6.0 build next.
5. **NMR** — ¹¹³Cd/¹²⁵Te shielding shifts vs distance-to-defect for the host
   lattice; ³⁵Cl EFG (Cq, eta) for the CdTe:Cl A-center (V_Cd-Cl_Te) once
   that defect exists in this project.
6. Charged defects (jellium caveats), configurational averaging, and a
   `doped` `DefectEntry`-native API once the file-level API is stable.

## Dev quickstart

```bash
pip install -e ".[phonons,tests]"
pytest
```
