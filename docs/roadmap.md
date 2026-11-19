# Roadmap

Moved here from the README so the README itself stays a one-page overview.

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
   **Phonon-resolved PL by Lumabi's method (Bouquiaux et al. 2026), on
   VASP**: the library is written: the four-point 1D model, the ΔSCF
   stages, the multi-phonon lineshape and the force-constant embedding
   into a larger cell (`photoluminescence.four_point_model`, `dscf.py`,
   `lineshape.py`, `embedding.py`; checked against AbiPy's `DeltaSCF`,
   `Lineshape` and `Embedded_phonons`), and so is its integration: `spec
   pl` for ΔSCF and charge-state transitions, the doped route, the guards
   across calculations, the report section, and a tutorial notebook on an
   exact model. Next: the
   pilots: ΔSCF on NV⁻ with VASP 6.6.0 (everything `dscf` depends on it),
   CdTe v_Cd by the charge-state route, NV⁻ against the literature. See
   [`techniques.md`](techniques.md), "PL from four points".
10. Charged defects (jellium caveats), configurational averaging, and a
    `doped` `DefectEntry`-native API once the file-level API is stable.
    IR is partly there: `ir.gamma_point_ir_spectrum`'s `born_from=` takes
    the modes from the charged cell and the Born charges from a neutral
    reference, and `born_charge_sum` flags a charged-cell LEPSILON on
    every parse. Two deliberate non-goals of that work, kept here:
    - **Per-atom Z\* sources** — bulk Z\* for host atoms, neutral-defect
      Z\* for the defect's neighbours. Better physics, but it needs a
      site-to-site map between two differently sized cells, i.e. exactly
      the atom-index guessing `born_from` refuses to do.
    - **The Raman analogue** — modes from the charged cell, deps/dQ from a
      neutral cell displaced along those same eigenvectors. Not a parse
      flag: Raman intensities come from `collect_dielectric_tensors`
      /`_read_epsilon` (deps/dQ), never from Born charges, so which cell
      gets displaced is decided when `generate_raman_calculation` writes
      the directories.
    Potential alignment is wired for spectroscopy (`charge.py`,
    `--alignment*` on `xps`/`xas parse`) and both routes now run against
    real output, on all three routes: the `q = 0` far-field average on the
    v_Cd(0)/bulk OUTCAR pair, the `q ≠ 0` FNV read on an archived
    `DefectsParser` entry, and the `q ≠ 0` eFNV read on a pair recomputed
    with `LVHAR=.TRUE.` (`tests/data/CdTe_vCd-2_charged_pair/`) so both
    schemes could run on the same potentials. The two schemes agree in
    sign, which settles the negation convention by measurement rather
    than by reading doped's source. One arm of that comparison is a
    recorded constant rather than a replay, because FNV needs the two
    48 MB LOCPOTs; `tests/data/README.md` records how to reproduce it.
    What is left is a *physical* limit rather than a coverage gap: in a
    64-atom cell the alignment is known to about 10 meV (see
    `docs/pitfalls.md`), so `charge.py`'s upper plausibility bounds stay
    judgement calls — nothing here measures how large `C` can legitimately
    get, only how well it is known once computed.

11. **Automated bulk-vs-defect analysis** (`report.analyse_defect` +
    `windows.interesting_windows`/`default_broadening_fwhm`) — run on
    whatever technique directories are actually available with no manual
    `fwhm`/`xlim` tuning; validated against the same v_Cd(0)/CdTe results
    (Te 3d XPS shoulders, NMR dimer shifts, 153.6 cm⁻¹ Raman mode) used
    throughout this project. Next: pin the outlier-detection threshold/IQR
    multiplier defaults against a wider set of real (not just synthetic)
    bulk/defect pairs once more of items 1-9 above have real fixtures.
12. **CLI + tutorial + notebooks** (done) — a single `spec` executable
    (`docs/tutorial.md`) and `examples/*.ipynb`. Next: extend `spec report`
    and the notebooks as more real fixtures land from items 1-9.
13. **Transient absorption (TAS)**: bulk done (`tas.py`, `spec tas`). It uses
    PyTASER's method, reimplemented and pinned against PyTASER's own CdTe
    fixtures; see `docs/techniques.md`. The follow-ups below are decided,
    not open questions, and are done in this order.
    - **DAS first**: a per-defect absorption cross-section. *Done*:
      `optical.absorption_cross_section`, `defect_absorption` and
      `differential_absorption`, with `spec optical das` and
      `plotting.plot_differential_absorption` (`optical.py` part 4b).
      - For a defect in charge state q, sigma_q(E) is the dilute-limit
        slope d alpha / d N at N -> 0:
        `V (4 pi E / hc) Im[(eps_q - eps_bulk) / (2 sqrt(eps_bulk))]`, in
        cm^2.
      - It comes from each charge state's own ground-state LOPTICS run and
        the bulk supercell, through the existing `optical.py` route. There
        is no WAVEDER, and no alignment, because LOPTICS energies are
        differences within one run.
      - It is not the chord `V (alpha_q - alpha_bulk)` first written here.
        That chord runs to the supercell's own concentration, so it still
        depends on the cell. Its distance from the slope is kept as a
        convergence diagnostic, and warned about above 20%.
      - The bulk is resampled onto the defect's energy grid with a cubic
        spline. Linear interpolation near a sharp host peak made errors of
        55% of the signal.
      - A differential absorption spectrum at a real concentration N_d is
        `N_d * sigma_q`, which warns above the supercell's own
        concentration.
      - Still to pin: real defect LOPTICS output. Like `optical.py` itself,
        it is tested on synthetic OUTCARs only.
    - **Then defect TAS, as a superposition in the dilute limit**:
      `Delta alpha(E) = Delta alpha_host(E; n_free, p_free) + sum_q Delta N_q sigma_q(E)`.
      *Done, with the populations as an input*:
      `tas.defect_transient_absorption` and `spec tas defect` (`tas.py`
      part 6).
      - The host part is the bulk TAS: a primitive cell on a dense mesh, at
        the *free* carrier densities. For that, `band_occupations` now
        takes the electron and hole densities separately, and either may
        be zero.
      - The defect part is the change in charge-state populations under the
        pump, Delta N_q, times each state's cross-section.
      - Charge balance links the two. A defect k states above its dark
        charge has captured k holes, and k below, k electrons. Those
        carriers leave the bands before the host part is evaluated, so
        `n_free - p_free` equals the charge the defects took on.
      - Refused rather than half-handled:
        - a scissor, which has no single right form for transitions into
          and out of a defect level;
        - populations that capture more carriers than the pump made;
        - a populated charge state with no cross-section.
      - **The populations from capture coefficients.** *Done, capture
        only*: `srh.steady_state_trapping`, and `spec tas defect
        --electron-capture/--hole-capture`. The coefficients come from
        `nonrad`/`CarrierCapture.jl`; nothing here computes them.
        - The steady state is solved together with charge balance. The
          populations depend on n and p only through n/p, so this is one
          strictly monotone equation in ln(n/p), with a unique root.
        - It records the recombination rate R through the defect, and P/R:
          how fast the pairs themselves decay, which bounds the delays the
          snapshot applies to.
        - It checks itself against the thermal emission densities, n_1 and
          p_1, computed on the host's own states, and warns where emission
          would compete with capture.
      - **Thermal emission, with a dark Fermi level.** *Done*:
        `dark_fermi_level` on `tas.band_occupations`,
        `transient_absorption` and `defect_transient_absorption`;
        `tas.dark_carrier_densities`, `srh.equilibrium_populations` and
        `srh.detailed_balance_densities`; and `--dark-fermi-level` on
        `spec tas parse` and `spec tas defect`.
        - The dark Fermi level is an input, on the host's energy scale
          (doped's equilibrium Fermi level, say, placed on it). The dark
          host then holds background carriers n_0 and p_0 on its own
          states, and the dark defect is spread over its charge states in
          equilibrium, with degeneracy factors of 1.
        - The emission rates come from detailed balance with that dark
          state: n_1 = n_0 N_q/N_(q-1) and p_1 = p_0 N_(q-1)/N_q. So with
          the pump off the dark state is the steady state, and nothing
          recombines, by construction.
          - In a non-degenerate host that is the textbook n_1, which the
            tests check on the host's own states.
          - The first candidate, the Fermi-Dirac density with the Fermi
            level at the level, is not: 20 meV under the CBM it falls 30%
            short of the Boltzmann sum.
          - It also left the dark state off its own steady state near a
            band edge: a signal with no pump, and no steady state at all
            for a P=0 p-type case.
        - Captured carriers are counted along the chain: across each link,
          the net population that moved down captured that many
          electrons, and the net that moved up that many holes. The free
          densities are n_0 + P and p_0 + P less those, so a defect may
          take background carriers as well as the pump's, and the host
          term's excess can be negative.
        - With emission, the populations depend on n and p separately, so
          the solve is two nested brentq calls in (ln n, ln p) rather than
          one in ln(n/p).
        - A degenerate dark host (either density more than 10% below its
          Boltzmann value) is warned about: one capture coefficient per
          carrier does not describe it.
      - **The dark state from doped.** *Done*:
        `from_doped.dark_defect_state` and `spec tas defect
        --doped-thermodynamics --defect`.
        - The Fermi level is given, or doped solves for it: the
          equilibrium one, or the quenched one with concentrations frozen
          in at `--annealing-temperature`.
        - The charge-state fractions carry the degeneracy factors, which
          `srh.equilibrium_populations` takes as 1. At v_Cd's quenched
          Fermi level they put 3% of it in -2 rather than 16%. They are
          computed from the formation energies in log space. doped's own
          concentrations are floored per site, and its tables round to
          1 meV.
        - The levels are the single-electron ones, metastable included,
          since a capture moves one electron: v_Cd's (0/-1) and (-1/-2),
          not its stable (0/-2).
        - Only the Fermi level crosses to the TAS host. With the emission
          rates from detailed balance, the levels never need placing on
          its energy scale. The Fermi level crosses as "eV above the VBM",
          which needs host and doped on one functional, as defect TAS does
          anyway, so a host gap more than 0.05 eV from doped's is refused.
      - **Carrier kinetics across delays.** *Done*: `kinetics.py`
        (`pump_probe_kinetics`), `tas.transient_absorption_kinetics` and
        `TASMap`, `plotting.plot_tas_map` and `plot_tas_kinetics`, and
        `spec tas kinetics`.
        - Rate equations from t = 0, with P_0 pairs and the defect in its
          dark state: capture and emission on each link of the chain, and
          radiative B(np - n_0 p_0) and Auger (C_n n + C_p p)(np - n_0 p_0)
          in the bands. All vanish in the dark state, where it returns.
        - Integrated with BDF in ln n, ln p and the fractions, which keeps
          the densities positive across many orders of magnitude. Charge
          and the fractions' sum are recorded as residuals, not imposed.
        - Each delay hands defect TAS a snapshot that counts the pairs as
          srh.py does, so the free densities come out as the integrated
          ones.
        - Checked against the closed forms (second-order radiative,
          third-order Auger, exponential low-injection SRH), against the
          dark state at long delays, and against srh.py's snapshot where
          trapping is fast.
        - Not modelled: hot-carrier cooling (the TAS assumes thermalised
          carriers), transport and surface recombination, several defect
          species sharing the carriers, and density-dependent
          coefficients.
      - **Several defect species, sharing the carriers.** *Done*:
        `srh.DefectSpecies` and `shared_steady_state_trapping`,
        `tas.defects_transient_absorption`, `kinetics.pump_probe_kinetics(
        species=...)`, and `--defects FILE` on `spec tas defect` and `spec
        tas kinetics`, with a `doped:` block that takes every species' dark
        state from one `DefectThermodynamics`.
        - The single-defect functions are now this with one species, so
          one code path serves both, and the single-defect tests guard it.
        - The shared solve keeps its shape. Capture only, every species
          still depends on n/p alone: one monotone equation. With
          emission, the nested (ln n, ln p) solve.
        - Checked against invariants rather than one case:
          - a defect split into two identical halves is the same defect,
            in the steady state, the TAS and the kinetics;
          - a negligible species changes nothing;
          - each species sits on its own chain at the shared densities,
            and charge balances over them all;
          - with emission and no pump, every species is dark.
        - Fixed on the way, in the kinetics: d ln n/dt is written without
          dividing by n, which underflowed to zero once every pair had
          recombined with no background. P(t) is counted from whichever
          carrier gives more, so a snapshot's free densities never come
          back below zero from the integrator's charge error.
      - **Next:**
        - Real defect LOPTICS data to pin sigma_q against.

      **Rejected: rescaling a supercell TAS to a real defect concentration.**
      One defect in a 64-atom CdTe cell is ~4-5e20 cm^-3, above typical TAS
      carrier densities (1e17-1e19). Inside the supercell the quasi-Fermi
      model has therefore already put every carrier on the defect level,
      before any rescaling, and rescaling the spectrum afterwards cannot fix
      the occupations it was computed from. The superposition keeps the
      carrier statistics in the one place they are right (the bulk, at real
      densities, on a converged mesh), and makes the defect contribution
      linear in N_d, which is what "dilute" means. The trapped carrier sits
      in its own relaxed charge state, so there is also no need to classify
      supercell states by hand.
    - **Pin a VASP 6.6.0 WAVEDER when a cluster run is next made.** No VASP
      runs on the development machine, and the fixtures are VASP 6.3.0. Until
      then, the per-parse self-check against VASP's own eps2 is the guard: a
      format change fails the parse instead of rescaling a spectrum. The
      pinning run is primitive CdTe with the defaults, which also covers the
      one setting the fixtures do not, LVEL with symmetry on:
      `spec tas setup --structure POSCAR --kpoints "4 4 4" --nbands 24 --potcar POTCAR --output-dir tas_661`,
      then `spec tas parse --dir tas_661 --carrier-density 1e19 --verbose`.
      The self-check it prints must stay below 1e-3. Then add
      `vasprun.xml.gz` and the `WAVEDER` under `tests/data/`, and retire the
      TODO in `tas.py`.
    - Smaller: PyTASER's JDOS-only route, for runs with no WAVEDER;
      polarisation-resolved components, which need `ISYM=0`; and `spec
      report` support, once defect TAS exists. windows.py and report.py
      already treat negative peaks as features.
14. **Cheaper IR and Raman for large defect cells.** For one NFPP defect
    state (208 atoms, P1), full finite-displacement IR is 1,248 statics
    plus a Born-charge run, ≈ 13,000–42,000 core-h at the 10.7–33.4
    core-h a displacement measured on the dopant cells, and Raman on 10
    hand-picked modes is 20 dielectric runs, whose cost is not measured:
    none has finished on a 208-atom cell (`docs/techniques.md`, "Measured
    on NFPP"; the cost plan had 29,000–44,000 and 900–5,600 core-h).
    - **A hybrid Hessian.** *Done*: `hessian.py`, `fill=` on
      `ir.gamma_modes` and `gamma_point_ir_spectrum`, and `--fill bulk
      --bulk-fc DIR [--cutoff R]` on `spec ir parse` and `spec raman
      setup`. The `--displace-within` runs give whole rows of the force
      constants, since each holds the forces on every atom. The block
      between the atoms outside R comes from bulk force constants mapped
      onto the defect cell (Razinkovas et al., PRB 104, 045303 (2021),
      Sec. V) or from an interatomic potential at the DFT geometry
      (Sharma et al., arXiv:2505.01403, Eq. 6), and the acoustic sum rule
      is restored exactly, with the Hessian kept symmetric. The clamped
      partial Hessian stays the default, and its numbers have not moved.
      At 4 Å around an Fe in NFPP this is 150–162 statics instead of
      1,248 (`docs/techniques.md`, "What it costs").
      - Checked on known answers: bulk CdTe embedded into itself, for any
        R; spring networks with a stiffened bond or a vacancy, from the
        same cell and from a smaller one.
      - Checked on the real v_Cd(0) (2026-10-18): with the bulk filler the
        dimer stretch is within 0.05 cm⁻¹ of the full 378-static result
        from R = 5.1 Å; the IR spectrum is not converged by 6 Å.
    - **Raman for every mode from the same displacement runs.** *Done*:
      `atomic_raman.py`, `spec ir setup --with-epsilon`, `spec raman parse
      --ir-dir [--bulk-tensors] [--modes-from] [--projection]`. LEPSILON or
      LCALCEPS at each displacement gives d(eps)/du of every displaced
      atom, and the Raman tensor of any mode follows in raman.py's
      convention. Bulk atomic tensors, fitted with the site symmetry and
      carried by the space group, cover the atoms outside R. The sum rule
      is checked on every parse, and the noise is bounded from the runs'
      own +/- pairs. Projection onto bulk Gamma modes (Hashemi et al.,
      arXiv:1902.02143) is the fallback with no defect DFT; it lists the
      modes it cannot describe.
      - Checked on a bond-polarisability model: the T2 tensor of bulk CdTe
        against per-mode d(eps)/dQ to 2e-5; a v_Cd dimer model to 2e-5.
      - It is not cheaper than per-mode Raman for a few modes: six
        dielectric runs per displaced atom against two per mode
        (`docs/techniques.md`).
      - Checked on real output (2026-10-18): LEPSILON's noise is far
        below the signal at 0.01 Å; LCALCEPS's is not. On v_Cd(0) at
        R = 6 Å the route passes on the strong lines (the dimer over the
        strongest host line 4% from per-mode); 5.1 and 5.5 Å fail. The
        weak lines are off by factors and the sum rule by 47%.
      - Why the sum rule fails (`sum_rule.py`): the vacancy changes the
        Raman tensor of every atom of the 63-atom cell by 1.7–2.7 times
        the bulk's even at 5.7 Å, so the bulk tensors outside R are wrong
        at any R inside it. The bulk tensors themselves are right.
      - The two furthest atoms (8.6 and 11.3 Å) are still 44–48% off the
        bulk tensor: the change decays but not to bulk within a 63-atom
        cell, and it sits in components cubic symmetry forbids.
      - **Still to do**: whether a larger cell reaches bulk-like atoms.
        Until then, use per-mode Raman for weak lines in small cells.
    - **A potential for the far field.** *Done*: `backends/mlip.py`, the
      `mlip` engine (forces only, for IR and Raman), `--fill mlip --model`
      on `spec ir parse`, `spec raman setup` and `spec raman parse`, `spec
      ir mlip-data` and `spec ir mlip-validate`, and `spec ir setup
      --rattled N`. Any ASE calculator, in float64, refused if its forces
      are not its energy's gradient. Training data from relaxations,
      displacement and rattled statics, refusing mixed physics, mixed
      charge states and ISPIN = 1 energies of VASP 6.6.0. A validation
      gate against DFT the model has not seen; only a passing model gives
      a spectrum marked validated.
      - Checked on exact harmonic potentials, and on edited copies of a
        real 6.6.0 run for the training data.
      - Run with MACE-MPA-0 on the real CdTe force constants: the bulk
        modes 2.1 cm⁻¹ from DFT on average, 1.5 with DFT within 5 Å; the
        guard passes it 200 times inside its tolerance; relaxed on its
        own, it opens v_Cd(0)'s dimer from 2.83 to 4.10 Å
        (`docs/techniques.md`).
      - Fine-tuned on v_Cd(0) (2026-10-18): the gate passes and the dimer
        stretch is right, but the dimer's weight is 0.12 low at 3 Å, so
        the check **fails**. The bulk filler is closer where it applies.
      - **Still to do**: training data beyond the defect's rattles;
        MatterSim (Python ≥ 3.12).
    - **ML dielectric response** (MACE-Field, arXiv:2508.17870): a spike,
      `docs/notes/ml_dielectric_spike.md`.
15. **Spectra at real defect concentrations.** *Done*: `sample.py`,
    `defects_file.py` (the `--defects` loader `spec tas` now shares),
    `spec sample` and `spec report --defects`. S_sample = S_bulk +
    Σ N_X f_X,q ΔS_X,q, with concentrations and charge-state fractions from
    doped (equilibrium or quenched, at a chemical-potential limit, at a
    given or solved Fermi level) or from the file. Per-defect excesses for
    UV-Vis (routed), IR in absolute units, Raman (relative), photoemission,
    NMR and XPS site-resolved, and XAS. Checks: N V_cell > 1 refused,
    overlapping perturbed regions warned, configurations within 3 kT named,
    two supercell sizes compared. A visibility table only against detection
    limits the user gives, and scans over the conditions.
    - Checked on known answers: the IR formula against the Lorentz
      oscillator model and `ionic_dielectric_tensor`; the sum's linearity,
      halves and negligible species; doped's own concentrations.
    - **Not done**: EXAFS; TAS's visibility table and scans (TAS at real
      concentrations is `spec tas defect --defects`); Raman absolute
      cross-sections; the local-field factor; any real defect data.
16. **X-ray and neutron diffraction.** *Done*: `xrd.py`, `spec xrd pattern
    | sample | plot`, `Spectrum(kind="xrd")`. Complex structure factors in
    pymatgen's conventions (its patterns reproduced to 10⁻¹¹); the pattern
    of a defect supercell refused unless asked for; the average crystal at
    real concentrations, to first order in N: the lattice parameter from
    the elastic dipole (Clouet et al.) and the excess amplitudes at the
    bulk's reflections, with peak shifts against a resolution the user
    gives.
    - **Done 2026-10-17**: the sign of VASP's printed stress, measured
      (VASP prints pressure); CdTe's elastic constants and v_Cd(0)'s
      dipole at Γ (`studies/2026-10-15_xrd_stress_sign/`).
    - **Still to do**: v_Cd(0) at 2×2×2.
    - **Then**: Bruneval, Varvenne, Crocombette & Clouet's correction for
      the pressure of charged cells (PRB 91, 024107 (2015)), since doped's
      fractions often make a charged state the majority; diffuse (Huang)
      scattering; anomalous dispersion near absorption edges.

