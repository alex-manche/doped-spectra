# doped-spectra — SMTG group talk (20 min)

Audience: SMTG. They know `doped`, VASP and defect chemistry; they do not
know this package. Assume no introduction to defect formation energies or
to what a supercell is — spend the time on what is new.

Figures are named as `make_figures.py` writes them; see
[`figure_manifest.md`](figure_manifest.md) for sources and for the
**unresolved NMR discrepancy** flagged under figure 4, which needs
settling before slide 3g.

Timing: 2 + 3 + 8 + 3 + 2 + 2 = **20 min**, leaving questions to run over
into the discussion slide 6 invites. Sections **3b** and **3c** (method
and metals, 4 min together) are marked optional and are the first thing
to cut — they answer "how" and "when not", both of which the room can
ask for.

---

## 1. The problem (2 min, 2 slides)

### 1.1 — What we compute vs what gets measured

**Message.** `doped` tells you a defect's formation energy and its charge
transition levels; a collaborator down the corridor hands you a spectrum.
Nothing connects the two.

**Show.** No figure. Two columns of text: left, a formation-energy diagram
and a `(0/−)` level (audience knows these cold); right, a list — IR,
Raman, XPS, NMR, XAS, UV-Vis, photoemission, PL. An arrow between them
with a question mark on it.

**Notes.** Keep this to 45 seconds. The room already believes the problem
exists; do not argue it. The one thing to land: a transition level is a
*thermodynamic* quantity and a spectrum is a *spectroscopic* one, and the
bridge between them is a different VASP calculation for every technique.

### 1.2 — Why it stays unbuilt

**Message.** The bridge is built by hand, technique by technique, and
thrown away after each paper.

**Show.** A list of what "by hand" means for one technique — set
`LEPSILON`, remember `NCORE=1` or the answer is silently wrong, run 180
displacements, parse, convert THz to cm⁻¹, work out which mode is the
defect's.

**Notes.** The `NCORE=1` line is the hook: say that VASP prints *"The PEAD
routines do not work for NCORE /= 1"* and that this is a silent
wrong-answer risk, not an inconvenience. Everyone in the room has lost a
week to something in this class. That is the motivation, not "automation
is nice".

---

## 2. What the package does (3 min, 2 slides)

### 2.1 — One pattern, nine techniques

**Message.** Every technique is the same four steps, so learning one
teaches you the rest.

**Show.** The pattern as a single line —
`relaxed structure → setup (inputs + manifest) → VASP → Spectrum → figure`
— above a 9-row table of techniques (IR, Raman, NMR, XAS/EXAFS, XPS,
UV-Vis/EELS, photoemission, PL, and the automated bulk-vs-defect layer)
with the VASP route for each.

**Notes.** The CLI mirrors it exactly: `spec <technique> setup` and
`spec <technique> parse`. Mention the `manifest.yaml` written at setup and
read back at parse: it carries provenance, including which VASP binary to
run — a real trap, since `LZORA` forces `vasp_std` even on a Γ-only mesh.
Do not tour all nine; name them and move.

### 2.2 — What is shared rather than repeated

**Message.** The interesting engineering is in what two techniques have in
common, not in either one.

**Show.** Three arrows: *mode character* shared by IR and Raman;
*referencing by distance-to-defect* shared by XPS and NMR; *two backends*
(VASP supercell core-hole, FEFF real-space cluster) behind one XAS
contract.

**Notes.** The FEFF point is worth ten seconds: same site enumeration,
same distance truncation, same manifest, same `Spectrum` out — so
switching backend is a flag, not a rewrite. This is also the slide that
earns slide 5's credibility, so do not rush it.

---

## 3. v_Cd(0) in CdTe (8 min, 8 slides) — **the core**

### 3.0 — The defect, in one picture

**Message.** Remove a Cd and two Te atoms pair up at 2.83 Å. Everything
that follows is one consequence of that bond.

**Show.** The relaxed structure, dimer highlighted, 2.83 Å labelled.

**Notes.** State the thesis for the next seven slides: *seven independent
observables, one piece of chemistry*. Ask them to keep score of how many
they would have predicted.

### 3.1 — IR: the baseline (figure `01`)

**Message.** In perfect CdTe, 3 of 189 Γ-point modes are IR-active. The
selection rule is total.

**Show.** `01_ir_bulk_selection_rule.png`.

**Notes.** 139.3 cm⁻¹, intensity 2.92 each, 8.76 total, 186 modes exactly
zero — zinc-blende's T2 rule. This is also the package's validation
anchor: real VASP 6.6.0 output, pinned in the test suite. Say so; it buys
trust cheaply.

### 3.2 — IR: redistribution, not new peaks (figure `05`, BlueBEAR)

**Message.** The defect does not create oscillator strength. It
redistributes it.

**Show.** `05_ir_redistribution.png`.

**Notes.** 8.76 over 3 modes becomes 8.08 over ~180. The conserved total
is the point: broken symmetry unlocks modes, it does not add dipole. And
the practical consequence — a broad low hump instead of a sharp line is
exactly the hardest thing to see experimentally, which sets up the next
slide.

### 3.3 — Mode character: frequency is not enough (figure `06`, BlueBEAR)

**Message.** You cannot find the defect's mode by looking at frequencies.

**Show.** `06_mode_character.png`.

**Notes.** Mode 173 at 153.58 cm⁻¹: weight 0.891 on the two dimer atoms,
stretch character 1.0, participation ratio 0.04. The participation ratio
is the number to dwell on — 0.04 means the motion lives on ~4% of the
cell. Sorting by frequency, or by localisation alone, picks the wrong
modes; it takes weight × character together.

### 3.4 — Raman: the mode IR could barely see (figures `02`, `03`) ★

**Message.** ★ **This is the slide to get right.** A homonuclear covalent
bond modulates the *polarisability* and barely moves the *dipole*. So it
is loud in Raman and quiet in IR — and that is a **prediction from the
physics, not an observation after the fact**.

**Show.** `02_ir_raman_contrast.png`, then `03_raman_dimer_modes.png`
(linear axis, with an inset rescaling the other eight modes — the log
version made the 9.6× ratio look like a small step, which is the one
thing this slide exists to show).

**Notes.** Say the prediction *before* showing the Raman panel. Ask the
room what a Te–Te bond should do to each observable, let someone answer,
*then* reveal: 153.58 cm⁻¹ carries 2334 — 81% of the total intensity and
9.6× the runner-up at 111.1 cm⁻¹ (242.8). Land the consequence: IR and
Raman are usually treated as interchangeable vibrational probes, and here
they disagree completely on the same cell. If you only ran IR you would
conclude there is nothing to see.

### 3.5 — XPS: opposite signs on a homonuclear pair (figure `07`, BlueBEAR)

**Message.** The two dimer atoms are chemically inequivalent despite being
the same element in the same bond.

**Show.** `07_xps_shifts_vs_distance.png`.

**Notes.** +0.53 eV (site 37) and −0.47 eV (site 44): charge transferred
*within* the pair. Then the control: the shifts converge to zero beyond
7 Å, mean +0.0056 eV. That convergence is what says the 64-atom supercell
is large enough *for XPS* — and it sets up slide 6, because the same test
fails for NMR.

### 3.6 — The σ\* state above E_F (figure `08`, BlueBEAR)

**Message.** The bond has an antibonding partner, it sits ~1 eV above
E_F, and it lives almost entirely on the dimer.

**Show.** `08_pdos_dimer_gap_state.png`.

**Notes.** ~50× more weight on the dimer than on the two unpaired Te
atoms, integrated over −1.5 to −0.5 eV binding energy.

> **Say this before anyone asks, in these words:** this is **not** a
> photoemission spectrum. The state is **empty**, so no XPS or UPS
> measurement can show it — photoemission removes electrons that are
> there. It is a prediction of the electronic structure, and the
> experiments that would test it are **inverse photoemission or XAS**.
> Calling an unoccupied state a photoemission spectrum is a real error,
> not a quibble, and the room contains people who will notice.

This is also why the package truncates to the occupied side by default —
and why this particular figure had to override that default
(`occupied_only=False`). Worth ten seconds: the default is right for the
technique and wrong for this figure, and the package made me say so
explicitly rather than letting me plot an empty state as a spectrum. Same
point as slide 5, arriving early.

### 3.7 — NMR: the largest number in the project (figure `04`)

**Message.** The dimer Te atoms are shifted ~39,800 ppm from bulk Te.
Nothing else in this work is a four-figure-percentage effect.

**Show.** `04_nmr_vCd0_te_shieldings.png`.

**Notes.** Bulk Te sits at −35,385 ppm; the two dimer atoms at
+4,458/+4,440 ppm. **Check `figure_manifest.md` before this slide** — the
numbers in the brief (+4349/+4331, −38294) do not match the committed
OUTCAR and one of the two sources is out of date. Do not present both.
Honest framing if it is unresolved: give the effect size and say the
supercell is not converged for NMR (slide 6), which is true either way.

### 3.8 — XANES/EXAFS: coordination, directly (figure `09`, BlueBEAR)

**Message.** The local-probe techniques see exactly one anomalous site,
and they see it as a coordination change.

**Show.** `06_exafs_r_dimer_vs_bulk.png`, and `05_xanes_site37_vs_bulk.png`
**only if the overlay exists**.

**Notes.** Lead with the EXAFS: the first shell at 2.55 Å (R
**uncorrected for phase shift** — say this, an EXAFS person will ask)
drops 3.50 → 2.61 in amplitude, consistent with 4-fold → 3-fold
coordination. The XANES adds that site 37 is the only absorber of seven
that departs from bulk.

**Cut the XANES slide if time is short, or if the site-37 overlay is not
ready.** Bulk XANES on its own has no comparison in it and is decorative;
the EXAFS carries the coordination argument by itself. Losing it costs
~40 seconds and nothing else.

Close the section: seven observables, one bond, no free parameters.

---

## 3b. How each spectrum is obtained (2 min, 2 slides) — optional

Sits between the case study and the portability section. **Cut both
slides first if running long**: the room already believes the numbers by
this point, and this is the "how", not the "what".

### 3b.1 — Technique, quantity, method

**Message.** Each technique is a different observable reached by a
different VASP route; there is no single "spectrum" calculation.

**Show.** A three-column table, no figure:

| Technique | Quantity | Method |
|---|---|---|
| IR | I ∝ \|Σ_a Z\*_a · u_a\|² | finite-difference phonons + DFPT Born charges (`LEPSILON`) |
| Raman | I ∝ \|∂ε/∂Q\|² | ε at geometries displaced along each mode, finite differences |
| NMR | σ_iso, EFG | linear response to a magnetic field (`LCHIMAG`); field gradient (`LEFG`) |
| XPS | ΔE_binding | core eigenvalues (`ICORELEVEL=1`) or an explicit core hole (`=2`) |
| Photoemission | I(E) | PDOS weighted by photoionisation cross-sections (Yeh & Lindau 1985) |
| XAS / EXAFS | μ(E), χ(k) | multiple scattering on a finite cluster (FEFF) — no supercell |
| PL | I(ħω) | 1D configuration coordinate, Huang–Rhys, Franck–Condon |

**Notes.** Do not read the table out. Point at two rows and move: **NMR**,
because linear response is why a metal is refused two slides later; and
**XAS**, because it is the one row that never enters VASP, which is what
the next slide is about. The cross-section citation is on the slide
because it is the one place this package's numbers depend on a tabulated
experimental dataset rather than on the calculation.

### 3b.2 — Two cost families, and one outsider

**Message.** What decides whether a technique is affordable on 200 atoms
is not the technique — it is whether it needs the **phonons**.

**Show.** `11_cost_families.png`.

**Notes.** IR, Raman and PL all go through the same displaced-supercell
machinery: order 6N VASP runs for N atoms before symmetry reduction, so
a 200-atom cell is a four-figure number of jobs. XPS, NMR and
photoemission are each a *single static run* on the cell you already
relaxed — same cost as one of those displacements. That is the whole
reason the CdTe case study leads with vibrational results (they were the
expensive ones) and why NFPP could be done at all.

XAS is drawn apart on purpose: on the FEFF route it never enters VASP,
so it scales with cluster radius rather than cell size and costs seconds
to minutes. If someone asks "why two backends", this is the answer.

---

## 3c. Where this does not work: metals (2 min, 1 slide) — optional

**Message.** "It does not work on metals" is **several different
statements**, and they are not the same kind of statement. One is VASP
refusing, several are physics, and two techniques are completely fine.

**Show.** `12_metals_grid.png`.

**Notes.** Take them in this order; the grid is built to be read that way.

1. **XPS and XAS/EXAFS work perfectly well.** Say this *first*, or the
   room generalises. Core-level binding energies and core-hole
   absorption are local properties of an atom and its neighbours; they
   need no band gap. FEFF's real-space multiple scattering was developed
   and validated on metals in the first place.
2. **NMR is refused outright, by VASP, not by us.** Its `LCHIMAG` page
   states it flatly: *"This method only works for non-metallic systems,
   i.e., that have a finite bandgap."* The physical reason is that the
   induced current is not well defined when states cross E_F. This
   package's `nmr_validity` guard reproduces the same refusal so it
   fires before the run rather than after.
3. **IR and Raman: a physical limit, not a refusal.** VASP will run
   `LEPSILON` on a metal and hand you numbers. The quantity is the
   problem: a Born effective charge is the polarisation induced by
   displacing a sublattice, and *"such a physical property is at first
   sight irrelevant for metals and doped semiconductors, where the
   macroscopic polarization is ill defined"* (Dreyer, Coh & Stengel,
   *Phys. Rev. Lett.* **128**, 095901 (2022)). Raman inherits it through
   ε.
4. **PL: the model's premise fails.** No gap means no discrete localised
   levels to recombine between, so the 1D configuration-coordinate
   picture has nothing to describe. The question does not arise.
5. **Photoemission: conceptually fine; *our* truncation is what becomes
   questionable.** The physics is sound on a metal — this is what UPS
   measures. What is ours is `occupied_only=True`, a hard cut at E_F,
   which on a gapped system is exact and on a metal is an approximation:
   at finite temperature the Fermi–Dirac distribution smears occupancy
   across E_F. Flag it as a known approximation, not a failure.

**The correction worth making out loud, if asked:** "Born charges are
not defined in a metal" is the version everyone repeats, including me
until I checked, and it is too strong. The *static, adiabatic* Born
charge that `LEPSILON` computes has no meaning there — but the same PRL
shows that going beyond the adiabatic approximation gives **nonadiabatic
Born effective charges that are well defined in the low-frequency
limit**, whose sublattice sum is proportional to the Drude weight
instead of vanishing. So the limit is on *this method*, not on the
concept. That distinction is the kind of thing an SMTG audience will
enjoy, and getting it wrong in front of them would be worse.

---

## 4. Portability: Na₄Fe₃(PO₄)₂(P₂O₇) (3 min, 2 slides)

### 4.1 — A deliberately unlike system

**Message.** Everything above could be an elaborate CdTe-specific script.
So: four species, 104 atoms, magnetic, PBE+U, semi-core POTCARs — and it
ran first time.

**Show.** Structure + a parameter table beside CdTe's (2 species, 64
atoms, non-magnetic, PBE).

**Notes.** Fe³⁺ high-spin, 4 μB/Fe. Nothing in the package is
CdTe-shaped; the only per-system input is the relaxed structure.

### 4.2 — The cross-section crossover, and a self-caught trap (figure `10`)

**Message.** Same DOS, two photon energies, two different answers — and
the package flagged the trap itself, with the window to apply.

**Show.** `10_nfpp_ups_he2.png` beside `09_nfpp_xps_alka.png`. Both are
captioned **"host"**: there is no defect anywhere in either calculation,
and an earlier version of these two figures said "defect" in the legend
because the CLI hardcoded that label. Fixed at the source (slide 5,
item 5) — but check the legend before presenting, since that is exactly
the kind of error that survives to the projector.

**Notes.** He II: O 2p dominates, 3582 vs 978. Al Kα: Fe 3d takes over,
0.246 vs 0.126. The electronic structure never changed — only the
photoionisation cross-sections did, which is why comparing a computed DOS
to a measured spectrum without weighting is wrong. Then the honest part:
`Fe_pv`'s semi-core 3p states swamp the whole spectrum, the package warned
and named the window to apply, and that is worth more than a package that
simply produced the wrong plot quietly.

> **Say this explicitly, in these words:** the host/Nb-doped comparison is
> **not available yet** — those calculations are still running, the VASP
> 5.4.4 → 6.6.0 migration is at 44%. This slide is a demonstration that
> the *code* ports to a hard system. It is **not** a scientific result
> about doping NFPP, and nobody should leave thinking it was.

---

## 5. What the package refuses to do (2 min, 1 slide)

**Message.** The trustworthy part is not what it computes — it is what it
declines to compute.

**Show.** Five items, one line each, no figure.

**Notes.**

1. **XAS.** The VASP core-hole route returned a spectrum that was
   998/1000 exactly zero — `NBANDS` left at VASP's ground-state default,
   so there were almost no empty states to excite into. Rather than
   shipping a prettier default, the package raises `NBANDS`, warns, *and*
   gained a second backend (FEFF) for the cases where the supercell route
   is the wrong tool.
2. **NMR on magnetic systems.** `LCHIMAG` computes the *orbital* shielding
   only. On a paramagnet the shift is dominated by Fermi contact, which it
   does not contain — so the output is not "less accurate", it is the
   wrong quantity. Neither VASP nor QE-GIPAW refuses (checked in
   QE-GIPAW's source, not its docs). This package refuses, and says why.
3. **No unsourced physical constants.** Every quadrupole moment,
   gyromagnetic ratio and prefactor is cited or is a `NotImplementedError`
   naming what is missing. A plausible wrong number is worse than an
   error.
4. **Conventions pinned against real VASP 6.6.0 output — and two of them
   were wrong until checked.** ⁵⁷Fe's 160 mb quadrupole moment is the
   **14.41 keV Mössbauer excited state**; the NMR ground state is I=1/2
   and has no moment at all. And ²³Na's "104.1 mb" is Pyykkö's `104(1)` —
   104 mb ± 1 — with the uncertainty digit read as a decimal point.

5. **A wrong label is a wrong result.** `spec ... plot` defaulted the
   legend to "defect" for whatever it was given — so two figures of a
   *host* material, with no defect in the calculation at all, went into
   a draft of this talk captioned "defect". The fix is not a better
   guess: the label now comes from what the manifest actually recorded,
   and falls back to something bland and true when nothing does.

**Notes.** Deliver item 4 as the punchline, and item 5 as the
after-punchline if the room is engaged — it is the smallest error on the
slide and the one most likely to have reached a paper. Both errors were *mine*, both
were caught by writing the source down next to the number, and both would
have produced plausible output. That is the argument for the whole
discipline, and it is more persuasive than any feature list.

---

## 6. Open questions (2 min, 1 slide)

**Message.** Here is what is not done, and I want the room's help on two
of them.

**Show.** Three bullets and one question, no figure.

**Notes.**

- **Charged defects.** Everything shown is neutral. Charged states bring
  finite-size corrections that interact with several of these techniques
  in ways I have not worked through.
- **Supercell convergence for NMR.** XPS converges by 7 Å in a 64-atom
  cell (slide 3.5). NMR does **not** — the shifts are still moving. Say
  plainly that the numbers on slide 3.7 are converged enough to establish
  the *effect*, not to quote.
- **Integration into `doped`.** Currently a separate package with `doped`
  as a dependency. Whether the setup/parse layer belongs upstream is a
  design question, not a technical one.

**The two questions to end on — ask them directly and then stop talking:**

> **What am I missing, and whose literature am I ignoring?**
>
> Specifically: is there a published paramagnetic-NMR contact-shift
> benchmark that states the ⟨S_z⟩ normalisation it was computed in? I
> have a validated conversion and no independent number to check it
> against.

**Notes.** Leave the second question on screen through the discussion. It
is the one place where an answer from the room saves real work.
