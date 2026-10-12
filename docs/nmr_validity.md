# NMR: which observable is meaningful for which system

`nmr.py` used to assume, implicitly and everywhere, that every
calculation it parsed was a non-magnetic insulator. This page is the
explicit version of that assumption: what each NMR observable actually
computes, which systems it is the right quantity for, and what
`doped_spectra.nmr_validity` refuses.

## 1. Three observables, three different physical quantities

| Observable | VASP tag | What it computes | What it misses |
|---|---|---|---|
| **Shielding** | `LCHIMAG` | The **orbital** (GIPAW linear-response) shielding tensor: the field induced at the nucleus by the current the applied field drives through the *paired* electron density. | Everything to do with unpaired spin. |
| **EFG** | `LEFG` | The electric field gradient at the nucleus, from the ground-state charge density. Gives C_Q and η_Q for quadrupolar nuclei (I > 1/2). | Nothing relevant — it is a charge property, not a magnetic response. |
| **Hyperfine** | `LHYPERFINE` | The hyperfine tensor: the isotropic **Fermi contact** coupling A_iso (unpaired spin density *at* the nucleus) plus its dipolar part, in MHz, with ZORA for relativistic terms. | The orbital shielding, which it does not contain. |

For a **diamagnetic insulator** there is no unpaired spin density, so
the orbital shielding *is* the shift, and `LCHIMAG` is the whole answer.

For a **paramagnet** the observed shift is dominated by the Fermi
contact interaction with the unpaired electrons. `LCHIMAG` does not
contain that term at all. A shielding calculation on such a system is
therefore not "less accurate" — it is **the wrong quantity, missing the
dominant contribution**. The route is `LHYPERFINE` (+ `LEFG` for
quadrupolar nuclei), then a Curie-law conversion of A_iso into a contact
shift.

## 2. Why this guard lives here and not in the DFT code

**Neither engine refuses.** This was checked, not assumed:

- **VASP.** The [`LCHIMAG`](https://www.vasp.at/wiki/index.php/LCHIMAG)
  wiki page does not mention spin polarisation at all, and the
  [changelog](https://www.vasp.at/wiki/index.php/Changelog) entry for
  6.4.3 reads *"Calculations of NMR shielding tensors was broken for
  ISPIN=2 and LNONCOLLINEAR=.TRUE."* — i.e. the spin-polarised path
  runs, and was fixed rather than removed. What you get is an OUTCAR
  that looks entirely normal and contains an orbital-only shielding.
- **QE-GIPAW.** The same trap, verified in the source rather than the
  docs. In
  [`gipaw_main.f90`](https://github.com/dceresoli/qe-gipaw/blob/master/src/gipaw_main.f90),
  `job='nmr'` calls `suscept_crystal` with **no** `nspin` test, while
  `job='g_tensor'` and `job='hyperfine'` each carry an explicit
  `if (nspin /= 2) call errore(...)`; `compute_sigma_bare` in
  `nmr_routines.f90` then sums the induced field over
  `do ispin = 1, nspin`. So QE-GIPAW will happily return an orbital
  shielding for a spin-polarised ground state too.

Because the danger is a property of the physics rather than of one
engine, the compatibility table is keyed by `(backend, observable,
system_class)` from the start. A future backend adds rows; it never
inherits a guarantee that does not exist.

## 3. The compatibility table

Rows are observables, columns are system classes. `backend="vasp"`
(the only one implemented).

| | `DIAMAGNETIC_INSULATOR` | `MAGNETIC_INSULATOR` | `METALLIC` | `UNKNOWN` |
|---|---|---|---|---|
| `SHIELDING` | **allow** | refuse | refuse | refuse |
| `EFG` | **allow** | **allow** | **allow** | **allow** |
| `HYPERFINE` | refuse | **allow** | refuse | refuse |

Once `HYPERFINE` is allowed and parsed, `paramagnetic.contact_shift`
turns A_iso into a shift, and `spec nmr parse --paramagnetic` turns a
directory into a spectrum -- see [`paramagnetic.md`](paramagnetic.md),
which also covers the per-bond-pathway decomposition for disordered
materials. Its one previously-open question — how VASP
normalises what it prints — is now settled by experiment rather than
assumed: **VASP divides by the whole cell's ⟨S_z⟩**, so the per-ion
coupling is `A_VASP × ⟨S_z⟩ / S`. Two hydrogen calculations
(`scripts/nmr_sz_convention/`) give 1456.186 MHz at ⟨S_z⟩ = 1/2 and
728.116 MHz at ⟨S_z⟩ = 1 — an exact halving on two cells whose atoms are
physically identical — and the recovered per-ion coupling, 1456 MHz,
matches the free-hydrogen 21 cm splitting (~1420 MHz) to 2.5%. See that
module's docstring, including why the factor is a multiplication and how
the opposite reading hides in the one-atom cell.

The refusals, in the order you are likely to meet them:

- **`SHIELDING` × magnetic** — the headline case. Orbital-only response
  on a system whose shift is dominated by Fermi contact. Use
  `HYPERFINE` + `EFG`.
- **`SHIELDING` × metallic** — `LCHIMAG` *"only works for non-metallic
  systems, i.e., that have a finite bandgap"* (VASP wiki), and the
  Knight shift is not modelled anywhere in this package. No alternative
  route; see §6.
- **`HYPERFINE` × diamagnetic** — A_iso would be a coupling to a spin
  density that is zero. The reason this is a refusal rather than a
  shrug: a magnetic calculation whose SCF collapsed into the
  non-magnetic solution produces exactly this output, and a contact
  shift of ~0 computed from it reads as a real "no paramagnetic shift"
  result. Check `MAGMOM`/`NUPDOWN` converged as intended, or lower
  `local_moment_threshold_mu_b` if the moment is genuinely small.
- **`HYPERFINE` × metallic** — the localised-moment Curie conversion
  does not describe itinerant conduction-electron spin.
- **anything × `UNKNOWN`** except the EFG — see the next section for
  what `UNKNOWN` means and why it is a refusal.

## 4. How the system is classified

Detection runs on **two independent axes**, from the calculation's own
output (`nmr_validity.classify_calculation`, reading the OUTCAR's scalar
flags through pymatgen's own `read_pattern` and its two tables with line
scanners — see that module's note on why the regex table matcher was
dropped — and optionally a `vasprun.xml` for the band gap):

**Magnetism**, in descending order of evidence:

1. per-site moments from the `magnetization (x)` table (needs `LORBIT`)
   above `local_moment_threshold_mu_b` → **magnetic**;
2. a non-zero *total* cell magnetisation → **magnetic** (see below);
3. a per-site table in which nothing clears the threshold → **not
   magnetic**;
4. `ISPIN=1` with neither `LNONCOLLINEAR` nor `LSORBIT` → **not
   magnetic**, because the calculation had no spin degree of freedom at
   all, so the orbital response is the complete answer for the state
   that was computed;
5. otherwise (`ISPIN=2`, no moment table) → **undetermined**.

> **Total cell magnetisation is a one-way detector, and is used as one.**
> Non-zero proves the system is magnetic. Zero proves *nothing*: a
> collinear antiferromagnet cancels exactly, and VASP prints an empty
> magnetisation field for `ISPIN=1` runs. Only per-site moments (or
> `ISPIN=1` itself) are ever accepted as evidence of the *absence* of
> magnetism.

`MAGMOM` set in the INCAR alongside `ISPIN=1` is a contradictory
statement of intent — the moments were specified and then discarded by a
non-polarised run — and warns.

**Metallicity**: fractional occupations in the OUTCAR's
`band No.  band energies  occupation` table (a partially filled band at
the Fermi level), or the band gap from a supplied `vasprun.xml`.

The two axes have **deliberately different "unknown" policies**:

- **magnetism undetermined → `UNKNOWN` → refuse.** This is precisely
  the regime the module exists to catch. In practice it means `ISPIN=2`
  without `LORBIT`. Two minutes of `LORBIT=11` and a re-run beats an
  unverifiable σ_iso; `force=True` is there if you disagree.
- **metallicity undetermined → warn, downgrade, proceed.** A truncated
  OUTCAR with no eigenvalue block must not block a calculation that is
  otherwise perfectly well defined.

`METALLIC` wins over `MAGNETIC_INSULATOR` when both are detected: a
partially filled band brings the Knight shift with it whatever the local
moments do.

## 5. `validity`, and the escape hatch

Every parsed result carries a `validity` token, propagated into
`NMRResult.validity`, `NMRResult.metadata["nmr_validity"]` (with the
full detection evidence), and from there into any `Spectrum` built from
it and any spectrum file written from that:

| Token | Meaning |
|---|---|
| `validated` | Allowed combination, both axes established. |
| `unverified` | Allowed, but something (usually the gap) could not be checked. Warns. |
| `forced` | Refused, and `force=True` overrode it. Warns loudly. |

`force=True` never succeeds silently. A `forced` result is also
**refused outright by `report.analyse_defect`**, which records it as a
skipped technique with the reason attached rather than putting an
unvalidated trace among figures that outlive the session. Combining two
results (referencing a defect against a bulk) takes the *worst* of their
validities, so a forced reference cannot launder itself into a
clean-looking spectrum.

## 6. Explicitly out of scope

Not approximated, not silently handled — refused, and listed here so the
boundary is visible:

- **Knight shift / metals.** Conduction-electron spin susceptibility is
  not modelled. Note QE-GIPAW is no help either: its `knight_shift.f90`
  is an empty stub (`SUBROUTINE knight_shift` … `END SUBROUTINE`, no
  body).
- **J-coupling** (indirect nuclear spin-spin).
- **Zero-field splitting** and anything else requiring a spin
  Hamiltonian beyond a single S.
- **EPR g-tensor.** Absent from VASP; QE-GIPAW has it (`job='g_tensor'`,
  and that one *does* require `nspin=2`). See
  [`backends.md`](backends.md).
- **Pseudo-contact / dipolar spin shift.** The contact term is the
  dominant one for the systems targeted here; the dipolar part is parsed
  (it is in the same `LHYPERFINE` output) but not converted into a
  shift.

## Sources

Everything above was checked against a primary source rather than
recalled:

- VASP wiki: [`LCHIMAG`](https://www.vasp.at/wiki/index.php/LCHIMAG),
  [`LEFG`](https://www.vasp.at/wiki/index.php/LEFG),
  [`LHYPERFINE`](https://www.vasp.at/wiki/index.php/LHYPERFINE),
  [`NGYROMAG`](https://www.vasp.at/wiki/index.php/NGYROMAG),
  [`LNMRLEG`](https://www.vasp.at/wiki/index.php/LNMRLEG),
  [`NMRCAR.magres`](https://vasp.at/wiki/NMRCAR.magres),
  [Changelog](https://www.vasp.at/wiki/index.php/Changelog).
- QE-GIPAW source:
  [`dceresoli/qe-gipaw`](https://github.com/dceresoli/qe-gipaw)
  (`src/gipaw_main.f90`, `src/nmr_routines.f90`,
  `src/knight_shift.f90`).
- Nuclear quadrupole moments: P. Pyykkö, *Year-2008 nuclear quadrupole
  moments*, Mol. Phys. **106**, 1965 (2008) — the table cited by
  `nmr.QUAD_EFG_MOMENTS`.
- Paramagnetic NMR methodology, for the contact-shift conversion in
  [`paramagnetic.py`](../doped_spectra/paramagnetic.py): Middlemiss, Ilott, Clément, Strobridge &
  Grey, *Chem. Mater.* **25**, 1723 (2013),
  [doi:10.1021/cm400201t](https://doi.org/10.1021/cm400201t); and, as
  the closest published benchmark for an iron phosphate (that study is
  on Fe(III) phosphates; NFPP's iron is high-spin Fe(II)),
  [doi:10.1021/ja102678r](https://doi.org/10.1021/ja102678r). **Note**
  that workflow does not consume VASP's `A_iso` output: it integrates
  the unpaired spin density at the nucleus in the ferromagnetic state
  and applies a site-specific scaling factor, so its normalisation is
  *not* VASP's and the conversion between the two is exactly where a
  factor can hide.
