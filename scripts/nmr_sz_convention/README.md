# Does VASP normalise A_iso by the cell's ⟨S_z⟩?

Two cheap VASP calculations that answer the one question blocking
`paramagnetic.py`. **Nothing else in this package depends on running
them — but the contact-shift conversion must not be written until they
have been run and pass.**

## The question

VASP prints hyperfine couplings in MHz. The working hypothesis is that
it normalises them by the **whole cell's** ⟨S_z⟩, so the invariant
physical quantity is `A_VASP × ⟨S_z⟩` rather than `A_VASP` itself, and
the total coupling per probed ion is
`Σ_i A_i = A_VASP × ⟨S_z⟩_cell / S`.

That is a statement about bookkeeping, not about physics — so the test
is bookkeeping too. No U, no hybrid, no transition metal: the functional
cannot change the answer.

## The experiment

| | cell | `NUPDOWN` | M | ⟨S_z⟩ |
|---|---|---|---|---|
| `one_h/` | 1 H in a 10 Å box | 1 | 1 μ_B | 1/2 |
| `two_h/` | 2 H at opposite ends of a 20 × 10 × 10 Å box | 2 | 2 μ_B | 1 |

10 Å apart is far beyond any 1s overlap, and only one axis is doubled, so
the two atoms' other periodic distances are identical to the one-atom
cell's.

`NUPDOWN` is **not** optional. Two hydrogens 10 Å apart converge just as
readily to an antiferromagnetic arrangement with M = 0, which would make
⟨S_z⟩ zero and the comparison meaningless. `analyse.py` refuses a cell
that converged to M = 0 rather than dividing by it.

## Run it

```bash
# 1. Inputs. --gamma-h has no default: this package ships no table of
#    gyromagnetic ratios (nmr.GYROMAGNETIC_RATIOS_MHZ_PER_T is empty
#    until one is sourced), and a placeholder would rescale every printed
#    MHz. The invariance check does not depend on the value — it is a
#    common factor — only the absolute cross-check does.
python generate_inputs.py --gamma-h <gamma/2pi for 1H, MHz/T> \
    --output-dir sz_convention_out --potcar /path/to/H/POTCAR

# 2. Run VASP in sz_convention_out/one_h and sz_convention_out/two_h.
#    Minutes each: 1-2 atoms, Gamma only, no U, no hybrid.

# 3. Verdict.
python analyse.py sz_convention_out
```

`analyse.py` exits non-zero on failure, so it can gate anything
downstream.

## The pass criterion

```
|A_1·⟨S_z⟩_1 − A_2·⟨S_z⟩_2| / |A_1·⟨S_z⟩_1| ≤ tolerance   (default 2%)
and                        |A_2/A_1 − 1/2| ≤ tolerance
```

Both halves, because either alone can pass for the wrong reason. ⟨S_z⟩
is taken from each OUTCAR's own converged total magnetisation
(M = g_e·⟨S_z⟩·μ_B, so ⟨S_z⟩ = M/2), not from the `NUPDOWN` that was
requested: what the calculation converged to is what the coupling was
normalised by.

2% is loose enough for two differently-sized cells at the same `ENCUT`
and three orders of magnitude tighter than the errors it must catch (a
wrong factor is 100% or more).

The criterion is also written as a test —
[`tests/test_nmr_sz_convention.py`](../../tests/test_nmr_sz_convention.py)
— which exercises `supercell_invariance` on synthetic outputs (so the
logic is verified without VASP) and picks up the real directories
automatically if `DOPED_SPEC_SZ_CONVENTION_DIR` points at them.

## If it fails

**Stop, and do not tune a prefactor to close the gap.** Diagnose which
factor it is:

| ratio | cause |
|---|---|
| ~2 | units: ⟨S_z⟩ in ħ vs magnetisation in μ_B, i.e. g_e = 2 |
| ~2S | convention: "per unpaired electron" vs "per ion of spin S" |

Hydrogen has 2S = 1, which is exactly why it cannot confuse the two —
and why it is the right test system.

## Two diagnostics it also gives, free

- **Absolute magnitude.** The free-hydrogen hyperfine splitting is
  ~1420 MHz (the 21 cm line), so `A_tot` for the one-atom cell should
  land within a small factor of it. Printed as a ratio, deliberately not
  part of the criterion: the exact factor relating a computed `A_iso` to
  the measured splitting is itself convention-dependent, which is the
  thing being determined and so cannot also be an input.
- **A_1c should be ~0.** Hydrogen has no core shell, so the
  core-polarisation term must be negligible. A non-zero one means *this
  package* is mapping VASP's five contact columns (`A_pw`, `A_1PS`,
  `A_1AE`, `A_1c`, `A_tot`) in the wrong order — a live risk, since no
  real `LHYPERFINE` OUTCAR has ever been parsed here.

## Related

- [`docs/nmr_validity.md`](../../docs/nmr_validity.md) — which observable
  is meaningful for which system.
- `nmr._require_ngyromag` — why an OUTCAR without a usable `NGYROMAG` is
  refused outright.
- [`scripts/xas_diagnostics/`](../xas_diagnostics/) — the same shape of
  thing for the XAS side.
