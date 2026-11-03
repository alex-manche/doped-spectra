# Does NEP89 clear the bar on real CdTe force constants? (Phase 0)

## What

`scripts/mlip_foundation_cdte/check.py`, unchanged, with NEP89 in place of
MACE-MPA-0: the `mlip` engine's guard, the Γ modes of
`tests/data/CdTe_bulk_IR` (64 atoms, VASP 6.6.0, PBE, ENCUT = 450 eV), the
hybrid Hessian at R = 3 and 5 Å, the validation gate, and the relaxed
v_Cd(0) cell.

`nep89_model.py` is the only new code: `load_model` has no NEP branch yet,
so NEP89 goes in through the documented `module:function` escape hatch.
Nothing in the package changes.

- Model: `nep89_20250409.txt`, from the GPUMD repository
  (`potentials/nep/nep89_20250409/`), SHA-256
  `75168ece02e840e4a32644f982b78d43cba697f5b64b4c8134ab66c7a8c28be1`,
  15,622,195 bytes, kept at `~/nep-models/` and never committed.
  Header: `nep4_zbl`, 89 species, cutoff 6/5 Å, n_max 4 4, basis_size 8 8,
  l_max 4 2 1, neuron 80, `model_type` potential, `charge_mode` 0.
- calorine 4.0 (MPL-2.0), built from source in `~/venvs/doped-spec`;
  CPUNEP is CPU-only and double precision.

## Why

Before any NEP/TNEP code is written, the question is whether NEP-class
forces are good enough for this package's modes at all. The precedent is
MACE-MPA-0 through the same script on 2026-10-15
(`scripts/mlip_foundation_cdte/README.md`): Γ modes 2.1 cm⁻¹ from DFT on
average and 6.8 at worst, the gate **failed** at 3 Å (mean 2.04 against a
threshold of 2.0), and relaxing v_Cd(0) with it opened the Te–Te dimer
from 2.83 to 4.10 Å. So there is a real, measured bar to beat, on the same
fixtures, through the same code.

NEP89 is also the only foundation model here whose species list covers
both systems at once: Cd and Te, and Na, Fe, P, O, Ti, Nb and Mo.

## Pass criterion

Written before the numbers below. One number was measured first and is
disclosed: a single-frame force RMSE of 0.5 meV/Å against `disp-001`'s DFT
forces, in a smoke test confirming the install.

- the guard passes at float64 on 64 and 216 atoms: force-constant
  asymmetry below `CONSERVATIVE_TOLERANCE_EV_PER_ANG2` (0.01 eV/Å²);
- Γ modes of the potential alone against DFT: mean ≤ 2.0 cm⁻¹ and largest
  ≤ 5.0 cm⁻¹, the validation gate's own thresholds, both of which
  MACE-MPA-0 missed;
- the DFT 139.3 cm⁻¹ T₂ mode within 2 cm⁻¹;
- the validation gate passes at 5 atoms within 3 Å, where MACE-MPA-0
  failed;
- v_Cd(0): relaxed with the potential, the Te–Te dimer stays within 0.2 Å
  of its DFT length of 2.83 Å.

Reported, not judged: the residual forces at the DFT geometry, the hybrid
Hessian at R = 3 and 5 Å, forces against −dE/dx, and the timings.

A pass means Phases 1 and 2 are worth building on NEP forces. A fail on
the Γ modes alone, with v_Cd(0) intact, still leaves the hybrid route
(DFT rows near the defect, NEP outside), which is what `--fill` is for.

## Run it

```bash
cd studies/2026-10-20_nep89_cdte
PYTHONPATH=. ~/venvs/doped-spec/bin/python ../../scripts/mlip_foundation_cdte/check.py \
    --model nep89_model:nep89 --output nep89_cdte.json
```

## Result

Run 2026-10-20 (calorine 4.0, CPUNEP, `~/venvs/doped-spec`, 64- and
216-atom cells; `nep89_cdte.json`).

**NEP89 off the shelf fails the criterion on three of its five points.**

| criterion | threshold | NEP89 | MACE-MPA-0 (2026-10-15) | |
|---|---|---|---|---|
| guard, force-constant asymmetry (64 / 216 atoms) | < 0.01 eV/Å² | 5.3×10⁻⁵ / 4.7×10⁻⁵ | 4.1×10⁻⁵ / 4.8×10⁻⁵ | **pass** |
| forces against −dE/dx (64 / 216 atoms) | reported | 1.6×10⁻⁶ / 4.2×10⁻⁶ eV/Å | 0.0021 / 0.016 (float32) | — |
| Γ modes alone vs DFT, mean | ≤ 2.0 cm⁻¹ | **3.38** | 2.1 | **fail** |
| Γ modes alone vs DFT, largest | ≤ 5.0 cm⁻¹ | **6.76** | 6.8 | **fail** |
| the 139.3 cm⁻¹ T₂ | within 2 cm⁻¹ | 140.19 (+0.89) | 138.4 (−0.9) | **pass** |
| gate over 5 atoms within 3 Å | validated | **False** (mae 2.55, max 6.25) | False (mae 2.04) | **fail** |
| v_Cd(0) dimer, relaxed with it | within 0.2 Å of 2.829 Å | **4.341 Å** | 4.10 Å | **fail** |
| force RMSE on held-out DFT frames | ≤ 0.02 eV/Å | 0.00048 | — | pass |
| mode overlap, median | ≥ 0.95 | 1.00 | — | pass |
| one force call, 64 atoms | reported | **4.0 ms** | 830 ms | — |

Reported, not judged: hybrid Hessian 2.76 cm⁻¹ mean / 6.47 largest at
R = 3 Å (5 atoms from DFT) and 2.84 / 7.38 at R = 5 Å, with the three
acoustic modes at zero to 0.05 cm⁻¹ in both; residual force 0.541 eV/Å at
v_Cd(0)'s DFT geometry, 0.225 outside 5.1 Å, atoms moving up to 0.759 Å on
relaxation.

The script's float32 rows are **not a result here**: CPUNEP ignores the
dtype argument and evaluates in double either way, so those four numbers
are the float64 ones measured twice. Only MACE has a precision choice to
make.

### What it means

The failure is not in the forces. On held-out DFT frames NEP89's force
RMSE is 0.48 meV/Å, forty times inside the gate's threshold and better
than the 4–7 meV/Å Zhou et al. report for a *defect-specific* fitted
model; its forces are its energy's gradient to 10⁻⁶ eV/Å; and every DFT
mode's overlap with its own modes is 1.00, so it gets mode *character*
exactly right. What it misses is **curvature** — force constants are
derivatives of forces, which amplifies a small force error into a 3.4 cm⁻¹
mode error — and the **defect's own energy surface**: it does not hold
v_Cd(0)'s reconstructed Te–Te dimer, opening it by 1.5 Å, worse than
MACE-MPA-0 did.

So the same verdict the project already reached for MACE: a foundation
potential is a starting point, not a finished model, and the 153.6 cm⁻¹
dimer line is exactly where it breaks. Fine-tuning on this system's own
rattled statics is the route (`setup_fine_tuning_nep89`, and
`studies/2026-10-15_vCd0_mlip/` for the MACE precedent).

One cheap explanation was checked and **ruled out**: a potential whose
equilibrium volume differs from DFT's carries a residual force field
through the whole cell, which would explain both the curvature error and
the 0.225 eV/Å residual outside 5.1 Å. It is not that. Relaxing the bulk
cell with NEP89 (cell and ions, fmax 10⁻³) gives a = 6.5532 Å against
DFT's 6.5434 Å, **+0.15% in the lattice constant and +0.45% in volume**,
with a residual force RMS of 7.9 meV/Å at the DFT geometry. NEP89 has
CdTe's bulk equilibrium essentially right.

What it does not have is this defect's *relaxed* environment: v_Cd(0)'s
relaxation moves two second-shell Cd by 0.51 and 0.57 Å
(`studies/2026-10-15_vCd0_mlip/README.md`), and the far-field residual
there is 28 times the bulk's. That is a distortion well outside a
foundation model's training distribution, and it is the one the rattled
statics of that folder's recipe are built to cover — so the fix is the
training set that already exists on paper, not a different model.

What *is* decisively good is the cost: **4.0 ms per force call against
MACE-MPA-0's 830 ms, 207× faster**, with no GPU and no torch. That is the
result that matters for this package, because it is what makes whole-cell
force constants for a 208-atom defect cell and finite-temperature MD
affordable at all. It is also why this failure is worth fixing rather than
routing around.

### Consequences for the plan

1. **Do not validate Phase 2 against NEP89.** Phase 2's acceptance needs a
   fine-tuned model, so the training-data work (Phase 3) has to land before
   Phase 2 can be *validated*, even though Phase 2 can still be *written*
   first. That is a resequencing this measurement earned.
2. **The hybrid route survives the failure**, as the criterion anticipated:
   at R = 3 Å, 5 atoms of DFT pull the mean to 2.76 cm⁻¹ from 3.38. It is
   still outside the gate, so it is not a substitute for fine-tuning.
3. **`load_model` needs a NEP branch before its "a path that exists"
   branch**, which currently routes any existing path to MACE and would
   misroute a bare `nep.txt`. It also records `weights_sha256` as "not
   recorded: a factory" for a `module:function` model, which is why this
   README carries the model's hash by hand — both are Phase 1 fixes.
