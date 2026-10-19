# Are the atoms furthest from v_Cd(0) bulk-like in their Raman tensors? (run 2026-10-19)

## What

12 LEPSILON statics of the 63-atom v_Cd(0) cell. Two atoms are moved
±0.01 Å along x, y and z:

- **Cd 0**, 11.28 Å from the vacancy: the furthest Cd, almost exactly
  halfway to the vacancy's next image (the cell is 13.09 Å);
- **Te 51**, 8.56 Å from the vacancy: the furthest Te.

Everything but the positions is the atomic-Raman runs'
(`../2026-10-15_vCd0_atomic_raman/runs/vCd0_eps`):

- the relaxed cell, atom for atom, and u, from their
  `partial_hessian.yaml`;
- INCAR (LEPSILON, ISPIN = 2, ENCUT = 450 eV, EDIFF = 1e-8) and KPOINTS
  (Γ), copied from their first run;
- `vasp_std`.

## Why

The atomic-Raman sum rule misses by 47% at R = 6 Å. `sum_rule.py` showed
why: the vacancy changes every DFT atom's Raman tensor, by 1.4–2.6 times
the bulk's, out to 5.7 Å, with no decay
(`../2026-10-15_vCd0_atomic_raman/README.md`). Three explanations are
ruled out: a defect state, one tensor added to every far atom, and each
atom's relaxation (`docs/techniques.md`).

What is left is whether the change spans the whole cell, or decays
slowly. The two furthest atoms decide it:

- **If they are bulk-like**, the change decays: a larger R, and so a
  larger cell, would converge.
- **If they are not**, no atom of this cell is bulk-like. Then atomic
  Raman with bulk tensors outside R cannot work in a 63-atom cell.

## Pass criterion (`analyse.py`)

Written before any number. For each atom, |T − T_bulk| / |T_bulk|, with
T_bulk its site's bulk tensor, mapped as `sum_rule.py` maps it:

- below 0.2: bulk-like;
- above 0.5: not bulk-like;
- between: in between, and reported as such.

At 5.3–5.7 Å the same measure is 1.4–2.6.

`analyse.py` was dry-run on ε built from exact bulk tensors (0.003,
bulk-like) and from twice the bulk tensors (1.000, not bulk-like).

## Run it (on BlueBEAR)

```bash
python generate.py          # writes runs/, dirs.txt and far_atoms.yaml
sbatch --array=1-12 job.sh
python analyse.py
```

`job.sh` is the atomic-Raman one, renamed: it refuses outside
`studies/` and refuses an INCAR without ISPIN = 2. It builds the
POTCAR on BlueBEAR from potpaw_PBE.54, and refuses any but the fixtures'.
`runs/`, `dirs.txt` and `far_atoms.yaml` are not in git: `generate.py`
writes them.

## Cost

12 runs, 62–125 core-h, *an estimate*: 5.2 core-h for a 64-atom CdTe
LEPSILON at ISPIN = 1 (`tests/data/CdTe_bulk_IR/born_charges/OUTCAR`),
taken to double at ISPIN = 2.

## Result (run 2026-10-19 on BlueBEAR)

`analyse.py`: **in between** for both atoms.

| atom | distance (Å) | \|T\| | \|T − T_bulk\| / \|T_bulk\| | signal-to-noise |
|---|---|---|---|---|
| Cd 0 | 11.28 | 0.0774 | 0.436 | 33 |
| Te 51 | 8.56 | 0.1054 | 0.477 | 64 |

The change from the bulk tensor falls from 1.4–2.6 at 5.3–5.7 Å to 0.44–0.48
here, so it decays, but not to bulk-like within this cell. For Te 51, the
bulk components of the x and y displacements are within 1% (0.0408
against 0.0412 Å⁻¹). The change is in the z displacement (the cell's
twofold axis; it is mm2, the dimer along [1̄1̄0]) and in components cubic
symmetry forbids. What it means is in `docs/techniques.md`.
