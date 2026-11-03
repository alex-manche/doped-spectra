# The elastic tensor of NFPP (run 2026-10-19)

## What

13 statics of NFPP's 104-atom cell (Na16 Fe12 P16 O60): one unstrained,
and one at each of +1% and −1% along the six Voigt strains (xx yy zz yz xz
xy, engineering shear). The atoms keep their fractional coordinates.

Everything else is the DFPT run's (`/rds/projects/s/scanlodo-nexgenna/
pyrophosphate/Dielectric/ionic`):

- the cell;
- KPOINTS (Γ-centred 2×3×5) and POTCAR (Na_pv, O, P, Fe_pv);
- the INCAR's physics: PBE+U with U(Fe) = 4 eV, ISPIN = 2, ferromagnetic
  Fe (MAGMOM 4), ENCUT 400 eV, ALGO = All with its reduced mixing.

What changes is only what makes it a static: IBRION = −1, NSW = 0, no
LEPSILON/LRPA, EDIFF 1e-7, NELM 200, KPAR 2 and NCORE 6.

## Why

`spec xrd sample` turns the dopants' elastic dipoles into a lattice shift
through the host's compliance, and NFPP is orthorhombic, so it needs the
full tensor. None exists in the archive. The DFPT run printed only
"ELASTIC MODULI CONTR FROM IONIC RELAXATION" (it ran at ISIF = 2). VASP's
total is the clamped-ion tensor plus that table: on the real CdTe
IBRION = 6 run the two add to its total to 10⁻¹⁵
(`tests/test_xrd.py`). These runs give the clamped-ion half:
C_ij = dσ_i/dε_j by central differences, the stress sign as measured
(VASP prints pressure, `xrd.VASP_STRESS_SIGN`).

The DFPT cell is not at zero stress at these settings: it was relaxed at
ENCUT 520 eV and is run at 400, so a Pulay stress remains (below). The
constant offset cancels in the differences. The tensor is that of this
cell, as the ionic table is.

## Pass criterion (`analyse.py`)

Written before any number: the total tensor positive definite, and its
asymmetry before symmetrising at most 5% of its largest element. Reported,
not judged: the clamped and ionic parts, the eigenvalues, the Voigt and
Reuss bulk moduli, and the unstrained stress.

`analyse.py` was dry-run on OUTCARs written from a known orthorhombic
tensor and ionic table: it recovered their sum exactly.

## Run it (on BlueBEAR)

```bash
python generate.py          # writes runs/, dirs.txt and strains.yaml
sbatch --array=1-13 job.sh
python analyse.py           # writes elastic_tensor.json
```

Then `spec xrd sample ... --elastic-tensor elastic_tensor.json`.

`job.sh` runs VASP 6.6.0 from the project's container on one 72-core node.
It refuses outside `studies/`, refuses an INCAR without ISPIN = 2,
copies the DFPT run's POTCAR on BlueBEAR, and refuses any other.

## Cost

About 650–1,500 core-h, *an estimate*. A 104-atom static at these
settings took 98 core-h (`michael_archive/pyrophosphate/Host/relax/static`:
4,909 s on 72 cores, 94 SCF steps to EDIFF 1e-6); 13 runs from scratch at
EDIFF 1e-7 are the upper end. The DFPT run itself took 9,860 core-h.

## Result (job 58012453, 2026-10-19)

`analyse.py`: **PASS**. Positive definite (eigenvalues 29.8–200.6 GPa),
asymmetric by 0.5% before symmetrising. In GPa, Voigt order xx yy zz yz
xz xy (`elastic_tensor.json`):

| | clamped ion | ionic (DFPT) | total |
|---|---|---|---|
| C11, C22, C33 | 232.7, 273.7, 257.9 | −155.6, −154.5, −119.0 | 77.1, 119.2, 138.9 |
| C12, C13, C23 | 64.5, 89.6, 60.5 | −25.0, −52.1, −13.6 | 39.5, 37.4, 46.9 |
| C44, C55, C66 | 76.3, 106.8, 84.5 | −40.4, −70.5, −54.7 | 35.9, 36.4, 29.8 |

(clamped off-diagonals averaged over the pair before the ionic part is
added; the record has both.) Bulk modulus 64.7 GPa (Voigt), 60.1 GPa
(Reuss). The ions relax away half to two thirds of the clamped stiffness.

- **Unstrained stress**: −45.7, −46.0, −46.3 kB, isotropic. That is the
  Pulay stress of ENCUT 400 eV on a cell relaxed at 520 eV
  (`Host/relax` prints 0.2 kB at 520). The `electronic_U` DFPT run of the
  same cell and settings prints the same, −45.65, −46.01, −46.31 kB. The
  `ionic` run's only stress line reads +41.1, +71.4, +75.5 kB instead;
  why is not known.
- **The ionic table's uncertainty**: `electronic_U` prints its own, 1–2%
  from `ionic`'s (−157.1 against −155.6 GPa for xx). The `ionic` one is
  used.
- **Cost**: 946 core-h, 2,567–4,086 s on 72 cores per run.

## Stage 2, on the defects' host cell (prepared, not submitted)

The tensor above is for the DFPT run's cell: 18.39 × 10.77 × 6.60 Å,
1308.17 Å³, relaxed at 520 eV, printing −46 kB at 400 eV. The defect
calculations use 18.00 × 10.61 × 6.49 Å, 1238.56 Å³, which prints +11 to
+15 kB (`../2026-10-19_nfpp_xrd/bulk_cell.vasp`). That is 5.3% less volume
and about 6 GPa apart, so the defects' host is likely stiffer.

`--stage host` repeats the 13 statics on that cell, its atoms regrouped
into the DFPT run's species order (Na O P Fe) so the INCAR's MAGMOM and U
and the POTCAR line up. The dry run gave the host cell back, atom for
atom.

- **What it measures**: the clamped-ion tensor at the defects' own
  lattice, and, against stage 1, how much the lattice changes it.
- **What it does not**: the ionic part is still the DFPT cell's. A
  consistent ionic part needs the DFPT run repeated on this cell (about
  9,900 core-h, as the first took). `elastic_tensor_host.json` records
  `ionic_from_another_cell`.
- **Pass criterion**: as stage 1, written before any number.
- **Cost**: about 950 core-h, as stage 1 took.

```bash
python generate.py --stage host
sbatch --array=1-13 job.sh dirs_host.txt
python analyse.py --stage host
```
