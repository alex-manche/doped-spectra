# The elastic tensor of NFPP (prepared, not submitted)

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

The DFPT cell is not at zero stress at these settings: it prints +41, +71
and +75 kB (relaxed at ENCUT 520 eV, run at 400). The constant offset
cancels in the differences. The tensor is that of this cell, as the
ionic table is.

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
