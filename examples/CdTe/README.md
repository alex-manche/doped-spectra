# CdTe worked example (mirrors the doped tutorial)

Plan:
1. Generate defects with doped as in the SMTG tutorial (v_Cd, Te_Cd, Cd_i...),
   relax with ShakeNBreak/doped, keep the neutral charge states first.
2. Copy the relaxed CONTCARs here under e.g. `v_Cd_0/CONTCAR` (and its
   `POTCAR`, reused verbatim for every generated directory below).
3. `python setup_ir.py v_Cd_0/` -> writes `v_Cd_0_IR/phonon_displacements/
   disp-*/` + the LEPSILON `born_charges/` folder (POSCAR+INCAR+KPOINTS
   each; add job scripts for your HPC on top).
4. Run on HPC, bring back one `vasprun.xml` per directory.
5. `python parse_ir.py v_Cd_0_IR/` -> collects forces into `FORCE_SETS`,
   parses the Born charges/dielectric tensor, and prints the Gamma-point IR
   stick spectrum (see `doped_spectroscopy.ir.gamma_point_ir_spectrum`).

Sanity anchors for pristine zinc-blende CdTe:
- One IR/Raman-active optical mode (TO ~140 cm-1, LO ~170 cm-1 at PBE-ish
  level) -- if the pristine supercell spectrum doesn't collapse to this,
  something is wrong upstream of any defect physics.
