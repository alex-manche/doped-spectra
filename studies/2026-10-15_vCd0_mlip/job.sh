#!/bin/bash
# One VASP static per line of dirs.txt, as a Slurm array: sbatch --array=1-$(wc -l < dirs.txt) job.sh
# Prepared, not submitted. Submit from this folder, on BlueBEAR, after
# setting POTCAR_SOURCE and VASP_MODULE (README.md).
#SBATCH --job-name=vcd0-rattle
#SBATCH --ntasks=24
#SBATCH --time=03:00:00
# #SBATCH --account=<your-account>
# #SBATCH --qos=bbdefault

set -euo pipefail

HERE="$(pwd -P)"
case "$HERE" in
    */studies/*) ;;
    *) echo "refusing to run outside studies/: $HERE" >&2; exit 2 ;;
esac

: "${POTCAR_SOURCE:?set POTCAR_SOURCE to the Cd+Te POTCAR on BlueBEAR (the one the CdTe fixtures used)}"
: "${VASP_MODULE:?set VASP_MODULE to the VASP 6.6.0 module}"
: "${SLURM_ARRAY_TASK_ID:?submit as an array: sbatch --array=1-N job.sh}"

DIR="$(sed -n "${SLURM_ARRAY_TASK_ID}p" dirs.txt)"
[[ -n "$DIR" && -d "$DIR" ]] || { echo "no directory on line $SLURM_ARRAY_TASK_ID of dirs.txt" >&2; exit 2; }
cd "$DIR"

grep -q "ISPIN = 2" INCAR || { echo "$DIR/INCAR is not ISPIN = 2 (docs/pitfalls.md, 'Known issues')" >&2; exit 2; }
[[ -f vasprun.xml ]] && { echo "$DIR has already run; not overwriting" >&2; exit 0; }

# Copied here, on BlueBEAR, by the job, and never moved off it.
cp "$POTCAR_SOURCE" POTCAR
SPECIES="$(sed -n 6p POSCAR | xargs)"
TITLES="$(grep TITEL POTCAR | awk '{print $4}' | sed 's/_.*//' | xargs)"
[[ "$SPECIES" == "$TITLES" ]] || { echo "POTCAR species ($TITLES) do not match POSCAR ($SPECIES)" >&2; exit 2; }

module purge
module load "$VASP_MODULE"
srun "$(cat binary.txt)" > vasp.out 2>&1
