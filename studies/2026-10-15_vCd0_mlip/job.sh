#!/bin/bash
# One VASP static per line of dirs.txt, as a Slurm array: sbatch --array=1-$(wc -l < dirs.txt) job.sh
# Prepared, not submitted. Submit from this folder, on BlueBEAR, after
# setting POTCAR_SOURCE (README.md); VASP runs from the 6.6.0 container.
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

: "${POTCAR_SOURCE:?set POTCAR_SOURCE to a Cd+Te POTCAR on BlueBEAR (Cd first, as in the POSCARs)}"
: "${SLURM_ARRAY_TASK_ID:?submit as an array: sbatch --array=1-N job.sh}"
# The VASP 6.6.0 container the CdTe and NFPP runs use; CONTAINER_PATH overrides it.
CONTAINER_PATH="${CONTAINER_PATH:-/rds/projects/s/scanlodo-nexgenna/containers/fornax_oneapi_6.6.0.sif}"
[[ -f "$CONTAINER_PATH" ]] || { echo "no container at $CONTAINER_PATH" >&2; exit 2; }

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

if lscpu | grep -q "avx512"; then ARCH=avx512; else ARCH=avx2; fi
VASP_EXE="/opt/vasp.6.6.0/$ARCH/bin/$(cat binary.txt)"
if ! singularity exec --bind /rds:/rds "$CONTAINER_PATH" test -x "$VASP_EXE"; then
    # vasp_gam is only faster than vasp_std at Gamma; the result is the same.
    echo "no $VASP_EXE in the container; using vasp_std" >&2
    VASP_EXE="/opt/vasp.6.6.0/$ARCH/bin/vasp_std"
fi

module purge
singularity exec --bind /rds:/rds "$CONTAINER_PATH" mpirun -n "${SLURM_NTASKS}" "$VASP_EXE" > vasp.out 2>&1
echo "VASP done: $(date)"
