#!/bin/bash
# One VASP run per line of dirs.txt, as a Slurm array: sbatch --array=1-$(wc -l < dirs.txt) job.sh
# Prepared, not submitted. Submit from this folder, on BlueBEAR (README.md):
# VASP runs from the 6.6.0 container, the POTCAR is the NFPP DFPT run's.
#SBATCH --job-name=nfpp-elastic
#SBATCH --nodes=1
#SBATCH --ntasks=72
#SBATCH --time=08:00:00
#SBATCH --account=scanlodo-nexgenna
#SBATCH --qos=bbdefault

set -euo pipefail

HERE="$(pwd -P)"
case "$HERE" in
    */studies/*) ;;
    *) echo "refusing to run outside studies/: $HERE" >&2; exit 2 ;;
esac

: "${SLURM_ARRAY_TASK_ID:?submit as an array: sbatch --array=1-N job.sh}"
# The DFPT run's own POTCAR (Na_pv, O, P, Fe_pv), whose ionic elastic table these
# runs complete. sbatch may not pass the login shell's variables on: override with
# sbatch --export=ALL,POTCAR_SOURCE=...
POTCAR_SOURCE="${POTCAR_SOURCE:-/rds/projects/s/scanlodo-nexgenna/pyrophosphate/Dielectric/ionic/POTCAR}"
[[ -e "$POTCAR_SOURCE" ]] || { echo "no POTCAR library or file at $POTCAR_SOURCE" >&2; exit 2; }
# The VASP 6.6.0 container the CdTe and NFPP runs use; CONTAINER_PATH overrides it.
CONTAINER_PATH="${CONTAINER_PATH:-/rds/projects/s/scanlodo-nexgenna/containers/fornax_oneapi_6.6.0.sif}"
[[ -f "$CONTAINER_PATH" ]] || { echo "no container at $CONTAINER_PATH" >&2; exit 2; }

# dirs.txt, or the file given: sbatch --array=1-13 job.sh dirs_host.txt
DIRS_FILE="${1:-dirs.txt}"
DIR="$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$DIRS_FILE")"
[[ -n "$DIR" && -d "$DIR" ]] || { echo "no directory on line $SLURM_ARRAY_TASK_ID of $DIRS_FILE" >&2; exit 2; }
cd "$DIR"

grep -q "ISPIN = 2" INCAR || { echo "$DIR/INCAR is not ISPIN = 2 (docs/pitfalls.md, 'Known issues')" >&2; exit 2; }
# Finished runs only: VASP writes vasprun.xml as it starts, so a failed run has one too.
grep -qs "General timing" OUTCAR && { echo "$DIR has finished; not overwriting" >&2; exit 0; }

# Made here, on BlueBEAR, by the job, and never moved off it: from a library,
# one folder per species, in the POSCAR's order.
SPECIES="$(sed -n 6p POSCAR | xargs)"
if [[ -d "$POTCAR_SOURCE" ]]; then
    : > POTCAR
    for element in $SPECIES; do
        [[ -f "$POTCAR_SOURCE/$element/POTCAR" ]] || { echo "no $POTCAR_SOURCE/$element/POTCAR" >&2; exit 2; }
        cat "$POTCAR_SOURCE/$element/POTCAR" >> POTCAR
    done
else
    cp "$POTCAR_SOURCE" POTCAR
fi
TITLES="$(grep TITEL POTCAR | awk '{print $4}' | sed 's/_.*//' | xargs)"
[[ "$SPECIES" == "$TITLES" ]] || { echo "POTCAR species ($TITLES) do not match POSCAR ($SPECIES)" >&2; exit 2; }
# The DFPT run's POTCARs: its ionic elastic table is added to these runs' clamped one.
while read -r titel; do
    case "$titel" in
        "PAW_PBE Na_pv 19Sep2006"|"PAW_PBE O 08Apr2002"|"PAW_PBE P 06Sep2000"|"PAW_PBE Fe_pv 02Aug2007") ;;
        *) echo "POTCAR is $titel, not the DFPT run's (Na_pv, O, P, Fe_pv)" >&2; exit 2 ;;
    esac
done < <(grep TITEL POTCAR | awk '{print $3, $4, $5}')
grep TITEL POTCAR | sed "s|^|$DIR: |"  # which POTCARs, in the Slurm log

# No pipe: under pipefail, grep -q can stop lscpu with SIGPIPE and pick avx2.
if [[ "$(lscpu)" == *avx512* ]]; then ARCH=avx512; else ARCH=avx2; fi
VASP_EXE="/opt/vasp.6.6.0/$ARCH/bin/$(cat binary.txt)"
if ! singularity exec --bind /rds:/rds "$CONTAINER_PATH" test -x "$VASP_EXE"; then
    # vasp_gam is only faster than vasp_std at Gamma; the result is the same.
    echo "no $VASP_EXE in the container; using vasp_std" >&2
    VASP_EXE="/opt/vasp.6.6.0/$ARCH/bin/vasp_std"
fi

# Host modules off, as in the project's own VASP script. VASP and its MPI are
# the container's, so a failure here is not fatal; set -u is paused for Lmod.
if command -v module > /dev/null; then set +u; module purge || true; set -u; fi
# One node, so Intel MPI starts its ranks by fork. Its default under Slurm is
# srun, which the container does not have ("unable to run bstrap_proxy",
# job 57844706).
export I_MPI_HYDRA_BOOTSTRAP=fork
if ! singularity exec --bind /rds:/rds "$CONTAINER_PATH" mpirun -n "${SLURM_NTASKS}" "$VASP_EXE" > vasp.out 2>&1; then
    echo "VASP failed in $DIR; the end of its vasp.out:" >&2
    grep -v '^ *1$' vasp.out | tail -n 25 >&2  # without the ranks' padding lines
    exit 1
fi
echo "VASP done: $(date)"
