#!/bin/bash
# One NFPP IR static per line of dirs.txt, as a Slurm array:
#   sbatch --array=1-$(wc -l < dirs.txt) job.sh
# Prepared, not submitted. Run prepare.py first (README.md): it writes
# dirs.txt as "<run dir><TAB><the relaxation to take the POTCAR from>".
#SBATCH --job-name=nfpp-irloc
#SBATCH --nodes=1
#SBATCH --ntasks=56
#SBATCH --cpus-per-task=1
#SBATCH --constraint=icelake
#SBATCH --time=24:00:00
#SBATCH --qos=bbdefault
#SBATCH --account=scanlodo-nexgenna

set -euo pipefail

HERE="$(pwd -P)"
case "$HERE" in
    */studies/*) ;;
    *) echo "refusing to run outside studies/: $HERE" >&2; exit 2 ;;
esac

: "${SLURM_ARRAY_TASK_ID:?submit as an array: sbatch --array=1-N job.sh}"
DIRS_FILE="${1:-dirs.txt}"
[[ -s "$DIRS_FILE" ]] || { echo "no $DIRS_FILE: run prepare.py first" >&2; exit 2; }

LINE="$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$DIRS_FILE")"
DIR="$(cut -f1 <<< "$LINE")"
POTCAR_SOURCE="$(cut -f2 <<< "$LINE")"
[[ -n "$DIR" && -d "$DIR" ]] || { echo "no run directory on line $SLURM_ARRAY_TASK_ID of $DIRS_FILE" >&2; exit 2; }
[[ -n "$POTCAR_SOURCE" && -s "$POTCAR_SOURCE" ]] || {
    echo "no POTCAR at '$POTCAR_SOURCE' (line $SLURM_ARRAY_TASK_ID): rerun prepare.py" >&2; exit 2; }
POTCAR_SOURCE="$(readlink -f "$POTCAR_SOURCE")"

# The VASP 6.6.0 container the rest of this project's runs use.
CONTAINER_PATH="${CONTAINER_PATH:-/rds/projects/s/scanlodo-nexgenna/containers/fornax_oneapi_6.6.0.sif}"
[[ -f "$CONTAINER_PATH" ]] || { echo "no container at $CONTAINER_PATH" >&2; exit 2; }

cd "$DIR"

# docs/pitfalls.md, "Known issues": on this 6.6.0 build every ISPIN = 1 run
# returns a wrong total energy. These INCARs are ISPIN = 2 as spec ir setup
# wrote them, and this refuses the one that is not rather than producing a
# number that looks fine.
grep -q "ISPIN = 2" INCAR || { echo "$DIR/INCAR is not ISPIN = 2" >&2; exit 2; }
# Finished runs only: VASP writes vasprun.xml as it starts, so a failed run has one too.
grep -qs "General timing" OUTCAR && { echo "$DIR has finished; not overwriting" >&2; exit 0; }

# The POTCAR was built by prepare.py from
# /rds/homes/m/manchea/POT/PBE/potpaw_PBE.54, once per dopant, checked
# variant by variant against the production relaxation's own, and stays on
# BlueBEAR (studies/.gitignore ignores */runs/). The 129 runs share those
# three files; this copies one in. The prepared runs had no POTCAR at all and
# their own job script's POTCAR branch has no else, so it fell through
# silently -- see README.md.
if [[ ! -s POTCAR ]]; then
    cp "$POTCAR_SOURCE" POTCAR
fi
SPECIES="$(sed -n 6p POSCAR | xargs)"
TITLES="$(grep TITEL POTCAR | awk '{print $4}' | sed 's/_.*//' | xargs)"
[[ "$SPECIES" == "$TITLES" ]] || {
    echo "POTCAR species ($TITLES) do not match POSCAR ($SPECIES)" >&2; exit 2; }
# NFPP's production set, as the relaxations use it: Fe, not Fe_pv. The bulk
# DFPT run uses Fe_pv and is a different pseudopotential set; mixing the two
# is what this check exists to stop.
while read -r titel; do
    case "$titel" in
        "PAW_PBE Na_pv 19Sep2006"|"PAW_PBE O 08Apr2002"|"PAW_PBE P 06Sep2000"|"PAW_PBE Fe 06Sep2000") ;;
        "PAW_PBE Ti_pv "*|"PAW_PBE Ti_sv "*|"PAW_PBE Nb_sv "*|"PAW_PBE Nb_pv "*|"PAW_PBE Mo_pv "*|"PAW_PBE Mo_sv "*) ;;
        *) echo "POTCAR has $titel, which is not NFPP's production set" >&2; exit 2 ;;
    esac
done < <(grep TITEL POTCAR | awk '{print $3, $4, $5}')
grep TITEL POTCAR | sed "s|^|$DIR: |"  # which POTCARs, in the Slurm log

# Host modules off, as in the project's own VASP scripts. VASP and its MPI are
# the container's, so a failure here is not fatal; set -u is paused for Lmod.
if command -v module > /dev/null; then set +u; module purge || true; set -u; fi
# One node, so Intel MPI starts its ranks by fork: under Slurm it would try
# srun, which the container has no bstrap_proxy for.
export I_MPI_HYDRA_BOOTSTRAP=fork
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# No pipe: under pipefail, grep -q can stop lscpu with SIGPIPE and pick avx2.
if [[ "$(lscpu)" == *avx512* ]]; then ARCH=avx512; else ARCH=avx2; fi
# Gamma-only, as both the displacements and the relaxations are, so vasp_gam
# is the right binary and gives the same answer as vasp_std more cheaply --
# it is what ir_manifest.yaml records this setup was written for.
VASP_EXE="/opt/vasp.6.6.0/$ARCH/bin/vasp_gam"
if ! singularity exec --bind /rds:/rds "$CONTAINER_PATH" test -x "$VASP_EXE"; then
    echo "no $VASP_EXE in the container; using vasp_std" >&2
    VASP_EXE="/opt/vasp.6.6.0/$ARCH/bin/vasp_std"
fi

singularity exec --bind /rds:/rds "$CONTAINER_PATH" \
    mpirun -n "${SLURM_NTASKS}" "$VASP_EXE"

grep -qs "General timing" OUTCAR || { echo "$DIR did not finish" >&2; exit 1; }
# The POTCAR stays on BlueBEAR; nothing else needs it once the run is done.
rm -f POTCAR CHG CHGCAR WAVECAR
