#!/bin/bash
# One reference compound per array task, line N of dirs.txt: a relaxation (ISIF 3,
# two passes) then the XPS static on the relaxed cell, at NFPP's defect settings
# (README.md). Prepared, not submitted: run.sh submits it, pilot first.
#   sbatch --array=1 job.sh          # the pilot (MoO2)
#   sbatch --array=2-10 job.sh        # the rest, after the pilot is read
# A run that reaches NELM exits 1 here (VASP itself exits 0); the checks are
# refcheck.py's, on VASP's own files.
#SBATCH --job-name=nfpp-refox
#SBATCH --nodes=1
#SBATCH --ntasks=32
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

: "${SLURM_ARRAY_TASK_ID:?submit as an array: sbatch --array=1 job.sh}"
DIRS_FILE="${1:-dirs.txt}"
[[ -s "$DIRS_FILE" ]] || { echo "no $DIRS_FILE: run prepare.py first" >&2; exit 2; }
RUN="$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$DIRS_FILE")"
[[ -n "$RUN" && -d "$RUN/relax" ]] || { echo "no run directory on line $SLURM_ARRAY_TASK_ID of $DIRS_FILE" >&2; exit 2; }
NAME="$(basename "$RUN")"
# Whatever happens, the scratch POTCAR copies and charge/wave files do not stay.
trap 'rm -f "$RUN"/relax/{CHG,CHGCAR,WAVECAR,POTCAR} "$RUN"/xps/{CHG,CHGCAR,WAVECAR,POTCAR}' EXIT
PYTHON="${SPEC_PYTHON:-/rds/homes/m/manchea/miniconda3/envs/toolbox/bin/python}"
REPO="$(cd ../.. && pwd)"

# Finished runs are skipped, never overwritten (VASP writes vasprun.xml as it starts, so only
# "General timing" in OUTCAR means finished). Converged: nothing to do. Not converged: stop,
# and leave the decision to a person, who must move the directory away to rerun it.
if [[ -f "$RUN/relax/.relax_done" ]] && grep -qs "General timing" "$RUN/xps/OUTCAR"; then
    if "$PYTHON" refcheck.py static "$RUN/xps" > /dev/null; then
        echo "$NAME has finished and converged; not overwriting" >&2; exit 0
    fi
    echo "$NAME's XPS static has finished but did NOT converge; not overwriting. Move $RUN/xps away to rerun." >&2; exit 1
fi

# The VASP 6.6.0 container the rest of this project's runs use.
CONTAINER_PATH="${CONTAINER_PATH:-/rds/projects/s/scanlodo-nexgenna/containers/fornax_oneapi_6.6.0.sif}"
[[ -f "$CONTAINER_PATH" ]] || { echo "no container at $CONTAINER_PATH" >&2; exit 2; }

# docs/pitfalls.md, "Known issues": every ISPIN = 1 run on this 6.6.0 build has a
# wrong total energy. These are ISPIN = 2 by construction; refuse one that is not.
grep -q "ISPIN = 2" "$RUN/relax/INCAR" || { echo "$RUN/relax/INCAR is not ISPIN = 2" >&2; exit 2; }
[[ -s "$RUN/POTCAR" ]] || { echo "$RUN has no POTCAR: run prepare.py" >&2; exit 2; }

# POTCAR: species in the POSCAR's order, and only NFPP's production set (Fe, not
# Fe_pv: Fe_pv 02Aug2007 is the bulk/DFPT family, a different pseudopotential),
# plus Li_sv, which NFPP has no counterpart for. Dates included.
SPECIES="$(sed -n 6p "$RUN/relax/POSCAR" | xargs)"
TITLES="$(grep TITEL "$RUN/POTCAR" | awk '{print $4}' | sed 's/_.*//' | xargs)"
[[ "$SPECIES" == "$TITLES" ]] || { echo "POTCAR species ($TITLES) do not match POSCAR ($SPECIES)" >&2; exit 2; }
while read -r titel; do
    case "$titel" in
        "PAW_PBE Na_pv 19Sep2006"|"PAW_PBE O 08Apr2002"|"PAW_PBE P 06Sep2000"|"PAW_PBE Fe 06Sep2000") ;;
        "PAW_PBE Ti_sv 26Sep2005"|"PAW_PBE Nb_sv 25May2007"|"PAW_PBE Mo_sv 02Feb2006"|"PAW_PBE Li_sv 10Sep2004") ;;
        *) echo "POTCAR has $titel, which is not NFPP's production set" >&2; exit 2 ;;
    esac
done < <(grep TITEL "$RUN/POTCAR" | awk '{print $3, $4, $5}')
grep TITEL "$RUN/POTCAR" | sed "s|^|$NAME: |"  # which POTCARs, in the Slurm log

# Host modules off, as in the project's own VASP scripts (set -u paused for Lmod).
if command -v module > /dev/null; then set +u; module purge || true; set -u; fi
# One node: Intel MPI starts its ranks by fork (under Slurm it would try srun, which
# the container has no bstrap_proxy for).
export I_MPI_HYDRA_BOOTSTRAP=fork
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# No pipe: under pipefail, grep -q can stop lscpu with SIGPIPE and pick avx2.
if [[ "$(lscpu)" == *avx512* ]]; then ARCH=avx512; else ARCH=avx2; fi
# k-point meshes, so vasp_std (vasp_gam is Gamma-only).
VASP_EXE="/opt/vasp.6.6.0/$ARCH/bin/vasp_std"
singularity exec --bind /rds:/rds "$CONTAINER_PATH" test -x "$VASP_EXE" || { echo "no $VASP_EXE in the container" >&2; exit 2; }

finished() { grep -qs "General timing" "$1/OUTCAR"; }

# VASP in directory $1, tier-1's retry: ALGO = All from scratch stops now and then
# at its first CG step ("EDWAV: internal error, the gradient is not orthogonal");
# again with more initial Davidson steps (NELMDL), which changes the path, not the state.
run_vasp() {
    local dir="$1" attempt nelmdl
    for attempt in 1 2 3; do
        if (cd "$dir" && singularity exec --bind /rds:/rds "$CONTAINER_PATH" \
                mpirun -n "${SLURM_NTASKS}" "$VASP_EXE" > vasp.out 2>&1); then
            return 0
        fi
        if [[ $attempt -lt 3 ]] && grep -q "EDWAV: internal error, the gradient is not orthogonal" "$dir/vasp.out"; then
            mv "$dir/vasp.out" "$dir/vasp.out.edwav$attempt"
            nelmdl=$(( -5 - 3 * attempt ))
            sed -i '/^ *NELMDL *=/d' "$dir/INCAR"
            echo "NELMDL = $nelmdl" >> "$dir/INCAR"
            echo "$NAME: EDWAV stop in $dir (attempt $attempt); again with NELMDL = $nelmdl" >&2
            continue
        fi
        echo "VASP failed in $dir; the end of its vasp.out:" >&2
        grep -v '^ *1$' "$dir/vasp.out" | tail -n 25 >&2
        exit 1
    done
}

# ---- 1. the relaxation: ISIF 3 twice, the second from the first's CONTCAR (a
# fresh basis set for the cell the first one ended in: the Pulay-stress restart).
REL="$RUN/relax"
if [[ -f "$REL/.relax_done" ]]; then
    echo "$NAME: relaxation done already; not repeating" >&2
else
    for pass in 1 2; do
        [[ -f "$REL/.pass${pass}_done" ]] && continue
        cp "$RUN/POTCAR" "$REL/POTCAR"
        run_vasp "$REL"
        # SCF converged at every ionic step, and the ionic loop's own verdict.
        if ! "$PYTHON" refcheck.py relax "$REL"; then
            if [[ $pass -eq 1 ]] && finished "$REL"; then
                echo "$NAME: pass 1 not converged (ionic steps ran out?); pass 2 continues from its CONTCAR" >&2
            else
                echo "$NAME: relaxation pass $pass FAILED the check" >&2
                exit 1
            fi
        fi
        if [[ $pass -eq 1 ]]; then
            for f in INCAR OUTCAR OSZICAR vasp.out vasprun.xml XDATCAR; do [[ -e "$REL/$f" ]] && cp "$REL/$f" "$REL/$f.pass1"; done
            cp "$REL/POSCAR" "$REL/POSCAR.start"
            cp "$REL/CONTCAR" "$REL/POSCAR"
            cp "$REL/CONTCAR" "$REL/CONTCAR.pass1"
            rm -f "$REL/OUTCAR" "$REL/vasprun.xml"
        fi
        touch "$REL/.pass${pass}_done"
    done
    "$PYTHON" refcheck.py relax "$REL" || { echo "$NAME: relaxation NOT converged" >&2; exit 1; }
    touch "$REL/.relax_done"
fi

# ---- 2. the XPS static on the relaxed cell, ICORELEVEL = 1 (initial state), NFPP's
# recipe: ALGO = All, EDIFF 1e-6, SIGMA 0.05, NELM 500, from scratch.
XPS="$RUN/xps"
if [[ -d "$XPS" ]] && finished "$XPS"; then
    echo "$NAME: the XPS static has finished; not overwriting" >&2
else
    [[ -d "$XPS" ]] || (cd "$HERE" && PYTHONPATH="$REPO" "$PYTHON" make_xps.py "$RUN")
    grep -q "ISPIN = 2" "$XPS/INCAR" || { echo "$XPS/INCAR is not ISPIN = 2" >&2; exit 2; }
    cp "$RUN/POTCAR" "$XPS/POTCAR"
    run_vasp "$XPS"
fi
"$PYTHON" refcheck.py static "$XPS" || { echo "$NAME: XPS static NOT converged" >&2; exit 1; }

# The POTCAR copies and the charge/wave files are not needed once the run is done;
# the OUTCAR echoes the TITELs, which is what the reference-settings check reads.
rm -f "$RUN/POTCAR" "$REL/POTCAR" "$XPS/POTCAR" "$REL"/CHG "$REL"/CHGCAR "$REL"/WAVECAR "$XPS"/CHG "$XPS"/CHGCAR "$XPS"/WAVECAR
echo "$NAME done: $(date)"
