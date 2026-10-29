#!/bin/bash
# Build GPUMD's nep, gpumd and gpumd_replica on BlueBEAR: sbatch build.sh
# Prepared, not submitted. README.md says why it is a GPU job and not a
# login-node build, and what to do when a module name has moved on.
#SBATCH --job-name=gpumd-build
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --qos=bbgpu
#SBATCH --gres=gpu:a100_80:1
#SBATCH --time=01:00:00
#SBATCH --account=scanlodo-nexgenna

set -euo pipefail

HERE="$(pwd -P)"
case "$HERE" in
    */studies/*) ;;
    *) echo "refusing to run outside studies/: $HERE" >&2; exit 2 ;;
esac

# Where the build lands. Not $HOME: the home quota is too small, as it was for
# the MACE model cache. /rds/projects/s/scanlodo-nexgenna/software already
# exists and is where this kind of thing belongs. Override with GPUMD_PREFIX;
# sbatch may not pass the login shell's exports on, so it defaults here rather
# than relying on the environment (the POTCAR_SOURCE lesson, job 57840336).
GPUMD_PREFIX="${GPUMD_PREFIX:-/rds/projects/s/scanlodo-nexgenna/software}"
GPUMD_DIR="$GPUMD_PREFIX/GPUMD"
# A100-80 and A30, the GPUs on BlueBEAR's icelake nodes, are both GA100:
# compute capability 8.0. The makefile's own default is sm_60, and CUDA_ARCH is
# a plain `=` assignment, so make's command line overrides it without editing
# the file.
CUDA_ARCH="${CUDA_ARCH:--arch=sm_80}"

# ---------------------------------------------------------------------------
# CUDA, from BEAR's own modules
# ---------------------------------------------------------------------------
# Lmod's functions are not -u clean, so pause it around every module call, as
# the project's VASP job.sh does. Unlike there, a failure here IS fatal: nvcc
# is the compiler, not an optional host module.
command -v module > /dev/null 2>&1 || {
    echo "no 'module' command: this script builds against BEAR's own CUDA modules and" >&2
    echo "is meant to run on BlueBEAR, through sbatch, from a studies/ folder." >&2
    exit 2
}

set +u
module purge
loaded=""
if [[ -n "${CUDA_MODULE:-}" ]]; then
    # An exact pair given by hand: "bear-apps/2025b CUDA/12.9.1". Tried on its
    # own, so a typo is an error here rather than a silent fall-back to another
    # CUDA version than the one asked for.
    if module load $CUDA_MODULE > /dev/null 2>&1; then
        loaded="$CUDA_MODULE"
    else
        set -u
        echo "CUDA_MODULE=$CUDA_MODULE could not be loaded" >&2
        exit 2
    fi
else
    # Pairs known to exist on BEAR Apps, newest first. If none of them do, the
    # error below says how to find the current name rather than guessing again.
    for pair in "2025b CUDA/12.9.1" "2024a CUDA/12.6.0" "2023a CUDA/12.6.0" "2022a CUDA/11.7.0"; do
        set -- $pair
        if module load "bear-apps/$1" > /dev/null 2>&1 && module load "$2" > /dev/null 2>&1; then
            loaded="bear-apps/$1 $2"
            break
        fi
        module purge
    done
fi
set -u

if [[ -z "$loaded" ]] || ! command -v nvcc > /dev/null; then
    cat >&2 <<'MSG'
no CUDA module with nvcc could be loaded. Find the current name with

    module purge && module avail bear-apps
    module load bear-apps/2025b && module avail CUDA

and rerun with the pair that exists, e.g.

    sbatch --export=ALL,CUDA_MODULE="bear-apps/2025b CUDA/12.9.1" build.sh
MSG
    exit 2
fi
echo "CUDA module: $loaded"
nvcc --version | tail -2

# ---------------------------------------------------------------------------
# Source
# ---------------------------------------------------------------------------
mkdir -p "$GPUMD_PREFIX"
if [[ -d "$GPUMD_DIR/.git" ]]; then
    echo "updating $GPUMD_DIR"
    git -C "$GPUMD_DIR" pull --ff-only
else
    echo "cloning GPUMD into $GPUMD_DIR"
    git clone --depth 1 https://github.com/brucefan1983/GPUMD.git "$GPUMD_DIR"
fi
# Which commit built these binaries: the provenance a manifest will record
# next to a model's hash.
git -C "$GPUMD_DIR" log -1 --format='GPUMD commit %H (%ad)' --date=short | tee "$HERE/gpumd_commit.txt"

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
cd "$GPUMD_DIR/src"
make -j "${SLURM_CPUS_PER_TASK:-8}" CUDA_ARCH="$CUDA_ARCH" 2>&1 | tail -20

for binary in nep gpumd gpumd_replica; do
    [[ -x "$GPUMD_DIR/src/$binary" ]] || { echo "make finished but there is no $binary" >&2; exit 1; }
done
echo "built: $(cd "$GPUMD_DIR/src" && ls -l nep gpumd gpumd_replica | awk '{print $9}' | xargs)"

# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
# Both binaries are run with no input at all, in an empty directory. The point
# is not that they succeed -- they must not, there is nothing to read -- but
# *how* they fail: a complaint about a missing nep.in or run.in means CUDA
# initialised and the libraries resolved, which is the only thing a build can
# be asked to prove without a real training set. A CUDA or shared-library
# error is a failed build wearing a successful make.
SMOKE="$(mktemp -d)"
trap 'rm -rf "$SMOKE"' EXIT
for binary in nep gpumd; do
    output="$(cd "$SMOKE" && "$GPUMD_DIR/src/$binary" 2>&1 || true)"
    case "$output" in
        *"error while loading shared libraries"*|*"CUDA"[Ee]"rror"*|*"no CUDA-capable device"*)
            echo "$binary does not run on this node:" >&2
            echo "$output" | head -5 >&2
            exit 1 ;;
    esac
    echo "$binary runs (first line of its complaint: $(echo "$output" | head -1))"
done

cat <<MSG

Done. Point calorine at them -- these are the variable names calorine itself
reads (calorine/env.py), so nothing else needs configuring:

    export CALORINE_NEP_COMMAND=$GPUMD_DIR/src/nep
    export CALORINE_GPUMD_COMMAND=$GPUMD_DIR/src/gpumd

Then 'spec info' should show both as [OK]. Add the two lines to the activate
script of the environment that runs spec on BlueBEAR
(/rds/homes/m/manchea/miniconda3/envs/toolbox) to make it stick.
MSG
