#!/bin/bash
# What runs on the login node, in stages: each call does the next one and says so.
# The user approves each call. Light work only: prepare.py is text and file copies;
# every pymatgen/package step runs inside the jobs.
#
#   call 1: prepare.py, then the PILOT: array task 1 = MoO2 (relaxation + XPS static)
#   call 2: refused until the pilot's XPS static has finished and passed refcheck.py;
#           then the rest of the default batch, tasks 2-10
#   call 3: refused until tasks 1-10 have relaxed; then FEFF K edges, tasks 1-10
#
# The optional task 11 (NbO2, 48 atoms) is not in any stage: sbatch job_big.sh.
set -euo pipefail
cd "$(dirname "$0")"
HERE="$(pwd -P)"
case "$HERE" in
    */studies/*) ;;
    *) echo "refusing to run outside studies/: $HERE" >&2; exit 2 ;;
esac
PYTHON="${SPEC_PYTHON:-/rds/homes/m/manchea/miniconda3/envs/toolbox/bin/python}"
mkdir -p runs
STAGE_FILE=runs/.stage

if [[ ! -f "$STAGE_FILE" ]]; then
    "$PYTHON" prepare.py
    PILOT="$(sbatch --parsable --array=1 job.sh)"
    echo "pilot $PILOT" > "$STAGE_FILE"
    echo "PILOT submitted: job $PILOT (array task 1, MoO2). Read it before calling run.sh again."
    exit 0
fi

read -r stage jobid < "$STAGE_FILE"
case "$stage" in
    pilot)
        [[ -f runs/MoO2/relax/.relax_done ]] || { echo "the pilot (job $jobid) has not relaxed MoO2 yet: not submitting the rest" >&2; exit 3; }
        "$PYTHON" refcheck.py static runs/MoO2/xps || { echo "the pilot's XPS static has not finished and converged: not submitting the rest" >&2; exit 3; }
        REST="$(sbatch --parsable --array=2-10 job.sh)"
        echo "rest $REST" > "$STAGE_FILE"
        echo "REST submitted: job $REST (array tasks 2-10)"
        ;;
    rest)
        for name in $("$PYTHON" -c "import refcommon as rc; print(' '.join(n for n, c in rc.compounds().items() if not c.get('optional')))"); do
            [[ -f "runs/$name/relax/.relax_done" ]] || { echo "$name has not relaxed yet (job $jobid): not submitting FEFF" >&2; exit 3; }
        done
        FEFF="$(sbatch --parsable --array=1-10 job_feff.sh)"
        echo "feff $FEFF" > "$STAGE_FILE"
        echo "FEFF submitted: job $FEFF (array tasks 1-10)"
        ;;
    *)
        echo "every stage has been submitted ($(cat "$STAGE_FILE")); NbO2's big cell is sbatch job_big.sh, parsing is sbatch parse.sh"
        ;;
esac
