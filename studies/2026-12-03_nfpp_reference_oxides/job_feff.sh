#!/bin/bash
# FEFF10 XANES at the K edge of the cation, one compound per array task (line N of
# dirs.txt, as job.sh): the task writes its FEFF folders from the RELAXED cell
# (make_feff.py: 'spec xanes setup' with the package's defaults, as the NFPP
# campaign did) and runs every inequivalent absorber site with the campaign's
# examples/feff_bluebear_submit.sh, FEFF10 from the group's container, one core.
# Prepared, not submitted: run.sh's last stage submits it (README.md).
#   sbatch --array=1-10 job_feff.sh
#SBATCH --job-name=nfpp-refox-feff
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --constraint=icelake
# 4 GB a core: a Na K EXAFS site of a 208-atom cell was killed by the kernel at 1 GB
# (examples/feff_bluebear_submit.sh); XANES of these small cells needs far less.
#SBATCH --mem-per-cpu=4G
#SBATCH --time=06:00:00
#SBATCH --qos=bbdefault
#SBATCH --account=scanlodo-nexgenna

set -euo pipefail
HERE="$(pwd -P)"
case "$HERE" in
    */studies/*) ;;
    *) echo "refusing to run outside studies/: $HERE" >&2; exit 2 ;;
esac
: "${SLURM_ARRAY_TASK_ID:?submit as an array: sbatch --array=1-10 job_feff.sh}"
RUN="$(sed -n "${SLURM_ARRAY_TASK_ID}p" dirs.txt)"
[[ -n "$RUN" && -d "$RUN/relax" ]] || { echo "no run directory on line $SLURM_ARRAY_TASK_ID of dirs.txt" >&2; exit 2; }
NAME="$(basename "$RUN")"
[[ -f "$RUN/relax/.relax_done" ]] || { echo "$NAME: the relaxation is not done (no $RUN/relax/.relax_done)" >&2; exit 2; }
PYTHON="${SPEC_PYTHON:-/rds/homes/m/manchea/miniconda3/envs/toolbox/bin/python}"

PYTHONPATH="$(cd ../.. && pwd)" "$PYTHON" make_feff.py --only "$NAME"

# The campaign's own fix for FEFF's "Bad counts found repeatedly" (the dopant's 4p
# dropping out of the valence window after Broyden's first step; ../2026-10-23_nfpp_xas
# README, "Result: the 22 bad-counts sites"): linear mixing before Broyden. It left
# every converged XANES spectrum unchanged there (max |dmu| 0.0002, three controls).
# Tried only on a site that failed that way, and recorded beside its feff.inp.
FIX_CARD="SCF 4.5 0 100 0.1 20"
overall=0
for DIR in feff/"$NAME"/*/; do
    DIR="${DIR%/}"
    status=0
    bash ../../examples/feff_bluebear_submit.sh "$DIR" || status=$?
    if [[ $status -ne 0 ]]; then
        fixed=0
        for site in "$DIR"/site-*/; do
            site="${site%/}"
            [[ -f "$site/xmu.dat" ]] && continue
            if grep -q "Bad counts found repeatedly" "$site/feff.log" 2>/dev/null; then
                old="$(grep -E '^SCF ' "$site/feff.inp")"
                cp "$site/feff.inp" "$site/feff.inp.before_scf_fix"
                sed -i "s|^SCF .*|$FIX_CARD|" "$site/feff.inp"
                mv "$site/feff.log" "$site/feff.log.bad_counts"
                printf 'site: %s\nold_card: "%s"\nnew_card: "%s"\nwhy: FEFF stopped on "Bad counts found repeatedly"; the campaign fix, linear mixing before Broyden\njob: %s_%s\n' \
                    "$site" "$old" "$FIX_CARD" "${SLURM_ARRAY_JOB_ID:-?}" "${SLURM_ARRAY_TASK_ID}" > "$site/scf_override.yaml"
                fixed=1
            fi
        done
        if [[ $fixed -eq 1 ]]; then
            echo "$DIR: bad counts on some sites; again with '$FIX_CARD' on those" >&2
            status=0
            bash ../../examples/feff_bluebear_submit.sh "$DIR" || status=$?
        fi
    fi
    [[ $status -eq 0 ]] || overall=1
done
exit "$overall"
