#!/bin/bash
# Parsing, on a compute node (never the login node): the pass-criterion checks of
# every finished compound (refcheck.py), the package's own XPS parse of each
# reference run, and the FEFF parse of each K edge. One core, no VASP.
#   sbatch parse.sh
# Writes results/<name>.json, results/<name>_xps.json, results/<name>_<El>_xanes.json
# and results/summary.yaml. A compound that has not finished is skipped and listed.
#SBATCH --job-name=nfpp-refox-parse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --constraint=icelake
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --qos=bbdefault
#SBATCH --account=scanlodo-nexgenna

set -uo pipefail
HERE="${SLURM_SUBMIT_DIR:?submit with sbatch from this folder}"
case "$HERE" in
    */studies/*) ;;
    *) echo "refusing to run outside studies/: $HERE" >&2; exit 2 ;;
esac
cd "$HERE"
export PYTHONPATH="$(cd ../.. && pwd)"
PYTHON=/rds/homes/m/manchea/miniconda3/envs/toolbox/bin/python
SPEC="$PYTHON -m doped_spectra.cli"
mkdir -p results
failed=0

while read -r name level; do
    run="runs/$name"
    [[ -d "$run/xps" ]] || { echo "$name: no XPS run yet; skipped"; continue; }
    "$PYTHON" refcheck.py summary "$run" "results/$name.json" || failed=1
    # The package's parse of the reference run, the same call the sample sum makes.
    if grep -qs "General timing" "$run/xps/OUTCAR"; then
        $SPEC xps parse --dir "$run/xps" --levels "$level" --output "results/${name}_xps.json" \
            > "results/${name}_xps.log" 2>&1 || { echo "$name: xps parse failed, see results/${name}_xps.log"; failed=1; }
    fi
    for feff in feff/"$name"/*/; do
        [[ -d "$feff" ]] || continue
        el="$(basename "$feff")"
        if ls "$feff"/site-*/xmu.dat > /dev/null 2>&1; then
            $SPEC xanes parse --dir "${feff%/}" --output "results/${name}_${el}_xanes.json" \
                > "results/${name}_${el}_xanes.log" 2>&1 || { echo "$name/$el: xanes parse failed, see results/${name}_${el}_xanes.log"; failed=1; }
        else
            echo "$name/$el: no FEFF output yet; skipped"
        fi
    done
done < <("$PYTHON" -c "import refcommon as rc; [print(n, c['xps']['level']) for n, c in rc.compounds().items()]")

"$PYTHON" summarise.py > results/summary.yaml || failed=1
echo "done: $(date) (failed=$failed)"
exit "$failed"
