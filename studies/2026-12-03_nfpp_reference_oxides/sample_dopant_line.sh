#!/bin/bash
# PR #73's route: each NFPP dopant's core level on a shift scale against each
# reference compound of its element, at identical settings (the settings check
# refuses another functional, U, ENCUT, POTCAR TITEL or XPS method).
#   sbatch sample_dopant_line.sh                 # --reference-alignment 0
#   C_REF=1.2 sbatch sample_dopant_line.sh      # another C_ref (README.md: what C_ref is)
# Optional: REF_BE_<name>=eV (a measured binding energy of the reference, for
# absolute values), e.g. REF_BE_MoO3=... : none is assumed here.
# Needs the references' XPS statics finished (run.sh's rest stage) and the code of
# PR #73 in the clone this folder is in. Output: results/dopant_line/.
#SBATCH --job-name=nfpp-refox-shift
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
TIER1=/rds/projects/s/scanlodo-nexgenna/doped-spectra-nfpp/claude_runs/2026-10-23_nfpp_tier1
C_REF="${C_REF:-0}"
mkdir -p results/dopant_line
"$PYTHON" make_dopant_defects.py || exit 1
failed=0
# dopant, level, the references of that element
while read -r dopant level refs; do
    for limit in oxidising reducing; do
        for ref in $refs; do
            [[ -d "runs/$ref/xps" ]] && grep -qs "General timing" "runs/$ref/xps/OUTCAR" || { echo "$ref: XPS static not finished; skipped"; continue; }
            be_var="REF_BE_$ref"; extra=()
            [[ -n "${!be_var:-}" ]] && extra=(--reference-be "${!be_var}")
            out="results/dopant_line/${dopant}_${level}_vs_${ref}_${limit}"
            $SPEC sample --technique xps --dopant-line "$dopant" --level "$level" --linewidth 1.0 --radius 6 \
                --reference-compound "runs/$ref/xps" --reference-alignment "$C_REF" ${extra[@]+"${extra[@]}"} \
                --bulk "$TIER1/runs/xps/bulk" --defects "results/dopant_defects_${dopant}_${limit}.yaml" \
                --output-dir "$out" > "$out.log" 2>&1 || { echo "$dopant vs $ref ($limit) failed, see $out.log"; failed=1; }
        done
    done
done <<'LIST'
Mo 3d MoO2 MoO3 Mo2PO43 LiMoO2
Ti 2p TiO2_rutile Ti2O3
Nb 3d NbO2 Nb2O5_B NbO2_I41a
LIST
echo "done: $(date) (C_ref = $C_REF; failed=$failed)"
exit "$failed"
