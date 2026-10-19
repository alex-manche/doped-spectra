#!/bin/bash
# The NFPP XRD samples (README.md): the defects files, then spec xrd sample
# for each dopant and limit. One core; reads michael_archive, writes here.
#SBATCH --job-name=nfpp-xrd
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --time=01:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from this folder}"
PY=/rds/homes/m/manchea/miniconda3/envs/toolbox/bin/python
SPEC=/rds/homes/m/manchea/miniconda3/envs/toolbox/bin/spec
P=/rds/projects/s/scanlodo-nexgenna
"$PY" make_defects.py
for dopant in Ti Nb Mo; do
    for limit in reducing oxidising; do
        echo "######## $dopant, $limit"
        "$SPEC" xrd sample \
            --bulk-structure bulk_cell.vasp \
            --bulk-supercell "$P/michael_archive/pyrophosphate/Host/bulk_supercell_v66" \
            --defects "defects_${dopant}_${limit}.yaml" \
            --elastic-tensor ../2026-10-19_nfpp_elastic/elastic_tensor.json \
            --allow-charged \
            --output-dir "out/${dopant}_${limit}" || echo "FAILED: $dopant, $limit"
    done
done
