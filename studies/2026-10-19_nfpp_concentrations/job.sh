#!/bin/bash
# Read the NFPP doped thermodynamics on a compute node: the login node's
# memory limit killed it there. One core, read-only on michael_archive.
#SBATCH --job-name=nfpp-conc
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --time=01:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from this folder}"
/rds/homes/m/manchea/miniconda3/envs/toolbox/bin/python concentrations.py
