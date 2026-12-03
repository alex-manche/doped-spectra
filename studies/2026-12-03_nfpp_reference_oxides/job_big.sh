#!/bin/bash
# The optional task 11 (NbO2 in its real low-temperature I4_1/a structure, 48 atoms,
# ~600 core-h by estimate.py): the same job.sh with 72 ranks. Not part of the
# default batch; submit only on request (README.md):  sbatch job_big.sh
#SBATCH --job-name=nfpp-refox-big
#SBATCH --array=11
#SBATCH --nodes=1
#SBATCH --ntasks=72
#SBATCH --cpus-per-task=1
#SBATCH --constraint=icelake
#SBATCH --time=24:00:00
#SBATCH --qos=bbdefault
#SBATCH --account=scanlodo-nexgenna
exec bash job.sh
