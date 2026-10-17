#!/bin/bash
# Fine-tune MACE-MPA-0 on the v_Cd(0) training set, on one A100: sbatch finetune.sh
# Prepared, not submitted. Needs data/ from 'spec ir mlip-data', MACE_ENV and
# FOUNDATION_MODEL (README.md). The QoS and GPU lines are BlueBEAR's for its
# A100-80GB nodes (docs.bear.bham.ac.uk/bluebear/bbgpu, which recommends at
# most 18 cores per GPU); set the account to a project with GPU access.
#SBATCH --job-name=vcd0-mace
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --qos=bbgpu
#SBATCH --gres=gpu:a100_80:1
#SBATCH --time=04:00:00
# #SBATCH --account=<a project with GPU access>

set -euo pipefail

HERE="$(pwd -P)"
case "$HERE" in
    */studies/*) ;;
    *) echo "refusing to run outside studies/: $HERE" >&2; exit 2 ;;
esac

: "${MACE_ENV:?set MACE_ENV to the activate script of a Python environment with doped-spectra[mlip]}"
: "${FOUNDATION_MODEL:?set FOUNDATION_MODEL to the MACE-MPA-0 medium checkpoint, downloaded on a login node (README.md)}"
[[ -f data/train.xyz && -f data/test.xyz ]] || { echo "no data/train.xyz and data/test.xyz: run spec ir mlip-data first" >&2; exit 2; }
[[ -e vCd0_0.model ]] && { echo "vCd0_0.model exists; not overwriting" >&2; exit 0; }

# shellcheck disable=SC1090
source "$MACE_ENV"

# The flags of the MACE documentation's fine-tuning example, with
# Turiansky et al.'s choices: lr 0.001, batch size 1, float64, forces
# weighted 10x the energy, up to 500 epochs, stress weight 0 (README.md).
mace_run_train --name=vCd0_0 --foundation_model="$FOUNDATION_MODEL" --multiheads_finetuning=False \
    --train_file=data/train.xyz --valid_fraction=0.1 --test_file=data/test.xyz \
    --energy_key=REF_energy --forces_key=REF_forces --stress_key=REF_stress \
    --energy_weight=1.0 --forces_weight=10.0 --stress_weight=0.0 --E0s=estimated \
    --lr=0.001 --weight_decay=0.0 --scaling=rms_forces_scaling --batch_size=1 \
    --max_num_epochs=500 --ema --ema_decay=0.999 --amsgrad --clip_grad=1.0 \
    --default_dtype=float64 --device=cuda --seed=3 > finetune.log 2>&1

[[ -f vCd0_0.model ]] || { echo "no vCd0_0.model: finetune.log says where MACE saved the model" >&2; exit 1; }
# load_model reads the charge state and the training runs from here.
cp data/mlip_data_manifest.yaml vCd0_0.model.training.yaml
sha256sum vCd0_0.model "$FOUNDATION_MODEL" > vCd0_0.sha256
