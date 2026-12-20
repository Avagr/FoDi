#!/bin/bash

# The account is read from SBATCH_ACCOUNT, the W&B project and entity from WANDB_PROJECT and
# WANDB_ENTITY; for mail notifications pass --mail-user to sbatch
#SBATCH -J sft8b
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=288
#SBATCH --mem=0
#SBATCH --gres=gpu:4
#SBATCH --partition=booster
#SBATCH --output=logs/sft_%j.out
#SBATCH --error=logs/sft_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --time=0-12:00:00


scontrol show job $SLURM_JOB_ID
echo $SLURM_STEPID
pwd

# Random rendezvous port from 61000-65535: no registered services there and it lies above the
# Linux default ephemeral range (32768-60999), so only another job on this node can hold it.
while :; do
    RDZV_PORT=$(shuf -i 61000-65535 -n 1)
    ss -ltn "sport = :$RDZV_PORT" | grep -q LISTEN || break
done
echo "rdzv port: $RDZV_PORT"

wandb offline && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 MASTER_ADDR=localhost MASTER_PORT=29500  torchrun --rdzv_endpoint=127.0.0.1:$RDZV_PORT --nproc-per-node=4 launch_scripts/sft.py models/Molmo2-8B-SFT "${2-v5}" --wandb.name="$1" --wandb.project="${WANDB_PROJECT:?}" --wandb.entity="${WANDB_ENTITY:?}" --save_folder=results/"$1" --max_duration=1000 --noise_type="${3-complementary}" --diffusion.visual_amplification="${4-1}" --label_sources=visual_loss_8b --device_batch_size=4 --diffusion.attention_bias_type=flex --diffusion.visual_independent_copies=true --stop_at="${5-500}"
