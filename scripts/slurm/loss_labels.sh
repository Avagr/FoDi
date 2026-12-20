#!/bin/bash

# For mail notifications pass --mail-user to sbatch
#SBATCH -J preproc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --gres=gpu:2
#SBATCH --partition=a100-galvani
#SBATCH --output=logs/preproc_%j.out
#SBATCH --error=logs/preproc_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --time=1-00:00:00

scontrol show job $SLURM_JOB_ID
pwd

# Random rendezvous port from 61000-65535: no registered services there and it lies above the
# Linux default ephemeral range (32768-60999), so only another job on this node can hold it.
while :; do
    RDZV_PORT=$(shuf -i 61000-65535 -n 1)
    ss -ltn "sport = :$RDZV_PORT" | grep -q LISTEN || break
done
echo "rdzv port: $RDZV_PORT"

OMP_NUM_THREADS=8 torchrun --rdzv_endpoint=localhost:$RDZV_PORT --nproc-per-node=2 scripts/build_visual_loss_store.py --dataset cosyn_document --checkpoint models/Molmo2-4B-SFT  --batch_size 16 --ce_chunk 2048  --num_workers 8 --checkpoint_every 1000 --resume