#!/bin/bash
#SBATCH --job-name=extract-hidden
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%A_%a.log
#SBATCH --array=0-3
# Ajustar --partition / --qos según el clúster. Lanzar desde la raíz del repo:
#   sbatch slurm/extract_shards.sbatch
cd "$SLURM_SUBMIT_DIR"
python scripts/extract_hidden_states.py --n_sample 0 --shard "$SLURM_ARRAY_TASK_ID" --num_shards 4
