#!/bin/bash
#SBATCH --job-name=merge-shards
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%A_%a.log
# Ajustar --partition / --qos según el clúster. Lanzar desde la raíz del repo:
#   sbatch slurm/merge_shards.sbatch
cd "$SLURM_SUBMIT_DIR"
python scripts/merge_shards.py
