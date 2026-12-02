#!/bin/bash
#SBATCH --job-name=fasttext-baseline
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x_%A_%a.log
# Ajustar --partition / --qos según el clúster. Lanzar desde la raíz del repo:
#   sbatch slurm/fasttext.sbatch
cd "$SLURM_SUBMIT_DIR"
python scripts/train_fasttext_baseline.py
