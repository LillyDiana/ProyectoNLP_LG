#!/bin/bash
#SBATCH --job-name=train-probe
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.log
# Ajustar --partition / --qos según el clúster. Lanzar desde la raíz del repo:
#   sbatch slurm/train_probe.sbatch
cd "$SLURM_SUBMIT_DIR"
python scripts/train_probe.py
