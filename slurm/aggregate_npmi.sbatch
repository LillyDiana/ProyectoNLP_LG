#!/bin/bash
#SBATCH --job-name=aggregate-npmi
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.log
# Ajustar --partition / --qos según el clúster. Lanzar desde la raíz del repo:
#   sbatch slurm/aggregate_npmi.sbatch
cd "$SLURM_SUBMIT_DIR"
python scripts/aggregate_npmi_v2.py
