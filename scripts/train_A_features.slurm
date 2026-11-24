#!/bin/bash
#SBATCH --job-name=pepgate-A-features
#SBATCH --account=bjvz-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --array=0-2%1
#SBATCH --output=results/mpnn/A_features_%A_%a.out

set -euo pipefail

cd /u/halhosani1/pepgate-mpnn

# Select features for this array task
features=(descriptors fingerprints all)
feature="${features[$SLURM_ARRAY_TASK_ID]}"

# Python environment
PYTHON=/projects/bjvz/halhosani1/miniforge3/envs/pepgate-mpnn/bin/python

echo "Experiment: A"
echo "Features: $feature"
echo "Node: $(hostname)"
echo "Python: $PYTHON"

nvidia-smi

# Train the selected model
"$PYTHON" -u scripts/run_features.py \
    --features "$feature" \
    --seed 42
