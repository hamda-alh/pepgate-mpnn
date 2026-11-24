#!/bin/bash
#SBATCH --job-name=pepgate-A-base
#SBATCH --account=bjvz-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=results/mpnn/A_base_seed42_%j.out

set -e

cd /u/halhosani1/pepgate-mpnn

echo "Node: $(hostname)"
echo "Python: $(which python)"
nvidia-smi

python -u scripts/run_mpnn.py --seed 42
