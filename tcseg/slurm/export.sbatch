#!/bin/bash
#SBATCH --job-name=tcseg-export
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/home/amrithap/eecs542/logs/%x-%j.out

# usage: sbatch slurm/export.sbatch SPLIT RUN_NAME [RUN_NAME ...]
#   e.g. sbatch slurm/export.sbatch test random_unet_s0 random_segformer_s0
# writes ~/eecs542/logs/predictions_<SPLIT>/<run>/  (home, not scratch)
set -euo pipefail
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
RUNS=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/amrithap/data/runs
split=$1; shift
cd ~/eecs542/tcseg
export PYTHONPATH=$PWD:$PWD/scripts
for r in "$@"; do
  ~/miniforge3/envs/tcseg/bin/python scripts/export_predictions.py \
      --run $RUNS/$r --out ~/eecs542/logs/predictions_$split --split $split
done
