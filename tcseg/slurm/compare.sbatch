#!/bin/bash
#SBATCH --job-name=tcseg-compare
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/home/amrithap/eecs542/logs/%x-%j.out

# usage: sbatch slurm/compare.sbatch OUT_NAME RUN_NAME [RUN_NAME ...]
#   e.g. sbatch slurm/compare.sbatch compare_bakeoff random_unet_s0 random_segformer_s0
set -euo pipefail
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
RUNS=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/amrithap/data/runs
out=$1; shift
cd ~/eecs542/tcseg
export PYTHONPATH=$PWD
~/miniforge3/envs/tcseg/bin/python scripts/compare_runs.py \
    --runs $(printf "$RUNS/%s " "$@") --out ~/eecs542/logs/$out
