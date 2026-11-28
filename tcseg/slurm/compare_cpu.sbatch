#!/bin/bash
#SBATCH --job-name=tcseg-compare-cpu
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:15:00
#SBATCH --output=/home/amrithap/eecs542/logs/%x-%j.out

# usage (CPU, no GPU quota needed): sbatch slurm/compare_cpu.sbatch OUT_NAME RUN_NAME [RUN_NAME ...]
#   e.g. sbatch slurm/compare.sbatch compare_bakeoff random_unet_s0 random_segformer_s0
set -euo pipefail
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
RUNS=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/amrithap/data/runs
out=$1; shift
cd ~/eecs542/tcseg
export PYTHONPATH=$PWD
~/miniforge3/envs/tcseg/bin/python scripts/compare_runs.py \
    --runs $(printf "$RUNS/%s " "$@") --out ~/eecs542/logs/$out
