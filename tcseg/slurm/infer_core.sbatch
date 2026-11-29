#!/bin/bash
#SBATCH --job-name=tcseg-infer-core
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/amrithap/eecs542/logs/%x-%j.out

# usage: sbatch slurm/infer_core.sbatch CORE RUN_NAME [RUN_NAME ...]
#   writes ~/eecs542/logs/full_core/  (home, not scratch). Extra script flags via env INFER_ARGS,
#   e.g. sbatch --export=ALL,INFER_ARGS=--no-shade slurm/infer_core.sbatch CORE RUN ... CPU is enough for one core;
#   submit with --partition=spgpu --gres=gpu:1 for many cores.
set -euo pipefail
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
RUNS=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/amrithap/data/runs
core=$1; shift
cd ~/eecs542/tcseg
export PYTHONPATH=$PWD:$PWD/scripts
~/miniforge3/envs/tcseg/bin/python scripts/infer_core.py --core $core \
    --runs $(printf "$RUNS/%s " "$@") --out ~/eecs542/logs/full_core ${INFER_ARGS:-}
