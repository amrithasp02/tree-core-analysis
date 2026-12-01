#!/bin/bash
#SBATCH --job-name=tcseg-diag-rings
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/home/amrithap/eecs542/logs/%x-%j.out

# usage: sbatch slurm/diagnose_rings.sbatch FOCUS_CORE RUN_NAME [RUN_NAME ...]
#   writes ~/eecs542/logs/diagnose_rings/  (home, not scratch); override with DIAG_OUT=...
#   extra script flags via DIAG_ARGS, e.g. DIAG_ARGS="--sets val" (keep test untouched)
set -euo pipefail
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
RUNS=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/amrithap/data/runs
focus=$1; shift
cd ~/eecs542/tcseg
export PYTHONPATH=$PWD:$PWD/scripts
~/miniforge3/envs/tcseg/bin/python scripts/diagnose_rings.py --focus $focus \
    --runs $(printf "$RUNS/%s " "$@") --out ${DIAG_OUT:-~/eecs542/logs/diagnose_rings} ${DIAG_ARGS:-}
