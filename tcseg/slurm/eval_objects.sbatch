#!/bin/bash
#SBATCH --job-name=tcseg-eval-objects
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/jjaemin/tree-core-analysis/logs/%x-%j.out

# Object-level duct scores (any-overlap + one-to-one IoU + area ratio) with the shared October
# evaluator. CPU, so it never waits behind the GPU training queue.
# usage: sbatch slurm/eval_objects.sbatch SPLITS RUN_NAME [RUN_NAME ...] [-- extra eval_objects.py args]
#   e.g. sbatch slurm/eval_objects.sbatch val,test random_unet_s1 random_segformer_s1
#   writes ~/tree-core-analysis/logs/eval_objects/<split>/  (home, not scratch)
set -euo pipefail
export HF_HOME=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
RUNS=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin/data/runs
splits=$1; shift
runs=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do runs+=("$RUNS/$1"); shift; done
[ "${1:-}" = "--" ] && shift
cd ~/tree-core-analysis/tcseg
source slurm/_node_local.sh
nl_extract_processed || exit 2
export PYTHONPATH=$PWD:$PWD/scripts PROCESSED
~/venvs/tcseg/bin/python scripts/eval_objects.py --splits ${splits//,/ } --device cpu \
    --runs "${runs[@]}" --out ~/tree-core-analysis/logs/eval_objects "$@"
