#!/bin/bash
#SBATCH --job-name=tcseg-eval-objects
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/jjaemin/tree-core-analysis/logs/%x-%j.out

# Object-level duct scores (any-overlap + one-to-one IoU + area ratio) with scripts/eval_objects.py.
# CPU, so it never waits behind the GPU training queue.
# usage: sbatch slurm/eval_objects.sbatch SPLITS RUN_NAME [RUN_NAME ...] [-- extra eval_objects.py args]
#   e.g. sbatch slurm/eval_objects.sbatch val,test random_unet_s1 random_segformer_s1
# On another account, override the paths from the environment (sbatch exports it) or edit the defaults:
#   RUNS=... HF_HOME=... PY=... TCSEG=... OUT=... sbatch --output=... slurm/eval_objects.sbatch val,test RUN
set -euo pipefail
export HF_HOME=${HF_HOME:-/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin/hf_home} HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
RUNS=${RUNS:-/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin/data/runs}
PY=${PY:-~/venvs/tcseg/bin/python}
TCSEG=${TCSEG:-~/tree-core-analysis/tcseg}
OUT=${OUT:-~/tree-core-analysis/logs/eval_objects}
splits=$1; shift
runs=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do runs+=("$RUNS/$1"); shift; done
[ "${1:-}" = "--" ] && shift
cd "$TCSEG"
# jjaemin's account keeps processed/ as one tar that is unpacked node-locally; elsewhere the
# checkpoint's own processed path (or --processed) is used as is.
if [ -f slurm/_node_local.sh ]; then
  source slurm/_node_local.sh
  if [ -f "$PROCESSED_TAR" ]; then nl_extract_processed || exit 2; export PROCESSED; fi
fi
export PYTHONPATH=$PWD:$PWD/scripts
$PY scripts/eval_objects.py --splits ${splits//,/ } --device cpu --runs "${runs[@]}" --out "$OUT" "$@"
