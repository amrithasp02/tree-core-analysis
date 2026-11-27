#!/bin/bash
#SBATCH --job-name=tcseg-train
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=9
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=/home/amrithap/eecs542/logs/%x-%j.out

# usage: sbatch [--job-name=NAME] slurm/train.sbatch configs/random_unet.yaml [--seed 1] [extra train args]
set -euo pipefail
export HF_HUB_OFFLINE=1                       # pretrained weights come from the home cache
export OMP_NUM_THREADS=1
cd ~/eecs542/tcseg
export PYTHONPATH=$PWD
nvidia-smi --query-gpu=name,memory.total --format=csv
~/miniforge3/envs/tcseg/bin/python -m tcseg.train --config "$@"
