#!/bin/bash
#SBATCH --job-name=tcseg-phase2
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=9
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/home/amrithap/eecs542/logs/%x-%j.out

# Phase 2 check: sampler stats, example crops, coverage maps, data-loader speed.
# Writes PNGs + report to ~/eecs542/logs/phase2_inspect (home, not scratch); the only new
# scratch file is processed/valid_cells_c32.npz (sampler cache).
set -euo pipefail
DATA=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/amrithap/data
cd ~/eecs542/tcseg
export PYTHONPATH=$PWD
~/miniforge3/envs/tcseg/bin/python scripts/inspect_samplers.py \
    --processed $DATA/processed --split splits/split_v1.json \
    --out ~/eecs542/logs/phase2_inspect --workers 8
