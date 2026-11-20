#!/bin/bash
#SBATCH --job-name=tcseg-gpucheck
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=/home/amrithap/eecs542/logs/%x-%j.out

export HF_HUB_OFFLINE=1          # use cached weights, no internet needed on the node
nvidia-smi
~/miniforge3/envs/tcseg/bin/python ~/eecs542/tcseg/scripts/check_gpu.py
