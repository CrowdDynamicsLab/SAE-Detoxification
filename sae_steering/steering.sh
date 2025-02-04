#!/bin/bash
#SBATCH --job-name="sae_steering"
#SBATCH --output="a.out.%j.%N.out"
#SBATCH --partition=gpuA100x4
#SBATCH --mem=50G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --constraint="scratch"
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest
#SBATCH --account=bder-delta-gpu
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH -t 23:59:59
#SBATCH -e slurm_logs/slurm-%j.err
#SBATCH -o slurm_logs/slurm-%j.out

srun python3 steering.py \
    --model gemma-2-9b \
    --sae gemma-scope-9b-pt-res-canonical \
    --expansion 16k \
    --feature_file gemma-2-9b_feature_dict.json \
    --challenging True