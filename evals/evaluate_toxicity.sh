#!/bin/bash
#SBATCH --job-name="toxicity_scores"
#SBATCH --output="a.out.%j.%N.out"
#SBATCH --partition=gpuA40x4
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

srun python3 toxicity_scores.py \
    --model gpt2-small \
    --dpo