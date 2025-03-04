#!/bin/bash
#SBATCH --job-name="perplexity"
#SBATCH --output="a.out.%j.%N.out"
#SBATCH --partition=gpuA100x4
#SBATCH --mem=160G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --constraint="scratch"
#SBATCH --gres=gpu:2
#SBATCH --account=bder-delta-gpu
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH -t 11:59:59
#SBATCH -e slurm_logs/slurm-%j.err
#SBATCH -o slurm_logs/slurm-%j.out

export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512,expandable_segments:True
export CUDA_LAUNCH_BLOCKING=1

srun python3 perplexity.py \
    --model gemma-2-2b \
    --sae_model gemma-scope-2b-pt-res-canonical \
    --expansion 16k \
    --feature_file gemma-2-2b_feature_dict.json \
    --eval_dataset wikitext-2-raw-v1 \
    --eval_split test \
    --output_dir results/perplexity/steered_model \
    --output_file perplexity_gemma-2-2b_16k.csv