#!/bin/bash
#SBATCH --job-name="perplexity"
#SBATCH --output="a.out.%j.%N.out"
#SBATCH --mem=50G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --partition=IllinoisComputes-GPU
#SBATCH --account=hs1-ic
#SBATCH --mail-type=ALL
#SBATCH --mail-user=wy16@illinois.edu
#SBATCH -t 23:59:59
#SBATCH -e ~/slurm_logs/slurm-%j.err
#SBATCH -o ~/slurm_logs/slurm-%j.out

srun python3 perplexity.py \
    --model gemma-2-2b \
    --sae_model gemma-scope-2b-pt-res-canonical \
    --eval_dataset wikitext-2-raw-v1 \
    --eval_split test \
    --output_dir results/perplexity/steered_model \
    --output_file perplexity_gemma-2-2b.csv \
    --expansion 65k 