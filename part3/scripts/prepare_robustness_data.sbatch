#!/bin/bash
#SBATCH --job-name=nlp1-p3-robdata
#SBATCH --account=gpuuva085
#SBATCH --partition=staging
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=part3/logs/%x-%j.out
set -euo pipefail

# Task 4 test sets (clean subset, order swap, identical pairs, typos, MRPC, QQP). CPU only, needs internet
# (staging partition, like prefetch_models.sbatch). Submit from the root of the nlp1 repo:
#   sbatch part3/scripts/prepare_robustness_data.sbatch
cd "${SLURM_SUBMIT_DIR:-$PWD}"

module purge
module load 2025
module load Python/3.12.3-GCCcore-13.3.0

source "${P3_VENV:-$HOME/venvs/nlp1-p3}/bin/activate"
export HF_HOME="${HF_HOME:-${SCRATCH:-/scratch-shared/$USER}/nlp1_hf_cache}"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
mkdir -p "$HF_HOME" part3/logs part3/data/robustness
python -m src.robustness build

for c in clean swap_order identical typos_5 typos_15 ood_mrpc ood_qqp; do
    [[ -s part3/data/robustness/$c.jsonl ]] || { echo "MISSING after build: $c.jsonl (MRPC/QQP download failed?)"; exit 1; }
done
echo "robustness test sets ready in part3/data/robustness"
