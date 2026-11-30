#!/bin/bash
#SBATCH --job-name=nlp1-p3-models
#SBATCH --account=gpuuva085
#SBATCH --partition=staging
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=part3/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module purge
module load 2025
module load Python/3.12.3-GCCcore-13.3.0

source "${P3_VENV:-$HOME/venvs/nlp1-p3}/bin/activate"
export HF_HOME="${HF_HOME:-${SCRATCH:-/scratch-shared/$USER}/nlp1_hf_cache}"
export HF_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HF_HOME" part3/logs
python -m src.prefetch "$@"
