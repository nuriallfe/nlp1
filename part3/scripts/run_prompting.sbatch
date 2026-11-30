#!/bin/bash
#SBATCH --job-name=nlp1-p3-prompt
#SBATCH --account=gpuuva085
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH --output=part3/logs/%x-%j.out
#SBATCH --error=part3/logs/%x-%j.err
set -euo pipefail

# Submit from the root of your nlp1 repo: sbatch part3/scripts/run_prompting.sbatch ...
cd "$SLURM_SUBMIT_DIR"

module purge
module load 2025
module load Python/3.12.3-GCCcore-13.3.0

source "${P3_VENV:-$HOME/venvs/nlp1-p3}/bin/activate"
export HF_HOME="${HF_HOME:-${SCRATCH:-/scratch-shared/$USER}/nlp1_hf_cache}"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" part3/logs

python -c 'import torch,transformers; print("GPU:",torch.cuda.get_device_name(0)); print("PyTorch:",torch.__version__, "Transformers:",transformers.__version__)'
python -m src.run_plan "$@"
