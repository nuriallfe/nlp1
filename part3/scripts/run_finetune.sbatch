#!/bin/bash
#SBATCH --job-name=nlp1-p3-ft
#SBATCH --account=gpuuva085
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=part3/logs/%x-%j.out
#SBATCH --error=part3/logs/%x-%j.err
set -euo pipefail

# Task 2 (fine-tuning). Same environment and data as Task 1 (run_prompting.sbatch); also needs
# part3/requirements-task2.txt. Submit from the root of the nlp1 repo, e.g.
#   sbatch part3/scripts/run_finetune.sbatch --stage pilot
#   sbatch part3/scripts/run_finetune.sbatch --stage untuned --instruction detailed --label-style AB
#   sbatch part3/scripts/run_finetune.sbatch --stage seeds   --instruction detailed --label-style AB
#   sbatch --time=08:00:00 part3/scripts/run_finetune.sbatch --stage search --instruction detailed --label-style AB
# --instruction/--label-style are required (except for the pilot): use the choice of Task 1 E1.
# Full order and what to check in the pilot log: README.md (repository root)
# Finished configurations are reused, so a job that hits the time limit can simply be resubmitted.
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

python -c 'import torch,transformers,peft; print("GPU:",torch.cuda.get_device_name(0)); print("PyTorch:",torch.__version__,"Transformers:",transformers.__version__,"PEFT:",peft.__version__)'
python -m src.finetune "$@"
