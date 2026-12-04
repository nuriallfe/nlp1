#!/bin/bash
<<<<<<< HEAD
# Time: extrapolated from the Task 1 pilot (30 pairs in 2.2 s) it is roughly 2-3 h in total; 4 h leaves margin.
=======
>>>>>>> 44b1306cf00f794ec9d2aafe13eb88b5178b6c3f
#SBATCH --job-name=nlp1-robust
#SBATCH --account=gpuuva085
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=part3/logs/robustness_%j.out
#SBATCH --error=part3/logs/robustness_%j.err
set -euo pipefail

# Task 4 robustness runs on Snellius (one A100). Same environment, data and model cache as Tasks 1 and 2.
#
# BEFORE submitting, once, on the LOGIN node (compute nodes have no internet; GLUE is downloaded there),
# from the repository root, with the venv active and the same HF cache:
#     source ~/venvs/nlp1-p3/bin/activate
#     export HF_HOME=/scratch-shared/$USER/nlp1_hf_cache
#     python -m src.robustness build
# Check that it prints "ood_mrpc: 1000 pairs" and "ood_qqp: 1000 pairs".
# If you have them, put in part3/data/robustness/ and run `build` again so they are validated:
#     handwritten.jsonl                (hand-written OOD pairs: example_id, sentence1, sentence2, label)
#     instruction_paraphrases.json     ({"original": "<exact semantic instruction>", "para_1": "...", ...})
#
# Submit from the repository root:   sbatch part3/scripts/run_robustness.sbatch
# Safe to resubmit: finished conditions are reused, so a timeout only loses the run in progress.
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
# models must already be in the Hugging Face cache (same as the Task 1 and 2 jobs)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p part3/logs

if [ ! -f part3/data/robustness/clean.jsonl ]; then
    echo "Missing part3/data/robustness/clean.jsonl: run 'python -m src.robustness build' on the login node first." >&2
    exit 1
fi

# Steps to run (default: all three). To skip finished ones without editing this file, e.g.:
#     sbatch --export=ALL,STEPS=run part3/scripts/run_robustness.sbatch
#     sbatch --export=ALL,STEPS=verify,VERIFY_THRESHOLD=0.95 part3/scripts/run_robustness.sbatch
# STEPS is a list separated by ':' (paraphrase:verify:run). Re-running `paraphrase` regenerates the paraphrases.
STEPS="${STEPS:-paraphrase:verify:run}"
VERIFY_THRESHOLD="${VERIFY_THRESHOLD:-0.97}"
has_step() { [[ ":$STEPS:" == *":$1:"* ]]; }

<<<<<<< HEAD
echo "== $(date) paraphrase"
python -m src.robustness paraphrase            # --paraphraser <model> to use a different rewriter

echo "== $(date) verify (aborts the job if a frozen system is not reproduced)"
python -m src.robustness verify
# If an adapter is not found automatically, add:  --adapter ft_2b=<dir> --adapter ft_08b=<dir>
# (find them with: find part3/results -name adapter_config.json)

echo "== $(date) run (also writes accuracy_matrix.json)"
python -m src.robustness run
# If you added --adapter to verify, add the same flags here.
=======
if has_step paraphrase; then
    echo "== $(date) paraphrase"
    python -m src.robustness paraphrase          # --paraphraser <model> to use a different rewriter
fi

if has_step verify; then
    echo "== $(date) verify (aborts the job if a frozen system is not reproduced; threshold $VERIFY_THRESHOLD)"
    python -m src.robustness verify --threshold "$VERIFY_THRESHOLD"
    # If an adapter is not found automatically, add:  --adapter ft_2b=<dir> --adapter ft_08b=<dir>
    # (find them with: find part3/results -name adapter_config.json)
fi

if has_step run; then
    echo "== $(date) run"
    python -m src.robustness run
fi
>>>>>>> 44b1306cf00f794ec9d2aafe13eb88b5178b6c3f

echo "== $(date) matrix (safety net: rebuild the JSON from the saved CSVs)"
python -m src.robustness matrix

mkdir -p part3/report_results/robustness
cp -r part3/results/robustness/. part3/report_results/robustness/

echo "== $(date) done: part3/report_results/robustness/accuracy_matrix.json is ready for the notebook"