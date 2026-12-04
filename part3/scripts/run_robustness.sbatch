#!/bin/bash
# Task 4 robustness runs on Snellius (one A100).
#
# BEFORE submitting, on the LOGIN node (compute nodes have no internet; GLUE must be downloaded there):
#     python -m src.robustness build
# and, if you have them, put in part3/data/robustness/:
#     handwritten.jsonl                (hand-written OOD pairs: example_id, sentence1, sentence2, label)
#     instruction_paraphrases.json     ({"original": "<exact semantic instruction>", "para_1": "...", ...})
# then re-run `build` so both are validated.
#
# Submit from the repo root (create the log folder first):  mkdir -p part3/logs && sbatch part3/scripts/run_robustness.sbatch
# Safe to resubmit: finished conditions are reused, so a timeout only loses the run in progress.
#
# Time: extrapolated from the Task 1 pilot (30 pairs in 2.2 s) it is roughly 2-3 h in total; 4 h leaves margin.
#SBATCH --job-name=nlp1-robust
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=04:00:00
#SBATCH --output=part3/logs/robustness_%j.out

set -euo pipefail
mkdir -p part3/logs

# --- environment: copy the module / virtualenv lines from part3/scripts/run_finetune.sbatch ---------------
# module load ...
# source <path-to-venv>/bin/activate

# models and datasets must already be in the Hugging Face cache (same as the Task 1 and 2 jobs)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1

echo "== $(date) paraphrase"
python -m part3.robustness paraphrase          # --paraphraser <model> to use a different rewriter

echo "== $(date) verify (aborts the job if a frozen system is not reproduced)"
python -m part3.robustness verify
# If an adapter is not found automatically, add:  --adapter ft_2b=<dir> --adapter ft_08b=<dir>
# (find them with: find part3/results -name adapter_config.json)

echo "== $(date) run"
python -m part3.robustness run

echo "== $(date) done; copy part3/results/robustness to part3/report_results/robustness for the notebook"
