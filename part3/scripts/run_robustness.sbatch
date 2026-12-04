#!/bin/bash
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
python -m src.robustness paraphrase            # --paraphraser <model> to use a different rewriter

echo "== $(date) verify (aborts the job if a frozen system is not reproduced)"
python -m src.robustness verify
# If an adapter is not found automatically, add:  --adapter ft_2b=<dir> --adapter ft_08b=<dir>
# (find them with: find part3/results -name adapter_config.json)

echo "== $(date) run (also writes accuracy_matrix.json)"
python -m src.robustness run
# If you added --adapter to verify, add the same flags here.

echo "== $(date) matrix (safety net: rebuild the JSON from the saved CSVs)"
python -m src.robustness matrix

mkdir -p part3/report_results/robustness
cp -r part3/results/robustness/. part3/report_results/robustness/

echo "== $(date) done: part3/report_results/robustness/accuracy_matrix.json is ready for the notebook"