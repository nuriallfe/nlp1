#!/bin/bash
# Copy the Project 3 results to part3/report_results/, ready to commit:
#   Task 2 (fine-tuning)  part3/results/finetune/  -> part3/report_results/finetune/   (without adapters/checkpoints)
#   Task 1 (prompting)    part3/results/prompting/ -> part3/report_results/prompting/  (without unfinished .partial files)
# It does NOT touch git: commit and push part3/report_results/ yourself.
# Works from any folder:   bash ~/nlp1/part3/scripts/save_results.sh
set -euo pipefail

if [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "Run this script with bash on the login node, not with sbatch:  bash ~/nlp1/part3/scripts/save_results.sh" >&2
    exit 1
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"     # repository root, wherever you run this from
cd "$ROOT"

copied=0
if [ -d part3/results/finetune ]; then
    mkdir -p part3/report_results/finetune
    rsync -a --exclude adapter/ --exclude model/ --exclude checkpoints/ part3/results/finetune/ part3/report_results/finetune/
    echo "Task 2 runs copied to part3/report_results/finetune:"
    find part3/report_results/finetune -name metrics.json | sort | sed "s|^part3/report_results/finetune/||; s|/metrics.json$||; s|^|  |"
    copied=1
fi
if [ -d part3/results/prompting ]; then
    mkdir -p part3/report_results/prompting
    rsync -a --exclude '*.partial.*' part3/results/prompting/ part3/report_results/prompting/
    echo "Task 1 runs copied to part3/report_results/prompting: $(find part3/report_results/prompting -name '*.csv' | wc -l) result files"
    copied=1
fi
if [ "$copied" = 0 ]; then
    echo "Nothing to save: neither part3/results/finetune nor part3/results/prompting exists in $ROOT." >&2
    exit 1
fi
echo "Size: $(du -sh part3/report_results | cut -f1)"
echo "Now commit and push part3/report_results/ yourself."
