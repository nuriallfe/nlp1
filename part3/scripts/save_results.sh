#!/bin/bash
# Copy the Task 2 (fine-tuning) results to part3/report_results/finetune/, ready to commit.
# It does NOT touch git: commit and push part3/report_results/finetune/ yourself.
# Works from any folder:   bash ~/nlp1/part3/scripts/save_results.sh
# Adapters, full models and checkpoints are NOT copied (large; they stay on Snellius).
set -euo pipefail

if [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "Run this script with bash on the login node, not with sbatch:  bash ~/nlp1/part3/scripts/save_results.sh" >&2
    exit 1
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"     # repository root, wherever you run this from
cd "$ROOT"
SRC=part3/results/finetune
DST=part3/report_results/finetune

if [ ! -d "$SRC" ]; then
    echo "Nothing to save: $ROOT/$SRC does not exist yet (no fine-tuning run has finished)." >&2
    exit 1
fi

mkdir -p "$DST"
rsync -a --exclude adapter/ --exclude model/ --exclude checkpoints/ "$SRC/" "$DST/"

echo "Copied to $ROOT/$DST:"
find "$DST" -name metrics.json | sort | sed "s|^$DST/||; s|/metrics.json$||; s|^|  |"
echo "Size: $(du -sh "$DST" | cut -f1)"
echo "Now commit and push $DST yourself."
