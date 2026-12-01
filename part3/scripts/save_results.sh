#!/bin/bash
# Copy the Task 2 (fine-tuning) results to part3/report_results/finetune/ and push them to git.
# Works from any folder:   bash ~/nlp1/part3/scripts/save_results.sh ["commit message"]
# Adapters, full models and checkpoints are NOT copied (large; they stay on Snellius).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"     # repository root, wherever you run this from
cd "$ROOT"
SRC=part3/results/finetune
DST=part3/report_results/finetune
MSG="${1:-Task 2: fine-tuning results}"

if [ ! -d "$SRC" ]; then
    echo "Nothing to save: $ROOT/$SRC does not exist yet (no fine-tuning run has finished)." >&2
    exit 1
fi

mkdir -p "$DST"
rsync -a --exclude adapter/ --exclude model/ --exclude checkpoints/ "$SRC/" "$DST/"

echo "Saved runs:"
for d in "$DST"/*/*/; do
    [ -f "$d/metrics.json" ] && echo "  ${d#$DST/}"
done
echo "Size: $(du -sh "$DST" | cut -f1)"

git add "$DST"
if git diff --cached --quiet; then
    echo "No new results since the last save: nothing to commit."
    exit 0
fi
git pull --rebase --autostash
git commit -m "$MSG"
git push
echo "Done: results pushed to git ($DST)."
