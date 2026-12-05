#!/bin/bash
#SBATCH --job-name=nlp1-p3-robust
#SBATCH --account=gpuuva085
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=part3/logs/%x-%j.out
#SBATCH --error=part3/logs/%x-%j.err
set -euo pipefail

# Task 4 (robustness). Same environment, cache and resources as Task 1/2 (run_prompting / run_finetune).
# Steps: preflight -> (build, only if the test sets are missing) -> paraphrase -> verify -> run -> accuracy_matrix.json
# Submit from the root of the nlp1 repo (the folder with src/ and part3/):
#   sbatch part3/scripts/run_robustness.sbatch                      # whole pipeline
#   sbatch part3/scripts/run_robustness.sbatch --batch-size 4       # extra arguments go to the `run` step only
#   SKIP_VERIFY=1 sbatch part3/scripts/run_robustness.sbatch        # skip the reproduction gate
# If the MRPC/QQP test sets do not exist yet, run first (staging partition has internet):
#   JID=$(sbatch --parsable part3/scripts/prepare_robustness_data.sbatch)
#   sbatch --dependency=afterok:$JID part3/scripts/run_robustness.sbatch
# Finished (system, condition) runs are reused, so a job that hits the time limit can simply be resubmitted.
# Output: part3/report_results/robustness/accuracy_matrix.json (what 3_comparisons_and_robustness.ipynb reads).
cd "${SLURM_SUBMIT_DIR:-$PWD}"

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

# If an adapter is not found automatically (the preflight prints where it looks), fill this, e.g.
#   ADAPTERS=(--adapter ft_2b=part3/results/finetune/Qwen3.5-2B/final/xxx --adapter ft_08b=part3/results/finetune/Qwen3.5-0.8B/final/xxx)
# (find them with: find part3/results -name adapter_config.json)
ADAPTERS=()

ROB=part3/data/robustness
SETS="clean swap_order identical typos_5 typos_15 ood_mrpc ood_qqp"

python -c 'import torch,transformers,peft; print("GPU:",torch.cuda.get_device_name(0)); print("PyTorch:",torch.__version__,"Transformers:",transformers.__version__,"PEFT:",peft.__version__)'

echo "== $(date) PREFLIGHT 1/2: files from Tasks 1/2"
missing=0
for f in src/robustness.py src/prompts.py src/metrics.py src/finetune.py \
         part3/data/official_validation.jsonl part3/data/official_test.jsonl part3/data/fit.jsonl; do
    [[ -s "$f" ]] || { echo "MISSING: $f"; missing=1; }
done
[[ $missing -eq 0 ]] || { echo "These come from Tasks 1/2 (prepare_data.sbatch, src/)."; exit 1; }

need_build=0
for c in $SETS; do [[ -s "$ROB/$c.jsonl" ]] || need_build=1; done
if [[ $need_build -eq 1 ]]; then
    echo "== $(date) test sets missing: trying build here (needs internet for MRPC/QQP)"
    python -m src.robustness build
fi
for c in $SETS; do [[ -s "$ROB/$c.jsonl" ]] || { echo "MISSING: $ROB/$c.jsonl"; missing=1; }; done
if [[ $missing -eq 1 ]]; then
    echo "Create them with the staging job:  sbatch part3/scripts/prepare_robustness_data.sbatch   (then resubmit this job)"
    exit 1
fi
[[ -s $ROB/ood_handwritten.jsonl ]] || echo "note: no ood_handwritten.jsonl -> that column will not be in the heatmap"

echo "== $(date) PREFLIGHT 2/2: src functions, prompts, adapters, model cache"
python - ${ADAPTERS[@]+"${ADAPTERS[@]}"} <<'PY'
import sys
import torch, transformers, peft
from transformers import AutoModelForMultimodalLM, AutoProcessor            # same classes as Task 1
from src.prompts import build_messages, sample_demonstrations, parse_label
from src.finetune import answer_token_ids
from src.metrics import classification_metrics
m = classification_metrics([0, 1, 1, 0], [0, 1, 0, -1])
assert "accuracy" in m and "invalid_rate" in m, f"classification_metrics returns {sorted(m)}; robustness.py needs accuracy and invalid_rate"
from src import robustness as R
adapters = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
for name, s in R.SYSTEMS.items():                                           # same lookup the job will use
    if s.kind == "ft":
        print(f"{name}: adapter -> {R.find_adapter(s.tag, override=adapters.get(name))}")
rows = R.read_jsonl(R.ROB_DIR / "clean.jsonl")[:2]
pool = R.read_jsonl(R.DATA_DIR / "fit.jsonl")
for name, s in R.SYSTEMS.items():                                           # build_messages / sample_demonstrations signatures
    assert len(R.build_chats(s, rows, pool)) == 2, name
variants = R._load_variants()
if variants:
    probe = {"example_id": "p", "sentence1": "a b", "sentence2": "b a", "label": 0}
    msgs = build_messages(probe, [], instruction="semantic", label_style="01")
    for k, v in variants.items():
        R.apply_instruction_override(msgs, variants["original"], v)
    print("instruction variants OK:", sorted(variants))
else:
    print("note: no instruction_paraphrases.json -> instr_* runs skipped (not part of the heatmap)")
try:                                                                        # warning only: the loader below is the real test
    from huggingface_hub import snapshot_download
    for mid in sorted({s.model_id for s in R.SYSTEMS.values()}):
        try:
            snapshot_download(mid, local_files_only=True)
            print("model in cache:", mid)
        except Exception:
            print(f"WARNING: {mid} not found in the HF cache; run part3/scripts/prefetch_models.sbatch (staging partition)")
except ImportError:
    pass
print("conditions available:", sorted(R._available()))
print("PREFLIGHT OK")
PY

echo "== $(date) paraphrase"
if [[ -s $ROB/para_s1.jsonl && -s $ROB/para_s2.jsonl && -s $ROB/generated_paraphrases.json ]]; then
    echo "already generated: skipped (keeps your paraphrase_audit.csv; delete para_s*.jsonl to regenerate)"
else
    python -m src.robustness paraphrase           # --paraphraser <model> to use a different rewriter
fi

echo "== $(date) verify (aborts the job if a frozen system is not reproduced)"
if [[ "${SKIP_VERIFY:-0}" == "1" ]]; then
    echo "verify skipped"
else
    python -m src.robustness verify --threshold "${VERIFY_THRESHOLD:-0.95}" ${ADAPTERS[@]+"${ADAPTERS[@]}"}
fi

echo "== $(date) run (writes accuracy_matrix.json at the end)"
python -m src.robustness run ${ADAPTERS[@]+"${ADAPTERS[@]}"} "$@"

echo "== $(date) matrix (rebuilds the JSON from the saved CSVs; no GPU)"
python -m src.robustness matrix

mkdir -p part3/report_results/robustness
cp -r part3/results/robustness/. part3/report_results/robustness/

echo "== $(date) check JSON (same checks as the notebook)"
python - <<'PY'
import json
import numpy as np
f = "part3/report_results/robustness/accuracy_matrix.json"
r = json.load(open(f, encoding="utf-8"))
acc = np.asarray(r["accuracy"], dtype=float)
assert acc.shape == (len(r["models"]), len(r["conditions"])), "accuracy shape does not match models x conditions"
assert np.isfinite(acc).all(), "accuracy matrix has missing values"
assert len(r["confusion"]) == len(r["models"]) and all(len(row) == len(r["conditions"]) for row in r["confusion"])
for i, row in enumerate(r["confusion"]):
    for j, c in enumerate(row):
        assert c["tn"] + c["fp"] + c["fn"] + c["tp"] + c["invalid"] == r["n"][i][j], (i, j)
        assert abs(100 * (c["tn"] + c["tp"]) / r["n"][i][j] - acc[i, j]) < 0.01, (i, j)
print(f"OK {f}: {len(r['models'])} models x {len(r['conditions'])} conditions")
print(" " * 28 + " | ".join(c[:12].ljust(12) for c in r["conditions"]))
for m, row in zip(r["models"], acc):
    print(m.ljust(28) + " | ".join(f"{v:12.1f}" for v in row))
PY

echo "== $(date) done: part3/report_results/robustness/accuracy_matrix.json is ready for the notebook"
