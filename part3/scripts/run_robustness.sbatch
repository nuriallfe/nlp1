#!/bin/bash
# Robustness job: paraphrase -> verify -> run -> accuracy_matrix.json (read by 3_comparisons_and_robustness.ipynb).
# Submit FROM THE REPO ROOT (the folder that contains src/ and part3/):
#     mkdir -p part3/logs && sbatch part3/scripts/run_robustness.sbatch
# Time: ~2-3 h estimated from the Task 1 pilot; 4 h leaves margin. `run` is resumable: if it times out, resubmit.
#SBATCH --job-name=nlp1-robust
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=04:00:00
#SBATCH --output=part3/logs/robustness_%j.out
# (copy --account=... here if part3/scripts/run_finetune.sbatch has it)

set -eo pipefail            # no -u yet: some module/venv activation scripts use unset variables
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p part3/logs

# --- environment: copy the module / virtualenv lines from part3/scripts/run_finetune.sbatch ---------------
# module load ...
# source <path-to-venv>/bin/activate
set -u

# models and datasets must already be in the Hugging Face cache (same as the Task 1 and 2 jobs)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

# If an adapter is not found automatically (see the PREFLIGHT output), fill this, e.g.:
#   ADAPTERS=(--adapter ft_2b=part3/results/finetune/Qwen3.5-2B/final/xxx --adapter ft_08b=part3/results/finetune/Qwen3.5-0.8B/final/xxx)
# (find them with: find part3/results -name adapter_config.json)
ADAPTERS=()

ROB=part3/data/robustness

echo "== $(date) PREFLIGHT 1/2: files"
missing=0
for f in src/robustness.py src/prompts.py src/metrics.py src/finetune.py \
         part3/data/official_validation.jsonl part3/data/official_test.jsonl part3/data/fit.jsonl \
         $ROB/clean.jsonl $ROB/swap_order.jsonl $ROB/identical.jsonl $ROB/typos_5.jsonl $ROB/typos_15.jsonl \
         $ROB/ood_mrpc.jsonl $ROB/ood_qqp.jsonl; do
    [[ -s "$f" ]] || { echo "MISSING: $f"; missing=1; }
done
[[ -s $ROB/ood_handwritten.jsonl ]] || echo "note: no ood_handwritten.jsonl -> that column will not be in the heatmap"
if [[ $missing -eq 1 ]]; then
    echo "Run on the LOGIN node (needs internet for MRPC/QQP):  python -m src.robustness build"
    echo "The other missing files come from Tasks 1/2."
    exit 1
fi

echo "== $(date) PREFLIGHT 2/2: environment, src functions, prompts, adapters"
python - ${ADAPTERS[@]+"${ADAPTERS[@]}"} <<'PY'
import sys
import torch, transformers, peft, datasets
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
assert torch.cuda.is_available(), "no GPU visible to torch"
print("GPU:", torch.cuda.get_device_name(0))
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
print("conditions available:", sorted(R._available()))
print("PREFLIGHT OK")
PY

echo "== $(date) paraphrase"
if [[ -s $ROB/para_s1.jsonl && -s $ROB/para_s2.jsonl && -s $ROB/generated_paraphrases.json ]]; then
    echo "already generated: skipped (keeps your paraphrase_audit.csv; delete para_s*.jsonl to regenerate)"
else
    python -m src.robustness paraphrase           # --paraphraser <model> to use a different rewriter
fi

echo "== $(date) verify (aborts the job if a frozen system is not reproduced; SKIP_VERIFY=1 sbatch ... to skip)"
if [[ "${SKIP_VERIFY:-0}" == "1" ]]; then
    echo "verify skipped"
else
    python -m src.robustness verify ${ADAPTERS[@]+"${ADAPTERS[@]}"}
fi

echo "== $(date) run (writes accuracy_matrix.json at the end)"
python -m src.robustness run ${ADAPTERS[@]+"${ADAPTERS[@]}"}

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
