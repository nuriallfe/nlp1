# NLP1 — Paraphrase detection on PAWS-Wiki

Binary classification of sentence pairs from PAWS-Wiki (`labeled_final`) as paraphrase (`1`) or not (`0`), in three
projects of increasing model complexity. All projects share the dataset loading in `src/dataset.py` (training
examples with conflicting labels are removed) and the official validation and test splits, so their results can be
compared pair by pair.

| folder | project | what it contains |
|---|---|---|
| [`part1/`](part1/README.md) | 1 — tokenization, features and linear / MLP classifiers | BPE tokenizer, bag-of-words and n-gram features, logistic regression, MLPs, Bayesian model comparison |
| `part2/` | 2 — word embeddings and neural encoders | `1_2_embedding.ipynb`, `3_embed_and_pool.ipynb` (embed-and-pool), `4_recurrent_experiments.ipynb` (GRU) |
| `part3/` | 3 — large language models (Qwen3.5) | Task 1 prompting (`1_prompting.ipynb`), Task 2 fine-tuning (`2_fine_tuning.ipynb`); see below |
| `src/` | shared code | one module per topic; Part 3 adds `data.py`, `prompts.py`, `inference.py`, `run_plan.py`, `metrics.py`, `finetune.py` |

Part 1 has its own README with the details of that project: [`part1/README.md`](part1/README.md).

## Setup

**Projects 1 and 2** run on a CPU:

```
python -m venv .venv
.venv\Scripts\activate          # on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
```

**Project 3** needs a GPU and runs on Snellius (one A100 per job), in its own environment:

```bash
module load 2025 Python/3.12.3-GCCcore-13.3.0
python -m venv ~/venvs/nlp1-p3 && source ~/venvs/nlp1-p3/bin/activate
pip install -r part3/requirements-task1.txt -r part3/requirements-task2.txt
```

Jobs are submitted **from the repository root**; models and datasets go to the Hugging Face cache on scratch
(`HF_HOME`), never into the repository. The notebooks only analyse the saved results: copy `part3/results/` back
and run them locally from `part3/`.

## What is in git

See [`.gitignore`](.gitignore). Datasets (`data/`), virtual environments and caches are not committed. For
Project 3, the raw outputs of the jobs (`part3/results/`, `part3/logs/`) stay on Snellius and are **not** in git;
what the group shares goes to **`part3/report_results/`**, which is committed: `task1_summary.csv` and the Task 1
final predictions on the official test (`predictions/qwen_*.csv`). For Task 2, copy the results of every
configuration there after each stage, without the adapters (run on Snellius, from the repository root):

```bash
rsync -av --exclude adapter/ --exclude model/ --exclude checkpoints/ part3/results/finetune/ part3/report_results/finetune/
git add part3/report_results/finetune && git commit -m "Task 2 results" && git push
```

`2_fine_tuning.ipynb` reads `part3/results/finetune/` if it exists and `part3/report_results/finetune/` otherwise.
The final LoRA adapter (`part3/results/finetune/Qwen3.5-2B/final/adapter/`, 12–47 MiB) is used directly on
Snellius by later tasks; copy it to `part3/report_results/` only if someone needs it outside the cluster.

To run the analysis notebooks locally, copy `part3/results/` back from Snellius (e.g.
`scp -r <user>@snellius.surf.nl:<repo>/part3/results part3/`); without it, `2_fine_tuning.ipynb` still compares
the final model with the Task 1 predictions in `report_results/`.

---

# Project 3 — LLMs (Qwen3.5) on PAWS

## Shared contract (Task 1 and Task 2)

Prompting and fine-tuning are evaluated on the same examples, with the same prompt and the same metrics:

- **Data** (`python -m src.data`, seed 42, written to `part3/data/`; `sbatch part3/scripts/prepare_data.sbatch`):
  official train is split, grouped by unordered sentence pair, into `fit` (~80%), `early_stop` (~10%) and
  `selection` (~10%). `official_validation` and `official_test` are used only for frozen final configurations
  (`--stage final --frozen-final`).
- **Prompt:** `src/prompts.py` (`build_messages`): system instruction (`simple` / `detailed` / `semantic`), the pair,
  and the answer format (`A/B` or `0/1`). Rendered with the Qwen3.5 processor's chat template, thinking disabled.
- **Metrics:** `src/metrics.py` (accuracy, macro-F1, per-class recall, invalid rate; invalid answers count as errors).

## Task 1 — zero-shot and few-shot prompting

`src/run_plan.py`, job `part3/scripts/run_prompting.sbatch`, analysis `part3/1_prompting.ipynb`. Stages: `zero`
(E1: instruction × label format), `shots` (E2: 0/2/4/8 demonstrations), `demo` (E3: choice and order of the
demonstrations), `decoding` (E4: greedy vs sampling), `size` (E5: 2B vs 0.8B), `final`. Commands are in the notebook.

## Task 2 — fine-tuning

| file | what it is |
|---|---|
| `src/finetune.py` | LoRA / QLoRA / full fine-tuning and evaluation, organised in stages (like `src/run_plan.py`) |
| `part3/scripts/run_finetune.sbatch` | Snellius job (same account, modules, venv and cache as Task 1) |
| `part3/requirements-task2.txt` | extra packages on top of `requirements-task1.txt` |
| `part3/2_fine_tuning.ipynb` | analysis only: tables, cost vs performance, comparison with Task 1 and Projects 1–2 |
| `part3/test_task2.py` | model-free checks (`python -m pytest part3/test_task2.py`) |
| `part3/results/finetune/<model>/<run>/<split>/` | `config.json`, `metrics.json`, `predictions.csv`, `log_history.json` (and `adapter/` for the final model) |

### Design

- **Data:** train on `fit`, monitor the loss on `early_stop` (the adapter with the lowest loss is kept), compare
  configurations on `selection`; the official splits only for the frozen final model.
- **Prompt:** the zero-shot prompt of Task 1. Each training example is that prompt followed by the gold answer
  letter. `--instruction` and `--label-style` are **required** and must be the choice of Task 1 E1 (or a choice
  fixed a priori, the same for every stage). A hash of the prompt text is stored with every run, so results made
  with another wording are never silently reused.
- **Prediction:** probabilities of the two label tokens at the answer position (no text parsing, no invalid
  outputs, P(paraphrase) for every pair). From the same forward pass, `greedy_prediction` is the Task 1 decision
  (most probable token over the whole vocabulary = first greedy token; −1 if it is not a label).
  **Loss** on the answer token only (`--loss full` = the tutorial's whole-sequence loss, compared in the search).
- **Reference = the course tutorial's LoRA** (`utils/fine_tuning.py`: r 8, alpha 16, dropout 0.05, lr 2e-4, one
  epoch). **LoRA targets for the hybrid Qwen3.5** (3 linear-attention layers for every standard-attention layer):
  `qkvo` = the tutorial's `q/k/v/o_proj` (standard-attention layers only), `attn` = token-mixing projections of
  all layers (`q/k/v/o_proj`, `in_proj_qkv`, `in_proj_z`, `out_proj`; default), `mlp` = `gate/up/down_proj`,
  `all` = `attn` + `mlp`. The vision encoder is never adapted.
- **Resources measured in every run:** trainable parameters, peak GPU memory, training and scoring time. A run that
  runs out of GPU memory is recorded as `out_of_memory`; a configuration that fails for another reason is reported
  in the log and the job continues with the next one.

### Stages

Seeds, search and methods train on a fixed subset of 8,000 `fit` pairs (`--search-size`) to fit the GPU budget;
the final model uses all of `fit`.

| stage | configurations | purpose |
|---|---|---|
| `pilot` | 200 training pairs, 100 evaluated | check that everything works, measure speed |
| `untuned` | base model, no training | step 0: links Task 1 (generation) and Task 2 (same scoring, no training) |
| `seeds` | reference (tutorial LoRA: r 8, attn, lr 2e-4) × seeds 0, 1, 2 | training noise |
| `search` | r 4/16/32; targets qkvo/mlp/all; lr 5e-5/5e-4; whole-sequence loss | hyper-parameters, one at a time |
| `methods` | LoRA, QLoRA, full fine-tuning; gradient checkpointing; micro-batches | resources |
| `data` | 100, 500, 1k, 5k, 20k pairs and all of `fit` | data efficiency vs prompting |
| `final` | chosen configuration on all of `fit` → official validation and test, adapter saved | final evaluation |
| `final_seeds` | the same final configuration with seeds 1 and 2 (official splits) | uncertainty of the final result |

### How to run (Snellius, from the repository root)

```bash
# 0. Task 1 E1 chose the prompt: semantic instruction, 0/1 labels (best macro-F1 on selection,
#    part3/report_results/task1_summary.csv). The semantic prompt is the longest (~370 tokens), so micro-batches
#    of 8 with 4 accumulation steps keep the effective batch of 32 within the 40 GB of the A100.
P="--instruction semantic --label-style 01 --batch-size 8 --grad-accum 4"

# 1. pilot with that prompt: check memory and time in part3/logs/ before anything else
sbatch part3/scripts/run_finetune.sbatch --stage pilot $P --overwrite

# 2. step 0 and training noise
sbatch part3/scripts/run_finetune.sbatch --stage untuned $P
sbatch part3/scripts/run_finetune.sbatch --stage seeds   $P

# 3. hyper-parameters, one at a time
sbatch --time=06:00:00 part3/scripts/run_finetune.sbatch --stage search $P
#    choose r / targets / lr / loss in 2_fine_tuning.ipynb (section 3), then pass them on, e.g.:
C="$P --r 16 --targets all"

# 4. resources, data efficiency, final model (evaluated once on the official splits)
sbatch part3/scripts/run_finetune.sbatch --stage methods $C
sbatch --time=06:00:00 part3/scripts/run_finetune.sbatch --stage data $C
sbatch part3/scripts/run_finetune.sbatch --stage final --frozen-final $C
sbatch part3/scripts/run_finetune.sbatch --stage untuned --frozen-final $P     # untuned model on the official splits

# 5. extras: the final model with two more seeds, and the same configuration on the 0.8B model
sbatch part3/scripts/run_finetune.sbatch --stage final_seeds --frozen-final $C
M="--model-id Qwen/Qwen3.5-0.8B"
sbatch part3/scripts/run_finetune.sbatch --stage untuned --frozen-final $M $P
sbatch part3/scripts/run_finetune.sbatch --stage final   --frozen-final $M $C
```

Finished configurations are reused (a mismatching configuration or prompt is refused; `--overwrite` to redo), so a
job that hits its time limit can be resubmitted. `--only <names>` runs some configurations of a stage,
`--model-id Qwen/Qwen3.5-0.8B` the smaller model.

### What to check in the pilot log (`part3/logs/nlp1-p3-ft-<job>.out`)

- `LoRA adapters per projection:` must list `in_proj_qkv`, `in_proj_z`, `out_proj` as well as `q/k/v/o_proj`
  (otherwise a WARNING is printed: the module names differ and `LORA_TARGETS` needs updating).
- `---- first training sequence ----`: the prompt must end with the assistant turn (with Qwen3.5's empty
  `<think></think>` block) followed by the answer; `tokens with loss` must be just the answer letter and the
  end-of-turn token, and there must be no `chat template fallback used!`.
- The result line: `answer mass` should be clearly above 0 (it is ~1 once trained). A mass near 0 means the
  answer is not read at the right position.
- Time per configuration and peak memory: recompute the time limits of the larger stages from them. Without
  `flash-linear-attention` Transformers uses a slow fallback for the linear-attention layers and prints a warning.
  A warning about `causal-conv1d` alone is expected and harmless: it is optional (it needs CUDA compilation, see
  `requirements-task2.txt`) and only speeds up a small convolution.

### Using the fine-tuned model in later tasks (OOD, paraphrases, stress tests)

```python
from src.finetune import load_finetuned, score
model, tok, chat, prompt = load_finetuned("part3/results/finetune/Qwen3.5-2B/final/adapter")
p_paraphrase, answer_mass, greedy = score(model, tok, rows, prompt["instruction"], prompt["label_style"], chat=chat)
```

`rows` are dicts with `sentence1`, `sentence2` (and `label`). `predictions.csv` of every run has `p_paraphrase` for
every pair, for selective prediction.
