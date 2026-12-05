"""Task 4 robustness runs: builds the stress/OOD/paraphrase test sets and gets the frozen systems' predictions on them.

Run from the repo root, in this order:

    python -m src.robustness build        # CPU, LOGIN node: needs internet for GLUE (MRPC/QQP); no GPU
    python -m src.robustness paraphrase   # GPU job: LLM rewrites one sentence per pair (para_s1, para_s2)
    python -m src.robustness verify       # GPU job: aborts (exit 1) if a frozen system is not reproduced
    python -m src.robustness run          # GPU job: every system on every condition, resumable
    python -m src.robustness matrix       # CPU, no GPU: rebuilds accuracy_matrix.json from the saved CSVs

"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path("part3") / "data"
ROB_DIR = DATA_DIR / "robustness"
OUT_DIR = Path("part3") / "results" / "robustness"
REPORT_DIR = Path("part3") / "report_results"

N_CLEAN = 2000
TYPO_RATES = (0.05, 0.15)

STRESS = ("swap_order", "identical", "typos_5", "typos_15")
OOD = ("ood_mrpc", "ood_qqp", "ood_handwritten")
PARAPHRASE = ("para_s1", "para_s2")
CORE_CONDITIONS = ("clean",) + OOD + PARAPHRASE + STRESS

PARAPHRASE_PROMPT = (
    "Rewrite the following sentence so that it keeps exactly the same meaning and the same facts "
    "(who did what to whom, negations, numbers, names), but uses different wording or structure. "
    "Answer with the rewritten sentence only.\n\nSentence: {sentence}"
)


# ----------------------------------------------------------------------------- io
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def validate_pairs(rows, name="dataset"):
    """Schema check for any file that will be fed to the systems."""
    seen = set()
    for r in rows:
        for k in ("example_id", "sentence1", "sentence2", "label"):
            if k not in r:
                raise ValueError(f"{name}: missing key {k!r} in {r}")
        if r["label"] not in (0, 1):
            raise ValueError(f"{name}: label must be 0 or 1, got {r['label']!r}")
        if not str(r["sentence1"]).strip() or not str(r["sentence2"]).strip():
            raise ValueError(f"{name}: empty sentence in {r['example_id']}")
        if r["example_id"] in seen:
            raise ValueError(f"{name}: duplicated example_id {r['example_id']}")
        seen.add(r["example_id"])
    return rows


# ----------------------------------------------------------------------------- condition builders (pure, CPU)
def make_clean_subset(rows, n=N_CLEAN, seed=0):
    idx = np.sort(np.random.default_rng(seed).choice(len(rows), n, replace=False))
    return [rows[int(i)] for i in idx]


def typo(word, rng):
    if len(word) < 4:
        return word
    i = int(rng.integers(1, len(word) - 2))          # interior character: first and last letters stay
    op = rng.choice(["swap", "drop", "dup"])
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == "drop":
        return word[:i] + word[i + 1:]
    return word[:i + 1] + word[i] + word[i + 1:]


def add_typos(text, rate, rng):
    return " ".join(typo(w, rng) if rng.random() < rate else w for w in text.split(" "))


def make_stress_sets(rows, seed=0):
    """Label-known perturbations: order swap (symmetry), identical pairs (reflexivity), typo noise."""
    sets = {
        "swap_order": [{**r, "sentence1": r["sentence2"], "sentence2": r["sentence1"]} for r in rows],
        "identical": [{**r, "sentence2": r["sentence1"], "label": 1, "orig_label": r["label"]} for r in rows],
    }
    for rate in TYPO_RATES:
        rng = np.random.default_rng(seed + int(rate * 100))
        sets[f"typos_{int(rate * 100)}"] = [
            {**r, "sentence1": add_typos(r["sentence1"], rate, rng), "sentence2": add_typos(r["sentence2"], rate, rng)}
            for r in rows]
    return sets


def to_pairs(records, prefix, c1, c2, n=1000, seed=0):
    """Stratified sample of n pairs in the PAWS schema (label 1 = paraphrase)."""
    rng = np.random.default_rng(seed)
    keep = [r for r in records if r["label"] in (0, 1)]
    chosen = []
    for lab in (0, 1):
        pool = [r for r in keep if r["label"] == lab]
        idx = rng.choice(len(pool), min(n // 2, len(pool)), replace=False)
        chosen += [pool[int(i)] for i in sorted(idx)]
    return [{"example_id": f"{prefix}:{i:06d}", "sentence1": r[c1], "sentence2": r[c2], "label": int(r["label"])}
            for i, r in enumerate(chosen)]


def load_glue_pairs():
    """MRPC (news) and QQP (questions). Needs network access or a local Hugging Face cache."""
    from datasets import concatenate_datasets, load_dataset

    def glue(config, split):                                  # recent `datasets` need the full id nyu-mll/glue
        try:
            return load_dataset("nyu-mll/glue", config, split=split)
        except Exception:
            return load_dataset("glue", config, split=split)  # older versions / local caches
    mrpc = concatenate_datasets([glue("mrpc", s) for s in ("validation", "test")])
    qqp = glue("qqp", "validation")
    return {"ood_mrpc": to_pairs(list(mrpc), "mrpc", "sentence1", "sentence2"),
            "ood_qqp": to_pairs(list(qqp), "qqp", "question1", "question2")}


def keep_paraphrase(orig, new):
    """Cheap automatic filters; they reduce, but do not replace, the manual audit."""
    if not new or "\n" in new.strip():
        return False
    o, n = orig.strip().lower(), new.strip().lower()
    ratio = len(n.split()) / max(1, len(o.split()))
    return n != o and 0.6 <= ratio <= 1.6


def build_input_paraphrase_sets(rows, generated):
    """generated: {example_id: {'s1': str, 's2': str}}. A rewrite of one side keeps the pair's label."""
    out = {"para_s1": [], "para_s2": []}
    for r in rows:
        g = generated.get(r["example_id"], {})
        if "s1" in g and keep_paraphrase(r["sentence1"], g["s1"]):
            out["para_s1"].append({**r, "sentence1": g["s1"]})
        if "s2" in g and keep_paraphrase(r["sentence2"], g["s2"]):
            out["para_s2"].append({**r, "sentence2": g["s2"]})
    return out


def audit_rows(clean, sets, per=25, seed=1):
    """Random kept paraphrases to be judged by hand (fill `meaning_preserved` with ok / bad)."""
    rng = np.random.default_rng(seed)
    orig = {r["example_id"]: r for r in clean}
    out = []
    for name, rows in sets.items():
        col = "sentence1" if name == "para_s1" else "sentence2"
        for i in rng.choice(len(rows), min(per, len(rows)), replace=False) if rows else []:
            r = rows[int(i)]
            out.append({"condition": name, "example_id": r["example_id"], "original": orig[r["example_id"]][col],
                        "paraphrase": r[col], "label": r["label"], "meaning_preserved": ""})
    return out


def clean_generation(text):
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    return lines[0].strip("\"'“”") if lines else ""


# ----------------------------------------------------------------------------- instruction paraphrases
def check_instruction_variants(variants):
    """variants: {'original': <exact text of the semantic instruction>, 'para_1': ..., ...}"""
    if "original" not in variants:
        raise ValueError("instruction_paraphrases.json needs an 'original' key with the exact instruction text")
    if len(variants) < 3:
        raise ValueError("need 'original' plus at least two paraphrases")
    for k, v in variants.items():
        if not isinstance(v, str) or not v.strip() or "TODO" in v:
            raise ValueError(f"instruction variant {k!r} is empty or still a TODO")
    return variants


def apply_instruction_override(messages, original, replacement):
    """Swap the instruction text inside already-built messages; it must occur exactly once."""
    hits = sum(m["content"].count(original) for m in messages)
    if hits != 1:
        raise ValueError(f"original instruction found {hits} times in the prompt (expected exactly 1); "
                         "paste the text exactly as it appears in src/prompts.py")
    return [{**m, "content": m["content"].replace(original, replacement)} for m in messages]


# ----------------------------------------------------------------------------- systems and plan
@dataclass(frozen=True)
class System:
    name: str
    model_id: str
    kind: str                      # "prompt" (Task 1, generated label) | "ft" (Task 2, LoRA, answer-token rule)
    instruction: str
    label_style: str = "01"
    shots: int = 0
    demo_order: str | None = None
    demo_seed: int = 0

    @property
    def tag(self):
        return self.model_id.split("/")[-1]


SYSTEMS = {s.name: s for s in (
    System("prompt_2b_zero", "Qwen/Qwen3.5-2B", "prompt", "semantic"),
    System("prompt_2b_few8", "Qwen/Qwen3.5-2B", "prompt", "semantic", shots=8, demo_order="neg_first"),
    System("prompt_08b_zero", "Qwen/Qwen3.5-0.8B", "prompt", "simple"),
    System("ft_2b", "Qwen/Qwen3.5-2B", "ft", "semantic"),
    System("ft_08b", "Qwen/Qwen3.5-0.8B", "ft", "semantic"),
)}


@dataclass(frozen=True)
class Job:
    system: str
    condition: str                 # name of the output file
    source: str                    # which .jsonl in ROB_DIR is predicted
    variant: str | None = None     # instruction variant, if any


def plan(systems, available, variants=()):
    """All (system, condition) runs for the conditions whose .jsonl exists; instruction variants only for the
    systems that use the `semantic` instruction (the variants paraphrase that text)."""
    jobs = []
    for s in systems:
        for c in CORE_CONDITIONS:
            if c in available:
                jobs.append(Job(s, c, c))
        if SYSTEMS[s].instruction == "semantic" and "clean" in available:
            jobs += [Job(s, f"instr_{v}", "clean", v) for v in variants]
    return jobs


def build_chats(system, rows, pool, override=None):
    from src.prompts import build_messages, sample_demonstrations
    chats = []
    for r in rows:
        demos = sample_demonstrations(pool, r, system.shots, system.demo_seed, system.demo_order) if system.shots else []
        msgs = build_messages(r, demos, instruction=system.instruction, label_style=system.label_style)
        if override:
            msgs = apply_instruction_override(msgs, *override)
        chats.append(msgs)
    return chats


# ----------------------------------------------------------------------------- decision rule of the fine-tuned models
def decide(lse0, lse1, lse_full):
    """Answer-token rule of Task 2 from log-sum-exp logits: (prediction, P(1 | answer), answer mass)."""
    prob1 = 1.0 / (1.0 + float(np.exp(lse0 - lse1)))
    mass = float(np.exp(np.logaddexp(lse0, lse1) - lse_full))
    return int(lse1 > lse0), prob1, mass


def agreement(pred_a, pred_b):
    a, b = np.asarray(pred_a), np.asarray(pred_b)
    return float((a == b).mean())


# ----------------------------------------------------------------------------- running one condition
FIELDS = ["example_id", "label", "prediction", "raw_output", "prob_paraphrase", "answer_mass"]


def run_condition(system, job_name, rows, pool, predictor, dest, batch_size, override=None, peak_vram=lambda: None):
    """Predict `rows`, write dest (csv) and dest.json (metrics, time, VRAM). Reuses a finished file."""
    dest = Path(dest)
    side = dest.with_suffix(".json")
    if dest.exists() and side.exists():
        with open(dest, newline="", encoding="utf-8") as f:
            done = [r["example_id"] for r in csv.DictReader(f)]
        if done == [r["example_id"] for r in rows]:
            return json.loads(side.read_text())
    chats = build_chats(system, rows, pool, override)
    t0, outs = time.time(), []
    for i in range(0, len(chats), batch_size):
        outs += predictor.predict(chats[i:i + batch_size])
    seconds = time.time() - t0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r, o in zip(rows, outs):
            w.writerow({"example_id": r["example_id"], "label": r["label"], **o})
    from src.metrics import classification_metrics
    result = {"system": system.name, "condition": job_name, "n": len(rows), "seconds": round(seconds, 2),
              "peak_vram_gib": peak_vram(),
              "metrics": classification_metrics([r["label"] for r in rows], [o["prediction"] for o in outs])}
    side.write_text(json.dumps(result, indent=1))
    return result


# ----------------------------------------------------------------------------- models (GPU; imported lazily)
class Bundle:
    """A Hugging Face model with its processor, loaded as in Task 1 (BF16, non-thinking mode, one A100)."""

    def __init__(self, model_id):
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        self.torch, self.model_id = torch, model_id
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.tokenizer = self.processor.tokenizer
        self.model = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map={"": 0}).eval()
        torch.cuda.reset_peak_memory_stats()

    def render(self, chat):
        try:
            out = self.processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=False)
        except TypeError:
            out = self.processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        return out[0] if isinstance(out, list) else out   # some versions return a one-element list

    def encode(self, chats, padding_side):
        self.tokenizer.padding_side = padding_side
        enc = self.tokenizer([self.render(c) for c in chats], return_tensors="pt", padding=True,
                             add_special_tokens=False)
        return enc.to(self.model.device)

    def generate(self, chats, max_new_tokens):
        enc = self.encode(chats, "left")
        with self.torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.pad_token_id)
        return self.tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def peak_vram_gib(self):
        return round(self.torch.cuda.max_memory_allocated() / 2 ** 30, 2)


class PromptPredictor:
    """Task 1 rule: greedy generation, strict label parser, invalid outputs (-1) count as errors."""

    def __init__(self, bundle, label_style):
        self.bundle, self.label_style = bundle, label_style

    def predict(self, chats):
        from src.prompts import parse_label
        return [{"prediction": parse_label(t, self.label_style), "raw_output": t.strip()}
                for t in self.bundle.generate(chats, 16)]


class FinetunedPredictor:
    """Task 2 rule: is the answer token `1` more likely than `0` after the prompt? (LoRA adapter on the base model)."""

    def __init__(self, bundle, adapter_dir, label_style):
        from peft import PeftModel
        from src.finetune import answer_token_ids
        self.bundle = bundle
        self.model = PeftModel.from_pretrained(bundle.model, str(adapter_dir)).eval()
        self.ids = answer_token_ids(bundle.tokenizer, label_style)

    def predict(self, chats):
        torch = self.bundle.torch
        enc = self.bundle.encode(chats, "right")             # right padding, as in training; read the last real token
        with torch.inference_mode():
            logits = self.model(**enc).logits
        last = enc["attention_mask"].sum(1) - 1
        row = logits[torch.arange(len(chats), device=logits.device), last].float()
        full = torch.logsumexp(row, -1)
        l0 = torch.logsumexp(row[:, self.ids[0]], -1)
        l1 = torch.logsumexp(row[:, self.ids[1]], -1)
        out = []
        for a, b, c in zip(l0.tolist(), l1.tolist(), full.tolist()):
            pred, prob1, mass = decide(a, b, c)
            out.append({"prediction": pred, "prob_paraphrase": round(prob1, 5), "answer_mass": round(mass, 5)})
        return out


def find_adapter(tag, run="final", root=Path("part3") / "results" / "finetune", override=None):
    """Locate the LoRA adapter saved by Task 2 (a folder with adapter_config.json)."""
    if override:
        return Path(override)
    base = Path(root) / tag / run
    hits = sorted({p.parent for p in base.glob("**/adapter_config.json")})
    if len(hits) != 1:
        raise FileNotFoundError(f"expected exactly one adapter under {base}, found {len(hits)}: {[str(h) for h in hits]}. "
                                f"Pass --adapter <system>=<dir> (find it with: find part3/results -name adapter_config.json)")
    return hits[0]


# ----------------------------------------------------------------------------- accuracy / confusion matrix (CPU only)
MATRIX_FILE = "accuracy_matrix.json"

# Column order and labels of the notebook heatmap: domain shift, paraphrases, stress tests.
CONDITION_LABELS = {
    "clean": "PAWS-Wiki (clean)",
    "ood_mrpc": "MRPC (news)",
    "ood_qqp": "QQP (questions)",
    "ood_handwritten": "Handwritten pairs",
    "para_s1": "Paraphrase sentence 1",
    "para_s2": "Paraphrase sentence 2",
    "swap_order": "Swapped order",
    "typos_5": "Typos 5%",
    "typos_15": "Typos 15%",
    "identical": "Identical pairs",
}
# Row order and labels (same names as the comparison tables of the notebook).
MODEL_LABELS = {
    "prompt_08b_zero": "Qwen3.5-0.8B prompt 0-shot",
    "prompt_2b_zero": "Qwen3.5-2B prompt 0-shot",
    "prompt_2b_few8": "Qwen3.5-2B prompt 8-shot",
    "ft_08b": "Qwen3.5-0.8B + LoRA",
    "ft_2b": "Qwen3.5-2B + LoRA",
}


def confusion_counts(labels, preds):
    """Rows = true label, columns = prediction. `invalid` = outputs that are neither 0 nor 1 (counted as errors)."""
    y, p = np.asarray(labels, dtype=int), np.asarray(preds, dtype=int)
    return {"tn": int(((y == 0) & (p == 0)).sum()), "fp": int(((y == 0) & (p == 1)).sum()),
            "fn": int(((y == 1) & (p == 0)).sum()), "tp": int(((y == 1) & (p == 1)).sum()),
            "invalid": int(((p != 0) & (p != 1)).sum())}


def read_prediction_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [int(float(r["label"])) for r in rows], [int(float(r["prediction"])) for r in rows]


def build_matrix(root):
    """Aggregate <root>/<system>/<condition>.csv into the structure read by the notebook.

    Any folder under `root` with CSVs (columns `label`, `prediction`) becomes a row, so the predictions of
    Projects 1-2 can be added by dropping e.g. <root>/P2 GRU/<condition>.csv. Only conditions available for
    EVERY model are kept, so that the matrix is complete (the notebook rejects missing values)."""
    root = Path(root)
    cells, instr = {}, {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        label = MODEL_LABELS.get(d.name, d.name)
        for c in CONDITION_LABELS:
            if (d / f"{c}.csv").exists():
                y, pred = read_prediction_csv(d / f"{c}.csv")
                cells.setdefault(label, {})[c] = {"n": len(y), **confusion_counts(y, pred)}
        for f in sorted(d.glob("instr_*.csv")):
            y, pred = read_prediction_csv(f)
            instr.setdefault(label, {})[f.stem[len("instr_"):]] = round(100 * float(np.mean(np.asarray(pred) == np.asarray(y))), 2)
    if not cells:
        raise FileNotFoundError(f"no <system>/<condition>.csv predictions found under {root}: run `run` first")
    order = {l: i for i, l in enumerate(MODEL_LABELS.values())}
    models = sorted(cells, key=lambda m: (order.get(m, len(order)), m))
    conditions = [c for c in CONDITION_LABELS if all(c in cells[m] for m in models)]
    for c in CONDITION_LABELS:
        gone = [m for m in models if c not in cells[m]]
        if gone and len(gone) < len(models):
            print(f"WARNING: condition {c!r} left out of the matrix, missing for: {gone}")
    if not conditions:
        raise ValueError("no condition is available for every model; check the CSVs under " + str(root))
    cell = lambda m, c: cells[m][c]
    out = {
        "models": models,
        "conditions": [CONDITION_LABELS[c] for c in conditions],
        "accuracy": [[round(100 * (cell(m, c)["tn"] + cell(m, c)["tp"]) / cell(m, c)["n"], 2) for c in conditions]
                     for m in models],
        "condition_ids": conditions,
        "n": [[cell(m, c)["n"] for c in conditions] for m in models],
        # confusion[i][j] belongs to models[i] x conditions[j]; rows of the 2x2 = true label, columns = prediction
        "confusion": [[{k: cell(m, c)[k] for k in ("tn", "fp", "fn", "tp", "invalid")} for c in conditions]
                      for m in models],
        # accuracy (%) under each paraphrase of the instruction (semantic-instruction systems only); not in the heatmap
        "instruction_variants": instr,
    }
    return out


def write_matrix(root, *dests):
    result = build_matrix(root)
    for dest in dests:
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / MATRIX_FILE).write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"matrix {len(result['models'])} models x {len(result['conditions'])} conditions -> {dest / MATRIX_FILE}")
    return result


# ----------------------------------------------------------------------------- orchestration
def _available():
    return {c for c in CORE_CONDITIONS if (ROB_DIR / f"{c}.jsonl").exists()}


def _load_variants():
    f = ROB_DIR / "instruction_paraphrases.json"
    return check_instruction_variants(json.loads(f.read_text())) if f.exists() else {}


def _predictor(system, bundle, adapters, cache):
    if system.name not in cache:
        cache[system.name] = (PromptPredictor(bundle, system.label_style) if system.kind == "prompt" else
                              FinetunedPredictor(bundle, find_adapter(system.tag, override=adapters.get(system.name)),
                                                 system.label_style))
    return cache[system.name]


def _by_model(system_names):
    """Group by base model; prompted systems first, because loading an adapter wraps the base model."""
    groups = {}
    for s in sorted(system_names, key=lambda n: (SYSTEMS[n].kind != "prompt", n)):
        groups.setdefault(SYSTEMS[s].model_id, []).append(s)
    return groups


def cmd_build(args):
    val = read_jsonl(DATA_DIR / "official_validation.jsonl")
    clean = make_clean_subset(val, N_CLEAN, 0)
    write_jsonl(clean, ROB_DIR / "clean.jsonl")
    for name, rows in make_stress_sets(clean).items():
        write_jsonl(rows, ROB_DIR / f"{name}.jsonl")
    print(f"clean + stress sets written ({len(clean)} pairs each) to {ROB_DIR}")
    try:
        for name, rows in load_glue_pairs().items():
            write_jsonl(rows, ROB_DIR / f"{name}.jsonl")
            print(f"{name}: {len(rows)} pairs")
    except Exception as err:                                  # offline, no cache...
        print(f"WARNING: GLUE datasets not loaded ({type(err).__name__}: {err}). Run `build` on the login node.")
    hand = ROB_DIR / "handwritten.jsonl"
    if hand.exists():
        write_jsonl(validate_pairs(read_jsonl(hand), "handwritten"), ROB_DIR / "ood_handwritten.jsonl")
        print("ood_handwritten written")
    variants = _load_variants()
    if variants:                                              # dry run: the original text must be found in the prompt
        from src.prompts import build_messages
        probe = {"example_id": "probe", "sentence1": "a b", "sentence2": "b a", "label": 0}
        msgs = build_messages(probe, [], instruction="semantic", label_style="01")
        for k, v in variants.items():
            apply_instruction_override(msgs, variants["original"], v)
        print(f"instruction variants OK: {sorted(variants)}")
    else:
        print("no instruction_paraphrases.json yet: instr_* runs are skipped")


def cmd_paraphrase(args):
    clean = read_jsonl(ROB_DIR / "clean.jsonl")
    bundle = Bundle(args.paraphraser)
    generated = {r["example_id"]: {} for r in clean}
    for side, col in (("s1", "sentence1"), ("s2", "sentence2")):
        for i in range(0, len(clean), args.batch_size):
            part = clean[i:i + args.batch_size]
            chats = [[{"role": "user", "content": PARAPHRASE_PROMPT.format(sentence=r[col])}] for r in part]
            for r, text in zip(part, bundle.generate(chats, 96)):
                generated[r["example_id"]][side] = clean_generation(text)
        print(f"paraphrased {side}", flush=True)
    (ROB_DIR / "generated_paraphrases.json").write_text(json.dumps(generated, ensure_ascii=False, indent=1))
    sets = build_input_paraphrase_sets(clean, generated)
    for name, rows in sets.items():
        write_jsonl(rows, ROB_DIR / f"{name}.jsonl")
        print(f"{name}: kept {len(rows)}/{len(clean)}")
    audit = audit_rows(clean, sets)
    with open(ROB_DIR / "paraphrase_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(audit[0]))
        w.writeheader()
        w.writerows(audit)
    print("fill meaning_preserved in paraphrase_audit.csv by hand (ok / bad) before reading any paraphrase result")


def _reference(system):
    sub = "official_test" if system.kind == "prompt" else "official_validation"
    names = {"prompt_2b_zero": "qwen_2b_zero.csv", "prompt_2b_few8": "qwen_2b_few8.csv", "prompt_08b_zero": "qwen_08b_zero.csv"}
    for root in (REPORT_DIR, Path("part3") / "results"):
        path = (root / "predictions" / names[system.name]) if system.kind == "prompt" else \
            (root / "finetune" / system.tag / "final" / sub / "predictions.csv")
        if path.exists():
            return sub, path
    return sub, None


def cmd_verify(args):
    """Gate: each frozen system must reproduce its saved Task 1/2 predictions with THIS code path."""
    pool = read_jsonl(DATA_DIR / "fit.jsonl") if any(SYSTEMS[s].shots for s in args.systems) else []
    failed = []
    adapters = dict(a.split("=", 1) for a in args.adapter)
    for model_id, names in _by_model(args.systems).items():
        bundle, cache = Bundle(model_id), {}
        for n in names:
            system = SYSTEMS[n]
            split, ref_path = _reference(system)
            if ref_path is None:
                print(f"[{n}] SKIP: no saved reference predictions found")
                continue
            ref = {}
            with open(ref_path, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    ref[r["example_id"]] = int(r["prediction"])
            rows = [r for r in read_jsonl(DATA_DIR / f"{split}.jsonl") if r["example_id"] in ref][:args.n]
            chats = build_chats(system, rows, pool)
            predictor, outs = _predictor(system, bundle, adapters, cache), []
            for i in range(0, len(chats), args.batch_size):
                outs += predictor.predict(chats[i:i + args.batch_size])
            agr = agreement([o["prediction"] for o in outs], [ref[r["example_id"]] for r in rows])
            ok = agr >= args.threshold
            print(f"[{n}] agreement with saved predictions on {len(rows)} {split} pairs: {agr:.3f} -> {'OK' if ok else 'FAIL'}")
            if not ok:
                failed.append(n)
        del bundle, cache
        import torch
        torch.cuda.empty_cache()
    if failed:
        print("VERIFY FAILED for", failed, "- prompt rendering or loading differs from Tasks 1/2; do not run.")
        sys.exit(1)


def cmd_run(args):
    available, variants = _available(), _load_variants()
    jobs = plan(args.systems, available, variants)
    if args.conditions:
        jobs = [j for j in jobs if j.condition in args.conditions]
    pool = read_jsonl(DATA_DIR / "fit.jsonl") if any(SYSTEMS[j.system].shots for j in jobs) else []
    adapters = dict(a.split("=", 1) for a in args.adapter)
    print(f"{len(jobs)} runs planned; conditions available: {sorted(available)}; instruction variants: {sorted(variants)}")
    for model_id, names in _by_model({j.system for j in jobs}).items():
        bundle, cache = Bundle(model_id), {}
        for n in names:
            system = SYSTEMS[n]
            for j in [j for j in jobs if j.system == n]:
                rows = validate_pairs(read_jsonl(ROB_DIR / f"{j.source}.jsonl"), j.source)
                override = (variants["original"], variants[j.variant]) if j.variant else None
                res = run_condition(system, j.condition, rows, pool, _predictor(system, bundle, adapters, cache),
                                    Path(args.out) / n / f"{j.condition}.csv", args.batch_size or (8 if system.kind == "ft" else 16),
                                    override, bundle.peak_vram_gib)
                m = res["metrics"]
                print(f"[{n}] {j.condition:22s} n={res['n']:5d} acc={m['accuracy']:.4f} invalid={m['invalid_rate']:.4f} "
                      f"{res['seconds']:.0f}s", flush=True)
        del bundle, cache
        import torch
        torch.cuda.empty_cache()
    try:
        cmd_matrix(args)                                      # the predictions are already on disk: never lose them
    except Exception as err:
        print(f"WARNING: accuracy_matrix.json not written ({type(err).__name__}: {err}); "
              "fix it and run `python -m src.robustness matrix` (no GPU needed)")


def cmd_matrix(args):
    """Rebuild accuracy_matrix.json from the CSVs already on disk (no model, no GPU)."""
    write_matrix(args.out, args.out, args.report_dir)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    q = sub.add_parser("paraphrase")
    q.add_argument("--paraphraser", default="Qwen/Qwen3.5-2B", help="ideally not the model being tested")
    q.add_argument("--batch-size", type=int, default=32)
    for name in ("verify", "run"):
        q = sub.add_parser(name)
        q.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
        q.add_argument("--adapter", action="append", default=[], metavar="SYSTEM=DIR")
        q.add_argument("--batch-size", type=int, default=None if name == "run" else 8)
        if name == "verify":
            q.add_argument("--n", type=int, default=300)
            q.add_argument("--threshold", type=float, default=0.97)
        else:
            q.add_argument("--conditions", nargs="*", default=[])
    for name in ("run", "matrix"):
        q = sub.choices[name] if name in sub.choices else sub.add_parser(name)
        q.add_argument("--out", default=str(OUT_DIR))
        q.add_argument("--report-dir", default=str(REPORT_DIR / "robustness"),
                        help="second copy of accuracy_matrix.json, where the notebook reads it")
    args = p.parse_args(argv)
    {"build": cmd_build, "paraphrase": cmd_paraphrase, "verify": cmd_verify, "run": cmd_run,
        "matrix": cmd_matrix}[args.cmd](args)


if __name__ == "__main__":
    main()