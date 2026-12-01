"""Project 3 Task 2: parameter-efficient fine-tuning of Qwen3.5 for PAWS (LoRA, QLoRA, full).

Shares the Task 1 contract, so prompting and fine-tuning are directly comparable:
  * data: part3/data/*.jsonl from src.data (fit / early_stop / selection / official_validation / official_test);
    the model trains on `fit`, monitors the loss on `early_stop`, configurations are compared on
    `selection`, and the official splits are used only for the frozen final model;
  * prompt: src.prompts.build_messages with the instruction and label style chosen in Task 1 (zero-shot format);
  * metrics: src.metrics.classification_metrics.

Prediction does not parse generated text: it compares the probabilities of the two answer tokens
(e.g. "A" and "B") at the answer position, so there are no invalid outputs and every pair gets
P(paraphrase). Training uses the same prompt followed by the gold answer token; by default the loss
is computed on the answer only.

Usage (one model load per configuration, results reused when they already exist):
  python -m src.finetune --stage pilot
  python -m src.finetune --stage untuned --instruction detailed --label-style AB   # base model, no training
  python -m src.finetune --stage seeds  --instruction detailed --label-style AB
  python -m src.finetune --stage search --instruction detailed --label-style AB
  python -m src.finetune --stage methods --instruction detailed --label-style AB --r 16 --targets attn
  python -m src.finetune --stage data    --instruction detailed --label-style AB --r 16 --targets attn
  python -m src.finetune --stage final   --instruction detailed --label-style AB --r 16 --targets attn --frozen-final
  python -m src.finetune --stage final_seeds ... --frozen-final       # same configuration, seeds 1 and 2
--instruction and --label-style are required (except for the pilot) and must be the choice of Task 1 E1.
Outputs: part3/results/finetune/<model>/<run>/<split>/{config.json, metrics.json, predictions.csv,
log_history.json} and, for the final model, adapter/.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .data import fixed_eval_subset, read_jsonl
from .metrics import classification_metrics
from .prompts import build_messages, valid_label_tokens

# LoRA target modules of the TEXT model (vision tower excluded). Qwen3.5 is a hybrid model: in each
# block of four layers, three use linear attention (in_proj_qkv, in_proj_z, out_proj) and one uses
# standard attention (q_proj, k_proj, v_proj, o_proj). "attn" adapts the token-mixing projections of
# all layers, "mlp" the feed-forward layers, "all" both. The same names cover Qwen2/3 and Llama.
_MIXING = "q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj"
_MLP = "gate_proj|up_proj|down_proj"
_TEXT = r"^(?!.*(?:visual|mtp))"        # never the vision tower or the multi-token-prediction head
LORA_TARGETS = {
    "qkvo": _TEXT + r".*\.(q_proj|k_proj|v_proj|o_proj)$",   # exactly the tutorial's modules
    "attn": _TEXT + rf".*\.({_MIXING})$",
    "mlp": _TEXT + rf".*\.({_MLP})$",
    "all": _TEXT + rf".*\.({_MIXING}|{_MLP})$",
}
TRAIN_SUBSET_SEED = 1234          # the same training subset for every configuration of a stage


@dataclass(frozen=True)
class FTConfig:
    name: str
    mode: str = "lora"                   # lora | qlora | full
    r: int = 8
    lora_alpha: int | None = None        # default 2r: the size of the update stays comparable across ranks
    lora_dropout: float = 0.05
    targets: str = "attn"                # attn | mlp | all
    loss: str = "answer"                 # answer: learn the answer token only; full: the whole sequence
    lr: float = 2e-4
    epochs: float = 1.0
    batch_size: int = 16
    grad_accum: int = 2                  # effective batch 32
    gradient_checkpointing: bool = False
    train_size: int | None = None        # None = the whole fit split
    seed: int = 0
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0


def plan(stage: str, base: FTConfig, search_size: int) -> list[FTConfig]:
    """Configurations of each stage. `base` holds the settings chosen so far (from the command line)."""
    small = replace(base, train_size=search_size)
    if stage == "pilot":
        return [replace(base, name="pilot", train_size=200)]
    if stage == "untuned":     # step 0: the base model, no training, scored exactly like the fine-tuned ones
        return [replace(base, name="untuned_zero_shot", mode="none", train_size=0)]
    if stage == "seeds":       # training noise of the reference configuration
        return [replace(small, name=f"base_seed{s}", seed=s) for s in (0, 1, 2)]
    if stage == "search":      # one factor at a time around the reference (= base_seed0)
        return [replace(small, name="r4", r=4), replace(small, name="r16", r=16), replace(small, name="r32", r=32),
                replace(small, name="targets_qkvo", targets="qkvo"),
                replace(small, name="targets_mlp", targets="mlp"), replace(small, name="targets_all", targets="all"),
                replace(small, name="lr5e-5", lr=5e-5), replace(small, name="lr5e-4", lr=5e-4),
                replace(small, name="loss_full_sequence", loss="full")]
    if stage == "methods":     # method and settings that change resources, with the chosen LoRA settings
        return [replace(small, name="method_lora"),
                replace(small, name="method_qlora", mode="qlora"),
                replace(small, name="method_full", mode="full", lr=2e-5, gradient_checkpointing=True,
                        batch_size=8, grad_accum=4),
                replace(small, name="res_gradient_checkpointing", gradient_checkpointing=True),
                replace(small, name="res_microbatch4", batch_size=4, grad_accum=8)]
    if stage == "data":        # learning curve; small sets get more epochs to make enough updates
        return [replace(base, name="data_100", train_size=100, epochs=10),
                replace(base, name="data_500", train_size=500, epochs=5),
                replace(base, name="data_1000", train_size=1000, epochs=3),
                replace(base, name="data_5000", train_size=5000),
                replace(base, name="data_20000", train_size=20000),
                replace(base, name="data_all", train_size=None)]
    if stage == "final":
        return [replace(base, name="final", train_size=None)]
    if stage == "final_seeds":  # the frozen final configuration with two more seeds: uncertainty of the test result
        return [replace(base, name=f"final_seed{s}", train_size=None, seed=s) for s in (1, 2)]
    raise ValueError(f"Unknown stage {stage}")


# ------------------------------------------------------------------ model

def load_model(model_id: str, mode: str):
    """Returns (model, tokenizer, chat): `chat` renders the chat template. For Qwen3.5 it is the processor,
    exactly as in Task 1 (src.inference), so both tasks see the same prompt string."""
    import torch
    import transformers
    from transformers import AutoConfig, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    config = AutoConfig.from_pretrained(model_id)
    multimodal = hasattr(config, "vision_config")
    chat = tokenizer
    if multimodal:
        from transformers import AutoProcessor
        chat = check_chat_template(AutoProcessor.from_pretrained(model_id), tokenizer)
    if multimodal:
        auto = getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForImageTextToText
    else:
        auto = transformers.AutoModelForCausalLM
    cuda = torch.cuda.is_available()
    kwargs = {}
    if mode == "qlora":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
        kwargs["device_map"] = {"": 0}
    elif mode == "full":
        kwargs["dtype"] = torch.float32              # fp32 master weights, bf16 autocast in training
    else:
        kwargs["dtype"] = torch.bfloat16 if cuda else torch.float32
    from packaging.version import Version
    version = Version(transformers.__version__)
    if "dtype" in kwargs and version < Version("4.56"):
        kwargs["torch_dtype"] = kwargs.pop("dtype")          # older name of the same argument
    if version < Version("5"):
        kwargs["low_cpu_mem_usage"] = True                   # default (and removed) from transformers 5 on
    model = auto.from_pretrained(model_id, **kwargs)
    if mode != "qlora":
        model.to("cuda" if cuda else "cpu")
    return model, tokenizer, chat


def check_chat_template(processor, tokenizer):
    """Task 1 renders prompts with the processor. Use it too, but check that it gives the same text as the
    tokenizer's template (they are the same file for Qwen3.5); fall back to the tokenizer if it cannot render."""
    probe = build_messages({"sentence1": "One.", "sentence2": "Two.", "label": 0}, [], "simple", "AB")
    try:
        a = _render(processor, probe, add_generation_prompt=True)
    except Exception as e:                                     # noqa: BLE001
        print(f"WARNING: the processor cannot render the chat template ({e!r}); using the tokenizer's", flush=True)
        return tokenizer
    try:
        same = a == _render(tokenizer, probe, add_generation_prompt=True)
    except Exception:                                          # noqa: BLE001
        same = None
    print(f"chat template: processor (as in Task 1); identical to the tokenizer's: {same}", flush=True)
    return processor


def load_finetuned(adapter_dir: str | Path, model_id: str = "Qwen/Qwen3.5-2B"):
    """For later tasks (OOD, paraphrases, stress tests): the final model, ready for `score`.

        model, tok, chat, prompt = load_finetuned("part3/results/finetune/Qwen3.5-2B/final/adapter")
        p_pos, mass, greedy = score(model, tok, rows, prompt["instruction"], prompt["label_style"], chat=chat)

    `rows` are dicts with sentence1, sentence2 (and label). `prompt` is the instruction and label style the
    adapter was trained with (read from the final run's config.json)."""
    from peft import PeftModel
    adapter_dir = Path(adapter_dir)
    model, tokenizer, chat = load_model(model_id, "lora")
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    configs = sorted(adapter_dir.parent.glob("*/config.json"))
    prompt = {}
    if configs:
        c = json.loads(configs[0].read_text())
        prompt = {"instruction": c["instruction"], "label_style": c["label_style"]}
    return model, tokenizer, chat, prompt


def count_parameters(model) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return int(trainable), int(total)


def prepare_for_training(model, cfg: FTConfig):
    if cfg.mode in ("lora", "qlora"):
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        if cfg.mode == "qlora":
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.gradient_checkpointing)
        model = get_peft_model(model, LoraConfig(
            r=cfg.r, lora_alpha=cfg.lora_alpha or 2 * cfg.r, lora_dropout=cfg.lora_dropout,
            target_modules=LORA_TARGETS[cfg.targets], bias="none", task_type="CAUSAL_LM"))
        report_lora_modules(model, cfg.targets)
    elif cfg.mode == "none":                         # untuned base model: nothing is trained
        for p in model.parameters():
            p.requires_grad = False
        return model
    else:                                            # full fine-tuning of the text model only
        for name, p in model.named_parameters():
            p.requires_grad = "visual" not in name
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if cfg.mode != "full":
            model.enable_input_require_grads()
    return model


def report_lora_modules(model, targets: str) -> None:
    """Log which projections received a LoRA adapter, so the pilot shows that the hybrid layers are covered."""
    from collections import Counter
    leaves = Counter(n.split(".")[-1] for n, m in model.named_modules() if hasattr(m, "lora_A"))
    print("LoRA adapters per projection:", dict(sorted(leaves.items())), flush=True)
    if targets in ("attn", "all") and not leaves.keys() & {"in_proj_qkv", "in_proj_z", "out_proj"}:
        print("WARNING: no linear-attention projection matched; 'attn' only adapts the standard-attention "
              "layers. Check the module names with model.named_modules().", flush=True)


# ------------------------------------------------------------------ prompts and encoding

def _render(chat, messages, **kw) -> str:
    out = chat.apply_chat_template(messages, tokenize=False, enable_thinking=False, **kw)
    return out[0] if isinstance(out, list) else out


def prompt_text(chat, messages) -> str:
    """The prompt string as Task 1 builds it (`chat` = the processor for Qwen3.5, or a tokenizer)."""
    return _render(chat, messages, add_generation_prompt=True)


def prompt_fingerprint(instruction: str, label_style: str) -> str:
    """Hash of the prompt text: results made with an edited instruction are never silently reused."""
    import hashlib
    probe = {"sentence1": "<s1>", "sentence2": "<s2>", "label": 0}
    return hashlib.sha1(json.dumps(build_messages(probe, [], instruction, label_style)).encode()).hexdigest()[:12]


def encode_example(tokenizer, row: dict, instruction: str, label_style: str, loss: str, chat=None) -> dict:
    """Prompt (exactly as in Task 1, zero-shot) + gold answer token + end of turn."""
    chat = chat or tokenizer
    messages = build_messages(row, [], instruction, label_style)
    answer = valid_label_tokens(label_style)[row["label"]]
    p_text = prompt_text(chat, messages)
    full = _render(chat, messages + [{"role": "assistant", "content": answer}])
    suffix = full[len(p_text):] if full.startswith(p_text) else answer + tokenizer.eos_token
    p_ids = tokenizer(p_text, add_special_tokens=False)["input_ids"]
    s_ids = tokenizer(suffix, add_special_tokens=False)["input_ids"]
    labels = ([-100] * len(p_ids) if loss == "answer" else list(p_ids)) + s_ids
    return {"input_ids": p_ids + s_ids, "labels": labels, "template_fallback": not full.startswith(p_text)}


def show_encoding(tokenizer, item: dict) -> None:
    """Log one training sequence and the tokens that carry the loss (check in the pilot log)."""
    trained = [t for t, l in zip(item["input_ids"], item["labels"]) if l != -100]
    print("---- first training sequence ----\n" + tokenizer.decode(item["input_ids"]) +
          "\n---- tokens with loss: " + repr(tokenizer.decode(trained)) +
          ("  (chat template fallback used!)" if item["template_fallback"] else "") + "\n----", flush=True)


def answer_token_ids(tokenizer, label_style: str) -> dict[int, list[int]]:
    """Token ids of each answer ("A" and " A", ...). Only spellings that are ONE token count: Qwen splits digits
    from a preceding space (" 0" = " " + "0"), and the shared " " must not be read as an answer."""
    out = {}
    for label, token in enumerate(valid_label_tokens(label_style)):
        ids = [tokenizer(v, add_special_tokens=False)["input_ids"] for v in (token, " " + token)]
        out[label] = sorted({i[0] for i in ids if len(i) == 1})
        if not out[label]:
            raise RuntimeError(f"Answer {token!r} is not a single token for this tokenizer")
    if set(out[0]) & set(out[1]):
        raise RuntimeError("The two answer labels share a token")
    return out


class PadCollator:
    """Right padding: real tokens never attend to padding (also safe for linear-attention layers)."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch
        width = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), width), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            labels[i, :n] = torch.tensor(b["labels"])
            mask[i, :n] = 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}


class ListDataset:
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


# ------------------------------------------------------------------ prediction

def score(model, tokenizer, rows: list[dict], instruction: str, label_style: str, batch_size: int = 8,
          chat=None):
    """Returns three arrays, one value per row:
      * p_pos: P(paraphrase) = p(pos answer) / (p(pos) + p(neg)) at the answer position (the classifier we use);
      * mass: p(pos) + p(neg), close to 1 when the model answers in the expected format;
      * greedy: the label of the most probable next token over the WHOLE vocabulary, or -1 if it is not an
        answer token. This is the first token Task 1's greedy decoding would generate, so it gives a
        Task-1-style prediction (with an invalid rate) from the same forward pass."""
    import torch

    chat = chat or tokenizer
    device = next(model.parameters()).device
    answers = answer_token_ids(tokenizer, label_style)
    to_label = {t: lab for lab, ts in answers.items() for t in ts}
    prompts = [tokenizer(prompt_text(chat, build_messages(r, [], instruction, label_style)),
                         add_special_tokens=False)["input_ids"] for r in rows]
    p_pos, mass, greedy = np.zeros(len(rows)), np.zeros(len(rows)), np.full(len(rows), -1)
    order = np.argsort([len(p) for p in prompts])
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            seqs = [prompts[i] for i in idx]
            width = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), width), tokenizer.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(seqs), width), dtype=torch.long)
            for j, s in enumerate(seqs):
                ids[j, :len(s)] = torch.tensor(s)
                att[j, :len(s)] = 1
            logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
            last = torch.tensor([len(s) - 1 for s in seqs], device=logits.device)
            logp = torch.log_softmax(logits[torch.arange(len(seqs), device=logits.device), last].float(), -1)
            pos = torch.logsumexp(logp[:, answers[1]], -1)
            neg = torch.logsumexp(logp[:, answers[0]], -1)
            p_pos[idx] = torch.sigmoid(pos - neg).cpu().numpy()
            mass[idx] = (pos.exp() + neg.exp()).cpu().numpy()
            greedy[idx] = [to_label.get(int(t), -1) for t in logp.argmax(-1).tolist()]
    return p_pos, mass, greedy


# ------------------------------------------------------------------ one configuration

class Meter:
    def __enter__(self):
        import torch
        self.cuda = torch.cuda.is_available()
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.t0 = time.monotonic()
        return self

    def __exit__(self, *exc):
        import torch
        if self.cuda:
            torch.cuda.synchronize()
        self.seconds = time.monotonic() - self.t0
        self.peak_gib = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3) if self.cuda else None
        return False


def run_config(cfg: FTConfig, args, data: dict, eval_splits: list[str]) -> dict:
    import torch
    from transformers import Trainer, TrainingArguments, set_seed

    model_tag = args.model_id.split("/")[-1]
    out_root = Path(args.output_dir) / model_tag / cfg.name
    identity = {"model_id": args.model_id, "config": asdict(cfg), "instruction": args.instruction,
                "label_style": args.label_style, "eval_limit": args.eval_limit,
                "prompt_sha1": prompt_fingerprint(args.instruction, args.label_style)}
    done = {s: out_root / s / "metrics.json" for s in eval_splits}
    if all(f.exists() for f in done.values()) and not args.overwrite:
        old = json.loads((out_root / eval_splits[0] / "config.json").read_text())
        if {k: old.get(k) for k in identity} != json.loads(json.dumps(identity)):
            raise RuntimeError(f"Refusing to reuse mismatching results in {out_root} (different settings or "
                               "prompt text): use --overwrite")
        print(f"Reusing {out_root}", flush=True)
        return {s: json.loads(f.read_text()) for s, f in done.items()}

    set_seed(cfg.seed)
    train = cfg.mode != "none"
    fit = fixed_eval_subset(data["fit"], cfg.train_size, TRAIN_SUBSET_SEED) if train else []
    stop = fixed_eval_subset(data["early_stop"], args.early_stop_limit or None, 2026) if train else []
    print(f"\n=== {cfg.name}: {cfg.mode}, train {len(fit):,} pairs, monitor {len(stop):,}", flush=True)

    model, tokenizer, chat = load_model(args.model_id, "lora" if cfg.mode == "none" else cfg.mode)
    model = prepare_for_training(model, cfg)
    trainable, total = count_parameters(model)
    print(f"trainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.3f}%)", flush=True)

    status, steps, history, best_loss = "ok", 0, [], None
    train_meter = Meter()
    train_meter.seconds, train_meter.peak_gib = 0.0, None
    if train:
        enc = lambda rows: ListDataset([encode_example(tokenizer, r, args.instruction, args.label_style, cfg.loss,
                                                       chat) for r in rows])
        train_ds, stop_ds = enc(fit), enc(stop)
        show_encoding(tokenizer, train_ds[0])
        lengths = [len(x["input_ids"]) for x in train_ds.items]
        print(f"sequence length: mean {np.mean(lengths):.0f}, max {max(lengths)} tokens", flush=True)
        steps = int(np.ceil(len(train_ds) / (cfg.batch_size * cfg.grad_accum)) * cfg.epochs)
        keep_best = cfg.mode != "full" and len(stop_ds) > 0          # adapters are small to checkpoint
        eval_steps = max(10, steps // args.evals_per_run)
        targs = TrainingArguments(
            output_dir=str(out_root / "checkpoints"), num_train_epochs=cfg.epochs,
            per_device_train_batch_size=cfg.batch_size, per_device_eval_batch_size=args.eval_batch_size,
            gradient_accumulation_steps=cfg.grad_accum, learning_rate=cfg.lr, weight_decay=cfg.weight_decay,
            warmup_steps=int(round(cfg.warmup_ratio * steps)), lr_scheduler_type="linear",
            logging_steps=max(1, eval_steps // 4), eval_strategy="steps" if len(stop_ds) else "no",
            eval_steps=eval_steps, save_strategy="steps" if keep_best else "no", save_steps=eval_steps,
            save_total_limit=1, load_best_model_at_end=keep_best, metric_for_best_model="eval_loss",
            greater_is_better=False, bf16=torch.cuda.is_available(), seed=cfg.seed, report_to="none",
            remove_unused_columns=False, dataloader_num_workers=0)
        trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=stop_ds or None,
                          data_collator=PadCollator(tokenizer.pad_token_id))
        try:
            with train_meter:
                trainer.train()
        except torch.cuda.OutOfMemoryError:
            # Running out of memory is itself a resource result (e.g. full fine-tuning on one A100)
            status = "out_of_memory"
            train_meter.seconds = float("nan")
            train_meter.peak_gib = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)
            print(f"OUT OF MEMORY while training {cfg.name}", flush=True)
        model = trainer.model
        history, best_loss = trainer.state.log_history, trainer.state.best_metric
        del trainer

    results = {}
    for split in eval_splits:
        out_dir = out_root / split
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = fixed_eval_subset(data[split], args.eval_limit or None, 2026) if split == "selection" else data[split]
        metrics = {"status": status}
        if status == "ok":
            with Meter() as eval_meter:
                p_pos, mass, greedy = score(model, tokenizer, rows, args.instruction, args.label_style,
                                            args.eval_batch_size, chat)
            y = [r["label"] for r in rows]
            pred = (p_pos >= 0.5).astype(int)
            metrics.update(classification_metrics(y, pred.tolist()))
            g = classification_metrics(y, greedy.tolist())      # Task-1-style decision (invalid = error)
            metrics.update({"greedy_accuracy": g["accuracy"], "greedy_macro_f1": g["macro_f1"],
                            "greedy_invalid_rate": g["invalid_rate"],
                            "eval_minutes": round(eval_meter.seconds / 60, 2), "eval_peak_gib": eval_meter.peak_gib,
                            "mean_answer_mass": float(mass.mean())})
            import pandas as pd
            pd.DataFrame({"example_id": [r["example_id"] for r in rows], "label": y,
                          "prediction": pred, "p_paraphrase": p_pos, "answer_mass": mass,
                          "greedy_prediction": greedy}).to_csv(out_dir / "predictions.csv", index=False)
        metrics.update({
            "train_minutes": round(train_meter.seconds / 60, 2), "train_peak_gib": train_meter.peak_gib,
            "trainable_params": trainable, "total_params": total, "trainable_pct": 100 * trainable / total,
            "n_train": len(fit), "optimizer_steps": steps, "best_eval_loss": best_loss,
            "final_train_loss": next((h["loss"] for h in reversed(history) if "loss" in h), None),
        })
        config = {**identity, "split": split, "n_eval": len(rows),
                  "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                  "transformers": __import__("transformers").__version__}
        (out_dir / "config.json").write_text(json.dumps(config, indent=2))
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        (out_dir / "log_history.json").write_text(json.dumps(history, indent=2))
        results[split] = metrics
        if status == "ok":
            print(f"{cfg.name} [{split}]: Acc {metrics['accuracy']:.4f}, Macro-F1 {metrics['macro_f1']:.4f} "
                  f"(greedy: Acc {metrics['greedy_accuracy']:.4f}, invalid {metrics['greedy_invalid_rate']:.3f}), "
                  f"answer mass {metrics['mean_answer_mass']:.3f}, train {metrics['train_minutes']} min, "
                  f"peak {metrics['train_peak_gib']} GiB", flush=True)

    if args.save_adapter and status == "ok" and train:
        target = out_root / ("adapter" if cfg.mode != "full" else "model")
        model.save_pretrained(target)
        tokenizer.save_pretrained(target)
        print(f"saved {target}", flush=True)
    import shutil
    shutil.rmtree(out_root / "checkpoints", ignore_errors=True)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def main():
    p = argparse.ArgumentParser(description="Project 3 Task 2: fine-tuning Qwen3.5 on PAWS")
    p.add_argument("--stage", required=True, choices=["pilot", "untuned", "seeds", "search", "methods", "data", "final", "final_seeds"])
    p.add_argument("--model-id", default="Qwen/Qwen3.5-2B")
    p.add_argument("--data-dir", default="part3/data")
    p.add_argument("--output-dir", default="part3/results/finetune")
    # prompt: REQUIRED (except for the pilot), the instruction and label style chosen in Task 1 E1
    p.add_argument("--instruction", choices=["simple", "detailed", "semantic"], default=None)
    p.add_argument("--label-style", choices=["AB", "01"], default=None)
    # settings chosen so far (defaults = the tutorial's LoRA configuration)
    p.add_argument("--mode", choices=["lora", "qlora", "full"], default="lora")
    p.add_argument("--r", type=int, default=8)
    p.add_argument("--targets", choices=list(LORA_TARGETS), default="attn")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--loss", choices=["answer", "full"], default="answer")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    # budget
    p.add_argument("--search-size", type=int, default=8000,
                   help="training pairs for the seeds/search/methods stages (the final model uses all of fit)")
    p.add_argument("--eval-limit", type=int, default=0, help="selection pairs to evaluate (0 = all)")
    p.add_argument("--early-stop-limit", type=int, default=1000, help="early_stop pairs to monitor (0 = all)")
    p.add_argument("--evals-per-run", type=int, default=8, help="loss evaluations on early_stop per run")
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--only", nargs="*", default=None, help="run only these configuration names of the stage")
    p.add_argument("--save-adapter", action="store_true", help="save the trained adapter (always on for final)")
    p.add_argument("--frozen-final", action="store_true",
                   help="required for --stage final; with --stage untuned, scores the base model on the official splits")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.stage in ("final", "final_seeds") and not args.frozen_final:
        p.error("The official splits are used only for the frozen final model: add --frozen-final")
    if args.frozen_final and args.stage not in ("final", "final_seeds", "untuned"):
        p.error("--frozen-final only applies to --stage final, final_seeds or untuned")
    if args.instruction is None or args.label_style is None:
        if args.stage != "pilot":
            p.error("Pass --instruction and --label-style as chosen in Task 1 E1 (part3/1_prompting.ipynb); "
                    "every fine-tuning run uses that prompt")
        args.instruction, args.label_style = args.instruction or "detailed", args.label_style or "AB"
    args.save_adapter = args.save_adapter or args.stage == "final"
    eval_splits = ["official_validation", "official_test"] if args.frozen_final else ["selection"]
    if args.stage == "pilot":
        args.eval_limit, args.early_stop_limit = args.eval_limit or 100, min(args.early_stop_limit or 100, 100)

    root = Path(args.data_dir)
    needed = ["fit", "early_stop"] + eval_splits
    missing = [s for s in needed if not (root / f"{s}.jsonl").exists()]
    if missing:
        p.error(f"Missing {missing} in {root}. First run: python -m src.data --output {root}")
    data = {s: read_jsonl(root / f"{s}.jsonl") for s in needed}

    base = FTConfig(name="base", mode=args.mode, r=args.r, targets=args.targets, lr=args.lr, loss=args.loss,
                    epochs=args.epochs, batch_size=args.batch_size, grad_accum=args.grad_accum)
    configs = plan(args.stage, base, args.search_size)
    if args.only:
        configs = [c for c in configs if c.name in args.only]
    import torch
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", flush=True)
    failed = []
    for cfg in configs:
        try:
            run_config(cfg, args, data, eval_splits)
        except Exception:                   # one broken configuration must not cost the rest of the job
            import traceback
            traceback.print_exc()
            print(f"FAILED {cfg.name}: continuing with the next configuration", flush=True)
            failed.append(cfg.name)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"Configurations that failed (see the traceback above): {failed}")


if __name__ == "__main__":
    main()
