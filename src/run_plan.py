"""Run Task 1 configurations on Snellius, one model load per job.

Usage: python -m src.run_plan --stage pilot --limit 30
Run --stage zero first, inspect results, then select --instruction for later stages.
Neither official_validation nor official_test is used for model selection.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .data import fixed_eval_subset, read_jsonl
from .inference import Decoding
from .metrics import classification_metrics
from .prompts import build_messages, parse_label, sample_demonstrations


@dataclass(frozen=True)
class Spec:
    name: str
    instruction: str
    shots: int
    label_style: str = "AB"
    demo_seed: int = 0
    demo_order: str = "shuffle"
    strategy: str = "greedy"
    temperature: float = 0.7
    top_p: float = 0.9
    generation_seed: int = 42


def plan(stage: str, instruction: str, shots: int, seed: int, label_style: str = "AB") -> list[Spec]:
    if stage == "pilot":
        return [Spec(name="pilot_simple_0shot", instruction="simple", shots=0)]
    if stage == "zero":
        return [
            Spec(f"zero_{i}_{style}", i, 0, label_style=style)
            for i in ("simple", "detailed", "semantic")
            for style in ("AB", "01")
        ]
    if stage == "shots":
        return [
            Spec(
                f"shots_{n}_{label_style}",
                instruction,
                n,
                label_style=label_style,
            )
            for n in (0, 2, 4, 8)
        ]
    
    if stage == "demo":
        return [
            Spec(
                f"demo_seed_{i}_{label_style}",
                instruction,
                shots,
                label_style=label_style,
                demo_seed=i,
            )
            for i in (0, 1, 2)
        ] + [
            Spec(
                f"demo_order_{order}_{label_style}",
                instruction,
                shots,
                label_style=label_style,
                demo_seed=0,
                demo_order=order,
            )
            for order in ("pos_first", "neg_first", "reverse")
        ]

    if stage == "decoding":
        return [
            Spec(
                f"greedy_{label_style}",
                instruction,
                shots,
                label_style=label_style,
                demo_seed=seed,
            )
        ] + [
            Spec(
                f"sample_{i}_{label_style}",
                instruction,
                shots,
                label_style=label_style,
                demo_seed=seed,
                strategy="sampling",
                generation_seed=i,
                temperature=0.7,
                top_p=0.9,
            )
            for i in (0, 1, 2)
        ]


    if stage == "size":
        return [
            Spec(
                f"size_zero_{label_style}",
                instruction,
                0,
                label_style=label_style,
            ),
            Spec(
                f"size_few_{shots}_neg_first_{label_style}",
                instruction,
                shots,
                label_style=label_style,
                demo_seed=seed,
                demo_order="neg_first",
            ),
        ]

    if stage == "final":
        return [
            Spec(
                f"final_zero_{label_style}",
                instruction,
                0,
                label_style=label_style,
            ),
            Spec(
                f"final_few_{shots}_neg_first_{label_style}",
                instruction,
                shots,
                label_style=label_style,
                demo_seed=seed,
                demo_order="neg_first",
            ),
        ]

    raise ValueError(f"Unknown stage: {stage}")


def run_one(spec: Spec, examples: list[dict], demos: list[dict], generator, batch_size: int,
            out_file: Path, overwrite: bool = False) -> dict:
    import pandas as pd
    out_file.parent.mkdir(parents=True, exist_ok=True)

    metadata = {"model_id": generator.model_id, "spec": asdict(spec),
                "eval_n": len(examples), "eval_ids": [r["example_id"] for r in examples]}
    meta_file = out_file.with_suffix(".json")
    if out_file.exists() and meta_file.exists() and not overwrite:
        old = json.loads(meta_file.read_text())
        if old.get("input_config") != metadata:
            raise RuntimeError(f"Refusing to overwrite mismatching cached run: {out_file}")
        print(f"Reusing existing run {out_file}", flush=True)
        return old["metrics"]

    # Checkpoint after every batch: a short Slurm walltime or a transient error
    # should never force us to pay for already completed generations again.
    partial = out_file.with_suffix(".partial.csv")
    progress_file = out_file.with_suffix(".partial.json")
    if overwrite:
        partial.unlink(missing_ok=True)
        progress_file.unlink(missing_ok=True)
    if partial.exists() != progress_file.exists():
        raise RuntimeError(f"Incomplete checkpoint metadata for {out_file}; inspect partial files")
    records = []
    total_gen_seconds = 0.0
    if partial.exists():
        previous = json.loads(progress_file.read_text())
        if previous.get("input_config") != metadata:
            raise RuntimeError(f"Partial run uses a different config: {out_file}")
        records = pd.read_csv(partial).to_dict(orient="records")
        expected_ids = [r["example_id"] for r in examples[:len(records)]]
        if [r["example_id"] for r in records] != expected_ids:
            raise RuntimeError(f"Partial checkpoint example IDs do not match {out_file}")
        total_gen_seconds = previous.get("generation_seconds", 0.0)
        print(f"Resuming {spec.name}: {len(records)}/{len(examples)} completed", flush=True)
    t0 = time.monotonic()
    for i in range(len(records), len(examples), batch_size):
        chunk = examples[i:i + batch_size]
        chats, demo_ids = [], []
        for row in chunk:
            chosen = sample_demonstrations(demos, row, spec.shots, spec.demo_seed, spec.demo_order)
            chats.append(build_messages(row, chosen, spec.instruction, spec.label_style))
            demo_ids.append([ex["example_id"] for ex in chosen])
        decoding = Decoding(strategy=spec.strategy, temperature=spec.temperature,
                            top_p=spec.top_p, seed=spec.generation_seed + i // batch_size)
        answers, elapsed = generator.generate_batch(chats, decoding)
        total_gen_seconds += elapsed
        if len(answers) != len(chunk):
            raise RuntimeError("Wrong number of generated answers")
        new_records = []
        for row, answer, used in zip(chunk, answers, demo_ids):
            new_records.append({"example_id": row["example_id"], "label": row["label"],
                            "prediction": parse_label(answer, spec.label_style), "raw_output": answer,
                            "sentence1": row["sentence1"], "sentence2": row["sentence2"],
                            "demo_ids": json.dumps(used), "instruction": spec.instruction,
                            "shots": spec.shots, "model_id": generator.model_id})
        pd.DataFrame(new_records).to_csv(partial, mode="a", header=not partial.exists(), index=False)
        records.extend(new_records)
        progress_file.write_text(json.dumps({"input_config": metadata,
                                             "generation_seconds": total_gen_seconds}))
        if (i // batch_size + 1) % 10 == 0 or i + batch_size >= len(examples):
            print(f"  {spec.name}: {min(i+batch_size,len(examples))}/{len(examples)} pairs", flush=True)
    metrics = classification_metrics([r["label"] for r in records], [r["prediction"] for r in records])
    out_file.parent.mkdir(parents=True, exist_ok=True)
    # Atomic rename on completion; delete the resumable progress marker afterward.
    partial.replace(out_file)
    progress_file.unlink(missing_ok=True)
    meta = {"input_config": metadata, "metrics": metrics,
            "generation_seconds": round(total_gen_seconds, 2),
            "wall_seconds": round(time.monotonic()-t0, 2),
            "peak_vram_gib": generator.peak_vram_gib()}
    meta_file.write_text(json.dumps(meta, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Project 3 Task 1: Qwen3.5 prompting")
    parser.add_argument("--stage", choices=["pilot", "zero", "shots", "demo", "decoding", "size", "final"], required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--data-dir", default="part3/data")
    parser.add_argument("--output-dir", default="part3/results/prompting")
    parser.add_argument("--split", choices=["selection", "official_validation", "official_test"], default="selection")
    parser.add_argument("--limit", type=int, default=500, help="Use e.g. 50 for pilot; 0 for entire split")
    parser.add_argument("--subset-seed", type=int, default=2026)
    parser.add_argument("--instruction", choices=["simple", "detailed", "semantic"], default="detailed")
    parser.add_argument("--shots", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0, help="Selected few-shot demonstration seed")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--frozen-final", action="store_true", help="Required for official test/validation evaluation")
    parser.add_argument("--label-style", choices=["AB", "01"], default="AB")
    args = parser.parse_args()

    if args.split != "selection" and not (args.stage == "final" and args.frozen_final):
        parser.error("Official evaluation requires --stage final --frozen-final; freeze choices on selection first")
    if args.stage == "final" and args.limit != 0:
        parser.error("Final evaluation requires --limit 0 (evaluate all official examples)")
    if args.stage == "pilot" and args.limit == 0:
        parser.error("Pilot must be limited to a small sample")

    # Data files are created on a CPU job first, before using an A100.
    root = Path(args.data_dir)
    eval_path = root / f"{args.split}.jsonl"
    if not eval_path.exists():
        parser.error(f"Missing {eval_path}. First run: python -m src.data --output part3/data")
    examples = fixed_eval_subset(read_jsonl(eval_path), args.limit or None, args.subset_seed)
    demo_pool = read_jsonl(root / "fit.jsonl")
    specs = plan(args.stage, args.instruction, args.shots,args.seed, args.label_style)

    from .inference import Qwen35Generator
    print(f"Loading {args.model_id} on CUDA for {len(specs)} configurations", flush=True)
    generator = Qwen35Generator(args.model_id)
    model_tag = args.model_id.split("/")[-1]
    for spec in specs:
        output = Path(args.output_dir) / model_tag / args.split / f"{args.stage}_{spec.name}_n{len(examples)}.csv"
        metrics = run_one(spec, examples, demo_pool, generator, args.batch_size, output, args.overwrite)
        print(f"{spec.name}: Acc {metrics['accuracy']:.4f}, Macro-F1 {metrics['macro_f1']:.4f}, "
              f"invalid {metrics['invalid_rate']:.3f}", flush=True)
    del generator
    gc.collect()


if __name__ == "__main__":
    main()
