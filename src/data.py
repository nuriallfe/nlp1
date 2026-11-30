"""Data contract shared with Project 1/2 and the future Part 3 LoRA experiments.

Uses the existing src.dataset.load_paws without changing its conflict filtering.
All internal partitions are group-disjoint for unordered PAIRS, not sentence-disjoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def unordered_pair_key(row: dict) -> tuple[str, str]:
    return tuple(sorted((str(row["sentence1"]), str(row["sentence2"]))))


def _index_groups(rows: list[dict]) -> np.ndarray:
    group_lookup: dict[tuple[str, str], int] = {}
    return np.array([group_lookup.setdefault(unordered_pair_key(r), len(group_lookup)) for r in rows])


def split_training_rows(rows: list[dict], seed: int = 42) -> dict[str, list[dict]]:
    """Approximate 80/10/10 train/early-stop/selection, stratified by label.

    This is a new fixed Project 3 protocol, NOT the exact Project 2 fold split.
    Because pairs are grouped, sizes are approximate rather than exact.
    """
    labels = np.asarray([int(r["label"]) for r in rows])
    groups = _index_groups(rows)
    outer = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    provisional, selection = next(outer.split(np.zeros(len(rows)), labels, groups))
    # About 1/9 of remaining 90% = 10% of full train.
    inner = StratifiedGroupKFold(n_splits=9, shuffle=True, random_state=seed + 1)
    fit_local, stop_local = next(inner.split(np.zeros(len(provisional)), labels[provisional], groups[provisional]))
    fit, stopping = provisional[fit_local], provisional[stop_local]
    result = {"fit": [rows[int(i)] for i in fit],
              "early_stop": [rows[int(i)] for i in stopping],
              "selection": [rows[int(i)] for i in selection]}
    group_sets = {k: {unordered_pair_key(r) for r in v} for k, v in result.items()}
    keys = list(result)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if group_sets[a] & group_sets[b]:
                raise AssertionError(f"Unordered pair leakage between {a} and {b}")
    return result


def as_records(split, name: str) -> list[dict]:
    return [{"example_id": f"{name}:{i:06d}",
             "sentence1": str(r["sentence1"]), "sentence2": str(r["sentence2"]),
             "label": int(r["label"])} for i, r in enumerate(split)]


def write_jsonl(path: Path, rows: Iterable[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as file:
        data = [json.loads(line) for line in file if line.strip()]
    if not all({"example_id", "sentence1", "sentence2", "label"} <= set(row) for row in data):
        raise ValueError(f"Malformed PAWS JSONL: {path}")
    return data


def prepare(output_dir: str | Path, seed: int = 42) -> dict:
    # Import lazily so synthetic tests and notebook inspection need not download PAWS.
    from src.dataset import load_paws

    ds = load_paws(config="labeled_final", remove_conflicts=True)
    official_train = as_records(ds["train"], "train")
    groups = split_training_rows(official_train, seed)
    groups.update({"official_validation": as_records(ds["validation"], "validation"),
                   "official_test": as_records(ds["test"], "test")})
    output = Path(output_dir)
    manifest = {"dataset": "google-research-datasets/paws", "config": "labeled_final",
                "remove_conflicts": True, "seed": seed, "split_method": "StratifiedGroupKFold over unordered sentence pairs",
                "note": "Groups prevent reversed/exact pair overlap but NOT shared individual sentences.",
                "splits": {key: {"n": len(rs), "class_0": sum(r["label"] == 0 for r in rs),
                                  "class_1": sum(r["label"] == 1 for r in rs)} for key, rs in groups.items()}}
    for name, group in groups.items():
        write_jsonl(output / f"{name}.jsonl", group)
    # Signature is based on the actual records, to catch accidental different data.
    digest = hashlib.sha256()
    for r in official_train:
        digest.update((r["sentence1"] + "\0" + r["sentence2"] + "\0" + str(r["label"])).encode("utf-8"))
    manifest["official_train_sha256"] = digest.hexdigest()
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def fixed_eval_subset(rows: list[dict], limit: int | None, seed: int = 2026) -> list[dict]:
    """Independent of model/prompt/demo seeds. Same examples for every config."""
    if limit is None or limit >= len(rows):
        return rows
    if limit <= 0:
        raise ValueError("limit must be positive")
    labels = np.array([r["label"] for r in rows])
    rng = np.random.default_rng(seed)
    sampled = []
    for y in (0, 1):
        pos = np.flatnonzero(labels == y)
        n = round(limit * len(pos) / len(rows)) if y == 0 else limit - len(sampled)
        sampled.extend(rng.choice(pos, size=min(n, len(pos)), replace=False).tolist())
    # Guarantee exact limit in edge cases.
    if len(sampled) < limit:
        remaining = np.array(list(set(range(len(rows))) - set(sampled)))
        sampled.extend(rng.choice(remaining, size=limit-len(sampled), replace=False).tolist())
    return [rows[int(i)] for i in sorted(sampled[:limit])]


def main():
    p = argparse.ArgumentParser(description="Prepare fixed Project 3 PAWS splits")
    p.add_argument("--output", default="part3/data")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    print(json.dumps(prepare(args.output, args.seed), indent=2))


if __name__ == "__main__":
    main()
