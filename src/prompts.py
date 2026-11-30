"""PAWS prompt designs, balanced few-shot demonstrations, and strict label parsing.

Keep this module shared with the Part 3 LoRA script to avoid a prompt mismatch.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .data import unordered_pair_key

LABELS = {0: "Non-paraphrase", 1: "Paraphrase"}

from textwrap import dedent

INSTRUCTIONS = {
    "simple": (
        "Determine whether the following two sentences express the same meaning."
    ),

    "detailed": dedent("""\
        Your task is to determine whether two sentences are paraphrases.

        Two sentences are paraphrases if they communicate the same meaning,
        even when they use different words, grammatical structures, or
        expressions.

        Classify a pair as non-paraphrase if the sentences communicate
        different facts, events, or relationships, even when they share
        most of their vocabulary.

        Focus on the meaning of the complete sentences rather than
        individual word similarities.
    """).strip(),

    "semantic": dedent("""\
        You are an expert in semantic equivalence and paraphrase detection.

        Your task is to determine whether two sentences express the same
        factual meaning. Both sentences must describe equivalent facts,
        events, entities, and relationships to be classified as paraphrases.

        Pay particular attention to:

        - Semantic roles: identify who performs each action and who
          receives it. Reversing the subject and object may change
          the meaning.
        - Word order and syntax: sentences may contain nearly identical
          words but express different meanings because of their structure.
        - Negation and logical meaning: differences in negation,
          quantifiers, or conditions can change what a sentence asserts.
        - Named entities, numbers, dates, and locations: determine whether
          these details preserve the same factual information.
        - Linguistic variation: synonyms, passive constructions, and
          grammatical reformulations can preserve meaning despite
          differences in wording.

        Do not assume that sentences are paraphrases simply because
        they share most of their words. Conversely, do not assume that
        different word orders or grammatical structures necessarily
        imply different meanings.

        Base your classification on whether the complete meaning
        of both sentences is equivalent.
    """).strip(),
}



def valid_label_tokens(style: str) -> tuple[str, str]:
    if style == "AB":
        return ("A", "B")
    if style == "01":
        return ("0", "1")
    raise ValueError("label style must be AB or 01")


def parse_label(text: str, style: str = "AB") -> int:
    """Accept ONLY a single permitted answer letter/digit with trivial punctuation."""
    labels = valid_label_tokens(style)
    # Some Qwen3.5 chat templates return an empty non-thinking wrapper.
    # Strip ONLY an empty wrapper, never silently accept an explanation.
    text = re.sub(r"^\s*<think>\s*</think>\s*", "", text.strip())
    result = re.fullmatch(r"\s*\(?([AB01])\)?[.\s]*", text.strip())
    if result is None:
        return -1
    token = result.group(1)
    return labels.index(token) if token in labels else -1


def sample_demonstrations(pool: list[dict], query: dict, shots: int, seed: int,
                          order: str = "shuffle") -> list[dict]:
    if shots == 0:
        return []
    if shots < 0 or shots % 2:
        raise ValueError("shots must be even and non-negative to balance classes")
    if order not in ("shuffle", "pos_first", "neg_first", "reverse"):
        raise ValueError("Unsupported order")
    rng = np.random.default_rng(seed)
    query_sentences = {query["sentence1"], query["sentence2"]}
    query_key = unordered_pair_key(query)
    # Do NOT include the query itself, its reverse, or a demonstration with an exact
    # constituent sentence from the query. Also avoid duplicate demonstration pairs.
    eligible = [r for r in pool if unordered_pair_key(r) != query_key and
                not ({r["sentence1"], r["sentence2"]} & query_sentences)]
    selected: list[dict] = []
    for label in (0, 1):
        class_pool = [r for r in eligible if r["label"] == label]
        rng.shuffle(class_pool)
        seen_pairs = set()
        for r in class_pool:
            key = unordered_pair_key(r)
            if key not in seen_pairs:
                selected.append(r)
                seen_pairs.add(key)
            if len(seen_pairs) >= shots // 2:
                break
        if len(seen_pairs) < shots // 2:
            raise ValueError(f"Not enough distinct class {label} demonstrations")
    if order == "pos_first":
        selected.sort(key=lambda r: -r["label"])
    elif order == "neg_first":
        selected.sort(key=lambda r: r["label"])
    else:
        rng.shuffle(selected)
        if order == "reverse":
            selected.reverse()
    return selected


def render_pair(row: dict) -> str:
    return f'Sentence 1: {row["sentence1"]}\nSentence 2: {row["sentence2"]}'


def build_messages(query: dict, demonstrations: list[dict], instruction: str = "simple",
                   label_style: str = "AB") -> list[dict]:
    if instruction not in INSTRUCTIONS:
        raise ValueError(f"Unknown instruction: {instruction}")
    neg, pos = valid_label_tokens(label_style)
    system = (f"You are a binary paraphrase classifier. {INSTRUCTIONS[instruction]} "
              f"Return exactly one character: {neg} = Non-paraphrase, {pos} = Paraphrase. "
              "Do not explain your answer.")
    chunks = []
    for i, example in enumerate(demonstrations, start=1):
        chunks.append(f"Example {i}\n{render_pair(example)}\nAnswer: {pos if example['label'] == 1 else neg}")
    chunks.append(f"Classify this pair:\n{render_pair(query)}\nAnswer:")
    return [{"role": "system", "content": system},
            {"role": "user", "content": "\n\n".join(chunks)}]
