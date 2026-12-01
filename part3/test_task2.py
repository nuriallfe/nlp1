"""Model-free checks of src.finetune (run from the repo root: python -m pytest part3/test_task2.py)."""
import re
from dataclasses import replace

from src.finetune import LORA_TARGETS, FTConfig, PadCollator, plan, prompt_fingerprint


def test_stages_match_the_notebook():
    base = FTConfig(name="base")
    names = {s: [c.name for c in plan(s, base, 8000)] for s in
             ("pilot", "untuned", "seeds", "search", "methods", "data", "final")}
    assert names["untuned"] == ["untuned_zero_shot"]
    assert names["seeds"] == ["base_seed0", "base_seed1", "base_seed2"]
    assert {"r4", "r16", "r32", "targets_qkvo", "targets_mlp", "targets_all", "lr5e-5", "lr5e-4",
            "loss_full_sequence"} == set(names["search"])
    # the search changes one factor at a time around the reference, on the same training subset
    ref = plan("seeds", base, 8000)[0]
    for c in plan("search", base, 8000):
        diff = {k for k in ref.__dataclass_fields__ if k != "name" and getattr(c, k) != getattr(ref, k)}
        assert len(diff) == 1, (c.name, diff)
    assert plan("untuned", base, 8000)[0].mode == "none"
    final = plan("final", base, 8000)[0]
    seeds = plan("final_seeds", base, 8000)
    assert [c.name for c in seeds] == ["final_seed1", "final_seed2"]
    for c in seeds:     # identical to the final model except for the seed
        assert replace(c, name="final", seed=final.seed) == final


def test_reference_is_the_tutorial_lora():
    ref = plan("seeds", FTConfig(name="base"), 8000)[0]
    assert (ref.r, ref.lora_alpha or 2 * ref.r, ref.lora_dropout, ref.lr, ref.epochs) == (8, 16, 0.05, 2e-4, 1.0)


def test_lora_targets_exclude_vision_and_cover_hybrid_layers():
    lin = "model.language_model.layers.0.linear_attn.in_proj_qkv"
    full = "model.language_model.layers.3.self_attn.q_proj"
    vis = "model.visual.blocks.0.attn.q_proj"
    mtp = "mtp.layers.0.self_attn.q_proj"
    assert re.match(LORA_TARGETS["attn"], lin) and re.match(LORA_TARGETS["attn"], full)
    assert re.match(LORA_TARGETS["qkvo"], full) and not re.match(LORA_TARGETS["qkvo"], lin)
    assert not any(re.match(t, vis) or re.match(t, mtp) for t in LORA_TARGETS.values())


def test_prompt_fingerprint_tracks_the_prompt():
    assert prompt_fingerprint("detailed", "AB") == prompt_fingerprint("detailed", "AB")
    assert len({prompt_fingerprint(i, s) for i in ("simple", "detailed", "semantic") for s in ("AB", "01")}) == 6


def test_collator_right_pads_and_masks():
    batch = PadCollator(pad_id=0)([{"input_ids": [5, 6, 7], "labels": [-100, -100, 7]},
                                   {"input_ids": [8], "labels": [8]}])
    assert batch["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert batch["labels"].tolist() == [[-100, -100, 7], [8, -100, -100]]


class _DigitSplittingTokenizer:
    """Like Qwen: " A" is one token, but " 0" is " " + "0"."""
    vocab = {"A": 1, " A": 2, "B": 3, " B": 4, "0": 5, "1": 6, " ": 7}

    def __call__(self, text, add_special_tokens=False):
        ids = [self.vocab[text]] if text in self.vocab else [self.vocab[" "], self.vocab[text.strip()]]
        return {"input_ids": ids}


def test_answer_tokens_ignore_a_shared_leading_space():
    from src.finetune import answer_token_ids
    tok = _DigitSplittingTokenizer()
    assert answer_token_ids(tok, "AB") == {0: [1, 2], 1: [3, 4]}
    assert answer_token_ids(tok, "01") == {0: [5], 1: [6]}
