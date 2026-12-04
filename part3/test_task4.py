"""Model-free checks of src.robustness (run from the repo root: python -m pytest part3/test_task4.py)."""
import json

import numpy as np
import pytest

from src.robustness import (CORE_CONDITIONS, SYSTEMS, Job, add_typos, agreement, apply_instruction_override,
                            audit_rows, build_input_paraphrase_sets, check_instruction_variants, clean_generation,
                            decide, keep_paraphrase, make_clean_subset, make_stress_sets, plan, read_jsonl,
                            run_condition, to_pairs, typo, validate_pairs, write_jsonl)


def fake_rows(n=240):
    return [{"example_id": f"val:{i:06}", "sentence1": f"the quick brown fox number {i} jumps",
             "sentence2": f"number {i} the quick brown fox jumps", "label": i % 2} for i in range(n)]


def test_clean_subset_is_fixed_and_a_subset():
    rows = fake_rows()
    a, b = make_clean_subset(rows, 50, 0), make_clean_subset(rows, 50, 0)
    assert a == b and len(a) == 50
    assert {r["example_id"] for r in a} <= {r["example_id"] for r in rows}
    assert [r["example_id"] for r in a] == sorted(r["example_id"] for r in a)       # sorted, no duplicates
    assert len({r["example_id"] for r in a}) == 50


def test_stress_sets_have_the_expected_labels():
    rows = fake_rows(40)
    sets = make_stress_sets(rows)
    assert set(sets) == {"swap_order", "identical", "typos_5", "typos_15"}
    for r, s in zip(rows, sets["swap_order"]):                      # symmetry: order swapped, label unchanged
        assert (s["sentence1"], s["sentence2"], s["label"]) == (r["sentence2"], r["sentence1"], r["label"])
    for r, s in zip(rows, sets["identical"]):                       # reflexivity: always a paraphrase
        assert s["sentence1"] == s["sentence2"] == r["sentence1"] and s["label"] == 1
    for name in ("typos_5", "typos_15"):
        assert [s["label"] for s in sets[name]] == [r["label"] for r in rows]
        assert [s["example_id"] for s in sets[name]] == [r["example_id"] for r in rows]
    assert make_stress_sets(rows) == sets                           # deterministic


def test_typos_are_light_and_scale_with_the_rate():
    rng = np.random.default_rng(0)
    for w in ("a", "the", "word"):
        assert len(typo(w, rng)) >= len(w) - 1
    for _ in range(200):
        t = typo("elephant", np.random.default_rng(_))
        assert t[0] == "e" and t[-1] == "t" and abs(len(t) - 8) <= 1
    assert typo("cat", rng) == "cat"                                # short words untouched
    text = " ".join(["interesting"] * 400)
    low = sum(w != "interesting" for w in add_typos(text, 0.05, np.random.default_rng(1)).split(" "))
    high = sum(w != "interesting" for w in add_typos(text, 0.15, np.random.default_rng(1)).split(" "))
    assert 0 < low < high
    assert add_typos(text, 0.0, np.random.default_rng(1)) == text


def test_to_pairs_is_stratified_and_in_the_paws_schema():
    recs = [{"a": f"x{i}", "b": f"y{i}", "label": i % 2} for i in range(300)] + [{"a": "u", "b": "v", "label": -1}]
    rows = to_pairs(recs, "mrpc", "a", "b", n=100)
    assert len(rows) == 100 and sum(r["label"] for r in rows) == 50
    assert rows[0]["example_id"].startswith("mrpc:") and set(rows[0]) == {"example_id", "sentence1", "sentence2", "label"}
    assert to_pairs(recs, "mrpc", "a", "b", n=100) == rows
    validate_pairs(rows)


def test_validate_pairs_rejects_bad_files():
    good = fake_rows(3)
    validate_pairs(good)
    with pytest.raises(ValueError):
        validate_pairs([{**good[0], "label": 2}])
    with pytest.raises(ValueError):
        validate_pairs([good[0], good[0]])
    with pytest.raises(ValueError):
        validate_pairs([{**good[0], "sentence2": "  "}])
    with pytest.raises(ValueError):
        validate_pairs([{"example_id": "x", "sentence1": "a", "label": 0}])


def test_paraphrase_filters_and_sets():
    assert not keep_paraphrase("The dog bites the man.", "the dog bites the man.")       # identical
    assert not keep_paraphrase("The dog bites the man.", "Dog.")                          # far too short
    assert not keep_paraphrase("The dog bites the man.", "A\nB")                          # multi-line
    assert keep_paraphrase("The dog bites the man.", "The man is bitten by the dog.")
    assert clean_generation('  "The man is bitten."\nextra') == "The man is bitten."
    rows = fake_rows(4)
    gen = {rows[0]["example_id"]: {"s1": "x", "s2": "number 0 the fast brown fox hops"},
           rows[1]["example_id"]: {"s1": "the quick brown fox number 1 leaps"}}
    sets = build_input_paraphrase_sets(rows, gen)
    assert [r["example_id"] for r in sets["para_s2"]] == [rows[0]["example_id"]]
    assert [r["example_id"] for r in sets["para_s1"]] == [rows[1]["example_id"]]
    r = sets["para_s1"][0]
    assert r["sentence2"] == rows[1]["sentence2"] and r["label"] == rows[1]["label"]     # the other side untouched
    audit = audit_rows(rows, sets, per=5)
    assert {a["condition"] for a in audit} == {"para_s1", "para_s2"} and all(a["meaning_preserved"] == "" for a in audit)


def test_instruction_override_needs_the_exact_text():
    msgs = [{"role": "system", "content": "Decide carefully. Mind word order."}, {"role": "user", "content": "A / B"}]
    out = apply_instruction_override(msgs, "Mind word order.", "Watch the order of words.")
    assert out[0]["content"] == "Decide carefully. Watch the order of words." and out[1] == msgs[1]
    assert msgs[0]["content"].endswith("Mind word order.")                                  # input not mutated
    with pytest.raises(ValueError):
        apply_instruction_override(msgs, "not there", "x")
    with pytest.raises(ValueError):
        apply_instruction_override([{"role": "user", "content": "aa aa"}], "aa", "b")        # twice


def test_instruction_variants_are_checked():
    check_instruction_variants({"original": "o", "para_1": "a", "para_2": "b"})
    for bad in ({"para_1": "a", "para_2": "b"}, {"original": "o", "para_1": "a"},
                {"original": "o", "para_1": "TODO", "para_2": "b"}, {"original": "o", "para_1": "", "para_2": "b"}):
        with pytest.raises(ValueError):
            check_instruction_variants(bad)


def test_plan_covers_available_conditions_and_semantic_variants_only():
    names = list(SYSTEMS)
    avail = {"clean", "swap_order", "typos_5"}
    jobs = plan(names, avail, ["original", "para_1"])
    assert len(jobs) == len(set(jobs))
    assert {j.condition for j in jobs if j.variant is None} == avail
    instr = [j for j in jobs if j.variant]
    assert {j.system for j in instr} == {s for s in names if SYSTEMS[s].instruction == "semantic"}
    assert "prompt_08b_zero" not in {j.system for j in instr}                  # that model uses the `simple` instruction
    assert all(j.source == "clean" and j.condition == f"instr_{j.variant}" for j in instr)
    assert plan(names, avail, []) == [j for j in jobs if j.variant is None]
    assert plan(names, {"swap_order"}, ["original"]) == [Job(s, "swap_order", "swap_order") for s in names]
    assert set(CORE_CONDITIONS) >= avail


def test_frozen_systems_match_tasks_1_and_2():
    assert SYSTEMS["prompt_2b_zero"].instruction == "semantic" and SYSTEMS["prompt_2b_zero"].shots == 0
    few = SYSTEMS["prompt_2b_few8"]
    assert (few.shots, few.demo_order, few.demo_seed, few.instruction) == (8, "neg_first", 0, "semantic")
    assert SYSTEMS["prompt_08b_zero"].instruction == "simple"
    assert all(s.label_style == "01" for s in SYSTEMS.values())
    assert {s.kind for s in SYSTEMS.values()} == {"prompt", "ft"}


def test_answer_token_rule_and_agreement():
    pred, p1, mass = decide(0.0, 2.0, 3.0)
    assert pred == 1 and p1 > 0.88 and 0 < mass < 1
    assert decide(1.0, -1.0, 2.0)[0] == 0
    assert decide(0.0, 0.0, 0.0)[1] == pytest.approx(0.5)
    assert agreement([0, 1, 1, 0], [0, 1, 0, 0]) == 0.75


class FakePredictor:
    def __init__(self):
        self.calls = 0

    def predict(self, chats):
        self.calls += 1
        return [{"prediction": 1, "raw_output": "1"} for _ in chats]


def test_runner_writes_results_and_reuses(tmp_path):
    rows = fake_rows(12)
    dest = tmp_path / "ft_2b" / "swap_order.csv"
    pred = FakePredictor()
    res = run_condition(SYSTEMS["prompt_2b_zero"], "swap_order", rows, [], pred, dest, 5)
    assert dest.exists() and dest.with_suffix(".json").exists()
    assert pred.calls == 3 and res["n"] == 12 and res["metrics"]["accuracy"] == 0.5
    lines = dest.read_text().splitlines()
    assert lines[0].startswith("example_id,label,prediction") and len(lines) == 13
    res2 = run_condition(SYSTEMS["prompt_2b_zero"], "swap_order", rows, [], pred, dest, 5)
    assert res2 == res and pred.calls == 3                                      # finished files are reused
    pred2 = FakePredictor()                                                      # a different set of ids is recomputed
    run_condition(SYSTEMS["prompt_2b_zero"], "swap_order", rows[:6], [], pred2, dest, 5)
    assert pred2.calls == 2 and len(dest.read_text().splitlines()) == 7


def test_jsonl_round_trip(tmp_path):
    rows = fake_rows(3)
    write_jsonl(rows, tmp_path / "a" / "x.jsonl")
    assert read_jsonl(tmp_path / "a" / "x.jsonl") == rows
