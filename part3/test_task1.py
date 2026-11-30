import json
from pathlib import Path

from src.data import fixed_eval_subset, split_training_rows
from src.metrics import classification_metrics
from src.prompts import build_messages, parse_label, sample_demonstrations
from src.run_plan import plan, run_one


def fake_rows(n=240):
    return [{"example_id": f"train:{i:06}", "sentence1": f"one item {i}",
             "sentence2": f"second item {i}", "label": i % 2} for i in range(n)]


def test_group_split_and_determinism():
    rows = fake_rows() + [dict(fake_rows()[0], example_id="reversed", sentence1="second item 0", sentence2="one item 0")]
    a = split_training_rows(rows)
    b = split_training_rows(rows)
    assert {k: [r["example_id"] for r in v] for k, v in a.items()} == {k: [r["example_id"] for r in v] for k, v in b.items()}
    for x, y in (("fit", "selection"), ("early_stop", "selection"), ("fit", "early_stop")):
        from src.data import unordered_pair_key
        assert not {unordered_pair_key(r) for r in a[x]} & {unordered_pair_key(r) for r in a[y]}
    assert sum(map(len, a.values())) == len(rows)


def test_fixed_selection_independent_of_model_seed():
    r = fake_rows()
    x = fixed_eval_subset(r, 48, 2026)
    y = fixed_eval_subset(r, 48, 2026)
    assert x == y and len(x) == 48
    assert sum(t["label"] for t in x) == 24


def test_prompt_parse_and_demos():
    pool = fake_rows()
    query = {"example_id": "select:0", "sentence1": "one item 0", "sentence2": "another", "label": 1}
    demos = sample_demonstrations(pool, query, 8, 42, "pos_first")
    assert len(demos) == 8
    assert sum(x["label"] for x in demos) == 4
    assert demos[0]["label"] == 1 and demos[-1]["label"] == 0
    assert not any("one item 0" in (x["sentence1"], x["sentence2"]) for x in demos)
    messages = build_messages(query, demos, "semantic", "AB")
    assert len(messages) == 2 and "Example 8" in messages[1]["content"]
    assert parse_label("B.", "AB") == 1
    assert parse_label("0", "01") == 0
    assert parse_label("<think>\n\n</think>\n\nB", "AB") == 1
    assert parse_label("Answer: B", "AB") == -1
    assert parse_label("I choose A because...", "AB") == -1


def test_metrics_invalid_count_as_errors():
    m = classification_metrics([0, 0, 1, 1], [0, -1, 1, -1])
    assert m["accuracy"] == 0.5 and m["invalid_rate"] == 0.5
    assert m["macro_f1"] < 1


def test_plan_stages():
    assert len(plan("zero", "detailed", 4, 0)) == 4
    assert [s.shots for s in plan("shots", "detailed", 4, 0)] == [0, 2, 4, 8]
    assert len(plan("demo", "detailed", 4, 0)) == 6


class FakeGen:
    model_id = "Qwen/Qwen3.5-2B"
    def generate_batch(self, chats, decoding):
        return ["A" for _ in chats], 0.005
    def peak_vram_gib(self):
        return 1.0


def test_runner_writes_results_and_reuses(tmp_path):
    from src.run_plan import Spec
    rows = fake_rows(12)
    pool = fake_rows(50)
    dest = tmp_path / "test.csv"
    result = run_one(Spec("test", "simple", 0), rows, pool, FakeGen(), 4, dest)
    assert dest.exists() and dest.with_suffix(".json").exists()
    assert result["n"] == 12
    result2 = run_one(Spec("test", "simple", 0), rows, pool, FakeGen(), 4, dest)
    assert result == result2
