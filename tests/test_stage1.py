import json
import sys
from pathlib import Path

import pytest

from tool_sft.data.audit import stratify
from tool_sft.data.io import collect_real_prefixes, write_jsonl
from tool_sft.eval.parser import parse_prediction
from tool_sft.eval.scorer import score_one
from tool_sft.inference.generate import stop_token_ids
from tool_sft.schemas import BenchmarkItem, Prediction
from tool_sft.train.formatting import IM_END, preflight_check, template_hash, verify_template


class Tokenizer:
    chat_template = "chatml"
    eos_token_id = 10

    def convert_tokens_to_ids(self, token):
        return 500 if token == IM_END else None

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(c) for c in text.replace(IM_END, chr(500))]}

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids)).replace(chr(500), IM_END)


def test_end_of_text_and_chat_end_are_both_preserved():
    assert stop_token_ids(Tokenizer(), [10, 11], IM_END) == [10, 11, 500]
    assert stop_token_ids(Tokenizer(), 500, IM_END) == [500]
    with pytest.raises(ValueError):
        stop_token_ids(Tokenizer(), 10, "unknown")


def test_supervision_ends_at_marker_and_hash_is_checked():
    tok = Tokenizer()
    messages = [{"role": role, "content": text} for role, text in
                [("system", "s"), ("user", "q"), ("assistant", "[]")]]
    pre = preflight_check(tok, [{"messages": messages}])
    assert pre["reports"][0]["ends_with_im_end"]
    assert pre["reports"][0]["decoded_assistant"] == "[]" + IM_END + "\n"
    verify_template(tok, pre["template_hash"])
    tok.chat_template = "different"
    assert template_hash(tok) != pre["template_hash"]
    with pytest.raises(ValueError):
        verify_template(tok, pre["template_hash"])
    with pytest.raises(ValueError):
        preflight_check(tok, [{"messages": messages}], max_length=1)


def test_train_prefixes_never_read_test(tmp_path):
    for split in ("dev", "test"):
        write_jsonl(tmp_path / "benchmark" / f"{split}_questions.jsonl", [{"function": [{"name": f"{split}.f"}]}])
    assert collect_real_prefixes(tmp_path) == ("dev",)


def test_required_param_and_tool_collisions():
    tools = [{"name": n, "parameters": {"required": ["x"]}} for n in ["a.find", "b.find"]]
    item = BenchmarkItem("multiple_0", "multiple", "q", tools, [{"name": "a.find", "arguments": {"x": ["", 2]}}])
    for name, args, label in [("a.find", {}, "param"), ("b.find", {"x": 2}, "tool"),
                              ("find", {"x": 2}, "tool"), ("a.find", {"x": 2}, "correct")]:
        pred = Prediction(item.sample_id, "", "ok", [{"name": name, "arguments": args}])
        assert score_one(item, pred).error_type == label
    # 候选工具无命名空间前缀时，同样拒绝虚构前缀
    plain = BenchmarkItem(
        "simple_0", "simple", "q", [{"name": "find", "parameters": {"required": []}}],
        [{"name": "find", "arguments": {}}],
    )
    assert score_one(plain, Prediction("simple_0", "", "ok", [{"name": "fake.find", "arguments": {}}])).error_type == "tool"
    assert score_one(plain, Prediction("simple_0", "", "ok", [{"name": "find", "arguments": {}}])).error_type == "correct"


def test_cross_table_unwraps_accepted_values_once():
    data = [BenchmarkItem("simple_0", "simple", "q", [{}], [{"name": "f", "arguments": {"x": [1, 2], "y": [[1]]}}]),
            BenchmarkItem("irrelevance_0", "irrelevance", "q", [{}], [])]
    assert stratify(data) == [
        {"tools": 1, "calls": 0, "types": [], "samples": 1},
        {"tools": 1, "calls": 1, "types": ["int", "list"], "samples": 1},
    ]


def test_json_is_strict_even_for_nested_arguments():
    assert not parse_prediction('[{"name":"f","arguments":{"x":NaN}}]').ok
    gt = [{"name": "f", "arguments": {"x": [{"a": [1]}]}}]
    item = BenchmarkItem("simple_0", "simple", "q", [], gt)
    calls = [{"name": "f", "arguments": {"x": {"a": [True]}}}]
    assert score_one(item, Prediction(item.sample_id, json.dumps(calls), "ok", calls)).error_type == "param"


def test_three_main_configs_match():
    from tool_sft.config import load_config
    configs = [load_config(path) for path in sorted(Path("configs").glob("stage*.yaml"))]
    assert len(configs) == 3
    assert len({c.get("model.template_hash") for c in configs}) == 1
    assert len({c.get("model.revision") for c in configs}) == 1
    assert len(configs[0].get("model.revision")) == 40
    assert all(c.get("inference") == configs[0].get("inference") for c in configs)
    assert configs[1].get("train") == configs[2].get("train")


def test_validation_is_separate_and_best_selected_by_loss():
    from tool_sft.config import load_config
    from tool_sft.train.sft import build_swift_config

    cfg = build_swift_config(load_config(), "train", "out", "stage2", Path("dir") / "validation.jsonl")
    assert cfg["val_dataset"] == "dir/validation.jsonl" and cfg["split_dataset_ratio"] == 0.0
    assert cfg["metric_for_best_model"] == "eval_loss" and not cfg["greater_is_better"]
    assert cfg["save_strategy"] == cfg["eval_strategy"] == "epoch"
    with pytest.raises(ValueError):
        build_swift_config(load_config(), "train", "out", "stage2", "train")


def test_high_call_count_is_not_length(tmp_path):
    from tool_sft.data.build import write_stage2
    from tool_sft.schemas import ToolSample

    sample = ToolSample("line_1339", [], [], "query", [{"name": "a", "arguments": {}}] * 52)
    manifest = write_stage2([sample], tmp_path)
    assert manifest["sample_count"] == 1
    assert manifest["high_call_ids"] == ["line_1339"]
    assert manifest["stage2_excluded"]["count"] == 0


def test_quick_filter_does_not_affect_test(tmp_path):
    from tool_sft.data.io import load_benchmark

    root = tmp_path / "benchmark"
    for split in ("dev", "test"):
        rows = [{"id": "a", "ground_truth": []}, {"id": "b", "ground_truth": []}]
        write_jsonl(root / f"{split}_questions.jsonl", rows)
        write_jsonl(root / f"{split}_answers.jsonl", rows)
    (root / "quick100_ids.csv").write_text("id\na\n", encoding="utf-8")
    assert [q.sample_id for q in load_benchmark(tmp_path, "quick100")] == ["a"]
    assert [q.sample_id for q in load_benchmark(tmp_path, "dev", True)] == ["b"]
    assert len(load_benchmark(tmp_path, "test", True)) == 2
    write_jsonl(root / "dev_answers.jsonl", rows[:1])
    with pytest.raises(ValueError):
        load_benchmark(tmp_path, "dev")


def test_inference_keeps_prompt_and_schema_uses_only_candidate_names():
    from tool_sft.inference.generate import MockGenerator, call_schema, run_inference

    q = BenchmarkItem("irrelevance_0", "irrelevance", "raw query", [{"name": "a.b"}], [])
    row = run_inference([q], MockGenerator(), "guided")[0]
    assert "Begin with [" in row.prompt and "raw query" in row.prompt
    assert row.raw_output == "[]" and row.finish_reason == "mock"
    assert call_schema(q.tools)["items"]["properties"]["name"]["enum"] == ["a.b"]


def test_early_stop_ignores_brackets_inside_nested_array_and_strings(monkeypatch):
    from types import SimpleNamespace

    from tool_sft.inference.generate import ArrayStop

    class Batch:
        device = "cpu"
        texts = ('[{"name":"f","arguments":{"x":[1]', '[{"name":"f","arguments":{"x":"]', "[]")

        def __getitem__(self, key):
            row, col = key
            if isinstance(row, slice):
                return [v[col] for v in self.texts]
            return self.texts[row][col]

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(tensor=lambda x, **kw: x))
    tokenizer = SimpleNamespace(batch_decode=lambda x: x, decode=lambda x, **kw: x)
    assert ArrayStop(tokenizer, 0)(Batch(), None) == [False, False, True]


def test_pool_excludes_training_query_variants(tmp_path):
    from tool_sft.data.build import build_stage3
    from tool_sft.schemas import ToolSample

    def make(i, text):
        return ToolSample(str(i), [], [], text, [{"name": "f", "arguments": {"x": i}}])

    result = build_stage3(
        [make(1, "query")], [make(2, "QUERY "), make(3, "other"), make(4, " other ")],
        tmp_path, pool_count=2, negative_ratio=0, use_namespaces=False,
    )
    assert result["sample_count"] == 2


def test_sampling_is_separate_from_main_compare(tmp_path):
    from tool_sft.cli import main

    with pytest.raises(ValueError, match="采样"):
        main(["infer", "--sample-seed", "42", "--out", str(tmp_path / "unused")])
    with pytest.raises(ValueError, match="冻结"):
        main(["infer", "--split", "test", "--prompt-mode", "chat", "--out", str(tmp_path / "unused")])
