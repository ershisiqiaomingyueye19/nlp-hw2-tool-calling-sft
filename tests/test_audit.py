import json

from tool_sft.config import load_config
from tool_sft.data.audit import audit
from tool_sft.data.io import load_benchmark
from tool_sft.data.prompt import format_user_content


def _train_row(query: str, calls: list[dict]) -> dict:
    tools = [
        {"name": "math.factorial", "description": "factorial", "parameters": {"n": {"type": "int"}}},
        {"name": "other", "description": "other", "parameters": {"x": {"type": "str"}}},
    ]
    return {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": format_user_content(tools, query)},
            {"role": "assistant", "content": json.dumps(calls)},
        ]
    }


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def _build_package(root):
    train = root / "train"
    benchmark = root / "benchmark"
    _write_jsonl(train / "initial_train.jsonl", [
        _train_row("factorial of 5", [{"name": "math.factorial", "arguments": {"n": 5}}]),
        _train_row("factorial of 6", [{"name": "math.factorial", "arguments": {"n": 6}}]),
    ])
    _write_jsonl(train / "validation.jsonl", [_train_row("factorial of 7", [])])
    _write_jsonl(train / "extension_pool.jsonl", [
        _train_row("factorial of 5", []),
        _train_row("factorial of 5", []),
    ])

    _write_jsonl(benchmark / "dev_questions.jsonl", [
        {"id": "simple_0", "question": [[{"role": "user", "content": "factorial of 5"}]], "function": [{"name": "factorial"}]},
        {"id": "irrelevance_0", "question": [[{"role": "user", "content": "write a poem"}]], "function": [{"name": "factorial"}]},
    ])
    _write_jsonl(benchmark / "dev_answers.jsonl", [
        {"id": "simple_0", "ground_truth": [{"factorial": {"n": [5]}}]},
        {"id": "irrelevance_0", "ground_truth": []},
    ])
    _write_jsonl(benchmark / "test_questions.jsonl", [
        {"id": "simple_1", "question": [[{"role": "user", "content": "factorial of 6"}]], "function": [{"name": "factorial"}]},
    ])
    _write_jsonl(benchmark / "test_answers.jsonl", [
        {"id": "simple_1", "ground_truth": [{"factorial": {"n": [6]}}]},
    ])


def test_audit_reports_data_facts(tmp_path):
    _build_package(tmp_path)
    stats = audit(load_config(), data_dir=tmp_path)
    assert stats["initial_train"]["total"] == 2
    assert stats["initial_train"]["call_count_dist"] == {"1": 2}
    assert stats["extension_pool"]["duplicate_query_extra"] == 1
    assert stats["overlap_extension_vs_train"]["count"] == 2
    assert stats["dev"]["empty_answers"] == 1
    assert stats["dev"]["namespace_tool_ratio"] == 0.0


def test_benchmark_ground_truth_is_normalized(tmp_path):
    _build_package(tmp_path)
    items = load_benchmark(tmp_path, "dev")
    simple = next(item for item in items if item.sample_id == "simple_0")
    assert simple.ground_truth == [{"name": "factorial", "arguments": {"n": [5]}}]
