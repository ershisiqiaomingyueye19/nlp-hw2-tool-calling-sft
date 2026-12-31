"""阶段二错例回查脚本的单测：同构检索、假设判定与合成数据包的端到端运行。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from tool_sft.config import load_config
from tool_sft.data.io import load_benchmark, write_jsonl
from tool_sft.data.prompt import build_messages
from tool_sft.eval.matcher import AliasTable
from tool_sft.eval.scorer import score_dataset
from tool_sft.inference.generate import MockGenerator, run_inference, save_predictions

REPO = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("review_stage2", REPO / "scripts" / "review_stage2.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


review = _load_script()
canon = AliasTable().canonical


def _train_row(tools, query, calls):
    messages = build_messages(tools, query)
    messages.append({"role": "assistant", "content": json.dumps(calls)})
    return {"messages": messages}


def _case(reference):
    return {"query": "compute factorial of 5", "tools": [{"name": "math.factorial"}], "reference": reference}


def test_isomorphic_search_finds_same_shape_sample(tmp_path):
    train = tmp_path / "train.jsonl"
    write_jsonl(
        train,
        [
            _train_row(
                [{"name": "math.factorial", "parameters": {}}],
                "what is factorial of 5",
                [{"name": "math.factorial", "arguments": {"n": 5}}],
            ),
            _train_row(
                [{"name": "sort_list", "parameters": {}}],
                "sort these numbers",
                [{"name": "sort_list", "arguments": {"items": [3, 1]}}],
            ),
        ],
    )
    index = review.build_train_index(train, canon)
    matches = review.find_isomorphic_train_samples(
        _case([{"name": "math.factorial", "arguments": {"n": [5]}}]), index, canon, top=2
    )
    assert matches[0]["sample_id"] == "line_1"  # 同工具名、同形状
    assert matches[0]["same_shape"] is True
    assert matches[0]["name_overlap_percent"] == 100
    assert matches[0]["label_conflict"] is False
    assert review.hypothesize(matches) == "训练不足"


def test_isomorphic_search_reports_no_coverage(tmp_path):
    train = tmp_path / "train.jsonl"
    write_jsonl(
        train,
        [_train_row([{"name": "sort_list", "parameters": {}}], "sort numbers", [{"name": "sort_list"}])],
    )
    index = review.build_train_index(train, canon)
    matches = review.find_isomorphic_train_samples(
        _case([{"name": "math.factorial", "arguments": {"n": [5]}}]), index, canon
    )
    assert matches == []
    assert review.hypothesize(matches) == "数据未覆盖"


def test_isomorphic_search_flags_label_conflict(tmp_path):
    train = tmp_path / "train.jsonl"
    query = "compute factorial of 5"
    write_jsonl(
        train,
        [
            _train_row(
                [{"name": "math.factorial", "parameters": {}}],
                query,
                [{"name": "math.factorial", "arguments": {"n": 10}}, {"name": "math.factorial", "arguments": {"n": 1}}],
            )
        ],
    )
    index = review.build_train_index(train, canon)
    matches = review.find_isomorphic_train_samples(
        _case([{"name": "math.factorial", "arguments": {"n": [5]}}]), index, canon
    )
    assert matches[0]["identical_query"] is True
    assert matches[0]["label_conflict"] is True  # 同 query，标签调用数不同
    assert review.hypothesize(matches) == "标签冲突"


def test_select_cases_takes_two_per_error_type():
    errors = []
    for error_type in ("format", "wrong_invocation", "tool", "count", "param"):
        for index in range(3):
            errors.append({"sample_id": f"simple_{error_type}_{index}", "error_type": error_type})
    picked = review.select_cases(errors, None, per_type=2)
    assert len(picked) == 10
    assert [row["error_type"] for row in picked].count("tool") == 2


def test_select_cases_rejects_unknown_id():
    with pytest.raises(ValueError, match="不在本次 dev 错例中"):
        review.select_cases([{"sample_id": "simple_0", "error_type": "format"}], ["simple_9"])


def _synthetic_package(tmp_path: Path) -> Path:
    """造一个最小课程包：3 道 dev（1 道进 quick100）+ 1 条训练样本。"""
    package = tmp_path / "student_package"
    (package / "benchmark").mkdir(parents=True)
    (package / "train").mkdir(parents=True)
    tools = [
        {"name": "math.factorial", "description": "factorial", "parameters": {"required": ["n"]}},
        {"name": "sort_list", "description": "sort", "parameters": {"required": ["items"]}},
    ]
    questions = [
        {
            "id": "simple_0",
            "question": [[{"role": "user", "content": "factorial of 5"}]],
            "function": [tools[0]],
        },
        {
            "id": "simple_1",
            "question": [[{"role": "user", "content": "factorial of 6"}]],
            "function": [tools[0]],
        },
        {
            "id": "multiple_0",
            "question": [[{"role": "user", "content": "sort these numbers"}]],
            "function": tools,
        },
    ]
    answers = [
        {"id": "simple_0", "ground_truth": [{"math.factorial": {"n": [5]}}]},
        {"id": "simple_1", "ground_truth": [{"math.factorial": {"n": [6]}}]},
        {"id": "multiple_0", "ground_truth": [{"sort_list": {"items": [3, 1]}}]},
    ]
    write_jsonl(package / "benchmark" / "dev_questions.jsonl", questions)
    write_jsonl(package / "benchmark" / "dev_answers.jsonl", answers)
    (package / "benchmark" / "quick100_ids.csv").write_text("sample_id\nmultiple_0\n", encoding="utf-8")
    write_jsonl(
        package / "train" / "initial_train.jsonl",
        [
            _train_row([tools[0]], "factorial of 3", [{"name": "math.factorial", "arguments": {"n": 3}}]),
        ],
    )
    return package


def test_review_script_end_to_end(tmp_path, monkeypatch):
    package = _synthetic_package(tmp_path)
    (tmp_path / "configs").mkdir()
    for name in ("stage2_lora.yaml", "eval.yaml"):
        (tmp_path / "configs" / name).write_text((REPO / "configs" / name).read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    config = load_config("configs/stage2_lora.yaml")
    items = load_benchmark(package, "dev")
    predictions = run_inference(items, MockGenerator(), mode="guided")  # mock 一律返回 []，因此有漏调用错例
    out = tmp_path / "outputs"
    out.mkdir()
    pred_path = out / "pred_stage2_dev.jsonl"
    save_predictions(predictions, pred_path)
    pred_path.with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "mock": False,
                "constrained": False,
                "prompt_mode": config.get("inference.prompt_mode"),
                "config_fingerprint": config.fingerprint(),
                "adapter": "checkpoints/stage2",
            }
        ),
        encoding="utf-8",
    )
    scoring = load_config("configs/eval.yaml")
    formal = [item for item in items if item.sample_id != "multiple_0"]
    metrics = score_dataset(
        formal, predictions, AliasTable(scoring.get("eval.aliases")), float(scoring.get("eval.numeric_tolerance"))
    )
    (out / "metrics_stage2_dev.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")

    dataset = tmp_path / "train.jsonl"
    write_jsonl(
        dataset,
        [
            _train_row(
                [{"name": "math.factorial", "parameters": {"required": ["n"]}}],
                "factorial of 3",
                [{"name": "math.factorial", "arguments": {"n": 3}}],
            )
        ],
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "review_stage2.py",
            "--data-dir",
            str(package),
            "--outputs",
            str(out),
            "--dataset",
            str(dataset),
            "--pred",
            str(pred_path),
            "--metrics",
            str(out / "metrics_stage2_dev.json"),
            "--cases",
            "simple_0",
        ],
    )
    review.main()

    report = out / "handoff_stage2"
    cases = [json.loads(line) for line in (report / "cases.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert [row["sample_id"] for row in cases] == ["simple_0"]
    assert cases[0]["error_type"] == "wrong_invocation"
    assert cases[0]["isomorphic_train_samples"][0]["sample_id"] == "line_1"
    assert cases[0]["hypothesis"] == "训练不足"
    summary = json.loads((report / "verification.json").read_text(encoding="utf-8"))
    assert summary["quick100_excluded"] == 1
    assert summary["formal_total"] == 2
    assert summary["adapter"] == "checkpoints/stage2"
    assert summary["verdicts_reviewed"] is False
    markdown = (report / "cases.md").read_text(encoding="utf-8")
    assert "simple_0" in markdown and "line_1" in markdown


def test_review_script_requires_adapter_in_meta(tmp_path, monkeypatch):
    """mock 预测或没有 adapter 的预测不能作为阶段二结果做错例回查。"""
    package = _synthetic_package(tmp_path)
    (tmp_path / "configs").mkdir()
    for name in ("stage2_lora.yaml", "eval.yaml"):
        (tmp_path / "configs" / name).write_text((REPO / "configs" / name).read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    config = load_config("configs/stage2_lora.yaml")
    items = load_benchmark(package, "dev")
    predictions = run_inference(items, MockGenerator(), mode="guided")
    out = tmp_path / "outputs"
    out.mkdir()
    pred_path = out / "pred_stage2_dev.jsonl"
    save_predictions(predictions, pred_path)
    pred_path.with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "mock": True,
                "constrained": False,
                "prompt_mode": config.get("inference.prompt_mode"),
                "config_fingerprint": config.fingerprint(),
                "adapter": "",
            }
        ),
        encoding="utf-8",
    )
    scoring = load_config("configs/eval.yaml")
    metrics = score_dataset(
        items, predictions, AliasTable(scoring.get("eval.aliases")), float(scoring.get("eval.numeric_tolerance"))
    )
    (out / "metrics_stage2_dev.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "review_stage2.py",
            "--data-dir",
            str(package),
            "--outputs",
            str(out),
            "--dataset",
            str(tmp_path / "train.jsonl"),
            "--pred",
            str(pred_path),
            "--metrics",
            str(out / "metrics_stage2_dev.json"),
        ],
    )
    with pytest.raises(ValueError, match="不是阶段二主对照"):
        review.main()
