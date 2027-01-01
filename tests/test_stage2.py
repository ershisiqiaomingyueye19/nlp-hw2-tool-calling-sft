"""阶段二辅助：swift 产物定位（adapter / logging.jsonl）与显存采样。"""

from __future__ import annotations

import json

import pytest

from tool_sft.cli import main as cli_main
from tool_sft.data.io import write_jsonl
from tool_sft.train.ledger import peak_memory_from_smi
from tool_sft.train.sft import find_adapter_dir, find_train_log


def _adapter_dir(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 16}), encoding="utf-8")
    return path


def test_find_adapter_dir_prefers_best_checkpoint(tmp_path):
    run = tmp_path / "checkpoints" / "v0-20260101-000000"
    _adapter_dir(run / "checkpoint-100")  # 早停点也在，但不是 best
    best = _adapter_dir(run / "checkpoint-200")
    (best / "trainer_state.json").write_text(
        json.dumps({"best_model_checkpoint": str(best), "best_metric": 1.23}), encoding="utf-8"
    )
    assert find_adapter_dir(tmp_path / "checkpoints") == best
    assert find_adapter_dir(best) == best  # 已经是检查点目录时原样返回


def test_find_adapter_dir_falls_back_to_newest(tmp_path):
    other = _adapter_dir(tmp_path / "ckpt" / "checkpoint-1")
    newer = _adapter_dir(tmp_path / "ckpt" / "checkpoint-2")
    import os
    import time

    os.utime(other / "adapter_config.json", (time.time() - 3600, time.time() - 3600))
    assert find_adapter_dir(tmp_path / "ckpt") == newer


def test_find_adapter_dir_returns_none_without_adapter(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    assert find_adapter_dir(tmp_path / "checkpoints") is None
    assert find_adapter_dir(tmp_path / "absent") is None


def test_find_train_log_takes_latest_nested(tmp_path):
    run = tmp_path / "checkpoints" / "v0-20260101-000000"
    run.mkdir(parents=True)
    log = run / "logging.jsonl"
    log.write_text(json.dumps({"loss": 1.0}) + "\n", encoding="utf-8")
    # swift 把日志放在 v0-<时间戳>/ 下，不是 output_dir 正下方
    assert find_train_log(tmp_path / "checkpoints") == log
    assert find_train_log(tmp_path / "absent") is None


def test_peak_memory_from_smi_uses_max_mib(tmp_path):
    log = tmp_path / "gpu_mem.log"
    log.write_text("1200\n4300\n1700,\n", encoding="utf-8")
    assert peak_memory_from_smi(log) == pytest.approx(4300 / 1024, abs=1e-3)
    assert peak_memory_from_smi(tmp_path / "absent.log") == 0.0


def _package(root):
    (root / "benchmark").mkdir(parents=True, exist_ok=True)
    tools = [{"name": "math.factorial", "parameters": {"required": ["n"]}}]
    write_jsonl(
        root / "benchmark" / "dev_questions.jsonl",
        [{"id": "simple_0", "question": [[{"role": "user", "content": "factorial of 5"}]], "function": tools}],
    )
    write_jsonl(
        root / "benchmark" / "dev_answers.jsonl",
        [{"id": "simple_0", "ground_truth": [{"math.factorial": {"n": [5]}}]}],
    )
    (root / "benchmark" / "quick100_ids.csv").write_text("sample_id\n", encoding="utf-8")
    (root / "train").mkdir(exist_ok=True)
    write_jsonl(root / "train" / "initial_train.jsonl", [])
    return root


def test_infer_rejects_adapter_dir_without_adapter(tmp_path, monkeypatch):
    import shutil
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    for name in ("stage2_lora.yaml", "eval.yaml"):
        shutil.copy(repo / "configs" / name, tmp_path / "configs" / name)
    package = _package(tmp_path / "student_package")
    empty = tmp_path / "checkpoints" / "stage2"
    empty.mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="没有找到 adapter"):
        cli_main(
            [
                "infer",
                "--config",
                "configs/stage2_lora.yaml",
                "--data-dir",
                str(package),
                "--split",
                "dev",
                "--adapter",
                str(empty),
                "--out",
                str(tmp_path / "outputs" / "pred.jsonl"),
            ]
        )


def test_swift_config_carries_gradient_checkpointing(tmp_path):
    """8G 显存预案里开了梯度检查点，这个开关必须真的写进 swift 配置。"""
    import yaml

    from tool_sft.config import load_config
    from tool_sft.train.sft import SWIFT_KEYS, build_swift_config

    path = tmp_path / "stage2_lora.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "model": {"base": "Qwen/Qwen2.5-0.5B", "revision": "rev1", "template_hash": "tpl"},
                "train": {
                    "train_type": "lora",
                    "per_device_batch_size": 2,
                    "gradient_accumulation_steps": 8,
                    "max_length": 2048,
                    "gradient_checkpointing": True,
                },
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    payload = build_swift_config(load_config(path), "data/train.jsonl", "checkpoints/stage2", "stage2")
    assert payload["gradient_checkpointing"] is True
    assert payload["per_device_train_batch_size"] == 2
    assert payload["gradient_accumulation_steps"] == 8
    assert payload["max_length"] == 2048
    assert set(payload) <= set(SWIFT_KEYS)
    # 默认关闭时也要显式写 false，避免落到框架默认值上
    assert "gradient_checkpointing" in payload


def _load_compare_script():
    import importlib.util
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("compare_predictions", repo / "scripts" / "compare_predictions.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _pred_file(tmp_path, name, rows):
    from tool_sft.data.io import write_jsonl

    path = tmp_path / f"{name}.jsonl"
    write_jsonl(path, rows)
    path.with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "prompt_mode": "guided",
                "prompt_hash": "p",
                "template_hash": "t",
                "config_fingerprint": "c",
                "adapter": "checkpoints/stage2",
                "split": "dev",
                "count": len(rows),
            }
        ),
        encoding="utf-8",
    )
    return path


def _pred(sample_id, raw, finish="array", status="ok", calls=None):
    return {
        "sample_id": sample_id,
        "raw_output": raw,
        "parse_status": status,
        "calls": calls or [],
        "error": "",
        "prompt": "",
        "finish_reason": finish,
        "generated_tokens": 5,
    }


def test_compare_predictions_reports_identical_and_differing(tmp_path):
    compare = _load_compare_script()
    rows = [_pred("simple_0", "[]"), _pred("simple_1", '[{"name":"f","arguments":{}}]', calls=[{"name": "f", "arguments": {}}])]
    left = _pred_file(tmp_path, "left", rows)
    right = _pred_file(tmp_path, "right", rows)
    same = compare._compare(left, right, 10)
    assert same["raw_output_agreement"] == 1.0
    assert same["differing_raw_output_count"] == 0
    assert same["meta_mismatch"] == {}

    changed = list(rows)
    changed[1] = _pred("simple_1", "[{\"name\":\"g\",\"arguments\":{}}]", finish="length",
                       calls=[{"name": "g", "arguments": {}}])
    right2 = _pred_file(tmp_path, "right2", changed)
    diff = compare._compare(left, right2, 10)
    assert diff["differing_raw_output_count"] == 1
    assert diff["differing_raw_output"] == ["simple_1"]
    assert diff["calls_agreement"] == 0.5
    assert diff["finish_reason_agreement"] == 0.5
    assert diff["examples"][0]["sample_id"] == "simple_1"


def test_compare_predictions_flags_meta_mismatch(tmp_path):
    compare = _load_compare_script()
    rows = [_pred("simple_0", "[]")]
    left = _pred_file(tmp_path, "left", rows)
    right = _pred_file(tmp_path, "right", rows)
    meta = json.loads(right.with_suffix(".meta.json").read_text(encoding="utf-8"))
    meta["config_fingerprint"] = "other"
    right.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert "config_fingerprint" in compare._compare(left, right, 10)["meta_mismatch"]
