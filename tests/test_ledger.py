import json

import numpy as np
import pytest
import yaml
from safetensors.numpy import save_file

from tool_sft.cli import main as cli_main
from tool_sft.config import load_config
from tool_sft.train.formatting import IM_END, count_supervised_tokens
from tool_sft.train.ledger import (
    LEDGER_FIELDS,
    build_ledger,
    count_parameters,
    count_trainable_params,
    gpu_hours,
    missing_fields,
    peak_memory_gib,
    write_ledger,
)


class _Tokenizer:
    """够用的假分词器：一个字符一个 token，<|im_end|> 单独占一个 id。"""

    chat_template = "chatml"
    eos_token_id = 10

    def convert_tokens_to_ids(self, token):
        return 500 if token == IM_END else None

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(c) for c in text.replace(IM_END, chr(500))]}

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids)).replace(chr(500), IM_END)


def _stage_config(tmp_path, name="stage2_lora.yaml"):
    path = tmp_path / name
    path.write_text(
        yaml.safe_dump(
            {
                "model": {"base": "Qwen/Qwen2.5-0.5B", "revision": "rev1", "template_hash": "tpl"},
                "train": {
                    "train_type": "lora",
                    "lora_rank": 8,
                    "lora_alpha": 16,
                    "lora_dropout": 0.05,
                    "learning_rate": 1.0e-4,
                    "num_train_epochs": 3,
                    "per_device_batch_size": 4,
                    "gradient_accumulation_steps": 4,
                    "max_length": 4096,
                    "packing": False,
                    "torch_dtype": "bfloat16",
                    "loss_scale": "default",
                },
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    return load_config(path)


def _weights(path, shapes):
    path.mkdir(parents=True, exist_ok=True)
    save_file({key: np.zeros(shape, dtype=np.float32) for key, shape in shapes.items()}, str(path / "model.safetensors"))
    return path


def _dataset(path, rows=3):
    lines = [
        json.dumps({"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "x"}]})
        for i in range(rows)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_count_parameters_sums_tensor_sizes(tmp_path):
    base = _weights(tmp_path / "base", {"a": (4, 4), "b": (2,)})
    assert count_parameters(base) == 18
    assert count_parameters(base / "model.safetensors") == 18
    assert count_trainable_params(base) == 18


def test_count_parameters_finds_nested_adapter(tmp_path):
    checkpoint = _weights(tmp_path / "ckpt" / "checkpoint-700", {"lora_A": (8, 16), "lora_B": (16, 8)})
    # 训练产物在 output_dir/checkpoint-*/ 下，应能递归找到
    assert count_parameters(tmp_path / "ckpt") == 256
    assert count_trainable_params(checkpoint) == 256


def test_count_parameters_reports_missing_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        count_parameters(tmp_path / "nope")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        count_parameters(empty)


def test_build_ledger_has_all_seven_fields(tmp_path):
    config = _stage_config(tmp_path)
    ledger = build_ledger(
        config,
        sample_count=2000,
        valid_tokens=1_200_000,  # 单轮有效 token
        trainable_params=2_000_000,
        total_params=500_000_000,
        gpu_hours=2.5,
        stage="stage2",
        dataset="data/versions/stage2/train.jsonl",
        adapter="checkpoints/stage2",
        wall_seconds=1800.0,
    )
    assert list(LEDGER_FIELDS) == [
        "训练目标",
        "参与_loss_token范围",
        "可训练参数比例",
        "数据规模",
        "训练轮数",
        "算力开销",
        "有效训练token数",
    ]
    assert all(field in ledger for field in LEDGER_FIELDS)
    assert ledger["训练目标"] == "lora"
    assert "label=-100" in ledger["参与_loss_token范围"]
    assert ledger["可训练参数比例"]["ratio"] == pytest.approx(0.004)
    assert ledger["可训练参数比例"]["ratio_percent"] == pytest.approx(0.4)
    assert ledger["数据规模"]["samples"] == 2000
    assert ledger["训练轮数"] == 3
    assert ledger["算力开销"]["gpu_hours"] == 2.5
    # 记录里报的是训练总有效 token = 单轮 × 轮数
    assert ledger["有效训练token数"] == 3_600_000
    assert ledger["有效token明细"]["单轮有效token"] == 1_200_000
    assert ledger["有效token明细"]["轮数"] == 3
    assert ledger["config_fingerprint"] == config.fingerprint()
    assert missing_fields(ledger) == []


def test_missing_fields_flags_trainable_and_tokens(tmp_path):
    ledger = build_ledger(_stage_config(tmp_path), sample_count=2000, valid_tokens=0, gpu_hours=0.0)
    absent = missing_fields(ledger)
    assert "可训练参数比例" in absent
    assert "有效训练token数" in absent
    assert "训练目标" not in absent


def test_count_supervised_tokens_counts_only_assistant_label():
    rows = [
        {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
                      {"role": "assistant", "content": "[]"}]},
        {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q2"},
                      {"role": "assistant", "content": '[{"name":"f"}]'}]},
    ]
    stats = count_supervised_tokens(_Tokenizer(), rows, max_length=4096)
    assert stats["samples"] == 2
    # 只有 assistant 段（含 <|im_end|> 与换行）参与 loss
    # <|im_end|> 与换行各算 1 个 token（假分词器把整枚标记映射成单个 id）
    expected = (len("[]") + 1 + 1) + (len('[{"name":"f"}]') + 1 + 1)
    assert stats["supervised_tokens"] == expected
    assert stats["max_tokens"] >= expected
    assert stats["longest_line"] in (1, 2)


def test_gpu_hours_and_peak_memory(tmp_path):
    assert gpu_hours(3600, 1) == 1.0
    assert gpu_hours(1800, 2) == 1.0
    assert gpu_hours(0, 1) == 0.0

    log = tmp_path / "logging.jsonl"
    log.write_text(
        "\n".join(
            [
                json.dumps({"loss": 1.2, "memory(GiB)": 5.5}),
                "not json",
                json.dumps({"loss": 0.8, "memory(GiB)": 7.25}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert peak_memory_gib(log) == 7.25
    assert peak_memory_gib(tmp_path / "absent.jsonl") == 0.0


def test_write_ledger_writes_json_and_markdown(tmp_path):
    ledger = build_ledger(_stage_config(tmp_path), sample_count=10, valid_tokens=5, gpu_hours=0.1)
    out = write_ledger(ledger, tmp_path / "ledger_stage2.json")
    assert out.name == "ledger_stage2.json"
    assert json.loads(out.read_text(encoding="utf-8"))["有效训练token数"] == 15  # 单轮 5 × 3 轮
    markdown = out.with_suffix(".md").read_text(encoding="utf-8")
    assert "训练记录（未标注阶段）" in markdown
    assert "待补字段" in markdown  # 缺可训练参数时要在报告里显式提示


def test_train_records_wall_seconds_and_gpus_in_meta(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "stage2_lora.yaml"
    config_path.write_text(yaml.safe_dump({"model": {"base": "Qwen/Qwen2.5-0.5B", "revision": "rev1"}}), encoding="utf-8")
    dataset = _dataset(tmp_path / "train.jsonl")
    out = tmp_path / "outputs" / "swift_stage2.yaml"

    code = cli_main(
        [
            "train",
            "--config",
            str(config_path),
            "--dataset",
            str(dataset),
            "--output-dir",
            str(tmp_path / "checkpoints" / "stage2"),
            "--stage",
            "stage2",
            "--out",
            str(out),
            "--gpus",
            "2",
        ]
    )
    assert code == 0
    meta = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["execute"] is False
    assert meta["gpus"] == 2
    assert meta["wall_seconds"] >= 0
    assert meta["started_utc"] and meta["finished_utc"]


def test_ledger_cli_counts_params_and_uses_meta(tmp_path):
    _stage_config(tmp_path)
    dataset = _dataset(tmp_path / "train.jsonl")
    _weights(tmp_path / "ckpt" / "checkpoint-3", {"lora_A": (8, 16), "lora_B": (16, 8)})
    base = _weights(tmp_path / "base", {"w": (10, 10)})
    meta = tmp_path / "swift_stage2.meta.json"
    meta.write_text(
        json.dumps({"wall_seconds": 3600.0, "gpus": 1, "train_log": str(tmp_path / "logging.jsonl")}),
        encoding="utf-8",
    )
    (tmp_path / "logging.jsonl").write_text(json.dumps({"memory(GiB)": 6.5}) + "\n", encoding="utf-8")
    out = tmp_path / "outputs" / "ledger_stage2.json"

    code = cli_main(
        [
            "ledger",
            "--config",
            str(tmp_path / "stage2_lora.yaml"),
            "--dataset",
            str(dataset),
            "--adapter",
            str(tmp_path / "ckpt"),
            "--model-dir",
            str(base),
            "--meta",
            str(meta),
            "--stage",
            "stage2",
            "--valid-tokens",
            "1234",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    ledger = json.loads(out.read_text(encoding="utf-8"))
    params = ledger["可训练参数比例"]
    assert params["trainable"] == 256
    assert params["total"] == 100 + 256  # Base 加 adapter，adapter 自身也算进总量
    assert ledger["算力开销"]["gpu_hours"] == pytest.approx(1.0)
    assert ledger["算力开销"]["peak_memory_gib"] == pytest.approx(6.5)
    assert ledger["有效训练token数"] == 1234 * 3  # 单轮 1234 × 3 轮
    assert ledger["有效token明细"]["单轮有效token"] == 1234
    assert ledger["数据规模"]["samples"] == 3
    assert ledger["数据规模"]["dataset_sha256"]
    assert ledger["stage"] == "stage2"
