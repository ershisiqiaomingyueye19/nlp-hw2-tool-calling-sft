import json

import pytest
import yaml

from tool_sft.config import load_config
from tool_sft.train.sft import SWIFT_KEYS, assert_same_base, meta_path, write_swift_config


def _config(tmp_path, name="stage2_lora.yaml", base="Qwen/Qwen2.5-0.5B", lr=1.0e-4):
    path = tmp_path / name
    path.write_text(
        yaml.safe_dump(
            {
                "model": {"base": base, "revision": "main", "template_hash": "abc123"},
                "train": {
                    "train_type": "lora",
                    "lora_rank": 8,
                    "lora_alpha": 16,
                    "lora_dropout": 0.05,
                    "learning_rate": lr,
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


def test_swift_config_only_contains_framework_keys(tmp_path):
    config = _config(tmp_path)
    out = tmp_path / "swift_stage2.yaml"
    write_swift_config(config, "data/train.jsonl", "checkpoints/stage2", "stage2", out)

    payload = yaml.safe_load(out.read_text(encoding="utf-8"))
    # 配置指纹、模板 hash、阶段名必须留在 sidecar，否则 swift 会当未知参数拒绝
    assert set(payload) <= set(SWIFT_KEYS)
    assert payload["model"] == "Qwen/Qwen2.5-0.5B"
    assert payload["learning_rate"] == pytest.approx(1.0e-4)
    assert payload["lora_rank"] == 8
    assert "config_fingerprint" not in payload
    assert "template_hash" not in payload


def test_swift_meta_records_fingerprint_and_template(tmp_path):
    config = _config(tmp_path)
    out = tmp_path / "swift_stage2.yaml"
    write_swift_config(config, "data/train.jsonl", "checkpoints/stage2", "stage2", out)

    meta = json.loads(meta_path(out).read_text(encoding="utf-8"))
    assert meta["stage"] == "stage2"
    assert meta["template_hash"] == "abc123"
    assert meta["config_fingerprint"] == config.fingerprint()
    assert meta_path(out).name == "swift_stage2.meta.json"


def test_same_base_accepts_matching_configs(tmp_path):
    first = _config(tmp_path, "stage2.yaml")
    second = _config(tmp_path, "stage3.yaml", lr=5.0e-5)
    assert_same_base([first, second])


def test_same_base_rejects_different_revisions(tmp_path):
    first = _config(tmp_path, "stage2.yaml")
    second = _config(tmp_path, "stage3.yaml", base="Qwen/Qwen2.5-1.5B")
    with pytest.raises(ValueError):
        assert_same_base([first, second])
