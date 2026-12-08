"""ms-swift 配置生成与三阶段同起点断言。"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from ..config import Config


def build_swift_config(config: Config, dataset: str, output_dir: str, stage: str) -> dict[str, Any]:
    train = config.get("train", {})
    return {
        "model": config.get("model.base"),
        "model_revision": config.get("model.revision", "main"),
        "train_type": train.get("train_type", "lora"),
        "dataset": dataset,
        "output_dir": output_dir,
        "num_train_epochs": train.get("num_train_epochs", 3),
        "learning_rate": train.get("learning_rate", 1e-4),
        "per_device_train_batch_size": train.get("per_device_batch_size", 4),
        "gradient_accumulation_steps": train.get("gradient_accumulation_steps", 4),
        "max_length": train.get("max_length", 4096),
        "packing": train.get("packing", False),
        "torch_dtype": train.get("torch_dtype", "bfloat16"),
        "loss_scale": train.get("loss_scale", "default"),
        "lora_rank": train.get("lora_rank", 8),
        "lora_alpha": train.get("lora_alpha", 16),
        "lora_dropout": train.get("lora_dropout", 0.05),
        "stage": stage,
        "config_fingerprint": config.fingerprint(),
        "template_hash": config.get("model.template_hash", ""),
    }


def write_swift_config(config: Config, dataset: str, output_dir: str, stage: str, path: str | Path) -> Path:
    payload = build_swift_config(config, dataset, output_dir, stage)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def assert_same_base(configs: list[Config]) -> None:
    """三阶段必须从同一 base 路径与 revision 起步。"""
    bases = {(c.get("model.base"), c.get("model.revision")) for c in configs}
    if len(bases) > 1:
        raise ValueError(f"三阶段 base 不一致: {bases}")


def build_command(swift_config_path: str | Path) -> list[str]:
    return ["swift", "sft", "--config", str(swift_config_path)]


def run_swift(swift_config_path: str | Path, execute: bool = False) -> int:
    command = build_command(swift_config_path)
    if not execute:
        print(" ".join(command))
        return 0
    return subprocess.call(command)
