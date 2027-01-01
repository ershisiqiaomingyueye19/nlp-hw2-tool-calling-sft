"""配置加载、默认值与指纹。"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "schema_version": "0.1.0",
    "data": {
        "root": "data/student_package",
        "train_dir": "train",
        "benchmark_dir": "benchmark",
        "seed": 42,
    },
    "build": {
        "negative_ratio": 0.12,
        "namespace_prob": 0.5,
        "mask_prob": 0.0,
        "use_namespaces": True,
        "max_call_count": 10,
        "dedup_queries": True,
    },
    "model": {
        "base": "Qwen/Qwen2.5-0.5B",
        "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
        "template_hash": "812ceb543d487a2a05dacb37968254f156c8814ce138fa1b608c94a95099982e",
    },
    "train": {
        "train_type": "lora",
        "lora_rank": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "learning_rate": 1e-4,
        "num_train_epochs": 3,
        "per_device_batch_size": 4,
        "gradient_accumulation_steps": 4,
        "max_length": 4096,
        "gradient_checkpointing": False,
        "packing": False,
        "torch_dtype": "bfloat16",
        "loss_scale": "default",
    },
    "inference": {
        "prompt_mode": "guided",
        "prompt_hash": "a4f6fd5d958cea2d9a0954736bd17f43fc772cbbe2cb91a271e6a4294516f65e",
        "do_sample": False,
        "max_new_tokens": 512,
        "batch_size": 8,
        "stop": "<|im_end|>",
    },
    "eval": {
        "aliases": {},
        "numeric_tolerance": 0.0,
        "exclude_quick100_from_dev_report": True,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


@dataclass
class Config:
    data: dict[str, Any]
    path: Path | None = None

    def get(self, dotted: str, default: Any = None) -> Any:
        current: Any = self.data
        for part in dotted.split("."):
            if not isinstance(current, dict) or part not in current:
                return default
            current = current[part]
        return current

    @property
    def data_root(self) -> Path:
        env = os.getenv("TOOL_SFT_DATA_DIR")
        return Path(env) if env else Path(self.get("data.root", "data/student_package"))

    def fingerprint(self) -> str:
        payload = json.dumps(self.data, ensure_ascii=False, sort_keys=True)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def load_config(path: str | Path | None = None) -> Config:
    override: dict[str, Any] = {}
    if path:
        with open(path, encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"配置文件必须是 YAML 对象: {path}")
        override = loaded
    return Config(data=_deep_merge(DEFAULT_CONFIG, override), path=Path(path) if path else None)

