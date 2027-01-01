"""ms-swift 配置生成与三阶段同起点断言。

ms-swift 的 `--config` 只接受它自己的训练参数；配置指纹、模板 hash、阶段名这类
用于复现与比对的字段不能混进同一个文件，否则会被当成未知参数拒绝。这里把两部分
分开写：`*.yaml` 给 swift，`*.meta.json` 留给报告和复核。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from ..config import Config

# ms-swift sft 认识的参数；新增字段先确认框架支持，再放进来。
SWIFT_KEYS: tuple[str, ...] = (
    "model",
    "model_revision",
    "use_hf",
    "template",
    "train_type",
    "dataset",
    "val_dataset",
    "split_dataset_ratio",
    "save_strategy",
    "eval_strategy",
    "load_best_model_at_end",
    "metric_for_best_model",
    "greater_is_better",
    "output_dir",
    "num_train_epochs",
    "learning_rate",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "max_length",
    "gradient_checkpointing",
    "packing",
    "torch_dtype",
    "loss_scale",
    "lora_rank",
    "lora_alpha",
    "lora_dropout",
)


def build_swift_config(config: Config, dataset: str, output_dir: str, stage: str, validation=None) -> dict[str, Any]:
    train = config.get("train", {})
    payload = {
        "model": config.get("model.base"),
        "model_revision": config.get("model.revision", "main"),
        "use_hf": True,
        "template": "qwen2_5",
        "train_type": train.get("train_type", "lora"),
        "dataset": dataset,
        "output_dir": output_dir,
        "num_train_epochs": train.get("num_train_epochs", 3),
        "learning_rate": train.get("learning_rate", 1e-4),
        "per_device_train_batch_size": train.get("per_device_batch_size", 4),
        "gradient_accumulation_steps": train.get("gradient_accumulation_steps", 4),
        "max_length": train.get("max_length", 4096),
        "gradient_checkpointing": bool(train.get("gradient_checkpointing", False)),
        "packing": train.get("packing", False),
        "torch_dtype": train.get("torch_dtype", "bfloat16"),
        "loss_scale": train.get("loss_scale", "default"),
        "lora_rank": train.get("lora_rank", 8),
        "lora_alpha": train.get("lora_alpha", 16),
        "lora_dropout": train.get("lora_dropout", 0.05),
    }
    if validation:
        if Path(dataset).resolve() == Path(validation).resolve():
            raise ValueError("验证集与训练集路径相同")
        payload.update(
            val_dataset=Path(validation).as_posix(), split_dataset_ratio=0.0,
            save_strategy="epoch", eval_strategy="epoch", load_best_model_at_end=True,
            metric_for_best_model="eval_loss", greater_is_better=False,
        )
    return payload


def build_swift_meta(config: Config, dataset: str, output_dir: str, stage: str) -> dict[str, Any]:
    return {
        "stage": stage,
        "base": config.get("model.base"),
        "revision": config.get("model.revision", "main"),
        "dataset": dataset,
        "output_dir": output_dir,
        "template_hash": config.get("model.template_hash", ""),
        "config_fingerprint": config.fingerprint(),
        "swift_keys": list(SWIFT_KEYS),
    }


def meta_path(path: str | Path) -> Path:
    path = Path(path)
    return path.with_suffix(".meta.json")


def write_swift_config(config: Config, dataset: str, output_dir: str, stage: str, path: str | Path, validation=None) -> Path:
    payload = build_swift_config(config, dataset, output_dir, stage, validation)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 显式写 UTF-8、不排序键，便于人工对照两份阶段配置。
    path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    meta = build_swift_meta(config, dataset, output_dir, stage)
    meta["val_dataset"] = payload.get("val_dataset")
    meta["swift_keys"] = list(payload)
    meta_path(path).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def assert_same_base(configs: list[Config]) -> None:
    """三阶段必须从同一 base 路径与 revision 起步。"""
    bases = {(c.get("model.base"), c.get("model.revision")) for c in configs}
    if len(bases) > 1:
        raise ValueError(f"三阶段 base 不一致: {bases}")
    if len({cfg.get("model.template_hash") for cfg in configs}) > 1:
        raise ValueError("模板指纹不一致")
    if any(cfg.get("inference") != configs[0].get("inference") for cfg in configs):
        raise ValueError("三阶段推理设置不一致")


def find_adapter_dir(path: str | Path) -> Path | None:
    """在 ms-swift 输出目录里定位可推理的 adapter。

    swift 会把产物写到 `output_dir/v0-<时间戳>/checkpoint-<step>/`，best 记录在
    `trainer_state.json` 的 `best_model_checkpoint` 里。这里按这个顺序找：
    路径本身带 adapter_config.json → 用它；否则读 trainer_state → 否则取最新的
    checkpoint 目录。找不到返回 None，由调用方决定报错还是回退。
    """
    root = Path(path)
    if not root.exists():
        return None
    if (root / "adapter_config.json").is_file():
        return root
    # 每个 checkpoint-N 目录都有自己的 trainer_state.json，里面记的是“当时”的 best；
    # 要取训练结束时最新那份（global_step 最大）的 best_model_checkpoint，
    # 否则会按目录名顺序拿到最早的 checkpoint。
    best_states: list[tuple[int, Path]] = []
    for state_file in sorted(root.rglob("trainer_state.json")):
        try:
            state = json.loads(state_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        best = state.get("best_model_checkpoint")
        if best and (Path(best) / "adapter_config.json").is_file():
            best_states.append((int(state.get("global_step") or 0), Path(best)))
    if best_states:
        return max(best_states, key=lambda row: row[0])[1]
    candidates = [c.parent for c in root.rglob("adapter_config.json")]
    if not candidates:
        return None
    return max(candidates, key=lambda candidate: candidate.stat().st_mtime)


def find_train_log(output_dir: str | Path) -> Path | None:
    """毫秒级日志：swift 把 logging.jsonl 写在 `output_dir/v0-<时间戳>/` 下。"""
    root = Path(output_dir)
    if not root.exists():
        return None
    logs = sorted(root.rglob("logging.jsonl"), key=lambda candidate: candidate.stat().st_mtime)
    return logs[-1] if logs else None


def build_command(swift_config_path: str | Path) -> list[str]:
    return [sys.executable, "-m", "swift.cli.main", "sft", "--config", str(swift_config_path)]


def run_swift(swift_config_path: str | Path, execute: bool = False) -> int:
    command = build_command(swift_config_path)
    if not execute:
        print(" ".join(command))
        return 0
    return subprocess.call(command)
