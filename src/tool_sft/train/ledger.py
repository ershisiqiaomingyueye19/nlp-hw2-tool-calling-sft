"""训练台账七项：目标、loss 范围、可训练比例、数据规模、轮数、算力、有效 token。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import Config


def build_ledger(
    config: Config,
    sample_count: int,
    valid_tokens: int,
    trainable_params: int = 0,
    total_params: int = 0,
    gpu_hours: float = 0.0,
    packing_sequences: int = 0,
) -> dict[str, Any]:
    train = config.get("train", {})
    ratio = round(trainable_params / total_params, 6) if total_params else 0.0
    return {
        "训练目标": train.get("train_type", "lora"),
        "参与_loss_token范围": "仅 assistant 段（prompt label=-100）",
        "可训练参数比例": ratio,
        "数据规模": {"samples": sample_count, "packing_sequences": packing_sequences},
        "训练轮数": train.get("num_train_epochs", 3),
        "算力开销": {"gpu_hours": gpu_hours, "gpus": 1},
        "有效训练token数": valid_tokens,
        "base": config.get("model.base"),
        "revision": config.get("model.revision"),
        "config_fingerprint": config.fingerprint(),
    }


def write_ledger(ledger: dict[str, Any], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ledger.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 训练台账", ""]
    for key, value in ledger.items():
        lines.append(f"- **{key}**：{value}")
    (out / "ledger.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
