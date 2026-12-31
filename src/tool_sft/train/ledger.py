"""训练记录七项：目标、loss 范围、可训练比例、数据规模、轮数、算力、有效 token。

七项都要求能对上日志或权重，不允许手填。因此：

- 可训练参数比例从权重文件本身数出来（LoRA 只有 adapter 张量参与训练，
  分母是 Base 与 adapter 之和），不加载权重到内存，只读 safetensors 头；
- 算力开销取训练进程的实际墙钟时间（`train` 子命令写进 `*.meta.json`）；
- 有效训练 token 数按 `formatting.encode_supervised` 的 label 掩码逐条统计。

写盘用 `write_ledger`，JSON 给机器比对，Markdown 直接进报告。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from ..config import Config

LEDGER_FIELDS: tuple[str, ...] = (
    "训练目标",
    "参与_loss_token范围",
    "可训练参数比例",
    "数据规模",
    "训练轮数",
    "算力开销",
    "有效训练token数",
)


def _safetensors_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix == ".safetensors" else []
    return sorted(path.rglob("*.safetensors"))


def count_parameters(path: str | Path) -> int:
    """统计权重目录里的张量元素数；只读 safetensors 头，不把权重读进内存。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"未找到权重路径：{path}")
    files = _safetensors_files(path)
    if not files:
        raise ValueError(f"路径下没有 safetensors 权重：{path}")
    try:
        from safetensors import safe_open
    except ImportError as error:  # pragma: no cover - 训练环境必然装了 safetensors
        raise ValueError("统计参数量需要 safetensors：pip install safetensors") from error
    total = 0
    for file in files:
        with safe_open(str(file), framework="numpy") as handle:
            # safe_open 不是 dict，不能直接迭代；keys() 是它唯一的枚举入口
            keys = handle.keys()
            for key in keys:
                total += int(math.prod(handle.get_slice(key).get_shape()))
    return total


def count_trainable_params(adapter_path: str | Path) -> int:
    """LoRA 的可训练参数就是 adapter 目录里的张量（含 modules_to_save）。"""
    return count_parameters(adapter_path)


def peak_memory_gib(train_log: str | Path) -> float:
    """从 ms-swift 的 logging.jsonl 里取显存峰值（无该字段时返回 0）。"""
    path = Path(train_log)
    if not path.is_file():
        return 0.0
    peak = 0.0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            for key, value in record.items():
                if "memory" in key.lower() and isinstance(value, (int, float)):
                    peak = max(peak, float(value))
    return round(peak, 3)


def peak_memory_from_smi(path: str | Path) -> float:
    """从 nvidia-smi 采样日志取显存峰值（单位 MiB，转成 GiB）。

    ms-swift 的 logging.jsonl 不记显存，训练时另起一条采样即可：
    `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 5 > gpu_mem.log`
    """
    path = Path(path)
    if not path.is_file():
        return 0.0
    peak_mib = 0.0
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip().rstrip(",")
        try:
            peak_mib = max(peak_mib, float(line))
        except ValueError:
            continue
    return round(peak_mib / 1024, 3)


def gpu_hours(wall_seconds: float, gpus: int = 1) -> float:
    """GPU 时 = 实际墙钟小时 × 卡数。"""
    if wall_seconds <= 0:
        return 0.0
    return round(wall_seconds / 3600.0 * max(int(gpus), 1), 4)


def build_ledger(
    config: Config,
    sample_count: int,
    valid_tokens: int,
    trainable_params: int = 0,
    total_params: int = 0,
    gpu_hours: float = 0.0,
    packing_sequences: int = 0,
    *,
    gpus: int = 1,
    stage: str = "",
    dataset: str = "",
    dataset_sha256: str = "",
    adapter: str = "",
    wall_seconds: float = 0.0,
    peak_gib: float = 0.0,
    valid_tokens_source: str = "",
    tokens_per_epoch: dict[str, Any] | None = None,
) -> dict[str, Any]:
    train = config.get("train", {})
    epochs = int(train.get("num_train_epochs", 3) or 1)
    ratio = round(trainable_params / total_params, 6) if total_params else 0.0
    # valid_tokens 传的是单轮的有效 token 数；训练总有效 token 还要乘轮数
    total_valid = valid_tokens * epochs
    ledger: dict[str, Any] = {
        "训练目标": train.get("train_type", "lora"),
        "参与_loss_token范围": (
            "仅 assistant 段（prompt label=-100），含 <|im_end|> 与换行；"
            f"loss_scale={train.get('loss_scale', 'default')}"
        ),
        "可训练参数比例": {
            "trainable": trainable_params,
            "total": total_params,
            "ratio": ratio,
            "ratio_percent": round(ratio * 100, 4) if ratio else 0.0,
        },
        "数据规模": {
            "samples": sample_count,
            "packing_sequences": packing_sequences,
            "dataset": dataset,
            "dataset_sha256": dataset_sha256,
        },
        "训练轮数": epochs,
        "算力开销": {
            "gpu_hours": gpu_hours,
            "gpus": max(int(gpus), 1),
            "wall_seconds": round(wall_seconds, 1),
            "peak_memory_gib": peak_gib,
        },
        "有效训练token数": total_valid,
        "有效token明细": {
            "单轮有效token": valid_tokens,
            "轮数": epochs,
            "总计": total_valid,
            "数据集token": tokens_per_epoch or {},
        },
        "有效token统计口径": valid_tokens_source,
        "stage": stage,
        "base": config.get("model.base"),
        "revision": config.get("model.revision"),
        "template_hash": config.get("model.template_hash"),
        "adapter": adapter,
        "lora": {
            "rank": train.get("lora_rank"),
            "alpha": train.get("lora_alpha"),
            "dropout": train.get("lora_dropout"),
        },
        "config_fingerprint": config.fingerprint(),
    }
    return ledger


def missing_fields(ledger: dict[str, Any]) -> list[str]:
    """交稿前自检：七项里还没填上的字段。"""
    absent: list[str] = []
    for field in LEDGER_FIELDS:
        value = ledger.get(field)
        if value in (None, "", 0, {}, []):
            absent.append(field)
    params = ledger.get("可训练参数比例") or {}
    if isinstance(params, dict) and not params.get("trainable"):
        absent.append("可训练参数比例")
    return absent


def write_ledger(ledger: dict[str, Any], out_path: str | Path) -> Path:
    """写出 JSON 与同名 Markdown：传目录时写 `ledger.json`/`ledger.md`。"""
    out = Path(out_path)
    if out.suffix:
        out.parent.mkdir(parents=True, exist_ok=True)
        target = out.with_suffix(".json")
    else:
        out.mkdir(parents=True, exist_ok=True)
        target = out / "ledger.json"
    target.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# 训练记录（{ledger.get('stage') or '未标注阶段'}）", ""]
    for key, value in ledger.items():
        if isinstance(value, dict):
            rendered = json.dumps(value, ensure_ascii=False)
        else:
            rendered = str(value)
        lines.append(f"- **{key}**：{rendered}")
    absent = missing_fields(ledger)
    if absent:
        lines += ["", f"待补字段：{'、'.join(absent)}"]
    target.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
