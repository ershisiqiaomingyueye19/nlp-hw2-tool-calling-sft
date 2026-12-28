"""数据审计：缺陷清单 + 分层统计 + 脏样本清单。"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from ..config import Config
from ..schemas import ToolSample
from .io import load_benchmark, load_training


def _normalize_query(query: str) -> str:
    return " ".join(query.lower().split())


def dataset_stats(samples: list[ToolSample], max_call_count: int = 10) -> dict[str, Any]:
    call_counts = Counter(len(s.target_calls) for s in samples)
    tool_counts = Counter(len(s.tools) for s in samples)
    param_types: Counter[str] = Counter()
    anomalies: list[str] = []
    empty_calls: list[str] = []
    namespace_samples = 0

    for sample in samples:
        if not sample.target_calls:
            empty_calls.append(sample.sample_id)
        if len(sample.target_calls) > max_call_count:
            anomalies.append(sample.sample_id)
        if any("." in str(tool.get("name", "")) for tool in sample.tools):
            namespace_samples += 1
        for call in sample.target_calls:
            for value in (call.get("arguments") or {}).values():
                param_types[type(value).__name__] += 1

    query_counter = Counter(_normalize_query(s.query) for s in samples)
    duplicates = {q: count for q, count in query_counter.items() if count > 1}
    exact_counter = Counter(s.query for s in samples)
    exact_duplicates = {q: count for q, count in exact_counter.items() if count > 1}
    return {
        "total": len(samples),
        "empty_calls": len(empty_calls),
        "empty_call_ids": empty_calls[:20],
        "call_count_dist": {str(k): v for k, v in sorted(call_counts.items())},
        "max_call_count": max(call_counts) if call_counts else 0,
        "tool_count_dist": {str(k): v for k, v in sorted(tool_counts.items())},
        "tool_count_median": _median(tool_counts),
        "namespace_sample_ratio": round(namespace_samples / len(samples), 4) if samples else 0.0,
        "param_types": dict(param_types),
        "duplicate_query_groups": len(duplicates),
        "duplicate_query_extra": sum(c - 1 for c in duplicates.values()),
        "duplicate_query_groups_exact": len(exact_duplicates),
        "duplicate_query_extra_exact": sum(c - 1 for c in exact_duplicates.values()),
        "duplicate_query_examples": [q[:120] for q in list(duplicates)[:5]],
        "anomaly_ids": anomalies[:20],
    }


def _median(counter: Counter[int]) -> float:
    if not counter:
        return 0.0
    total = sum(counter.values())
    cumulative = 0
    for value in sorted(counter):
        cumulative += counter[value]
        if cumulative >= total / 2:
            return float(value)
    return 0.0


def benchmark_stats(items) -> dict[str, Any]:
    categories = Counter(item.category for item in items)
    empty_answers = [item.sample_id for item in items if not item.ground_truth]
    namespace = sum(
        1 for item in items if any("." in str(tool.get("name", "")) for tool in item.tools)
    )
    tool_counts = Counter(len(item.tools) for item in items)
    return {
        "total": len(items),
        "categories": dict(categories),
        "empty_answers": len(empty_answers),
        "empty_answer_ids": empty_answers[:20],
        "namespace_tool_ratio": round(namespace / len(items), 4) if items else 0.0,
        "tool_count_dist": {str(k): v for k, v in sorted(tool_counts.items())},
        "single_tool_ratio": round(tool_counts.get(1, 0) / len(items), 4) if items else 0.0,
    }


def query_overlap(left: list[ToolSample], right: list[ToolSample], limit: int = 20) -> dict[str, Any]:
    left_map = {_normalize_query(s.query): s.sample_id for s in left}
    left_exact = {s.query: s.sample_id for s in left}
    overlap = [
        {"query": q[:120], "train_id": left_map[q], "other_id": s.sample_id}
        for s in right
        if (q := _normalize_query(s.query)) in left_map
    ]
    exact_count = sum(1 for s in right if s.query in left_exact)
    return {"count": len(overlap), "exact_count": exact_count, "examples": overlap[:limit]}


def resolve_data_root(config: Config, data_dir: str | Path | None = None) -> Path:
    """解析数据根目录：override > config.data.root（存在时）> 学生发放包回退路径。

    回退候选：相对包根（assignment2-tool-calling-sft）的 ../ziranyuyanchuli/2/...，
    以及相对当前工作目录的同名路径，兼容从项目目录或仓库根目录运行。
    """
    if data_dir:
        return Path(data_dir)
    candidate = config.data_root
    if candidate.exists():
        return candidate
    # src/tool_sft/data/audit.py -> parents[3] = 项目根 assignment2-tool-calling-sft
    project_root = Path(__file__).resolve().parents[3]
    fallbacks = (
        project_root / "../ziranyuyanchuli/2/作业二_学生发放包-1",
        Path.cwd() / "ziranyuyanchuli/2/作业二_学生发放包-1",
    )
    for fallback in fallbacks:
        if fallback.exists():
            return fallback.resolve()
    return candidate


def audit(config: Config, data_dir: str | Path | None = None, limit: int | None = None) -> dict[str, Any]:
    root = resolve_data_root(config, data_dir)
    train_dir = root / str(config.get("data.train_dir", "train"))

    def _load(path: Path, version: str) -> list[ToolSample]:
        samples = load_training(path, version=version)
        return samples[:limit] if limit else samples

    train = _load(train_dir / "initial_train.jsonl", "initial_train")
    validation = _load(train_dir / "validation.jsonl", "validation")
    extension = _load(train_dir / "extension_pool.jsonl", "extension_pool")
    dev = load_benchmark(root, "dev")
    test = load_benchmark(root, "test")

    max_calls = int(config.get("build.max_call_count", 10))
    result = {
        "data_dir": str(root),
        "limit": limit,
        "initial_train": dataset_stats(train, max_calls),
        "validation": dataset_stats(validation, max_calls),
        "extension_pool": dataset_stats(extension, max_calls),
        "dev": benchmark_stats(dev),
        "test": benchmark_stats(test),
        "overlap_extension_vs_train": query_overlap(train, extension),
    }
    return result


def format_report(stats: dict[str, Any]) -> str:
    lines = ["# 数据审计报告", ""]
    for split in ("initial_train", "validation", "extension_pool"):
        block = stats[split]
        lines += [
            f"## {split}",
            "",
            f"- 样本数：{block['total']}",
            f"- 空调用：{block['empty_calls']}",
            f"- 调用次数分布：{block['call_count_dist']}",
            f"- 最大调用次数：{block['max_call_count']}",
            f"- 候选工具数中位：{block['tool_count_median']}",
            f"- 带命名空间样本比例：{block['namespace_sample_ratio']}",
            f"- 参数类型分布：{block['param_types']}",
            (
                f"- 重复 query（精确）：{block['duplicate_query_groups_exact']} 组"
                f"（多出 {block['duplicate_query_extra_exact']} 条）"
            ),
            (
                f"- 重复 query（大小写/空白归一化）：{block['duplicate_query_groups']} 组"
                f"（多出 {block['duplicate_query_extra']} 条）"
            ),
            f"- 异常样本（调用 > {stats.get('max_call_count', 10)}）：{block['anomaly_ids']}",
            "",
        ]
    for split in ("dev", "test"):
        block = stats[split]
        lines += [
            f"## {split}",
            "",
            f"- 样本数：{block['total']}",
            f"- 类别分布：{block['categories']}",
            f"- 空答案：{block['empty_answers']}（{block['empty_answers'] / block['total']:.1%}）",
            f"- 带命名空间工具比例：{block['namespace_tool_ratio']}",
            f"- 单候选工具比例：{block['single_tool_ratio']}",
            "",
        ]
    overlap = stats["overlap_extension_vs_train"]
    lines += [
        "## 泄漏检查",
        "",
        f"- 扩展池与训练集重复 query（精确）：{overlap['exact_count']} 条",
        f"- 扩展池与训练集重复 query（归一化）：{overlap['count']} 条",
        "- 口径说明：以上按 query 文本统计；若课程口径按 source_id/行号统计，报告中需注明差异。",
        "",
    ]
    return "\n".join(lines)


def write_audit(stats: dict[str, Any], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "audit.md").write_text(format_report(stats), encoding="utf-8")
