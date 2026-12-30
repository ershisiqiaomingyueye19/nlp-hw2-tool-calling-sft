"""数据审计：缺陷清单 + 分层统计 + 脏样本清单。"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..config import Config
from ..eval.matcher import normalize_name
from ..schemas import BenchmarkItem, ToolSample
from .io import load_benchmark, load_training


def _normalize_query(query: str) -> str:
    return " ".join(query.lower().split())


def stratify(rows: list[ToolSample] | list[BenchmarkItem]) -> list[dict[str, Any]]:
    """每题仅计一次，类型按本题所有参数取并集。BFCL 仅展开最外层可接受值集合。"""
    counts: Counter = Counter()
    for row in rows:
        benchmark = isinstance(row, BenchmarkItem)
        calls = row.ground_truth if benchmark else row.target_calls
        types = set()
        for call in calls:
            for v in (call.get("arguments") or {}).values():
                choices = v if benchmark and isinstance(v, list) else [v]
                types.update(type(choice).__name__ for choice in choices)
        counts[(len(row.tools), len(calls), tuple(sorted(types)))] += 1
    return [
        {"tools": tools, "calls": calls, "types": list(types), "samples": n}
        for (tools, calls, types), n in sorted(counts.items())
    ]


def dev_rule_audit(items: list[BenchmarkItem]) -> dict[str, Any]:
    """用候选 schema 与参考调用检查名称映射覆盖度，按调用计数。"""
    stats = Counter(total_calls=0, ambiguous_suffix=0, unmatched=0, required_empty=0, optional_empty=0)
    for item in items:
        for call in item.ground_truth:
            stats["total_calls"] += 1
            name = call["name"]
            candidates = [t for t in item.tools if normalize_name(t["name"]) == normalize_name(name)]
            if len(candidates) > 1:
                stats["ambiguous_suffix"] += 1
                candidates = [t for t in candidates if t["name"].casefold() == name.casefold()]
            if len(candidates) != 1:
                stats["unmatched"] += 1
                continue
            required = candidates[0].get("parameters", {}).get("required", [])
            for key, accepted in call["arguments"].items():
                if isinstance(accepted, list) and "" in accepted:
                    stats["required_empty" if key in required else "optional_empty"] += 1
    return dict(stats)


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
    duplicate_ids = defaultdict(list)
    for s in samples:
        key = _normalize_query(s.query)
        if key in duplicates:
            duplicate_ids[key].append(s.sample_id)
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
        "duplicate_sample_ids": list(duplicate_ids.values()),
        "duplicate_query_extra": sum(c - 1 for c in duplicates.values()),
        "duplicate_query_groups_exact": len(exact_duplicates),
        "duplicate_query_extra_exact": sum(c - 1 for c in exact_duplicates.values()),
        "duplicate_query_examples": [q[:120] for q in list(duplicates)[:5]],
        "anomaly_ids": anomalies[:20],
        "strata": stratify(samples),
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
        "namespace_sample_ratio": round(namespace / len(items), 4) if items else 0.0,
        "namespace_tool_ratio": round(
            sum("." in t["name"] for item in items for t in item.tools)
            / max(1, sum(len(item.tools) for item in items)), 4
        ),
        "strata": stratify(items),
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
    return {
        "count": len(overlap), "exact_count": exact_count, "examples": overlap[:limit],
        "matched_other_ids": [row["other_id"] for row in overlap],
    }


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
        "dev_rule_audit": dev_rule_audit(dev),
        "test": benchmark_stats(test),
        "overlap_extension_vs_train": query_overlap(train, extension),
        "overlap_validation_vs_train": query_overlap(train, validation),
        "overlap_extension_vs_validation": query_overlap(validation, extension),
    }
    def bin_key(row):
        return (row["tools"], row["calls"], tuple(row["types"]))
    covered = {bin_key(row) for row in result["initial_train"]["strata"]}
    for name in ("dev", "test"):
        missing = [row for row in result[name]["strata"] if bin_key(row) not in covered]
        result[name]["uncovered_strata"] = missing
        result[name]["uncovered_samples"] = sum(row["samples"] for row in missing)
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
            f"- 至少含一个带前缀工具的题目比例：{block['namespace_sample_ratio']:.2%}",
            f"- 按全部候选工具计的带前缀比例：{block['namespace_tool_ratio']:.2%}",
            f"- 单候选工具比例：{block['single_tool_ratio']}",
            f"- 初始训练集未覆盖的分层共 {len(block['uncovered_strata'])} 组，涉及 {block['uncovered_samples']} 题",
            "",
        ]
    overlap = stats["overlap_extension_vs_train"]
    lines += [
        "## 泄漏检查",
        "",
        f"- 扩展池与训练集重复 query（精确）：{overlap['exact_count']} 条",
        f"- 扩展池与训练集重复 query（归一化）：{overlap['count']} 条",
        (f"- 验证集和初始集同请求 {stats['overlap_validation_vs_train']['count']} 条，"
        f"扩展池和验证集同请求 {stats['overlap_extension_vs_validation']['count']} 条"),
        "- 口径说明：以上按 query 文本统计；若课程口径按 source_id/行号统计，报告中需注明差异。",
        "",
    ]
    rules = stats["dev_rule_audit"]
    lines += [
        "## dev 判分规则检查", "",
        (f"共 {rules['total_calls']} 次参考调用，其中 {rules['ambiguous_suffix']} 次遇到同名后缀，"
        f"按全名优先匹配后还有 {rules['unmatched']} 次未匹配。"),
        f"允许空串的参数中，{rules['required_empty']} 个必填，{rules['optional_empty']} 个可省略。", "",
        "## 候选工具数、调用次数和参数类型", "",
        ("每题按参数类型去重后只计一次。评测答案先展开一层可接受值列表。"
        "完整分层见 audit.json 的 strata。test 仅做预定的总体描述，不用于选样和调参。"), "",
        "| 数据集 | 工具数 | 调用数 | 参数类型 | 题数 |", "|---|---:|---:|---|---:|",
    ]
    for name in ("initial_train", "validation", "extension_pool", "dev", "test"):
        for row in sorted(stats[name]["strata"], key=lambda x: -x["samples"])[:10]:
            lines.append(f"| {name} | {row['tools']} | {row['calls']} | {', '.join(row['types']) or '无'} | {row['samples']} |")
    return "\n".join(lines)


def write_audit(stats: dict[str, Any], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "audit.md").write_text(format_report(stats), encoding="utf-8")
