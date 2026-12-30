"""五类错误判分：格式 > 误调用/过拒 > 工具 > 次数 > 参数。"""

from __future__ import annotations

from collections import Counter
from typing import Any

from ..schemas import ERROR_TYPES, BenchmarkItem, Prediction, ScoreResult
from .matcher import AliasTable, match_report


def score_one(
    item: BenchmarkItem,
    prediction: Prediction | None,
    aliases: AliasTable | None = None,
    numeric_tolerance: float = 0.0,
) -> ScoreResult:
    if prediction is None or prediction.parse_status != "ok":
        return ScoreResult(
            sample_id=item.sample_id,
            category=item.category,
            correct=False,
            error_type="format",
            detail=(prediction.error if prediction else "missing_prediction"),
            gt_count=len(item.ground_truth),
        )

    pred_calls = prediction.calls
    gt_calls = item.ground_truth

    if not gt_calls:
        if not pred_calls:
            return ScoreResult(item.sample_id, item.category, True, "correct", "irrelevance_empty", 0, 0)
        return ScoreResult(
            item.sample_id, item.category, False, "wrong_invocation", "over_call", 0, len(pred_calls)
        )

    if not pred_calls:
        return ScoreResult(
            item.sample_id, item.category, False, "wrong_invocation", "under_call", len(gt_calls), 0
        )

    aliases = (aliases or AliasTable()).for_tools(item.tools)
    pred_names = Counter(aliases.canonical(str(c.get("name", ""))) for c in pred_calls)
    gt_names = Counter(aliases.canonical(str(c.get("name", ""))) for c in gt_calls)

    # 工具错优先于次数错：预测了参考答案里不存在的工具
    if set(pred_names) - set(gt_names):
        return ScoreResult(item.sample_id, item.category, False, "tool", "unknown_tool", len(gt_calls), len(pred_calls))

    if len(pred_calls) != len(gt_calls):
        return ScoreResult(item.sample_id, item.category, False, "count", "call_count_mismatch", len(gt_calls), len(pred_calls))

    if set(gt_names) - set(pred_names):
        return ScoreResult(item.sample_id, item.category, False, "tool", "wrong_tool", len(gt_calls), len(pred_calls))

    report = match_report(pred_calls, gt_calls, aliases, numeric_tolerance)
    if report.full_matched == len(gt_calls) and report.name_matched == len(gt_calls):
        return ScoreResult(item.sample_id, item.category, True, "correct", "matched", len(gt_calls), len(pred_calls))
    if report.name_matched < len(gt_calls):
        return ScoreResult(item.sample_id, item.category, False, "tool", "name_mismatch", len(gt_calls), len(pred_calls))
    return ScoreResult(item.sample_id, item.category, False, "param", "argument_mismatch", len(gt_calls), len(pred_calls))


def score_dataset(
    items: list[BenchmarkItem],
    predictions: list[Prediction],
    aliases: AliasTable | None = None,
    numeric_tolerance: float = 0.0,
) -> dict[str, Any]:
    pred_map = {p.sample_id: p for p in predictions}
    if len(pred_map) != len(predictions):
        raise ValueError("预测文件包含重复 sample_id")
    results = [score_one(item, pred_map.get(item.sample_id), aliases, numeric_tolerance) for item in items]

    per_category: dict[str, dict[str, Any]] = {}
    for category in sorted({r.category for r in results}):
        subset = [r for r in results if r.category == category]
        correct = sum(1 for r in subset if r.correct)
        per_category[category] = {
            "total": len(subset),
            "correct": correct,
            "accuracy": round(correct / len(subset), 4) if subset else 0.0,
            "error_types": dict(Counter(r.error_type for r in subset)),
        }

    errors = Counter(r.error_type for r in results)
    correct_total = sum(1 for r in results if r.correct)
    strata: dict[tuple[int, int], Counter] = {}
    for item, result in zip(items, results, strict=True):
        strata.setdefault((len(item.tools), result.gt_count), Counter())[result.error_type] += 1
    return {
        "overall": {
            "total": len(results),
            "correct": correct_total,
            "accuracy": round(correct_total / len(results), 4) if results else 0.0,
            "format_failure_rate": round(errors["format"] / len(results), 4) if results else 0.0,
        },
        "per_category": per_category,
        "error_types": {name: errors[name] for name in ERROR_TYPES},
        "invocation": {key: sum(r.detail == key for r in results) for key in ("over_call", "under_call")},
        "strata": [
            {"tools": k[0], "calls": k[1], "total": sum(counts.values()),
             **{name: counts[name] for name in ERROR_TYPES}}
            for k, counts in sorted(strata.items())
        ],
        "results": [r.to_dict() for r in results],
    }

