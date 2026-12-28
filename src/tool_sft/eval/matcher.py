"""调用匹配：名称对齐、参数等价、多调用二分图最大匹配。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..utils.text import strip_namespace


def normalize_name(name: str) -> str:
    return strip_namespace(str(name or "")).casefold()


class AliasTable:
    """维护“别名 → 规范名”。用于评测时把命名空间/缩写对齐。"""

    def __init__(self, aliases: dict[str, str] | None = None) -> None:
        self.aliases = {normalize_name(k): normalize_name(v) for k, v in (aliases or {}).items()}

    def canonical(self, name: str) -> str:
        base = normalize_name(name)
        return self.aliases.get(base, base)


def _values_equal(pred: Any, candidate: Any, numeric_tolerance: float = 0.0) -> bool:
    if isinstance(pred, bool) or isinstance(candidate, bool):
        return pred is candidate
    if isinstance(pred, (int, float)) and isinstance(candidate, (int, float)):
        return abs(float(pred) - float(candidate)) <= numeric_tolerance
    if type(pred) is not type(candidate):
        return False
    return pred == candidate


def argument_matches(pred_value: Any, accepted: Any, numeric_tolerance: float = 0.0) -> bool:
    """accepted 是可接受值列表，不是“必须传列表”。"""
    if not isinstance(accepted, list):
        accepted = [accepted]
    return any(_values_equal(pred_value, candidate, numeric_tolerance) for candidate in accepted)


def call_matches(
    pred_call: dict[str, Any],
    gt_call: dict[str, Any],
    aliases: AliasTable | None = None,
    numeric_tolerance: float = 0.0,
) -> bool:
    aliases = aliases or AliasTable()
    if aliases.canonical(str(pred_call.get("name", ""))) != aliases.canonical(str(gt_call.get("name", ""))):
        return False
    pred_args = pred_call.get("arguments") or {}
    gt_args = gt_call.get("arguments") or {}
    for key, accepted in gt_args.items():
        if key not in pred_args:
            if isinstance(accepted, list) and "" in accepted:
                continue  # 非必填且允许空串时可省略
            return False
        if not argument_matches(pred_args[key], accepted, numeric_tolerance):
            return False
    # 多传参数视为不等价
    return not set(pred_args) - set(gt_args)


def maximum_matching(
    pred_calls: list[dict[str, Any]],
    gt_calls: list[dict[str, Any]],
    edge: Callable[[dict[str, Any], dict[str, Any]], bool],
) -> int:
    """Kuhn 算法求二分图最大匹配；顺序无关。"""
    match_gt = [-1] * len(gt_calls)

    def augment(pred_index: int, seen: set[int]) -> bool:
        for gt_index in range(len(gt_calls)):
            if gt_index in seen or not edge(pred_calls[pred_index], gt_calls[gt_index]):
                continue
            seen.add(gt_index)
            if match_gt[gt_index] == -1 or augment(match_gt[gt_index], seen):
                match_gt[gt_index] = pred_index
                return True
        return False

    return sum(1 for index in range(len(pred_calls)) if augment(index, set()))


@dataclass
class MatchReport:
    name_matched: int
    full_matched: int


def match_report(
    pred_calls: list[dict[str, Any]],
    gt_calls: list[dict[str, Any]],
    aliases: AliasTable | None = None,
    numeric_tolerance: float = 0.0,
) -> MatchReport:
    aliases = aliases or AliasTable()

    def name_edge(pred: dict[str, Any], gt: dict[str, Any]) -> bool:
        return aliases.canonical(str(pred.get("name", ""))) == aliases.canonical(str(gt.get("name", "")))

    def full_edge(pred: dict[str, Any], gt: dict[str, Any]) -> bool:
        return call_matches(pred, gt, aliases, numeric_tolerance)

    return MatchReport(
        name_matched=maximum_matching(pred_calls, gt_calls, name_edge),
        full_matched=maximum_matching(pred_calls, gt_calls, full_edge),
    )

