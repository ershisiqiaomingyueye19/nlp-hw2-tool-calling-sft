"""阶段二 dev 的量化诊断：只读已落盘的预测与判分，不加载模型。

输出 `outputs/analysis_stage2_dev.json`，给报告用的四个数字：

1. 可解析输出里的整题正确率（format 失败会把上限压掉多少）；
2. `arguments` 被写成 JSON Schema 包装的题数与全部判错的比例；
3. 只去掉一层 `properties` 包装、其余判分规则不变时的重判结果；
4. 把包装问题整体视为修好（坏输出里抠出调用）后的上限估算——注意这一步会
   把原本被 format 掩盖的 count / wrong_invocation 错误暴露出来，所以是
   “上限估算”，不是可交付的实验结果。

第 4 步是估算，报告的结论只用第 1–3 步；第 4 步用来回答“这个模型在这份数据
上大概能到多少”。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tool_sft.config import load_config
from tool_sft.data.audit import resolve_data_root
from tool_sft.data.io import load_benchmark, load_quick100_ids
from tool_sft.eval.matcher import AliasTable
from tool_sft.eval.scorer import score_dataset
from tool_sft.inference.generate import load_predictions
from tool_sft.schemas import Prediction

WRAPPER_MARKERS = ('"type":"dict"', '"type": "dict"')


def has_wrapper(raw: str) -> bool:
    return any(marker in raw for marker in WRAPPER_MARKERS)


def unwrap_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """去掉一层 `{"type": "dict", "properties": {...}}` 包装；其余字段不动。"""
    out = []
    for call in calls:
        args = call.get("arguments")
        if isinstance(args, dict) and isinstance(args.get("properties"), dict):
            call = {**call, "arguments": args["properties"]}
        out.append(call)
    return out


def salvage_calls(raw: str) -> list[dict[str, Any]] | None:
    """从被包装搞成非法 JSON 的输出里抠出第一个调用（仅用于上限估算）。"""
    marker = raw.find('"properties"')
    if marker < 0:
        return None
    brace = raw.find("{", marker)
    if brace < 0:
        return None
    depth, index, in_string, escaped = 0, brace, False, False
    while index < len(raw):
        char = raw[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                break
        index += 1
    try:
        arguments = json.loads(raw[brace : index + 1])
    except json.JSONDecodeError:
        return None
    name_index = raw.find('"name"')
    if name_index < 0 or name_index > marker:
        return None
    start = raw.find('"', name_index + 6)
    end = raw.find('"', start + 1)
    if start < 0 or end < 0:
        return None
    return [{"name": raw[start + 1 : end], "arguments": arguments}]


def rescore(items, predictions, aliases, tolerance, mutate) -> dict[str, Any]:
    patched = [Prediction(**{**p.to_dict(), **mutate(p)}) for p in predictions]
    return score_dataset(items, patched, aliases, tolerance)


def main() -> None:
    parser = argparse.ArgumentParser(description="阶段二 dev 量化诊断（不加载模型）")
    parser.add_argument("--data-dir", default="")
    parser.add_argument("--pred", default="outputs/pred_stage2_dev.jsonl")
    parser.add_argument("--metrics", default="outputs/metrics_stage2_dev.json")
    parser.add_argument("--out", default="outputs/analysis_stage2_dev.json")
    args = parser.parse_args()

    config = load_config("configs/stage2_lora.yaml")
    scoring = load_config("configs/eval.yaml")
    root = resolve_data_root(config, args.data_dir or None)
    items = load_benchmark(root, "dev")
    quick = load_quick100_ids(root)
    formal = [item for item in items if item.sample_id not in quick]
    predictions = load_predictions(args.pred)
    by_id = {pred.sample_id: pred for pred in predictions}
    aliases = AliasTable(scoring.get("eval.aliases"))
    tolerance = float(scoring.get("eval.numeric_tolerance", 0.0))

    baseline = score_dataset(formal, predictions, aliases, tolerance)
    official = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    if baseline["results"] != official["results"]:
        raise ValueError("与 metrics_stage2_dev.json 的逐题判定不一致，先确认两者同源")

    results = {row["sample_id"]: row for row in baseline["results"]}
    wrapped = [sid for sid in results if has_wrapper(by_id[sid].raw_output)]
    wrapped_wrong = [sid for sid in wrapped if not results[sid]["correct"]]
    format_failed = [sid for sid in results if results[sid]["error_type"] == "format"]
    parseable = [sid for sid in results if results[sid]["error_type"] != "format"]

    # 2：只去掉一层包装（可解析的那些里）
    unwrapped = rescore(
        formal, predictions, aliases, tolerance,
        lambda p: {"calls": unwrap_calls(p.calls)},
    )
    # 3：上限估算——坏输出里抠调用 + 去包装，其余规则不变
    def salvage(pred):
        if pred.parse_status == "ok":
            return {"calls": unwrap_calls(pred.calls)}
        calls = salvage_calls(pred.raw_output)
        return {"calls": calls or [], "parse_status": "ok" if calls else pred.parse_status}

    ceiling = rescore(formal, predictions, aliases, tolerance, salvage)
    salvaged = sum(
        1 for pred in predictions
        if pred.parse_status != "ok" and salvage_calls(pred.raw_output) is not None
        and pred.sample_id in set(results)
    )

    def block(scores: dict[str, Any]) -> dict[str, Any]:
        return {
            "correct": scores["overall"]["correct"],
            "total": scores["overall"]["total"],
            "accuracy": scores["overall"]["accuracy"],
            "error_types": {k: v for k, v in scores["error_types"].items() if v},
        }

    payload = {
        "formal_total": len(formal),
        "baseline": block(baseline),
        "parseable": {
            "count": len(parseable),
            "accuracy_within_parseable": round(baseline["overall"]["correct"] / len(parseable), 4),
        },
        "wrapper": {
            "questions": len(wrapped),
            "share_of_formal": round(len(wrapped) / len(formal), 4),
            "all_wrong": len(wrapped_wrong) == len(wrapped),
            "wrong_questions": len(wrapped_wrong),
            "share_of_format_failures": round(
                sum(1 for sid in format_failed if sid in set(wrapped)) / max(len(format_failed), 1), 4
            ),
            "error_types_when_wrapped": {
                key: sum(1 for sid in wrapped if results[sid]["error_type"] == key)
                for key in ("format", "param", "wrong_invocation", "tool", "count", "correct")
            },
        },
        "unwrapped_rescore": block(unwrapped),
        "ceiling_estimate": {
            **block(ceiling),
            "salvaged_from_format_failures": salvaged,
            "note": "估算：把坏输出里的调用抠出来并按去包装重判，会把原本被 format 掩盖的 count / wrong_invocation 暴露出来",
        },
        "invocation_detail": {
            "over_call": sum(1 for row in baseline["results"] if row["detail"] == "over_call"),
            "under_call": sum(1 for row in baseline["results"] if row["detail"] == "under_call"),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
