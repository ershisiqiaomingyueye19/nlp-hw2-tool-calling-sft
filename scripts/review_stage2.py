"""阶段二（乙）错例回查：从冻结的 stage2 dev 预测导出 10 条错例，并各指到训练集 sample_id。

只读课程数据包与已落盘的预测，不加载模型、不重训、不读 test。每类错误默认取 2 条，
共 10 条；每条错例在阶段二训练集里按“同构样本”检索，给出可能的训练样本 id，
并按下面的规则给出原因假设，最终归因由人判断：

- 标签冲突：训练集存在同一归一化 query，但目标调用与推理时读到的参考不同；
- 数据未覆盖：训练集里没有候选工具数、目标调用数都相同且工具名有交集的样本；
- 训练不足：存在同构训练样本且标签一致，但模型仍然错。

同构判据（写在报告里）：候选工具数相同、参考调用数相同，工具名对齐后按集合比较，
取交集比例最高者；参数键集合的一致度作为次级排序依据。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from tool_sft.config import load_config
from tool_sft.data.audit import resolve_data_root
from tool_sft.data.io import (
    load_benchmark,
    load_quick100_ids,
    read_jsonl,
    sample_parts,
    write_jsonl,
)
from tool_sft.eval.matcher import AliasTable
from tool_sft.eval.parser import parse_prediction
from tool_sft.eval.scorer import score_dataset
from tool_sft.inference.generate import build_prompt, load_predictions

DEFAULT_CASE_TYPES = ("format", "wrong_invocation", "tool", "count", "param")
MANUAL_VERDICTS = ("标签冲突", "数据未覆盖", "训练不足")


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_query(text: str) -> str:
    return " ".join(str(text).casefold().split())


def call_signature(calls: list[dict[str, Any]], canon) -> tuple[frozenset[str], frozenset[str]]:
    names = frozenset(canon(str(call.get("name", ""))) for call in calls)
    keys = frozenset(
        key for call in calls for key in (call.get("arguments") or {})
    )
    return names, keys


def build_train_index(train_path: Path, canon) -> list[dict[str, Any]]:
    """把训练集压成检索所需的索引：id、工具数、调用数、名称集合、参数键、query。"""
    index: list[dict[str, Any]] = []
    for position, row in enumerate(read_jsonl(train_path), 1):
        _system, tools, query, target = sample_parts(row)
        names, keys = call_signature(target, canon)
        index.append(
            {
                "sample_id": f"line_{position}",
                "tools": len(tools),
                "calls": len(target),
                "names": names,
                "keys": keys,
                "query": query,
                "query_key": normalize_query(query),
                "target": target,
            }
        )
    return index


def find_isomorphic_train_samples(
    error: dict[str, Any], index: list[dict[str, Any]], canon, top: int = 3
) -> list[dict[str, Any]]:
    """按同构判据在该错例的训练集里找最相似的样本。"""
    names, keys = call_signature(error["reference"], canon)
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for record in index:
        overlap = len(names & record["names"]) / len(names | record["names"]) if names | record["names"] else 0.0
        same_shape = record["tools"] == len(error["tools"]) and record["calls"] == len(error["reference"])
        # 只有“候选数与调用数相同”不足以算同构：工具名没有交集说明这一类工具训练时没见过
        if not overlap:
            continue
        key_overlap = len(keys & record["keys"]) / len(keys | record["keys"]) if keys | record["keys"] else 1.0
        score = (overlap + key_overlap) / 2 + (0.25 if same_shape else 0.0)
        scored.append((score, int(overlap * 100), record))
    scored.sort(key=lambda row: -row[0])
    return [
        {
            "sample_id": record["sample_id"],
            "similarity": round(score, 4),
            "name_overlap_percent": int(overlap),
            "same_shape": record["tools"] == len(error["tools"])
            and record["calls"] == len(error["reference"]),
            "train_tools": record["tools"],
            "train_calls": record["calls"],
            "train_query": record["query"][:160],
            "train_target": record["target"],
            "identical_query": record["query_key"] == normalize_query(error["query"]),
            "label_conflict": record["query_key"] == normalize_query(error["query"])
            and not calls_equal(record["target"], error["reference"], canon),
        }
        for score, overlap, record in scored[:top]
    ]


def calls_equal(left: list[dict[str, Any]], right: list[dict[str, Any]], canon) -> bool:
    """只比较名称与调用数，用于判断同一 query 的标签是否冲突。"""
    if len(left) != len(right):
        return False
    left_names = sorted(canon(str(call.get("name", ""))) for call in left)
    right_names = sorted(canon(str(call.get("name", ""))) for call in right)
    return left_names == right_names


def hypothesize(matches: list[dict[str, Any]]) -> str:
    """按检索结果给出原因假设；同构样本为空即判数据未覆盖。"""
    if not matches:
        return "数据未覆盖"
    if any(match["label_conflict"] for match in matches):
        return "标签冲突"
    return "训练不足"


def schema_profile(train_path: Path, items: list[Any]) -> dict[str, Any]:
    """训练集与诊断集的工具定义写法对比。

    阶段二实测：训练集 2,000 条的工具 parameters 是平铺参数字典
    （`{"ticker": {"type": "str", ...}}`），诊断集是 JSON Schema 包装
    （`{"type": "dict", "properties": {...}, "required": [...]}`）。这个错配会直接
    影响模型填参数的方式，必须单独量化，供阶段三提假设。
    """
    train_tools: list[dict[str, Any]] = []
    for row in read_jsonl(train_path):
        _system, tools, _query, _target = sample_parts(row)
        train_tools.extend(tools)

    def profile(tools: list[dict[str, Any]]) -> dict[str, Any]:
        schema_style = 0
        flat_style = 0
        param_types: Counter[str] = Counter()
        with_properties = 0
        for tool in tools:
            params = tool.get("parameters") or {}
            if isinstance(params, dict) and "properties" in params:
                with_properties += 1
            if isinstance(params, dict) and params.get("type") in ("dict", "object") and "properties" in params:
                schema_style += 1
            else:
                flat_style += 1
            for spec in (params.get("properties") or params).values():
                if isinstance(spec, dict) and isinstance(spec.get("type"), str):
                    param_types[spec["type"]] += 1
        return {
            "tools": len(tools),
            "json_schema_style": schema_style,
            "flat_param_map_style": flat_style,
            "has_properties_key": with_properties,
            "param_type_names": dict(param_types.most_common(8)),
        }

    dev_tools = [tool for item in items for tool in item.tools]
    train_names = {str(t.get("name", "")).split(".")[-1].casefold() for t in train_tools}
    dev_names = {str(t.get("name", "")).split(".")[-1].casefold() for t in dev_tools}
    return {
        "train": profile(train_tools),
        "dev": profile(dev_tools),
        "tool_name_overlap": {
            "train_short_names": len(train_names),
            "dev_short_names": len(dev_names),
            "shared": len(train_names & dev_names),
        },
    }


def select_cases(
    errors: list[dict[str, Any]], requested: list[str] | None, per_type: int = 2
) -> list[dict[str, Any]]:
    if requested:
        index = {row["sample_id"]: row for row in errors}
        missing = [key for key in requested if key not in index]
        if missing:
            raise ValueError(f"所选 id 不在本次 dev 错例中：{missing}")
        return [index[key] for key in requested]
    picked: list[dict[str, Any]] = []
    for error_type in DEFAULT_CASE_TYPES:
        picked.extend([row for row in errors if row["error_type"] == error_type][:per_type])
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description="阶段二错例回查（只读 dev 与训练集）")
    parser.add_argument("--data-dir", default="", help="课程数据包根目录")
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--dataset", default="data/versions/stage2/train.jsonl", help="阶段二训练集")
    parser.add_argument("--pred", default="outputs/pred_stage2_dev.jsonl")
    parser.add_argument("--metrics", default="outputs/metrics_stage2_dev.json")
    parser.add_argument("--cases", nargs="*", help="指定错例 id；缺省时按五类各取 2 条")
    parser.add_argument("--per-type", type=int, default=2)
    parser.add_argument("--top", type=int, default=3, help="每条错例返回的同构训练样本数")
    parser.add_argument("--verdicts", default="", help="人工判定 JSON：{sample_id: 标签冲突|数据未覆盖|训练不足}")
    args = parser.parse_args()

    config = load_config("configs/stage2_lora.yaml")
    scoring = load_config("configs/eval.yaml")
    root = resolve_data_root(config, args.data_dir or None)
    out = args.outputs
    report = out / "handoff_stage2"
    report.mkdir(parents=True, exist_ok=True)

    items = load_benchmark(root, "dev")
    excluded = load_quick100_ids(root)
    formal = [item for item in items if item.sample_id not in excluded]
    predictions = load_predictions(args.pred)
    by_id = {pred.sample_id: pred for pred in predictions}
    if len(predictions) != len(items):
        raise ValueError(f"预测条数 {len(predictions)} 与 dev 题数 {len(items)} 不一致")
    if set(by_id) != {item.sample_id for item in items}:
        raise ValueError("预测 id 不完整或重复")

    meta = json.loads(Path(args.pred).with_suffix(".meta.json").read_text(encoding="utf-8"))
    if meta["mock"] or meta["constrained"] or meta["prompt_mode"] != config.get("inference.prompt_mode"):
        raise ValueError("该预测不是阶段二主对照")
    if meta["config_fingerprint"] != config.fingerprint():
        raise ValueError("当前配置与生成预测时不一致")
    if not meta.get("adapter"):
        raise ValueError("阶段二预测没有记录 adapter，无法确认用的是微调权重")
    for item in items:
        pred = by_id[item.sample_id]
        if pred.prompt != build_prompt(item, meta["prompt_mode"]):
            raise ValueError(f"提示不一致 {item.sample_id}")
        parsed = parse_prediction(pred.raw_output)
        if (parsed.status, parsed.calls, parsed.error) != (pred.parse_status, pred.calls, pred.error):
            raise ValueError(f"原文与预测不一致 {item.sample_id}")

    aliases = AliasTable(scoring.get("eval.aliases"))
    tolerance = float(scoring.get("eval.numeric_tolerance", 0.0))
    scores = score_dataset(formal, predictions, aliases, tolerance)
    official = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    if scores["results"] != official["results"]:
        raise ValueError("与 metrics_stage2_dev.json 的逐题判定不一致，先确认两者同源")

    train_index = build_train_index(Path(args.dataset), AliasTable().canonical)
    records: list[dict[str, Any]] = []
    for item, score in zip(formal, scores["results"], strict=True):
        if score["correct"]:
            continue
        pred = by_id[item.sample_id]
        records.append(
            {
                **score,
                "query": item.query,
                "tools": item.tools,
                "reference": item.ground_truth,
                "raw_output": pred.raw_output,
                "finish_reason": pred.finish_reason,
            }
        )

    canon = AliasTable().canonical
    selected = select_cases(records, args.cases, args.per_type)
    verdicts: dict[str, str] = {}
    if args.verdicts:
        verdicts = json.loads(Path(args.verdicts).read_text(encoding="utf-8"))
        unknown = [key for key in verdicts if key not in {row["sample_id"] for row in selected}]
        bad = [key for key, value in verdicts.items() if value not in MANUAL_VERDICTS]
        if unknown or bad:
            raise ValueError(f"人工判定文件有问题：未知 id {unknown}，非法标签 {bad}")
    for row in selected:
        row["isomorphic_train_samples"] = find_isomorphic_train_samples(row, train_index, canon, args.top)
        row["hypothesis"] = hypothesize(row["isomorphic_train_samples"])
        row["manual_verdict"] = verdicts.get(row["sample_id"], "")
    write_jsonl(report / "cases.jsonl", selected)

    lines = [
        "# 阶段二诊断集错例与训练集回查",
        "",
        (
            f"候选错例来自剔除 quick100 后的 {len(formal)} 题；下表给出每条错例的同构训练样本与原因假设，"
            "最终归因以人工复核为准。"
        ),
        "",
        "| 错例 | 题型 | 错误类别 | 假设 | 同构训练样本 |",
        "|---|---|---|---|---|",
    ]
    for row in selected:
        matches = row["isomorphic_train_samples"]
        train_ids = "、".join(m["sample_id"] for m in matches) or "无"
        lines.append(
            f"| `{row['sample_id']}` | {row['category']} | {row['error_type']} | {row['hypothesis']} | {train_ids} |"
        )
    lines.append("")
    for row in selected:
        lines += [
            f"## {row['sample_id']} · {row['error_type']}",
            "",
            "提问：" + row["query"].replace("\n", " ")[:300],
            "",
            f"判分依据 `{row['detail']}`，停止原因 `{row['finish_reason']}`，假设：**{row['hypothesis']}**"
            + (f"，人工判定：**{row['manual_verdict']}**。" if row["manual_verdict"] else "。"),
            "",
            "参考调用",
            "",
            "~~~json",
            json.dumps(row["reference"], ensure_ascii=False, indent=2),
            "~~~",
            "",
            "模型原文",
            "",
            "~~~text",
            row["raw_output"],
            "~~~",
            "",
            "同构训练样本",
            "",
        ]
        if not row["isomorphic_train_samples"]:
            lines += ["训练集里没有候选工具数与调用数都相同、且工具名有交集的样本。", ""]
        for match in row["isomorphic_train_samples"]:
            lines += [
                (
                    f"- `{match['sample_id']}` 相似度 {match['similarity']}，工具名重合 {match['name_overlap_percent']}%，"
                    f"候选 {match['train_tools']} / 调用 {match['train_calls']}，"
                    f"同 query：{'是' if match['identical_query'] else '否'}，"
                    f"标签冲突：{'是' if match['label_conflict'] else '否'}"
                ),
                f"  - 训练提问：{match['train_query']}",
                f"  - 训练目标：`{json.dumps(match['train_target'], ensure_ascii=False)}`",
            ]
        lines.append("")
    (report / "cases.md").write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "dev_total": len(items),
        "formal_total": len(formal),
        "quick100_excluded": len(excluded),
        "overall": scores["overall"],
        "errors": scores["error_types"],
        "error_details": dict(Counter(row["detail"] for row in records)),
        "stops": dict(Counter(pred.finish_reason for pred in predictions if pred.sample_id in {q.sample_id for q in formal})),
        "case_ids": [row["sample_id"] for row in selected],
        "case_types": dict(Counter(row["error_type"] for row in selected)),
        "hypotheses": dict(Counter(row["hypothesis"] for row in selected)),
        "manual_verdict_options": list(MANUAL_VERDICTS),
        "manual_verdicts": {row["sample_id"]: row["manual_verdict"] for row in selected if row["manual_verdict"]},
        "verdicts_reviewed": all(row["manual_verdict"] for row in selected),
        "schema_profile": schema_profile(Path(args.dataset), items),
        "dataset": str(args.dataset),
        "pred": str(args.pred),
        "adapter": meta.get("adapter"),
        "prompt_mode": meta["prompt_mode"],
        "config_fingerprint": meta["config_fingerprint"],
    }
    write_json(report / "verification.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
