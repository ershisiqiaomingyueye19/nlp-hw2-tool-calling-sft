"""从冻结预测复核 dev 得分，导出阶段一交接材料。只读 dev，不加载模型。"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from tool_sft.config import load_config
from tool_sft.data.audit import resolve_data_root
from tool_sft.data.io import load_benchmark, load_quick100_ids, write_jsonl
from tool_sft.eval.matcher import AliasTable
from tool_sft.eval.parser import parse_prediction
from tool_sft.eval.scorer import score_dataset
from tool_sft.inference.generate import build_prompt, load_predictions
from tool_sft.schemas import CATEGORIES, ERROR_TYPES


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def review_rows(records):
    """本次分层抽查使每种题型和每类错误各出现四次，样本不用于估计总体准确率。"""
    rng = random.Random(42)
    quotas = {
        "simple": ["format", "format", "param", "param"],
        "multiple": ["tool", "tool", "tool", "format"],
        "parallel": ["count", "count", "format", "param"],
        "parallel_multiple": ["tool", "count", "count", "param"],
        "irrelevance": ["wrong_invocation"] * 4,
    }
    sample = []
    for category in CATEGORIES:
        choices = [r for r in records if r["category"] == category]
        rng.shuffle(choices)
        for goal in quotas[category]:
            if not choices:
                break
            row = next((r for r in choices if r["error_type"] == goal), choices[0])
            choices.remove(row)
            sample.append(row)
    rng.shuffle(sample)
    return sample


def diagnostics(formal, by_id, scores, aliases):
    multi = Counter()
    counts = Counter()
    for item, result in zip(formal, scores["results"], strict=True):
        if result["error_type"] == "count":
            counts["under" if result["pred_count"] < result["gt_count"] else "over"] += 1
        if item.category != "multiple" or result["error_type"] != "tool":
            continue
        canon = aliases.for_tools(item.tools).canonical
        wanted = {canon(c["name"]) for c in item.ground_truth}
        names = {canon(c["name"]) for c in by_id[item.sample_id].calls}
        available = {canon(t["name"]) for t in item.tools}
        multi["tool_errors"] += 1
        multi["more_than_one_call"] += result["pred_count"] > 1
        multi["all_candidates"] += names == available
        multi["correct_name_plus_distractor"] += wanted <= names and bool((names & available) - wanted)
    return {"multiple": dict(multi), "count_errors": dict(counts)}


def quick_comparison(root, folder):
    modes = ["chat", "fewshot", "guided", "constrained", "sampled"]
    if not all((folder / f"{name}.jsonl").exists() for name in modes):
        return
    items = {q.sample_id: q for q in load_benchmark(root, "quick100")}
    runs = {}
    for name in modes:
        rows = load_predictions(folder / f"{name}.jsonl")
        runs[name] = {p.sample_id: p for p in rows}
        if runs[name].keys() != items.keys() or len(rows) != len(items):
            raise ValueError(f"{name} 样本不一致")
    for left, right in (("chat", "constrained"), ("guided", "sampled")):
        if any(runs[left][i].prompt != runs[right][i].prompt for i in items):
            raise ValueError("解码对照输入不一致")
    examples = []
    for key in ("simple_42", "multiple_97", "parallel_19", "parallel_multiple_84", "irrelevance_84"):
        row = items[key]
        examples.append({
            "sample_id": key, "query": row.query, "reference": row.ground_truth,
            "raw_outputs": {mode: runs[mode][key].raw_output for mode in modes},
        })
    write_jsonl(folder / "comparison_examples.jsonl", examples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir")
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--cases", nargs="*", help="选定的错例 id，缺省时每类取两题")
    args = parser.parse_args()
    out = args.outputs
    report = out / "handoff"
    report.mkdir(exist_ok=True)
    cfg = load_config("configs/stage1_base.yaml")
    root = resolve_data_root(cfg, args.data_dir)
    items = load_benchmark(root, "dev")
    excluded = load_quick100_ids(root)
    predictions = load_predictions(out / "pred_stage1_dev.jsonl")
    by_id = {pred.sample_id: pred for pred in predictions}
    if len(items) != 500 or len(excluded) != 100 or len(predictions) != 500:
        raise ValueError("请确认使用完整课程 dev 和 quick100")
    if set(by_id) != {x.sample_id for x in items} or not excluded <= by_id.keys():
        raise ValueError("预测 id 不完整或重复")
    meta = json.loads((out / "pred_stage1_dev.meta.json").read_text(encoding="utf-8"))
    if meta["mock"] or meta["constrained"] or meta["prompt_mode"] != cfg.get("inference.prompt_mode"):
        raise ValueError("该预测不是主对照")
    if meta["config_fingerprint"] != cfg.fingerprint():
        raise ValueError("当前配置与生成预测时不一致")
    for item in items:
        pred = by_id[item.sample_id]
        if pred.prompt != build_prompt(item, meta["prompt_mode"]):
            raise ValueError(f"提示不一致 {item.sample_id}")
        parsed = parse_prediction(pred.raw_output)
        if (parsed.status, parsed.calls, parsed.error) != (pred.parse_status, pred.calls, pred.error):
            raise ValueError(f"原文与预测不一致 {item.sample_id}")

    scoring = load_config("configs/eval.yaml")
    aliases = AliasTable(scoring.get("eval.aliases"))
    tol = scoring.get("eval.numeric_tolerance")
    all_scores = score_dataset(items, predictions, aliases, tol)
    write_json(report / "dev500_diagnostic.json", all_scores)
    formal = [i for i in items if i.sample_id not in excluded]
    scores = score_dataset(formal, predictions, aliases, tol)
    official = json.loads((out / "metrics_stage1_dev.json").read_text(encoding="utf-8"))
    if scores["results"] != official["results"] or official["overall"]["missing_predictions"]:
        raise ValueError("逐题复核失败")
    records = []
    for q, score in zip(formal, scores["results"], strict=True):
        pred = by_id[q.sample_id]
        records.append({
            **score, "query": q.query, "tools": q.tools, "reference": q.ground_truth,
            "raw_output": pred.raw_output, "finish_reason": pred.finish_reason,
        })

    correct_keys = ("correct", "error_type", "detail", "gt_count", "pred_count")
    sample = review_rows(records)
    write_jsonl(report / "review20.jsonl", [
        {k: v for k, v in r.items() if k not in correct_keys} for r in sample
    ])
    write_jsonl(report / "review20_key.jsonl", [
        {k: r[k] for k in ("sample_id", *correct_keys)} for r in sample
    ])
    errors = [r for r in records if not r["correct"]]
    if args.cases:
        index = {r["sample_id"]: r for r in errors}
        selected = [index[k] for k in args.cases]
    else:
        selected = [row for key in ERROR_TYPES[1:] for row in [r for r in errors if r["error_type"] == key][:2]]
    write_jsonl(report / "cases.jsonl", selected)
    md = ["# 阶段一诊断集错例", "", "以下原文保留换行，均取自剔除 quick100 后的 400 题。完整工具定义见 cases.jsonl。", ""]
    for row in selected:
        md.extend([
            f"## {row['sample_id']} · {row['error_type']}", "",
            row["query"], "", f"判分依据为 `{row['detail']}`，停止原因是 `{row['finish_reason']}`。", "",
            "参考调用的参数外层列表表示可接受值。", "",
            "~~~json", json.dumps(row["reference"], ensure_ascii=False, indent=2), "~~~", "",
            "模型原文", "", "~~~text", row["raw_output"], "~~~", "",
        ])
    (report / "cases.md").write_text("\n".join(md), encoding="utf-8")
    summary = {
        **diagnostics(formal, by_id, scores, aliases),
        "checked_raw_outputs": len(predictions), "quick100_excluded": len(excluded),
        "formal": scores["overall"], "errors": scores["error_types"],
        "details": dict(Counter(r["detail"] for r in errors)),
        "stops": dict(Counter(r["finish_reason"] for r in records)),
        "review_categories": dict(Counter(r["category"] for r in sample)),
        "review_results": dict(Counter(r["error_type"] for r in sample)),
        "case_ids": [r["sample_id"] for r in selected],
    }
    quick = out / "quick100" / "guided.jsonl"
    if quick.is_file():
        debug = load_predictions(quick)
        if {pred.sample_id for pred in debug} != excluded:
            raise ValueError("quick100 独立运行的 ID 集合不符")
        summary["debug_vs_full"] = {
            "changed_raw": sum(p.raw_output != by_id[p.sample_id].raw_output for p in debug),
            "changed_parse_status": sum(p.parse_status != by_id[p.sample_id].parse_status for p in debug),
            "correct_in_full": sum(r["correct"] for r in all_scores["results"] if r["sample_id"] in excluded),
        }
    write_json(report / "verification.json", summary)
    quick_comparison(root, out / "quick100")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
