"""对比两份预测文件，用于核对“同一配置在不同后端（CPU / GPU）上是否一致”。

只读两份 `pred_*.jsonl`（可选再读各自的 `metrics_*.json`），不加载模型。

对比项：
1. id 集合是否一致（缺题、重复）；
2. `raw_output` 逐题是否完全相同（贪心解码在不同后端上的数值差异会体现在这里）；
3. `parse_status` / `calls` / `finish_reason` 是否一致；
4. 两边的 sidecar（`.meta.json`）里 prompt_hash、template_hash、config_fingerprint、adapter 是否相同——口径不一致时比对没有意义，直接报错；
5. 若给了两份 metrics，逐题 correct 与 error_type 的一致率。

输出 `outputs/compare_<tag>.json`，并把差异样例存成 jsonl 方便回查。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tool_sft.inference.generate import load_predictions

META_FIELDS = ("prompt_mode", "prompt_hash", "template_hash", "config_fingerprint", "adapter", "split", "count")


def _meta(path: Path) -> dict[str, Any]:
    meta_path = path.with_suffix(".meta.json")
    if not meta_path.is_file():
        raise FileNotFoundError(f"缺少 sidecar：{meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _compare(left_path: Path, right_path: Path, max_examples: int) -> dict[str, Any]:
    left_meta, right_meta = _meta(left_path), _meta(right_path)
    mismatched_meta = {
        field: (left_meta.get(field), right_meta.get(field))
        for field in META_FIELDS
        if left_meta.get(field) != right_meta.get(field)
    }
    left = {p.sample_id: p for p in load_predictions(left_path)}
    right = {p.sample_id: p for p in load_predictions(right_path)}
    if len(left) != len(load_predictions(left_path)) or len(right) != len(load_predictions(right_path)):
        raise ValueError("预测文件里有重复 sample_id")
    shared = sorted(set(left) & set(right))
    only_left, only_right = sorted(set(left) - set(right)), sorted(set(right) - set(left))

    diff_raw, diff_parse, diff_calls, diff_finish = [], [], [], []
    examples: list[dict[str, Any]] = []
    for sid in shared:
        a, b = left[sid], right[sid]
        if a.raw_output != b.raw_output:
            diff_raw.append(sid)
            if len(examples) < max_examples:
                examples.append(
                    {"sample_id": sid, "left": a.raw_output[:300], "right": b.raw_output[:300]}
                )
        if a.parse_status != b.parse_status:
            diff_parse.append(sid)
        if a.calls != b.calls:
            diff_calls.append(sid)
        if a.finish_reason != b.finish_reason:
            diff_finish.append(sid)

    return {
        "left": str(left_path),
        "right": str(right_path),
        "total_left": len(left),
        "total_right": len(right),
        "shared": len(shared),
        "only_left": only_left[:20],
        "only_right": only_right[:20],
        "meta_mismatch": mismatched_meta,
        "identical_raw_output": len(shared) - len(diff_raw),
        "raw_output_agreement": round((len(shared) - len(diff_raw)) / max(len(shared), 1), 4),
        "differing_raw_output": diff_raw[:50],
        "differing_raw_output_count": len(diff_raw),
        "parse_status_agreement": round((len(shared) - len(diff_parse)) / max(len(shared), 1), 4),
        "calls_agreement": round((len(shared) - len(diff_calls)) / max(len(shared), 1), 4),
        "finish_reason_agreement": round((len(shared) - len(diff_finish)) / max(len(shared), 1), 4),
        "examples": examples,
    }


def _compare_metrics(left: Path, right: Path) -> dict[str, Any]:
    a = json.loads(left.read_text(encoding="utf-8"))
    b = json.loads(right.read_text(encoding="utf-8"))
    rows_a = {row["sample_id"]: row for row in a["results"]}
    rows_b = {row["sample_id"]: row for row in b["results"]}
    shared = sorted(set(rows_a) & set(rows_b))
    same_verdict = [sid for sid in shared if rows_a[sid]["correct"] == rows_b[sid]["correct"]]
    same_type = [sid for sid in shared if rows_a[sid]["error_type"] == rows_b[sid]["error_type"]]
    return {
        "left_overall": a["overall"],
        "right_overall": b["overall"],
        "shared": len(shared),
        "verdict_agreement": round(len(same_verdict) / max(len(shared), 1), 4),
        "error_type_agreement": round(len(same_type) / max(len(shared), 1), 4),
        "verdict_diff_ids": [sid for sid in shared if sid not in set(same_verdict)][:50],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="对比两份预测（CPU/GPU 一致性核对）")
    parser.add_argument("--left", required=True)
    parser.add_argument("--right", required=True)
    parser.add_argument("--metrics-left", default="")
    parser.add_argument("--metrics-right", default="")
    parser.add_argument("--tag", default="cpu_vs_gpu")
    parser.add_argument("--max-examples", type=int, default=10)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    left, right = Path(args.left), Path(args.right)
    payload = _compare(left, right, args.max_examples)
    if args.metrics_left and args.metrics_right:
        payload["metrics"] = _compare_metrics(Path(args.metrics_left), Path(args.metrics_right))
    out = Path(args.out) if args.out else Path("outputs") / f"compare_{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if payload["examples"]:
        diff_file = out.with_suffix(".differences.jsonl")
        with open(diff_file, "w", encoding="utf-8") as handle:
            handle.writelines(
                json.dumps(row, ensure_ascii=False) + "\n" for row in payload["examples"]
            )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
