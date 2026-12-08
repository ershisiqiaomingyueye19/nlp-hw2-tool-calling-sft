"""错例归因：五桶频次、典型样本、训练集同构提示。"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def attribute(results: list[dict[str, Any]], queries: dict[str, str], train_queries: set[str] | None = None) -> dict[str, Any]:
    buckets: dict[str, list[str]] = defaultdict(list)
    for row in results:
        if not row["correct"]:
            buckets[row["bucket"]].append(row["sample_id"])

    counts = Counter(row["bucket"] for row in results if not row["correct"])
    train_queries = train_queries or set()
    details = []
    for bucket, ids in buckets.items():
        examples = []
        for sample_id in ids[:10]:
            query = queries.get(sample_id, "")
            examples.append(
                {
                    "sample_id": sample_id,
                    "query": query[:160],
                    "has_isomorphic_train_query": _normalize(query) in train_queries if query else False,
                }
            )
        details.append({"bucket": bucket, "count": len(ids), "examples": examples})

    return {
        "error_total": sum(counts.values()),
        "buckets": dict(counts),
        "details": sorted(details, key=lambda row: -row["count"]),
    }
