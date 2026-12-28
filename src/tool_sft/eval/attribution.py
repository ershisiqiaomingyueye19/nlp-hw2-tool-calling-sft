"""错例归因：五类错误频次、典型样本、训练集同构提示。"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def attribute(results: list[dict[str, Any]], queries: dict[str, str], train_queries: set[str] | None = None) -> dict[str, Any]:
    by_type: dict[str, list[str]] = defaultdict(list)
    for row in results:
        if not row["correct"]:
            by_type[row["error_type"]].append(row["sample_id"])

    counts = Counter(row["error_type"] for row in results if not row["correct"])
    train_queries = train_queries or set()
    details = []
    for error_type, ids in by_type.items():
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
        details.append({"error_type": error_type, "count": len(ids), "examples": examples})

    return {
        "error_total": sum(counts.values()),
        "error_types": dict(counts),
        "details": sorted(details, key=lambda row: -row["count"]),
    }
