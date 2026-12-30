"""跨模块数据契约。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ToolSample:
    sample_id: str
    messages: list[dict[str, str]]
    tools: list[dict[str, Any]]
    query: str
    target_calls: list[dict[str, Any]]
    version: str = "raw"
    meta: dict[str, Any] = field(default_factory=dict)

    def to_messages(self) -> list[dict[str, str]]:
        return self.messages

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkItem:
    sample_id: str
    category: str
    query: str
    tools: list[dict[str, Any]]
    ground_truth: list[dict[str, Any]]

    @property
    def is_irrelevance(self) -> bool:
        return not self.ground_truth

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Prediction:
    sample_id: str
    raw_output: str
    parse_status: str
    calls: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""
    prompt: str = ""
    finish_reason: str = ""
    generated_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScoreResult:
    sample_id: str
    category: str
    correct: bool
    error_type: str
    detail: str = ""
    gt_count: int = 0
    pred_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DataManifest:
    version: str
    source: str
    notes: str
    sample_count: int
    sha256: str
    valid_tokens: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ERROR_TYPES: tuple[str, ...] = (
    "correct",
    "format",
    "wrong_invocation",
    "tool",
    "count",
    "param",
)

CATEGORIES: tuple[str, ...] = (
    "simple",
    "multiple",
    "parallel",
    "parallel_multiple",
    "irrelevance",
)


def category_from_id(sample_id: str) -> str:
    for category in ("parallel_multiple", "parallel", "multiple", "irrelevance", "simple"):
        if sample_id.startswith(category):
            return category
    return "unknown"


def require_non_empty(data: dict[str, Any], fields: tuple[str, ...], name: str) -> None:
    missing = [f for f in fields if f not in data]
    if missing:
        raise ValueError(f"{name} 缺少必需字段: {', '.join(missing)}")
