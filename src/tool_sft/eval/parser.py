"""预测解析器：严格按作业规定的七类边界实现。

规则：
1. 允许前导空白；
2. 数组闭合即可早停，忽略其后的文字；
3. 前置解释文字 → 格式失败，不从中强行提取；
4. 代码块包裹 → 格式失败；
5. 缺右括号 → 格式失败，不自动补全；
6. 不能见到第一个 `]` 就停（需按括号深度扫描）；
7. 未输出完整数组 → 一律格式失败并计入总题数。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ParseResult:
    status: str  # ok / format_error
    calls: list[dict[str, Any]] = field(default_factory=list)
    span: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _fail(reason: str, span: str = "") -> ParseResult:
    return ParseResult(status="format_error", error=reason, span=span)


def _reject_non_json_number(value: str):
    raise ValueError(value)


def parse_prediction(raw: str | None) -> ParseResult:
    if raw is None:
        return _fail("empty_output")
    text = raw.lstrip("\ufeff")
    start = len(text) - len(text.lstrip())
    if start >= len(text):
        return _fail("empty_output")
    if text.startswith("```", start):
        return _fail("code_fence")
    if text[start] != "[":
        return _fail("preface_or_not_array")

    depth = 0
    in_string = False
    escaped = False
    end: int | None = None
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                end = index + 1
                break

    if end is None:
        return _fail("unclosed_array", text[start:])
    span = text[start:end]
    try:
        payload = json.loads(span, parse_constant=_reject_non_json_number)
    except json.JSONDecodeError as exc:
        return _fail(f"invalid_json:{exc.msg}", span)
    except (ValueError, RecursionError):
        return _fail("invalid_json", span)
    if not isinstance(payload, list):
        return _fail("not_array", span)

    for item in payload:
        if not isinstance(item, dict):
            return _fail("call_not_object", span)
        name = item.get("name")
        arguments = item.get("arguments")
        if not isinstance(name, str) or not isinstance(arguments, dict):
            return _fail("call_missing_name_or_arguments", span)
    return ParseResult(status="ok", calls=payload, span=span)
