"""数据读写与消息拆解。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from ..schemas import BenchmarkItem, ToolSample, category_from_id

TOOLS_PREFIX = "Available tools:\n"
REQUEST_SEP = "\n\nUser request:\n"


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def collect_real_prefixes(data_dir: str | Path) -> tuple[str, ...]:
    """数据增强只使用 dev 工具定义，禁止读取 test。"""
    prefixes: set[str] = set()
    path = Path(data_dir) / "benchmark" / "dev_questions.jsonl"
    if path.exists():
        for row in read_jsonl(path):
            for tool in row.get("function") or []:
                name = str(tool.get("name", ""))
                if "." in name:
                    prefixes.add(name.split(".", 1)[0])
    return tuple(sorted(prefixes))


def read_ids(path: str | Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_user_content(content: str) -> tuple[list[dict[str, Any]], str]:
    """拆分 user 消息为“工具定义数组 + 原始 query”。"""
    if not content.startswith(TOOLS_PREFIX):
        raise ValueError("user 消息缺少 'Available tools:' 前缀")
    rest = content[len(TOOLS_PREFIX):]
    if REQUEST_SEP not in rest:
        raise ValueError("user 消息缺少 'User request:' 分隔符")
    tools_text, query = rest.rsplit(REQUEST_SEP, 1)
    tools = json.loads(tools_text)
    if not isinstance(tools, list):
        raise TypeError("工具定义必须是数组")
    return tools, query


def sample_parts(sample: dict[str, Any]) -> tuple[str, list[dict[str, Any]], str, list[dict[str, Any]]]:
    messages = sample.get("messages") or []
    system = next((m["content"] for m in messages if m.get("role") == "system"), "")
    user = next((m["content"] for m in messages if m.get("role") == "user"), "")
    assistant = next((m["content"] for m in messages if m.get("role") == "assistant"), "[]")
    tools, query = parse_user_content(user)
    target = json.loads(assistant) if assistant else []
    if not isinstance(target, list):
        raise TypeError("assistant 目标必须是数组")
    return system, tools, query, target


def load_training(path: str | Path, version: str = "raw") -> list[ToolSample]:
    samples: list[ToolSample] = []
    for index, row in enumerate(read_jsonl(path)):
        _system, tools, query, target = sample_parts(row)
        samples.append(
            ToolSample(
                sample_id=f"line_{index + 1}",
                messages=row["messages"],
                tools=tools,
                query=query,
                target_calls=target,
                version=version,
            )
        )
    return samples


def extract_benchmark_query(question: Any) -> str:
    """question 可能是 [[{role, content}]]，取第一条 user。"""
    blocks = question if isinstance(question, list) else []
    for block in blocks:
        messages = block if isinstance(block, list) else [block]
        for message in messages:
            if isinstance(message, dict) and message.get("role") == "user":
                return str(message.get("content", ""))
    return ""


def normalize_ground_truth(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """BFCL 参考答案 -> [{name, arguments: {arg: [可接受值]}}]。"""
    calls: list[dict[str, Any]] = []
    for item in raw or []:
        for name, arguments in item.items():
            calls.append({"name": name, "arguments": arguments})
    return calls


def load_quick100_ids(data_dir: str | Path) -> set[str]:
    """读取 benchmark/quick100_ids.csv 的调试子集 id。

    quick100 仅供调试，正式统计不重复计分；返回空集合表示文件不存在或无该子集。
    """
    path = Path(data_dir) / "benchmark" / "quick100_ids.csv"
    if not path.exists():
        return set()
    ids: set[str] = set()
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            value = (row.get("sample_id") or row.get("id") or "").strip()
            if value:
                ids.add(value)
    return ids


def load_benchmark(
    data_dir: str | Path,
    split: str = "dev",
    exclude_quick100: bool = False,
) -> list[BenchmarkItem]:
    root = Path(data_dir) / "benchmark"
    source = "dev" if split == "quick100" else split
    questions = read_jsonl(root / f"{source}_questions.jsonl")
    references = read_jsonl(root / f"{source}_answers.jsonl")
    answers = {row["id"]: row["ground_truth"] for row in references}
    ids = {row["id"] for row in questions}
    if len(ids) != len(questions) or len(answers) != len(references) or ids != answers.keys():
        raise ValueError(f"{source} 问题和参考答案 id 重复或不一致")
    quick = load_quick100_ids(data_dir) if source == "dev" else set()
    if (split == "quick100" or (split == "dev" and exclude_quick100)) and (not quick or not quick <= ids):
        raise ValueError("quick100 缺失或包含 dev 以外的 id")
    items: list[BenchmarkItem] = []
    for row in questions:
        sample_id = row["id"]
        if split == "quick100" and sample_id not in quick:
            continue
        if split == "dev" and exclude_quick100 and sample_id in quick:
            continue
        items.append(
            BenchmarkItem(
                sample_id=sample_id,
                category=category_from_id(sample_id),
                query=extract_benchmark_query(row.get("question")),
                tools=row.get("function") or [],
                ground_truth=normalize_ground_truth(answers[sample_id]),
            )
        )
    return items


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)

