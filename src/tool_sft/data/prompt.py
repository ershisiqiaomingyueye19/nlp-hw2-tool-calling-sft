"""提示拼接：与课程包 system_prompt.txt / user_message_format.txt 对齐。"""

from __future__ import annotations

import json
from typing import Any

SYSTEM_PROMPT = (
    "You are a tool-calling assistant. Given a user request and the available tool definitions, "
    "select the appropriate tools and provide their arguments. Return exactly one JSON array. "
    'Each call must be an object with the keys "name" and "arguments". Use only the supplied tools. '
    "If none of the supplied tools can fulfill the request, return []. Do not include explanations "
    "or Markdown fences. Do not execute the tools."
)

TOOLS_PREFIX = "Available tools:\n"
REQUEST_SEP = "\n\nUser request:\n"


def format_tools(tools: list[dict[str, Any]]) -> str:
    """紧凑 JSON，不排序键，避免无意义 diff。"""
    return json.dumps(tools, ensure_ascii=False, separators=(",", ":"))


def format_user_content(tools: list[dict[str, Any]], query: str) -> str:
    return f"{TOOLS_PREFIX}{format_tools(tools)}{REQUEST_SEP}{query}"


def build_messages(tools: list[dict[str, Any]], query: str, system: str = SYSTEM_PROMPT) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": format_user_content(tools, query)},
    ]


def build_few_shot_messages(
    examples: list[tuple[list[dict[str, Any]], str, str]],
    tools: list[dict[str, Any]],
    query: str,
    system: str = SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """补全式 few-shot：每条示例是 (工具定义, query, 目标调用字符串)。"""
    messages = [{"role": "system", "content": system}]
    for example_tools, example_query, target in examples:
        messages.append({"role": "user", "content": format_user_content(example_tools, example_query)})
        messages.append({"role": "assistant", "content": target})
    messages.append({"role": "user", "content": format_user_content(tools, query)})
    return messages
