"""文本工具。"""

from __future__ import annotations


def strip_namespace(name: str) -> str:
    """去掉函数名命名空间前缀，如 math.factorial -> factorial。"""
    return str(name or "").split(".")[-1]
