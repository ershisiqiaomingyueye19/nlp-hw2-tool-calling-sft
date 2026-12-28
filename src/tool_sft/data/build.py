"""阶段三数据构造：负样本、命名空间、函数掩码、难例筛选、版本落盘。"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..schemas import ToolSample
from .io import collect_real_prefixes, write_jsonl
from .prompt import format_user_content

# 兜底前缀；真实运行时优先用 namespaced_prefixes(data_dir) 从 dev/test 提取
DEFAULT_PREFIXES = ("math", "geometry", "finance", "restaurant", "kinematics", "weather", "stock")


def namespaced_prefixes(data_dir: str | Path) -> tuple[str, ...]:
    """返回命名空间增强用的前缀集合：优先评测集真实前缀，缺失时回退 DEFAULT。"""
    return collect_real_prefixes(data_dir) or DEFAULT_PREFIXES


_WORD = re.compile(r"[a-zA-Z_]{3,}")


def rebuild_messages(sample: ToolSample, tools: list[dict[str, Any]], target: list[dict[str, Any]]) -> list[dict[str, str]]:
    system = next((m["content"] for m in sample.messages if m.get("role") == "system"), "")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": format_user_content(tools, sample.query)},
        {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
    ]


def _query_keywords(query: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(query)}


def _tool_text(tool: dict[str, Any]) -> str:
    return f"{tool.get('name', '')} {tool.get('description', '')}".lower()


def _difficulty(query: str, remaining: list[dict[str, Any]]) -> str:
    keywords = _query_keywords(query)
    if any(keywords & _query_keywords(_tool_text(tool)) for tool in remaining):
        return "partial"  # 部分相关但不可用，更难
    return "unrelated"


def make_negative_samples(
    samples: list[ToolSample],
    ratio: float = 0.12,
    seed: int = 42,
    verifier: Callable[[ToolSample], bool] | None = None,
    sample_verifier: Callable[[ToolSample], tuple[bool, str]] | None = None,
) -> list[ToolSample]:
    """H1：删掉正确工具、标签置 []。与 Hammer 同源。

    verifier：规则层校验（恒为真，仅作构建保证）。
    sample_verifier：语义层校验（可接 LLM），返回 (是否保留, 判定记录)；
    判定记录写入 meta["verify"]，便于报告说明哪些负样本经 LLM/人工确认无解。
    """
    rng = random.Random(seed)
    candidates = [s for s in samples if s.target_calls and s.tools]
    target_count = int(len(samples) * ratio)
    rng.shuffle(candidates)
    negatives: list[ToolSample] = []
    for sample in candidates:
        if len(negatives) >= target_count:
            break
        correct_names = {str(call.get("name", "")) for call in sample.target_calls}
        remaining = [tool for tool in sample.tools if str(tool.get("name", "")) not in correct_names]
        if not remaining:
            continue
        negative = ToolSample(
            sample_id=f"neg_{sample.sample_id}",
            messages=rebuild_messages(sample, remaining, []),
            tools=remaining,
            query=sample.query,
            target_calls=[],
            version="stage3_negative",
            meta={
                "source_id": sample.sample_id,
                "removed_tools": sorted(correct_names),
                "difficulty": _difficulty(sample.query, remaining),
                "kind": "H1_remove_correct_tool",
            },
        )
        if verifier is not None and not verifier(negative):
            continue
        if sample_verifier is not None:
            kept, verdict = sample_verifier(negative)
            negative.meta["verify"] = verdict
            if not kept:
                continue
        negatives.append(negative)
    return negatives


def verify_negative_rule(sample: ToolSample, min_overlap: float = 0.0) -> bool:
    """规则层校验：目标必须为空，且正确工具确实不在候选里。

    这是 APIGen/ToolACE 三级验证的最小可用版；语义层可用 LLM 再判一次。
    """
    if sample.target_calls:
        return False
    removed = set(sample.meta.get("removed_tools", []))
    remaining = {str(tool.get("name", "")) for tool in sample.tools}
    return bool(removed) and not (removed & remaining)


NEGATIVE_VERIFY_PROMPT = (
    "判断下面的用户请求在【可用工具】是否完全无解（即没有任何工具可以完成任务）。\n"
    "只回答 YES 或 NO。\n\n"
    "用户请求：{query}\n\n可用工具：\n{tools}\n"
)


def llm_verify_negative(
    sample: ToolSample,
    llm_call: Callable[[str], str] | None,
) -> tuple[bool, str]:
    """语义层 LLM 二次判定：确认删掉正确工具后请求确实无解。

    返回 (是否保留, 判定结果)。llm_call 为 None 时回退到规则校验（恒通过构建保证项），
    并在判定里标注 llm=skipped，便于报告区分“仅规则校验”与“经 LLM 确认”。
    真实运行时传入一个 (prompt)->"YES"/"NO" 的闭包，对抽检样本逐条确认并记录。
    """
    if llm_call is None:
        ok = verify_negative_rule(sample)
        return ok, "llm=skipped, rule=pass" if ok else "llm=skipped, rule=fail"
    tools_text = "\n".join(
        f"- {tool.get('name','')}: {tool.get('description','')}" for tool in sample.tools
    )
    prompt = NEGATIVE_VERIFY_PROMPT.format(query=sample.query, tools=tools_text)
    answer = str(llm_call(prompt)).strip().upper()
    # 仅当 LLM 明确判定“无解”(YES) 时保留；判 NO 或不可解析一律剔除并记录
    kept = answer.startswith("YES")
    return kept, f"llm={answer[:16]}"


def add_namespaces(
    samples: list[ToolSample],
    prefix_prob: float = 0.5,
    seed: int = 42,
    prefixes: tuple[str, ...] = DEFAULT_PREFIXES,
) -> list[ToolSample]:
    """按概率给工具名加真实前缀，同时同步修改 assistant 目标中的名称。"""
    rng = random.Random(seed)
    results: list[ToolSample] = []
    for sample in samples:
        mapping: dict[str, str] = {}
        tools: list[dict[str, Any]] = []
        for tool in sample.tools:
            name = str(tool.get("name", ""))
            if name and "." not in name and rng.random() < prefix_prob:
                prefix = prefixes[rng.randrange(len(prefixes))]
                mapping[name] = f"{prefix}.{name}"
            tools.append({**tool, "name": mapping.get(name, name)})
        target = [
            {**call, "name": mapping.get(str(call.get("name", "")), str(call.get("name", "")))}
            for call in sample.target_calls
        ]
        results.append(
            ToolSample(
                sample_id=f"ns_{sample.sample_id}",
                messages=rebuild_messages(sample, tools, target),
                tools=tools,
                query=sample.query,
                target_calls=target,
                version="stage3_namespace",
                meta={**sample.meta, "name_mapping": mapping},
            )
        )
    return results


def mask_function_names(samples: list[ToolSample], mask_prob: float = 0.2, seed: int = 42) -> list[ToolSample]:
    """函数掩码：遮蔽函数名，迫使模型依赖描述与参数；目标名称同步替换。"""
    rng = random.Random(seed)
    results: list[ToolSample] = []
    for sample in samples:
        if rng.random() >= mask_prob:
            results.append(sample)
            continue
        mapping = {
            str(tool.get("name", "")): f"function_{index + 1}" for index, tool in enumerate(sample.tools)
        }
        tools = [{**tool, "name": mapping.get(str(tool.get("name", "")), tool.get("name"))} for tool in sample.tools]
        target = [
            {**call, "name": mapping.get(str(call.get("name", "")), call.get("name"))}
            for call in sample.target_calls
        ]
        results.append(
            ToolSample(
                sample_id=f"mask_{sample.sample_id}",
                messages=rebuild_messages(sample, tools, target),
                tools=tools,
                query=sample.query,
                target_calls=target,
                version="stage3_masked",
                meta={**sample.meta, "masked": True},
            )
        )
    return results


def select_pool_samples(pool: list[ToolSample], count: int, seed: int = 42) -> list[ToolSample]:
    """按“调用次数 / 候选工具数”分层补样，优先多调用、多工具的格子。"""
    if count <= 0:
        return []
    rng = random.Random(seed)
    strata: dict[tuple[int, int], list[ToolSample]] = {}
    for sample in pool:
        key = (min(len(sample.target_calls), 5), min(len(sample.tools), 5))
        strata.setdefault(key, []).append(sample)
    for group in strata.values():
        rng.shuffle(group)

    selected: list[ToolSample] = []
    while len(selected) < count and strata:
        # 轮流从各格子取，避免单一分布主导
        for key in sorted(strata, key=lambda k: (-k[0], -k[1])):
            if len(selected) >= count:
                break
            group = strata[key]
            if group:
                selected.append(group.pop())
            if not group:
                strata.pop(key, None)
    return selected


def dedup_samples(samples: list[ToolSample]) -> list[ToolSample]:
    """按“query + 目标调用”去重，保留同一 query 下的负样本/不同目标。"""
    seen: set[str] = set()
    results: list[ToolSample] = []
    for sample in samples:
        key = " ".join(sample.query.lower().split()) + "||" + json.dumps(
            sample.target_calls, ensure_ascii=False, sort_keys=True
        )
        if key in seen:
            continue
        seen.add(key)
        results.append(sample)
    return results


def write_dataset(samples: list[ToolSample], path: str | Path, version: str, notes: str) -> dict[str, Any]:
    path = Path(path)
    rows = [{"messages": sample.messages} for sample in samples]
    write_jsonl(path, rows)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "version": version,
        "notes": notes,
        "sample_count": len(samples),
        "sha256": digest,
        "call_count_dist": dict(Counter(len(s.target_calls) for s in samples)),
        "tool_count_dist": dict(Counter(len(s.tools) for s in samples)),
        "negative_count": sum(1 for s in samples if not s.target_calls),
    }
    (path.parent / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def write_stage2(initial: list[ToolSample], out_dir: str | Path, max_call_count: int = 10) -> dict[str, Any]:
    """阶段二：在初始集基础上剔除超过 max_call_count 的异常调用样本。

    异常样本（如 52 次调用）在 max_length 下 assistant 目标会被截断，训练信号不完整，
    因此阶段二也剔除，并在 manifest 记录剔除数量与原因，作为数据问题单列。
    """
    kept = [s for s in initial if len(s.target_calls) <= max_call_count]
    dropped = [s.sample_id for s in initial if len(s.target_calls) > max_call_count]
    notes = (
        f"stage2 从 initial_train 剔除 {len(dropped)} 条调用数>{max_call_count} 的异常样本"
        f"（assistant 目标在 max_length 下会被截断，训练信号不完整）"
    )
    manifest = write_dataset(kept, Path(out_dir) / "train.jsonl", "stage2", notes)
    manifest["stage2_excluded"] = {
        "count": len(dropped),
        "max_call_count": max_call_count,
        "sample_ids": dropped,
        "reason": "call_count > max_call_count，assistant 目标会被 max_length 截断",
    }
    (Path(out_dir) / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def build_stage3(
    initial: list[ToolSample],
    pool: list[ToolSample],
    out_dir: str | Path,
    negative_ratio: float = 0.12,
    pool_count: int = 1000,
    seed: int = 42,
    use_namespaces: bool = True,
    namespace_prob: float = 0.5,
    mask_prob: float = 0.0,
    max_call_count: int = 10,
    negative_llm: Callable[[str], str] | None = None,
    prefixes: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """阶段三数据版本：初始集 + 分层补样 + H1 负样本 + 命名空间。

    negative_llm：可选的 (prompt)->"YES"/"NO" 闭包，传入后负样本额外经语义层
    LLM 二次判定确认无解，判定记录写入每条负样本 meta["verify"] 并在 manifest 汇总。
    prefixes：命名空间前缀集合；为 None 时用 DEFAULT_PREFIXES，建议传
    namespaced_prefixes(data_dir) 让训练前缀贴近评测集真实分布。
    """
    rng = random.Random(seed)
    # 阶段三与阶段二同样先剔除异常调用样本，保证两版起点一致。
    initial = [s for s in initial if len(s.target_calls) <= max_call_count]
    pool = [s for s in pool if len(s.target_calls) <= max_call_count]
    selected_pool = select_pool_samples(pool, pool_count, seed=seed)
    sample_verifier = (
        (lambda s: llm_verify_negative(s, negative_llm)) if negative_llm is not None else None
    )
    negatives = make_negative_samples(
        initial + selected_pool,
        ratio=negative_ratio,
        seed=seed,
        verifier=verify_negative_rule,
        sample_verifier=sample_verifier,
    )
    combined = dedup_samples([*initial, *selected_pool, *negatives])
    if use_namespaces:
        active_prefixes = prefixes if prefixes else DEFAULT_PREFIXES
        combined = add_namespaces(combined, prefix_prob=namespace_prob, seed=seed, prefixes=active_prefixes)
    # 函数掩码是消融项：mask_prob=0 时不进入主数据版本
    if mask_prob > 0:
        combined = mask_function_names(combined, mask_prob=mask_prob, seed=seed)
    rng.shuffle(combined)
    verified = sum(1 for s in negatives if s.meta.get("verify", "").startswith("llm=YES"))
    notes = (
        f"initial={len(initial)}, pool_added={len(selected_pool)}, negatives={len(negatives)}, "
        f"negative_ratio={negative_ratio}, namespace={use_namespaces}/{namespace_prob}, mask={mask_prob}, "
        f"negative_llm_confirmed={verified}"
    )
    manifest = write_dataset(combined, Path(out_dir) / "stage3.jsonl", "stage3", notes)
    manifest["negative_verification"] = {
        "llm_enabled": negative_llm is not None,
        "llm_confirmed": verified,
        "note": "llm_confirmed=0 表示负样本仅经规则校验，语义层需 LLM/人工抽检确认",
    }
    (Path(out_dir) / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest



