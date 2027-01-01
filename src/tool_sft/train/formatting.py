"""模板、label mask 与开训前检查。

只对 assistant 段计 loss；非监督段 label 置 -100。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from ..data.prompt import build_messages

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


def render_chat(messages: list[dict[str, str]], add_generation_prompt: bool = False) -> str:
    """监督编码、推理共用同一份 ChatML 拼接。"""
    parts: list[str] = []
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        parts.append(f"{IM_START}{role}\n{content}{IM_END}\n")
    if add_generation_prompt:
        parts.append(f"{IM_START}assistant\n")
    return "".join(parts)


def template_hash(tokenizer: Any) -> str:
    """使用固定探针同时覆盖课程提示拼接、ChatML、tokenizer 模板与实际 token。"""
    messages = build_messages([{"name": "probe", "parameters": {}}], "hello")
    prompt = render_chat(messages, add_generation_prompt=True)
    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if hasattr(tokenizer, "apply_chat_template"):
        actual = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        if ids != actual:
            raise ValueError("推理和 tokenizer 模板的 prompt token 不一致")
    payload = [tokenizer.chat_template, prompt, ids, tokenizer.convert_tokens_to_ids(IM_END)]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def verify_template(tokenizer: Any, expected: str) -> str:
    actual = template_hash(tokenizer)
    if expected != actual:
        raise ValueError(f"模板指纹不匹配，配置 {expected}，实际 {actual}")
    return actual


@dataclass
class EncodedSample:
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    prompt_tokens: int
    answer_tokens: int


def encode_supervised(tokenizer: Any, messages: list[dict[str, str]], max_length: int = 4096) -> EncodedSample:
    """编码一条样本，只在 assistant 回复（含结束标记）上计算 loss。"""
    if [m["role"] for m in messages] != ["system", "user", "assistant"]:
        raise ValueError("预期单轮 system/user/assistant 样本")
    assistant = messages[-1]["content"]
    if not assistant:
        raise ValueError("样本缺少 assistant 目标")

    prompt_text = render_chat(messages[:-1], add_generation_prompt=True)
    # ms-swift 的 Qwen2.5 ChatML 把换行也纳入监督，不能为了检查末标记删掉它。
    answer_text = f"{assistant}{IM_END}\n"

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]
    if not answer_ids:
        raise ValueError("assistant 段编码为空")

    input_ids = prompt_ids + answer_ids
    if len(input_ids) > max_length:
        raise ValueError(f"样本长度 {len(input_ids)} 超过 {max_length}，不能截断监督目标")
    labels = [-100] * len(prompt_ids) + answer_ids

    eos_id = tokenizer.convert_tokens_to_ids(IM_END)
    suffix = [eos_id] + tokenizer("\n", add_special_tokens=False)["input_ids"]
    if not isinstance(eos_id, int) or eos_id < 0 or labels[-len(suffix):] != suffix:
        raise ValueError("assistant 段缺少 <|im_end|> 结束标记")

    return EncodedSample(
        input_ids=input_ids,
        attention_mask=[1] * len(input_ids),
        labels=labels,
        prompt_tokens=len(prompt_ids),
        answer_tokens=len(answer_ids),
    )


def preflight_check(tokenizer: Any, samples: list[dict[str, Any]], max_length: int = 4096) -> dict[str, Any]:
    """开训前抽检：输入拼接、监督范围、EOS 位置。"""
    if not samples:
        raise ValueError("没有可检查的样本")
    reports: list[dict[str, Any]] = []
    for sample in samples:
        messages = sample["messages"] if isinstance(sample, dict) else sample
        encoded = encode_supervised(tokenizer, messages, max_length)
        supervised = [token for token in encoded.labels if token != -100]
        if hasattr(tokenizer, "apply_chat_template"):
            expected = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
            if expected != encoded.input_ids[:encoded.prompt_tokens]:
                raise ValueError("训练样本与 tokenizer 的生成起点不一致")
        reports.append(
            {
                "prompt_tokens": encoded.prompt_tokens,
                "answer_tokens": encoded.answer_tokens,
                "supervised_tokens": len(supervised),
                "only_assistant_supervised": encoded.labels[: encoded.prompt_tokens] == [-100] * encoded.prompt_tokens,
                "ends_with_im_end": tokenizer.decode(supervised, skip_special_tokens=False).endswith(IM_END + "\n"),
                "supervised_suffix": IM_END + "\n",
                "decoded_assistant": tokenizer.decode(supervised, skip_special_tokens=False)[:400],
            }
        )
    return {"checked": len(reports), "template_hash": template_hash(tokenizer), "reports": reports}


def count_supervised_tokens(tokenizer, rows: list[dict[str, Any]], max_length: int = 4096) -> dict[str, Any]:
    """全量统计有效训练 token（label != -100 的计数），供训练记录第七项使用。"""
    if not rows:
        raise ValueError("没有可统计的样本")
    supervised = 0
    answer_tokens: list[int] = []
    prompt_tokens: list[int] = []
    for line, row in enumerate(rows, 1):
        messages = row["messages"] if isinstance(row, dict) else row
        encoded = encode_supervised(tokenizer, messages, max_length)
        # label 掩码下只有 assistant 段参与 loss；这里直接数 labels 而非重算一遍
        supervised += sum(1 for label in encoded.labels if label != -100)
        answer_tokens.append(encoded.answer_tokens)
        prompt_tokens.append(encoded.prompt_tokens)
    lengths = [p + a for p, a in zip(prompt_tokens, answer_tokens)]
    return {
        "samples": len(rows),
        "supervised_tokens": supervised,
        "total_prompt_tokens": sum(prompt_tokens),
        "total_answer_tokens": sum(answer_tokens),
        "mean_supervised_tokens": round(supervised / len(rows), 2),
        "max_tokens": max(lengths),
        "longest_line": lengths.index(max(lengths)) + 1,
        "mean_prompt_tokens": round(sum(prompt_tokens) / len(rows), 2),
        "mean_answer_tokens": round(sum(answer_tokens) / len(rows), 2),
        "max_length": max_length,
    }


def check_swift_dataset(tokenizer, rows, model: str, revision: str, max_length: int, loss_scale: str):
    """对比真实 ms-swift 训练路径的输入和标签，逐行核实模板、监督范围和长度。"""
    from importlib.metadata import version
    from pathlib import Path

    from huggingface_hub import snapshot_download
    from swift.llm import get_model_tokenizer, get_template

    model_dir = model if Path(model).is_dir() else snapshot_download(model, revision=revision, local_files_only=True)
    _, processor = get_model_tokenizer(model_dir, model_type="qwen2_5", load_model=False, use_hf=True)
    template = get_template("qwen2_5", processor, max_length=max_length, loss_scale=loss_scale)
    template.set_mode("train")
    lengths = []
    for line, row in enumerate(rows, 1):
        expected = encode_supervised(tokenizer, row["messages"], max_length)
        actual = template.encode(row)
        for key in ("input_ids", "labels"):
            if actual[key] != getattr(expected, key):
                raise ValueError(f"第 {line} 行 ms-swift {key} 不匹配")
        lengths.append(len(actual["input_ids"]))
    return {
        "ms_swift": version("ms-swift"), "template": "qwen2_5", "matched": len(rows),
        "max_length": max_length, "longest_line": lengths.index(max(lengths)) + 1,
        "max_tokens": max(lengths), "lengths": lengths,
    }
