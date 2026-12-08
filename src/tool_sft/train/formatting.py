"""模板、label mask 与开训前检查。

只对 assistant 段计 loss；非监督段 label 置 -100。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


def render_chat(messages: list[dict[str, str]], add_generation_prompt: bool = False) -> str:
    """Qwen ChatML 兜底渲染；有 tokenizer 时优先用 apply_chat_template。"""
    parts: list[str] = []
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        parts.append(f"{IM_START}{role}\n{content}{IM_END}\n")
    if add_generation_prompt:
        parts.append(f"{IM_START}assistant\n")
    return "".join(parts)


@dataclass
class EncodedSample:
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    prompt_tokens: int
    answer_tokens: int


def encode_supervised(tokenizer: Any, messages: list[dict[str, str]], max_length: int = 4096) -> EncodedSample:
    """编码一条样本，只在 assistant 回复（含结束标记）上计算 loss。"""
    system = next((m["content"] for m in messages if m.get("role") == "system"), "")
    user = next((m["content"] for m in messages if m.get("role") == "user"), "")
    assistant = next((m["content"] for m in messages if m.get("role") == "assistant"), "")
    if not assistant:
        raise ValueError("样本缺少 assistant 目标")

    prompt_text = (
        f"{IM_START}system\n{system}{IM_END}\n"
        f"{IM_START}user\n{user}{IM_END}\n"
        f"{IM_START}assistant\n"
    )
    answer_text = f"{assistant}{IM_END}\n"

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]
    if not answer_ids:
        raise ValueError("assistant 段编码为空")

    input_ids = (prompt_ids + answer_ids)[:max_length]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_length]
    if all(label == -100 for label in labels):
        raise ValueError("截断后没有监督 token；请增大 max_length 或缩短 prompt")

    eos_id = tokenizer.convert_tokens_to_ids(IM_END)
    if isinstance(eos_id, int) and eos_id >= 0 and eos_id not in labels:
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
    reports: list[dict[str, Any]] = []
    for sample in samples:
        messages = sample["messages"] if isinstance(sample, dict) else sample
        encoded = encode_supervised(tokenizer, messages, max_length)
        supervised = [token for token in encoded.labels if token != -100]
        reports.append(
            {
                "prompt_tokens": encoded.prompt_tokens,
                "answer_tokens": encoded.answer_tokens,
                "supervised_tokens": len(supervised),
                "only_assistant_supervised": encoded.labels[: encoded.prompt_tokens] == [-100] * encoded.prompt_tokens,
                "ends_with_im_end": tokenizer.convert_tokens_to_ids(IM_END) == supervised[-1]
                if supervised
                else False,
                "decoded_assistant": tokenizer.decode(supervised, skip_special_tokens=False)[:400],
            }
        )
    return {"checked": len(reports), "reports": reports}
