"""推理：固定贪心解码；可切换 Mock 用于离线联调。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from ..data.io import read_jsonl, write_jsonl
from ..data.prompt import SYSTEM_PROMPT, build_messages
from ..eval.parser import parse_prediction
from ..schemas import BenchmarkItem, Prediction
from ..train.formatting import render_chat, verify_template

PROMPT_MODES = ("chat", "fewshot", "guided")
DEMO_LINES = (1902, 1810)  # 仅来自 initial_train，分别演示单次、并行调用


def build_examples(root: Path) -> str:
    rows = read_jsonl(root / "train" / "initial_train.jsonl")
    return "".join(
        f"{rows[n-1]['messages'][1]['content']}\nAnswer:\n{rows[n-1]['messages'][2]['content']}\n\n"
        for n in DEMO_LINES
    )


def call_schema(tools: list[dict]) -> dict:
    """单列实验只约束结构与候选名，参数取值仍由模型生成，允许返回空数组。"""
    return {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": [t["name"] for t in tools]},
                "arguments": {"type": "object"},
            },
            "required": ["name", "arguments"],
            "additionalProperties": False,
        },
    }


class ArrayStop:
    """仅用于提示加早停对照。逐行复用判分器识别完整数组，允许嵌套和字符串括号。"""
    def __init__(self, tokenizer, width):
        self.tokenizer = tokenizer
        self.width = width

    def __call__(self, input_ids, scores, **kwargs):
        from torch import tensor
        last = self.tokenizer.batch_decode(input_ids[:, -1:])
        done = [False] * len(last)
        for index, piece in enumerate(last):
            if "]" in piece:
                raw = self.tokenizer.decode(input_ids[index, self.width:], clean_up_tokenization_spaces=False)
                done[index] = parse_prediction(raw).ok
        return tensor(done, device=input_ids.device)


def stop_token_ids(tokenizer, eos, stop: str) -> list[int]:
    ids = list(eos) if isinstance(eos, (tuple, list)) else [eos]
    stop_id = tokenizer.convert_tokens_to_ids(stop)
    if not isinstance(stop_id, int) or stop_id < 0 or tokenizer(stop, add_special_tokens=False)["input_ids"] != [stop_id]:
        raise ValueError(f"无效的终止 token {stop!r}")
    return list(dict.fromkeys(i for i in [*ids, stop_id] if i is not None))


class Generator(Protocol):
    def generate(self, prompts: list[str]) -> list[str]: ...


class MockGenerator:
    """离线联调：总是返回合法空数组，用于跑通判分流程。"""

    def generate(self, prompts: list[str]) -> list[str]:
        return ["[]" for _ in prompts]


class HFGenerator:
    def __init__(
        self,
        model_path: str,
        max_new_tokens: int = 512,
        batch_size: int = 8,
        device: str = "auto",
        adapter_path: str | None = None,
        *,
        revision: str,
        template_hash: str,
        stop: str,
        early_stop: bool = False,
        schemas: list[dict] | None = None,
        sample_seed: int | None = None,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("需要安装 transformers 与 torch 才能推理") from exc
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, revision=revision)
        self.template_hash = verify_template(self.tokenizer, template_hash)
        # 自回归批推理从最后一列续写，左填充让每行都以实际 prompt 结尾。
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map=device,
            revision=revision,
        )
        self.eos_ids = stop_token_ids(self.tokenizer, self.model.generation_config.eos_token_id, stop)
        if adapter_path:
            # 直接挂 adapter，不必先合并权重；合并会额外占一份磁盘。
            try:
                from peft import PeftModel
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("加载 adapter 需要 peft：pip install -r requirements-train.txt") from exc
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.early_stop = early_stop
        self.schemas = schemas
        self.sample_seed = sample_seed

    def generate(self, prompts: list[str]) -> list[str]:
        outputs: list[str] = []
        self.finishes: list[tuple[str, int]] = []
        if self.sample_seed is not None:
            self.torch.manual_seed(self.sample_seed)
        if self.schemas is not None:
            from lmformatenforcer import JsonSchemaParser
            from lmformatenforcer.integrations.transformers import (
                build_token_enforcer_tokenizer_data,
                build_transformers_prefix_allowed_tokens_fn,
            )
            token_data = build_token_enforcer_tokenizer_data(self.tokenizer)
        for start in range(0, len(prompts), self.batch_size):
            batch = prompts[start : start + self.batch_size]
            encoded = self.tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            width = encoded["input_ids"].shape[1]
            if width + self.max_new_tokens > self.model.config.max_position_embeddings:
                raise ValueError("输入与最大生成长度超过模型窗口，拒绝静默截断")
            extra = {}
            if self.sample_seed is not None:
                extra.update(temperature=0.7, top_p=0.9, top_k=0)
            if self.schemas is not None:
                filters = [
                    build_transformers_prefix_allowed_tokens_fn(token_data, JsonSchemaParser(schema))
                    for schema in self.schemas[start:start + len(batch)]
                ]
                extra["prefix_allowed_tokens_fn"] = lambda i, ids, f=filters: f[i](i, ids)
            if self.early_stop:
                from transformers import StoppingCriteriaList
                extra["stopping_criteria"] = StoppingCriteriaList([ArrayStop(self.tokenizer, width)])
            with self.torch.inference_mode():
                generated = self.model.generate(
                    **encoded,
                    do_sample=self.sample_seed is not None,
                    max_new_tokens=self.max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.eos_ids,
                    **extra,
                )
            # 只移除终止符及其后的批内填充，保留输出中的其他特殊标记，避免改变判分。
            for ids in generated[:, width:].tolist():
                n = next((i for i, t in enumerate(ids) if t in self.eos_ids), len(ids))
                reason = self.tokenizer.convert_ids_to_tokens(ids[n]) if n < len(ids) else "length"
                raw = self.tokenizer.decode(ids[:n], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                if self.early_stop and parse_prediction(raw).ok:
                    reason = "array"
                self.finishes.append((reason, n + int(n < len(ids) and reason != "array")))
                outputs.append(raw)
            print(f"已生成 {len(outputs)}/{len(prompts)}", flush=True)
        return outputs


def build_prompt(item: BenchmarkItem, mode: str = "chat", examples: str = "") -> str:
    messages = build_messages(item.tools, item.query)
    if mode == "fewshot":
        if not examples:
            raise ValueError("fewshot 缺少训练样例")
        return f"{SYSTEM_PROMPT}\n\n{examples}{messages[1]['content']}\nAnswer:\n"
    if mode == "guided":
        messages[0]["content"] += " Begin with [ and end with ]. Output only the array."
    elif mode != "chat":
        raise ValueError(mode)
    return render_chat(messages, add_generation_prompt=True)


def run_inference(items: list[BenchmarkItem], generator: Generator, mode="chat", examples="") -> list[Prediction]:
    prompts = [build_prompt(item, mode, examples) for item in items]
    raw_outputs = generator.generate(prompts)
    predictions: list[Prediction] = []
    finishes = getattr(generator, "finishes", [("mock", 0)] * len(items))
    for item, prompt, raw, (reason, count) in zip(items, prompts, raw_outputs, finishes, strict=True):
        parsed = parse_prediction(raw)
        predictions.append(
            Prediction(
                sample_id=item.sample_id,
                raw_output=raw,
                parse_status=parsed.status,
                calls=parsed.calls,
                error=parsed.error,
                prompt=prompt,
                finish_reason=reason,
                generated_tokens=count,
            )
        )
    return predictions


def save_predictions(predictions: list[Prediction], path: str | Path) -> None:
    write_jsonl(path, [p.to_dict() for p in predictions])


def load_predictions(path: str | Path) -> list[Prediction]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(Prediction(**json.loads(line)))
    return rows
