"""推理：固定贪心解码；可切换 Mock 用于离线联调。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from ..data.io import write_jsonl
from ..data.prompt import build_messages
from ..eval.parser import parse_prediction
from ..schemas import BenchmarkItem, Prediction
from ..train.formatting import render_chat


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
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("需要安装 transformers 与 torch 才能推理") from exc
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        # 固定右填充：生成时输入 token 在前、pad 在后，row[input_len:] 切片才稳定。
        # 不固定时换 left-padding 的 tokenizer 会把新 token 切片到 pad 区，输出错位。
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map=device,
            trust_remote_code=True,
        )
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

    def generate(self, prompts: list[str]) -> list[str]:
        outputs: list[str] = []
        for start in range(0, len(prompts), self.batch_size):
            batch = prompts[start : start + self.batch_size]
            encoded = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True).to(self.model.device)
            with self.torch.no_grad():
                generated = self.model.generate(
                    **encoded,
                    do_sample=False,  # 主对照固定贪心
                    max_new_tokens=self.max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                )
            for row in generated:
                new_tokens = row[encoded["input_ids"].shape[1] :]
                outputs.append(self.tokenizer.decode(new_tokens, skip_special_tokens=True))
        return outputs


def build_prompt(item: BenchmarkItem) -> str:
    messages = build_messages(item.tools, item.query)
    return render_chat(messages, add_generation_prompt=True)


def run_inference(items: list[BenchmarkItem], generator: Generator) -> list[Prediction]:
    prompts = [build_prompt(item) for item in items]
    raw_outputs = generator.generate(prompts)
    predictions: list[Prediction] = []
    for item, raw in zip(items, raw_outputs):
        parsed = parse_prediction(raw)
        predictions.append(
            Prediction(
                sample_id=item.sample_id,
                raw_output=raw,
                parse_status=parsed.status,
                calls=parsed.calls,
                error=parsed.error,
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
