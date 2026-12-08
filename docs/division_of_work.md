# 三人纵切分工

原则：按“谁握有哪个环节的判断权”分，不按文件分；提出假设的人与验证假设的人一致。

## A：数据（`src/tool_sft/data/`）

负责：

- 把三个训练文件的毛病数清楚：空调用、调用次数分布、候选工具数、命名空间、重复 query、异常样本、参数类型；
- 产出脏样本清单；
- 按“删掉正确工具、答案置空”造 10–15% 负样本，并抽 30 条确认“确实无解”；
- 做命名空间加前缀、loss 掩码三版数据；
- 从 57,758 条扩展池按候选工具数、调用数分层补样，避开重复 query 与训练集重合的 87 条；
- 写清阶段三相对阶段二到底改了什么、依据是哪几个错例。

自测：

```bash
pytest tests/test_audit.py tests/test_build.py
python -m tool_sft.cli audit --config configs/data.yaml --out outputs/audit
python -m tool_sft.cli build-data --config configs/data.yaml --out-dir data/versions
```

验收物：缺陷统计脚本与结果、负样本抽检记录、三个阶段数据版本说明。

## B：训练（`src/tool_sft/train/`）

负责：

- 模板与编码：messages 套 Qwen ChatML，只对 assistant 段计 loss；
- 开训前抽 1–3 条编码后 token 序列人工看一遍，确认输入、监督目标与 EOS；
- 跑 LoRA，阶段二与阶段三从同一原始 base 起步，除数据外超参不动；
- 台账七项；
- LoRA 秩、学习率、轮数对照与多种子。

自测：

```bash
pytest tests/test_parser.py  # 编码/解析相关性
python -m tool_sft.cli preflight --config configs/stage2_lora.yaml \
  --data data/versions/stage2/train.jsonl --num-samples 3
python -m tool_sft.cli train --config configs/stage2_lora.yaml \
  --dataset data/versions/stage2/train.jsonl --output-dir checkpoints/stage2
```

验收物：开训前检查记录、七项台账、消融表（含反向干预）。

## C：评测（`src/tool_sft/eval/` + `inference/`）

负责：

- 推理固定贪心；提示拼接、解码设置、判分规则三阶段同一套，配置留指纹；
- 解析器扛住 Base 的续写、夹解释、残缺 JSON；
- 判分按五类出整题结论，写清工具名对齐、参数等价、多调用匹配；
- 错题归桶，并能指回训练集同构样本。

自测：

```bash
pytest tests/test_parser.py tests/test_matcher.py tests/test_scorer.py tests/test_pipeline.py
python -m tool_sft.cli infer --config configs/stage1_base.yaml --split dev --mock --out outputs/pred_mock.jsonl
python -m tool_sft.cli evaluate --config configs/eval.yaml --pred outputs/pred_mock.jsonl --out outputs/metrics_mock.json
```

验收物：七类边界单测报告、五桶归因表、错例对照分析。

## 交叉复核

| 复核项 | 复核人 |
|---|---|
| A 造的负样本是否真的无解 | C 抽 30 条 |
| B 的台账数字是否对得上训练日志 | C |
| C 的判分器是否正确 | A 用 20 条手算样例 |
| 数据版本是否泄漏测试集 | C 做 n-gram 检查 |

## 报告章节归属

| 章节 | 主笔 |
|---|---|
| 任务理解与数据处理统计 | A |
| 三阶段设置与结果、框架版本、七项台账 | B |
| 代表性错误与调整依据 | A 写数据依据，C 写错例归因 |
| 评测规则与复现说明 | C |
| 局限 | 各写自己那节 |
| 分工与 AI 使用说明 | 共同 |
