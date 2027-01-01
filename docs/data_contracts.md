# 数据契约

## 1. 训练样本 `ToolSample`

| 字段 | 类型 | 说明 |
|---|---|---|
| `sample_id` | str | 行号/合成 ID |
| `messages` | list[dict] | system + user + assistant |
| `tools` | list[dict] | 候选工具定义 |
| `query` | str | 从 user 消息拆出的原始请求 |
| `target_calls` | list[dict] | assistant 目标调用 |
| `version` | str | 数据版本 |
| `meta` | dict | 负样本来源、删除工具、难度、命名空间映射等 |

训练落盘时只写 `{"messages": [...]}`，保持与课程包格式兼容；版本信息写在 `manifest.json`。

## 2. 评测样本 `BenchmarkItem`

| 字段 | 说明 |
|---|---|
| `sample_id` | 题目 ID，前缀决定类别 |
| `category` | simple / multiple / parallel / parallel_multiple / irrelevance |
| `query` | user 请求 |
| `tools` | 候选工具 |
| `ground_truth` | `[{"name": "...", "arguments": {"arg": [可接受值]}}]` |

## 3. 预测 `Prediction`

| 字段 | 说明 |
|---|---|
| `sample_id` | 对应题目 |
| `raw_output` | 原始输出，必须保留 |
| `prompt` | 实际输入文本，包含完整工具定义、请求及生成起点 |
| `finish_reason` | 完整数组早停、模型结束符或达到长度上限 |
| `generated_tokens` | 单题实际生成 token 数，包含终止符，不含批内填充 |
| `parse_status` | `ok` / `format_error` |
| `calls` | 解析出的调用数组 |
| `error` | 解析错误码 |

## 4. 判分 `ScoreResult`

| 字段 | 说明 |
|---|---|
| `sample_id` | 题目 |
| `category` | 五类之一 |
| `correct` | 整题是否正确 |
| `error_type` | correct / format / wrong_invocation / tool / count / param |
| `detail` | 细分原因 |
| `gt_count` / `pred_count` | 调用数 |

## 5. 数据版本 `manifest.json`

| 字段 | 说明 |
|---|---|
| `version` | stage2 / stage3 |
| `notes` | 相对上一版改了什么 |
| `sample_count` | 样本数 |
| `sha256` | 文件哈希 |
| `call_count_dist` | 调用次数分布 |
| `tool_count_dist` | 候选工具数分布 |
| `negative_count` | 空调用样本数 |

## 6. 训练配置快照

由 `train/sft.py` 生成，至少包含：

- `model.base` / `model_revision`；
- `train_type`（lora / full）；
- `learning_rate` / `num_train_epochs` / batch / grad accumulation / max_length / packing；
- `lora_rank` / `lora_alpha` / `lora_dropout`；
- `stage`；
- `config_fingerprint`（配置哈希）；
- `template_hash`（模板版本/hash）。

## 7. 训练记录七项

`train/ledger.py` 输出：

1. 训练目标（SFT / LoRA / 全参）；
2. 参与 loss 的 token 范围（仅 assistant）；
3. 可训练参数比例；
4. 数据规模（样本数 + packing 后序列数）；
5. 训练轮数；
6. 算力开销（GPU 时 × 卡数）；
7. 有效训练 token 数。

## 8. 归因表

| 字段 | 说明 |
|---|---|
| `error_type` | 五类错误之一；`correct` 表示无错 |
| `count` | 频次 |
| `examples[].sample_id` | 典型样本 |
| `examples[].query` | 用于人工回查 |
| `has_isomorphic_train_query` | 训练集是否有完全相同 query |

## 9. 校验

- 训练样本必须有 system / user / assistant 三段；
- assistant 目标必须是数组；
- benchmark 题目与答案必须按 id 一一对应；
- 预测必须保留 `raw_output`，不得只存解析结果；
- 所有数据版本必须带 manifest，缺字段不得进入训练。

