# 乙的阶段二实验与交接

本文件记录阶段二（首次 SFT）的环境、命令与结果，供阶段三（丙）与统稿（乙）复用。所有命令都在仓库根目录执行，数据包、权重、`outputs/`、`checkpoints/` 不入库。

阶段二的目标与口径见 [作业二分工.md](作业二分工.md) §8.3：数据只用完整的初始训练集，超参与甲的阶段一保持同一 base、同一提示拼接、同一解码与判分。

## 1. 环境

Ubuntu 26.04.1（32 核，RTX 4060 Laptop 8 GB），Python 3.11.18（`~/anaconda3/envs/dock` 的解释器建的 `.venv`），与甲的 3.11.15 同小版本。

| 组件 | 版本 |
|---|---|
| torch | 2.14.1+cu126 |
| transformers | 4.57.6 |
| accelerate | 1.16.0 |
| peft | 0.18.1 |
| ms-swift | 3.12.6 |
| safetensors | 0.8.0 |
| datasets | 3.6.0 |
| tokenizers | 0.22.2 |
| huggingface-hub | 0.36.2 |

```bash
~/anaconda3/envs/dock/bin/python -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -m pip install "transformers==4.57.6" "accelerate==1.16.0" "peft==0.18.1" "ms-swift==3.12.6"
.venv/bin/python -m pytest
.venv/bin/python -m ruff check src tests
```

本机 `huggingface.co` 域名不可解析，`hf-mirror.com` 的 API 会 429，因此 Base 权重按 resolve 直下到 `HF_HOME` 的 snapshot 目录，之后推理与训练走离线缓存：

```bash
export HF_HOME="$PWD/.cache/hf"
export HF_ENDPOINT=https://hf-mirror.com
export TOOL_SFT_DATA_DIR="…/作业二_学生发放包-1"

REV=060db6499f32faf8b98477b0a26969ef7d8b9987
SNAP="$HF_HOME/hub/models--Qwen--Qwen2.5-0.5B/snapshots/$REV"
mkdir -p "$SNAP" "$HF_HOME/hub/models--Qwen--Qwen2.5-0.5B/refs"
for f in config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt LICENSE model.safetensors; do
  curl -sSL -o "$SNAP/$f" "https://hf-mirror.com/Qwen/Qwen2.5-0.5B/resolve/$REV/$f"
done
echo -n "$REV" > "$HF_HOME/hub/models--Qwen--Qwen2.5-0.5B/refs/main"
```

Qwen/Qwen2.5-0.5B 的 revision 固定为 `060db6499f32faf8b98477b0a26969ef7d8b9987`（三阶段同一）。本机用它算出的 `template_hash` 是 `812ceb54…9982e`，与三份配置里甲回填的值一致，说明换机器后模板指纹没变。若 `.cache` 或 `~/.cache` 不可写，另加 `MODELSCOPE_CACHE`、`HF_DATASETS_CACHE` 指到可写目录，ms-swift 加载数据集时会用到。

## 2. 阶段二数据版本

```bash
.venv/bin/python -m tool_sft.cli build-data --out-dir data/versions --pool-count 0
```

产出 `data/versions/stage2/train.jsonl` 与 `manifest.json`。本次产物：`sample_count = 2000`，
csv 顺序与课程包 `initial_train.jsonl` 一致，`sha256 = 061f8c6b416271d886d584ccdb8dcd30666bc5c48dea93220e86310d2164e442`（数据集指纹，进报告）。
调用次数分布 1 次 966 条、2 次 818 条、3 次 159 条、4 次 47 条、5 次 7 条、6 次 1 条、8 次 1 条、52 次 1 条；
候选工具数分布 1 个 530 条、2 个 407 条、3 个 427 条、4 个 422 条、5 个 95 条、6 个 48 条、7 个 32 条、8 个 39 条。
**阶段二用全部 2,000 条**：甲在阶段一复核时用 ms-swift 3.12.6 逐条编码，最长的一条恰是 `line_1339`（52 次调用），含 `<|im_end|>` 与换行共 2,014 token，低于 4,096 上限，因此不按调用次数剔除样本（原方案"剔除后 1,999 条"已作废，见 [stage1.md](stage1.md)）。`manifest.json` 仍记 `high_call_ids`，作为审计信号保留。

## 3. 开训前检查

```bash
.venv/bin/python -m tool_sft.cli preflight --config configs/stage2_lora.yaml \
  --data data/versions/stage2/train.jsonl --num-samples 3 \
  --check-swift --out outputs/preflight_stage2.json
```

抽 3 条确认三件事：system/user 拼接与 tokenizer 的生成起点一致；label 只在 assistant 段（含 `<|im_end|>` 与换行）；结束标记位置正确。`--check-swift` 会拿 ms-swift 的 `qwen2_5` 模板逐条比对全部样本的 `input_ids` 与 `labels`，不一致直接报错。

本次结果（`outputs/preflight_stage2.json`）：**2,000/2,000 条**与 ms-swift 3.12.6 的 `qwen2_5` 模板编码完全一致；最长样本为第 1339 行（`line_1339`），`2014` token，低于 4,096；抽检 3 条的 `only_assistant_supervised` 与 `ends_with_im_end` 均为 true；`template_hash = 812ceb543d487a2a05dacb37968254f156c8814ce138fa1b608c94a95099982e`，与配置里的值一致（换机器未变）。

## 4. 训练

```bash
.venv/bin/python -m tool_sft.cli train \
  --config configs/stage1_base.yaml configs/stage2_lora.yaml configs/stage3_lora.yaml \
  --dataset data/versions/stage2/train.jsonl \
  --output-dir checkpoints/stage2 --stage stage2 \
  --out outputs/swift_stage2.yaml            # 先只生成配置
.venv/bin/python -m swift.cli.main sft --config outputs/swift_stage2.yaml
```

- 超参（两阶段写死同一份）：LoRA `r=8`、`alpha=16`、`dropout=0.05`、`lr=1e-4`、3 轮、**batch 2 × 累积 8（有效批 16）**、**`max_length=2048`**、**`gradient_checkpointing=true`**、`packing=false`、`bfloat16`。
- **8G 显存预案（§9 触发）**：第一次用 `batch 4 × 累积 4 / max_length 4096` 在 RTX 4060 8G 上第 5 步 OOM——报错是 `logits.float()` 申请 4.02 GiB（`4 样本 × 1774 token × 151936 词表 × 4 字节`），当时显存采样峰值 7743 MiB。按预案改成 batch 2 × 累积 8，并按预案把 `max_length` 降到 2,048、额外打开梯度检查点；**有效批仍是 16，学习率、轮数、LoRA 配置一律不动**，两个阶段配置同步改（阶段三按同一份配置起步，只变数据）。改完重新跑 `preflight --check-swift`：2,000/2,000 仍与 ms-swift 模板一致，最长样本 2,014 token < 2,048，**没有任何样本被截断**，因此这次改动的只是显存占用与速度，不是数据或目标函数。
- `assert_same_base` 校验三份配置的 base、revision、`template_hash` 与推理设置一致；多配置时还校验阶段二、三的 `train` 段完全相同。
- 校验集用课程包自带的 `train/validation.jsonl`（200 条），`split_dataset_ratio=0`，按每轮 `eval_loss` 选点（`load_best_model_at_end`）。
- 训练配置只写 ms-swift 认识的参数；配置指纹、模板 hash、数据集、输出目录、墙钟时间与卡数落在同目录的 `outputs/swift_stage2.meta.json`。

## 5. 训练记录七项

ms-swift 把产物写在 `output_dir/v0-<时间戳>/checkpoint-<step>/`，best 检查点记在 `trainer_state.json` 的 `best_model_checkpoint`。`--adapter` 与 `infer` 都直接指 `checkpoints/stage2` 即可，程序按"检查点目录 → `trainer_state.json` → 最新 `checkpoint-*`"的顺序定位，并把最终用到的路径写进产物。

ms-swift 的 `logging.jsonl` 不记显存，需要另起一条采样（`--gpu-mem-log` 读它，单位 MiB）：

```bash
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 5 > outputs/gpu_mem_stage2.log &
```

```bash
.venv/bin/python -m tool_sft.cli ledger --config configs/stage2_lora.yaml \
  --dataset data/versions/stage2/train.jsonl \
  --adapter checkpoints/stage2 --model-dir "$HF_HOME/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987" \
  --meta outputs/swift_stage2.meta.json --gpu-mem-log outputs/gpu_mem_stage2.log --stage stage2 \
  --out outputs/ledger_stage2.json
```

七项来源：训练目标与轮数取配置快照；参与 loss 的 token 范围由 `loss_scale` 与 label 掩码确定；可训练参数比例由 adapter 与 Base 的 safetensors 头数出来（不加载权重）；数据规模取 jsonl 条数；算力开销取 `train` 写进 `.meta.json` 的墙钟时间 × 卡数；有效训练 token 数按 `formatting.encode_supervised` 的 label 掩码逐条统计。`missing_fields` 会在 `.md` 里标出还没填上的项。

## 6. dev 判分与错例回查

```bash
.venv/bin/python -m tool_sft.cli infer --config configs/stage2_lora.yaml --split dev \
  --adapter checkpoints/stage2 --out outputs/pred_stage2_dev.jsonl
.venv/bin/python -m tool_sft.cli evaluate --config configs/eval.yaml --split dev \
  --pred outputs/pred_stage2_dev.jsonl --out outputs/metrics_stage2_dev.json
.venv/bin/python scripts/review_stage2.py --dataset data/versions/stage2/train.jsonl
```

- 推理与阶段一完全相同：同一 `prompt_hash`、贪心、batch 8、最多 512 新 token、`guided` 提示；只额外挂 `--adapter`。`infer` 会把 `adapter` 写进 `pred_stage2_dev.meta.json`，`review_stage2.py` 用它确认"确实用的是微调权重"：
  - 预测是 `--mock`、`--constrained`，或提示方式不是 `guided`，直接报错；
  - 配置指纹与当前 `configs/stage2_lora.yaml` 不一致也报错。
- 判分分母是剔除 quick100 后的 400 题，与阶段一同口径。
- `review_stage2.py` 默认按五类错误各取 2 条（10 条）导出到 `outputs/handoff_stage2/cases.jsonl` 与 `cases.md`，每条错例在阶段二训练集里检索同构样本并给出原因假设：
  - 同构判据：工具名对齐（去前缀、小写）后集合有交集；再按"候选工具数 × 参考调用数相同"加分，参数键集合一致度作次级排序。
  - 假设判定：无同构样本 → **数据未覆盖**；同归一化 query 但标签调用不同 → **标签冲突**；有同构样本且标签一致 → **训练不足**。
  - 这三个假设只是排序用的提示，最终归因由人判断并写进 `verification.json` 的 `verdicts_reviewed`。

## 7. 冒烟验证（无数据包也能做）

课程数据包到位前，用 3 条自造样本（`.cache/stub_pkg`，不入库）把整条链路走了一遍，验证的是代码与依赖，不是实验结果：

| 环节 | 结果 |
|---|---|
| `build-data` | stage2 写出 2 条以上样本、`manifest.json` 字段齐全（stub 只有 3 条初始样本） |
| `preflight --check-swift` | 抽 3 条与 ms-swift 的 `qwen2_5` 模板逐条比对 `input_ids`/`labels`，3/3 一致，`template_hash` 与配置相同 |
| `ms-swift sft`（CPU、LoRA r=8、1 轮、max_length 256） | 跑通，产出 `v0-<时间戳>/checkpoint-2/adapter_model.safetensors`、`logging.jsonl`、`trainer_state.json` |
| `ledger` | 数出可训练参数 4,399,104、总参数 498,431,872（0.88%），有效 token 按 label 掩码统计，`--adapter` 自动定位到 best 检查点 |

冒烟只用了 CPU（本机沙箱里看不到 `/dev/nvidia*`），真实训练需在带 GPU 的终端跑上面的命令。`torch_dtype: bfloat16` 在无 GPU 时报 `Your setup doesn't support bf16/gpu`，所以正式训练必须在有 CUDA 的环境执行；改成 float32 在 CPU 训会改动冻结配置，不作为主结果。CPU 上 8 条 dev 推理耗时约 69 秒，可作兜底但很慢。上述 `outputs/` 与 `checkpoints/` 产物都已删除，不入库。

## 8. 训练结果

训练在 RTX 4060 Laptop 8 GB 上跑完：`v0-20261231-185629`，375 步（每轮 125 步），墙钟 1,085.5 秒（约 18 分钟）。

| 记录项（作业要求） | 值 | 来源 |
|---|---|---|
| 训练目标 | lora（r=8、α=16、dropout 0.05） | 配置快照 |
| 参与 loss 的 token 范围 | 仅 assistant 段（prompt label=-100），含 <|im_end|> 与换行；loss_scale=default | 模板与 label 掩码，preflight 全量核对 |
| 可训练参数比例 | 4,399,104 / 498,431,872 = **0.8826%** | adapter 与 Base 的 safetensors 张量数 |
| 数据规模 | 2000 条（`sha256=061f8c6b416271d8…`），`packing=false` | stage2 版本 |
| 训练轮数 | 3 | 配置 |
| 算力开销 | **0.3015 GPU 时**（1 卡 × 1,085.5 秒），显存峰值 7.489 GiB（`nvidia-smi` 5 秒采样 218 个点，峰值 7669 MiB） | `swift_stage2.meta.json` + `gpu_mem_stage2.log` |
| 有效训练 token 数 | **255,030**（单轮 85,010 × 3 轮；每轮另含提示 token 757,773） | label != -100 逐条统计 |

> 分工文档 §3.4 原估“约 3.6M 监督 token”偏高：按 label 掩码实测单轮只有 85,010 个监督 token（平均 42.5 token/条），三轮共 255,030；每轮总 token（含提示）约 842,783。**注意这说明按 4,096 长度上限估算的开销会高估 14 倍**，报告里用实测值。

训练曲线（`checkpoints/stage2/v0-20261231-185629/logging.jsonl`，76 条训练记录 + 3 次评估）：

| 指标 | 值 |
|---|---|
| 首步 loss / 末步 loss | 1.052 → 0.219 |
| 梯度范数（首 / 末 / 最大值） | 4.04 / 0.54 / 4.04 |
| token 准确率（首 / 末） | 0.835 → 0.968 |
| 验证集 eval_loss（轮 1 / 2 / 3） | 0.3029 / **0.2979** / 0.2998 |
| 验证集 eval_token_acc（轮 1 / 2 / 3） | 0.9552 / 0.9568 / 0.9569 |

`load_best_model_at_end` 选到 **`checkpoint-250`（第 2 轮末，eval_loss 0.2979）**，第 3 轮略升 0.0019，说明 3 轮已接近这个数据规模的上限——这就是后面“数据不足”这一判断的训练侧证据。阶段二 dev 推理一律用这个 best 检查点（`--adapter checkpoints/stage2` 自动定位到它）。

## 9. 结果与交接

三阶段结果表在本节填写：阶段二 dev 的总体/分类准确率与五类错误计数，以及 10 条错例的回查结论。

交接给丙的材料：

| 交接物 | 位置 |
|---|---|
| 阶段二预测与判分明细 | `outputs/pred_stage2_dev.jsonl`、`outputs/metrics_stage2_dev.json` |
| 10 条错例 + 同构训练样本 | `outputs/handoff_stage2/cases.jsonl`、`cases.md` |
| 训练配置快照与指纹 | `outputs/swift_stage2.yaml`、`swift_stage2.meta.json` |
| 训练记录七项 | `outputs/ledger_stage2.json`、`ledger_stage2.md` |
| 阶段二数据版本 | `data/versions/stage2/train.jsonl`、`manifest.json` |

评审要点：阶段二与阶段三的脚本、提示、判分必须逐字相同，差异只允许出现在数据集与是否加载 adapter 上；`config_fingerprint` 只在 `build` 段不同时应视为"改了数据"以外的漂移，需要回滚重训。
