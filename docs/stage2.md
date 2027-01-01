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

> **主结果口径（已定为 GPU 那份）**：阶段二 dev 预测最终采用 GPU 上跑出的 `outputs/pred_stage2_dev_gpu.jsonl`（与阶段一同环境），CPU 上那份 `outputs/pred_stage2_dev.jsonl` 作为复跑核对，两者一致率见 §9.6。下文的表与数字都按 GPU 口径。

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

## 9. 阶段二诊断集结果

推理用 `--adapter checkpoints/stage2`（自动落到 best `checkpoint-250`），`guided` 提示、贪心、batch 8、512 新 token，与阶段一逐字相同；`pred_stage2_dev.meta.json` 里记了 `adapter`、`prompt_hash`、`template_hash`、`config_fingerprint=fd7b2c439da6`。500 题全跑（`--split dev` 不剔除 quick100 的预测只作核对），**正式分母 400 题**（剔除 quick100 的一百题）。

| 题型 | 阶段二 | 阶段一 Base | 变化 |
|---|---|---|---|
| Simple | 63/140（45.00%） | 65/140（46.43%） | −2 |
| Multiple | **38/60（63.33%）** | 5/60（8.33%） | **+33** |
| Parallel | 16/60（26.67%） | 35/60（58.33%） | **−19** |
| Parallel Multiple | 8/60（13.33%） | 8/60（13.33%） | 0 |
| Irrelevance | 0/80（0.00%） | 0/80（0.00%） | 0 |
| **合计** | **125/400（31.25%）** | 113/400（28.25%） | **+12（+3.0 个百分点）** |

五类错误计数（400 题，每题一个主类）：

| | format | wrong_invocation | tool | count | param | correct |
|---|---|---|---|---|---|---|
| 阶段二 | 114（28.50%） | 53（全为过调用） | 8 | 15 | 85 | 125 |
| 阶段一 Base | 111（27.75%） | 30 | 55 | 25 | 66 | 113 |

### 9.1 三个可直接写进报告的结论

**（1）SFT 治好了“以 `{` 开头”的格式病，但格式失败率几乎没动（27.75% → 28.50%）——因为换成了另一种病。**
阶段一 Base 的 111 个格式失败里有 85 题是输出单个对象没包在数组里；阶段二这 85 题基本治好了，但 114 个格式失败里 **110 个**（96.5%）是同一处新写法问题（见下）。

**（2）“`arguments` 写成 JSON Schema 包装”是阶段二最大的单一失败模式：195 题（48.75%）命中，且全部判错。**
模型会输出

```json
[{"name":"calculate_triangle_area","arguments":{"type":"dict","properties":{"base":10,"height":5,"unit":"units"}}}]
```

而不是 `{"arguments":{"base":10,"height":5,"unit":"units"}}`。答案值其实都对，但多了一层包装、多一个右花括号，于是数组永远不闭合，模型会一路续写到 512 token 上限（本轮 400 题里 139 题以 `length` 停止）。这 195 题的错误类别分布是：format 110、param 52、wrong_invocation 24、tool 5、count 4。

**根因在数据，不在训练**：`scripts/review_stage2.py` 的 `schema_profile` 把两侧写法量化得很清楚——

| | 工具定义条数 | `parameters` 写法 | 出现的类型名 |
|---|---|---|---|
| 阶段二训练集 | 5,612 | **全部平铺参数字典**（`{"ticker": {"type": "str", ...}}`），0 条带 `properties` | `str` / `int` / `List[float]` / `bool, optional` … |
| 诊断集 dev | 787 | **全部 JSON Schema 包装**（`{"type": "dict", "properties": {...}, "required": [...]}`），787 条带 `properties` | `string` / `integer` / `array` / `boolean` … |

训练语料（xLAM）与评测题（BFCL）工具定义的写法**完全不相交**，模型只学过平铺写法，见到 `properties` 就把整段 schema 抄进 `arguments`。

**（3）选工具能力大幅提升，但拒答能力彻底为零、并行场景退化。**

- Multiple 从 5/60 涨到 **38/60**，`tool` 错误从 55 降到 **8**——SFT 让模型真的按工具描述挑工具，尽管训练集的工具短名与 dev 只重合 **22/458**（4.8%）。
- Irrelevance **0/80**（53 题过调用 + 27 题格式失败）：训练集 2,000 条里 **0 条**空调用目标，模型没学过“无工具可用就不调”，见无解请求一律硬调。
- Parallel 从 35/60 退到 16/60，`parallel_34`、`parallel_104` 这类“同一工具要调多次”的题被合并成一次调用；训练集里同名工具重复调用的样本只有 401/2,000，且工具域和 dev 不重合。

### 9.2 量化诊断：这个 31.25% 由什么构成

`scripts/analyze_stage2_errors.py`（只读已落盘的预测与判分，不加载模型）把这些数字复算到 `outputs/analysis_stage2_dev.json`：

| 诊断量 | 值 |
|---|---|
| 正式分母 | 400 题 |
| 基线正确 | 125/400（31.25%） |
| 可解析输出 | 286 题，**其中整题正确 43.7%** |
| 被 `properties` 包装污染 | **195 题（48.75%）**，195 题判错（全错） |
| 包装题占格式失败的比例 | 96.5% |
| 包装题的错误构成 | format 109、param 56、wrong_invocation 24、tool 4、count 4 |
| 只去掉一层包装、其余规则不变的重判 | 154/400（**38.50%**），param 错 85 → 56 |
| 上限估算（坏输出里抠调用 + 去包装） | 193/400（**48.2%**），从格式失败里抠出 108 条 |

第三、四行回答了“为什么 31.25% 不能直接当成能力读数”：可解析部分已经有 44% 整题正确；把一处写法错配去掉（第 7 行），分数就到 39.8%；连同坏输出一起修好（第 8 行，**估算**）约 48%。第 8 行会把原本被 format 掩盖的 count（15 → 49）和 wrong_invocation（53 → 79）暴露出来，所以只能当上限，不作为结果引用。

另一个对照：用 Base（不加载 adapter）重跑这 10 条错例，**10 条里 0 条出现包装**（Base 的失败是“以 `{` 开头”或乱续写，其中 4 条其实答对）。包装是 SFT 把输出逼进 JSON 之后才系统出现的，属于分布错配，不是实现 bug。

### 9.3 数据侧成因 vs 本次处理偏离（写“局限”时用）

**来自发放包本身（不是我们的处理造成的）**：

- 工具定义写法错配：原始 `train/initial_train.jsonl` 5,612 个工具定义 0 条带 `properties`、类型名是 `str`/`int`/`List[float]`；`benchmark/dev_questions.jsonl` 787/787 是 `{"type":"dict","properties":...}`、类型名是 `string`/`integer`/`array`；`extension_pool` 162,553 个定义里只有 19 条带 `properties`。管线一字节没改。
- 训练集 0 条空调用目标（初始集 2,000 条、扩展池 57,758 条都是 0）→ Irrelevance 0/80。
- 工具短名重合 22/458（4.8%）→ 无法靠记忆，只能靠描述泛化。

**来自本次处理（要写进局限）**：

- 为适配 8G 显存按预案改了 batch 2 × 累积 8、`max_length=2048`、开梯度检查点；有效批与学习率不变、2,000/2,000 重比 ms-swift 模板一致、无截断，但毕竟偏离最初设置，不能把差异全归给数据。
- 阶段二 dev 推理在 CPU 上跑（bf16、`dtype=auto`），阶段一在 GPU 上跑；逐题一致率未核对（可选补跑）。
- preflight 只查了编码与模板，没有比对 train/dev 的工具定义写法，所以这个写法错配是训完之后才发现的。

### 9.4 10 条错例回查（`outputs/handoff_stage2/`）

`scripts/review_stage2.py` 默认按五类各取 2 条，`cases.jsonl` / `cases.md` 里有每条错例的原文、判分依据和同构训练样本检索；人工判定写在 `verdicts.json`，`verification.json` 记录 `verdicts_reviewed: true`。

| 错例 | 类别 | 现象 | 回查结论 |
|---|---|---|---|
| `simple_36`、`simple_25` | format | `arguments` 写成 schema 包装 → 数组不闭合，续写到 512 token | 数据未覆盖（写法错配） |
| `simple_0`、`simple_26` | param | 同样带包装，值其实对（多一个 `properties` 外壳） | 数据未覆盖（写法错配） |
| `parallel_104` | count | 带包装，且该调两次只调一次 | 数据未覆盖（写法错配 + 并行合并） |
| `multiple_71` | tool | 选错工具且带包装 | 数据未覆盖 |
| `parallel_multiple_29` | tool | 第一步调用带包装，第二步虚构了不在候选里的 `briefs.display_cases` | 数据未覆盖（写法错配 + 多调） |
| `irrelevance_0`、`irrelevance_5` | wrong_invocation | 参考是 `[]`，模型照常调用（参数没带包装，问题纯在“该不该调”） | 数据未覆盖（无空调用样本） |
| `parallel_34` | count | 该调两次只调一次，格式完全正确 | **训练不足**（有 401 条并行样本，但该工具域没覆盖） |

10 条里有 9 条判“数据未覆盖”、1 条“训练不足”，**没有一条是标签冲突**：训练集 2,000 条的 query 与 dev 无重合（甲在阶段一已核），所以 `identical_query` 全为 false，`label_conflict` 全为 false。这 10 条里 **7 条带 `properties` 包装**（simple_25/36、simple_0/26、multiple_71、parallel_multiple_29、parallel_104），2 条是纯过调用（irrelevance_0/5），1 条是并行合并（parallel_34）。

### 9.5 交接给丙（阶段三假设与依据）

| 假设 | 依据（可回查） | 操作建议 | 预期指标 |
|---|---|---|---|
| **H5（新增，优先级最高）** 工具定义写法错配：训练是平铺参数字典，评测是 JSON Schema 包装 | 训练 5,612/5,612 平铺、dev 787/787 带 `properties`；195/195 带包装的题全错，占格式失败的 96.5% | 把训练样本 **user 段里的 `parameters` 改写成评测风格**（`{"type":"dict","properties":{...},"required":[...]}`，类型名换成 `string/integer/array/boolean`），**assistant 目标不动**；或两种写法各半混合 | 格式失败率 28.50% → 预期显著下降；param 错（85 题中 52 题带包装）同步下降 |
| **H1（原方案，成立）** 缺“无工具可用”样本 | 训练 0 条空调用；Irrelevance 0/80，53 题过调用 | 删唯一正确工具、标签置 `[]`，12%（约 263 条） | Irrelevance 分项上升 |
| **H2（原方案，成立）** 命名空间写法 | 训练 0% 带前缀，dev 52.4%；`parallel_multiple_67` 出现 `math_roots.cubic` vs `math.roots.cubic` | 用 dev 真实前缀集合按 0.5 概率加前缀，同步改目标 | tool 错进一步下降（现已只剩 6 题） |
| **H3（原方案，注意）** 并行/多工具 | Parallel 35/60 → 16/60，`parallel_34/104` 被合并；同名工具重复调用样本 401/2,000 但工具域不重合 | 按候选工具数 × 调用数补样时，**优先补“同一工具多次调用且参数不同”的样本** | count 错（15 题）下降，Parallel 题型回升 |

建议丙先做 H5（改动最小、预期收益最大），再做 H1，H2/H3 视时间；每改一条都要用 `schema_profile` 复核改写后的写法分布。

### 9.6 CPU / GPU 复跑一致性（`outputs/compare_cpu_vs_gpu.json`）

阶段二 dev 的预测先在 CPU（bf16、`dtype=auto`）跑了 500 题、后又在 GPU（同配置、同 `--adapter`、同 `prompt_hash`）复跑了一遍，用 `scripts/compare_predictions.py` 逐题比对：

| 项 | 一致 | 说明 |
|---|---|---|
| sidecar 口径（`prompt_hash`/`template_hash`/`config_fingerprint`/`adapter`/`split`） | ✅ 全部一致 | 不一致会直接报错，比对才有意义 |
| 题数 / id 集合 | 500 / 500 | 无缺题、无重复 |
| `raw_output` 逐字相同 | **419/500（83.8%）** | 81 题文本不同；其中两边都格式失败 33 题、两边都可解析 27 题、一边失败一边可解析 21 题 |
| `parse_status` 一致 | 479/500（95.8%） | |
| `calls` 一致 | 452/500（90.4%） | |
| `finish_reason` 一致 | 478/500（95.6%） | |
| **整题判定（correct）一致** | **386/400（96.5%）** | 14 题翻转：CPU 对→GPU 错 7、CPU 错→GPU 对 7，**净效应 0** |
| `error_type` 一致 | 372/400（93.0%） | |
| **总体准确率** | **两边都是 125/400（31.25%）** | 格式失败率 28.75%（CPU）/ 28.50%（GPU） |

结论：**结论级数字稳健，单题判定有 ±14 题（±3.5 个百分点）的抖动**。原因是 bf16 在两种后端上的数值累加顺序不同，514 token 的贪心链一旦某一 token 分叉就会滚雪球（81 个分歧里有 33 个是本来就要失败的长循环输出）。这也直接印证了“0.5B 小模型方差大、单次结果不宜过度解读”这条局限——报告主结果采用 GPU 那份（与阶段一同环境），CPU 那份作为复跑核对，两者总体分数完全一致。

## 10. 结果与交接

交接给丙的材料：

| 交接物 | 位置 |
|---|---|
| 阶段二预测与判分明细 | `outputs/pred_stage2_dev.jsonl`、`outputs/metrics_stage2_dev.json` |
| 10 条错例 + 同构训练样本 | `outputs/handoff_stage2/cases.jsonl`、`cases.md` |
| 训练配置快照与指纹 | `outputs/swift_stage2.yaml`、`swift_stage2.meta.json` |
| 训练记录七项 | `outputs/ledger_stage2.json`、`ledger_stage2.md` |
| 阶段二数据版本 | `data/versions/stage2/train.jsonl`、`manifest.json` |

评审要点：阶段二与阶段三的脚本、提示、判分必须逐字相同，差异只允许出现在数据集与是否加载 adapter 上；`config_fingerprint` 只在 `build` 段不同时应视为"改了数据"以外的漂移，需要回滚重训。

## 11. 续做指引（2026-12-31 状态存档）

**乙部分必做已完成**：阶段二数据版本、训练环境、preflight、LoRA 训练、训练记录七项、dev 判分、10 条错例回查、文档与代码。工作树干净，全部提交在本地分支 `feat/stage2-sft`（未 push、未合并 `main`）。

### 产物地图（均在本机，不入库）

| 路径 | 内容 |
|---|---|
| `作业二_学生发放包-1/` | 课程数据包（已 gitignore） |
| `data/versions/stage2/train.jsonl` + `manifest.json` | 阶段二数据 2,000 条，`sha256=061f8c6b…e442` |
| `outputs/preflight_stage2.json` | 开训前检查（2,000/2,000 与 ms-swift 一致） |
| `outputs/swift_stage2.yaml` + `.meta.json` | 训练配置与 sidecar（墙钟 1085.5 s、1 卡） |
| `outputs/gpu_mem_stage2.log` | `nvidia-smi` 采样，峰值 7669 MiB |
| `outputs/ledger_stage2.json` + `.md` | 训练记录七项 |
| `outputs/pred_stage2_dev.jsonl` + `.meta.json` | 阶段二 dev 预测 500 条（CPU bf16 推理，best `checkpoint-250`） |
| `outputs/metrics_stage2_dev.json` + `.attribution.json` | 400 题判分与错例统计 |
| `outputs/handoff_stage2/cases.{jsonl,md}`、`verdicts.json`、`verification.json` | 10 条错例、人工判定、会话汇总 |
| `checkpoints/stage2/v0-20261231-185629/` | 训练产物（best `checkpoint-250`） |
| `.cache/hf/` | Qwen2.5-0.5B 离线权重（954 MB） |
| `.venv/` | 训练环境（torch 2.14.1+cu126 / transformers 4.57.6 / peft 0.18.1 / ms-swift 3.12.6） |

### 复现环境变量

```bash
export HF_HOME="$PWD/.cache/hf" TOOL_SFT_DATA_DIR="$PWD/作业二_学生发放包-1" HF_HUB_OFFLINE=1
```

### 下次继续时的待办

1. （可选，消除疑点）在 GPU 终端复跑阶段二 dev 推理，与已有 CPU bf16 结果做逐题比对，写一致率：
   ```bash
   python -m tool_sft.cli infer --config configs/stage2_lora.yaml --split dev \
     --adapter checkpoints/stage2 --out outputs/pred_stage2_dev_gpu.jsonl
   python -m tool_sft.cli evaluate --config configs/eval.yaml --split dev \
     --pred outputs/pred_stage2_dev_gpu.jsonl --out outputs/metrics_stage2_dev_gpu.json
   python scripts/compare_predictions.py --left outputs/pred_stage2_dev.jsonl \
     --right outputs/pred_stage2_dev_gpu.jsonl \
     --metrics-left outputs/metrics_stage2_dev.json --metrics-right outputs/metrics_stage2_dev_gpu.json
   ```
   `compare_predictions.py` 先比对两份 sidecar 的 `prompt_hash`/`template_hash`/`config_fingerprint`/`adapter`（不一致直接报，因为口径不同时比对无意义），再给 `raw_output`、`parse_status`、`calls`、`finish_reason` 的逐题一致率，以及（给了 metrics 时）`correct` 与 `error_type` 的一致率；差异样例存 `outputs/compare_cpu_vs_gpu.differences.jsonl`。自比对与该脚本的逻辑已有单测覆盖。
2. 把“数据侧成因 vs 本次处理偏离”的定性说明补进报告“局限”（结论：写法错配、0 条空调用、工具名重合 22/458 都来自发放包本身，Base 复跑 10 条里 0 条出现包装；本次处理引入的偏离只有显存预案改动、CPU 推理、preflight 未比对工具定义写法）。
3. **统稿**：把 `甲_阶段一报告初稿.md`、`乙_阶段二报告初稿.md`、丙的阶段三草稿合成 6–8 页，按分工 §8.8 的页数分配与“分工表 / AI 使用说明”合并。
4. **终评 test**：等丙的阶段三数据与方案冻结后，三个模型（Base、stage2、stage3）在 test 750 条各跑一次，乙只跑 stage2 那一份；`test` 只跑一次，`infer` 有硬断言阻止在 test 上做调试。
5. 交钱前检查：`git status` 干净、`outputs/` 与 `checkpoints/` 未入库、数据包未入库。

### 本地提交历史

`237ed70`（框架）→ `b0a999d`（方案对齐）→ `30cc3d5`（甲阶段一）→ `fa39808`（ledger 接 CLI + 回查脚本 + 文档）→ `4bfb84a`（真实 stage2 版本与 preflight）→ `2a20c61`（8G 显存预案）→ `694a780`（best 检查点与 token 按轮计）→ `9a094f5`（训练结果 + 报告初稿）→ `32ad3b0`（dev 判分与错例回查结论）→ `4bba1a8`（README）。
