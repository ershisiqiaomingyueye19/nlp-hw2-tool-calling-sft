# Qwen2.5-0.5B 工具调用微调（tool-sft）

面向 NLP 课程作业二的可复现实验脚手架：在 `Qwen/Qwen2.5-0.5B` Base 上完成**三阶段**实验——

1. 阶段一：在诊断集上评测原始 Base，定位格式、工具选择、调用次数与参数四类短板；
2. 阶段二：用 2,000 条初始数据做首次 SFT，对照错例与训练样本，定位数据问题；
3. 阶段三：围绕明确假设调整数据（H1 负样本、命名空间、分层补样、难例挖掘）后重训，并在最终测试集上统一对照。

本仓库把**数据、训练、评测**拆成三条独立可测的线，评测器先写单测再跑实验。

> 重要事实：评测集里 20% 是空答案（无适用工具）。如果只看总体准确率，一个“永远返回 `[]`”的模型也能拿到 20%。因此本项目的判分必须同时看 Irrelevance 与“该调未调”，并按五桶归因。

---

## 1. 任务事实与方案前提

| 观察 | 数字 | 影响 |
|---|---|---|
| 训练集空调用 | 2,000 条中 0 条；扩展池 57,758 条中 0 条 | 模型没学过“无工具可用” |
| 评测空答案 | dev 100/500、test 150/750（20%） | 必须合成负样本 |
| 候选工具数 | 训练中位 3；dev 68% 只有 1 个候选 | 训练/评测分布错配 |
| 命名空间 | 训练 0 个带前缀；dev 502/1000 带前缀 | 名称对齐必须单列规则 |
| 调用次数 | 训练 1–8，含 1 条 52 次异常 | 异常样本要单独处理 |
| 参数类型 | str / int / list / float / bool / dict | 判分必须保留 JSON 类型 |

数据审计脚本会把这些数字重新算一遍，输出 `audit.json` / `audit.md`，作为报告“数据处理与统计”一节的素材。

## 2. 目录结构

```
assignment2-tool-calling-sft/
├── configs/
│   ├── data.yaml              # 审计与数据构造参数
│   ├── stage1_base.yaml       # Base 推理：固定贪心
│   ├── stage2_lora.yaml       # 首次 SFT
│   ├── stage3_lora.yaml       # 改数据后重训（同 base、同超参）
│   └── eval.yaml              # 名称别名、类型容差
├── data/.gitkeep              # 课程数据包放这里，不入库
├── docs/
│   ├── architecture.md        # 三阶段流程与设计选择
│   ├── data_contracts.md      # 样本/预测/判分对象字段
│   ├── evaluation_rules.md    # 七类解析边界、五桶口径、匹配算法
│   └── division_of_work.md    # A 数据 / B 训练 / C 评测
├── src/tool_sft/
│   ├── schemas.py             # 数据契约与类别/桶定义
│   ├── config.py              # 配置合并与指纹
│   ├── cli.py                 # audit/build-data/preflight/train/infer/evaluate
│   ├── data/
│   │   ├── io.py              # JSONL/CSV、消息拆解、benchmark 加载
│   │   ├── prompt.py          # system/user 提示拼接
│   │   ├── audit.py           # 缺陷清单 + 分层统计 + 泄漏检查
│   │   └── build.py           # H1 负样本、命名空间、函数掩码、难例、版本落盘
│   ├── train/
│   │   ├── formatting.py      # ChatML、只对 assistant 计 loss、EOS 断言
│   │   ├── sft.py             # ms-swift 配置生成与同起点断言
│   │   └── ledger.py          # 七项训练台账
│   ├── inference/generate.py  # 固定贪心推理 / Mock
│   ├── eval/
│   │   ├── parser.py          # 七类边界解析器
│   │   ├── matcher.py         # 名称对齐 + 参数等价 + 二分图匹配
│   │   ├── scorer.py          # 五桶判分与分类指标
│   │   └── attribution.py     # 错例归因与训练集同构提示
│   └── utils/
├── scripts/                   # 审计/判分的薄封装
├── tests/                     # 38 个单元测试
├── .github/workflows/ci.yml
├── pyproject.toml
├── requirements.txt
├── requirements-train.txt
├── .env.example
└── LICENSE
```

## 3. 快速开始

要求 Python 3.10+。核心判分逻辑不依赖 GPU。

```bash
cd assignment2-tool-calling-sft
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -e ".[dev]"

# 1) 数据路径解析优先级（三选一即可）：
#    a. 每条命令加 --data-dir <path>（推荐，显式）
#    b. 设置环境变量 TOOL_SFT_DATA_DIR=<path>
#    c. 把课程数据包放到 data/student_package
#    三者都不满足时，自动回退到项目上一级的 ../ziranyuyanchuli/2/作业二_学生发放包-1
#    目录结构见 data/.gitkeep

# 2) 数据审计（全量约几十秒）
python -m tool_sft.cli audit --config configs/data.yaml --out outputs/audit

# 3) 构造阶段二/阶段三数据版本
python -m tool_sft.cli build-data --config configs/data.yaml \
  --out-dir data/versions --pool-count 1000

# 4) 用 Mock 跑通推理 + 判分（不加载模型）
python -m tool_sft.cli infer --config configs/stage1_base.yaml \
  --split dev --mock --out outputs/pred_mock.jsonl
python -m tool_sft.cli evaluate --config configs/eval.yaml \
  --pred outputs/pred_mock.jsonl --out outputs/metrics_mock.json

# 5) 单元测试
pytest
```

Mock 会在 dev 上得到 **20% 总体准确率、Irrelevance 100%** 的结果——这正好说明“全返回 `[]` 也能刷高单指标”，所以报告必须分桶。

### 使用真实数据包（不复制 117MB）

```bash
# PowerShell：设环境变量
$env:TOOL_SFT_DATA_DIR="..\ziranyuyanchuli\2\作业二_学生发放包-1"
python -m tool_sft.cli audit --config configs/data.yaml --out outputs/audit

# 或每条命令加 --data-dir（显式，优先于环境变量）
python -m tool_sft.cli audit --config configs/data.yaml \
  --data-dir "..\ziranyuyanchuli\2\作业二_学生发放包-1" --out outputs/audit
```

> `audit`、`build-data`、`infer`、`evaluate` 都支持 `--data-dir`。不传时按「config.data.root（存在时）→ 环境变量 → 项目上级发放包回退路径」解析，因此默认参数可直接跑通而不会崩溃。

## 4. 三阶段流程

### 阶段一：Base 评测

```bash
python -m tool_sft.cli infer --config configs/stage1_base.yaml \
  --split dev --model Qwen/Qwen2.5-0.5B --out outputs/stage1_dev.jsonl
python -m tool_sft.cli evaluate --config configs/eval.yaml \
  --split dev --pred outputs/stage1_dev.jsonl --out outputs/stage1_dev_metrics.json
```

- 主对照**固定贪心**（`do_sample=false`）；采样结果只能单列。
- Base 可能续写、夹解释、输出残缺 JSON；解析器七类边界决定“格式失败率”，这是阶段一最重要的单一指标。
- 若采用补全式/少样本提示，必须在报告中说明；`data/prompt.py` 提供 `build_few_shot_messages`。

### 阶段二：首次 SFT

```bash
# 开训前抽检编码后的 token 序列
python -m tool_sft.cli preflight --config configs/stage2_lora.yaml \
  --data data/versions/stage2/train.jsonl --num-samples 3 \
  --out outputs/preflight_stage2.json

# 生成 ms-swift 配置（默认只打印命令；加 --execute 真跑）
python -m tool_sft.cli train \
  --config configs/stage2_lora.yaml \
  --dataset data/versions/stage2/train.jsonl \
  --output-dir checkpoints/stage2 --stage stage2 \
  --out outputs/swift_stage2.json
```

- 只对 assistant 段算 loss，prompt 段 label=`-100`；`preflight` 会断言监督范围与 `<|im_end|>` 位置。
- 阶段二与阶段三必须从**同一原始 Base** 起步：`assert_same_base` 会检查 `model.base` 与 `revision`。
- 训练台账七项由 `train/ledger.py` 落盘：训练目标、loss 范围、可训练参数比例、数据规模、轮数、算力、有效 token 数。

### 阶段三：改数据重训

```bash
python -m tool_sft.cli build-data --config configs/data.yaml \
  --out-dir data/versions --pool-count 2000
# 产出 data/versions/stage3/stage3.jsonl 与 manifest.json

python -m tool_sft.cli train \
  --config configs/stage2_lora.yaml configs/stage3_lora.yaml \
  --dataset data/versions/stage3/stage3.jsonl \
  --output-dir checkpoints/stage3 --stage stage3 \
  --out outputs/swift_stage3.json --execute
```

阶段三的数据改动（由 A 线填写假设与依据）：

- H1 负样本：取正常样本，删掉唯一正确工具，标签置 `[]`，比例 10–15%；
- 命名空间：按概率给工具名加真实前缀，同时同步 assistant 目标；
- 函数掩码：可选消融项，遮蔽函数名迫使模型依赖描述；
- 分层补样：按“候选工具数 × 调用次数”从扩展池补，避开重复 query 与训练集重合样本；
- 难例挖掘：只补“工具选错”和“调用次数错”两桶。

## 5. 判分口径（必须先看）

完整规则见 [docs/evaluation_rules.md](docs/evaluation_rules.md)。

### 5.1 解析七条边界

| 情况 | 正确行为 | 实现 |
|---|---|---|
| 前导空白 | 允许 | 跳过空白 |
| 数组已闭合 | 可早停 | 深度归零即截断 |
| 前置解释文字 | 不强行提取 | 首个非空字符不是 `[` → 失败 |
| 代码块包裹 | 不提取 | 以 ``` 开头 → 失败 |
| 缺右括号 | 不自动补全 | 未闭合 → 失败 |
| 首个 `]` 就停 | 不允许 | 按括号深度扫描，跳过字符串 |
| 未输出完整数组 | 格式失败计入总题数 | 计入分母 |

### 5.2 五桶与优先级

```text
格式 > 误调用/过拒 > 工具 > 次数 > 参数
```

| 桶 | 判定 |
|---|---|
| `format` | 没有完整、合法的 JSON 数组 |
| `wrong_invocation` | Irrelevance 该空未空；或该调未调 |
| `tool` | 名称对齐后仍不匹配（含命名空间/别名的剩余差异） |
| `count` | 并行漏调、多调、重复调用合并 |
| `param` | 键缺失、值不等价、类型不符 |
| `correct` | 全部匹配 |

- 名称对齐：自动去命名空间前缀，大小写无关；额外别名写在 `configs/eval.yaml`。
- 参数：参考答案里的列表是**可接受值集合**，不是“必须传列表”；比较保留 JSON 类型（`true` ≠ `1`，`"5"` ≠ `5`）。
- 多调用：二分图最大匹配（Kuhn），顺序无关、重复调用逐一匹配。
- `[]` 只在“确实无适用工具”时算对；空输出与解析失败都不算正确的无需调用。

### 5.3 诊断集与测试集

- 错误分析、改数据、调超参只在诊断集（dev）上做。
- `quick100_ids.csv` 是调试抽样，正式统计要剔除，避免同一批样本算两遍。
- 方案冻结后，才对最终测试集跑一次三阶段对照，结果只报不改。

## 6. 数据构造的关键细节

- **H1 负样本**：与 Hammer（ICLR 2025）同源；每条负样本用规则复核“被删掉的正确工具确实不在候选里”，有 LLM 时可加语义复核。
- **难度分层**：剩余工具与 query 有词面重叠 → `partial`（部分相关但不够用，更难）；完全无重叠 → `unrelated`。
- **比例**：默认 12%，范围 10–15%。低于 5% 学不会，高于 20% 会推高“该调不调”。
- **必须同时看两个指标**：Irrelevance 准确率与“该调未调”比例，否则“一律返回 `[]`”也能刷分。
- **命名空间**：训练时加真实前缀是提升能力；评测时去前缀只是判分规则，必须单列。
- **函数掩码**：作为消融项，默认关闭；开启后工具名与目标名同步替换，保证自洽。

每个数据版本都写 `manifest.json`：版本号、变更说明、样本数、调用/工具数分布、负样本数、SHA-256。

## 7. 输出物

| 路径 | 内容 |
|---|---|
| `outputs/audit/audit.json` / `audit.md` | 缺陷清单、分层统计、泄漏检查 |
| `data/versions/stage2/train.jsonl` + `manifest.json` | 阶段二数据版本 |
| `data/versions/stage3/stage3.jsonl` + `manifest.json` | 阶段三数据版本 |
| `outputs/preflight_*.json` | 开训前编码抽检 |
| `outputs/swift_stage*.json` | ms-swift 配置快照（含配置指纹、模板 hash） |
| `outputs/pred_*.jsonl` | 原始输出 + 解析状态 + 调用 |
| `outputs/metrics_*.json` | 总体/分类准确率 + 五桶计数 |
| `outputs/attribution.json` | 错例归因与训练集同构提示 |
| `outputs/ledger.json` / `ledger.md` | 七项训练台账 |

## 8. 三人纵切分工

| 线 | 负责人 | 负责目录 | 独立产出 |
|---|---|---|---|
| A 数据 | 待定 | `data/` | 缺陷统计、负样本抽检、阶段三数据版本说明 |
| B 训练 | 待定 | `train/` | 开训前检查、七项台账、消融表 |
| C 评测 | 待定 | `eval/` + `inference/` | 七类边界单测、五桶归因、错例对照 |

交叉复核：

- A 造的负样本由 C 抽检“是否真的无解”；
- B 的台账由 C 核对训练日志；
- C 的判分器由 A 用 20 条手算样例对一遍。

详见 [docs/division_of_work.md](docs/division_of_work.md)。

## 9. 复现清单

- [ ] 数据包版本与 `manifest.json` 中的 SHA-256 一致；
- [ ] 三阶段使用同一 `model.base` 与 `revision`；
- [ ] 推理固定贪心，提示拼接、解码设置、判分规则三阶段一致；
- [ ] `template_hash` 已由 preflight 回填，并在推理时比对；
- [ ] 训练台账七项齐全，有效 token 数与日志对得上；
- [ ] 测试集只跑一次，且未进入训练；
- [ ] 报告中的每个分数都能由 `outputs/metrics_*.json` 复现；
- [ ] 不提交 `data/`、`outputs/`、`checkpoints/`、`.env`。

## 10. 当前实现状态

| 能力 | 状态 |
|---|---|
| 数据审计（含 57,758 扩展池） | 已实现，真实包跑通 |
| H1 负样本 / 命名空间 / 函数掩码 / 分层补样 | 已实现并有单测 |
| Qwen ChatML 编码与 label mask | 已实现；需 `transformers` 加载真实 tokenizer 才能 preflight |
| ms-swift 配置生成与同起点断言 | 已实现；`--execute` 需要本机安装 ms-swift |
| 固定贪心推理 | 已实现（HFGenerator）；无 GPU 时用 `--mock` 跑通流程 |
| 七类解析边界 | 已实现，10 个单测覆盖 |
| 五桶判分与二分图匹配 | 已实现，真实 dev 500 条跑通 |
| 错例归因 | 已实现（桶频次 + 训练集 query 同构提示） |
| 数据泄漏 n-gram 检查 | 目前只做 query 精确重合；n-gram 留 TODO |
| 约束解码、DPO/RFT | 未实现，作为后续加分项 |

## 11. GitHub 协作规范

- `main` 只接受 PR；分支用 `feat/a-data-*`、`feat/b-train-*`、`feat/c-eval-*`。
- 提交前必须跑：`pytest`、`ruff check src tests`、`python -m tool_sft.cli evaluate --pred ...` 的 Mock 流程。
- 判分器任何改动都必须先补单测；七类边界一条不能少。
- 数据版本、判分规则、解码设置的变更都要在 PR 描述中写“改了什么、为什么、影响哪些指标”。
- **禁止提交**课程数据包、模型权重、checkpoint、`outputs/`、API key。

## 12. 后续路线

1. C：n-gram 数据泄漏检查；quick100 剔除开关接入报告。
2. B：LoRA 秩 / 学习率 / epoch 对照与 3 个种子；全参 vs LoRA 对照。
3. A：负样本比例 5/10/15/30 四档扫描，同时报 Irrelevance 与“该调未调”。
4. C：与 BFCL 官方 parser 交叉判分，列出两套口径差异。
5. 全员：Instruct 对照、约束解码对照；有余力再做 DPO/RFT。

## 13. 参考

- Qwen2.5-0.5B：https://huggingface.co/Qwen/Qwen2.5-0.5B
- xLAM Function Calling 60K：https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k
- BFCL：https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard
- ms-swift：https://swift.readthedocs.io/zh-cn/latest/
- Hammer（ICLR 2025）：负样本与 function masking 的同源实验
- APIGen / ToolACE：数据合成与多层校验

## 14. 许可

MIT，见 [LICENSE](LICENSE)。课程数据包版权归课程与原始数据集所有，本仓库不重新分发。
