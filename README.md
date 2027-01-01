# 作业二：Qwen2.5-0.5B 工具调用微调

在 `Qwen/Qwen2.5-0.5B` 上做课程作业二的三阶段实验：先看原始 Base 在诊断集上的表现，再用 2,000 条初始数据做首次监督微调，然后按错误改数据重训，最后在测试集上统一对照。推理和判分自己实现，三阶段共用同一套提示拼接、贪心解码和判分规则。

甲负责的实验入口和复现步骤见 [阶段一记录](docs/stage1.md)。真实 Base 在剔除 quick100 后答对 113/400，格式失败 111/400。分项与选做对照见 [报告初稿](docs/甲_阶段一报告初稿.md)。

乙负责的阶段二记录见 [阶段二记录](docs/stage2.md)，报告草稿见 [阶段二报告初稿](docs/乙_阶段二报告初稿.md)。阶段二数据版本为完整 2,000 条，LoRA（r=8、α=16、3 轮、有效批 16，为适配 8G 显存按预案降到 batch 2/累积 8、max_length 2048 并开梯度检查点）在 RTX 4060 8G 上训练 0.30 GPU 时，best 检查点 `checkpoint-250`；诊断集（400 题）答对 125/400（31.25%），格式失败 114/400；主结果取 GPU 那份预测（与阶段一同环境），CPU 复跑总体一致（均 125/400）、单题判定一致 96.5%。阶段二的 10 条错例回查在 `outputs/handoff_stage2/`，交接给阶段三的三条假设见 `docs/stage2.md` §9.3。test 终评留给后续轮次。

## 1. 作业要求与本仓库的对应

| 作业必做 | 本仓库对应 | 关键产物 |
|---|---|---|
| 在诊断集上评测原始 Base、分析短板 | 固定贪心推理 + 七类解析边界 + 五类错误判分 | `pred_stage1_dev.jsonl`、`metrics_stage1_dev.json` |
| 用 2,000 条初始数据首训，定位数据问题 | 阶段二数据版本 + LoRA + 错例回查训练集 | `data/versions/stage2/`、`checkpoints/stage2/` |
| 围绕假设改数据重训，自写推理判分，test 统一对照 | 阶段三数据版本 + 同 base 同超参 + 三模型对照 | `data/versions/stage3/`、`metrics_*_test.json` |
| 报告与代码运行说明 | 报告 6–8 页，本 README 作运行说明 | `docs/作业二分工.md`、报告 PDF |

作业按实验完成度与分析质量评分：准确率、训练规模和代码复杂度不直接决定成绩。

## 2. 数据事实

| 观察 | 数字 | 影响 |
|---|---|---|
| 初始训练集空调用 | 2,000 条中 0 条；扩展池 57,758 条中 0 条 | 模型没学过"无工具可用"，必须自己造负样本 |
| 评测空答案 | dev 100/500、test 150/750（各 20%） | 只报总体准确率会被"永远返回 `[]`"刷到 20% |
| 候选工具数 | 训练中位 3 个；dev/test 68% 只有 1 个候选 | 训练与评测分布不一致，泛化会被高估 |
| 命名空间 | 训练 0% 带前缀；dev 52.4%、test 52.9% 的题目有带前缀候选 | 名称对不齐会被误判成工具选择错 |
| 调用次数 | 训练 1–8 次，另有 1 条 52 次（`line_1339`） | 实测含结束换行共 2,014 token，保留 |
| 参数类型 | str / int / list / float / bool / dict / 空值 | 判分必须保留 JSON 类型，不能静默转换 |
| 重复请求 | 初始集 4 组重复；扩展池 957 组，其中 295 条与训练集重合 | 补样和负样本都要避开，防止重复计分 |

审计脚本会把这些数字重算一遍，输出 `outputs/audit/audit.json` 和 `audit.md`，直接作为报告"数据处理与统计"一节的素材。

## 3. 目录

```
nlp-hw2-tool-calling-sft/
├── configs/
│   ├── data.yaml              # 审计与数据构造参数（负样本比例、命名空间概率）
│   ├── stage1_base.yaml       # Base 推理：固定贪心
│   ├── stage2_lora.yaml       # 首次 SFT
│   ├── stage3_lora.yaml       # 改数据后重训（同 base、同超参）
│   └── eval.yaml              # 别名表、数值容差、quick100 剔除
├── data/.gitkeep              # 课程数据包放这里，不入库
├── docs/
│   ├── architecture.md        # 三阶段流程与设计选择
│   ├── data_contracts.md      # 样本、预测、判分对象字段
│   ├── evaluation_rules.md    # 七类解析边界、五类错误、匹配算法
│   └── 作业二分工.md          # 技术方案与按轮次分工
├── src/tool_sft/
│   ├── schemas.py             # 数据契约与类别定义
│   ├── config.py              # 配置合并与指纹
│   ├── cli.py                 # audit / build-data / preflight / train / infer / evaluate
│   ├── data/
│   │   ├── io.py              # JSONL/CSV 读写、benchmark 加载、真实前缀收集
│   │   ├── prompt.py          # system 与 user 提示拼接
│   │   ├── audit.py           # 缺陷统计、分布统计、泄漏检查
│   │   └── build.py           # 负样本、命名空间、函数掩码、分层补样、版本落盘
│   ├── train/
│   │   ├── formatting.py      # ChatML、只对 assistant 计 loss、EOS 断言
│   │   ├── sft.py             # ms-swift 配置生成与同起点断言
│   │   └── ledger.py          # 训练记录七项（`ledger` 子命令落盘）
│   ├── inference/generate.py  # 固定贪心推理 / Mock
│   ├── eval/
│   │   ├── parser.py          # 七类解析边界
│   │   ├── matcher.py         # 名称对齐、参数等价、二分图匹配
│   │   ├── scorer.py          # 五类错误判分与分类指标
│   │   └── attribution.py     # 错例统计与训练集同构提示
│   └── utils/
├── scripts/                   # 审计、判分的薄封装
├── tests/                     # 单元测试与回归用例
├── .github/workflows/ci.yml
├── pyproject.toml
├── requirements.txt
├── requirements-train.txt
└── .env.example
```

## 4. 环境与数据

Python 3.10+；判分逻辑不依赖 GPU，训练和真实推理需要。

```bash
cd nlp-hw2-tool-calling-sft
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell 使用 .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,train,constrained]"
```

课程数据包（`train/`、`benchmark/`）不进仓库，按下面任一方式指过去：

- 每条命令加 `--data-dir`（推荐，显式）；
- 设环境变量 `TOOL_SFT_DATA_DIR`；
- 放到 `data/student_package/`。

在作业二目录下直接运行时用相对路径即可：

```powershell
$env:TOOL_SFT_DATA_DIR = "../作业二_学生发放包-1"
```

## 5. 三阶段

### 阶段一：评测原始 Base

```bash
python -m tool_sft.cli infer --config configs/stage1_base.yaml \
  --split dev --data-dir "../作业二_学生发放包-1" \
  --model Qwen/Qwen2.5-0.5B --out outputs/pred_stage1_dev.jsonl

python -m tool_sft.cli evaluate --config configs/eval.yaml \
  --split dev --data-dir "../作业二_学生发放包-1" \
  --pred outputs/pred_stage1_dev.jsonl --out outputs/metrics_stage1_dev.json
```

- 统一使用 guided。课程 system 末尾追加 `Begin with [ and end with ]. Output only the array.`，按合法数组整体闭合早停。
- 主对照固定贪心（`do_sample=false`）；采样结果只能单列，不能和贪心混报。
- Base 常见的是续写、前置解释、代码块、残缺 JSON，这几种都算格式失败，原始输出必须留着。
- 若改用补全式或 few-shot 提示，要在报告里说明，`data/prompt.py` 提供了 `build_few_shot_messages`。

### 阶段二：首次 SFT

```bash
# 阶段二完整保留 2,000 条，阶段三先不补样
python -m tool_sft.cli build-data --config configs/data.yaml \
  --data-dir "../作业二_学生发放包-1" --out-dir data/versions --pool-count 0

# 开训前抽 3 条看编码后的输入、监督范围和结束符
python -m tool_sft.cli preflight --config configs/stage2_lora.yaml \
  --data data/versions/stage2/train.jsonl --num-samples 3 --check-swift \
  --out outputs/preflight_stage2.json

# 生成训练配置，先打印命令；确认无误再加 --execute
python -m tool_sft.cli train --config configs/stage2_lora.yaml configs/stage3_lora.yaml \
  --dataset data/versions/stage2/train.jsonl \
  --output-dir checkpoints/stage2 --stage stage2 --out outputs/swift_stage2.yaml
```

- 训练命令通过 `TOOL_SFT_DATA_DIR` 或 `--data-dir` 找到公共验证集，也可指定 `--val-dataset`。每轮保存和验证，按最低 `eval_loss` 选点。
- 只对 assistant 段算 loss，prompt 段 label 为 `-100`；preflight 会断言监督范围和 `<|im_end|>` 位置。
- 阶段二和阶段三必须从同一原始 Base 起步，`assert_same_base` 检查 `model.base` 与 `revision`。
- `build-data` 一次写出 stage2 和 stage3 两版；阶段二只用 stage2，`--pool-count 0` 是先不补样，阶段三再按 200 重跑。

### 阶段三：改数据重训

```bash
# 预览版本基于 2,000 条初始数据和 200 条分层补样，添加 264 条负样本，去重后 2,460 条
python -m tool_sft.cli build-data --config configs/data.yaml \
  --data-dir "../作业二_学生发放包-1" --out-dir data/versions --pool-count 200

python -m tool_sft.cli train --config configs/stage2_lora.yaml configs/stage3_lora.yaml \
  --dataset data/versions/stage3/stage3.jsonl \
  --output-dir checkpoints/stage3 --stage stage3 --out outputs/swift_stage3.yaml --execute
```

阶段三允许的改动只有数据，逐条对应一条假设：

- **负样本**：删除参考调用涉及的工具、标签置 `[]`，按去重前正样本数的 12% 生成（264/2200，预览版最终占比 264/2460）；规则先验"被删的工具确实不在候选里"，再人工抽 30 条确认"确实无解"。
- **命名空间**：只从 dev 候选名称提取前缀，同步改 assistant 目标；训练加前缀是提升能力，评测去前缀只是判分规则，报告里分开写。
- **分层补样**：按候选工具数 × 调用次数从扩展池补，避开与训练集重复的 295 条请求。
- **函数掩码**：可选的消融项，默认关闭；开启后工具名和目标名同步替换。

### 终评：test 只跑一次

方案冻结后，三个模型（Base、阶段二、阶段三）在 test 750 条上各跑一次，提示、解码、判分必须完全一致，跑完不再改：

```bash
python -m tool_sft.cli infer --config configs/stage1_base.yaml --split test \
  --data-dir "../作业二_学生发放包-1" --out outputs/pred_stage1_test.jsonl
python -m tool_sft.cli evaluate --config configs/eval.yaml --split test \
  --data-dir "../作业二_学生发放包-1" \
  --pred outputs/pred_stage1_test.jsonl --out outputs/metrics_stage1_test.json
```

阶段二、阶段三的 LoRA 权重用 `--adapter` 指过去，base 仍由配置里的 `model.base` 决定：

```bash
python -m tool_sft.cli infer --config configs/stage2_lora.yaml --split test \
  --adapter checkpoints/stage2 --out outputs/pred_stage2_test.jsonl
```

`--adapter` 走 peft 直接挂载，不合并权重；若已导出完整模型目录，也可以用 `--model` 指过去。两种方式都要在报告里写明用的是哪一种。

## 6. 判分口径

完整规则见 [docs/evaluation_rules.md](docs/evaluation_rules.md)。

### 6.1 解析七条边界

| 情况 | 行为 |
|---|---|
| 前导空白 | 允许，跳过 |
| 数组已闭合 | 可早停，忽略后面的文字 |
| 前置解释文字 | 不从解释里抠，第一个非空字符不是 `[` 就判格式失败 |
| 代码块包裹 | 以三个反引号开头判格式失败 |
| 缺右括号 | 不自动补全，判格式失败 |
| 见到第一个 `]` 就停 | 不允许，按括号深度扫描，字符串里的括号跳过 |
| 没输出完整数组 | 格式失败，仍计入总题数 |

元素必须是对象，且含字符串 `name` 与对象 `arguments`，否则也判格式失败。

### 6.2 五类错误与优先级

```text
格式 > 误调用/过拒 > 工具 > 次数 > 参数
```

| 类别 | 判定 |
|---|---|
| `format` | 没有完整、合法的 JSON 数组 |
| `wrong_invocation` | 该空没空（过调用），或该调没调（漏调用） |
| `tool` | 名称对齐后仍对不上 |
| `count` | 调用次数不一致（并行漏调、多调、重复被合并） |
| `param` | 名称和次数都对，参数不等价 |
| `correct` | 全部匹配 |

每题只归一个主类，明细可以多标签。`metrics_*.json` 里的 `error_types` 字段就是这几类的计数。

### 6.3 名称对齐、参数等价、多调用

- 名称：忽略大小写，短名唯一时允许省略命名空间，多个同名候选须按全名区分；缩写和别名写在 `configs/eval.yaml` 的 `aliases` 里。
- 参数：参考答案里的列表是**可接受值集合**，不是"必须传列表"；比较保留 JSON 类型（`true` ≠ `1`，`"5"` ≠ `5`）；仅非必填且参考值允许空串的参数可省略。
- 多调用：二分图最大匹配（Kuhn），顺序无关，重复调用必须逐一匹配，不能合并。

### 6.4 Irrelevance 的四种情况

| 预测 | 参考答案 | 结果 |
|---|---|---|
| `[]` | `[]` | 正确 |
| 有调用 | `[]` | `wrong_invocation`（过调用） |
| 空输出或解析失败 | `[]` | `format`，不算正确 |
| `[]` | 有调用 | `wrong_invocation`（漏调用） |

空输出或解析失败不能算作"正确的无需调用"。

### 6.5 诊断集、测试集与 quick100

- 错误分析、改数据、调超参只在 dev 上做。
- `quick100_ids.csv` 是诊断集里的调试抽样，正式统计要剔除（`configs/eval.yaml` 已开 `exclude_quick100_from_dev_report`）。
- 方案冻结后才跑 test，且只跑一次，结果只报不改。
- 预测文件没覆盖全部分题时，`evaluate` 会打警告，缺题按格式失败计入，`missing_predictions` 记录缺题数；报告里的总题数要和 dev/test 实际条数对上。

## 7. 产物

| 路径 | 内容 |
|---|---|
| `outputs/audit/audit.json` / `audit.md` | 缺陷统计、分布、泄漏检查 |
| `data/versions/stage2/train.jsonl` + `manifest.json` | 阶段二全量版本（2,000 条） |
| `data/versions/stage3/stage3.jsonl` + `manifest.json` | 阶段三预览版本（2,460 条，待错例分析后确定） |
| `outputs/preflight_*.json` | 开训前编码抽检 |
| `outputs/swift_stage*.yaml` + `*.meta.json` | 训练配置（只含 ms-swift 认的参数）与旁挂元信息（配置指纹、模板 hash、数据集、输出目录） |
| `outputs/pred_*.jsonl` | 原始输出 + 解析状态 + 调用数组 |
| `outputs/metrics_*.json` | 总体与分类准确率、五类错误计数 |
| `outputs/metrics_*.attribution.json` | 错例统计与训练集同构提示 |

## 8. 当前实现状态

| 能力 | 状态 |
|---|---|
| 数据审计（含 57,758 条扩展池） | 已实现，真实数据包跑通 |
| 负样本 / 命名空间 / 函数掩码 / 分层补样 | 已实现并有单测 |
| ChatML 编码与 label 掩码 | 已实现；preflight 需要 `transformers` 和真实 tokenizer |
| ms-swift 配置生成与同起点断言 | 已实现；配置只写 swift 认的参数（YAML），指纹与模板 hash 落在同目录 `.meta.json`；`--execute` 需要本机装 ms-swift |
| 固定贪心推理 | 已实现（`HFGenerator`）；无 GPU 时用 `--mock` 跑流程 |
| 七类解析边界 | 已实现，10 个单测覆盖 |
| 五类错误判分与二分图匹配 | 已实现，Mock dev 400 条跑通 |
| 错例统计 | 已实现（类别频次 + 训练集 query 同构提示）；阶段二错例回查见 `scripts/review_stage2.py` |
| 训练记录七项 | 已接 CLI：`train` 把墙钟时间写进 `.meta.json`，`ledger` 子命令数参数、算 GPU 时并落 `outputs/ledger_<stage>.json` |
| 真实训练与真实推理 | Base 与阶段二 LoRA 都已用本地真实权重跑通（阶段二 0.30 GPU 时，best `checkpoint-250`，dev 125/400）；test 终评留给后续轮次，权重和预测不入库 |
| adapter 推理 | 已实现（`infer --adapter`，peft 挂载） |
| 数据泄漏 n-gram 检查 | 只做 query 精确重合，n-gram 待补 |

## 9. 复现清单

- [ ] 数据包版本与 `manifest.json` 的 sha256 对得上；
- [ ] 三阶段的推理都用同一 `model.base` 与 `revision`，阶段二/三从同一原始 Base 起步；
- [ ] 提示拼接、解码设置、判分规则三阶段完全一致，配置指纹可对比；
- [ ] `template_hash` 与推理 `prompt_hash` 均已校验；
- [ ] 训练记录七项齐全，有效 token 数与日志一致；
- [ ] dev 统计已剔除 quick100，并写明剔除条数；
- [ ] test 只跑一次，有运行时间；
- [ ] 报告里的每个分数都能在 `outputs/metrics_*.json` 里找到；
- [ ] 不提交 `data/`、`outputs/`、`checkpoints/`、`.env`。

## 10. 分工

分工按实验轮次安排：阶段一、阶段二、阶段三、终评各有一名负责人，负责该轮的完整流程；代码统一维护，改动需由另一名成员复跑 dev 全流程。数据事实、审计、训练与判分的技术方案分析也收在同一文件：[docs/作业二分工.md](docs/作业二分工.md)。

## 11. 参考

- Qwen2.5-0.5B：https://huggingface.co/Qwen/Qwen2.5-0.5B
- xLAM Function Calling 60K：https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k
- BFCL：https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard
- ms-swift 文档：https://swift.readthedocs.io/zh-cn/latest/
- Hammer（ICLR 2025）：负样本与函数掩蔽的同源实验
- APIGen / ToolACE：数据合成与多层校验

## 12. 许可

MIT，见 [LICENSE](LICENSE)。课程数据包版权归课程与原始数据集所有，本仓库不重新分发。



