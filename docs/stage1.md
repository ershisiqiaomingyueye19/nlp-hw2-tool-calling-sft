# 甲的阶段一实验与复核

主对照固定 Qwen/Qwen2.5-0.5B，Hugging Face 版本 `060db6499f32faf8b98477b0a26969ef7d8b9987`。权重 SHA256 为 `88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342`。本机用 Windows、RTX 5060 Laptop 8 GB、Python 3.11.15、PyTorch 2.12.0+cu130、Transformers 4.57.6、Accelerate 1.16.0、PEFT 0.18.1、ms-swift 3.12.6。选做的 JSON 约束使用 lm-format-enforcer 0.11.3。

## 复现环境

从仓库根目录用 PowerShell 运行。已有本地环境时直接从第二段开始。新环境先安装适配显卡的 PyTorch，再安装项目依赖。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,train,constrained]"
```

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
$env:TOOL_SFT_DATA_DIR = "..\作业二_学生发放包-1"
$env:HF_HOME = "$PWD\.cache\hf"
& $py -m pytest
& $py -m ruff check src tests scripts
& $py -m tool_sft.cli audit
```

模型缓存已完整下载时可设 `$env:HF_HUB_OFFLINE = "1"`。课程文件、模型、输出和虚拟环境均保留在本地。复现时用同一版本的课程数据和官方 Base。

## 提示方式和解码

每种方式都按 quick100 中的 100 个固定 ID 推理，每类 20 题。这些结果仅供开发。chat 使用课程 system、紧凑工具 JSON 和原始请求。fewshot 将初始训练集第 1902 和 1810 行作为单次、并行调用示例，使用纯文本 Answer 补全。guided 在课程 system 后增加一句英文数组格式要求，沿用 ChatML，并按完整合法数组逐行早停。三种方式均采用贪心，保留模型原 EOS 与 ChatML 结束标记。早停保留触发结束的整个 token。

```powershell
foreach ($mode in "chat","fewshot","guided") {
    & $py -m tool_sft.cli infer --split quick100 --prompt-mode $mode --out "outputs/quick100/$mode.jsonl"
    & $py -m tool_sft.cli evaluate --split quick100 --pred "outputs/quick100/$mode.jsonl" --out "outputs/quick100/metrics_$mode.json"
}
& $py -m tool_sft.cli infer --split quick100 --prompt-mode chat --constrained --out outputs/quick100/constrained.jsonl
& $py -m tool_sft.cli evaluate --split quick100 --pred outputs/quick100/constrained.jsonl --out outputs/quick100/metrics_constrained.json
& $py -m tool_sft.cli infer --split quick100 --sample-seed 42 --out outputs/quick100/sampled.jsonl
& $py -m tool_sft.cli evaluate --split quick100 --pred outputs/quick100/sampled.jsonl --out outputs/quick100/metrics_sampled.json
```

约束解码仅与同样提示的 chat 比较。每题根据候选工具名称生成枚举，要求外层数组、字符串 name 和对象 arguments，允许空数组。参数内容仍由模型生成。库默认限制每个数组最多 20 项、最多连续 12 个空白字符。生成到长度上限仍可能格式失败。约束不进入三阶段主表。

## 固定主对照

quick100 中 guided 答对 20 题，chat 5 题，fewshot 4 题。三阶段固定 guided、左填充、批大小 8、最多新生成 512 token、贪心和同一判分器。训练保留课程原始 system。推理追加的提示对所有阶段相同。模板指纹核对公共拼接和 tokenizer，另用 prompt_hash 核对推理时的完整提示。

```powershell
& $py -m tool_sft.cli infer --config configs/stage1_base.yaml --split dev --out outputs/pred_stage1_dev.jsonl
& $py -m tool_sft.cli evaluate --config configs/eval.yaml --split dev --pred outputs/pred_stage1_dev.jsonl --out outputs/metrics_stage1_dev.json
& $py scripts/review_stage1.py --cases simple_0 simple_257 multiple_10 irrelevance_81 parallel_multiple_81 irrelevance_5 multiple_0 parallel_98 simple_23 simple_55
```

复核脚本检查每条输入、原始输出、解析结果和逐题判定，在 outputs/handoff 下保存全量诊断结果、20 题独立复核样本及答案、错例原文。可用 `--cases` 指定 8 至 10 个实际错例 ID。先看 review20.jsonl，独立手算后再看 review20_key.jsonl。四种空调用边界另有 tests/test_scorer.py 单测。正式统计采用排除调试子集后的 400 条。若需要核对课程原始 500 条分布，请看 dev500_diagnostic.json。

## 交接给乙和丙

阶段二使用全部 2,000 条。训练样本长度由 tokenizer 与 ms-swift 实测，最高 2,014。末尾是 `<|im_end|>` 及换行，监督区包含这两个 token。阶段三目前只是预览，实际方案待阶段二错例和负样本抽查后确定。下面的命令检查两份数据和配置，不会启动训练。

```powershell
& $py -m tool_sft.cli build-data --pool-count 200
& $py -m tool_sft.cli preflight --check-swift --out outputs/preflight_stage2.json
& $py -m tool_sft.cli preflight --check-swift --data "$env:TOOL_SFT_DATA_DIR/train/validation.jsonl" --out outputs/preflight_validation.json
& $py -m tool_sft.cli preflight --check-swift --config configs/stage3_lora.yaml --data data/versions/stage3/stage3.jsonl --out outputs/preflight_stage3_preview.json
& $py -m tool_sft.cli train --config configs/stage1_base.yaml configs/stage2_lora.yaml configs/stage3_lora.yaml --stage stage2 --dataset data/versions/stage2/train.jsonl --output-dir checkpoints/stage2 --out outputs/swift_stage2.yaml
& $py -m tool_sft.cli train --config configs/stage1_base.yaml configs/stage2_lora.yaml configs/stage3_lora.yaml --stage stage3 --dataset data/versions/stage3/stage3.jsonl --output-dir checkpoints/stage3 --out outputs/swift_stage3_preview.yaml
```

训练命令加入 `--execute` 才会启动。阶段二和阶段三都从同一个原始检查点开始，按每轮验证损失选点。验证集 200 条独立使用。推理时把 `--adapter` 指向实际选中的检查点目录，确认存在 adapter_config.json 和对应权重。方案冻结之前不运行 test。
