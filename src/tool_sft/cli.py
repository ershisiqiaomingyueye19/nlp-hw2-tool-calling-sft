"""命令行入口：数据审计、数据构造、开训检查、训练、推理、判分。"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .config import load_config
from .data.audit import audit, resolve_data_root, write_audit
from .data.build import build_stage3, write_stage2
from .data.io import (
    collect_real_prefixes,
    load_benchmark,
    load_quick100_ids,
    load_training,
    read_jsonl,
)
from .eval.attribution import attribute
from .eval.matcher import AliasTable
from .eval.scorer import score_dataset
from .inference.generate import (
    PROMPT_MODES,
    HFGenerator,
    MockGenerator,
    build_examples,
    build_prompt,
    call_schema,
    load_predictions,
    run_inference,
    save_predictions,
)
from .schemas import BenchmarkItem
from .train.formatting import (
    check_swift_dataset,
    count_supervised_tokens,
    preflight_check,
    verify_template,
)
from .train.ledger import (
    build_ledger,
    count_parameters,
    count_trainable_params,
    gpu_hours,
    missing_fields,
    peak_memory_from_smi,
    peak_memory_gib,
    write_ledger,
)
from .train.sft import (
    assert_same_base,
    find_adapter_dir,
    find_train_log,
    meta_path,
    run_swift,
    write_swift_config,
)
from .utils.logging import setup_logging


def _data_root(config, override: str | None) -> Path:
    # 数据根解析统一走 resolve_data_root：override > config（存在时）> 学生发放包回退路径
    return resolve_data_root(config, override or None)


def _cmd_audit(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    stats = audit(config, args.data_dir, limit=args.limit)
    stats["max_call_count"] = int(config.get("build.max_call_count", 10))
    write_audit(stats, args.out)
    print(json.dumps({"out": args.out, "splits": {k: stats[k]["total"] for k in ("initial_train", "validation", "extension_pool", "dev", "test")}}, ensure_ascii=False, indent=2))
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    root = _data_root(config, args.data_dir)
    initial = load_training(root / "train" / "initial_train.jsonl")
    pool = load_training(root / "train" / "extension_pool.jsonl")

    out = Path(args.out_dir)
    max_call_count = int(config.get("build.max_call_count", 10))
    stage2 = write_stage2(initial, out / "stage2", max_call_count=max_call_count)
    real_prefixes = collect_real_prefixes(root) or None
    manifest = build_stage3(
        initial,
        pool,
        out / "stage3",
        negative_ratio=float(config.get("build.negative_ratio", 0.12)),
        pool_count=args.pool_count,
        seed=int(config.get("data.seed", 42)),
        use_namespaces=bool(config.get("build.use_namespaces", True)),
        namespace_prob=float(config.get("build.namespace_prob", 0.5)),
        mask_prob=float(config.get("build.mask_prob", 0.0)),
        max_call_count=max_call_count,
        prefixes=real_prefixes,
    )
    if real_prefixes:
        manifest["namespace_prefixes_source"] = "dev"
        manifest["namespace_prefixes"] = list(real_prefixes)
        (out / "stage3" / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps({"stage2": stage2, "stage3": manifest}, ensure_ascii=False, indent=2))
    return 0


def _cmd_preflight(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("需要安装 transformers：pip install -r requirements-train.txt")
        return 2
    tokenizer = AutoTokenizer.from_pretrained(
        args.model or config.get("model.base"), revision=config.get("model.revision")
    )
    rows = read_jsonl(args.data)
    max_length = int(config.get("train.max_length", 4096))
    report = preflight_check(tokenizer, rows[:args.num_samples], max_length)
    verify_template(tokenizer, config.get("model.template_hash"))
    report["revision"] = config.get("model.revision")
    if args.check_swift:
        report["swift"] = check_swift_dataset(
            tokenizer, rows, args.model or config.get("model.base"), config.get("model.revision"),
            max_length, config.get("train.loss_scale"),
        )
    report["dataset_sha256"] = hashlib.sha256(Path(args.data).read_bytes()).hexdigest()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"checked": report["checked"], "out": str(out)}, ensure_ascii=False, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    configs = [load_config(path) for path in args.config]
    assert_same_base(configs)
    config = next((cfg for cfg in configs if cfg.path.stem.startswith(args.stage)), None)
    if len(configs) > 1 and config is None:
        raise ValueError("多配置时必须能按阶段定位配置文件")
    config = config or configs[0]
    if any(c.get("train") != config.get("train") for c in configs if c.path.stem.startswith(("stage2", "stage3"))):
        raise ValueError("阶段二和三的主训练超参不一致")
    validation = Path(args.val_dataset) if args.val_dataset else _data_root(config, args.data_dir) / "train/validation.jsonl"
    if args.execute and not validation.is_file():
        raise FileNotFoundError(f"未找到公共验证集 {validation}")
    path = write_swift_config(config, args.dataset, args.output_dir, args.stage, args.out, validation)
    started = datetime.now(timezone.utc)
    tick = time.perf_counter()
    code = run_swift(path, execute=args.execute)
    wall_seconds = time.perf_counter() - tick
    finished = datetime.now(timezone.utc)
    # 算力开销只能从真实运行取：把墙钟时间写进 sidecar，ledger 子命令直接读。
    meta_file = meta_path(path)
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    meta.update(
        execute=bool(args.execute),
        exit_code=code,
        started_utc=started.isoformat(),
        finished_utc=finished.isoformat(),
        wall_seconds=round(wall_seconds, 1),
        gpus=int(args.gpus),
        train_log=args.train_log or _default_train_log(args.output_dir),
    )
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "swift_config": str(path),
                "meta": str(meta_file),
                "execute": args.execute,
                "exit_code": code,
                "wall_seconds": round(wall_seconds, 1),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return code


def _default_train_log(output_dir: str) -> str:
    """swift 把 logging.jsonl 写在 output_dir/v0-<时间戳>/ 下，递归找最新的那个。"""
    log = find_train_log(output_dir)
    return str(log) if log else ""


def _count_valid_tokens(config, rows: list[dict]) -> dict:
    """按 label 掩码全量统计有效训练 token；没有 transformers/tokenizer 时返回空。"""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return {"supervised_tokens": 0, "source": "未统计：环境缺少 transformers"}
    tokenizer = AutoTokenizer.from_pretrained(
        config.get("model.base"), revision=config.get("model.revision")
    )
    verify_template(tokenizer, config.get("model.template_hash"))
    stats = count_supervised_tokens(tokenizer, rows, int(config.get("train.max_length", 4096)))
    source = (
        f"按 formatting.encode_supervised 统计 label!=-100；共 {stats['samples']} 条，"
        f"均值 {stats['mean_supervised_tokens']} token/条，最长 {stats['max_tokens']} token"
        f"（第 {stats['longest_line']} 行）"
    )
    return {**stats, "source": source}


def _cmd_ledger(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    rows = read_jsonl(args.dataset)
    dataset_sha256 = hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest()

    tokens_per_epoch: dict = {}
    if args.valid_tokens:
        valid_tokens, source = args.valid_tokens, "命令行 --valid-tokens 指定"
    else:
        token_stats = _count_valid_tokens(config, rows)
        valid_tokens, source = token_stats["supervised_tokens"], token_stats["source"]
        tokens_per_epoch = {
            "提示token": token_stats.get("total_prompt_tokens", 0),
            "监督token": token_stats.get("supervised_tokens", 0),
            "最长样本": token_stats.get("max_tokens"),
        }

    trainable = total = 0
    adapter = args.adapter
    if adapter:
        # 指向 swift 输出目录时先定位到 best 检查点，找不到就按给定路径直接数
        resolved = find_adapter_dir(adapter)
        adapter = str(resolved) if resolved else adapter
        trainable = count_trainable_params(adapter)
    if args.model_dir:
        total = count_parameters(args.model_dir)
    if adapter and total:
        total += trainable

    wall_seconds, gpus, peak_gib = float(args.wall_seconds or 0.0), int(args.gpus), 0.0
    if args.meta:
        meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
        wall_seconds = wall_seconds or float(meta.get("wall_seconds") or 0.0)
        gpus = int(args.gpus or meta.get("gpus") or 1)
        peak_gib = peak_memory_gib(meta.get("train_log") or "")
    if args.train_log:
        peak_gib = max(peak_gib, peak_memory_gib(args.train_log))
    if args.gpu_mem_log:
        peak_gib = max(peak_gib, peak_memory_from_smi(args.gpu_mem_log))

    ledger = build_ledger(
        config,
        sample_count=len(rows),
        valid_tokens=valid_tokens,
        trainable_params=trainable,
        total_params=total,
        gpu_hours=gpu_hours(wall_seconds, gpus),
        stage=args.stage,
        dataset=args.dataset,
        dataset_sha256=dataset_sha256,
        adapter=adapter,
        wall_seconds=wall_seconds,
        peak_gib=peak_gib,
        valid_tokens_source=source,
        tokens_per_epoch=tokens_per_epoch,
        gpus=gpus,
    )
    out = write_ledger(ledger, args.out)
    absent = missing_fields(ledger)
    print(
        json.dumps(
            {"ledger": str(out), "absent": absent, "config_fingerprint": config.fingerprint()},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_infer(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    root = _data_root(config, args.data_dir)
    started = datetime.now(timezone.utc).isoformat()
    model = args.model or config.get("model.base")
    mode = args.prompt_mode or config.get("inference.prompt_mode", "chat")
    if args.sample_seed is not None and (args.split != "quick100" or args.mock or args.constrained):
        raise ValueError("采样只用于 quick100 单独对照，不与约束解码混用")
    if args.split == "test" and (args.limit or args.prompt_mode or args.mock or args.constrained):
        raise ValueError("test 只使用冻结主配置完整评测，调试请使用 quick100")
    if args.constrained and args.mock:
        raise ValueError("约束解码需要真实模型")
    if config.get("inference.do_sample"):
        raise ValueError("主对照仅支持固定贪心")
    items = load_benchmark(root, args.split)
    examples = build_examples(root) if mode == "fewshot" else ""
    probe = build_prompt(BenchmarkItem("probe", "simple", "hello", [{"name": "probe", "parameters": {}}], []),
                         mode, examples)
    prompt_hash = hashlib.sha256(probe.encode()).hexdigest()
    if not args.prompt_mode and config.get("inference.prompt_hash") != prompt_hash:
        raise ValueError(f"冻结提示与实际拼接不一致，实际指纹 {prompt_hash}")
    if args.limit:
        items = items[: args.limit]
    # --adapter 可以直接指 swift 输出目录，这里定位到 best 检查点后再挂载
    adapter_path = args.adapter
    if args.adapter:
        resolved = find_adapter_dir(args.adapter)
        if resolved is None:
            raise FileNotFoundError(f"在 {args.adapter} 下没有找到 adapter（adapter_config.json）")
        adapter_path = str(resolved)
    if args.mock:
        generator = MockGenerator()
    else:
        generator = HFGenerator(
            model,
            revision=config.get("model.revision"),
            template_hash=config.get("model.template_hash"),
            stop=config.get("inference.stop"),
            early_stop=mode == "guided",
            schemas=[call_schema(q.tools) for q in items] if args.constrained else None,
            sample_seed=args.sample_seed,
            max_new_tokens=int(config.get("inference.max_new_tokens", 512)),
            batch_size=int(config.get("inference.batch_size", 8)),
            adapter_path=adapter_path or None,
        )
    tick = time.perf_counter()
    predictions = run_inference(items, generator, mode, examples)
    elapsed = time.perf_counter() - tick
    save_predictions(predictions, args.out)
    meta = {
        "started_utc": started, "seconds": elapsed, "model": model, "adapter": adapter_path,
        "revision": config.get("model.revision"), "template_hash": config.get("model.template_hash"),
        "split": args.split, "count": len(items), "mock": args.mock, "prompt_mode": mode,
        "constrained": args.constrained,
        "prompt_hash": prompt_hash,
        "examples_sha256": hashlib.sha256(examples.encode()).hexdigest() if examples else None,
        "inference": {**config.get("inference"), "prompt_mode": mode, "prompt_hash": prompt_hash},
        "config_fingerprint": config.fingerprint(),
        "eos_ids": getattr(generator, "eos_ids", []),
    }
    if args.sample_seed is not None:
        meta["inference"].update(do_sample=True, temperature=0.7, top_p=0.9, top_k=0, seed=args.sample_seed)
    if not args.mock:
        import torch
        import transformers
        meta.update(torch=torch.__version__, transformers=transformers.__version__)
        if torch.cuda.is_available():
            meta.update(gpu=torch.cuda.get_device_name(), peak_cuda_mib=torch.cuda.max_memory_allocated() / 2**20)
    meta_path(args.out).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    failed = sum(1 for p in predictions if p.parse_status != "ok")
    print(json.dumps({"predictions": len(predictions), "format_failures": failed, "out": args.out}, ensure_ascii=False, indent=2))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    root = _data_root(config, args.data_dir)
    exclude = args.split == "dev" and bool(config.get("eval.exclude_quick100_from_dev_report", False))
    quick100 = load_quick100_ids(root) if exclude else set()
    items = load_benchmark(root, args.split, exclude_quick100=exclude)
    predictions = load_predictions(args.pred)
    metrics = score_dataset(
        items,
        predictions,
        AliasTable(config.get("eval.aliases", {})),
        float(config.get("eval.numeric_tolerance", 0.0)),
    )
    # 记录 quick100 过滤口径，避免调试子集被重复计分
    excluded = sorted(quick100)
    metrics["eval"] = config.get("eval")
    metrics["overall"]["quick100_excluded"] = int(exclude)
    metrics["overall"]["quick100_count"] = len(excluded)
    # 预测文件不全时，缺的题会被判成格式失败；覆盖率写进指标，避免把“没跑完”读成“全错”
    pred_ids = {p.sample_id for p in predictions}
    metrics["overall"]["missing_predictions"] = sum(1 for item in items if item.sample_id not in pred_ids)
    if metrics["overall"]["missing_predictions"]:
        print(
            f"警告：{metrics['overall']['missing_predictions']}/{len(items)} 条没有预测，已按格式失败计入"
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    queries = {item.sample_id: item.query for item in items}
    train_rows = read_jsonl(root / "train" / "initial_train.jsonl")
    train_queries = {
        " ".join(row["messages"][1]["content"].rsplit("\n\nUser request:\n", 1)[-1].lower().split())
        for row in train_rows
    }
    attribution = attribute(metrics["results"], queries, train_queries)
    out.with_suffix(".attribution.json").write_text(
        json.dumps(attribution, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"overall": metrics["overall"], "per_category": metrics["per_category"], "error_types": metrics["error_types"]}, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    parser = argparse.ArgumentParser(prog="tool-sft", description="Qwen2.5-0.5B 工具调用微调")
    sub = parser.add_subparsers(dest="command", required=True)

    audit_parser = sub.add_parser("audit", help="数据审计")
    audit_parser.add_argument("--config", default="configs/data.yaml")
    audit_parser.add_argument("--data-dir", default="")
    audit_parser.add_argument("--limit", type=int, default=0)
    audit_parser.add_argument("--out", default="outputs/audit")
    audit_parser.set_defaults(func=_cmd_audit)

    build_parser = sub.add_parser("build-data", help="构造阶段二/阶段三数据版本")
    build_parser.add_argument("--config", default="configs/data.yaml")
    build_parser.add_argument("--data-dir", default="")
    build_parser.add_argument("--out-dir", default="data/versions")
    build_parser.add_argument("--pool-count", type=int, default=200)
    build_parser.set_defaults(func=_cmd_build)

    preflight_parser = sub.add_parser("preflight", help="开训前编码抽检")
    preflight_parser.add_argument("--config", default="configs/stage2_lora.yaml")
    preflight_parser.add_argument("--data", default="data/versions/stage2/train.jsonl")
    preflight_parser.add_argument("--model", default="")
    preflight_parser.add_argument("--num-samples", type=int, default=3)
    preflight_parser.add_argument("--check-swift", action="store_true", help="对照 ms-swift 全量检查 token 和标签")
    preflight_parser.add_argument("--out", default="outputs/preflight.json")
    preflight_parser.set_defaults(func=_cmd_preflight)

    train_parser = sub.add_parser("train", help="生成/执行 ms-swift 训练配置")
    train_parser.add_argument("--config", nargs="+", default=["configs/stage2_lora.yaml"])
    train_parser.add_argument("--dataset", required=True)
    train_parser.add_argument("--data-dir", default="")
    train_parser.add_argument("--val-dataset", default="", help="默认使用课程包 train/validation.jsonl")
    train_parser.add_argument("--output-dir", required=True)
    train_parser.add_argument("--stage", default="stage2")
    train_parser.add_argument("--out", default="outputs/swift_config.yaml", help="ms-swift 配置（YAML）；同目录另写一份 .meta.json 记录指纹与模板 hash")
    train_parser.add_argument("--execute", action="store_true")
    train_parser.add_argument("--gpus", type=int, default=1, help="卡数，计入 GPU 时")
    train_parser.add_argument("--train-log", default="", help="ms-swift 日志 logging.jsonl，默认取输出目录下的同名文件")
    train_parser.set_defaults(func=_cmd_train)

    ledger_parser = sub.add_parser("ledger", help="训练记录七项（写 outputs/ledger_<stage>.json）")
    ledger_parser.add_argument("--config", default="configs/stage2_lora.yaml")
    ledger_parser.add_argument("--dataset", required=True, help="实际用于训练的 jsonl")
    ledger_parser.add_argument("--adapter", default="", help="adapter 目录（用于数可训练参数）")
    ledger_parser.add_argument("--model-dir", default="", help="Base 权重目录（用于数总参数）")
    ledger_parser.add_argument("--meta", default="", help="train 写出的 *.meta.json（取墙钟时间与卡数）")
    ledger_parser.add_argument("--train-log", default="", help="ms-swift logging.jsonl（取显存峰值）")
    ledger_parser.add_argument("--gpu-mem-log", default="", help="nvidia-smi 采样日志（memory.used，MiB）")
    ledger_parser.add_argument("--stage", default="stage2")
    ledger_parser.add_argument("--valid-tokens", type=int, default=0, help="直接指定有效 token 数，跳过 tokenizer 统计")
    ledger_parser.add_argument("--wall-seconds", type=float, default=0.0, help="直接指定训练墙钟时间")
    ledger_parser.add_argument("--gpus", type=int, default=0, help="卡数；0 表示取 meta")
    ledger_parser.add_argument("--out", default="", help="默认 outputs/ledger_<stage>.json")
    ledger_parser.set_defaults(func=_cmd_ledger)

    infer_parser = sub.add_parser("infer", help="批量推理（默认固定贪心）")
    infer_parser.add_argument("--config", default="configs/stage1_base.yaml")
    infer_parser.add_argument("--data-dir", default="")
    infer_parser.add_argument("--split", default="dev", choices=["dev", "quick100", "test"])
    infer_parser.add_argument("--prompt-mode", choices=PROMPT_MODES, help="调试或单列对照用的提示方式")
    infer_parser.add_argument("--model", default="")
    infer_parser.add_argument("--adapter", default="", help="LoRA adapter 目录；与 --model 同时给出时加载到该 base 上")
    infer_parser.add_argument("--limit", type=int, default=0)
    infer_parser.add_argument("--mock", action="store_true")
    infer_parser.add_argument("--constrained", action="store_true", help="单列实验，仅约束 JSON 结构和工具名称")
    infer_parser.add_argument("--sample-seed", type=int, help="仅 quick100，对照温度 0.7、top_p 0.9 的采样")
    infer_parser.add_argument("--out", required=True)
    infer_parser.set_defaults(func=_cmd_infer)

    eval_parser = sub.add_parser("evaluate", help="按五类错误判分")
    eval_parser.add_argument("--config", default="configs/eval.yaml")
    eval_parser.add_argument("--data-dir", default="")
    eval_parser.add_argument("--split", default="dev", choices=["dev", "quick100", "test"])
    eval_parser.add_argument("--pred", required=True)
    eval_parser.add_argument("--out", default="outputs/metrics.json")
    eval_parser.set_defaults(func=_cmd_evaluate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())


