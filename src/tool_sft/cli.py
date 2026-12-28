"""命令行入口：数据审计、数据构造、开训检查、训练、推理、判分。"""

from __future__ import annotations

import argparse
import json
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
from .inference.generate import HFGenerator, MockGenerator, load_predictions, run_inference, save_predictions
from .train.formatting import preflight_check
from .train.sft import assert_same_base, meta_path, run_swift, write_swift_config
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
    # 阶段二也剔除异常调用样本并记录 manifest（原“原样写入”会把截断目标送进训练）
    stage2 = write_stage2(initial, out / "stage2", max_call_count=max_call_count)
    # 命名空间前缀优先用评测集真实前缀，避免训练/测试前缀分布不一致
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
        manifest["namespace_prefixes_source"] = "dev/test 真实前缀集合"
        manifest["namespace_prefixes"] = list(real_prefixes)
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
        args.model or config.get("model.base"), trust_remote_code=True
    )
    rows = read_jsonl(args.data)[: args.num_samples]
    report = preflight_check(tokenizer, rows, int(config.get("train.max_length", 4096)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"checked": report["checked"], "out": str(out)}, ensure_ascii=False, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    configs = [load_config(path) for path in args.config]
    assert_same_base(configs)
    config = configs[0]
    path = write_swift_config(config, args.dataset, args.output_dir, args.stage, args.out)
    code = run_swift(path, execute=args.execute)
    print(
        json.dumps(
            {
                "swift_config": str(path),
                "meta": str(meta_path(path)),
                "execute": args.execute,
                "exit_code": code,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return code


def _cmd_infer(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    root = _data_root(config, args.data_dir)
    items = load_benchmark(root, args.split)
    if args.limit:
        items = items[: args.limit]
    if args.mock:
        generator = MockGenerator()
    else:
        generator = HFGenerator(
            args.model or config.get("model.base"),
            max_new_tokens=int(config.get("inference.max_new_tokens", 512)),
            batch_size=int(config.get("inference.batch_size", 8)),
            adapter_path=args.adapter or None,
        )
    predictions = run_inference(items, generator)
    save_predictions(predictions, args.out)
    failed = sum(1 for p in predictions if p.parse_status != "ok")
    print(json.dumps({"predictions": len(predictions), "format_failures": failed, "out": args.out}, ensure_ascii=False, indent=2))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    root = _data_root(config, args.data_dir)
    exclude = bool(config.get("eval.exclude_quick100_from_dev_report", False))
    quick100 = load_quick100_ids(root)
    items = load_benchmark(root, args.split, exclude_quick100=exclude)
    predictions = load_predictions(args.pred)
    metrics = score_dataset(
        items,
        predictions,
        AliasTable(config.get("eval.aliases", {})),
        float(config.get("eval.numeric_tolerance", 0.0)),
    )
    # 记录 quick100 过滤口径，避免调试子集被重复计分
    excluded = sorted(quick100 & {p.sample_id for p in predictions}) if exclude else []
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
    (out.parent / "attribution.json").write_text(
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
    build_parser.add_argument("--pool-count", type=int, default=1000)
    build_parser.set_defaults(func=_cmd_build)

    preflight_parser = sub.add_parser("preflight", help="开训前编码抽检")
    preflight_parser.add_argument("--config", default="configs/stage2_lora.yaml")
    preflight_parser.add_argument("--data", default="data/versions/stage2/train.jsonl")
    preflight_parser.add_argument("--model", default="")
    preflight_parser.add_argument("--num-samples", type=int, default=3)
    preflight_parser.add_argument("--out", default="outputs/preflight.json")
    preflight_parser.set_defaults(func=_cmd_preflight)

    train_parser = sub.add_parser("train", help="生成/执行 ms-swift 训练配置")
    train_parser.add_argument("--config", nargs="+", default=["configs/stage2_lora.yaml"])
    train_parser.add_argument("--dataset", required=True)
    train_parser.add_argument("--output-dir", required=True)
    train_parser.add_argument("--stage", default="stage2")
    train_parser.add_argument("--out", default="outputs/swift_config.yaml", help="ms-swift 配置（YAML）；同目录另写一份 .meta.json 记录指纹与模板 hash")
    train_parser.add_argument("--execute", action="store_true")
    train_parser.set_defaults(func=_cmd_train)

    infer_parser = sub.add_parser("infer", help="批量推理（默认固定贪心）")
    infer_parser.add_argument("--config", default="configs/stage1_base.yaml")
    infer_parser.add_argument("--data-dir", default="")
    infer_parser.add_argument("--split", default="dev", choices=["dev", "test"])
    infer_parser.add_argument("--model", default="")
    infer_parser.add_argument("--adapter", default="", help="LoRA adapter 目录；与 --model 同时给出时加载到该 base 上")
    infer_parser.add_argument("--limit", type=int, default=0)
    infer_parser.add_argument("--mock", action="store_true")
    infer_parser.add_argument("--out", required=True)
    infer_parser.set_defaults(func=_cmd_infer)

    eval_parser = sub.add_parser("evaluate", help="按五类错误判分")
    eval_parser.add_argument("--config", default="configs/eval.yaml")
    eval_parser.add_argument("--data-dir", default="")
    eval_parser.add_argument("--split", default="dev", choices=["dev", "test"])
    eval_parser.add_argument("--pred", required=True)
    eval_parser.add_argument("--out", default="outputs/metrics.json")
    eval_parser.set_defaults(func=_cmd_evaluate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())


