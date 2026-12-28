import json

from tool_sft.data.build import (
    add_namespaces,
    build_stage3,
    dedup_samples,
    make_negative_samples,
    mask_function_names,
    verify_negative_rule,
    write_dataset,
)
from tool_sft.data.io import load_training
from tool_sft.data.prompt import format_user_content
from tool_sft.schemas import ToolSample

TOOLS = [
    {"name": "f", "description": "Do f", "parameters": {"x": {"type": "int"}}},
    {"name": "g", "description": "Do g", "parameters": {"y": {"type": "int"}}},
]


def _sample(index: int, target=None) -> ToolSample:
    target = target if target is not None else [{"name": "f", "arguments": {"x": 1}}]
    return ToolSample(
        sample_id=f"line_{index}",
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": format_user_content(TOOLS, "please do f with 1")},
            {"role": "assistant", "content": json.dumps(target)},
        ],
        tools=TOOLS,
        query="please do f with 1",
        target_calls=target,
    )


def test_negative_sample_removes_correct_tool_and_sets_empty_target():
    samples = [_sample(i) for i in range(10)]
    negatives = make_negative_samples(samples, ratio=0.5, seed=1, verifier=verify_negative_rule)
    assert len(negatives) == 5
    for negative in negatives:
        assert negative.target_calls == []
        assert all(tool["name"] != "f" for tool in negative.tools)
        assert "f" in negative.meta["removed_tools"]


def test_namespace_addition_updates_tools_and_targets():
    samples = [_sample(1)]
    results = add_namespaces(samples, prefix_prob=1.0, seed=2)
    assert all("." in tool["name"] for tool in results[0].tools)
    assert "." in results[0].target_calls[0]["name"]
    assistant = results[0].messages[-1]["content"]
    assert "." in json.loads(assistant)[0]["name"]


def test_function_masking_is_consistent():
    results = mask_function_names([_sample(1)], mask_prob=1.0, seed=3)
    assert results[0].tools[0]["name"] == "function_1"
    assert results[0].target_calls[0]["name"] == "function_1"


def test_dedup_keeps_first_query():
    samples = [_sample(1), _sample(2)]
    assert len(dedup_samples(samples)) == 1


def test_write_dataset_and_reload(tmp_path):
    path = tmp_path / "train.jsonl"
    manifest = write_dataset([_sample(1)], path, "stage2", "test")
    assert manifest["sample_count"] == 1
    assert path.exists()
    reloaded = load_training(path)
    assert reloaded[0].query == "please do f with 1"


def _stage3(tmp_path, **kwargs):
    initial = [_sample(i) for i in (1, 2, 3)]
    return build_stage3(initial, [], tmp_path / "stage3", seed=7, **kwargs)


def test_stage3_namespace_prob_zero_keeps_names(tmp_path):
    manifest = _stage3(tmp_path, namespace_prob=0.0)
    rows = load_training(tmp_path / "stage3" / "stage3.jsonl")
    for sample in rows:
        assert all("." not in tool["name"] for tool in sample.tools)
    assert "namespace=True/0.0" in manifest["notes"]


def test_stage3_namespace_prob_one_prefixes_everything(tmp_path):
    _stage3(tmp_path, namespace_prob=1.0)
    rows = load_training(tmp_path / "stage3" / "stage3.jsonl")
    for sample in rows:
        assert all("." in tool["name"] for tool in sample.tools)


def test_stage3_mask_ablation_rewrites_names(tmp_path):
    _stage3(tmp_path, namespace_prob=0.0, mask_prob=1.0)
    rows = load_training(tmp_path / "stage3" / "stage3.jsonl")
    assert rows[0].tools[0]["name"].startswith("function_")


