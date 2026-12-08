from tool_sft.inference.generate import MockGenerator, load_predictions, run_inference, save_predictions
from tool_sft.schemas import BenchmarkItem


def _item():
    return BenchmarkItem(
        sample_id="simple_0",
        category="simple",
        query="factorial of 5",
        tools=[{"name": "factorial", "description": "factorial", "parameters": {}}],
        ground_truth=[{"name": "factorial", "arguments": {"n": [5]}}],
    )


def test_mock_inference_is_parseable():
    predictions = run_inference([_item()], MockGenerator())
    assert predictions[0].parse_status == "ok"
    assert predictions[0].calls == []


def test_prediction_roundtrip(tmp_path):
    predictions = run_inference([_item()], MockGenerator())
    path = tmp_path / "pred.jsonl"
    save_predictions(predictions, path)
    reloaded = load_predictions(path)
    assert reloaded[0].sample_id == "simple_0"
    assert reloaded[0].parse_status == "ok"
