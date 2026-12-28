from tool_sft.eval.scorer import score_dataset, score_one
from tool_sft.schemas import BenchmarkItem, Prediction, category_from_id


def _pred(calls, status="ok"):
    return Prediction(sample_id="simple_0", raw_output="", parse_status=status, calls=calls)


def _item(gt, sample_id="simple_0"):
    return BenchmarkItem(
        sample_id=sample_id,
        category=category_from_id(sample_id),
        query="q",
        tools=[],
        ground_truth=gt,
    )


def _call(name, **args):
    return {"name": name, "arguments": args}


def test_correct_call():
    item = _item([_call("f", x=[1])])
    result = score_one(item, _pred([_call("f", x=1)]))
    assert result.correct
    assert result.error_type == "correct"


def test_reordered_calls_are_correct():
    item = _item([_call("a", x=[1]), _call("b", y=[2])])
    result = score_one(item, _pred([_call("b", y=2), _call("a", x=1)]))
    assert result.correct


def test_irrelevance_empty_is_correct():
    result = score_one(_item([]), _pred([]))
    assert result.correct
    assert result.error_type == "correct"


def test_irrelevance_with_call_is_wrong_invocation():
    result = score_one(_item([]), _pred([_call("f", x=1)]))
    assert not result.correct
    assert result.error_type == "wrong_invocation"


def test_format_failure_is_not_correct_irrelevance():
    result = score_one(_item([]), _pred([], status="format_error"))
    assert not result.correct
    assert result.error_type == "format"


def test_missing_call_is_wrong_invocation():
    result = score_one(_item([_call("f", x=[1])]), _pred([]))
    assert result.error_type == "wrong_invocation"


def test_unknown_tool_is_tool_error():
    result = score_one(_item([_call("f", x=[1])]), _pred([_call("g", x=1)]))
    assert result.error_type == "tool"


def test_extra_duplicate_call_is_count_error():
    item = _item([_call("f", x=[1]), _call("f", x=[2])])
    result = score_one(item, _pred([_call("f", x=1), _call("f", x=2), _call("f", x=2)]))
    assert result.error_type == "count"


def test_argument_mismatch_is_param_error():
    item = _item([_call("f", x=[1])])
    result = score_one(item, _pred([_call("f", x=2)]))
    assert result.error_type == "param"


def test_unknown_tool_has_priority_over_count():
    item = _item([_call("f", x=[1])])
    result = score_one(item, _pred([_call("g", x=1), _call("h", x=2)]))
    assert result.error_type == "tool"


def test_dataset_metrics():
    items = [
        _item([_call("f", x=[1])], "simple_0"),
        _item([], "irrelevance_0"),
    ]
    predictions = [
        Prediction("simple_0", "", "ok", [_call("f", x=1)]),
        Prediction("irrelevance_0", "", "ok", []),
    ]
    metrics = score_dataset(items, predictions)
    assert metrics["overall"]["accuracy"] == 1.0
    assert metrics["per_category"]["simple"]["correct"] == 1

