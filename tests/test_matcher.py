from tool_sft.eval.matcher import AliasTable, argument_matches, call_matches, match_report


def _call(name: str, **arguments):
    return {"name": name, "arguments": arguments}


def test_namespace_prefix_is_ignored():
    assert call_matches(_call("math.factorial", number=5), _call("factorial", number=[5]))
    assert call_matches(_call("factorial", number=5), _call("math.factorial", number=[5]))


def test_alias_table_maps_names():
    aliases = AliasTable({"find_closest_by_name": "find_closest"})
    assert call_matches(_call("find_closest_by_name", q="a"), _call("find_closest", q=["a"]), aliases)


def test_accepted_values_are_lists_not_required_lists():
    assert argument_matches(5, [5])
    assert argument_matches("units", ["units", ""])
    assert not argument_matches("km", ["units", ""])


def test_json_types_are_preserved():
    assert not argument_matches("5", [5])
    assert not argument_matches(True, [1])
    assert argument_matches(5.0, [5], numeric_tolerance=0.0)


def test_optional_argument_can_be_omitted_when_empty_string_allowed():
    gt = {"name": "f", "arguments": {"x": [1], "unit": ["units", ""]}}
    assert call_matches(_call("f", x=1), gt)


def test_extra_argument_is_rejected():
    gt = {"name": "f", "arguments": {"x": [1]}}
    assert not call_matches(_call("f", x=1, y=2), gt)


def test_multiple_calls_can_be_reordered():
    pred = [_call("a", x=1), _call("b", y=2)]
    gt = [_call("b", y=[2]), _call("a", x=[1])]
    report = match_report(pred, gt)
    assert report.full_matched == 2
    assert report.name_matched == 2


def test_duplicate_calls_need_one_to_one_matching():
    pred = [_call("a", x=1), _call("a", x=2)]
    gt = [_call("a", x=[1]), _call("a", x=[2])]
    assert match_report(pred, gt).full_matched == 2

    wrong = [_call("a", x=1), _call("a", x=1)]
    assert match_report(wrong, gt).full_matched == 1
