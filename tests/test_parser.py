from tool_sft.eval.parser import parse_prediction


def test_leading_whitespace_is_allowed():
    result = parse_prediction('  \n [{"name":"f","arguments":{}}]')
    assert result.ok
    assert result.calls[0]["name"] == "f"


def test_early_stop_after_closed_array():
    result = parse_prediction('[{"name":"f","arguments":{}}] trailing explanation')
    assert result.ok
    assert len(result.calls) == 1


def test_preface_text_is_rejected():
    result = parse_prediction('Here is the answer: [{"name":"f","arguments":{}}]')
    assert not result.ok
    assert result.error == "preface_or_not_array"


def test_code_fence_is_rejected():
    result = parse_prediction('```json\n[{"name":"f","arguments":{}}]\n```')
    assert not result.ok
    assert result.error == "code_fence"


def test_unclosed_array_is_not_repaired():
    result = parse_prediction('[{"name":"f","arguments":{}}')
    assert not result.ok
    assert result.error == "unclosed_array"


def test_nested_array_is_not_cut_at_first_bracket():
    raw = '[{"name":"f","arguments":{"items":[1,[2,3]]}}]'
    result = parse_prediction(raw)
    assert result.ok
    assert result.calls[0]["arguments"]["items"] == [1, [2, 3]]


def test_brackets_inside_strings_do_not_break_scanning():
    raw = '[{"name":"f","arguments":{"pattern":"[a-z]]"}}]'
    result = parse_prediction(raw)
    assert result.ok
    assert result.calls[0]["arguments"]["pattern"] == "[a-z]]"


def test_empty_array_is_valid():
    result = parse_prediction("[]")
    assert result.ok
    assert result.calls == []


def test_empty_output_is_format_failure():
    assert parse_prediction("") .error == "empty_output"
    assert parse_prediction("   ").error == "empty_output"


def test_call_missing_arguments_is_rejected():
    result = parse_prediction('[{"name":"f"}]')
    assert not result.ok
    assert result.error == "call_missing_name_or_arguments"
