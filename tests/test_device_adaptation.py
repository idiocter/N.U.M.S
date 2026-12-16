import json

import pytest

from training.device_adaptation import build_device_data, scenario
from training.evaluate import load_cases
from training.mlx_device import parse_prediction


def test_device_data_is_deterministic_and_scenarios_stay_in_one_split(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    assert build_device_data(first) == build_device_data(second)
    groups = {}
    for split in ("train", "valid", "test"):
        assert (first / f"{split}.jsonl").read_bytes() == (second / f"{split}.jsonl").read_bytes()
        for row in load_cases(first / f"{split}.jsonl"):
            assert all("content" in message for message in row["messages"])
            group = row.get("group")
            if group:
                assert groups.setdefault(group, split) == split
    with pytest.raises(FileExistsError):
        build_device_data(first)


def test_corrected_indices_come_from_inspection_and_test_layouts_are_unseen():
    indices = {}
    for split in ("train", "valid", "test"):
        indices[split] = set()
        for number in range(6):
            rows = scenario(split, number)
            for row in rows:
                if row["id"].endswith("-correct-index"):
                    args = row["expected_arguments"]
                    indices[split].add(args["index"])
                    inspection = json.loads(row["messages"][3]["content"])["output"]
                    assert f"{args['index']}\tAXTextArea\t" in inspection
                    assert "label" not in args
    assert indices["train"].isdisjoint(indices["test"])


@pytest.mark.parametrize("output", ["", "<tool_call>{}", "<tool_call>[]</tool_call>",
    '{"name":"inspect_app_ui","arguments":{}}',
    '<tool_call>{"name":"a","arguments":[]}</tool_call>',
    '<tool_call>{"name":"a","arguments":{}}</tool_call>' * 2])
def test_mlx_scoring_rejects_invalid_or_multiple_next_actions(output):
    with pytest.raises((ValueError, TypeError)):
        parse_prediction(output)


def test_mlx_scoring_parses_tool_calls_and_plain_answers():
    assert parse_prediction('<tool_call>{"name":"inspect_app_ui","arguments":{"app":"TextEdit"}}</tool_call>') == ("inspect_app_ui", {"app": "TextEdit"})
    assert parse_prediction("The fixture is missing; I stopped.") == ("none", {})
