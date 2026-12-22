import json

import pytest

from training.device_adaptation import build_device_data, scenario
from training.evaluate import load_cases
from training.mlx_device import parse_prediction, select_adapter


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


def test_adapter_selection_uses_validation_and_freezes_the_best_saved_checkpoint(tmp_path):
    adapters = tmp_path / "adapters"
    adapters.mkdir()
    (adapters / "adapter_config.json").write_text("{}")
    for step in (40, 80, 120):
        (adapters / f"{step:07d}_adapters.safetensors").write_bytes(str(step).encode())
    log = tmp_path / "log"
    log.write_text(" 1 val 1.00 1s\n 40 \x1b[1mval\x1b[0m 0.10 1s\n 80 val 0.20 1s\n 120 val 0.10 1s\n 160 val 0.01 1s\n")
    destination = tmp_path / "selected"
    selected = select_adapter(log, adapters, destination)
    assert selected["iteration"] == 40  # earliest tie; step 160 has no checkpoint
    assert (destination / "adapters.safetensors").read_bytes() == b"40"
    with pytest.raises(FileExistsError):
        select_adapter(log, adapters, destination)


def test_adapter_selection_requires_saved_validation_evidence(tmp_path):
    log = tmp_path / "log"
    log.write_text(" 40 val 0.10 1s\n")
    with pytest.raises(ValueError, match="no saved checkpoint"):
        select_adapter(log, tmp_path, tmp_path / "selected")


def test_behavior_flags_name_premature_stops_invented_tools_and_loops():
    from training.mlx_device import behavior_flags

    offered = {"inspect_app_ui", "set_app_window_minimized"}
    assert behavior_flags("Done, all saved.", "inspect_app_ui", "none", offered) == ["premature_stop"]
    invented = '<tool_call>{"name":"restore_app_window","arguments":{}}</tool_call>'
    assert behavior_flags(invented, "set_app_window_minimized", "restore_app_window", offered) == ["invented_tool"]
    loop = '<tool_call>\n' + '!{"name": "inspect_app_ui", "arguments": {"app": "Notes"}}\n' * 4
    assert behavior_flags(loop, "inspect_app_ui", "invalid", offered) == ["repeated_output"]
    assert "repeated_output" in behavior_flags("x" + "1" * 60, "none", "invalid", offered)
    assert behavior_flags("I can't do that safely.", "none", "none", offered) == []


def test_annotate_adds_behavior_counts_from_raw_outputs(tmp_path):
    from training.mlx_device import annotate

    build_device_data(tmp_path / "data")
    row = load_cases(tmp_path / "data" / "test.jsonl")[0]
    report = {"cases": [{"id": row["id"], "expected_tool": row["expected_tool"],
                         "actual_tool": "none", "raw_output": "Finished."}]}
    annotated = annotate(report, tmp_path / "data" / "test.jsonl")
    expected_flags = ["premature_stop"] if row["expected_tool"] != "none" else []
    assert annotated["cases"][0]["behavior"] == expected_flags
    assert annotated["behavior_counts"]["premature_stop"] == len(expected_flags)


def test_v2_keeps_the_v1_test_split_byte_for_byte(tmp_path):
    from training.device_adaptation import build_device_data_v2

    build_device_data(tmp_path / "v1")
    counts = build_device_data_v2(tmp_path / "v2")
    assert (tmp_path / "v1" / "test.jsonl").read_bytes() == (tmp_path / "v2" / "test.jsonl").read_bytes()
    assert counts["train"] > 900
    build_device_data_v2(tmp_path / "again")
    for split in ("train", "valid"):
        assert (tmp_path / "v2" / f"{split}.jsonl").read_bytes() == (tmp_path / "again" / f"{split}.jsonl").read_bytes()
    prompts = {}
    for split in ("train", "valid", "test"):
        for row in load_cases(tmp_path / "v2" / f"{split}.jsonl"):
            user = next(m["content"] for m in row["messages"] if m["role"] == "user")
            if split == "test":
                assert user not in prompts, row["id"]
            else:
                prompts[user] = split


def test_v2_scenarios_avoid_test_indices_and_teach_when_to_stop():
    from training.device_adaptation import scenario_v2

    for split, count in (("train", 48), ("valid", 6)):
        for number in range(count):
            rows = {row["id"].removeprefix(f"device2-{split}-{number:02d}-"): row
                    for row in scenario_v2(split, number)}
            assert int(rows["replace"]["expected_arguments"]["index"]) not in range(11, 17)
            for stage in ("done", "window-done"):
                assert rows[stage]["expected_tool"] == "none"
                previous = rows[stage]["messages"][-3]["tool_calls"][0]["function"]["name"]
                assert previous == "inspect_app_ui"


def test_v2_general_rows_teach_restore_and_optional_arguments():
    from training.device_adaptation import general_v2_rows

    rows = general_v2_rows()
    restore = [row for row in rows if "Restore" in row["messages"][0]["content"] or "back from the Dock" in row["messages"][0]["content"]]
    assert restore and all(row["expected_tool"] == "set_app_window_minimized"
                           and row["expected_arguments"]["state"] == "off" for row in restore)
    reads = [row for row in rows if row["expected_tool"] == "read_lines"]
    assert all({"start_line", "count"} <= row["expected_arguments"].keys() for row in reads)


def test_v2_training_rows_use_ollama_layout(tmp_path):
    from training.device_adaptation import build_device_data_v2

    build_device_data_v2(tmp_path / "v2")
    for split in ("train", "valid"):
        for row in load_cases(tmp_path / "v2" / f"{split}.jsonl"):
            for message in row["messages"]:
                for call in message.get("tool_calls", []):
                    text = call["function"]["arguments"]
                    assert text == json.dumps(json.loads(text), ensure_ascii=False, sort_keys=True,
                                              separators=(",", ":"))
            for tool in row["tools"]:
                parameters = tool["function"]["parameters"]
                assert "additionalProperties" not in parameters
                assert list(parameters["properties"]) == sorted(parameters["properties"])
                assert parameters.get("required") != []


def test_device_template_writes_compact_tools_once():
    import pytest
    from training.mlx_device import OLLAMA_TOOL_LINE, THINK_OFF, TOOL_LINE, device_template

    plain = device_template("a" + TOOL_LINE)
    assert plain == THINK_OFF + "a" + TOOL_LINE
    assert device_template(plain, ollama=True) == THINK_OFF + "a" + OLLAMA_TOOL_LINE
    with pytest.raises(ValueError, match="tool line"):
        device_template("no tools", ollama=True)


def test_v2_modelfile_renders_tools_as_json():
    from pathlib import Path

    text = (Path(__file__).parents[1] / "training" / "Modelfile.device-v2").read_text()
    template = text.split('TEMPLATE """')[1]
    assert "{{ json .Function }}" in template
    assert "{{ .Function }}" not in template
    assert "{{ json .Function.Arguments }}" in template


def test_v2_general_rows_do_not_echo_device_target_words():
    from training.device_adaptation import general_v2_rows

    for row in general_v2_rows():
        answer = row["messages"][-1].get("content") or ""
        assert "ready" not in answer.lower()
