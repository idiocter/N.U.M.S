import json
import math
from contextlib import nullcontext

import pytest

from training.compare_reports import compare
from training.evaluate import evaluate


def row(identifier="one", correct=False):
    return {
        "id": identifier, "expected_tool": "none", "expected_arguments": {},
        "tool_correct": correct, "arguments_correct": correct,
    }


def dataset(tmp_path):
    path = tmp_path / "test.jsonl"
    path.write_text(json.dumps({
        "id": "one", "messages": [{"role": "user", "content": "hi"},
                                  {"role": "assistant", "content": "hello"}],
        "tools": [], "expected_tool": "none", "expected_arguments": {},
    }) + "\n")
    return path


@pytest.mark.parametrize("change", [
    {"id": " "}, {"expected_tool": []}, {"expected_arguments": []}, {"error": {}},
])
def test_compare_checks_label_fields(change):
    with pytest.raises(ValueError):
        compare({"cases": [{**row(), **change}]}, {"cases": [row(correct=True)]})


@pytest.mark.parametrize("report", [[], None, "bad"])
def test_compare_rejects_nonobject_reports(report):
    with pytest.raises(ValueError, match="JSON object"):
        compare(report, {"cases": [row()]})
