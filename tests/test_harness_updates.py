import json
import io
import urllib.error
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


def test_coverage_can_audit_small_reviewed_batches(tmp_path):
    from training.coverage import summarize

    path = tmp_path / "reviewed.jsonl"
    path.write_text(json.dumps({
        "id": "status", "user": "show system information",
        "tool": "system_info", "arguments": {},
    }) + "\n")
    report = summarize(path)
    assert report["examples"] == 1
    assert "system_info" in report["underrepresented"]
    assert report["missing"]
    with pytest.raises(ValueError, match="positive integer"):
        summarize(path, minimum_per_tool=0)


def test_comparison_json_keeps_promotion_exit_status(tmp_path, monkeypatch, capsys):
    from training.compare_reports import main

    before = tmp_path / "before.json"
    after = tmp_path / "after.json"
    before.write_text(json.dumps({"cases": [row()]}))
    after.write_text(json.dumps({"cases": [row()]}))
    monkeypatch.setattr("sys.argv", ["compare", str(before), str(after), "--json"])
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["eligible"] is False
    assert "full tool and argument accuracy did not improve" in result["reasons"]


def test_case_latency_is_measured_with_monotonic_clock(tmp_path, monkeypatch):
    ticks = iter([100, 102.5])
    monkeypatch.setattr("training.evaluate.time.perf_counter", lambda: next(ticks))
    monkeypatch.setattr("training.evaluate.urllib.request.urlopen",
                        lambda *a, **k: io.BytesIO(b'{"message":{"content":"hello"}}'))
    report = evaluate(dataset(tmp_path), "model", "http://localhost")
    assert report["cases"][0]["elapsed_seconds"] == 2.5
    assert report["evaluated_seconds"] == 2.5


def test_macro_accuracy_weights_each_tool_equally():
    from training.evaluate import _build_report

    cases = [row("one", True), row("two", True),
             {**row("three"), "expected_tool": "read_file"}]
    report = _build_report("model", cases, "a" * 64)
    assert report["arguments_accuracy"] == 2 / 3
    assert report["macro_arguments_accuracy"] == 0.5
    assert report["per_tool_accuracy"]["read_file"]["arguments_accuracy"] == 0


def test_report_summarizes_transport_health(tmp_path, monkeypatch):
    responses = iter([OSError("temporary"), io.BytesIO(b'{"message":{"content":"hello"}}')])
    def respond(*args, **kwargs):
        value = next(responses)
        if isinstance(value, Exception):
            raise value
        return value
    monkeypatch.setattr("training.evaluate.urllib.request.urlopen", respond)
    report = evaluate(dataset(tmp_path), "model", "http://localhost", retries=1)
    assert report["response_errors"] == 0
    assert report["request_attempts"] == 2
    assert report["retried_cases"] == 1


def test_accuracy_gate_preserves_failed_report(tmp_path, monkeypatch):
    from training.evaluate import main

    path = dataset(tmp_path)
    output = tmp_path / "failed.json"
    monkeypatch.setattr("sys.argv", [
        "evaluate", str(path), "--model", "model", "--min-accuracy", "0.8",
        "--json-out", str(output),
    ])
    monkeypatch.setattr("training.evaluate.urllib.request.urlopen",
                        lambda *a, **k: io.BytesIO(b'{"message":{"content":" "}}'))
    with pytest.raises(SystemExit, match="below 80.0%"):
        main()
    assert json.loads(output.read_text())["arguments_accuracy"] == 0


def test_validate_only_does_not_need_model_or_network(tmp_path, monkeypatch, capsys):
    from training.evaluate import main

    path = dataset(tmp_path)
    monkeypatch.setattr("sys.argv", ["evaluate", str(path), "--validate-only"])
    monkeypatch.setattr("training.evaluate.urllib.request.urlopen",
                        lambda *a, **k: pytest.fail("validation contacted network"))
    main()
    output = json.loads(capsys.readouterr().out)
    assert output["total"] == 1
    assert len(output["dataset_digest"]) == 64


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_invalid_timeout_is_rejected_before_requests(tmp_path, timeout):
    with pytest.raises(ValueError, match="positive finite"):
        evaluate(dataset(tmp_path), "model", "http://localhost", timeout=timeout)


def test_configured_timeout_reaches_transport(tmp_path, monkeypatch):
    seen = []
    def respond(*args, **kwargs):
        seen.append(kwargs["timeout"])
        return io.BytesIO(b'{"message":{"content":"hello"}}')
    monkeypatch.setattr("training.evaluate.urllib.request.urlopen", respond)
    evaluate(dataset(tmp_path), "model", "http://localhost", timeout=2.5)
    assert seen == [2.5]


def test_failed_http_evaluation_closes_response(tmp_path, monkeypatch):
    body = io.BytesIO(b"not found")
    def fail(*args, **kwargs):
        raise urllib.error.HTTPError("http://localhost", 404, "missing", {}, body)
    monkeypatch.setattr("training.evaluate.urllib.request.urlopen", fail)
    report = evaluate(dataset(tmp_path), "model", "http://localhost")
    assert report["cases"][0]["error"]
    assert body.closed


def test_invalid_later_tool_call_is_a_response_error(tmp_path, monkeypatch):
    path = dataset(tmp_path)
    message = {"tool_calls": [
        {"function": {"name": "system_info", "arguments": {}}},
        {"function": {"name": "read_file", "arguments": "[]"}},
    ]}
    monkeypatch.setattr("training.evaluate.urllib.request.urlopen",
                        lambda *a, **k: io.BytesIO(json.dumps({"message": message}).encode()))
    report = evaluate(path, "model", "http://localhost")
    assert "not a JSON object" in report["cases"][0]["error"]


@pytest.mark.parametrize("message", [
    {"role": "user", "content": "hello"}, {"content": 0},
    {"content": "hello", "tool_calls": {}}, {"content": " "}, {},
])
def test_invalid_no_tool_reply_is_not_scored_correct(tmp_path, monkeypatch, message):
    path = dataset(tmp_path)
    monkeypatch.setattr("training.evaluate.urllib.request.urlopen",
                        lambda *a, **k: io.BytesIO(json.dumps({"message": message}).encode()))
    report = evaluate(path, "model", "http://localhost")
    assert report["tool_correct"] == 0
    assert report["cases"][0]["error"]


def test_resume_validation_precedes_requests_and_checkpoint_writes(tmp_path, monkeypatch):
    path = dataset(tmp_path)
    item = json.loads(path.read_text())
    second = {**item, "id": "two"}
    path.write_text(json.dumps(item) + "\n" + json.dumps(second) + "\n")
    checkpoint = tmp_path / "report.json"
    checkpoint.write_text("original")
    monkeypatch.setattr("training.evaluate.urllib.request.urlopen",
                        lambda *a, **k: pytest.fail("request before validation"))
    with pytest.raises(ValueError, match="resume label"):
        evaluate(path, "model", "http://localhost", checkpoint=checkpoint, prior={
            "model": "model", "cases": [{**row("two"), "expected_arguments": {"bad": "x"}}]
        })
    assert checkpoint.read_text() == "original"


def test_versioned_report_requires_dataset_identity():
    with pytest.raises(ValueError, match="requires a dataset digest"):
        compare({"report_version": 1, "cases": [row()]}, {"cases": [row(correct=True)]})


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), 0.9])
def test_compare_validates_accuracy_summary(value):
    with pytest.raises(ValueError, match="tool_accuracy"):
        compare({"cases": [row()], "tool_accuracy": value}, {"cases": [row(correct=True)]})


@pytest.mark.parametrize("fingerprint", ["", "bad", "A" * 64, 17])
def test_compare_refuses_matching_but_invalid_fingerprints(fingerprint):
    before = {**row(), "case_fingerprint": fingerprint}
    after = {**row(correct=True), "case_fingerprint": fingerprint}
    with pytest.raises(ValueError, match="fingerprint is invalid"):
        compare({"cases": [before]}, {"cases": [after]})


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
