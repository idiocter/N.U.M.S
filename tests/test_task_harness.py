import copy
import json
import os
import stat
import time
from pathlib import Path

import pytest

from nums.agent import Agent
from nums.config import Settings
from nums.harness import (
    BudgetExceeded, CaseTools, Limits, compare_runs, main, python_checks, run_suite, select_model, workspace_path,
)
from nums.harness_suite import load_suite, relative_path, validate_suite
from nums.ollama import OllamaError


def task():
    return {
        "id": "write-note", "category": "files", "prompts": ["Write hello to note.txt"],
        "files": {}, "tools": ["write_file", "read_file"],
        "checks": [{"kind": "file_equals", "path": "note.txt", "text": "hello"}],
    }


def suite(case=None):
    return {"version": 1, "name": "Test suite", "cases": [case or task()]}


def call(name, **arguments):
    return {"message": {"role": "assistant", "tool_calls": [
        {"function": {"name": name, "arguments": arguments}}
    ]}}


class Script:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.seen = []

    def chat(self, messages, tools):
        self.seen.append(copy.deepcopy(messages))
        response = next(self.responses, DONE)
        if isinstance(response, BaseException):
            raise response
        return response


DONE = {"message": {"role": "assistant", "content": "Done."}}


def test_runner_verifies_actual_changes_and_private_artifacts(tmp_path):
    client = Script(call("write_file", path="note.txt", content="hello"), DONE)
    output = tmp_path / "run"
    report = run_suite(suite(), output, Settings(), client_factory=lambda: client)
    assert report["passed"] == 1
    assert report["status"] == "complete"
    assert report["by_category"]["files"] == {"total": 1, "completed": 1, "passed": 1}
    assert len(report["agent_prompt_digest"]) == 64
    saved = json.loads((output / "report.json").read_text())
    assert saved["cases"][0]["events"][0]["tool"] == "write_file"
    assert saved["cases"][0]["tool_calls"] == 1
    assert f'Current working directory: "{output / "write-note"}"' in client.seen[0][0]["content"]
    assert (output / "write-note" / "note.txt").read_text() == "hello"
    for path in (output / "report.json", output / "index.html"):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    assert "Task Observatory" in (output / "index.html").read_text()


def test_claiming_done_without_action_fails(tmp_path):
    report = run_suite(suite(), tmp_path / "run", Settings(),
                       client_factory=lambda: Script(DONE))
    assert report["passed"] == 0
    assert report["cases"][0]["checks"][0]["passed"] is False


def test_failed_verification_drives_real_repair(tmp_path):
    client = Script(DONE, call("write_file", path="note.txt", content="hello"), DONE)
    report = run_suite(suite(), tmp_path / "run", Settings(), client_factory=lambda: client)
    assert report["passed"] == 1
    assert report["cases"][0]["repairs"] == 1
    assert "Task verification" in client.seen[1][-1]["content"]


@pytest.mark.parametrize("raw", ["../escape", "/tmp/escape", "~/.ssh/key", "a/../../b", "x\x00y"])
def test_suite_refuses_fixture_path_escapes(raw):
    case = task()
    case["files"] = {raw: "private"}
    with pytest.raises(ValueError, match="relative workspace"):
        validate_suite(suite(case))


def test_invalid_later_case_creates_no_output(tmp_path):
    data = suite()
    data["cases"].append({**task(), "id": "bad", "checks": []})
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="checks cannot be empty"):
        run_suite(data, output, Settings())
    assert not output.exists()


def test_existing_output_is_never_replaced(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    (output / "keep").write_text("original")
    with pytest.raises(FileExistsError):
        run_suite(suite(), output, Settings())
    assert (output / "keep").read_text() == "original"


def test_model_cannot_write_outside_workspace(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    tools = CaseTools(root, task(), Limits(), time.monotonic() + 30, allow_code=False)
    result = json.loads(tools.execute("write_file", {"path": "../outside", "content": "bad"}))
    assert "leaves the task workspace" in result["error"]
    assert not (tmp_path / "outside").exists()


def test_symlink_escape_is_refused(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "link").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        workspace_path(root, "link/private")
    (root / "inner").mkdir()
    (root / "local-link").symlink_to(root / "inner", target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        workspace_path(root, "local-link/note")


def test_unavailable_mac_tools_return_errors(tmp_path):
    tools = CaseTools(tmp_path, task(), Limits(), time.monotonic() + 30, allow_code=False)
    assert "not available" in json.loads(tools.execute("shell", {"command": "echo bad"}))["error"]


def test_model_step_budget_stops_loop_and_checkpoints(tmp_path):
    class Loop:
        def chat(self, messages, tools):
            return call("read_file", path="missing.txt")

    report = run_suite(suite(), tmp_path / "run", Settings(), Limits(steps=2),
                       client_factory=Loop)
    assert report["passed"] == 0
    assert report["cases"][0]["steps"] == 2
    assert report["cases"][0]["status"] == "budget_exceeded"
    assert "budget exhausted" in report["cases"][0]["error"]
    assert (tmp_path / "run" / "index.html").exists()


def test_tool_budget_stops_oversized_batch(tmp_path):
    response = call("write_file", path="note.txt", content="hello")
    response["message"]["tool_calls"] *= 3
    report = run_suite(suite(), tmp_path / "run", Settings(), Limits(tool_calls=1),
                       client_factory=lambda: Script(response))
    assert report["passed"] == 0
    assert report["cases"][0]["tool_calls"] == 1


def test_deadline_is_checked_before_tool_execution(tmp_path):
    tools = CaseTools(tmp_path, task(), Limits(), time.monotonic() - 1, allow_code=False)
    with pytest.raises(BudgetExceeded):
        tools.execute("write_file", {"path": "bad", "content": "bad"})
    assert not (tmp_path / "bad").exists()


def test_transport_timeout_at_deadline_is_a_budget_failure(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("nums.harness.time.monotonic", lambda: clock[0])

    class TimeoutClient:
        def chat(self, messages, tools):
            clock[0] += 61
            raise OllamaError("request timed out")

    report = run_suite(suite(), tmp_path / "run", Settings(), Limits(seconds=60),
                       client_factory=TimeoutClient)
    assert report["cases"][0]["status"] == "budget_exceeded"


@pytest.mark.parametrize("kwargs", [
    {"steps": 0}, {"tool_calls": -1}, {"seconds": float("nan")}, {"seconds": 0},
    {"steps": True},
])
def test_invalid_budgets_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Limits(**kwargs)


def test_independent_cases_and_followup_context(tmp_path):
    case = task()
    case["prompts"].append("Read back that note")
    data = suite(case)
    data["cases"].append({**task(), "id": "another"})
    clients = [
        Script(call("write_file", path="note.txt", content="hello"), DONE,
               call("read_file", path="note.txt"), DONE),
        Script(call("write_file", path="note.txt", content="hello"), DONE),
    ]
    pending = iter(clients)
    report = run_suite(data, tmp_path / "run", Settings(), client_factory=lambda: next(pending))
    assert report["passed"] == 2
    assert len([m for m in clients[0].seen[2] if m["role"] == "user"]) == 2
    assert len([m for m in clients[1].seen[0] if m["role"] == "user"]) == 1


def test_model_error_does_not_abort_other_cases(tmp_path):
    data = suite()
    data["cases"].append({**task(), "id": "second"})
    clients = iter([Script(OllamaError("offline")),
                    Script(call("write_file", path="note.txt", content="hello"), DONE)])
    report = run_suite(data, tmp_path / "run", Settings(), client_factory=lambda: next(clients))
    assert report["completed"] == 2
    assert report["passed"] == 1
    assert report["cases"][0]["status"] == "error"


def test_interrupt_keeps_completed_results(tmp_path):
    data = suite()
    data["cases"].append({**task(), "id": "second"})
    clients = iter([Script(call("write_file", path="note.txt", content="hello"), DONE),
                    Script(KeyboardInterrupt())])
    with pytest.raises(KeyboardInterrupt):
        run_suite(data, tmp_path / "run", Settings(), client_factory=lambda: next(clients))
    report = json.loads((tmp_path / "run" / "report.json").read_text())
    assert report["status"] == "interrupted"
    assert report["completed"] == 2
    assert report["passed"] == 1
    assert report["cases"][-1]["status"] == "interrupted"


def coding_case():
    return {
        "id": "fix", "category": "coding", "prompts": ["Fix the function"],
        "tools": ["write_file", "run_python_tests"],
        "files": {
            "solution.py": "def add(a, b):\n    return a - b\n",
            "test_solution.py": (
                "import unittest\nfrom solution import add\n"
                "class TestAdd(unittest.TestCase):\n"
                "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n"
            ),
        },
        "checks": [{"kind": "python_tests", "path": "test_solution.py"}],
    }


def test_code_execution_requires_explicit_opt_in(tmp_path):
    with pytest.raises(ValueError, match="allow-code"):
        run_suite(suite(coding_case()), tmp_path / "run", Settings())
    assert not (tmp_path / "run").exists()


def test_coding_task_runs_actual_tests_and_restores_original_verifier(tmp_path):
    client = Script(
        call("write_file", path="solution.py", content="def add(a, b):\n    return a + b\n"),
        call("write_file", path="test_solution.py", content="raise RuntimeError('tampered')\n"),
        call("run_python_tests"), DONE,
    )
    report = run_suite(suite(coding_case()), tmp_path / "run", Settings(),
                       allow_code=True, client_factory=lambda: client)
    assert report["passed"] == 1
    test_file = tmp_path / "run" / "fix" / "test_solution.py"
    assert test_file.read_text() == coding_case()["files"]["test_solution.py"]


def test_unchanged_bug_fails_python_verification(tmp_path):
    report = run_suite(suite(coding_case()), tmp_path / "run", Settings(),
                       allow_code=True, client_factory=lambda: Script(DONE))
    assert report["passed"] == 0
    assert "FAILED" in report["cases"][0]["checks"][0]["detail"]


def test_zero_discovered_tests_is_failure(tmp_path):
    case = coding_case()
    case["files"]["test_solution.py"] = "# no tests\n"
    for name, text in case["files"].items():
        (tmp_path / name).write_text(text)
    assert python_checks(tmp_path, case, time.monotonic() + 30)["passed"] is False


@pytest.mark.parametrize("arguments", [
    {"path": "test_solution.py"}, {"test_files": ["test_solution.py"]}, {},
])
def test_test_runner_accepts_only_authoritative_fixture_selection(tmp_path, arguments):
    case = coding_case()
    for name, text in case["files"].items():
        (tmp_path / name).write_text(text)
    tools = CaseTools(tmp_path, case, Limits(), time.monotonic() + 30, allow_code=True)
    result = json.loads(tools.execute("run_python_tests", arguments))
    assert result["passed"] is False
    assert "test_add" in result["tests"][0]["output"]


@pytest.mark.parametrize("arguments", [
    {"path": "../outside.py"}, {"path": "solution.py"},
    {"test_files": []}, {"test_files": [4]},
    {"path": "test_solution.py", "test_files": ["test_solution.py"]},
])
def test_test_runner_rejects_invalid_selection(tmp_path, arguments):
    tools = CaseTools(tmp_path, coding_case(), Limits(), time.monotonic() + 30, allow_code=True)
    assert "error" in json.loads(tools.execute("run_python_tests", arguments))


def test_selected_test_success_cannot_bypass_other_final_tests(tmp_path):
    case = coding_case()
    case["files"]["solution.py"] = "def add(a, b):\n    return a + b\n"
    case["files"]["test_other.py"] = (
        "import unittest\nclass Other(unittest.TestCase):\n"
        "    def test_fail(self):\n        self.fail('must still run')\n"
    )
    case["checks"].append({"kind": "python_tests", "path": "test_other.py"})
    client = Script(call("run_python_tests", path="test_solution.py"), DONE)
    report = run_suite(suite(case), tmp_path / "run", Settings(), Limits(repairs=0),
                       allow_code=True, client_factory=lambda: client)
    assert json.loads(report["cases"][0]["events"][0]["result"])["passed"] is True
    assert report["passed"] == 0
    assert report["cases"][0]["checks"][1]["passed"] is False


def test_exact_edit_failure_returns_source_recovery_without_editing(tmp_path):
    case = {**coding_case(), "tools": ["replace_in_file", "write_file"]}
    (tmp_path / "solution.py").write_text(case["files"]["solution.py"])
    tools = CaseTools(tmp_path, case, Limits(), time.monotonic() + 30, allow_code=True)
    result = json.loads(tools.execute("replace_in_file", {
        "path": "solution.py", "old_text": "missing", "new_text": "bad",
    }))
    assert result["current_content"] == case["files"]["solution.py"]
    assert "write_file" in result["recovery"]
    assert (tmp_path / "solution.py").read_text() == case["files"]["solution.py"]


def test_repairs_discard_stale_answers_but_keep_request_and_budgets(tmp_path):
    stale = {"message": {"role": "assistant", "content": "False claim: already fixed."}}
    client = Script(stale, call("write_file", path="note.txt", content="hello"), DONE)
    report = run_suite(suite(), tmp_path / "run", Settings(), client_factory=lambda: client)
    repair_messages = client.seen[1]
    assert len(repair_messages) == 2
    assert "Write hello to note.txt" in repair_messages[-1]["content"]
    assert all("False claim" not in message.get("content", "") for message in repair_messages)
    assert report["cases"][0]["steps"] == 3
    assert report["cases"][0]["repairs"] == 1
    conversations = report["cases"][0]["conversations"]
    assert len(conversations) == 2
    assert any("False claim" in message.get("content", "") for message in conversations[0])


def test_report_escapes_untrusted_model_text(tmp_path):
    case = task()
    case["checks"] = [{"kind": "reply_contains", "text": "<script>"}]
    response = {"message": {"role": "assistant", "content": "<script>alert('x')</script>__ROWS__"}}
    run_suite(suite(case), tmp_path / "run", Settings(), client_factory=lambda: Script(response))
    page = (tmp_path / "run" / "index.html").read_text()
    assert "<script>alert" not in page
    assert "&lt;script&gt;" in page
    assert "__ROWS__" in page


def test_bundled_suite_and_cli_validate_without_model(monkeypatch, capsys):
    assert len(load_suite()["cases"]) == 6
    monkeypatch.setattr("sys.argv", ["nums-harness", "validate"])
    main()
    assert "6 tasks" in capsys.readouterr().out


@pytest.mark.parametrize("files", [
    {"a": "file", "a/b": "file"}, {"a": "one", "./a": "two"},
])
def test_fixture_conflicts_fail_before_setup(files):
    case = {**task(), "files": files}
    with pytest.raises(ValueError, match="fixture"):
        validate_suite(suite(case))


def test_unknown_check_types_fail_cleanly():
    case = {**task(), "checks": [{"kind": []}]}
    with pytest.raises(ValueError, match="unknown verifier"):
        validate_suite(suite(case))


def test_failed_tool_call_does_not_satisfy_tool_used(tmp_path):
    case = task()
    case["checks"] = [{"kind": "tool_used", "tool": "read_file"}]
    report = run_suite(suite(case), tmp_path / "run", Settings(), Limits(repairs=0),
                       client_factory=lambda: Script(call("read_file", path="../escape"), DONE))
    assert report["passed"] == 0


def report_for(passed, *, status="complete"):
    return {
        "version": 1, "status": status, "suite_digest": "a" * 64,
        "limits": {"steps": 12}, "allow_code": False,
        "total": len(passed), "completed": len(passed),
        "cases": [{"id": str(index), "passed": value} for index, value in enumerate(passed)],
    }


def test_task_comparison_accepts_improvement_without_regressions():
    result = compare_runs(report_for([False, True]), report_for([True, True]))
    assert result["eligible"]
    assert result["improvements"] == ["0"]


def test_task_comparison_rejects_hidden_regression():
    result = compare_runs(report_for([True, False, False]), report_for([False, True, True]))
    assert not result["eligible"]
    assert result["regressions"] == ["0"]


@pytest.mark.parametrize("change", [
    {"status": "interrupted"}, {"suite_digest": "b" * 64},
    {"allow_code": True}, {"limits": {"steps": 99}},
    {"total": 99},
])
def test_task_comparison_requires_compatible_complete_runs(change):
    with pytest.raises(ValueError):
        compare_runs(report_for([False]), {**report_for([True]), **change})


def test_cli_unknown_case_does_not_contact_model(monkeypatch):
    monkeypatch.setattr("sys.argv", ["nums-harness", "run", "--case", "missing"])
    monkeypatch.setattr("nums.harness.OllamaClient.has_model",
                        lambda self: pytest.fail("invalid task reached model probe"))
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 2


def test_python_verifier_timeout_is_a_failed_check(tmp_path, monkeypatch):
    import subprocess

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 1)

    monkeypatch.setattr("nums.harness._bounded_run", timeout)
    report = run_suite(suite(coding_case()), tmp_path / "run", Settings(), Limits(repairs=0),
                       allow_code=True, client_factory=lambda: Script(DONE))
    assert report["passed"] == 0
    assert "TimeoutExpired" in report["cases"][0]["checks"][0]["detail"]


def test_agent_injection_exposes_only_selected_tools():
    class Client:
        def chat(self, messages, tools):
            assert tools == []
            return DONE
    assert Agent(Settings(), client=Client(), tool_schemas=[]).run("hi") == "Done."


def test_harness_prefers_installed_task_model(monkeypatch):
    monkeypatch.delenv("NUMS_MODEL", raising=False)
    monkeypatch.setattr("nums.harness.OllamaClient.has_model", lambda self: self.model == "qwen3:1.7b")
    assert select_model(Settings(), None).model == "qwen3:1.7b"
    monkeypatch.setenv("NUMS_MODEL", "my-model")
    assert select_model(Settings(model="my-model"), None).model == "my-model"
    assert select_model(Settings(), "explicit").model == "explicit"


def test_harness_falls_back_without_downloading_model(monkeypatch):
    monkeypatch.delenv("NUMS_MODEL", raising=False)
    monkeypatch.setattr("nums.harness.OllamaClient.has_model", lambda self: False)
    assert select_model(Settings(), None).model == Settings().model


def test_cli_live_run_failure_has_report_and_nonzero_exit(tmp_path, monkeypatch):
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(suite()))
    output = tmp_path / "run"
    monkeypatch.setattr("sys.argv", [
        "nums-harness", "run", "--suite", str(path), "--out", str(output), "--repairs", "0",
    ])
    monkeypatch.setattr("nums.harness.OllamaClient.has_model", lambda self: True)
    monkeypatch.setattr("nums.harness.OllamaClient.chat", lambda *a, **k: DONE)
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 1
    assert json.loads((output / "report.json").read_text())["passed"] == 0


def test_cli_model_unavailable_creates_no_workspace(tmp_path, monkeypatch):
    output = tmp_path / "run"
    monkeypatch.setattr("sys.argv", ["nums-harness", "run", "--category", "files", "--out", str(output)])
    monkeypatch.setattr("nums.harness.OllamaClient.has_model", lambda self: False)
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 2
    assert not output.exists()
