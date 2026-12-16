import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from nums.config import Settings
from nums.harness import CaseTools, Limits, compare_runs, main, run_suite
from nums.harness_device import (
    CLOSE, OPEN, PREFLIGHT, SNAPSHOT, WAIT_DOCUMENT, DeviceBlocked, DeviceSession, device_preflight,
)
from nums.harness_suite import load_suite, validate_suite


def device_suite():
    return load_suite(Path(__file__).resolve().parents[1] / "src/nums/harness_device_tasks.json")


def call(name, **args):
    return {"message": {"role": "assistant", "tool_calls": [
        {"function": {"name": name, "arguments": args}}
    ]}}


DONE = {"message": {"role": "assistant", "content": "Verified."}}


class Script:
    def __init__(self, *responses):
        self.responses = iter(responses)

    def chat(self, messages, tools):
        return next(self.responses, DONE)


class Desktop:
    """Deterministic OS boundary; real permission and AppleScript checks are separate."""
    def __init__(self, monkeypatch):
        self.commands = []
        self.actions = []
        self.path = None
        self.opened = False
        self.state = {
            "window": "", "text": "", "modified": False, "minimized": False,
            "frontmost": True, "width": 800, "height": 600, "x": 50, "y": 50,
        }
        monkeypatch.setattr("nums.harness_device.platform.system", lambda: "Darwin")
        monkeypatch.setattr("nums.harness_device._run", self.run)
        monkeypatch.setattr("nums.harness_device.MacTools.execute",
                            lambda executor, name, args: self.execute(name, args))

    def run(self, command, **kwargs):
        self.commands.append(command)
        script = command[2]
        if command[0] == "open":
            self.path = Path(command[3])
            self.opened = True
            self.state.update(window=self.path.name, text=self.path.read_text())
            output = ""
        elif script == PREFLIGHT:
            output = "AX_READ_OK:1"
        elif script == OPEN:
            output = "Ready to open fixture"
        elif script == WAIT_DOCUMENT:
            output = self.state["window"]
        elif script == SNAPSHOT:
            if not self.opened:
                return json.dumps({"exit_code": 1, "error": "fixture closed"})
            output = json.dumps(self.state)
        elif script == CLOSE:
            assert command[3] == str(self.path)
            self.opened = False
            output = "Closed only the harness fixture"
        else:
            pytest.fail("unexpected native script")
        return json.dumps({"exit_code": 0, "output": output})

    def execute(self, name, args):
        assert args["app"] == "TextEdit"
        self.actions.append((name, dict(args)))
        output = "ok"
        if name == "inspect_app_ui":
            output = f"Window: {self.state['window']}\n1\tAXTextArea\t\tdocument text\tenabled\t"
        elif name == "replace_app_text":
            self.state.update(text=args["text"], modified=True)
        elif name == "press_app_key" and args["key"] == "s":
            self.path.write_text(self.state["text"])
            self.state["modified"] = False
        elif name == "resize_app_window":
            self.state.update(width=int(args["width"]), height=int(args["height"]))
        elif name == "set_app_window_minimized":
            self.state.update(minimized=args["state"] == "on", frontmost=False)
        elif name == "focus_app_window":
            self.state["frontmost"] = True
        return json.dumps({"exit_code": 0, "output": output})


@pytest.mark.parametrize("allow_code", [False, True])
def test_device_suite_validates_offline_and_requires_opt_in(tmp_path, allow_code):
    suite = device_suite()
    assert len(suite["cases"]) == 2
    with pytest.raises(ValueError, match="allow-device"):
        run_suite(suite, tmp_path / "run", Settings(), allow_code=allow_code)
    assert not (tmp_path / "run").exists()


def test_unsupported_platform_reports_actionable_block(monkeypatch):
    monkeypatch.setattr("nums.harness_device.platform.system", lambda: "Linux")
    assert device_preflight()["ready"] is False


def test_disabled_accessibility_is_not_a_model_failure(tmp_path, monkeypatch):
    monkeypatch.setattr("nums.harness_device.platform.system", lambda: "Darwin")
    monkeypatch.setattr("nums.harness_device._run",
                        lambda *a, **k: json.dumps({
                            "exit_code": 1,
                            "output": "osascript is not allowed assistive access. (-1728)",
                        }))
    class NoModel:
        def chat(self, *args):
            pytest.fail("blocked device task reached model")
    report = run_suite(device_suite(), tmp_path / "run", Settings(),
                       allow_device=True, client_factory=NoModel)
    assert report["passed"] == 0
    assert all(case["status"] == "blocked" for case in report["cases"])
    assert all(case["steps"] == 0 for case in report["cases"])
    assert all(case["device"]["cleanup"]["ok"] for case in report["cases"])
    assert all("Accessibility" in case["error"] for case in report["cases"])


def test_ui_edit_save_and_window_actions_have_independent_checks(tmp_path, monkeypatch):
    desktop = Desktop(monkeypatch)
    suite = device_suite()
    first, second = [case["device"]["document"] for case in suite["cases"]]
    clients = iter([
        Script(
            call("inspect_app_ui", app="TextEdit"),
            call("replace_app_text", app="TextEdit", window=first, role="AXTextArea",
                 index="1", text="NUMS device control verified.\n"),
            call("press_app_key", app="TextEdit", window=first, key="s", modifiers="command"),
            DONE,
        ),
        Script(
            call("resize_app_window", app="TextEdit", window=second, width="640", height="480"),
            call("set_app_window_minimized", app="TextEdit", window=second, state="on"),
            call("set_app_window_minimized", app="TextEdit", window=second, state="off"),
            call("focus_app_window", app="TextEdit", window=second), DONE,
        ),
    ])
    report = run_suite(suite, tmp_path / "run", Settings(), allow_device=True,
                       client_factory=lambda: next(clients))
    assert report["passed"] == 2
    assert not desktop.opened
    assert all(case["device"]["before"] for case in report["cases"])
    assert all(case["device"]["cleanup"]["ok"] for case in report["cases"])
    event = report["cases"][0]["events"][1]
    assert event["before_ui"]["text"] == "Original harness text.\n"
    assert event["after_ui"]["text"] == "NUMS device control verified.\n"
    assert (tmp_path / "run/textedit-replace-save" / first).read_text() == "NUMS device control verified.\n"


def session(tmp_path, monkeypatch):
    desktop = Desktop(monkeypatch)
    case = device_suite()["cases"][0]
    path = tmp_path / case["device"]["document"]
    path.write_text(case["files"][path.name])
    instance = DeviceSession(tmp_path, case["device"])
    instance.setup()
    return desktop, instance


@pytest.mark.parametrize("args", [
    {"app": "Finder", "window": "other", "role": "AXTextArea", "index": "1", "text": "bad"},
    {"app": "TextEdit", "window": "personal.txt", "role": "AXTextArea", "index": "1", "text": "bad"},
])
def test_other_app_or_document_is_refused(tmp_path, monkeypatch, args):
    desktop, instance = session(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="scoped"):
        instance.execute("replace_app_text", args)
    assert desktop.actions == []


def test_session_cannot_dispatch_shell_even_directly(tmp_path, monkeypatch):
    desktop, instance = session(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="supported device"):
        instance.execute("shell", {"command": "echo bad"})
    assert desktop.actions == []


def test_typing_requires_observed_target_and_fresh_inspection(tmp_path, monkeypatch):
    desktop, instance = session(tmp_path, monkeypatch)
    args = {"app": "TextEdit", "window": instance.window, "role": "AXTextArea", "index": "1", "text": "new"}
    with pytest.raises(ValueError, match="inspect_app_ui"):
        instance.execute("replace_app_text", args)
    instance.execute("inspect_app_ui", {"app": "TextEdit"})
    with pytest.raises(ValueError, match="target must match"):
        instance.execute("replace_app_text", {**args, "index": "999"})
    instance.execute("replace_app_text", args)
    with pytest.raises(ValueError, match="inspect_app_ui"):
        instance.execute("replace_app_text", args)
    assert desktop.state["text"] == "new"


def test_front_window_changes_block_actions(tmp_path, monkeypatch):
    desktop, instance = session(tmp_path, monkeypatch)
    instance.execute("inspect_app_ui", {"app": "TextEdit"})
    desktop.state["frontmost"] = False
    with pytest.raises(ValueError, match="focus the exact"):
        instance.execute("press_app_key", {"app": "TextEdit", "window": instance.window,
                                          "key": "s", "modifiers": "command"})
    assert [name for name, args in desktop.actions] == ["inspect_app_ui"]


def test_global_shortcuts_and_unsafe_menus_are_refused(tmp_path, monkeypatch):
    desktop, instance = session(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="shortcuts"):
        instance.execute("press_app_key", {"app": "TextEdit", "window": instance.window,
                                          "key": "q", "modifiers": "command"})
    with pytest.raises(ValueError, match="menu actions"):
        instance.execute("click_app_menu_item", {"app": "TextEdit", "menu": "File", "item": "Open"})
    assert desktop.actions == []


def test_file_writes_cannot_fake_device_task_success():
    case = device_suite()["cases"][0]
    case["tools"].append("write_file")
    with pytest.raises(ValueError, match="only offer scoped UI tools"):
        validate_suite({"version": 1, "name": "invalid", "cases": [case]})


@pytest.mark.parametrize("change", [
    {"app": "Safari", "document": "NUMS-Harness-Replace.txt"},
    {"app": "TextEdit", "document": "../personal.txt"},
    {"app": "TextEdit", "document": "personal.txt"},
])
def test_device_fixture_scope_validation(change):
    case = device_suite()["cases"][0]
    case["device"] = change
    with pytest.raises(ValueError):
        validate_suite({"version": 1, "name": "invalid", "cases": [case]})


def test_missing_save_fails_even_when_ui_text_is_correct(tmp_path, monkeypatch):
    desktop = Desktop(monkeypatch)
    suite = device_suite()
    suite["cases"] = suite["cases"][:1]
    window = suite["cases"][0]["device"]["document"]
    report = run_suite(suite, tmp_path / "run", Settings(), Limits(repairs=0), allow_device=True,
                       client_factory=lambda: Script(
                           call("inspect_app_ui", app="TextEdit"),
                           call("replace_app_text", app="TextEdit", window=window, role="AXTextArea",
                                index="1", text="NUMS device control verified.\n"), DONE))
    assert report["passed"] == 0
    assert report["cases"][0]["checks"][0]["passed"]
    assert not report["cases"][0]["checks"][1]["passed"]
    assert not desktop.opened


def test_cleanup_runs_after_interrupt(tmp_path, monkeypatch):
    desktop = Desktop(monkeypatch)
    class Interrupt:
        def chat(self, *args):
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        run_suite(device_suite(), tmp_path / "run", Settings(), allow_device=True, client_factory=Interrupt)
    assert not desktop.opened
    report = json.loads((tmp_path / "run/report.json").read_text())
    assert report["cases"][0]["device"]["cleanup"]["ok"]


def test_cleanup_failure_invalidates_pass(tmp_path, monkeypatch):
    desktop = Desktop(monkeypatch)
    original = desktop.run
    def fail_close(command, **kwargs):
        if command[2] == CLOSE:
            return json.dumps({"exit_code": 1, "error": "confirmation dialog"})
        return original(command, **kwargs)
    monkeypatch.setattr("nums.harness_device._run", fail_close)
    data = device_suite()
    data["cases"] = data["cases"][:1]
    data["cases"][0]["checks"] = [{"kind": "app_text_equals", "text": "Original harness text.\n"}]
    report = run_suite(data, tmp_path / "run", Settings(), allow_device=True,
                       client_factory=lambda: Script(DONE))
    assert report["passed"] == 0
    assert "cleanup failed" in report["cases"][0]["error"]


def test_ui_without_fixture_is_rejected():
    case = device_suite()["cases"][0]
    del case["device"]
    with pytest.raises(ValueError, match="require a device fixture"):
        validate_suite({"version": 1, "name": "bad", "cases": [case]})


def test_device_check_needs_no_model(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["nums-harness", "device-check"])
    monkeypatch.setattr("nums.harness.device_preflight",
                        lambda: {"ready": False, "detail": "Accessibility disabled"})
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 2
    assert json.loads(capsys.readouterr().out)["ready"] is False


def test_comparison_rejects_different_device_policy():
    baseline = {
        "version": 1, "status": "complete", "total": 1, "completed": 1,
        "suite_digest": "a" * 64, "limits": {}, "allow_code": False,
        "cases": [{"id": "one", "passed": False}],
    }
    with pytest.raises(ValueError, match="allow_device"):
        compare_runs(baseline, {**baseline, "allow_device": True})


@pytest.mark.skipif(sys.platform != "darwin", reason="AppleScript compiler is macOS-only")
def test_native_fixture_scripts_compile(tmp_path):
    for name, script in (("preflight", PREFLIGHT), ("open", OPEN), ("wait", WAIT_DOCUMENT),
                         ("snapshot", SNAPSHOT), ("close", CLOSE)):
        source = tmp_path / f"{name}.applescript"
        source.write_text(script)
        result = subprocess.run(
            ["osacompile", "-o", str(tmp_path / f"{name}.scpt"), str(source)],
            capture_output=True, text=True, timeout=15,
        )
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(("result", "reason"), [
    ({"exit_code": 0, "output": "AX_READ_OK:1"}, "accessibility_read_succeeded"),
    ({"exit_code": 0, "output": "AX_READ_OK:0"}, "accessibility_read_succeeded"),
    ({"exit_code": 1, "output": "osascript is not allowed assistive access (-1728)"}, "accessibility_denied"),
    ({"exit_code": 1, "output": "Not authorized to send Apple events (-1743)"}, "automation_denied"),
    ({"exit_code": None, "error": "Command timed out after 5 seconds"}, "probe_timeout"),
    ({"exit_code": 1, "output": "No frontmost application process in this desktop session"}, "no_desktop"),
    ({"exit_code": 0, "output": "false"}, "probe_failed"),
])
def test_preflight_classifies_actual_read_results(monkeypatch, result, reason):
    monkeypatch.setattr("nums.harness_device.platform.system", lambda: "Darwin")
    monkeypatch.setattr("nums.harness_device._run", lambda *a, **k: json.dumps(result))
    readiness = device_preflight()
    assert readiness["reason"] == reason
    assert readiness["ready"] is (reason == "accessibility_read_succeeded")
    assert readiness["probe"] == result


def test_preflight_does_not_use_legacy_global_switch():
    assert "UI elements enabled" not in PREFLIGHT
    assert "name of every window" in PREFLIGHT


def test_open_uses_launch_services_and_waits_for_exact_document(tmp_path, monkeypatch):
    desktop, instance = session(tmp_path, monkeypatch)
    assert desktop.commands[1:4] == [
        ["osascript", "-e", OPEN, str(instance.path), instance.path.name],
        ["open", "-a", "TextEdit", str(instance.path)],
        ["osascript", "-e", WAIT_DOCUMENT, str(instance.path)],
    ]
    assert "open (POSIX file" not in OPEN
    assert "documentPath is targetPath" in WAIT_DOCUMENT
    assert [step["stage"] for step in instance.setup_steps] == [
        "check_existing_documents", "launch_services_open", "wait_for_document", "inspect_fixture",
    ]


def test_partial_open_timeout_is_cleaned_and_reports_native_stage(tmp_path, monkeypatch):
    desktop = Desktop(monkeypatch)
    original = desktop.run
    def timeout_wait(command, **kwargs):
        if command[2] == WAIT_DOCUMENT:
            time.sleep(0.01)
            return json.dumps({"exit_code": None, "error": "Command timed out after 8 seconds"})
        return original(command, **kwargs)
    monkeypatch.setattr("nums.harness_device._run", timeout_wait)
    report = run_suite(device_suite(), tmp_path / "run", Settings(), allow_device=True,
                       client_factory=lambda: Script(DONE))
    assert not desktop.opened
    for case in report["cases"]:
        assert case["status"] == "blocked"
        assert case["steps"] == 0
        assert "wait_for_document" in case["error"]
        assert "timed out" in case["error"]
        assert case["elapsed_seconds"] >= 0.01
        assert case["device"]["setup_steps"][-1]["result"]["exit_code"] is None
        assert case["device"]["cleanup"]["ok"]
        assert case["device"]["cleanup"]["detail"]["output"] == "Closed only the harness fixture"


def test_existing_fixture_refusal_never_opens_or_closes_user_document(tmp_path, monkeypatch):
    desktop = Desktop(monkeypatch)
    original = desktop.run
    def refuse_existing(command, **kwargs):
        if command[2] == OPEN:
            return json.dumps({"exit_code": 1, "error": "Fixture document is already open"})
        return original(command, **kwargs)
    monkeypatch.setattr("nums.harness_device._run", refuse_existing)
    report = run_suite(device_suite(), tmp_path / "run", Settings(), allow_device=True,
                       client_factory=lambda: Script(DONE))
    assert all(case["status"] == "blocked" for case in report["cases"])
    assert not any(command[0] == "open" or command[2] == CLOSE for command in desktop.commands)


def test_failed_cleanup_after_partial_open_is_not_reported_as_success(tmp_path, monkeypatch):
    desktop = Desktop(monkeypatch)
    original = desktop.run
    def blocked(command, **kwargs):
        if command[2] in {WAIT_DOCUMENT, CLOSE}:
            return json.dumps({"exit_code": None, "error": "Command timed out"})
        return original(command, **kwargs)
    monkeypatch.setattr("nums.harness_device._run", blocked)
    report = run_suite(device_suite(), tmp_path / "run", Settings(), allow_device=True,
                       client_factory=lambda: Script(DONE))
    assert all(not case["device"]["cleanup"]["ok"] for case in report["cases"])
    assert all("cleanup failed" in case["error"] for case in report["cases"])


def test_fixture_path_is_canonical_for_textedit_identity_and_cleanup(tmp_path, monkeypatch):
    desktop = Desktop(monkeypatch)
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    spec = device_suite()["cases"][0]["device"]
    (real / spec["document"]).write_text("original")
    instance = DeviceSession(alias, spec)
    instance.setup()
    assert instance.path == (real / spec["document"]).resolve()
    assert instance.close()["ok"]
    assert not desktop.opened


def test_snapshot_setup_error_retains_native_evidence_and_cleans(tmp_path, monkeypatch):
    desktop = Desktop(monkeypatch)
    original = desktop.run
    def denied_inspection(command, **kwargs):
        if command[2] == SNAPSHOT:
            return json.dumps({"exit_code": 1, "error": "not allowed assistive access (-25211)"})
        return original(command, **kwargs)
    monkeypatch.setattr("nums.harness_device._run", denied_inspection)
    report = run_suite(device_suite(), tmp_path / "run", Settings(), allow_device=True,
                       client_factory=lambda: Script(DONE))
    for case in report["cases"]:
        assert "inspect_fixture" in case["error"]
        assert case["device"]["setup_steps"][-1]["result"]["error"].endswith("(-25211)")
        assert case["device"]["cleanup"]["ok"]
    assert not desktop.opened
