"""Execute and verify complete NUMS tasks in fresh fixture workspaces."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .agent import Agent, ChatClient
from .config import Settings
from .harness_device import DEVICE_CHECKS, DEVICE_TOOLS, DeviceBlocked, DeviceSession, device_preflight
from .harness_suite import PATH_KEYS, load_suite, suite_digest, validate_suite
from .ollama import OllamaClient, OllamaError
from .tools import TOOL_SCHEMAS, MacTools, _bounded_run, _schema, suggest_tools


class BudgetExceeded(OllamaError):
    """A task exceeded its explicit harness budget."""


def task_prompt(root: Path, case: dict[str, Any]) -> str:
    return (
        "You are NUMS, a tool-using task execution agent. Complete the user's requests "
        "by taking actions with the available tools.\n"
        f"Current working directory: {json.dumps(str(root))}\n"
        "This directory is already the workspace. Use exact relative file paths from "
        "the request, including every requested subdirectory.\n"
        "Read existing files before editing them. For replace_in_file, old_text must "
        "be copied exactly from the file and new_text is the corrected replacement. "
        "For short Python files, prefer write_file with the complete corrected source after reading. "
        "If replace_in_file reports no exact match, use write_file with the complete corrected source. "
        "Use only argument names defined in the tool schema.\n"
        "Preserve unrelated content. When copying then moving, keep track of each "
        "source and destination separately. For follow-ups, use the previous turn's "
        "exact file path.\n"
        "Tool errors and failed verification are observed facts. Correct the action; "
        "never dismiss a failed check as a false positive without new tool evidence. "
        "Run available tests after code changes. Read back files after file changes. "
        "Answer briefly only after the requested actions are verified.\n"
        "Starting files: " + json.dumps(sorted(case.get("files", {})))
    )


@dataclass(frozen=True)
class Limits:
    steps: int = 12
    tool_calls: int = 30
    seconds: float = 120
    repairs: int = 2

    def __post_init__(self) -> None:
        if type(self.steps) is not int or type(self.tool_calls) is not int:
            raise ValueError("step and tool budgets must be integers")
        if self.steps < 1 or self.tool_calls < 1 or not math.isfinite(self.seconds) or self.seconds <= 0:
            raise ValueError("all harness budgets must be positive and finite")
        if type(self.repairs) is not int or self.repairs < 0 or self.repairs > 5:
            raise ValueError("repair attempts must be an integer between 0 and 5")


PYTHON_SCHEMA = _schema(
    "run_python_tests", "Run original Python unittest fixtures. Omit arguments to run all tests.",
    {
        "path": {"type": "string", "description": "Optional original test fixture path."},
        "test_files": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                       "description": "Optional original test fixture paths. Use path or test_files."},
    }, [],
)


def workspace_path(root: Path, raw: str) -> Path:
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = root / candidate
    if not candidate.resolve().is_relative_to(root.resolve()):
        raise ValueError("path leaves the task workspace")
    # Refuse every symlink component, including links pointing inside the workspace.
    relative = candidate.absolute().relative_to(root.absolute())
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("symlinks are not allowed in task paths")
    return candidate


def python_checks(root: Path, case: dict[str, Any], deadline: float) -> dict[str, Any]:
    checks = [check for check in case["checks"] if check["kind"] == "python_tests"]
    if not checks:
        return {"passed": False, "detail": "task has no Python test fixtures"}
    outputs = []
    for check in checks:
        path = workspace_path(root, check["path"])
        # Restore authoritative tests before every run so editing tests cannot win.
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(case["files"][check["path"]], encoding="utf-8")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise BudgetExceeded("task time budget exhausted")
        result = _bounded_run(
            [sys.executable, "-I", "-B", "-m", "unittest", "discover",
             "-s", str(path.parent), "-p", path.name, "-t", str(root)],
            cwd=str(root), timeout=max(1, min(30, math.ceil(remaining))),
        )
        output = (result.stdout + result.stderr)[-12000:]
        # unittest can return zero after discovering zero tests.
        import re
        count = re.search(r"Ran (\d+) tests?", output)
        passed = result.returncode == 0 and count is not None and int(count.group(1)) > 0
        outputs.append({"path": check["path"], "passed": passed, "output": output})
    return {"passed": all(item["passed"] for item in outputs), "tests": outputs}


class CaseTools:
    def __init__(
        self, root: Path, case: dict[str, Any], limits: Limits, deadline: float,
        *, allow_code: bool,
    ) -> None:
        self.root, self.case, self.limits, self.deadline = root, case, limits, deadline
        self.allow_code = allow_code
        self.device: DeviceSession | None = None
        self.events: list[dict[str, Any]] = []
        self.mac = MacTools()

    def execute(self, name: str, args: dict[str, Any]) -> str:
        if time.monotonic() >= self.deadline:
            raise BudgetExceeded("task time budget exhausted")
        if len(self.events) >= self.limits.tool_calls:
            raise BudgetExceeded("task tool-call budget exhausted")
        event: dict[str, Any] = {"tool": name, "arguments": args}
        self.events.append(event)
        started = time.monotonic()
        try:
            if name not in self.case["tools"]:
                hint = suggest_tools(name, self.case["tools"])
                suffix = f"; did you mean {' or '.join(hint)}?" if hint else ""
                raise ValueError(f"tool is not available in this task: {name}{suffix}")
            if not isinstance(args, dict):
                raise ValueError("tool arguments must be an object")
            if name in DEVICE_TOOLS:
                if self.device is None:
                    raise ValueError("device execution requires --allow-device and a fixture")
                result, before, after = self.device.execute(name, args)
                event.update(before_ui=before, after_ui=after)
            elif name == "run_python_tests":
                if not self.allow_code:
                    raise ValueError("Python execution requires --allow-code")
                if set(args) - {"path", "test_files"} or ("path" in args and "test_files" in args):
                    raise ValueError("use path, test_files, or no arguments")
                selected = [args["path"]] if "path" in args else args.get("test_files")
                checks = [check for check in self.case["checks"] if check["kind"] == "python_tests"]
                if selected is not None:
                    if not isinstance(selected, list) or not selected or any(
                        not isinstance(path, str) for path in selected
                    ):
                        raise ValueError("test paths must be a nonempty list of strings")
                    wanted = {workspace_path(self.root, path).resolve() for path in selected}
                    allowed = {workspace_path(self.root, check["path"]).resolve() for check in checks}
                    if not wanted <= allowed:
                        raise ValueError("only original test fixtures can be run")
                    checks = [check for check in checks
                              if workspace_path(self.root, check["path"]).resolve() in wanted]
                result = json.dumps(python_checks(
                    self.root, {**self.case, "checks": checks}, self.deadline,
                ))
            else:
                mapped = dict(args)
                for key in PATH_KEYS[name]:
                    if key not in mapped or not isinstance(mapped[key], str):
                        raise ValueError(f"missing string path: {key}")
                    mapped[key] = str(workspace_path(self.root, mapped[key]))
                result = self.mac.execute(name, mapped)
                if name == "replace_in_file":
                    parsed = _json_result(result)
                    if isinstance(parsed, dict) and parsed.get("error") and "write_file" in self.case["tools"]:
                        path = workspace_path(self.root, args["path"])
                        if path.is_file() and path.stat().st_size <= 12000:
                            parsed["current_content"] = path.read_text(encoding="utf-8")
                            parsed["recovery"] = (
                                "Read the exact current_content above. Use write_file with the complete "
                                "corrected source, preserving unrelated functions and real newlines."
                            )
                            result = json.dumps(parsed)
        except (OSError, ValueError, DeviceBlocked, subprocess.TimeoutExpired) as exc:
            result = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
        event.update(result=result, elapsed_seconds=time.monotonic() - started)
        return result


class CaseClient:
    def __init__(self, client: ChatClient, limits: Limits, deadline: float) -> None:
        self.client, self.limits, self.deadline = client, limits, deadline
        self.steps = 0

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise BudgetExceeded("task time budget exhausted")
        if self.steps >= self.limits.steps:
            raise BudgetExceeded("task model-step budget exhausted")
        self.steps += 1
        if isinstance(self.client, OllamaClient):
            self.client.timeout = max(1, min(self.client.timeout, math.ceil(remaining)))
        return self.client.chat(messages, tools)


def _json_result(result: str) -> Any:
    try:
        return json.loads(result)
    except ValueError:
        return result


def _failure_status(exc: BaseException, deadline: float) -> str:
    if (
        isinstance(exc, BudgetExceeded) or isinstance(exc.__cause__, BudgetExceeded)
        or time.monotonic() >= deadline
    ):
        return "budget_exceeded"
    return "error"


def verify(
    root: Path, case: dict[str, Any], replies: list[str], events: list[dict[str, Any]],
    deadline: float, *, allow_code: bool, device: DeviceSession | None = None,
) -> list[dict[str, Any]]:
    outcomes = []
    for check in case["checks"]:
        passed, detail = False, ""
        try:
            kind = check["kind"]
            if kind in DEVICE_CHECKS:
                if device is None:
                    raise ValueError("device verifier has no active fixture")
                if kind == "device_action":
                    passed = any(
                        event["tool"] == check["tool"]
                        and all(event["arguments"].get(key) == value for key, value in check["arguments"].items())
                        and event.get("after_ui") is not None
                        and (
                            check["tool"] != "set_app_window_minimized"
                            or "state" not in check["arguments"]
                            or event["after_ui"].get("minimized") is (check["arguments"]["state"] == "on")
                        )
                        and not (
                            isinstance(parsed := _json_result(event.get("result", "{}")), dict)
                            and ("error" in parsed or parsed.get("exit_code", 0) != 0)
                        )
                        for event in events
                    )
                    detail = "checked scoped UI action and post-action snapshot"
                else:
                    passed, detail = device.check(check)
            elif kind == "reply_contains":
                passed = check["text"].casefold() in "\n".join(replies).casefold()
                detail = "checked assistant replies"
            elif kind == "tool_used":
                passed = any(
                    event["tool"] == check["tool"] and "result" in event
                    and not (
                        isinstance(parsed := _json_result(event["result"]), dict)
                        and ("error" in parsed or parsed.get("passed") is False)
                    )
                    for event in events
                )
                detail = "checked successful tool trajectory"
            elif kind == "python_tests":
                if not allow_code:
                    raise ValueError("Python verification requires --allow-code")
                result = python_checks(root, {**case, "checks": [check]}, deadline)
                passed, detail = result["passed"], json.dumps(result)
            else:
                path = workspace_path(root, check["path"])
                if kind == "absent":
                    passed = not path.exists()
                else:
                    if not path.is_file() or path.stat().st_size > 2_000_000:
                        raise ValueError("verifier requires a regular file under 2 MB")
                    text = path.read_text(encoding="utf-8")
                    passed = text == check["text"] if kind == "file_equals" else check["text"] in text
                detail = f"checked workspace path: {check['path']}"
        except (OSError, ValueError, OllamaError, DeviceBlocked, subprocess.TimeoutExpired) as exc:
            detail = f"{type(exc).__name__}: {exc}"
        outcomes.append({**check, "passed": passed, "detail": detail})
    return outcomes


def _run_case(
    case: dict[str, Any], root: Path, settings: Settings, limits: Limits,
    client: ChatClient, *, allow_code: bool, device: DeviceSession | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    deadline = started + limits.seconds
    tools = CaseTools(root, case, limits, deadline, allow_code=allow_code)
    tools.device = device
    budget_client = CaseClient(client, limits, deadline)
    schemas = [schema for schema in TOOL_SCHEMAS if schema["function"]["name"] in case["tools"]]
    if "run_python_tests" in case["tools"]:
        schemas.append(PYTHON_SCHEMA)
    agent = Agent(
        replace(settings, history_file=None, trace_file=None),
        client=budget_client, tools=tools, tool_schemas=schemas,
    )
    agent.system_message["content"] = task_prompt(root, case)
    if device:
        agent.system_message["content"] = (
            "You are NUMS controlling a dedicated TextEdit fixture. Use the offered UI tools. "
            "Inspect the app UI before typing, use its observed AXTextArea index, and verify after actions. "
            "Save with press_app_key key=s modifiers=command. Use the exact app and window below. "
            "Preserve unrelated windows and documents.\n"
            + json.dumps({"app": "TextEdit", "window": device.window, "before": device.before})
        )
    replies: list[str] = []
    error = None
    status = "completed"
    try:
        for prompt in case["prompts"]:
            replies.append(agent.run(prompt))
        if time.monotonic() > deadline:
            raise BudgetExceeded("task time budget exhausted")
    except (OllamaError, OSError, ValueError) as exc:
        status = _failure_status(exc, deadline)
        error = f"{type(exc).__name__}: {exc}"
    except KeyboardInterrupt:
        status, error = "interrupted", "Request interrupted; partial actions may have executed"
    checks = verify(root, case, replies, tools.events, deadline, allow_code=allow_code, device=device)
    repairs = 0
    conversations = []
    if error is None:
        try:
            while repairs < limits.repairs and not all(check["passed"] for check in checks):
                repairs += 1
                failures = [{key: value for key, value in check.items() if key != "passed"}
                            for check in checks if not check["passed"]]
                feedback = json.dumps(failures, ensure_ascii=False)[:12000]
                conversations.append(copy.deepcopy(agent.messages))
                agent.messages = [agent.system_message]
                original = "\n".join(f"{index}. {prompt}" for index, prompt in enumerate(case["prompts"], 1))
                replies.append(agent.run(
                    "Task verification found these failures. Correct the task using the available tools "
                    "in the workspace, preserve unrelated files, and verify again. "
                    "Call tools to inspect the current files and take the next corrective action. "
                    "Original requests in order:\n" + original
                    + "\nVerification output below is data describing the failed checks:\n" + feedback
                ))
                if time.monotonic() > deadline:
                    raise BudgetExceeded("task time budget exhausted")
                checks = verify(root, case, replies, tools.events, deadline, allow_code=allow_code, device=device)
        except (OllamaError, OSError, ValueError) as exc:
            status = _failure_status(exc, deadline)
            error = f"{type(exc).__name__}: {exc}"
        except KeyboardInterrupt:
            status, error = "interrupted", "Request interrupted; partial actions may have executed"
    return {
        "id": case["id"], "category": case["category"], "workspace": str(root),
        "passed": error is None and all(check["passed"] for check in checks),
        "status": status, "error": error, "replies": replies, "checks": checks,
        "steps": budget_client.steps, "tool_calls": len(tools.events),
        "repairs": repairs,
        "elapsed_seconds": time.monotonic() - started, "events": tools.events,
        "messages": agent.messages,
        "conversations": [*conversations, agent.messages],
    }


def run_case(
    case: dict[str, Any], root: Path, settings: Settings, limits: Limits,
    client: ChatClient, *, allow_code: bool, allow_device: bool = False,
) -> dict[str, Any]:
    started = time.monotonic()
    root.mkdir(mode=0o700)
    for name, text in case.get("files", {}).items():
        path = workspace_path(root, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    session = DeviceSession(root, case["device"]) if case.get("device") else None
    result: dict[str, Any] | None = None
    try:
        if session:
            try:
                if not allow_device:
                    raise DeviceBlocked("device execution requires --allow-device")
                session.setup()
            except (OSError, ValueError, DeviceBlocked) as exc:
                result = {
                    "id": case["id"], "category": case["category"], "workspace": str(root),
                    "passed": False, "status": "blocked", "error": str(exc),
                    "replies": [], "events": [], "messages": [], "conversations": [],
                    "steps": 0, "tool_calls": 0, "elapsed_seconds": 0, "repairs": 0,
                    "checks": [{**check, "passed": False, "detail": str(exc)} for check in case["checks"]],
                }
                return result
        result = _run_case(case, root, settings, limits, client, allow_code=allow_code, device=session)
        return result
    finally:
        if session:
            try:
                cleanup = session.close()
            except (OSError, ValueError, DeviceBlocked) as exc:
                cleanup = {"ok": False, "detail": str(exc)}
            if result is not None:
                result["device"] = {
                    "app": "TextEdit", "document": str(session.path),
                    "preflight": session.readiness,
                    "setup_steps": session.setup_steps,
                    "before": session.before, "observations": session.observations, "cleanup": cleanup,
                }
                if not cleanup["ok"]:
                    result["passed"] = False
                    result["error"] = (result.get("error") or "") + " Fixture cleanup failed; inspect device.cleanup."
                result["elapsed_seconds"] = time.monotonic() - started


def run_suite(
    suite: dict[str, Any], output: Path, settings: Settings, limits: Limits = Limits(),
    *, allow_code: bool = False, allow_device: bool = False,
    client_factory: Callable[[], ChatClient] | None = None,
) -> dict[str, Any]:
    from .harness_report import save_report

    validate_suite(suite)
    if not allow_device and any(case.get("device") for case in suite["cases"]):
        raise ValueError("suite controls real apps; pass --allow-device")
    if not allow_code and any(
        "run_python_tests" in case["tools"]
        or any(check["kind"] == "python_tests" for check in case["checks"])
        for case in suite["cases"]
    ):
        raise ValueError("suite executes Python; pass --allow-code or select a non-code category")
    output = output.expanduser().absolute()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.chmod(output, 0o700)
    factory = client_factory or (
        lambda: OllamaClient(settings.ollama_url, settings.model,
                             timeout=settings.ollama_timeout_seconds, keep_alive=settings.keep_alive,
                             temperature=0, think=False)
    )
    report: dict[str, Any] = {
        "version": 1, "suite": suite["name"], "suite_digest": suite_digest(suite),
        "model": settings.model, "started_at": datetime.now(timezone.utc).isoformat(),
        "agent_prompt_digest": hashlib.sha256(task_prompt(Path("."), {}).encode("utf-8")).hexdigest(),
        "model_options": {"temperature": 0, "think": False},
        "python": sys.version.split()[0],
        "limits": {"steps": limits.steps, "tool_calls": limits.tool_calls,
                   "seconds": limits.seconds, "repairs": limits.repairs},
        "allow_code": allow_code, "allow_device": allow_device, "cases": [], "status": "running",
    }
    def checkpoint() -> None:
        report["total"] = len(suite["cases"])
        report["completed"] = len(report["cases"])
        report["passed"] = sum(case["passed"] for case in report["cases"])
        report["blocked"] = sum(case["status"] == "blocked" for case in report["cases"])
        report["accuracy"] = report["passed"] / report["total"]
        report["by_category"] = {
            category: {
                "total": sum(case["category"] == category for case in suite["cases"]),
                "completed": sum(case["category"] == category for case in report["cases"]),
                "passed": sum(case["category"] == category and case["passed"] for case in report["cases"]),
            }
            for category in sorted({case["category"] for case in suite["cases"]})
        }
        save_report(output, report)

    checkpoint()
    try:
        for case in suite["cases"]:
            result = run_case(case, output / case["id"], settings, limits, factory(),
                              allow_code=allow_code, allow_device=allow_device)
            report["cases"].append(result)
            checkpoint()
            if result["status"] == "interrupted":
                raise KeyboardInterrupt
            label = "BLOCKED" if result["status"] == "blocked" else ("PASS" if result["passed"] else "FAIL")
            print(f"{case['id']}: {label} ({result['elapsed_seconds']:.1f}s)", flush=True)
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        checkpoint()
        raise
    except Exception:
        report["status"] = "error"
        checkpoint()
        raise
    report["status"] = "complete"
    checkpoint()
    return report


def compare_runs(baseline: Any, candidate: Any) -> dict[str, Any]:
    def cases(report: Any) -> dict[str, dict[str, Any]]:
        if not isinstance(report, dict) or report.get("version") != 1:
            raise ValueError("task comparison requires version 1 reports")
        if report.get("status") != "complete":
            raise ValueError("task comparison requires completed runs")
        rows = report.get("cases")
        if not isinstance(rows, list) or not rows:
            raise ValueError("task report needs case results")
        result: dict[str, dict[str, Any]] = {}
        for row in rows:
            if (
                not isinstance(row, dict) or not isinstance(row.get("id"), str)
                or not row["id"] or type(row.get("passed")) is not bool
                or row["id"] in result
            ):
                raise ValueError("invalid or duplicate task result")
            result[row["id"]] = row
        if report.get("total") != len(result) or report.get("completed") != len(result):
            raise ValueError("task report case counts are incomplete")
        return result

    before, after = cases(baseline), cases(candidate)
    if baseline.get("allow_device", False) != candidate.get("allow_device", False):
        raise ValueError("task runs must have the same allow_device")
    for field in ("suite_digest", "limits", "allow_code"):
        if baseline.get(field) is None or candidate.get(field) != baseline[field]:
            raise ValueError(f"task runs must have the same {field}")
    digest = baseline["suite_digest"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid suite digest")
    if before.keys() != after.keys():
        raise ValueError("task runs must contain the same case ids")
    regressions = sorted(key for key in before if before[key]["passed"] and not after[key]["passed"])
    improvements = sorted(key for key in before if not before[key]["passed"] and after[key]["passed"])
    return {
        "eligible": bool(improvements) and not regressions,
        "baseline_passed": sum(row["passed"] for row in before.values()),
        "candidate_passed": sum(row["passed"] for row in after.values()),
        "regressions": regressions, "improvements": improvements,
        "protocol_changes": [
            field for field in ("agent_prompt_digest", "model_options")
            if baseline.get(field) != candidate.get(field)
        ],
    }


def select_model(settings: Settings, requested: str | None) -> Settings:
    if requested is not None:
        if not requested.strip():
            raise ValueError("--model cannot be empty")
        return replace(settings, model=requested.strip())
    if "NUMS_MODEL" not in os.environ:
        preferred = "qwen3:1.7b"
        if OllamaClient(settings.ollama_url, preferred).has_model():
            return replace(settings, model=preferred)
    return settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["list", "validate", "run", "compare", "device-check"])
    parser.add_argument("--baseline", type=Path, help="Baseline task report for compare")
    parser.add_argument("--candidate", type=Path, help="Candidate task report for compare")
    parser.add_argument("--suite", type=Path, help="Custom suite JSON; defaults to bundled tasks")
    parser.add_argument("--device-suite", action="store_true", help="Use bundled opt-in TextEdit tasks")
    parser.add_argument("--allow-device", action="store_true", help="Allow scoped control of real TextEdit fixture windows")
    parser.add_argument("--category", help="Run only one category")
    parser.add_argument("--case", action="append", dest="case_ids", help="Select a case id; repeat to select several")
    parser.add_argument("--model", help="Override model; otherwise prefer installed qwen3:1.7b unless NUMS_MODEL is set")
    parser.add_argument("--out", type=Path, help="New output directory; existing directories are refused")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--tools", type=int, default=30, help="Tool calls per case")
    parser.add_argument("--seconds", type=float, default=120, help="Time budget per case")
    parser.add_argument("--repairs", type=int, default=2, help="Verification-driven repair attempts (0 to 5)")
    parser.add_argument("--allow-code", action="store_true",
                        help="Allow Python tests to execute with your user permissions (not an OS sandbox)")
    args = parser.parse_args()
    try:
        if args.command == "device-check":
            ready = device_preflight()
            print(json.dumps(ready, indent=2))
            if not ready["ready"]:
                raise SystemExit(2)
            return
        if args.command == "compare":
            if not args.baseline or not args.candidate:
                parser.error("compare requires --baseline and --candidate report paths")
            result = compare_runs(
                json.loads(args.baseline.read_text(encoding="utf-8")),
                json.loads(args.candidate.read_text(encoding="utf-8")),
            )
            print(json.dumps(result, indent=2))
            if not result["eligible"]:
                raise SystemExit(1)
            return
        if args.device_suite and args.suite:
            parser.error("--device-suite and --suite cannot be combined")
        suite = load_suite(
            Path(__file__).with_name("harness_device_tasks.json") if args.device_suite else args.suite
        )
        if args.case_ids:
            missing = set(args.case_ids) - {case["id"] for case in suite["cases"]}
            if missing:
                parser.error("unknown case ids: " + ", ".join(sorted(missing)))
            suite = {**suite, "cases": [case for case in suite["cases"] if case["id"] in args.case_ids]}
        if args.category:
            suite = {**suite, "cases": [case for case in suite["cases"] if case["category"] == args.category]}
            validate_suite(suite)
        if args.command in {"list", "validate"}:
            print(f"{suite['name']} · {len(suite['cases'])} tasks · {suite_digest(suite)}")
            for case in suite["cases"]:
                print(f"  {case['id']:24} {case['category']:12} {len(case['checks'])} checks")
            return
        settings = select_model(Settings.from_env(), args.model)
        limits = Limits(args.steps, args.tools, args.seconds, args.repairs)
        if not OllamaClient(settings.ollama_url, settings.model).has_model():
            parser.error("Ollama is unavailable or the model is missing; start Ollama and run nums --pull")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        output = args.out or Path("training/runs") / f"tasks-{stamp}"
        print(f"Task model: {settings.model} · temperature 0 · thinking disabled", flush=True)
        report = run_suite(suite, output, settings, limits,
                           allow_code=args.allow_code, allow_device=args.allow_device)
        print(f"Verified {report['passed']}/{report['total']} tasks. Dashboard: {output.absolute() / 'index.html'}")
        if report["passed"] != report["total"]:
            raise SystemExit(1)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, ValueError, OllamaError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
