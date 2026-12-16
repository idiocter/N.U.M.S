"""Opt-in TextEdit fixtures for real, scoped macOS device-control benchmarks."""

from __future__ import annotations

import json
import platform
import re
from pathlib import Path
from typing import Any

from .tools import MacTools, _run, validate_tool_arguments


DEVICE_TOOLS = {
    "activate_app", "list_app_windows", "inspect_app_ui", "inspect_focused_app_element",
    "focus_app_window", "type_in_app", "replace_app_text", "press_app_key",
    "resize_app_window", "move_app_window", "set_app_window_minimized",
    "click_app_element", "inspect_app_menu", "click_app_menu_item",
}
DEVICE_CHECKS = {"app_text_equals", "document_saved", "window_size", "window_minimized", "device_action"}

PREFLIGHT = """tell application "System Events"
    set frontApps to application processes whose frontmost is true
    if (count of frontApps) is 0 then error "No frontmost application process in this desktop session"
    set windowNames to name of every window of item 1 of frontApps
    return "AX_READ_OK:" & (count of windowNames as text)
end tell"""

OPEN = """on run argv
    set targetPath to item 1 of argv
    set targetName to item 2 of argv
    tell application "TextEdit"
        repeat with d in documents
            if (name of d as text) is targetName then error "A document with the fixture title is already open"
            try
                if (path of d as text) is targetPath then error number -2701
            on error messageText number codeNumber
                if codeNumber is -2701 then error "Fixture document is already open"
            end try
        end repeat
        set d to open (POSIX file targetPath)
        activate
        return name of d as text
    end tell
end run"""

SNAPSHOT = """use framework "Foundation"
on run argv
    set targetPath to item 1 of argv
    set matchingDocuments to {}
    tell application "TextEdit"
        repeat with d in documents
            try
                if (path of d as text) is targetPath then
                    set end of matchingDocuments to contents of d
                end if
            end try
        end repeat
        if (count of matchingDocuments) is not 1 then error "Fixture document is missing or ambiguous"
        set d to item 1 of matchingDocuments
        set documentTitle to name of d as text
        set documentText to text of d as text
        set dirtyState to modified of d
    end tell
    tell application "System Events"
        tell process "TextEdit"
            set matches to every window whose name is documentTitle
            if (count of matches) is not 1 then error "Fixture window is missing or ambiguous"
            set w to item 1 of matches
            set windowSize to size of w
            set windowPosition to position of w
            set minimizedState to value of attribute "AXMinimized" of w
            set frontState to frontmost and ((name of window 1 as text) is documentTitle)
        end tell
    end tell
    set keys to {"window", "text", "modified", "minimized", "frontmost", "width", "height", "x", "y"}
    set values to {documentTitle, documentText, current application's NSNumber's numberWithBool:dirtyState, current application's NSNumber's numberWithBool:minimizedState, current application's NSNumber's numberWithBool:frontState, item 1 of windowSize, item 2 of windowSize, item 1 of windowPosition, item 2 of windowPosition}
    set payload to current application's NSDictionary's dictionaryWithObjects:values forKeys:keys
    set jsonData to current application's NSJSONSerialization's dataWithJSONObject:payload options:0 |error|:(missing value)
    return (current application's NSString's alloc()'s initWithData:jsonData encoding:4) as text
end run"""

CLOSE = """on run argv
    set targetPath to item 1 of argv
    tell application "TextEdit"
        repeat with d in documents
            set documentPath to ""
            try
                set documentPath to path of d as text
            end try
            if documentPath is targetPath then
                close d saving no
                return "Closed only the harness fixture"
            end if
        end repeat
    end tell
    return "Fixture was already closed"
end run"""


class DeviceBlocked(RuntimeError):
    pass


def device_preflight() -> dict[str, Any]:
    if platform.system() != "Darwin":
        return {"ready": False, "detail": "Device tasks require a logged-in macOS desktop"}
    try:
        result = json.loads(_run(["osascript", "-e", PREFLIGHT], timeout=5))
    except OSError as exc:
        return {"ready": False, "reason": "probe_unavailable", "detail": f"Cannot run osascript: {exc}"}
    if result.get("exit_code") == 0 and re.fullmatch(r"AX_READ_OK:[0-9]+", result.get("output", "").strip()):
        return {
            "ready": True, "reason": "accessibility_read_succeeded",
            "detail": "A real Accessibility window read succeeded; TextEdit Automation is checked during fixture setup",
            "probe": result,
        }
    native = result.get("output") or result.get("error") or "Unexpected Accessibility response"
    lowered = native.lower()
    if "assistive access" in lowered or "-25211" in lowered:
        reason = "accessibility_denied"
        action = "Enable Accessibility for the app launching this command."
    elif "-1743" in lowered or "not authorized to send apple events" in lowered:
        reason = "automation_denied"
        action = "Allow the launching app to automate System Events under Privacy & Security > Automation."
    elif result.get("exit_code") is None and "timed out" in lowered:
        reason = "probe_timeout"
        action = "Check for an unanswered macOS permission dialog and retry from a logged-in desktop."
    elif "no frontmost application" in lowered:
        reason = "no_desktop"
        action = "Run the command in a logged-in interactive macOS desktop session."
    else:
        reason = "probe_failed"
        action = "Inspect the native error below; this result alone does not establish a permission denial."
    return {
        "ready": False,
        "reason": reason,
        "detail": f"{action} Native result: {native}",
        "probe": result,
    }


class DeviceSession:
    def __init__(self, root: Path, spec: dict[str, Any]) -> None:
        self.root, self.spec = root, spec
        self.path = root / spec["document"]
        self.window = self.path.name
        self.opened = False
        self.inspected = False
        self.targets: list[tuple[str, str, str, str]] = []
        self.before: dict[str, Any] | None = None
        self.readiness: dict[str, Any] | None = None
        self.observations: list[dict[str, Any]] = []
        self.mac = MacTools()

    def setup(self) -> dict[str, Any]:
        ready = device_preflight()
        self.readiness = ready
        if not ready["ready"]:
            raise DeviceBlocked(ready["detail"])
        result = json.loads(_run(["osascript", "-e", OPEN, str(self.path), self.path.name], timeout=10))
        if result.get("exit_code") != 0:
            raise DeviceBlocked(f"Could not open fixture: {result.get('output') or result.get('error')}")
        self.opened = True
        self.window = result["output"]
        self.before = self.snapshot()
        return self.before

    def snapshot(self) -> dict[str, Any]:
        result = json.loads(_run(["osascript", "-e", SNAPSHOT, str(self.path)], timeout=5))
        if result.get("exit_code") != 0:
            raise DeviceBlocked(f"Fixture inspection failed: {result.get('output') or result.get('error')}")
        observation = json.loads(result["output"])
        if not isinstance(observation, dict) or observation.get("window") != self.window:
            raise DeviceBlocked("Fixture window identity changed")
        self.observations.append(observation)
        return observation

    def execute(self, name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any]]:
        if name not in DEVICE_TOOLS:
            raise ValueError("tool is not a supported device fixture action")
        validation = validate_tool_arguments(name, args)
        if validation:
            raise ValueError(validation)
        if args.get("app") != "TextEdit":
            raise ValueError("device tools are scoped to the fixture app TextEdit")
        if "window" in args and args["window"] != self.window:
            raise ValueError("device tools are scoped to the exact fixture window")
        before = self.snapshot()
        if name not in {"activate_app", "focus_app_window", "list_app_windows", "set_app_window_minimized"} and not before["frontmost"]:
            raise ValueError("focus the exact fixture window before inspecting or acting")
        if name in {"type_in_app", "replace_app_text", "click_app_element"} and not self.inspected:
            raise ValueError("inspect_app_ui must precede clicking or typing")
        if name in {"type_in_app", "replace_app_text", "click_app_element"} and not any(
            role == args.get("role") and (
                (bool(args.get("index")) and index == args["index"])
                or (bool(args.get("label")) and args["label"] in {label, description})
            )
            for role, index, label, description in self.targets
        ):
            raise ValueError("target must match a role and index or label from inspect_app_ui")
        if name in {"type_in_app", "replace_app_text"} and args.get("role") != "AXTextArea":
            raise ValueError("typing is limited to an inspected AXTextArea in the fixture")
        if name == "press_app_key":
            if (args.get("key", "").lower(), args.get("modifiers", "")) not in {
                ("s", "command"), ("a", "command"),
            }:
                raise ValueError("fixture shortcuts are limited to Command-S and Command-A")
        if name == "click_app_element" and args.get("role") not in {"AXTextArea", "AXScrollArea"}:
            raise ValueError("fixture clicking is limited to the inspected document text area")
        if name == "click_app_menu_item":
            if (args.get("menu"), args.get("item"), args.get("submenu", "")) not in {
                ("File", "Save", ""), ("Edit", "Select All", ""),
            }:
                raise ValueError("fixture menu actions are limited to File > Save and Edit > Select All")
        if name == "list_app_windows":
            result = json.dumps({"exit_code": 0, "output": json.dumps(before)})
        elif name == "activate_app":
            result = self.mac.execute("focus_app_window", {"app": "TextEdit", "window": self.window})
        else:
            result = self.mac.execute(name, args)
        after = self.snapshot()
        parsed = json.loads(result)
        if name == "inspect_app_ui" and parsed.get("exit_code") == 0:
            self.inspected = True
            for line in parsed.get("output", "").splitlines():
                fields = line.split("\t")
                if len(fields) >= 4 and fields[0].isdigit():
                    self.targets.append((fields[1], fields[0], fields[2], fields[3]))
        elif name not in {"list_app_windows", "inspect_focused_app_element", "inspect_app_menu"}:
            self.inspected = False
            self.targets = []
        return result, before, after

    def check(self, check: dict[str, Any]) -> tuple[bool, str]:
        state = self.snapshot()
        kind = check["kind"]
        if kind == "app_text_equals":
            passed = state["text"] == check["text"]
        elif kind == "document_saved":
            passed = state["modified"] is False
        elif kind == "window_size":
            passed = abs(state["width"] - check["width"]) <= 8 and abs(state["height"] - check["height"]) <= 8
        else:
            passed = state["minimized"] is check["state"]
        return passed, json.dumps(state, ensure_ascii=False)

    def close(self) -> dict[str, Any]:
        if not self.opened:
            return {"ok": True, "detail": "No fixture window was opened"}
        result = json.loads(_run(["osascript", "-e", CLOSE, str(self.path)], timeout=10))
        return {"ok": result.get("exit_code") == 0, "detail": result}
