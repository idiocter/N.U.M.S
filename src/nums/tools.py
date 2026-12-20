from __future__ import annotations

import difflib
import hashlib
import io
import json
from dataclasses import dataclass
from fnmatch import fnmatchcase
import os
import platform
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import IO, Any, Callable, cast
from urllib.parse import urlparse

from .mac_ui import (
    ACTIVATE_APP_SCRIPT, ADJUST_CONTROL_SCRIPT, CLICK_ELEMENT_SCRIPT, CLICK_MENU_ITEM_SCRIPT, CLOSE_WINDOW_SCRIPT,
    FOCUS_WINDOW_SCRIPT, INSPECT_APP_SCRIPT,
    INSPECT_FOCUSED_ELEMENT_SCRIPT, INSPECT_MENU_SCRIPT, LIST_APPS_SCRIPT, LIST_WINDOWS_SCRIPT, MOVE_WINDOW_SCRIPT,
    NOTIFY_SCRIPT, RESIZE_WINDOW_SCRIPT, SELECT_POPUP_ITEM_SCRIPT, SELECT_RADIO_SCRIPT, SET_TOGGLE_SCRIPT,
    SET_WINDOW_FULLSCREEN_SCRIPT, SET_WINDOW_MINIMIZED_SCRIPT, TYPE_TEXT_SCRIPT,
    SHOW_ELEMENT_MENU_SCRIPT, WAIT_ELEMENT_SCRIPT, WAIT_MENU_ITEM_SCRIPT, WAIT_WINDOW_SCRIPT,
    key_script,
)


def _schema(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object", "properties": properties,
                "required": required, "additionalProperties": False,
            },
        },
    }


def _text(description: str, **constraints: Any) -> dict[str, Any]:
    """Build a documented string property for the model-facing tool schema."""
    return {"type": "string", "description": description, **constraints}


NONNEGATIVE_INTEGER = r"^(0|[1-9][0-9]*)$"
POSITIVE_INTEGER = r"^[1-9][0-9]*$"
OPTIONAL_POSITIVE_INTEGER = r"^(?:|[1-9][0-9]*)$"


TOOL_SCHEMAS = [
    _schema(
        "read_file", "Read up to 12000 characters from a UTF-8 file; use offset for later chunks.",
        {
            "path": _text("File path to read.", minLength=1),
            "offset": _text("Nonnegative character offset; defaults to 0.", pattern=NONNEGATIVE_INTEGER),
        }, ["path"],
    ),
    _schema(
        "read_lines", "Read numbered lines from a UTF-8 file; use start_line and count to inspect code sections.",
        {
            "path": _text("File path to read.", minLength=1),
            "start_line": _text("One-based first line; defaults to 1.", pattern=POSITIVE_INTEGER),
            "count": _text("Number of lines between 1 and 100; defaults to 80.", pattern=r"^(?:[1-9]|[1-9][0-9]|100)$"),
        },
        ["path"],
    ),
    _schema(
        "list_directory", "List up to 500 files and folders; use offset for later pages.",
        {
            "path": _text("Directory path to list.", minLength=1),
            "offset": _text("Nonnegative item offset; defaults to 0.", pattern=NONNEGATIVE_INTEGER),
        }, ["path"],
    ),
    _schema("path_info", "Inspect a path's type, byte size, permissions, modification time, and symlink target without following the final symlink.", {"path": _text("Existing path to inspect.", minLength=1)}, ["path"]),
    _schema("hash_file", "Calculate the SHA-256 digest and byte count of one file using bounded-memory reads.", {"path": _text("Existing file path to hash.", minLength=1)}, ["path"]),
    _schema(
        "find_files", "Find project files recursively, respecting Git ignores; use glob and offset to narrow or page results.",
        {
            "path": _text("Root directory to search.", minLength=1),
            "glob": _text("Optional nonempty path glob such as **/*.py.", minLength=1),
            "offset": _text("Nonnegative result offset; defaults to 0.", pattern=NONNEGATIVE_INTEGER),
        },
        ["path"],
    ),
    _schema(
        "search_files",
        "Search file contents for a literal string with ripgrep; optionally narrow by glob.",
        {"query": _text("Nonempty literal text to find.", minLength=1), "path": _text("File or directory to search.", minLength=1), "glob": _text("Optional nonempty file glob such as *.py.", minLength=1)},
        ["query", "path"],
    ),
    _schema(
        "git_status", "Show the branch and changed or untracked files in a Git repository.",
        {"repo": _text("Git repository path.", minLength=1)}, ["repo"],
    ),
    _schema(
        "git_diff", "Show tracked changes against HEAD, optionally limited to one file; untracked files appear in git_status only.",
        {"repo": _text("Git repository path.", minLength=1), "file": _text("Optional nonempty repository-relative path.", minLength=1)}, ["repo"],
    ),
    _schema(
        "git_log", "Show 1 to 100 recent commits with hash, date, refs, and subject; optionally follow history affecting one path.",
        {
            "repo": _text("Git repository path.", minLength=1),
            "count": _text("Commit count between 1 and 100; defaults to 20.", pattern=r"^(?:[1-9]|[1-9][0-9]|100)$"),
            "file": _text("Optional nonempty repository-relative path.", minLength=1),
        }, ["repo"],
    ),
    _schema(
        "git_show", "Show one exact Git revision and its patch, optionally limited to one path; defaults to HEAD.",
        {
            "repo": _text("Git repository path.", minLength=1),
            "revision": _text("Exact commit or ref; defaults to HEAD.", pattern=r"^(?!-)(?!.*\.\.)[A-Za-z0-9_./@{}~^-]+$"),
            "file": _text("Optional nonempty repository-relative path.", minLength=1),
        }, ["repo"],
    ),
    _schema("git_branches", "List local and remote Git branches by recent commit with hashes, upstreams, dates, and subjects.", {"repo": _text("Git repository path.", minLength=1)}, ["repo"]),
    _schema(
        "git_blame", "Show detailed Git attribution for 1 to 200 lines of one file at an optional exact revision.",
        {
            "repo": _text("Git repository path.", minLength=1),
            "file": _text("Nonempty repository-relative file path.", minLength=1),
            "start_line": _text("One-based first line; defaults to 1.", pattern=POSITIVE_INTEGER),
            "count": _text("Line count between 1 and 200; defaults to 40.", pattern=r"^(?:[1-9]|[1-9][0-9]|1[0-9]{2}|200)$"),
            "revision": _text("Exact commit or ref; defaults to HEAD.", pattern=r"^(?!-)(?!.*\.\.)[A-Za-z0-9_./@{}~^-]+$"),
        },
        ["repo", "file"],
    ),
    _schema(
        "write_file",
        "Write UTF-8 text to a file, creating parent folders.",
        {"path": _text("Destination file path.", minLength=1), "content": _text("Exact UTF-8 file contents; may be empty.")},
        ["path", "content"],
    ),
    _schema("append_file", "Append exact UTF-8 text to a file with fsync, creating its parent directories and file when needed.", {"path": _text("Destination file path.", minLength=1), "content": _text("Exact UTF-8 text to append; may be empty.")}, ["path", "content"]),
    _schema("create_directory", "Create a directory and missing parents; succeeds without changes when the exact directory already exists.", {"path": _text("Directory path to create.", minLength=1)}, ["path"]),
    _schema("copy_path", "Copy one file, directory tree, or symlink to a new destination without overwriting an existing path.", {"source": _text("Existing source path.", minLength=1), "destination": _text("New destination path that must not exist.", minLength=1)}, ["source", "destination"]),
    _schema("move_path", "Move or rename one file, directory tree, or symlink to a new destination without overwriting an existing path.", {"source": _text("Existing source path.", minLength=1), "destination": _text("New destination path that must not exist.", minLength=1)}, ["source", "destination"]),
    _schema("set_path_permissions", "Set standard owner/group/other permissions on an existing non-symlink path using a three-digit octal mode.", {"path": _text("Existing non-symlink path.", minLength=1), "mode": _text("Three-digit octal mode, optionally prefixed with 0.", pattern=r"^0?[0-7]{3}$")}, ["path", "mode"]),
    _schema("create_symlink", "Create one symbolic link with an exact target string, creating link parent directories and refusing existing destinations.", {"target": _text("Exact nonempty link target string.", minLength=1), "link": _text("New symlink path that must not exist.", minLength=1)}, ["target", "link"]),
    _schema(
        "replace_in_file",
        "Replace one exact, unique UTF-8 text span in an existing file. Fails if the old text is missing or repeated.",
        {"path": _text("Existing UTF-8 file path.", minLength=1), "old_text": _text("Exact text that must occur once.", minLength=1), "new_text": _text("Exact replacement text; may be empty.")},
        ["path", "old_text", "new_text"],
    ),
    _schema(
        "shell",
        "Run a zsh command on this Mac. Use for tasks not covered by a narrower tool.",
        {"command": _text("Nonempty zsh command to run.", minLength=1), "cwd": _text("Optional working directory path.", minLength=1)},
        ["command"],
    ),
    _schema(
        "open_item", "Open an app, file, folder, or URL; set kind to app, path, or url when the target is ambiguous.",
        {
            "target": _text("App name, filesystem path, or URL to open.", minLength=1),
            "kind": _text("Target interpretation; defaults to auto.", enum=["auto", "app", "path", "url"]),
        }, ["target"],
    ),
    _schema("list_running_apps", "List running foreground Mac apps by process name.", {}, []),
    _schema("activate_app", "Bring one exact running Mac app to the foreground without launching another app.", {"app": _text("Exact running process name.", minLength=1)}, ["app"]),
    _schema("list_app_windows", "List window titles, indexes, main/minimized state, position, and size in a running Mac app.", {"app": _text("Exact running process name.", minLength=1)}, ["app"]),
    _schema(
        "wait_for_app_window", "Wait for one exact named window to appear or become absent. Timeout defaults to 10 seconds and is capped at 30.",
        {
            "app": _text("Exact running process name.", minLength=1),
            "window": _text("Exact window title.", minLength=1),
            "state": _text("Condition to wait for; defaults to exists.", enum=["exists", "absent"]),
            "timeout": _text("Timeout between 1 and 30 seconds; defaults to 10.", pattern=r"^(?:[1-9]|[12][0-9]|30)$"),
        },
        ["app", "window"],
    ),
    _schema("focus_app_window", "Raise one exact named window in a running Mac app; use inspected index if titles repeat.", {"app": _text("Exact running process name.", minLength=1), "window": _text("Exact window title.", minLength=1), "index": _text("Optional positive index from list_app_windows.", pattern=OPTIONAL_POSITIVE_INTEGER)}, ["app", "window"]),
    _schema("close_app_window", "Close one exact named app window; use its listed index when titles repeat and inspect if a confirmation dialog blocks closing.", {"app": _text("Exact running process name.", minLength=1), "window": _text("Exact window title.", minLength=1), "index": _text("Optional positive index from list_app_windows.", pattern=OPTIONAL_POSITIVE_INTEGER)}, ["app", "window"]),
    _schema("set_app_window_minimized", "Set one exact named window's minimized state on or off; use its listed index when titles repeat.", {"app": _text("Exact running process name.", minLength=1), "window": _text("Exact window title.", minLength=1), "index": _text("Optional positive index from list_app_windows.", pattern=OPTIONAL_POSITIVE_INTEGER), "state": _text("Requested minimized state.", enum=["on", "off"])}, ["app", "window", "state"]),
    _schema("set_app_window_fullscreen", "Set one exact named window's full-screen state on or off when the app exposes it.", {"app": _text("Exact running process name.", minLength=1), "window": _text("Exact window title.", minLength=1), "index": _text("Optional positive index from list_app_windows.", pattern=OPTIONAL_POSITIVE_INTEGER), "state": _text("Requested full-screen state.", enum=["on", "off"])}, ["app", "window", "state"]),
    _schema("move_app_window", "Move one exact named window to bounded screen coordinates; use its listed index when titles repeat.", {"app": _text("Exact running process name.", minLength=1), "window": _text("Exact window title.", minLength=1), "index": _text("Optional positive index from list_app_windows.", pattern=OPTIONAL_POSITIVE_INTEGER), "x": _text("Horizontal coordinate between -10000 and 10000.", pattern=r"^-?(?:[0-9]|[1-9][0-9]{1,3}|10000)$"), "y": _text("Vertical coordinate between -10000 and 10000.", pattern=r"^-?(?:[0-9]|[1-9][0-9]{1,3}|10000)$")}, ["app", "window", "x", "y"]),
    _schema("resize_app_window", "Resize one exact named window to bounded dimensions; use its listed index when titles repeat.", {"app": _text("Exact running process name.", minLength=1), "window": _text("Exact window title.", minLength=1), "index": _text("Optional positive index from list_app_windows.", pattern=OPTIONAL_POSITIVE_INTEGER), "width": _text("Width between 100 and 10000 pixels.", pattern=r"^(?:[1-9][0-9]{2,3}|10000)$"), "height": _text("Height between 100 and 10000 pixels.", pattern=r"^(?:[1-9][0-9]{2,3}|10000)$")}, ["app", "window", "width", "height"]),
    _schema(
        "inspect_app_ui", "Inspect a page of front-window accessibility elements with availability and exposed control values; use offset and limit to page.",
        {
            "app": _text("Exact running process name.", minLength=1),
            "offset": _text("Nonnegative element offset; defaults to 0.", pattern=NONNEGATIVE_INTEGER),
            "limit": _text("Element count between 1 and 120; defaults to 40.", pattern=r"^(?:[1-9]|[1-9][0-9]|1[01][0-9]|120)$"),
        }, ["app"],
    ),
    _schema("inspect_focused_app_element", "Inspect the role, label, description, and availability of the app's focused UI element.", {"app": _text("Exact running process name.", minLength=1)}, ["app"]),
    _schema(
        "wait_for_app_element", "Wait for one exact labeled front-window element to exist, become enabled or disabled, or become absent. Timeout defaults to 10 seconds and is capped at 30.",
        {
            "app": _text("Exact running process name.", minLength=1),
            "window": _text("Exact front-window title.", minLength=1),
            "role": _text("Exact inspected accessibility role such as AXButton.", minLength=1),
            "label": _text("Exact inspected name or accessibility description.", minLength=1),
            "state": _text("Condition to wait for; defaults to enabled.", enum=["exists", "enabled", "disabled", "absent"]),
            "timeout": _text("Timeout between 1 and 30 seconds; defaults to 10.", pattern=r"^(?:[1-9]|[12][0-9]|30)$"),
        },
        ["app", "window", "role", "label"],
    ),
    _schema(
        "inspect_app_menu", "List app menus or named menu/submenu items with enabled status.",
        {"app": _text("Exact running process name.", minLength=1), "menu": _text("Optional exact top-level menu name."), "submenu": _text("Optional exact submenu name; requires menu.")}, ["app"],
    ),
    _schema(
        "wait_for_app_menu_item", "Wait for one exact menu or submenu item to exist, enable, disable, or become absent.",
        {
            "app": _text("Exact running process name.", minLength=1),
            "menu": _text("Exact top-level menu name.", minLength=1),
            "item": _text("Exact menu item name.", minLength=1),
            "submenu": _text("Optional exact parent submenu name."),
            "state": _text("Condition to wait for; defaults to enabled.", enum=["exists", "enabled", "disabled", "absent"]),
            "timeout": _text("Timeout between 1 and 30 seconds; defaults to 10.", pattern=r"^(?:[1-9]|[12][0-9]|30)$"),
        },
        ["app", "menu", "item"],
    ),
    _schema(
        "click_app_menu_item", "Click an exact menu item in a running app; optionally name its parent submenu.",
        {"app": _text("Exact running process name.", minLength=1), "menu": _text("Exact top-level menu name.", minLength=1), "item": _text("Exact menu item name.", minLength=1), "submenu": _text("Optional exact parent submenu name.")},
        ["app", "menu", "item"],
    ),
    _schema(
        "click_app_element", "Click a front-window element by role and label, or by role and inspected index when unlabeled.",
        {"app": _text("Exact running process name.", minLength=1), "window": _text("Exact front-window title.", minLength=1), "role": _text("Exact inspected accessibility role.", minLength=1), "label": _text("Exact inspected name or description; omit when using index."), "index": _text("Optional positive element number from inspect_app_ui.", pattern=OPTIONAL_POSITIVE_INTEGER)},
        ["app", "window", "role"],
    ),
    _schema(
        "show_app_element_menu", "Open the accessibility context menu for one exact front-window element by label or inspected index.",
        {"app": _text("Exact running process name.", minLength=1), "window": _text("Exact front-window title.", minLength=1), "role": _text("Exact inspected accessibility role.", minLength=1), "label": _text("Exact inspected name or description; omit when using index."), "index": _text("Optional positive element number from inspect_app_ui.", pattern=OPTIONAL_POSITIVE_INTEGER)},
        ["app", "window", "role"],
    ),
    _schema(
        "select_app_popup_item", "Select one exact item from an inspected AXPopUpButton by label or element index.",
        {"app": _text("Exact running process name.", minLength=1), "window": _text("Exact front-window title.", minLength=1), "label": _text("Exact popup name or description; omit when using index."), "index": _text("Optional positive element number from inspect_app_ui.", pattern=OPTIONAL_POSITIVE_INTEGER), "item": _text("Exact popup item name.", minLength=1)},
        ["app", "window", "item"],
    ),
    _schema(
        "set_app_toggle", "Set an inspected checkbox, switch, or disclosure triangle on or off; does nothing if already in the requested state.",
        {
            "app": _text("Exact running process name.", minLength=1),
            "window": _text("Exact front-window title.", minLength=1),
            "role": _text("Inspected toggle role.", enum=["AXCheckBox", "AXSwitch", "AXDisclosureTriangle"]),
            "label": _text("Exact inspected name or description; omit when using index."),
            "index": _text("Optional positive element number from inspect_app_ui.", pattern=OPTIONAL_POSITIVE_INTEGER),
            "state": _text("Requested toggle state.", enum=["on", "off"]),
        },
        ["app", "window", "role", "state"],
    ),
    _schema(
        "select_app_radio", "Select one inspected AXRadioButton by label or element index; does nothing when already selected.",
        {"app": _text("Exact running process name.", minLength=1), "window": _text("Exact front-window title.", minLength=1), "label": _text("Exact radio button name or description; omit when using index."), "index": _text("Optional positive element number from inspect_app_ui.", pattern=OPTIONAL_POSITIVE_INTEGER)},
        ["app", "window"],
    ),
    _schema(
        "adjust_app_control", "Increase or decrease an inspected AXSlider or AXIncrementor by 1 to 20 accessibility steps.",
        {
            "app": _text("Exact running process name.", minLength=1),
            "window": _text("Exact front-window title.", minLength=1),
            "role": _text("Inspected adjustable role.", enum=["AXSlider", "AXIncrementor"]),
            "label": _text("Exact inspected name or description; omit when using index."),
            "index": _text("Optional positive element number from inspect_app_ui.", pattern=OPTIONAL_POSITIVE_INTEGER),
            "direction": _text("Adjustment direction.", enum=["increase", "decrease"]),
            "steps": _text("Number of accessibility steps between 1 and 20; defaults to 1.", pattern=r"^(?:[1-9]|1[0-9]|20)$"),
        },
        ["app", "window", "role", "direction"],
    ),
    _schema(
        "type_in_app", "Type into an inspected text field by role and label or index, or the currently focused control when no target is supplied.",
        {"app": _text("Exact running process name.", minLength=1), "window": _text("Exact front-window title.", minLength=1), "text": _text("Nonempty text to append.", minLength=1), "role": _text("Optional inspected text role.", enum=["AXTextField", "AXTextArea", "AXComboBox"]), "label": _text("Exact inspected name or description; requires role."), "index": _text("Optional positive element number from inspect_app_ui; requires role.", pattern=OPTIONAL_POSITIVE_INTEGER)},
        ["app", "window", "text"],
    ),
    _schema(
        "replace_app_text", "Replace all text in one inspected text field, text area, or combo box; an empty value clears it.",
        {"app": _text("Exact running process name.", minLength=1), "window": _text("Exact front-window title.", minLength=1), "text": _text("Replacement text; empty clears the control."), "role": _text("Inspected text role.", enum=["AXTextField", "AXTextArea", "AXComboBox"]), "label": _text("Exact inspected name or description; omit when using index."), "index": _text("Optional positive element number from inspect_app_ui.", pattern=OPTIONAL_POSITIVE_INTEGER)},
        ["app", "window", "text", "role"],
    ),
    _schema(
        "press_app_key", "Press one key or shortcut in the named app and front window. Named keys include arrows, home, end, page_up, page_down, enter, return, delete, forward_delete, tab, space, escape. Modifiers: command, option, control, shift.",
        {
            "app": _text("Exact running process name.", minLength=1),
            "window": _text("Exact front-window title.", minLength=1),
            "key": _text("One character or supported named key.", pattern=r"^(?:.|left|right|up|down|home|end|page_up|page_down|enter|return|delete|forward_delete|tab|space|escape)$"),
            "modifiers": _text("Optional comma-separated unique names: command, option, control, shift.", pattern=r"^(?:|(?:command|option|control|shift)(?:,(?:command|option|control|shift))*)$"),
        },
        ["app", "window", "key"],
    ),
    _schema("speak", "Speak text using the macOS voice.", {"text": _text("Nonempty text to speak.", minLength=1)}, ["text"]),
    _schema(
        "notify",
        "Show a macOS notification.",
        {"title": _text("Nonempty notification title.", minLength=1), "message": _text("Nonempty notification body.", minLength=1)},
        ["title", "message"],
    ),
    _schema("system_info", "Get basic local Mac system information.", {}, []),
    _schema("get_clipboard", "Read text from the macOS clipboard.", {}, []),
    _schema("set_clipboard", "Replace text on the macOS clipboard.", {"text": _text("Exact clipboard text; empty clears it.")}, ["text"]),
    _schema(
        "create_reminder",
        "Create a reminder in the macOS Reminders app.",
        {"title": _text("Nonempty reminder title.", minLength=1), "notes": _text("Optional reminder notes; may be empty.")},
        ["title"],
    ),
    _schema("get_calendar_events", "List today's events from macOS Calendar.", {}, []),
    _schema(
        "run_applescript",
        "Run AppleScript for Mac app automation. This may require Automation permissions.",
        {"script": _text("Nonempty AppleScript source to execute.", minLength=1)},
        ["script"],
    ),
    _schema("trash_path", "Move a file or folder to the macOS Trash.", {"path": _text("Existing file or directory path to trash.", minLength=1)}, ["path"]),
]


# Common invented tool verbs mapped to the real tool that performs them.
TOOL_ALIASES = {
    "restore": "set_app_window_minimized", "unminimize": "set_app_window_minimized",
    "minimize": "set_app_window_minimized", "maximize": "set_app_window_fullscreen",
    "fullscreen": "set_app_window_fullscreen", "type": "type_in_app",
    "save": "press_app_key", "shortcut": "press_app_key", "keystroke": "press_app_key",
}


def suggest_tools(name: str, available: Any) -> list[str]:
    """Return up to two real tools that probably match an invented tool name."""
    names = sorted(str(item) for item in available)
    words = set(re.split(r"[^a-z]+", str(name).lower()))
    suggestions = [tool for word, tool in TOOL_ALIASES.items() if word in words and tool in names]
    for match in difflib.get_close_matches(str(name), names, n=2, cutoff=0.85):
        if match not in suggestions:
            suggestions.append(match)
    return suggestions[:2]


def unknown_tool_message(name: str, available: Any) -> str:
    suggestions = suggest_tools(name, available)
    hint = f" Did you mean {' or '.join(suggestions)}?" if suggestions else ""
    return f"Unknown tool: {name}.{hint} Call only the offered tools."


def validate_tool_arguments(name: str, args: Any) -> str | None:
    if not isinstance(args, dict):
        return f"{name} arguments must be a JSON object"
    if any(not isinstance(key, str) for key in args):
        return f"{name} argument names must be strings"
    schema = next(
        (item for item in TOOL_SCHEMAS if item["function"]["name"] == name), None
    )
    if schema is None:
        return f"Unknown tool: {name}"
    parameters = schema["function"]["parameters"]
    missing = set(parameters["required"]) - args.keys()
    unexpected = args.keys() - parameters["properties"].keys()
    wrong_type = {
        key for key, value in args.items()
        if key in parameters["properties"] and not isinstance(value, str)
    }
    if missing:
        return f"{name} is missing required arguments: {', '.join(sorted(missing))}"
    if unexpected:
        return f"{name} has unexpected arguments: {', '.join(sorted(unexpected))}"
    if wrong_type:
        return f"{name} arguments must be strings: {', '.join(sorted(wrong_type))}"
    for key, value in args.items():
        specification = parameters["properties"][key]
        if "minLength" in specification and len(value) < specification["minLength"]:
            return f"{name}.{key} must not be empty"
        if "enum" in specification and value not in specification["enum"]:
            choices = ", ".join(specification["enum"])
            return f"{name}.{key} must be one of: {choices}"
        if "pattern" in specification and re.fullmatch(specification["pattern"], value) is None:
            guidance = specification.get("description", "a valid format").rstrip(".")
            guidance = guidance[:1].lower() + guidance[1:]
            return f"{name}.{key} must be {guidance}"
    return None


REPLACE_FILE_MAX_CHARS = 5_000_000


def _open_regular_text(requested: str) -> IO[str]:
    """Open a regular file for reading; pipes and devices would block or never end."""
    descriptor = os.open(Path(requested).expanduser(), os.O_RDONLY | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("path must be a regular file")
        return os.fdopen(descriptor, encoding="utf-8", errors="replace")
    except BaseException:
        os.close(descriptor)
        raise


def _bounded_integer(raw: str, name: str, minimum: int, maximum: int) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def _validated_git_revision(raw: str) -> str:
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./@{}~^-")
    if not raw or raw.startswith("-") or ".." in raw or any(char not in allowed for char in raw):
        raise ValueError("revision must name one Git commit or ref")
    return raw


def _bounded_output(output: str) -> tuple[str, bool]:
    if len(output) <= 12000:
        return output, False
    marker = "\n[NUMS: middle of command output omitted]\n"
    return output[:6000] + marker + output[-(6000 - len(marker)):], True


CAPTURE_KEEP_BYTES = 64 * 1024


@dataclass
class _Completed:
    returncode: int
    stdout: str
    stderr: str


class _BoundedBuffer:
    """Keep only the first and last bytes of a stream so noisy commands stay cheap."""

    def __init__(self, keep: int) -> None:
        self.keep = keep
        self.head = bytearray()
        self.tail = bytearray()
        self.lock = threading.Lock()

    def feed(self, chunk: bytes) -> None:
        with self.lock:
            if len(self.head) < self.keep:
                take = self.keep - len(self.head)
                self.head += chunk[:take]
                chunk = chunk[take:]
            if chunk:
                self.tail += chunk
                if len(self.tail) > self.keep:
                    del self.tail[:-self.keep]

    def value(self) -> bytes:
        with self.lock:
            return bytes(self.head) + bytes(self.tail)


def _drain(stream: io.BufferedReader, buffer: _BoundedBuffer) -> None:
    try:
        while chunk := stream.read1(65536):
            buffer.feed(chunk)
    except (OSError, ValueError):
        pass


def _bounded_run(command: list[str], cwd: str | None = None, timeout: int = 120) -> _Completed:
    process = subprocess.Popen(
        command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, start_new_session=True,
    )
    buffers = (_BoundedBuffer(CAPTURE_KEEP_BYTES), _BoundedBuffer(CAPTURE_KEEP_BYTES))
    # Both pipes were requested above, so Popen always provides buffered readers.
    streams = (cast(io.BufferedReader, process.stdout), cast(io.BufferedReader, process.stderr))
    threads = [
        threading.Thread(target=_drain, args=(stream, buffer), daemon=True)
        for stream, buffer in zip(streams, buffers, strict=True)
    ]
    for thread in threads:
        thread.start()
    timed_out = False
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
    for thread in threads:
        thread.join(timeout=5)
    stdout, stderr = buffers[0].value(), buffers[1].value()
    if timed_out:
        raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr)
    return _Completed(
        process.returncode,
        stdout.decode("utf-8", errors="replace"),
        stderr.decode("utf-8", errors="replace"),
    )


def _run(command: list[str], cwd: str | None = None, timeout: int = 120) -> str:
    try:
        result = _bounded_run(command, cwd=cwd, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        partial = [
            part.decode(errors="replace") if isinstance(part, bytes) else part
            for part in (exc.stdout or b"", exc.stderr or b"")
        ]
        output, truncated = _bounded_output("".join(partial).strip())
        return json.dumps({
            "exit_code": None, "output": output, "truncated": truncated,
            "error": f"Command timed out after {timeout} seconds",
        })
    output, truncated = _bounded_output((result.stdout + result.stderr).strip())
    response = {
        "exit_code": result.returncode,
        "output": output,
        "truncated": truncated,
    }
    if result.returncode != 0:
        response["error"] = f"Command exited with status {result.returncode}"
    return json.dumps(response)


UI_TOOLS = {
    "list_running_apps", "activate_app", "list_app_windows", "wait_for_app_window", "focus_app_window", "close_app_window", "set_app_window_minimized", "set_app_window_fullscreen", "move_app_window", "resize_app_window", "inspect_app_ui", "inspect_focused_app_element", "wait_for_app_element", "inspect_app_menu", "wait_for_app_menu_item", "click_app_menu_item",
    "click_app_element", "show_app_element_menu", "select_app_popup_item", "set_app_toggle", "select_app_radio", "adjust_app_control", "type_in_app", "replace_app_text", "press_app_key",
}


def _with_ui_permission_hint(result: str) -> str:
    try:
        response = json.loads(result)
    except json.JSONDecodeError:
        return result
    if not isinstance(response, dict) or not response.get("error"):
        return result
    output = str(response.get("output", "")).lower()
    if "-1743" in output or "not authorized to send apple events" in output:
        response["hint"] = "Allow your terminal to control System Events in System Settings > Privacy & Security > Automation."
    elif any(marker in output for marker in ("-25211", "-1719", "not allowed assistive access")):
        response["hint"] = "Allow your terminal in System Settings > Privacy & Security > Accessibility."
    elif "-10827" in output:
        response["hint"] = "Launch Services could not open System Events. Retry from a normal logged-in macOS desktop session."
    return json.dumps(response)


class MacTools:
    def execute(self, name: str, args: dict[str, Any]) -> str:
        handlers: dict[str, Callable[[dict[str, Any]], str]] = {
            "read_file": self.read_file,
            "read_lines": self.read_lines,
            "list_directory": self.list_directory,
            "path_info": self.path_info,
            "hash_file": self.hash_file,
            "find_files": self.find_files,
            "search_files": self.search_files,
            "git_status": self.git_status,
            "git_diff": self.git_diff,
            "git_log": self.git_log,
            "git_show": self.git_show,
            "git_branches": self.git_branches,
            "git_blame": self.git_blame,
            "write_file": self.write_file,
            "append_file": self.append_file,
            "create_directory": self.create_directory,
            "copy_path": self.copy_path,
            "move_path": self.move_path,
            "set_path_permissions": self.set_path_permissions,
            "create_symlink": self.create_symlink,
            "replace_in_file": self.replace_in_file,
            "shell": self.shell,
            "open_item": self.open_item,
            "list_running_apps": self.list_running_apps,
            "activate_app": self.activate_app,
            "list_app_windows": self.list_app_windows,
            "wait_for_app_window": self.wait_for_app_window,
            "focus_app_window": self.focus_app_window,
            "close_app_window": self.close_app_window,
            "set_app_window_minimized": self.set_app_window_minimized,
            "set_app_window_fullscreen": self.set_app_window_fullscreen,
            "move_app_window": self.move_app_window,
            "resize_app_window": self.resize_app_window,
            "inspect_app_ui": self.inspect_app_ui,
            "inspect_focused_app_element": self.inspect_focused_app_element,
            "wait_for_app_element": self.wait_for_app_element,
            "inspect_app_menu": self.inspect_app_menu,
            "wait_for_app_menu_item": self.wait_for_app_menu_item,
            "click_app_menu_item": self.click_app_menu_item,
            "click_app_element": self.click_app_element,
            "show_app_element_menu": self.show_app_element_menu,
            "select_app_popup_item": self.select_app_popup_item,
            "set_app_toggle": self.set_app_toggle,
            "select_app_radio": self.select_app_radio,
            "adjust_app_control": self.adjust_app_control,
            "type_in_app": self.type_in_app,
            "replace_app_text": self.replace_app_text,
            "press_app_key": self.press_app_key,
            "speak": self.speak,
            "notify": self.notify,
            "system_info": self.system_info,
            "get_clipboard": self.get_clipboard,
            "set_clipboard": self.set_clipboard,
            "create_reminder": self.create_reminder,
            "get_calendar_events": self.get_calendar_events,
            "run_applescript": self.run_applescript,
            "trash_path": self.trash_path,
        }
        if name not in handlers:
            return json.dumps({"error": unknown_tool_message(name, handlers)})
        validation_error = validate_tool_arguments(name, args)
        if validation_error:
            return json.dumps({"error": validation_error})
        try:
            result = handlers[name](args)
            return _with_ui_permission_hint(result) if name in UI_TOOLS else result
        except Exception as exc:  # tool errors are returned to the model
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"})

    def read_file(self, args: dict[str, Any]) -> str:
        raw_offset = args.get("offset", "0")
        if not raw_offset.isdecimal():
            raise ValueError("offset must be a nonnegative character position")
        offset = int(raw_offset)
        with _open_regular_text(args["path"]) as handle:
            remaining = offset
            while remaining:
                skipped = handle.read(min(remaining, 8192))
                if not skipped:
                    return ""
                remaining -= len(skipped)
            content = handle.read(12001)
        if len(content) > 12000:
            return content[:12000] + (
                f"\n[NUMS: file output truncated after 12000 characters; "
                f"continue with offset {offset + 12000}]"
            )
        return content

    def read_lines(self, args: dict[str, Any]) -> str:
        raw_start = args.get("start_line", "1")
        raw_count = args.get("count", "80")
        if not raw_start.isdecimal() or int(raw_start) < 1:
            raise ValueError("start_line must be a positive line number")
        if not raw_count.isdecimal() or not 1 <= int(raw_count) <= 100:
            raise ValueError("count must be between 1 and 100")
        start, count = int(raw_start), int(raw_count)
        lines: list[dict[str, Any]] = []
        characters = 0
        next_line = None
        with _open_regular_text(args["path"]) as handle:
            for number, raw_line in enumerate(handle, start=1):
                if number < start:
                    continue
                if len(lines) >= count or characters >= 12000:
                    next_line = number
                    break
                line = raw_line.rstrip("\r\n")
                clipped = len(line) > 2000
                if clipped:
                    line = line[:2000]
                if characters + len(line) > 12000:
                    next_line = number
                    break
                lines.append({"number": number, "text": line, "truncated": clipped})
                characters += len(line)
        response: dict[str, Any] = {"lines": lines}
        if next_line is not None:
            response["next_line"] = next_line
        return json.dumps(response)

    def list_directory(self, args: dict[str, Any]) -> str:
        raw_offset = args.get("offset", "0")
        if not raw_offset.isdecimal():
            raise ValueError("offset must be a nonnegative item position")
        offset = int(raw_offset)
        path = Path(args["path"]).expanduser()
        items = [
            {"name": child.name, "type": "directory" if child.is_dir() else "file"}
            for child in sorted(path.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))
        ]
        response: dict[str, Any] = {
            "items": items[offset:offset + 500],
            "total": len(items),
            "truncated": len(items) > offset + 500,
        }
        if response["truncated"]:
            response["next_offset"] = offset + 500
        return json.dumps(response)

    def path_info(self, args: dict[str, Any]) -> str:
        path = Path(args["path"]).expanduser()
        if not path.exists() and not path.is_symlink():
            raise FileNotFoundError(f"Path does not exist: {path}")
        details = path.lstat()
        if path.is_symlink():
            kind = "symlink"
        elif path.is_dir():
            kind = "directory"
        elif path.is_file():
            kind = "file"
        else:
            kind = "other"
        response: dict[str, Any] = {
            "path": str(path), "type": kind, "bytes": details.st_size,
            "permissions": oct(stat.S_IMODE(details.st_mode)),
            "modified_ns": details.st_mtime_ns,
        }
        if kind == "symlink":
            response["target"] = os.readlink(path)
        return json.dumps(response)

    def hash_file(self, args: dict[str, Any]) -> str:
        path = Path(args["path"]).expanduser()
        if not path.is_file():
            raise ValueError("path must be a file")
        digest = hashlib.sha256()
        byte_count = 0
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
                byte_count += len(chunk)
        return json.dumps({"path": str(path), "sha256": digest.hexdigest(), "bytes": byte_count})

    def find_files(self, args: dict[str, Any]) -> str:
        raw_offset = args.get("offset", "0")
        if not raw_offset.isdecimal():
            raise ValueError("offset must be a nonnegative file position")
        offset = int(raw_offset)
        root = Path(args["path"]).expanduser()
        command = [
            "rg", "--files", "--hidden", "--no-require-git", "--sort", "path",
            "--glob", "!.git",
        ]
        if "glob" in args:
            if not args["glob"].strip():
                raise ValueError("glob must not be empty")
        command.extend(["--", str(root)])
        result = subprocess.run(command, text=True, capture_output=True, timeout=30, check=False)
        if result.returncode not in {0, 1}:
            return json.dumps({"error": result.stderr.strip()[-1000:], "exit_code": result.returncode})
        files = result.stdout.splitlines()
        if "glob" in args:
            files = [
                file for file in files
                if fnmatchcase(os.path.relpath(file, root), args["glob"])
            ]
        response: dict[str, Any] = {
            "files": files[offset:offset + 200],
            "total": len(files),
            "truncated": len(files) > offset + 200,
        }
        if response["truncated"]:
            response["next_offset"] = offset + 200
        return json.dumps(response)

    def search_files(self, args: dict[str, Any]) -> str:
        if not args["query"].strip():
            raise ValueError("query must not be empty")
        command = ["rg", "-n", "-F", "--hidden", "--glob", "!.git"]
        if "glob" in args:
            if not args["glob"].strip():
                raise ValueError("glob must not be empty")
            command.extend(["--glob", args["glob"]])
        command.extend(["--", args["query"], str(Path(args["path"]).expanduser())])
        result = json.loads(_run(command))
        if result["exit_code"] == 1:
            result.pop("error", None)
            result["matches"] = 0
        return json.dumps(result)

    def git_status(self, args: dict[str, Any]) -> str:
        repo = str(Path(args["repo"]).expanduser())
        return _run(["git", "-C", repo, "status", "--short", "--branch"])

    def git_diff(self, args: dict[str, Any]) -> str:
        repo = str(Path(args["repo"]).expanduser())
        command = ["git", "-C", repo, "diff", "--no-ext-diff", "--no-color", "HEAD", "--"]
        if "file" in args:
            if not args["file"].strip():
                raise ValueError("file must not be empty")
            command.append(args["file"])
        return _run(command)

    def git_log(self, args: dict[str, Any]) -> str:
        count = args.get("count", "20")
        if not count.isdecimal() or not 1 <= int(count) <= 100:
            raise ValueError("count must be between 1 and 100")
        repo = str(Path(args["repo"]).expanduser())
        command = [
            "git", "-C", repo, "log", "--no-color", "--decorate=short",
            f"--max-count={count}", "--date=short",
            "--format=%h%x09%ad%x09%d%x09%s",
        ]
        if "file" in args:
            if not args["file"].strip():
                raise ValueError("file must not be empty")
            command.extend(["--", args["file"]])
        return _run(command)

    def git_show(self, args: dict[str, Any]) -> str:
        repo = str(Path(args["repo"]).expanduser())
        revision = _validated_git_revision(args.get("revision", "HEAD"))
        command = [
            "git", "-C", repo, "show", "--no-ext-diff", "--no-color",
            "--decorate=short", "--format=fuller", revision, "--",
        ]
        if "file" in args:
            if not args["file"].strip():
                raise ValueError("file must not be empty")
            command.append(args["file"])
        return _run(command)

    def git_branches(self, args: dict[str, Any]) -> str:
        repo = str(Path(args["repo"]).expanduser())
        return _run([
            "git", "-C", repo, "for-each-ref", "--sort=-committerdate",
            "--format=%(refname:short)%09%(objectname:short)%09%(upstream:short)%09%(committerdate:short)%09%(subject)",
            "refs/heads", "refs/remotes",
        ])

    def git_blame(self, args: dict[str, Any]) -> str:
        if not args["file"].strip():
            raise ValueError("file must not be empty")
        start = args.get("start_line", "1")
        count = args.get("count", "40")
        if not start.isdecimal() or int(start) < 1:
            raise ValueError("start_line must be a positive line number")
        if not count.isdecimal() or not 1 <= int(count) <= 200:
            raise ValueError("count must be between 1 and 200")
        revision = _validated_git_revision(args.get("revision", "HEAD"))
        repo = str(Path(args["repo"]).expanduser())
        return _run([
            "git", "-C", repo, "blame", "--line-porcelain",
            "-L", f"{start},+{count}", revision, "--", args["file"],
        ])

    def _atomic_write(self, requested: Path, content: str) -> None:
        path = requested.resolve() if requested.is_symlink() else requested
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent,
                prefix=f".{path.name}.", delete=False,
            ) as handle:
                temporary = Path(handle.name)
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            if path.exists():
                temporary.chmod(stat.S_IMODE(path.stat().st_mode))
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def write_file(self, args: dict[str, Any]) -> str:
        requested = Path(args["path"]).expanduser()
        self._atomic_write(requested, args["content"])
        return json.dumps({"written": str(requested), "bytes": len(args["content"].encode())})

    def append_file(self, args: dict[str, Any]) -> str:
        requested = Path(args["path"]).expanduser()
        path = requested.resolve() if requested.is_symlink() else requested
        path.parent.mkdir(parents=True, exist_ok=True)
        data = args["content"].encode("utf-8")
        # O_NONBLOCK makes a pipe with no reader fail instead of hanging the open.
        descriptor = os.open(
            path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NONBLOCK, 0o600
        )
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise ValueError("path must be a regular file")
            view = memoryview(data)
            while view:
                written = os.write(descriptor, view)
                view = view[written:]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return json.dumps({"appended": str(requested), "bytes": len(data)})

    def create_directory(self, args: dict[str, Any]) -> str:
        path = Path(args["path"]).expanduser()
        if path.is_symlink():
            raise ValueError("directory path must not be a symlink")
        existed = path.exists()
        if existed and not path.is_dir():
            raise FileExistsError(f"A non-directory already exists at {path}")
        path.mkdir(parents=True, exist_ok=True)
        return json.dumps({"directory": str(path), "created": not existed})

    def copy_path(self, args: dict[str, Any]) -> str:
        source = Path(args["source"]).expanduser()
        destination = Path(args["destination"]).expanduser()
        if not source.exists() and not source.is_symlink():
            raise FileNotFoundError(f"Source does not exist: {source}")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Destination already exists: {destination}")
        if source.is_dir() and not source.is_symlink():
            resolved_source = source.resolve()
            resolved_destination = destination.resolve(strict=False)
            if resolved_destination == resolved_source or resolved_source in resolved_destination.parents:
                raise ValueError("destination must not be inside the source directory")
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            if source.is_symlink():
                destination.symlink_to(os.readlink(source))
                kind = "symlink"
            elif source.is_dir():
                shutil.copytree(source, destination, symlinks=True)
                kind = "directory"
            elif source.is_file():
                shutil.copy2(source, destination)
                kind = "file"
            else:
                raise ValueError("source must be a file, directory, or symlink")
        except Exception:
            if destination.is_symlink() or destination.is_file():
                destination.unlink(missing_ok=True)
            elif destination.is_dir():
                shutil.rmtree(destination)
            raise
        return json.dumps({"copied": str(source), "destination": str(destination), "type": kind})

    def move_path(self, args: dict[str, Any]) -> str:
        source = Path(args["source"]).expanduser()
        destination = Path(args["destination"]).expanduser()
        if not source.exists() and not source.is_symlink():
            raise FileNotFoundError(f"Source does not exist: {source}")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Destination already exists: {destination}")
        if source.is_dir() and not source.is_symlink():
            resolved_source = source.resolve()
            resolved_destination = destination.resolve(strict=False)
            if resolved_destination == resolved_source or resolved_source in resolved_destination.parents:
                raise ValueError("destination must not be inside the source directory")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
        if source.exists() or source.is_symlink() or not (destination.exists() or destination.is_symlink()):
            raise OSError("move did not reach the requested destination")
        return json.dumps({"moved": str(source), "destination": str(destination)})

    def set_path_permissions(self, args: dict[str, Any]) -> str:
        path = Path(args["path"]).expanduser()
        if not path.exists() and not path.is_symlink():
            raise FileNotFoundError(f"Path does not exist: {path}")
        if path.is_symlink():
            raise ValueError("permission changes on symlinks are not supported")
        raw_mode = args["mode"]
        if len(raw_mode) == 4 and raw_mode.startswith("0"):
            raw_mode = raw_mode[1:]
        if len(raw_mode) != 3 or any(character not in "01234567" for character in raw_mode):
            raise ValueError("mode must be a three-digit octal value such as 755")
        previous = stat.S_IMODE(path.stat().st_mode)
        requested = int(raw_mode, 8)
        path.chmod(requested)
        actual = stat.S_IMODE(path.stat().st_mode)
        if actual != requested:
            raise OSError("path did not reach requested permissions")
        return json.dumps({"path": str(path), "previous": oct(previous), "permissions": oct(actual)})

    def create_symlink(self, args: dict[str, Any]) -> str:
        target = args["target"]
        link = Path(args["link"]).expanduser()
        if not target:
            raise ValueError("target must not be empty")
        if link.exists() or link.is_symlink():
            raise FileExistsError(f"Link destination already exists: {link}")
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target)
        if not link.is_symlink() or os.readlink(link) != target:
            raise OSError("symbolic link did not reach requested target")
        return json.dumps({"link": str(link), "target": target})

    def replace_in_file(self, args: dict[str, Any]) -> str:
        requested = Path(args["path"]).expanduser()
        old = args["old_text"]
        if not old:
            raise ValueError("old_text must not be empty")
        path = requested.resolve() if requested.is_symlink() else requested
        with path.open("r", encoding="utf-8", newline="") as handle:
            content = handle.read(REPLACE_FILE_MAX_CHARS + 1)
        if len(content) > REPLACE_FILE_MAX_CHARS:
            raise ValueError(
                f"file exceeds the {REPLACE_FILE_MAX_CHARS}-character limit for replace_in_file"
            )
        occurrences = content.count(old)
        if occurrences != 1:
            raise ValueError(f"old_text must occur exactly once; found {occurrences}")
        replacement = content.replace(old, args["new_text"], 1)
        self._atomic_write(requested, replacement)
        return json.dumps({"updated": str(requested), "replacements": 1})

    def shell(self, args: dict[str, Any]) -> str:
        cwd = str(Path(args.get("cwd") or Path.home()).expanduser())
        return _run(["/bin/zsh", "-lc", args["command"]], cwd=cwd)

    def open_item(self, args: dict[str, Any]) -> str:
        target = args["target"]
        if not target.strip():
            raise ValueError("target must not be empty")
        kind = args.get("kind", "auto")
        if kind not in {"auto", "app", "path", "url"}:
            raise ValueError("kind must be auto, app, path, or url")
        path = Path(target).expanduser()
        if kind == "app":
            return _run(["open", "-a", target])
        if kind == "path":
            return _run(["open", str(path)])
        if kind == "url":
            if not urlparse(target).scheme:
                raise ValueError("url target must include a scheme")
            return _run(["open", target])
        if urlparse(target).scheme or path.exists() or path.suffix or "/" in target:
            return _run(["open", str(path) if target.startswith("~") else target])
        return _run(["open", "-a", target])

    def list_running_apps(self, args: dict[str, Any]) -> str:
        return _run(["osascript", "-e", LIST_APPS_SCRIPT], timeout=20)

    def activate_app(self, args: dict[str, Any]) -> str:
        if not args["app"].strip():
            raise ValueError("app must not be empty")
        return _run(["osascript", "-e", ACTIVATE_APP_SCRIPT, args["app"]], timeout=20)

    def list_app_windows(self, args: dict[str, Any]) -> str:
        if not args["app"].strip():
            raise ValueError("app must not be empty")
        return _run(["osascript", "-e", LIST_WINDOWS_SCRIPT, args["app"]], timeout=20)

    def wait_for_app_window(self, args: dict[str, Any]) -> str:
        if not args["app"].strip() or not args["window"].strip():
            raise ValueError("app and window must not be empty")
        state = args.get("state", "exists")
        if state not in {"exists", "absent"}:
            raise ValueError("state must be exists or absent")
        timeout = args.get("timeout", "10")
        if not timeout.isdecimal() or not 1 <= int(timeout) <= 30:
            raise ValueError("timeout must be between 1 and 30 seconds")
        return _run([
            "osascript", "-e", WAIT_WINDOW_SCRIPT,
            args["app"], args["window"], state, timeout,
        ], timeout=int(timeout) + 5)

    def focus_app_window(self, args: dict[str, Any]) -> str:
        if not args["app"].strip() or not args["window"].strip():
            raise ValueError("app and window must not be empty")
        index = args.get("index", "")
        if index and (not index.isdecimal() or int(index) < 1):
            raise ValueError("index must be a positive window number")
        return _run(["osascript", "-e", FOCUS_WINDOW_SCRIPT, args["app"], args["window"], index], timeout=20)

    def close_app_window(self, args: dict[str, Any]) -> str:
        if not args["app"].strip() or not args["window"].strip():
            raise ValueError("app and window must not be empty")
        index = args.get("index", "")
        if index and (not index.isdecimal() or int(index) < 1):
            raise ValueError("index must be a positive window number")
        return _run([
            "osascript", "-e", CLOSE_WINDOW_SCRIPT,
            args["app"], args["window"], index,
        ], timeout=20)

    def set_app_window_minimized(self, args: dict[str, Any]) -> str:
        if not args["app"].strip() or not args["window"].strip():
            raise ValueError("app and window must not be empty")
        if args["state"] not in {"on", "off"}:
            raise ValueError("state must be on or off")
        index = args.get("index", "")
        if index and (not index.isdecimal() or int(index) < 1):
            raise ValueError("index must be a positive window number")
        return _run([
            "osascript", "-e", SET_WINDOW_MINIMIZED_SCRIPT,
            args["app"], args["window"], index, args["state"],
        ], timeout=20)

    def set_app_window_fullscreen(self, args: dict[str, Any]) -> str:
        if not args["app"].strip() or not args["window"].strip():
            raise ValueError("app and window must not be empty")
        if args["state"] not in {"on", "off"}:
            raise ValueError("state must be on or off")
        index = args.get("index", "")
        if index and (not index.isdecimal() or int(index) < 1):
            raise ValueError("index must be a positive window number")
        return _run([
            "osascript", "-e", SET_WINDOW_FULLSCREEN_SCRIPT,
            args["app"], args["window"], index, args["state"],
        ], timeout=20)

    def move_app_window(self, args: dict[str, Any]) -> str:
        if not args["app"].strip() or not args["window"].strip():
            raise ValueError("app and window must not be empty")
        index = args.get("index", "")
        if index and (not index.isdecimal() or int(index) < 1):
            raise ValueError("index must be a positive window number")
        x = _bounded_integer(args["x"], "x", -10000, 10000)
        y = _bounded_integer(args["y"], "y", -10000, 10000)
        return _run([
            "osascript", "-e", MOVE_WINDOW_SCRIPT,
            args["app"], args["window"], index, str(x), str(y),
        ], timeout=20)

    def resize_app_window(self, args: dict[str, Any]) -> str:
        if not args["app"].strip() or not args["window"].strip():
            raise ValueError("app and window must not be empty")
        index = args.get("index", "")
        if index and (not index.isdecimal() or int(index) < 1):
            raise ValueError("index must be a positive window number")
        width = _bounded_integer(args["width"], "width", 100, 10000)
        height = _bounded_integer(args["height"], "height", 100, 10000)
        return _run([
            "osascript", "-e", RESIZE_WINDOW_SCRIPT,
            args["app"], args["window"], index, str(width), str(height),
        ], timeout=20)

    def inspect_app_ui(self, args: dict[str, Any]) -> str:
        offset = args.get("offset", "0")
        if not args["app"].strip() or not offset.isdecimal():
            raise ValueError("app must not be empty and offset must be nonnegative")
        limit = args.get("limit", "40")
        if not limit.isdecimal() or not 1 <= int(limit) <= 120:
            raise ValueError("limit must be between 1 and 120")
        return _run(["osascript", "-e", INSPECT_APP_SCRIPT, args["app"], offset, limit], timeout=20)

    def inspect_focused_app_element(self, args: dict[str, Any]) -> str:
        if not args["app"].strip():
            raise ValueError("app must not be empty")
        return _run(["osascript", "-e", INSPECT_FOCUSED_ELEMENT_SCRIPT, args["app"]], timeout=20)

    def wait_for_app_element(self, args: dict[str, Any]) -> str:
        if not all(args[key].strip() for key in ("app", "window", "role", "label")):
            raise ValueError("app, window, role, and label must not be empty")
        state = args.get("state", "enabled")
        if state not in {"exists", "enabled", "disabled", "absent"}:
            raise ValueError("state must be exists, enabled, disabled, or absent")
        timeout = args.get("timeout", "10")
        if not timeout.isdecimal() or not 1 <= int(timeout) <= 30:
            raise ValueError("timeout must be between 1 and 30 seconds")
        return _run([
            "osascript", "-e", WAIT_ELEMENT_SCRIPT,
            args["app"], args["window"], args["role"], args["label"], state, timeout,
        ], timeout=int(timeout) + 5)

    def inspect_app_menu(self, args: dict[str, Any]) -> str:
        if not args["app"].strip():
            raise ValueError("app must not be empty")
        if args.get("submenu") and not args.get("menu"):
            raise ValueError("submenu requires a menu")
        return _run([
            "osascript", "-e", INSPECT_MENU_SCRIPT,
            args["app"], args.get("menu", ""), args.get("submenu", ""),
        ], timeout=20)

    def wait_for_app_menu_item(self, args: dict[str, Any]) -> str:
        if not all(args[key].strip() for key in ("app", "menu", "item")):
            raise ValueError("app, menu, and item must not be empty")
        state = args.get("state", "enabled")
        if state not in {"exists", "enabled", "disabled", "absent"}:
            raise ValueError("state must be exists, enabled, disabled, or absent")
        timeout = args.get("timeout", "10")
        if not timeout.isdecimal() or not 1 <= int(timeout) <= 30:
            raise ValueError("timeout must be between 1 and 30 seconds")
        return _run([
            "osascript", "-e", WAIT_MENU_ITEM_SCRIPT,
            args["app"], args["menu"], args["item"], args.get("submenu", ""), state, timeout,
        ], timeout=int(timeout) + 5)

    def click_app_menu_item(self, args: dict[str, Any]) -> str:
        if not all(args[key].strip() for key in ("app", "menu", "item")):
            raise ValueError("app, menu, and item must not be empty")
        return _run([
            "osascript", "-e", CLICK_MENU_ITEM_SCRIPT,
            args["app"], args["menu"], args["item"], args.get("submenu", ""),
        ], timeout=20)

    def click_app_element(self, args: dict[str, Any]) -> str:
        if not all(args[key].strip() for key in ("app", "window", "role")):
            raise ValueError("app, window, and role must not be empty")
        index = args.get("index", "")
        if index and (not index.isdecimal() or int(index) < 1):
            raise ValueError("index must be a positive element number")
        label = args.get("label", "")
        if not label and not index:
            raise ValueError("label or inspected index is required")
        return _run([
            "osascript", "-e", CLICK_ELEMENT_SCRIPT,
            args["app"], args["window"], args["role"], label, index,
        ], timeout=20)

    def show_app_element_menu(self, args: dict[str, Any]) -> str:
        if not all(args[key].strip() for key in ("app", "window", "role")):
            raise ValueError("app, window, and role must not be empty")
        label, index = args.get("label", ""), args.get("index", "")
        if index and (not index.isdecimal() or int(index) < 1):
            raise ValueError("index must be a positive element number")
        if not label and not index:
            raise ValueError("label or inspected index is required")
        return _run([
            "osascript", "-e", SHOW_ELEMENT_MENU_SCRIPT,
            args["app"], args["window"], args["role"], label, index,
        ], timeout=20)

    def select_app_popup_item(self, args: dict[str, Any]) -> str:
        if not all(args[key].strip() for key in ("app", "window", "item")):
            raise ValueError("app, window, and item must not be empty")
        label, index = args.get("label", ""), args.get("index", "")
        if index and (not index.isdecimal() or int(index) < 1):
            raise ValueError("index must be a positive element number")
        if not label and not index:
            raise ValueError("label or inspected index is required")
        return _run([
            "osascript", "-e", SELECT_POPUP_ITEM_SCRIPT,
            args["app"], args["window"], label, index, args["item"],
        ], timeout=20)

    def type_in_app(self, args: dict[str, Any]) -> str:
        if not args["app"].strip() or not args["window"].strip() or not args["text"]:
            raise ValueError("app, window, and text must not be empty")
        role, label, index = (args.get(key, "") for key in ("role", "label", "index"))
        if label and not role:
            raise ValueError("label requires a role")
        if role and role not in {"AXTextField", "AXTextArea", "AXComboBox"}:
            raise ValueError("role must be AXTextField, AXTextArea, or AXComboBox")
        if index and (not role or not index.isdecimal() or int(index) < 1):
            raise ValueError("index requires a text field and a positive element number")
        if role and not (label or index):
            raise ValueError("targeted typing requires a label or inspected index")
        return _run([
            "osascript", "-e", TYPE_TEXT_SCRIPT,
            args["app"], args["window"], args["text"], role, label, index, "append",
        ], timeout=20)

    def replace_app_text(self, args: dict[str, Any]) -> str:
        if not args["app"].strip() or not args["window"].strip():
            raise ValueError("app and window must not be empty")
        role, label, index = (args.get(key, "") for key in ("role", "label", "index"))
        if role not in {"AXTextField", "AXTextArea", "AXComboBox"}:
            raise ValueError("role must be AXTextField, AXTextArea, or AXComboBox")
        if index and (not index.isdecimal() or int(index) < 1):
            raise ValueError("index must be a positive element number")
        if not label and not index:
            raise ValueError("label or inspected index is required")
        return _run([
            "osascript", "-e", TYPE_TEXT_SCRIPT,
            args["app"], args["window"], args["text"], role, label, index, "replace",
        ], timeout=20)

    def set_app_toggle(self, args: dict[str, Any]) -> str:
        if not args["app"].strip() or not args["window"].strip():
            raise ValueError("app and window must not be empty")
        if args["role"] not in {"AXCheckBox", "AXSwitch", "AXDisclosureTriangle"}:
            raise ValueError("role must be AXCheckBox, AXSwitch, or AXDisclosureTriangle")
        if args["state"] not in {"on", "off"}:
            raise ValueError("state must be on or off")
        label, index = args.get("label", ""), args.get("index", "")
        if index and (not index.isdecimal() or int(index) < 1):
            raise ValueError("index must be a positive element number")
        if not label and not index:
            raise ValueError("label or inspected index is required")
        return _run([
            "osascript", "-e", SET_TOGGLE_SCRIPT,
            args["app"], args["window"], args["role"], label, index, args["state"],
        ], timeout=20)

    def select_app_radio(self, args: dict[str, Any]) -> str:
        if not args["app"].strip() or not args["window"].strip():
            raise ValueError("app and window must not be empty")
        label, index = args.get("label", ""), args.get("index", "")
        if index and (not index.isdecimal() or int(index) < 1):
            raise ValueError("index must be a positive element number")
        if not label and not index:
            raise ValueError("label or inspected index is required")
        return _run([
            "osascript", "-e", SELECT_RADIO_SCRIPT,
            args["app"], args["window"], label, index,
        ], timeout=20)

    def adjust_app_control(self, args: dict[str, Any]) -> str:
        if not args["app"].strip() or not args["window"].strip():
            raise ValueError("app and window must not be empty")
        if args["role"] not in {"AXSlider", "AXIncrementor"}:
            raise ValueError("role must be AXSlider or AXIncrementor")
        if args["direction"] not in {"increase", "decrease"}:
            raise ValueError("direction must be increase or decrease")
        label, index = args.get("label", ""), args.get("index", "")
        if index and (not index.isdecimal() or int(index) < 1):
            raise ValueError("index must be a positive element number")
        if not label and not index:
            raise ValueError("label or inspected index is required")
        steps = args.get("steps", "1")
        if not steps.isdecimal() or not 1 <= int(steps) <= 20:
            raise ValueError("steps must be between 1 and 20")
        return _run([
            "osascript", "-e", ADJUST_CONTROL_SCRIPT,
            args["app"], args["window"], args["role"], label, index,
            args["direction"], steps,
        ], timeout=20)

    def press_app_key(self, args: dict[str, Any]) -> str:
        if not args["app"].strip() or not args["window"].strip():
            raise ValueError("app and window must not be empty")
        script = key_script(args["key"], args.get("modifiers", ""))
        return _run([
            "osascript", "-e", script, args["app"], args["window"], args["key"],
        ], timeout=20)

    def speak(self, args: dict[str, Any]) -> str:
        return _run(["say", "--", args["text"]])

    def notify(self, args: dict[str, Any]) -> str:
        return _run(["osascript", "-e", NOTIFY_SCRIPT, args["message"], args["title"]])

    def system_info(self, args: dict[str, Any]) -> str:
        return json.dumps(
            {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "hostname": platform.node(),
                "user": os.getenv("USER"),
                "home": str(Path.home()),
            }
        )

    def get_clipboard(self, args: dict[str, Any]) -> str:
        return _run(["pbpaste"])

    def set_clipboard(self, args: dict[str, Any]) -> str:
        result = subprocess.run(
            ["pbcopy"], input=args["text"], text=True, capture_output=True, timeout=10,
            check=False,
        )
        if result.returncode != 0:
            return json.dumps({
                "exit_code": result.returncode,
                "error": f"Clipboard write failed: {result.stderr.strip()[-1000:]}",
            })
        return json.dumps({"exit_code": 0, "characters": len(args["text"])})

    def create_reminder(self, args: dict[str, Any]) -> str:
        if not args["title"].strip():
            raise ValueError("title must not be empty")
        script = """on run argv
tell application "Reminders"
  tell default list
    set createdReminder to make new reminder with properties {name:item 1 of argv, body:item 2 of argv}
    return name of createdReminder
  end tell
end tell
end run"""
        return _run(["osascript", "-e", script, args["title"], args.get("notes", "")])

    def get_calendar_events(self, args: dict[str, Any]) -> str:
        script = """set startOfDay to current date
set time of startOfDay to 0
set endOfDay to startOfDay + (1 * days)
tell application "Calendar"
  set rows to {}
  repeat with cal in calendars
    repeat with eventItem in (every event of cal whose start date is greater than or equal to startOfDay and start date is less than endOfDay)
      set end of rows to (summary of eventItem) & " | " & ((start date of eventItem) as string)
    end repeat
  end repeat
  return rows as string
end tell"""
        return _run(["osascript", "-e", script])

    def run_applescript(self, args: dict[str, Any]) -> str:
        return _run(["osascript", "-e", args["script"]])

    def trash_path(self, args: dict[str, Any]) -> str:
        source = Path(args["path"]).expanduser().absolute()
        if not source.exists() and not source.is_symlink():
            raise FileNotFoundError(source)
        trash_directory = (Path.home() / ".Trash").absolute()
        if trash_directory == source or trash_directory.is_relative_to(source):
            raise ValueError("Cannot move the Trash or its parent into the Trash")
        trash_directory.mkdir(mode=0o700, exist_ok=True)
        trash = trash_directory / source.name
        suffix = 1
        while trash.exists() or trash.is_symlink():
            trash = trash_directory / f"{source.stem}-{suffix}{source.suffix}"
            suffix += 1
        shutil.move(str(source), str(trash))
        return json.dumps({"trashed": str(source), "recoverable_at": str(trash)})
