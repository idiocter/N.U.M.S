"""Declarative, versioned task suites. Loading a suite never executes code."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

from .harness_device import DEVICE_CHECKS, DEVICE_TOOLS


PATH_KEYS = {
    "read_file": ("path",), "read_lines": ("path",), "write_file": ("path",),
    "replace_in_file": ("path",), "append_file": ("path",),
    "create_directory": ("path",), "list_directory": ("path",),
    "find_files": ("path",), "search_files": ("path",), "path_info": ("path",),
    "hash_file": ("path",), "copy_path": ("source", "destination"),
    "move_path": ("source", "destination"),
}
CHECKS = {"file_equals", "file_contains", "absent", "reply_contains", "tool_used", "python_tests"} | DEVICE_CHECKS
MAX_SUITE_BYTES = 2_000_000


def relative_path(value: Any) -> str:
    if (
        not isinstance(value, str) or not value or "\x00" in value
        or "\\" in value or PurePosixPath(value).is_absolute()
        or ".." in PurePosixPath(value).parts or value.startswith("~")
    ):
        raise ValueError(f"expected a relative workspace path: {value!r}")
    return value


def validate_suite(suite: Any) -> dict[str, Any]:
    if not isinstance(suite, dict) or type(suite.get("version")) is not int or suite["version"] != 1:
        raise ValueError("suite must be a version 1 JSON object")
    if not isinstance(suite.get("name"), str) or not suite["name"].strip():
        raise ValueError("suite needs a name")
    cases = suite.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("suite needs at least one case")
    seen = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("each case must be an object")
        identifier = case.get("id")
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", identifier):
            raise ValueError("case id must be a short name containing letters, digits, hyphens or underscores")
        if identifier in seen:
            raise ValueError(f"duplicate case id: {identifier}")
        seen.add(identifier)
        if not isinstance(case.get("category"), str) or not case["category"].strip():
            raise ValueError(f"{identifier}: case needs a category")
        prompts = case.get("prompts")
        if not isinstance(prompts, list) or not prompts or any(
            not isinstance(prompt, str) or not prompt.strip() for prompt in prompts
        ):
            raise ValueError(f"{identifier}: prompts must be nonempty strings")
        fixtures = case.get("files", {})
        if not isinstance(fixtures, dict):
            raise ValueError(f"{identifier}: files must be an object")
        for path, content in fixtures.items():
            relative_path(path)
            if path == "." or not isinstance(content, str):
                raise ValueError(f"{identifier}: fixtures need file paths and text contents")
        normalized = [str(PurePosixPath(path)) for path in fixtures]
        if len(set(normalized)) != len(normalized):
            raise ValueError(f"{identifier}: duplicate normalized fixture paths")
        for path in normalized:
            if any(str(parent) in normalized for parent in PurePosixPath(path).parents):
                raise ValueError(f"{identifier}: fixture file conflicts with a parent directory")
        tools = case.get("tools")
        if not isinstance(tools, list) or not tools or any(
            not isinstance(tool, str) or tool not in {*PATH_KEYS, *DEVICE_TOOLS, "run_python_tests"} for tool in tools
        ) or len(tools) != len(set(tools)):
            raise ValueError(f"{identifier}: tools must be a unique supported tool list")
        device = case.get("device")
        if device is not None:
            if not isinstance(device, dict) or device.get("app") != "TextEdit":
                raise ValueError(f"{identifier}: device fixtures currently support TextEdit only")
            document = relative_path(device.get("document"))
            if document not in fixtures or "/" in document or not document.startswith("NUMS-Harness-") or not document.endswith(".txt"):
                raise ValueError(f"{identifier}: device document must be a NUMS-Harness-*.txt fixture at the workspace root")
            if len(fixtures[document].encode("utf-8")) > 8000:
                raise ValueError(f"{identifier}: device fixture must fit within 8000 bytes")
            if any(tool not in DEVICE_TOOLS for tool in tools):
                raise ValueError(f"{identifier}: device tasks only offer scoped UI tools")
        elif any(tool in DEVICE_TOOLS for tool in tools):
            raise ValueError(f"{identifier}: UI tools require a device fixture")
        checks = case.get("checks")
        if not isinstance(checks, list) or not checks:
            raise ValueError(f"{identifier}: checks cannot be empty")
        for check in checks:
            if (
                not isinstance(check, dict) or not isinstance(check.get("kind"), str)
                or check["kind"] not in CHECKS
            ):
                raise ValueError(f"{identifier}: unknown verifier")
            kind = check["kind"]
            if kind in DEVICE_CHECKS:
                if device is None:
                    raise ValueError(f"{identifier}: device verifiers require a device fixture")
                if kind == "app_text_equals" and not isinstance(check.get("text"), str):
                    raise ValueError(f"{identifier}: app_text_equals needs text")
                if kind == "window_minimized" and type(check.get("state")) is not bool:
                    raise ValueError(f"{identifier}: window_minimized needs a boolean state")
                if kind == "window_size" and any(
                    type(check.get(key)) is not int or not 100 <= check[key] <= 10000
                    for key in ("width", "height")
                ):
                    raise ValueError(f"{identifier}: window_size needs bounded integer dimensions")
                if kind == "device_action" and (
                    check.get("tool") not in tools or not isinstance(check.get("arguments"), dict)
                ):
                    raise ValueError(f"{identifier}: device_action needs an offered tool and argument subset")
            if kind in {"file_equals", "file_contains", "absent"}:
                relative_path(check.get("path"))
            if kind in {"file_equals", "file_contains", "reply_contains"}:
                if not isinstance(check.get("text"), str):
                    raise ValueError(f"{identifier}: text verifier needs text")
                if kind != "file_equals" and not check["text"].strip():
                    raise ValueError(f"{identifier}: contains verifier needs nonempty text")
            if kind == "tool_used" and check.get("tool") not in tools:
                raise ValueError(f"{identifier}: tool_used must name an offered tool")
            if kind == "python_tests":
                path = relative_path(check.get("path"))
                if path not in fixtures:
                    raise ValueError(f"{identifier}: python_tests must name an immutable fixture")
                if not path.endswith(".py"):
                    raise ValueError(f"{identifier}: Python test fixtures must end in .py")
    return suite


def load_suite(path: Path | None = None) -> dict[str, Any]:
    source = path or Path(__file__).with_name("harness_tasks.json")
    with source.open("rb") as handle:
        data = handle.read(MAX_SUITE_BYTES + 1)
    if len(data) > MAX_SUITE_BYTES:
        raise ValueError("suite exceeds the 2 MB limit")
    return validate_suite(json.loads(data.decode("utf-8")))


def suite_digest(suite: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(suite, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
