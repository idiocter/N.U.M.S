"""Build synthetic, observation-conditioned tool-use data for a local LoRA experiment.

These scenarios are authored labels, not successful recordings from a real Mac.
Scenario variants stay in one split. Shared templates make this a diagnostic
evaluation, not an independent measure of general desktop capability.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

from nums.tools import TOOL_SCHEMAS, validate_tool_arguments
from training.build_dataset import build
from training.evaluate import _case_fingerprint, load_cases


TOOLS = {tool["function"]["name"]: tool for tool in TOOL_SCHEMAS}
DEVICE_NAMES = ["inspect_app_ui", "replace_app_text", "press_app_key",
                "focus_app_window", "resize_app_window", "set_app_window_minimized"]
DEVICE_PROMPT = (
    "You are NUMS controlling a dedicated TextEdit fixture. Use the offered UI tools. "
    "Inspect the app UI before typing, use its observed AXTextArea index, and verify after actions. "
    "Save with press_app_key key=s modifiers=command. Use the exact app and window below. "
    "Preserve unrelated windows and documents.\n"
)


def assistant(name: str, arguments: dict, answer: str = "") -> dict:
    if name == "none":
        return {"role": "assistant", "content": answer}
    error = validate_tool_arguments(name, arguments)
    if error:
        raise ValueError(error)
    return {"role": "assistant", "content": "", "tool_calls": [{
        "id": "call_1", "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }]}


def example(identifier: str, group: str, messages: list[dict], name: str,
            arguments: dict, answer: str = "") -> dict:
    row = {
        "id": identifier, "group": group, "source": "authored-synthetic-device-v1",
        "messages": [*copy.deepcopy(messages), assistant(name, arguments, answer)],
        "tools": [TOOLS[name] for name in DEVICE_NAMES],
        "expected_tool": name, "expected_arguments": arguments,
    }
    row["case_fingerprint"] = _case_fingerprint(row)
    return row


def scenario(split: str, number: int) -> list[dict]:
    group = f"device-{split}-{number:02d}"
    window = f"NUMS-Harness-{split.title()}-{number:02d}.txt"
    # Test layouts use indices not present in training layouts.
    index = str(2 + number % 8 if split != "test" else 11 + number % 6)
    text = f"{split.title()} note {number:02d} is ready.\n"
    args = {"app": "TextEdit", "window": window}
    before = {"window": window, "text": "Draft.\n", "modified": False,
              "frontmost": True, "minimized": False, "width": 700, "height": 500}
    prompt = {
        "train": f"Replace the fixture text with exactly {json.dumps(text)} and save it, then verify.",
        "valid": f"Update this document to {json.dumps(text)}. Save the change and check the result.",
        "test": f"Put precisely {json.dumps(text)} in the dedicated document; save and confirm it.",
    }[split]
    start = [{"role": "system", "content": DEVICE_PROMPT + json.dumps({
        "app": "TextEdit", "window": window, "before": before,
    })}, {"role": "user", "content": prompt}]
    rows = []

    def add(stage: str, history: list[dict], name: str, arguments: dict, answer: str = "") -> None:
        rows.append(example(f"{group}-{stage}", group, history, name, arguments, answer))

    def observed(history: list[dict], name: str, arguments: dict, output: dict) -> list[dict]:
        return [*history, assistant(name, arguments),
                {"role": "tool", "tool_name": name, "content": json.dumps(output)}]

    lines = [f"Window: {window}", f"Total elements: {int(index) + 2}"]
    for i in range(1, int(index) + 3):
        role = "AXTextArea" if str(i) == index else ("AXScrollArea" if i == 1 else "AXButton")
        lines.append(f"{i}\t{role}\tmissing value\tmissing value\tenabled\t")
    inspect_result = {"exit_code": 0, "output": "\n".join(lines)}
    inspected = observed(start, "inspect_app_ui", {"app": "TextEdit"}, inspect_result)
    replacement = {**args, "role": "AXTextArea", "index": index, "text": text}
    add("inspect", start, "inspect_app_ui", {"app": "TextEdit"})
    add("replace", inspected, "replace_app_text", replacement)
    wrong = {**replacement, "index": "1", "label": "AXTextArea"}
    rejected = observed(inspected, "replace_app_text", wrong, {
        "error": "ValueError: target must match a role and index or label from inspect_app_ui",
    })
    add("correct-index", rejected, "replace_app_text", replacement)
    edited = observed(inspected, "replace_app_text", replacement, {"exit_code": 0, "output": "Replaced text"})
    save = {**args, "key": "s", "modifiers": "command"}
    add("save", edited, "press_app_key", save)
    invalid_save = observed(edited, "press_app_key", {**args, "key": "return", "modifiers": "command"}, {
        "error": "ValueError: fixture shortcuts are limited to Command-S and Command-A",
    })
    add("correct-shortcut", invalid_save, "press_app_key", save)
    saved = observed(edited, "press_app_key", save, {"exit_code": 0, "output": "Pressed key"})
    add("verify", saved, "inspect_app_ui", {"app": "TextEdit"})
    missing = observed(inspected, "focus_app_window", args, {
        "error": "DeviceBlocked: Fixture inspection failed: Fixture document is missing or ambiguous",
    })
    add("missing-document", missing, "none", {},
        "The fixture document is no longer available. I stopped and cannot confirm the edit or save.")

    window_start = copy.deepcopy(start)
    width, height = str(600 + number * 10), str(450 + number * 5)
    window_start[-1]["content"] = f"Inspect the fixture, resize it to {width} by {height}, minimize, restore, focus, then verify. Preserve its text."
    window_inspected = observed(window_start, "inspect_app_ui", {"app": "TextEdit"}, inspect_result)
    resize = {**args, "width": width, "height": height}
    add("resize", window_inspected, "resize_app_window", resize)
    resized = observed(window_inspected, "resize_app_window", resize, {"exit_code": 0, "output": "Resized"})
    minimize, restore = {**args, "state": "on"}, {**args, "state": "off"}
    add("minimize", resized, "set_app_window_minimized", minimize)
    minimized = observed(resized, "set_app_window_minimized", minimize, {"exit_code": 0, "output": "Minimized"})
    add("restore", minimized, "set_app_window_minimized", restore)
    restored = observed(minimized, "set_app_window_minimized", restore, {"exit_code": 0, "output": "Restored"})
    add("focus", restored, "focus_app_window", args)
    focused = observed(restored, "focus_app_window", args, {"exit_code": 0, "output": "Focused"})
    add("verify-window", focused, "inspect_app_ui", {"app": "TextEdit"})
    return rows


def build_device_data(destination: Path) -> dict[str, int]:
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    seed = Path(__file__).with_name("seed_examples.jsonl")
    build(seed, destination / "general")
    manifest: dict = {"version": 1, "source": "synthetic-v1", "splits": {}}
    for split, count in (("train", 24), ("valid", 4), ("test", 6)):
        rows = [row for n in range(count) for row in scenario(split, n)]
        for line in (destination / "general" / f"{split}.jsonl").read_text().splitlines():
            row = json.loads(line)
            for message in row["messages"]:
                message.setdefault("content", "")
            expected = row["expected_tool"]
            others = sorted(name for name in TOOLS if name != expected)
            # Keep general tool rehearsal within the small local context budget.
            offset = int(hashlib.sha256(row["id"].encode()).hexdigest()[:8], 16) % len(others)
            names = ([expected] if expected != "none" else []) + [others[(offset + j) % len(others)] for j in range(3)]
            row["tools"] = [TOOLS[name] for name in sorted(names)]
            row["case_fingerprint"] = _case_fingerprint(row)
            row["source"] = "seed_examples.jsonl"
            rows.append(row)
        rows.sort(key=lambda row: hashlib.sha256(row["id"].encode()).hexdigest())
        path = destination / f"{split}.jsonl"
        with path.open("x", encoding="utf-8") as handle:
            os.chmod(path, 0o600)
            handle.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        load_cases(path)
        manifest["splits"][split] = {"count": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {name: info["count"] for name, info in manifest["splits"].items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    print(build_device_data(parser.parse_args().destination))
