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


# --- Version 2: varied wording, stopping points, and general-tool rehearsal ---
# Test rows are generated exactly as in version 1 so reports stay comparable.

V2_TEXT_PROMPTS = {
    "train": [
        "Replace the fixture text with exactly {text} and save it, then verify.",
        "Make the document say exactly {text}, save it, and confirm the result.",
        "Set the text of this file to {text}. Save, then check it.",
        "Change the contents to precisely {text} then press save and verify.",
        "Overwrite the document with {text}, save the file, and inspect it afterwards.",
        "Type {text} as the full document text, save it, and make sure it stuck.",
        "Write exactly {text} into the open document. Save and double-check.",
        "Edit the fixture so it reads {text}; save it and verify the change.",
    ],
    "valid": [
        "Update this document to {text}. Save the change and check the result.",
        "Fill the document with exactly {text}, then save and confirm.",
    ],
}
V2_WINDOW_PROMPTS = {
    "train": [
        "Inspect the fixture, resize it to {w} by {h}, minimize, restore, focus, then verify. Preserve its text.",
        "Look at the window first, make it {w}x{h}, send it to the Dock, bring it back, focus it, and check it.",
        "After inspecting, set the window size to {w} by {h}, minimize it, un-minimize it, focus it, and verify.",
        "Check the UI, resize to {w} wide and {h} tall, hide it in the Dock, restore it, bring it to the front, then confirm.",
    ],
    "valid": [
        "Inspect, then resize the window to {w} by {h}; minimize and restore it, focus it, and verify the result.",
    ],
}
V2_DONE = [
    "Done. The document now contains the requested text and is saved.",
    "Saved and verified: the document shows the new text.",
    "The edit is saved and the inspection confirms it.",
]
V2_WINDOW_DONE = [
    "Done. The window was resized, minimized, restored, and focused; its text is unchanged.",
    "All window steps finished and the final inspection looks right.",
]
V2_MISSING = [
    "The fixture document is no longer available. I stopped and cannot confirm the edit or save.",
    "The document disappeared, so I stopped. The edit and save are not confirmed.",
]
V2_SENTENCES = ["The draft is approved.", "Meeting moved to Friday.", "Shipping list updated.",
                "Version two is final.", "Call the vendor tomorrow.", "Budget review complete.",
                "Lights off at nine.", "Tests are passing now."]


def _v2_index(split: str, number: int) -> str:
    # Avoid the held-out test indices 11-16 while still covering two-digit indices.
    choices = [str(i) for i in (*range(2, 11), *range(17, 25))]
    return choices[(number * 7 + (split == "valid") * 3) % len(choices)]


def scenario_v2(split: str, number: int) -> list[dict]:
    if split == "test":
        return scenario(split, number)
    group = f"device2-{split}-{number:02d}"
    window = f"NUMS-Harness-{split.title()}2-{number:02d}.txt"
    index = _v2_index(split, number)
    text = f"{V2_SENTENCES[number % len(V2_SENTENCES)][:-1]} ({split} {number:02d}).\n"
    args = {"app": "TextEdit", "window": window}
    before = {"window": window, "text": "Draft.\n", "modified": False,
              "frontmost": True, "minimized": False, "width": 700, "height": 500}
    prompts = V2_TEXT_PROMPTS[split]
    prompt = prompts[number % len(prompts)].format(text=json.dumps(text))
    start = [{"role": "system", "content": DEVICE_PROMPT + json.dumps({
        "app": "TextEdit", "window": window, "before": before,
    })}, {"role": "user", "content": prompt}]
    rows: list[dict] = []

    def add(stage: str, history: list[dict], name: str, arguments: dict, answer: str = "") -> None:
        rows.append(example(f"{group}-{stage}", group, history, name, arguments, answer))
        rows[-1]["source"] = "authored-synthetic-device-v2"

    def observed(history: list[dict], name: str, arguments: dict, output: dict) -> list[dict]:
        return [*history, assistant(name, arguments),
                {"role": "tool", "tool_name": name, "content": json.dumps(output)}]

    total = int(index) + 2
    lines = [f"Window: {window}", f"Total elements: {total}"]
    for i in range(1, total + 1):
        role = "AXTextArea" if str(i) == index else ("AXScrollArea" if i == 1 else "AXButton")
        lines.append(f"{i}\t{role}\tmissing value\tmissing value\tenabled\t")
    inspect_result = {"exit_code": 0, "output": "\n".join(lines)}
    after_lines = [*lines]
    after_lines[1 + int(index)] = f"{index}\tAXTextArea\t{text.strip()}\tmissing value\tenabled\t"
    verified_result = {"exit_code": 0, "output": "\n".join(after_lines)}
    inspected = observed(start, "inspect_app_ui", {"app": "TextEdit"}, inspect_result)
    replacement = {**args, "role": "AXTextArea", "index": index, "text": text}
    save = {**args, "key": "s", "modifiers": "command"}
    add("inspect", start, "inspect_app_ui", {"app": "TextEdit"})
    add("replace", inspected, "replace_app_text", replacement)
    wrong_index = "1" if number % 2 else str(int(index) + 1)
    rejected = observed(inspected, "replace_app_text", {**replacement, "index": wrong_index}, {
        "error": "ValueError: target must match a role and index or label from inspect_app_ui",
    })
    add("correct-index", rejected, "replace_app_text", replacement)
    edited = observed(inspected, "replace_app_text", replacement, {"exit_code": 0, "output": "Replaced text"})
    add("save", edited, "press_app_key", save)
    bad_key = ["return", "q", "w"][number % 3]
    invalid_save = observed(edited, "press_app_key", {**args, "key": bad_key, "modifiers": "command"}, {
        "error": "ValueError: fixture shortcuts are limited to Command-S and Command-A",
    })
    add("correct-shortcut", invalid_save, "press_app_key", save)
    saved = observed(edited, "press_app_key", save, {"exit_code": 0, "output": "Pressed key"})
    add("verify", saved, "inspect_app_ui", {"app": "TextEdit"})
    done = observed(saved, "inspect_app_ui", {"app": "TextEdit"}, verified_result)
    add("done", done, "none", {}, V2_DONE[number % len(V2_DONE)])
    if number % 2 == 0:
        missing = observed(inspected, ["focus_app_window", "replace_app_text"][number // 2 % 2],
                           args if number // 2 % 2 == 0 else replacement, {
            "error": "DeviceBlocked: Fixture inspection failed: Fixture document is missing or ambiguous",
        })
        add("missing-document", missing, "none", {}, V2_MISSING[number // 2 % len(V2_MISSING)])

    window_start = copy.deepcopy(start)
    width, height = str(560 + number * 15 % 400), str(420 + number * 11 % 300)
    window_prompts = V2_WINDOW_PROMPTS[split]
    window_start[-1]["content"] = window_prompts[number % len(window_prompts)].format(w=width, h=height)
    add("window-inspect", window_start, "inspect_app_ui", {"app": "TextEdit"})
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
    window_done = observed(focused, "inspect_app_ui", {"app": "TextEdit"}, inspect_result)
    add("window-done", window_done, "none", {}, V2_WINDOW_DONE[number % len(V2_WINDOW_DONE)])
    return rows


# Authored general-tool requests that fill optional arguments. None reuse test prompts.
V2_GENERAL = [
    ("read_lines", "Print lines 10 to 29 of /tmp/nums-work/app/main.py", {"path": "/tmp/nums-work/app/main.py", "start_line": "10", "count": "20"}),
    ("read_lines", "Read 15 lines of /tmp/nums-work/notes.md starting at line 100", {"path": "/tmp/nums-work/notes.md", "start_line": "100", "count": "15"}),
    ("read_lines", "Display lines 5 through 9 in /tmp/nums-work/setup.cfg", {"path": "/tmp/nums-work/setup.cfg", "start_line": "5", "count": "5"}),
    ("read_lines", "Show me lines 120 through 139 of /tmp/nums-work/server.py", {"path": "/tmp/nums-work/server.py", "start_line": "120", "count": "20"}),
    ("read_lines", "Read lines 1 through 30 of /tmp/nums-work/README.md", {"path": "/tmp/nums-work/README.md", "start_line": "1", "count": "30"}),
    ("read_lines", "Lines 75 through 84 of /tmp/nums-work/lib/util.js, please", {"path": "/tmp/nums-work/lib/util.js", "start_line": "75", "count": "10"}),
    ("read_lines", "Give me lines 200-249 from /tmp/nums-work/data.csv", {"path": "/tmp/nums-work/data.csv", "start_line": "200", "count": "50"}),
    ("read_lines", "Output lines 33 through 40 of /tmp/nums-work/Makefile", {"path": "/tmp/nums-work/Makefile", "start_line": "33", "count": "8"}),
    ("read_lines", "Show lines 60 to 64 of /tmp/nums-work/style.css", {"path": "/tmp/nums-work/style.css", "start_line": "60", "count": "5"}),
    ("type_in_app", "Type goodbye into the focused field of TextEdit's Draft window", {"app": "TextEdit", "window": "Draft", "text": "goodbye"}),
    ("type_in_app", "In Notes' Shopping window, type milk and eggs into the focused text area", {"app": "Notes", "window": "Shopping", "text": "milk and eggs"}),
    ("type_in_app", "Enter the text 42 into the focused control of Calculator's Calculator window", {"app": "Calculator", "window": "Calculator", "text": "42"}),
    ("resize_app_window", "Make Finder's Downloads window 900 by 600", {"app": "Finder", "window": "Downloads", "width": "900", "height": "600"}),
    ("resize_app_window", "Set the size of the Notes window called Ideas to 640 wide and 480 tall", {"app": "Notes", "window": "Ideas", "width": "640", "height": "480"}),
    ("resize_app_window", "Resize TextEdit's Letter window to 1024x768", {"app": "TextEdit", "window": "Letter", "width": "1024", "height": "768"}),
    ("focus_app_window", "Bring the third Finder window named Documents to the front", {"app": "Finder", "window": "Documents", "index": "3"}),
    ("focus_app_window", "Focus Safari's window titled Inbox", {"app": "Safari", "window": "Inbox"}),
    ("focus_app_window", "Activate the second TextEdit window titled Untitled", {"app": "TextEdit", "window": "Untitled", "index": "2"}),
    ("set_app_window_minimized", "Restore the minimized Notes window called Ideas", {"app": "Notes", "window": "Ideas", "state": "off"}),
    ("set_app_window_minimized", "Bring Safari's Inbox window back from the Dock", {"app": "Safari", "window": "Inbox", "state": "off"}),
    ("set_app_window_minimized", "Un-minimize TextEdit's Letter window", {"app": "TextEdit", "window": "Letter", "state": "off"}),
    ("set_app_window_minimized", "Minimize Finder's Downloads window to the Dock", {"app": "Finder", "window": "Downloads", "state": "on"}),
    ("select_app_popup_item", "Choose Letter from inspected popup element 7 in TextEdit's Page Setup window", {"app": "TextEdit", "window": "Page Setup", "index": "7", "item": "Letter"}),
    ("select_app_popup_item", "Pick Landscape in popup 4 of Preview's Export window", {"app": "Preview", "window": "Export", "index": "4", "item": "Landscape"}),
    ("wait_for_app_element", "Wait until the OK button in Finder's Connect window is enabled", {"app": "Finder", "window": "Connect", "role": "AXButton", "label": "OK", "state": "enabled"}),
    ("wait_for_app_element", "Wait for the Cancel button in Safari's Downloads window to disappear", {"app": "Safari", "window": "Downloads", "role": "AXButton", "label": "Cancel", "state": "absent"}),
    ("inspect_app_ui", "List the first 40 accessibility elements of the front Finder window", {"app": "Finder", "limit": "40"}),
    ("inspect_app_ui", "Show up to 100 UI elements in the frontmost Safari window", {"app": "Safari", "limit": "100"}),
    ("replace_in_file", "Change the heading # Todo to # Done in /tmp/nums-work/list.md", {"path": "/tmp/nums-work/list.md", "old_text": "# Todo", "new_text": "# Done"}),
    ("replace_in_file", "In /tmp/nums-work/config.ini replace the exact text debug=false with debug=true", {"path": "/tmp/nums-work/config.ini", "old_text": "debug=false", "new_text": "debug=true"}),
    ("none", "Is it a good idea to keep old log files? Explain briefly without doing anything", {}, "Old logs help with debugging, but they use space and can contain sensitive details."),
    ("none", "Explain the tradeoff of clearing a browser cache; don't change anything", {}, "Clearing the cache frees space and fixes stale pages, but sites load slower at first."),
    ("none", "Just tell me what a symbolic link is", {}, "A symbolic link is a small file that points to another path."),
    ("none", "Reply with the word ready and nothing else", {}, "Ready."),
]


def general_v2_rows() -> list[dict]:
    rows = []
    for number, (name, prompt, arguments, *answer) in enumerate(V2_GENERAL):
        others = sorted(tool for tool in TOOLS if tool != name)
        offset = int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16) % len(others)
        names = ([name] if name != "none" else []) + [others[(offset + j) % len(others)] for j in range(3)]
        row = {
            "id": f"general2-{number:02d}", "group": f"general2-{number:02d}",
            "source": "authored-synthetic-general-v2",
            "messages": [{"role": "user", "content": prompt},
                         assistant(name, arguments, answer[0] if answer else "")],
            "tools": [TOOLS[tool] for tool in sorted(names)],
            "expected_tool": name, "expected_arguments": arguments,
        }
        row["case_fingerprint"] = _case_fingerprint(row)
        rows.append(row)
    return rows


def _sort_history_arguments(row: dict) -> dict:
    """Render earlier tool-call arguments with sorted keys, as Ollama does for chat history."""
    result = copy.deepcopy(row)
    for message in result["messages"][:-1]:
        for call in message.get("tool_calls", []):
            arguments = json.loads(call["function"]["arguments"])
            call["function"]["arguments"] = json.dumps(dict(sorted(arguments.items())))
    result["case_fingerprint"] = _case_fingerprint(result)
    return result


def _rehearse(row: dict, copy_number: int) -> dict:
    """Offer a different small tool subset so the label, not the tool list, is learned."""
    expected = row["expected_tool"]
    others = sorted(name for name in TOOLS if name != expected)
    seed = f"{row['id']}-{copy_number}"
    offset = int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16) % len(others)
    names = ([expected] if expected != "none" else []) + [others[(offset + j) % len(others)] for j in range(3)]
    result = {**copy.deepcopy(row), "id": f"{row['id']}-r{copy_number}" if copy_number else row["id"]}
    result["tools"] = [TOOLS[name] for name in sorted(names)]
    result["case_fingerprint"] = _case_fingerprint(result)
    return result


def build_device_data_v2(destination: Path) -> dict[str, int]:
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    seed = Path(__file__).with_name("seed_examples.jsonl")
    build(seed, destination / "general")
    manifest: dict = {"version": 2, "source": "synthetic-v2", "splits": {}}
    for split, count, copies in (("train", 48, 3), ("valid", 6, 1), ("test", 6, 1)):
        rows = [row for n in range(count) for row in scenario_v2(split, n)]
        if split != "test":
            # Ollama re-serializes history arguments with sorted keys; teach both orders.
            rows = [_sort_history_arguments(row) if int(row["group"][-2:]) % 2 else row for row in rows]
        for line in (destination / "general" / f"{split}.jsonl").read_text().splitlines():
            row = json.loads(line)
            for message in row["messages"]:
                message.setdefault("content", "")
            row["source"] = "seed_examples.jsonl"
            if split == "test":
                expected = row["expected_tool"]
                others = sorted(name for name in TOOLS if name != expected)
                offset = int(hashlib.sha256(row["id"].encode()).hexdigest()[:8], 16) % len(others)
                names = ([expected] if expected != "none" else []) + [others[(offset + j) % len(others)] for j in range(3)]
                row["tools"] = [TOOLS[name] for name in sorted(names)]
                row["case_fingerprint"] = _case_fingerprint(row)
                rows.append(row)
            else:
                rows.extend(_rehearse(row, n) for n in range(copies))
        if split == "train":
            rows.extend(_rehearse(row, n) for row in general_v2_rows() for n in range(2))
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
    parser.add_argument("--version", type=int, choices=(1, 2), default=1)
    options = parser.parse_args()
    builder = build_device_data_v2 if options.version == 2 else build_device_data
    print(builder(options.destination))
