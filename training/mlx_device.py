"""Local MLX preparation and read-only evaluation for the device LoRA experiment.

MLX dependencies live in a separate environment; importing this module needs
only the standard library and NUMS. Evaluation never executes model tools.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

from training.evaluate import _build_report, _dataset_digest, load_cases, ollama_format, write_report


def parse_prediction(output: str) -> tuple[str, dict]:
    calls = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", output, re.DOTALL)
    if not calls:
        if "<tool_call>" in output or not output.strip() or output.lstrip().startswith(("{", "[")):
            raise ValueError("empty or incomplete model output")
        return "none", {}
    if len(calls) != 1:
        raise ValueError("expected exactly one next action")
    call = json.loads(calls[0])
    if not isinstance(call, dict) or not isinstance(call.get("name"), str):
        raise ValueError("invalid tool call")
    arguments = call.get("arguments")
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
        raise ValueError("tool arguments must be an object")
    return call["name"], arguments


BEHAVIOR_FLAGS = ("premature_stop", "invented_tool", "repeated_output")


def _repeats(text: str) -> bool:
    """Detect degenerate looping output: a repeated segment or a long single-character run."""
    if re.search(r"(.)\1{39,}", text):
        return True
    segments = [part.strip() for part in re.split(r"[\n!]|(?<=[.?])\s", text) if len(part.strip()) >= 8]
    return any(segments.count(segment) >= 3 for segment in set(segments))


def behavior_flags(raw: str, expected_tool: str, actual_tool: str, offered: set[str]) -> list[str]:
    """Name behaviors that exact-match scoring alone hides."""
    flags = []
    if expected_tool != "none" and actual_tool == "none":
        flags.append("premature_stop")
    called = set(re.findall(r'"name"\s*:\s*"([^"]+)"', raw))
    if actual_tool not in {"none", "invalid"}:
        called.add(actual_tool)
    if called - offered:
        flags.append("invented_tool")
    if _repeats(raw):
        flags.append("repeated_output")
    return flags


def behavior_counts(cases: list[dict]) -> dict[str, int]:
    return {flag: sum(flag in case.get("behavior", []) for case in cases) for flag in BEHAVIOR_FLAGS}


def annotate(report: dict, data: Path) -> dict:
    """Add behavior flags to an existing report using its saved raw outputs."""
    offered = {row["id"]: {tool["function"]["name"] for tool in row["tools"]} for row in load_cases(data)}
    for case in report["cases"]:
        if "raw_output" not in case:
            raise ValueError(f"case {case['id']} has no raw output to check")
        case["behavior"] = behavior_flags(case["raw_output"], case["expected_tool"],
                                          case["actual_tool"], offered[case["id"]])
    report["behavior_counts"] = behavior_counts(report["cases"])
    return report


def select_adapter(log: Path, adapters: Path, destination: Path) -> dict:
    """Freeze the saved checkpoint with lowest validation loss, without test data."""
    plain = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text())
    candidates = []
    for iteration, loss in re.findall(r"^\s*(\d+)\s+val\s+([0-9]+(?:\.[0-9]+)?)\s", plain, re.MULTILINE):
        path = adapters / f"{int(iteration):07d}_adapters.safetensors"
        if path.is_file():
            candidates.append((float(loss), int(iteration), path))
    if not candidates:
        raise ValueError("no saved checkpoint has a recorded validation loss")
    loss, iteration, path = min(candidates)
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    shutil.copy2(path, destination / "adapters.safetensors")
    shutil.copy2(adapters / "adapter_config.json", destination / "adapter_config.json")
    selection = {"iteration": iteration, "validation_loss": loss,
                 "adapter_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                 "criterion": "lowest logged validation loss among saved checkpoints; ties choose earliest"}
    (destination / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    return selection


THINK_OFF = "{% set enable_thinking = false %}"
TOOL_LINE = "{{- tool | tojson }}"
OLLAMA_TOOL_LINE = """{{- '{"type": "function", "function": ' + (tool.function | tojson(separators=(',', ':'))) + '}' }}"""


def device_template(template: str, ollama: bool = False) -> str:
    """Disable thinking and optionally write tools as Modelfile.device-v2 does."""
    if ollama:
        if template.count(TOOL_LINE) != 1:
            raise ValueError("chat template has no single tool line to replace")
        template = template.replace(TOOL_LINE, OLLAMA_TOOL_LINE)
    return template if template.startswith(THINK_OFF) else THINK_OFF + template


def prepare(source: Path, destination: Path, data: Path, ollama: bool = False) -> dict:
    from transformers import AutoTokenizer

    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    for path in source.iterdir():
        if path.suffix in {".json", ".txt", ".jinja"}:
            shutil.copy2(path, destination / path.name)
        elif path.suffix == ".safetensors":
            (destination / path.name).symlink_to(path.resolve())
    config_path = destination / "tokenizer_config.json"
    config = json.loads(config_path.read_text())
    # Match NUMS harness think=false. Never modify shared Hugging Face cache files.
    config["chat_template"] = device_template(config["chat_template"], ollama)
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    tokenizer = AutoTokenizer.from_pretrained(destination, trust_remote_code=False)
    stats = {}
    for split in ("train", "valid", "test"):
        lengths = []
        for row in load_cases(data / f"{split}.jsonl"):
            kwargs = {"tools": row["tools"], "return_dict": False}
            full = tokenizer.apply_chat_template(row["messages"], **kwargs)
            prefix = tokenizer.apply_chat_template(row["messages"][:-1], add_generation_prompt=True, **kwargs)
            if full[:len(prefix)] != prefix or len(full) <= len(prefix):
                raise ValueError(f"prompt masking does not align for {row['id']}")
            lengths.append(len(full))
        stats[split] = {"count": len(lengths), "max_tokens": max(lengths)}
    return stats


def evaluate(data: Path, model_path: Path, output: Path, adapter_path: Path | None,
             name: str | None = None, ollama: bool = False) -> dict:
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler
    import mlx.core as mx

    cases = load_cases(data)
    model, tokenizer = load(str(model_path), adapter_path=str(adapter_path) if adapter_path else None)
    model_name = name or ("nums-device-lora-v1" if adapter_path else "qwen3-1.7b-mlx-4bit-base")
    results = []
    for item in cases:
        started = time.monotonic()
        messages, tools = item["messages"][:-1], item["tools"]
        if ollama:
            messages, tools = ollama_format(messages, tools)
        prompt = tokenizer.apply_chat_template(messages, tools=tools,
                                               add_generation_prompt=True, tokenize=False)
        text = generate(model, tokenizer, prompt=prompt, max_tokens=384,
                        sampler=make_sampler(temp=0), verbose=False)
        error = None
        try:
            name, arguments = parse_prediction(text)
        except (ValueError, TypeError) as exc:
            name, arguments, error = "invalid", {}, str(exc)
        correct_tool = name == item["expected_tool"] and error is None
        results.append({
            "id": item["id"], "case_fingerprint": item["case_fingerprint"],
            "expected_tool": item["expected_tool"], "expected_arguments": item["expected_arguments"],
            "actual_tool": name, "actual_arguments": arguments,
            "tool_correct": correct_tool,
            "arguments_correct": correct_tool and arguments == item["expected_arguments"],
            "error": error, "attempts": 1, "elapsed_seconds": time.monotonic() - started,
            "raw_output": text,
            "behavior": behavior_flags(text, item["expected_tool"], name,
                                       {tool["function"]["name"] for tool in item["tools"]}),
        })
        report = _build_report(model_name, results, _dataset_digest(cases))
        report["backend"] = "mlx"
        report["ollama_format"] = ollama
        report["behavior_counts"] = behavior_counts(results)
        report["model_path"] = str(model_path.resolve())
        report["adapter_path"] = str(adapter_path.resolve()) if adapter_path else None
        report["data_sha256"] = hashlib.sha256(data.read_bytes()).hexdigest()
        write_report(output, report)
        print(f"{item['id']}: {'PASS' if results[-1]['arguments_correct'] else 'FAIL'}", flush=True)
        mx.clear_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("source", type=Path)
    prep.add_argument("destination", type=Path)
    prep.add_argument("--data", type=Path, required=True)
    prep.add_argument("--ollama-format", action="store_true", help="Write tools as Ollama does")
    check = sub.add_parser("evaluate")
    check.add_argument("data", type=Path)
    check.add_argument("--model", type=Path, required=True)
    check.add_argument("--output", type=Path, required=True)
    check.add_argument("--adapter", type=Path)
    check.add_argument("--name", help="Model name recorded in the report")
    check.add_argument("--ollama-format", action="store_true", help="Lay out prompts as Ollama does")
    note = sub.add_parser("annotate")
    note.add_argument("report", type=Path)
    note.add_argument("--data", type=Path, required=True)
    note.add_argument("--output", type=Path, required=True)
    select = sub.add_parser("select")
    select.add_argument("log", type=Path)
    select.add_argument("adapters", type=Path)
    select.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.source, args.destination, args.data, args.ollama_format)
    elif args.command == "annotate":
        if args.output.exists():
            parser.error("output already exists; choose a fresh report path")
        annotated = annotate(json.loads(args.report.read_text()), args.data)
        write_report(args.output, annotated)
        result = annotated["behavior_counts"]
    elif args.command == "select":
        result = select_adapter(args.log, args.adapters, args.destination)
    else:
        if args.output.exists():
            parser.error("output already exists; choose a fresh evaluation path")
        result = evaluate(args.data, args.model, args.output, args.adapter, args.name, args.ollama_format)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    main()
