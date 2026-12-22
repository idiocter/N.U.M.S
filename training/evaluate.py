"""Compare first tool calls against held-out labels without executing any tools."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import tempfile
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any


RETRYABLE_HTTP_STATUS = {408, 429, 500, 502, 503, 504}
RESPONSE_MAX_BYTES = 4 * 1024 * 1024


def _is_transient_request_error(exc: BaseException) -> bool:
    return not isinstance(exc, urllib.error.HTTPError) or exc.code in RETRYABLE_HTTP_STATUS


def _case_fingerprint(item: dict[str, Any]) -> str:
    protected = {
        "messages": item["messages"][:-1],
        "tools": item["tools"],
        "expected_tool": item["expected_tool"],
        "expected_arguments": item["expected_arguments"],
    }
    return hashlib.sha256(
        json.dumps(protected, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def _ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ollama expects tool-call arguments as objects; stored history may hold JSON strings."""
    converted = []
    for message in messages:
        calls = message.get("tool_calls")
        if isinstance(calls, list):
            message = {**message, "tool_calls": [
                {**call, "function": {**call["function"], "arguments": json.loads(call["function"]["arguments"])}}
                if isinstance(call, dict) and isinstance(call.get("function"), dict)
                and isinstance(call["function"].get("arguments"), str) else call
                for call in calls
            ]}
        converted.append(message)
    return converted


def ollama_format(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> tuple[list, list]:
    """Reorder tools and tool calls the way Ollama serializes them into a prompt.

    Ollama sorts argument and property names, writes compact JSON, puts `required`
    before `properties`, and drops fields its tool type does not hold.
    """
    converted = []
    for message in _ollama_messages(messages):
        if message.get("tool_calls"):
            message = {**message, "tool_calls": [
                {**call, "function": {**call["function"], "arguments": json.dumps(
                    call["function"]["arguments"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))}}
                for call in message["tool_calls"]
            ]}
        converted.append(message)
    offered = []
    for tool in tools:
        function = tool["function"]
        schema = function["parameters"]
        parameters: dict[str, Any] = {"type": schema["type"]}
        if schema.get("required"):
            parameters["required"] = schema["required"]
        parameters["properties"] = dict(sorted(schema.get("properties", {}).items()))
        offered.append({"type": "function", "function": {
            "name": function["name"], "description": function["description"], "parameters": parameters}})
    return converted, offered


def _dataset_digest(cases: list[dict[str, Any]]) -> str:
    identities = sorted(
        (item["id"], item.get("case_fingerprint") or _case_fingerprint(item))
        for item in cases
    )
    return hashlib.sha256(
        json.dumps(identities, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def load_cases(data: Path) -> list[dict[str, Any]]:
    cases = []
    seen = set()
    for number, line in enumerate(data.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError("case must be a JSON object")
            identifier = item.get("id")
            if not isinstance(identifier, str) or not identifier:
                raise ValueError("id must be a nonempty string")
            if identifier in seen:
                raise ValueError(f"duplicate id: {identifier}")
            if not isinstance(item.get("messages"), list) or len(item["messages"]) < 2:
                raise ValueError("messages must contain the prompt and expected reply")
            if not all(isinstance(message, dict) for message in item["messages"]):
                raise ValueError("every message must be an object")
            roles = [message.get("role") for message in item["messages"]]
            if any(role not in {"system", "user", "assistant", "tool"} for role in roles):
                raise ValueError("every message needs a recognized role")
            if roles[-1] != "assistant":
                raise ValueError("the expected final message must be from the assistant")
            if "user" not in roles[:-1]:
                raise ValueError("messages must include a user prompt before the expected reply")
            for message in item["messages"]:
                if "content" in message and not isinstance(message["content"], str):
                    raise ValueError("message content must be a string when provided")
                if "tool_calls" in message and not isinstance(message["tool_calls"], list):
                    raise ValueError("message tool_calls must be a list when provided")
            if not isinstance(item.get("tools"), list):
                raise ValueError("tools must be a list")
            if not isinstance(item.get("expected_tool"), str) or not item["expected_tool"]:
                raise ValueError("expected_tool must be a nonempty string")
            if not isinstance(item.get("expected_arguments"), dict):
                raise ValueError("expected_arguments must be an object")
            tool_names: set[str] = set()
            for tool in item["tools"]:
                if not isinstance(tool, dict) or tool.get("type") != "function":
                    raise ValueError("every tool must be a function schema")
                function = tool.get("function")
                if not isinstance(function, dict) or not isinstance(
                    function.get("name"), str
                ) or not function["name"]:
                    raise ValueError("every tool schema needs a nonempty function name")
                if not isinstance(function.get("parameters"), dict):
                    raise ValueError("every tool schema needs an object parameters schema")
                if function["name"] in tool_names:
                    raise ValueError(f"duplicate tool schema: {function['name']}")
                tool_names.add(function["name"])
            if item["expected_tool"] != "none" and item["expected_tool"] not in tool_names:
                raise ValueError("expected_tool is not present in the offered tools")
            expected_message = item["messages"][-1]
            expected_calls = expected_message.get("tool_calls") or []
            if item["expected_tool"] == "none":
                if expected_calls:
                    raise ValueError("a no-tool label cannot have an expected tool call")
            else:
                if len(expected_calls) != 1 or not isinstance(expected_calls[0], dict):
                    raise ValueError("the expected assistant reply must contain one tool call")
                expected_function = expected_calls[0].get("function")
                if not isinstance(expected_function, dict):
                    raise ValueError("the expected tool call needs a function")
                labeled_arguments = expected_function.get("arguments")
                if isinstance(labeled_arguments, str):
                    try:
                        labeled_arguments = json.loads(labeled_arguments)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            "expected tool call arguments must contain valid JSON"
                        ) from exc
                if (
                    expected_function.get("name") != item["expected_tool"]
                    or labeled_arguments != item["expected_arguments"]
                ):
                    raise ValueError("expected fields do not match the assistant tool call")
            fingerprint = item.get("case_fingerprint")
            if fingerprint is not None and (
                not isinstance(fingerprint, str)
                or len(fingerprint) != 64
                or any(character not in "0123456789abcdef" for character in fingerprint)
            ):
                raise ValueError("case_fingerprint must be a lowercase SHA-256 digest")
            if fingerprint is not None and fingerprint != _case_fingerprint(item):
                raise ValueError("case_fingerprint does not match the evaluation input")
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"{data}:{number}: {exc}") from exc
        seen.add(identifier)
        cases.append(item)
    return cases


def _build_report(
    model: str, cases: list[dict[str, Any]], dataset_digest: str
) -> dict[str, Any]:
    per_tool: defaultdict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "tool_correct": 0, "arguments_correct": 0}
    )
    for case in cases:
        scores = per_tool[case["expected_tool"]]
        scores["total"] += 1
        scores["tool_correct"] += int(case["tool_correct"])
        scores["arguments_correct"] += int(case["arguments_correct"])
    total = len(cases)
    tool_correct = sum(int(case["tool_correct"]) for case in cases)
    arguments_correct = sum(int(case["arguments_correct"]) for case in cases)
    tool_metrics = {
        name: {
            "tool_accuracy": scores["tool_correct"] / scores["total"],
            "arguments_accuracy": scores["arguments_correct"] / scores["total"],
        }
        for name, scores in sorted(per_tool.items())
    }
    return {
        "report_version": 1,
        "model": model,
        "dataset_digest": dataset_digest,
        "total": total,
        "tool_correct": tool_correct,
        "arguments_correct": arguments_correct,
        "tool_accuracy": tool_correct / total if total else 0,
        "arguments_accuracy": arguments_correct / total if total else 0,
        "response_errors": sum(bool(case.get("error")) for case in cases),
        "request_attempts": sum(case.get("attempts", 0) for case in cases),
        "evaluated_seconds": sum(case.get("elapsed_seconds", 0) for case in cases),
        "retried_cases": sum(case.get("attempts", 0) > 1 for case in cases),
        "per_tool_accuracy": tool_metrics,
        "macro_arguments_accuracy": (
            sum(scores["arguments_accuracy"] for scores in tool_metrics.values()) / len(tool_metrics)
            if tool_metrics else 0
        ),
        "by_expected_tool": dict(sorted(per_tool.items())),
        "cases": cases,
    }


def _resume_cases(
    prior: dict[str, Any] | None, model: str, dataset_digest: str
) -> dict[str, dict[str, Any]]:
    if prior is None:
        return {}
    if not isinstance(prior, dict):
        raise ValueError("resume report must be a JSON object")
    if prior.get("model") != model:
        raise ValueError("resume report model does not match the requested model")
    if prior.get("dataset_digest") not in {None, dataset_digest}:
        raise ValueError("resume report dataset does not match the evaluation set")
    rows = prior.get("cases")
    if not isinstance(rows, list):
        raise ValueError("resume report must contain cases")
    result = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ValueError("resume report contains an invalid case")
        if row["id"] in result:
            raise ValueError(f"resume report contains duplicate id: {row['id']}")
        result[row["id"]] = row
    return result


def evaluate(
    data: Path, model: str, url: str, prior: dict[str, Any] | None = None,
    checkpoint: Path | None = None, retries: int = 0, timeout: float = 180,
    think: bool | None = None,
) -> dict[str, Any]:
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive finite number")
    if not 0 <= retries <= 3:
        raise ValueError("retries must be between 0 and 3")
    cases: list[dict[str, Any]] = []
    inputs = load_cases(data)
    dataset_digest = _dataset_digest(inputs)
    resumed = _resume_cases(prior, model, dataset_digest)
    orphaned = set(resumed) - {item["id"] for item in inputs}
    if orphaned:
        identifiers = ", ".join(sorted(orphaned))
        raise ValueError(f"resume report contains cases absent from the evaluation set: {identifiers}")
    for item in inputs:
        previous = resumed.get(item["id"])
        if previous is not None and not previous.get("error"):
            if previous.get("case_fingerprint") != item.get("case_fingerprint"):
                raise ValueError(f"resume fingerprint changed for {item['id']}")
            if (
                previous.get("expected_tool") != item["expected_tool"]
                or previous.get("expected_arguments") != item["expected_arguments"]
                or not isinstance(previous.get("tool_correct"), bool)
                or not isinstance(previous.get("arguments_correct"), bool)
            ):
                raise ValueError(f"resume label or scores changed for {item['id']}")
            if previous["arguments_correct"] and not previous["tool_correct"]:
                raise ValueError(f"resume scores are inconsistent for {item['id']}")
    for item in inputs:
        previous = resumed.get(item["id"])
        if previous is not None and not previous.get("error"):
            cases.append(previous)
            print(f"{item['id']}: resumed")
            if checkpoint:
                write_report(checkpoint, _build_report(model, cases, dataset_digest))
            continue
        body: dict[str, Any] = {
            "model": model,
            "messages": _ollama_messages(item["messages"][:-1]),
            "tools": item["tools"],
            "stream": False,
            "options": {"temperature": 0},
        }
        if think is not None:
            body["think"] = think
        payload = json.dumps(body).encode()
        request = urllib.request.Request(
            f"{url.rstrip('/')}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        started = time.perf_counter()
        for attempt in range(retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    body = response.read(RESPONSE_MAX_BYTES + 1)
                    if len(body) > RESPONSE_MAX_BYTES:
                        raise ValueError(f"response exceeded the {RESPONSE_MAX_BYTES}-byte limit")
                    result = json.loads(body.decode("utf-8"))
                    if not isinstance(result, dict) or not isinstance(result.get("message"), dict):
                        raise ValueError("missing assistant message")
                    message = result["message"]
                    if message.get("role", "assistant") != "assistant":
                        raise ValueError("invalid assistant role")
                    if message.get("content") is not None and not isinstance(message["content"], str):
                        raise ValueError("invalid assistant content")
                    calls = message.get("tool_calls")
                    if calls is None:
                        calls = []
                    if not isinstance(calls, list) or any(
                        not isinstance(call, dict) or not isinstance(call.get("function"), dict)
                        for call in calls
                    ):
                        raise ValueError("malformed tool calls")
                    if not calls and not (message.get("content") or "").strip():
                        raise ValueError("empty assistant reply")
                    for call in calls:
                        candidate = call["function"]
                        if not isinstance(candidate.get("name"), str) or not candidate["name"].strip():
                            raise ValueError("tool call needs a nonempty function name")
                        arguments = candidate.get("arguments")
                        if isinstance(arguments, str):
                            arguments = json.loads(arguments)
                        if not isinstance(arguments, dict):
                            raise ValueError("tool arguments are not a JSON object")
                    function = calls[0]["function"] if calls else {}
                    actual = function.get("arguments", {})
                    if isinstance(actual, str):
                        actual = json.loads(actual)
                    if not isinstance(actual, dict):
                        raise ValueError("tool arguments are not a JSON object")
                    error = None
                break
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                calls = []
                function = {}
                actual = None
                error = f"Invalid model response: {exc}"
                break
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                if isinstance(exc, urllib.error.HTTPError):
                    exc.close()
                calls = []
                function = {}
                actual = None
                error = f"Evaluation request failed: {type(exc).__name__}: {exc}"
                if attempt < retries and _is_transient_request_error(exc):
                    print(f"{item['id']}: transient request failure; retry {attempt + 1}/{retries}")
                    continue
                break
        if error:
            name_ok = args_ok = False
        elif item["expected_tool"] == "none":
            name_ok = len(calls) == 0
            args_ok = name_ok
        else:
            name_ok = len(calls) == 1 and function.get("name") == item["expected_tool"]
            args_ok = name_ok and actual == item["expected_arguments"]
        cases.append(
            {
                "id": item["id"],
                "case_fingerprint": item.get("case_fingerprint"),
                "expected_tool": item["expected_tool"],
                "actual_tool": function.get("name") if calls else (None if error else "none"),
                "expected_arguments": item["expected_arguments"],
                "actual_arguments": actual,
                "tool_correct": name_ok,
                "arguments_correct": args_ok,
                "attempts": attempt + 1,
                "elapsed_seconds": time.perf_counter() - started,
                "error": error,
            }
        )
        print(
            f"{item['id']}: tool={'ok' if name_ok else 'wrong'} "
            f"args={'ok' if args_ok else 'wrong'}" + (f" ({error})" if error else "")
        )
        if checkpoint:
            write_report(checkpoint, _build_report(model, cases, dataset_digest))
    return _build_report(model, cases, dataset_digest)


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(report, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--validate-only", action="store_true", help="Check data without contacting Ollama")
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout", type=float, default=180, help="Seconds per model request")
    parser.add_argument("--min-accuracy", type=float, help="Fail below this full argument accuracy (0 to 1)")
    parser.add_argument("--no-think", action="store_true",
                        help="Send think=false, as the task harness does for Qwen3 models")
    parser.add_argument("--json-out", type=Path, help="Write a detailed JSON report")
    parser.add_argument(
        "--resume", action="store_true",
        help="Reuse completed cases in --json-out and checkpoint after every case",
    )
    parser.add_argument(
        "--retries", type=int, choices=range(4), default=0,
        help="Retry each transient Ollama request up to 3 times",
    )
    args = parser.parse_args()
    if args.min_accuracy is not None and (
        not math.isfinite(args.min_accuracy) or not 0 <= args.min_accuracy <= 1
    ):
        parser.error("--min-accuracy must be between 0 and 1")
    if args.validate_only:
        try:
            inputs = load_cases(args.data)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if not inputs:
            parser.error("empty evaluation set")
        print(json.dumps({"total": len(inputs), "dataset_digest": _dataset_digest(inputs)}, indent=2))
        return
    if not args.model:
        parser.error("--model is required unless --validate-only is used")
    if args.resume and args.json_out is None:
        parser.error("--resume requires --json-out")
    if args.json_out is not None and args.json_out.resolve() == args.data.resolve():
        parser.error("--json-out must not be the evaluation dataset")
    prior = None
    try:
        if args.resume and args.json_out.exists():
            prior = json.loads(args.json_out.read_text(encoding="utf-8"))
        report = evaluate(
            args.data, args.model, args.url, prior=prior,
            checkpoint=args.json_out if args.resume else None, retries=args.retries,
            timeout=args.timeout, think=False if args.no_think else None,
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    if not report["total"]:
        raise SystemExit("empty evaluation set")
    if args.json_out:
        write_report(args.json_out, report)
    print(
        f"Tool choice: {report['tool_correct']}/{report['total']}; "
        f"tool and arguments: {report['arguments_correct']}/{report['total']}"
    )
    if args.min_accuracy is not None and report["arguments_accuracy"] < args.min_accuracy:
        raise SystemExit(f"Full argument accuracy is below {args.min_accuracy:.1%}")


if __name__ == "__main__":
    main()
