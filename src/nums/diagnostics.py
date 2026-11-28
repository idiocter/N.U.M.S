"""Non-destructive end-to-end diagnostics for NUMS."""

from __future__ import annotations

import json
import platform
import tempfile
from pathlib import Path

from .config import Settings
from .ollama import OllamaClient, OllamaError
from .tools import MacTools, TOOL_SCHEMAS, validate_tool_arguments
from .wake import voice_dependencies
from .wake import WhisperStream


def probe_model_tool_call(settings: Settings) -> tuple[bool, str | None]:
    system_schema = [item for item in TOOL_SCHEMAS if item["function"]["name"] == "system_info"]
    try:
        response = OllamaClient(
            settings.ollama_url, settings.model,
            timeout=settings.ollama_timeout_seconds, keep_alive=settings.keep_alive,
        ).chat(
            [{"role": "user", "content": "Use the system_info tool now."}], system_schema
        )
    except OllamaError as exc:
        return False, str(exc)
    calls = response["message"].get("tool_calls") or []
    if len(calls) != 1 or calls[0].get("function", {}).get("name") != "system_info":
        return False, "model did not choose system_info"
    arguments = calls[0]["function"].get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return False, "model returned invalid system_info arguments"
    argument_error = validate_tool_arguments("system_info", arguments)
    if argument_error:
        return False, argument_error
    return True, None


def probe_mac_ui() -> tuple[bool, str | None]:
    """Check that this process can query System Events without changing app state."""
    if platform.system() != "Darwin":
        return False, "Mac app control requires macOS"
    result = json.loads(MacTools().execute("list_running_apps", {}))
    if result.get("exit_code") == 0:
        return True, None
    return False, result.get("hint") or result.get("output") or result.get("error") or "System Events did not respond"


def self_test(settings: Settings) -> tuple[bool, list[str]]:
    results = []
    ok = True
    tools = MacTools()
    with tempfile.TemporaryDirectory(prefix="nums-self-test-") as directory:
        path = Path(directory) / "probe.txt"
        write = json.loads(tools.write_file({"path": str(path), "content": "NUMS probe"}))
        file_ok = write.get("bytes") == 10 and tools.read_file({"path": str(path)}) == "NUMS probe"
        search = json.loads(tools.search_files({"query": "NUMS", "path": directory}))
        search_ok = search.get("exit_code") == 0 and "NUMS probe" in search.get("output", "")
        ok &= file_ok and search_ok
        results.append(f"File tools: {'ok' if file_ok and search_ok else 'failed'}")

    whisper, model_file = voice_dependencies(settings.whisper_model)
    voice_ok = whisper and model_file
    results.append(f"Voice dependencies: {'ok' if voice_ok else 'incomplete'}")

    model_ok, model_error = probe_model_tool_call(settings)
    results.append(
        "Model tool call: ok" if model_ok else f"Model tool call: failed ({model_error})"
    )
    ok &= model_ok
    return bool(ok), results


def voice_test(settings: Settings, timeout_seconds: float = 15) -> str | None:
    stream = WhisperStream(settings.whisper_model, settings.capture_device)
    transcripts = stream.transcripts(timeout_seconds=timeout_seconds)
    try:
        return next(transcripts, None)
    finally:
        transcripts.close()
        stream.stop()
