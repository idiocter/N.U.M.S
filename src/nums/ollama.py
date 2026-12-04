from __future__ import annotations

import http.client
import json
import re
import urllib.error
import urllib.request
from typing import Any


class OllamaError(RuntimeError):
    pass


CHAT_RESPONSE_MAX_BYTES = 4 * 1024 * 1024
TAGS_RESPONSE_MAX_BYTES = 2 * 1024 * 1024
ERROR_DETAIL_MAX_BYTES = 4096


def _bounded_json(response: Any, max_bytes: int) -> Any:
    data = response.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise OllamaError(f"Ollama response exceeded the {max_bytes}-byte limit")
    return json.loads(data.decode("utf-8"))


class OllamaClient:
    def __init__(
        self, base_url: str, model: str, timeout: int = 180, keep_alive: str | None = None,
        temperature: float | None = None, think: bool | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.keep_alive = keep_alive
        self.temperature = temperature
        self.think = think

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model, "messages": messages, "tools": tools, "stream": False,
        }
        if self.temperature is not None:
            body["options"] = {"temperature": self.temperature}
        if self.think is not None:
            body["think"] = self.think
        if self.keep_alive is not None:
            # Without this Ollama unloads the model after five idle minutes, and
            # the next spoken request pays the full model load time again.
            body["keep_alive"] = (
                int(self.keep_alive) if re.fullmatch(r"-?\d+", self.keep_alive) else self.keep_alive
            )
        payload = json.dumps(body).encode()
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = _bounded_json(response, CHAT_RESPONSE_MAX_BYTES)
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read(ERROR_DETAIL_MAX_BYTES).decode(errors="replace")[:1000]
            except (OSError, http.client.HTTPException):
                detail = "error response body could not be read"
            finally:
                exc.close()
            raise OllamaError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {self.base_url}. Start it with `ollama serve`."
            ) from exc
        except http.client.HTTPException as exc:
            raise OllamaError("Ollama returned a truncated or malformed response") from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise OllamaError("Ollama returned an invalid JSON response") from exc
        if isinstance(result, dict) and result.get("error"):
            raise OllamaError(f"Ollama reported an error: {str(result['error'])[:1000]}")
        if not isinstance(result, dict) or not isinstance(result.get("message"), dict):
            raise OllamaError("Ollama returned a response without an assistant message")
        message = result["message"]
        if message.get("role") != "assistant":
            raise OllamaError("Ollama returned a message with an invalid role")
        if message.get("content") is not None and not isinstance(message["content"], str):
            raise OllamaError("Ollama returned invalid assistant content")
        calls = message.get("tool_calls")
        if calls is not None:
            if not isinstance(calls, list) or any(
                not isinstance(call, dict)
                or not isinstance(call.get("function"), dict)
                or not isinstance(call["function"].get("name"), str)
                or not call["function"]["name"]
                or not isinstance(call["function"].get("arguments"), (dict, str))
                for call in calls
            ):
                raise OllamaError("Ollama returned malformed tool calls")
        return result

    def has_model(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=5) as response:
                payload = _bounded_json(response, TAGS_RESPONSE_MAX_BYTES)
        except (
            urllib.error.URLError, TimeoutError, ConnectionError, OSError,
            http.client.HTTPException, json.JSONDecodeError, UnicodeDecodeError,
            OllamaError,
        ):
            return False
        if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
            return False
        names = {
            model.get("name") for model in payload["models"]
            if isinstance(model, dict) and isinstance(model.get("name"), str)
        }
        return self.model in names or f"{self.model}:latest" in names
