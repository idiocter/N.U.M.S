from __future__ import annotations

import argparse
import http.client
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import deque
from pathlib import Path
from urllib.parse import urlparse

from .agent import SYSTEM_PROMPT, Agent
from .config import Settings
from .diagnostics import probe_mac_ui, probe_model_tool_call, self_test, voice_test
from .ollama import OllamaClient, OllamaError
from .service import install_service, service_plist, uninstall_service
from .wake import (
    ListenerLock,
    StreamEnded,
    TranscriptListener,
    WakePhraseDetector,
    WhisperStream,
    download_voice_model,
    voice_dependencies,
)


CONTEXT_HEADROOM_CHARS = 1000


LOGO = r"""
 _   _ _   _ __  __ ____
| \ | | | | |  \/  / ___|
|  \| | | | | |\/| \___ \
| |\  | |_| | |  | |___) |
|_| \_|\___/|_|  |_|____/
"""


def _say(text: str) -> None:
    """Speak text aloud; a missing or stuck `say` must never abort the session."""
    try:
        # "--" keeps replies that begin with "-" from being parsed as options.
        subprocess.run(["say", "--", text], check=False, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _play_sound(path: str) -> None:
    """Play a short cue; audio problems must never end the wake listener."""
    try:
        subprocess.run(["afplay", path], check=False, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        pass


def doctor(settings: Settings) -> int:
    print(f"Python: {sys.version.split()[0]}")
    print(f"Ollama: {shutil.which('ollama') or 'not found'}")
    print(f"Model: {settings.model}")
    client = OllamaClient(
        settings.ollama_url, settings.model, timeout=settings.ollama_timeout_seconds
    )
    model_installed = client.has_model()
    print(f"Model listed by Ollama: {'yes' if model_installed else 'no'}")
    if not model_installed:
        print("Start Ollama with `ollama serve`, then pull the model with `nums --pull` if needed.")
    model_ready = False
    if model_installed:
        model_ready, model_error = probe_model_tool_call(settings)
        print(f"Model tool call: {'ok' if model_ready else f'failed ({model_error})'}")
    whisper_ready, wake_model_ready = voice_dependencies(settings.whisper_model)
    print(f"Whisper stream: {'yes' if whisper_ready else 'no'}")
    print(f"Wake model: {'yes' if wake_model_ready else 'no'} ({settings.whisper_model})")
    ui_ready, ui_error = probe_mac_ui()
    print(f"Mac app UI: {'ok' if ui_ready else f'failed ({ui_error})'}")
    return 0 if model_ready and ui_ready else 1


def prepare_voice(settings: Settings) -> None:
    whisper_ready, model_ready = voice_dependencies(settings.whisper_model)
    if not whisper_ready:
        raise SystemExit("whisper-stream is missing; install it with `brew install whisper-cpp`.")
    if not model_ready:
        print(f"Downloading the Whisper voice model to {settings.whisper_model}...")
        try:
            download_voice_model(settings.whisper_model)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            raise SystemExit(f"Could not set up the Whisper voice model: {exc}") from exc
        print("Whisper voice model ready.")


def _ollama_reachable(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/api/version", timeout=1):
            return True
    except (OSError, http.client.HTTPException):
        # URLError, TimeoutError, ConnectionError, and socket errors such as
        # gaierror are all OSError subclasses; a reachability probe must never
        # raise and abort startup.
        return False


def ensure_ollama_running(settings: Settings) -> None:
    if _ollama_reachable(settings.ollama_url):
        return
    parsed = urlparse(settings.ollama_url)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"} or parsed.port not in {None, 11434}:
        raise SystemExit(f"Cannot reach Ollama at {settings.ollama_url}.")
    executable = shutil.which("ollama")
    if executable is None:
        raise SystemExit("Ollama is missing; install the Ollama app or command line tool.")
    log_path = Path.home() / "Library" / "Logs" / "NUMS-Ollama.log"
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a") as log:
            process = subprocess.Popen(
                [executable, "serve"], stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
    except OSError as exc:
        raise SystemExit(f"Could not start Ollama: {exc}") from exc
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if _ollama_reachable(settings.ollama_url):
            print("Started local Ollama.")
            return
        if process.poll() is not None:
            break
        time.sleep(0.2)
    raise SystemExit(f"Ollama did not start. Check {log_path}.")


def verify_voice_model(settings: Settings) -> None:
    try:
        # This also loads the model now, so the first spoken request is not slow.
        OllamaClient(
            settings.ollama_url, settings.model,
            timeout=settings.ollama_timeout_seconds, keep_alive=settings.keep_alive,
        ).chat([{"role": "user", "content": "Reply with ready."}], [])
    except OllamaError as exc:
        raise SystemExit(f"The local model is not ready for voice mode: {exc}") from exc


def verify_text_model(settings: Settings) -> None:
    client = OllamaClient(settings.ollama_url, settings.model, timeout=settings.ollama_timeout_seconds)
    if not client.has_model():
        raise SystemExit(f"The local model {settings.model} is missing. Run `uv run nums --pull`.")


def wake_mode(agent: Agent, settings: Settings) -> None:
    try:
        with ListenerLock():
            detector = WakePhraseDetector(
                settings.wake_phrase,
                settings.session_timeout_seconds,
                settings.sleep_phrases,
            )
            print(LOGO)
            print(f'Listening locally for "{settings.wake_phrase}". Press Ctrl+C to stop.\n')
            while True:
                listener = TranscriptListener(
                    WhisperStream(settings.whisper_model, settings.capture_device)
                )
                listener.start()
                try:
                    _listen(listener, detector, agent)
                except StreamEnded:
                    pass
                finally:
                    listener.close()
                time.sleep(1)
    except KeyboardInterrupt:
        print("\nNUMS wake listener stopped.")
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


def _listen(listener: TranscriptListener, detector: WakePhraseDetector, agent: Agent) -> None:
    """Handle speech until the stream ends. The microphone stays open throughout."""
    # Speech heard while NUMS was still thinking; it is handled before new speech.
    pending: deque[str] = deque()
    while True:
        transcript = pending.popleft() if pending else listener.get()
        if transcript is None:
            continue
        event = detector.feed(transcript)
        if event is None:
            continue
        if event.kind == "wake":
            print("NUMS > Online. Keep talking until you send me to sleep.")
            _play_sound("/System/Library/Sounds/Glass.aiff")
            continue
        if event.kind == "sleep":
            print("NUMS > Going to sleep.\n")
            _say("Good night.")
            listener.drain()  # the goodbye was picked up by the microphone
            continue
        print(f"You > {event.text}")
        try:
            response = agent.run(event.text)
        except (OllamaError, OSError, ValueError) as exc:
            # A storage failure must not end the always-on listener.
            print(f"NUMS error > {exc}\n")
            pending.extend(listener.drain())
            _say("I could not reach the local model." if isinstance(exc, OllamaError)
                 else "I hit an internal error.")
            listener.drain()
            detector.command_completed()
            continue
        # Keep what was said while the model worked, but drop what the
        # microphone hears while NUMS speaks, which is NUMS itself.
        pending.extend(listener.drain())
        print(f"NUMS > {response}\n")
        _say(response)
        listener.drain()
        detector.command_completed()

def main() -> None:
    parser = argparse.ArgumentParser(description="NUMS local macOS assistant")
    parser.add_argument("prompt", nargs="*", help="Run one request and exit")
    parser.add_argument("--doctor", action="store_true", help="Check model, voice dependencies, and Mac app UI access")
    parser.add_argument("--self-test", action="store_true", help="Run non-destructive tool and model checks")
    parser.add_argument("--voice-test", action="store_true", help="Listen for and print one test transcript")
    parser.add_argument("--pull", action="store_true", help="Download the configured local model")
    parser.add_argument("--speak", action="store_true", help="Read responses aloud")
    parser.add_argument(
        "--voice", "--wake", dest="voice", action="store_true",
        help='Listen for "hey numnum" locally (--wake is an alias)',
    )
    parser.add_argument("--print-service", action="store_true", help="Print the macOS LaunchAgent plist")
    parser.add_argument("--install-service", action="store_true", help="Install and start the wake listener LaunchAgent")
    parser.add_argument("--uninstall-service", action="store_true", help="Stop and remove the wake listener LaunchAgent")
    parser.add_argument(
        "--setup-voice", action="store_true", help="Download the local Whisper wake model"
    )
    args = parser.parse_args()
    try:
        settings = Settings.from_env()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.pull:
        ensure_ollama_running(settings)
        executable = shutil.which("ollama")
        if executable is None:
            raise SystemExit("The ollama command is missing; install it to pull models.")
        raise SystemExit(subprocess.call([executable, "pull", settings.model]))
    if args.setup_voice:
        print(f"Downloading local wake model to {settings.whisper_model}")
        try:
            download_voice_model(settings.whisper_model)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            raise SystemExit(f"Could not set up the Whisper voice model: {exc}") from exc
        print("Wake model ready.")
        return
    if args.doctor:
        raise SystemExit(doctor(settings))
    if args.self_test:
        passed, results = self_test(settings)
        print("\n".join(results))
        raise SystemExit(0 if passed else 1)
    if args.voice_test:
        print("Listening for up to 15 seconds. Say a short sentence.")
        try:
            transcript = voice_test(settings)
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        if transcript is None:
            raise SystemExit("No speech was transcribed.")
        print(f"Transcript: {transcript}")
        return
    if args.print_service:
        print(service_plist(settings).decode(), end="")
        return
    if args.install_service:
        try:
            path = install_service(settings)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise SystemExit(f"Could not install the NUMS service: {exc}") from exc
        print(f"Installed and started {path}")
        return
    if args.uninstall_service:
        try:
            path = uninstall_service()
        except OSError as exc:
            raise SystemExit(f"Could not remove the NUMS service: {exc}") from exc
        print(f"Stopped and removed {path}")
        return

    minimum_context = len(SYSTEM_PROMPT) + CONTEXT_HEADROOM_CHARS
    if settings.max_context_chars < minimum_context:
        raise SystemExit(
            f"NUMS_MAX_CONTEXT_CHARS must be at least {minimum_context} "
            "to fit the system prompt and a request."
        )
    one_shot = " ".join(args.prompt).strip()
    if args.prompt and not one_shot:
        raise SystemExit("The request is empty. Provide text to run, or omit it for interactive mode.")
    if args.voice:
        prepare_voice(settings)
    ensure_ollama_running(settings)
    if args.voice:
        verify_voice_model(settings)
    else:
        verify_text_model(settings)
    try:
        agent = Agent(settings)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.voice:
        wake_mode(agent, settings)
        return
    speak = settings.speak or args.speak
    if args.prompt:
        try:
            response = agent.run(one_shot)
        except KeyboardInterrupt:
            raise SystemExit(130) from None
        except OllamaError as exc:
            raise SystemExit(str(exc)) from exc
        print(response)
        for label, attribute in (("History", "history_error"), ("Trace", "trace_error")):
            storage_error = getattr(agent, attribute, None)
            if storage_error:
                print(f"{label} warning: {storage_error}", file=sys.stderr)
        if speak:
            _say(response)
        return

    print(LOGO)
    print(f"Local model: {settings.model} | Type /help for commands\n")
    while True:
        try:
            prompt = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt:
            continue
        if prompt in {"/quit", "/exit"}:
            break
        if prompt == "/help":
            print("/help — commands  /status — model, history, and last run  /reset — clear conversation  /quit — exit\n")
            continue
        if prompt == "/status":
            storage = settings.history_file or "memory only"
            run = agent.last_run
            print(
                f"Model: {settings.model} | History: {storage} | "
                f"Messages: {len(agent.messages) - 1}\n"
                f"Last run: {run['status']} | Steps: {run['steps']} | "
                f"Tools: {run['tool_calls']} | Tool errors: {run['tool_errors']}\n"
            )
            if agent.trace_error:
                print(f"Trace error: {agent.trace_error}\n")
            if getattr(agent, "history_error", None):
                print(f"History error: {agent.history_error}\n")
            continue
        if prompt == "/reset":
            agent.reset()
            if getattr(agent, "history_error", None):
                print(
                    "Conversation cleared in memory, but saved history could not be cleared: "
                    f"{agent.history_error}\n"
                )
            else:
                print("Conversation cleared.\n")
            continue
        if re.fullmatch(r"/[A-Za-z][A-Za-z-]*", prompt):
            print(f"Unknown command {prompt}. Type /help for commands.\n")
            continue
        try:
            response = agent.run(prompt)
        except KeyboardInterrupt:
            print("\nRequest interrupted.\n")
            continue
        except (OllamaError, OSError, ValueError) as exc:
            # OSError and ValueError cover history or trace storage failures.
            print(f"NUMS error > {exc}\n")
            continue
        print(f"NUMS > {response}\n")
        if speak:
            _say(response)


if __name__ == "__main__":
    main()
