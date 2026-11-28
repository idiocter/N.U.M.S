from __future__ import annotations

import fcntl
import os
import queue
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import IO


VOICE_MODEL_URL = (
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin"
)
MIN_VOICE_MODEL_BYTES = 50_000_000


def _without_apostrophes(text: str) -> str:
    """Match how transcripts are normalized so configured phrases can still fire."""
    return text.replace("'", "").replace("’", "")


def _text_after(original: str, position: int) -> str:
    """Return `original` after `position` characters, not counting apostrophes.

    Phrases are matched on apostrophe-free text, but the command passed to the
    agent must keep its apostrophes ("Bob's notes.txt", "what's next").
    """
    seen = 0
    for index, character in enumerate(original):
        if seen == position:
            return original[index:]
        if character not in "'’":
            seen += 1
    return ""


@dataclass(frozen=True)
class WakeEvent:
    kind: str
    text: str = ""


class ListenerLock:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or Path.home() / ".cache" / "nums" / "listener.lock"
        self.handle: IO[str] | None = None

    def __enter__(self) -> "ListenerLock":
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.handle = self.path.open("a+")
        os.fchmod(self.handle.fileno(), 0o600)
        try:
            fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.handle.close()
            self.handle = None
            raise RuntimeError("NUMS is already listening in another process") from exc
        self.handle.seek(0)
        self.handle.truncate()
        self.handle.write(str(os.getpid()))
        self.handle.flush()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if self.handle:
            fcntl.flock(self.handle, fcntl.LOCK_UN)
            self.handle.close()
            self.handle = None


class WakePhraseDetector:
    def __init__(
        self,
        phrase: str = "hey numnum",
        session_timeout_seconds: int = 300,
        sleep_phrases: tuple[str, ...] | None = None,
    ) -> None:
        self.phrase = _without_apostrophes(phrase.casefold().strip())
        self.active_session = False
        self.last_transcript = ""
        self.last_command = ""
        self.last_command_at = 0.0
        self.cooldown_seconds = 0.5
        self.session_timeout_seconds = session_timeout_seconds
        self.last_activity_at = 0.0
        variants = {
            self.phrase,
            "hey num num",
            "hey nom nom",
            "hey numb numb",
            "hey nam nam",
            "hey noom noom",
            "hey noon noon",
            "hey no no",
            "hey newman",
        }
        alternatives = "|".join(
            re.escape(item).replace(r"\ ", r"[\s,.-]+")
            for item in sorted(variants, key=len, reverse=True)
        )
        self.wake_pattern = re.compile(
            rf"^(?:{alternatives})\b[\s,.:;!?-]*(.*)", re.I
        )
        sleep_variants = {_without_apostrophes(item) for item in sleep_phrases or ()} | {
            "aight baby girl lets sleep",
            "eight baby girl lets sleep",
            "8 baby girl lets sleep",
            "ight baby girl lets sleep",
            "alright baby girl lets sleep",
            "all right baby girl lets sleep",
            "okay baby girl lets sleep",
            "aight baby girl go to sleep",
        }
        sleep_alternatives = "|".join(
            re.escape(item).replace(r"\ ", r"[\s,.-]+")
            for item in sorted(sleep_variants, key=len, reverse=True)
        )
        self.sleep_pattern = re.compile(rf"^(?:{sleep_alternatives})[\s,.:;!?-]*$", re.I)

    def feed(self, transcript: str) -> WakeEvent | None:
        now = time.monotonic()
        if self.active_session and now - self.last_activity_at >= self.session_timeout_seconds:
            self.active_session = False
            self.last_command_at = 0.0
            self.last_transcript = ""
        cleaned = " ".join(transcript.strip().split())
        cleaned = re.sub(
            r"^\[[0-9:.]+\s*-->\s*[0-9:.]+\]\s*", "", cleaned
        )
        cleaned = re.sub(r"^>>\s*", "", cleaned)
        if not cleaned or cleaned == self.last_transcript:
            return None
        self.last_transcript = cleaned
        normalized = _without_apostrophes(cleaned)

        if self.active_session and self.sleep_pattern.fullmatch(normalized):
            self.active_session = False
            self.last_command_at = 0.0
            return WakeEvent("sleep")

        match = self.wake_pattern.search(normalized)
        if match:
            self.active_session = True
            self.last_activity_at = now
            command = _text_after(cleaned, match.start(1)).strip()
            if command:
                return self._command_event(command)
            return WakeEvent("wake")

        if self.active_session and not normalized.startswith("["):
            return self._command_event(cleaned)
        return None

    def _command_event(self, command: str) -> WakeEvent | None:
        signature = re.sub(r"[^a-z0-9]+", " ", command.casefold()).strip()
        now = time.monotonic()
        if now - self.last_command_at < self.cooldown_seconds:
            return None
        self.last_command = signature
        self.last_command_at = now
        self.last_activity_at = now
        return WakeEvent("command", command)

    def command_completed(self) -> None:
        # The microphone stream is restarted after each response. A new stream
        # can contain the same spoken command, so clear stream-local duplicates.
        self.last_transcript = ""
        self.last_command_at = 0.0
        self.last_activity_at = time.monotonic()


def voice_dependencies(model_path: str) -> tuple[bool, bool]:
    model = Path(model_path).expanduser()
    runtime_ready = shutil.which("whisper-stream") is not None
    try:
        details = model.stat()
        model_ready = stat.S_ISREG(details.st_mode) and details.st_size >= MIN_VOICE_MODEL_BYTES
    except OSError:
        model_ready = False
    return runtime_ready, model_ready


def download_voice_model(model_path: str) -> Path:
    destination = Path(model_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    subprocess.run(
        [
            "curl",
            "--fail",
            "--location",
            "--connect-timeout", "20",
            "--max-time", "900",
            "--retry", "3",
            "--continue-at",
            "-",
            "--output",
            str(partial),
            VOICE_MODEL_URL,
        ],
        check=True,
    )
    if partial.stat().st_size < MIN_VOICE_MODEL_BYTES:
        raise RuntimeError("Downloaded Whisper model is unexpectedly small")
    partial.replace(destination)
    return destination


class WhisperStream:
    def __init__(self, model_path: str, capture_device: int = -1) -> None:
        self.model_path = str(Path(model_path).expanduser())
        self.capture_device = capture_device
        self.process: subprocess.Popen[str] | None = None

    def transcripts(self, timeout_seconds: float | None = None) -> Generator[str, None, None]:
        if not shutil.which("whisper-stream"):
            raise RuntimeError("whisper-stream is missing; run `brew install whisper-cpp`")
        if not Path(self.model_path).is_file():
            raise RuntimeError("the wake model is missing; run `uv run nums --setup-voice`")

        with tempfile.TemporaryDirectory(prefix="nums-wake-") as directory:
            output_path = Path(directory) / "transcript.txt"
            log_path = Path(directory) / "whisper.log"
            with log_path.open("w+") as log:
                try:
                    self.process = subprocess.Popen(
                        [
                            "whisper-stream",
                            "--model", self.model_path,
                            "--language", "en",
                            "--capture", str(self.capture_device),
                            "--step", "0",
                            "--length", "12000",
                            "--vad-thold", "0.60",
                            "--max-tokens", "32",
                            "--beam-size", "5",
                            "--file", str(output_path),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                except OSError as exc:
                    raise RuntimeError(f"Cannot start whisper-stream: {exc}") from exc
                position = 0
                last_size = 0
                last_inode = None
                deadline = time.monotonic() + timeout_seconds if timeout_seconds else None
                try:
                    while True:
                        if deadline is not None and time.monotonic() >= deadline:
                            return
                        running = self.process.poll() is None
                        if output_path.exists():
                            metadata = output_path.stat()
                            if last_inode is not None and (
                                metadata.st_ino != last_inode or metadata.st_size < last_size
                            ):
                                position = 0
                            last_inode = metadata.st_ino
                            last_size = metadata.st_size
                            with output_path.open(errors="replace") as transcript:
                                transcript.seek(position)
                                while line := transcript.readline():
                                    if running and not line.endswith("\n"):
                                        break
                                    position = transcript.tell()
                                    if line.strip():
                                        yield line.strip()
                        if not running:
                            break
                        time.sleep(0.2)
                finally:
                    self.stop()

                if self.process.returncode == 0:
                    return
                size = log.seek(0, os.SEEK_END)
                log.seek(max(0, size - 3000))
                tail = log.read().strip()
                raise RuntimeError(
                    f"whisper-stream stopped with exit code {self.process.returncode}:\n{tail}"
                )

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


class StreamEnded(Exception):
    """The microphone stream finished and has no more transcripts."""


class TranscriptListener:
    """Keep the microphone stream open on a thread while the caller is busy.

    Answering a request can take many seconds. Reading the stream on a thread
    means speech heard in that time is queued instead of lost.
    """

    def __init__(self, stream: WhisperStream) -> None:
        self.stream = stream
        self._items: queue.Queue[object] = queue.Queue()
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._read, name="nums-listener", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _read(self) -> None:
        try:
            for transcript in self.stream.transcripts():
                self._items.put(transcript)
        except BaseException as exc:  # forwarded so the caller sees the real failure
            if not self._closed.is_set():
                self._items.put(exc)
            return
        self._items.put(StreamEnded())

    def get(self, timeout: float | None = None) -> str | None:
        """Return the next transcript, or None when `timeout` passes first."""
        try:
            item = self._items.get(timeout=timeout)
        except queue.Empty:
            return None
        if isinstance(item, BaseException):
            raise item
        assert isinstance(item, str)
        return item

    def drain(self) -> list[str]:
        """Return every transcript heard since the last read, without blocking."""
        heard: list[str] = []
        while True:
            try:
                item = self._items.get_nowait()
            except queue.Empty:
                return heard
            if isinstance(item, BaseException):
                # Keep the end or failure for the next `get`.
                self._items.put(item)
                return heard
            assert isinstance(item, str)
            heard.append(item)

    def close(self) -> None:
        self._closed.set()
        self.stream.stop()
        self._thread.join(timeout=5)
