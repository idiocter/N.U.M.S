# NUMS

Blank requests are rejected before contacting the model, and whitespace-only
model replies use a spoken fallback. Reset reports when saved history could
not be cleared. Failed trace writes roll back the incomplete record while
holding the file lock so later review can still read the log.

Recent reliability updates normalize empty tool lists and nullable model replies
before saving conversations. History saves retain complete recent turns within
the reload budget; storage failures preserve the response and appear in
`/status` as a history error. Login service installation prepares its log
directory before starting, and model errors returned in JSON retain their
original explanation.

NUMS is a private, local-first macOS assistant powered by Qwen through Ollama. It can inspect files, search the Mac, run commands, open apps and URLs, use the clipboard, read today's calendar, create reminders, speak, show notifications, and automate apps with AppleScript.

The model and chat stay on the Mac through Ollama. Model-requested file writes, Trash operations, AppleScript, shell commands, and app actions execute immediately without confirmation prompts.

## Quick start

Install Ollama once, then run NUMS from the project directory:

```bash
cd ~/Documents/Projects/NUMS
uv run nums --pull       # download Qwen once
uv run nums              # interactive text mode
uv run nums --voice      # wake phrase voice mode
```

`uv run` syncs the Python environment automatically. NUMS starts the local
Ollama server if it is not running and leaves it available after NUMS exits.
Ollama startup errors are written to `~/Library/Logs/NUMS-Ollama.log`.
Text mode checks that the configured model is installed before accepting a
request and points to `uv run nums --pull` when it is missing.

One-shot requests work too:

```bash
uv run nums "summarize the files on my Desktop"
uv run nums --speak "tell me the current system information"
```

NUMS normally keeps conversation history in memory for one run. To resume a
conversation after restarting, opt in to a private local history file:

```bash
NUMS_HISTORY_FILE=~/.local/share/nums/history.json uv run nums
```

This file includes prompts, model replies, and tool results. NUMS writes it
atomically with owner-only permissions and refuses symlink or special-file
history inputs. History is opened with no-follow semantics and the opened file
descriptor is verified to close path-swap races. Loading is bounded relative to the configured context
budget so an unexpectedly large file cannot exhaust memory. Stored user,
assistant, tool, and tool-call fields are validated before they reach the
model. NUMS also validates complete user, assistant, and matching tool-result
sequences while still discarding a final turn interrupted by disconnection.
The same validation runs before an atomic save, leaving the prior history
untouched if a caller supplies an incomplete conversation.
`NUMS_HISTORY_TURNS` controls how many
recent turns reach the model on each request (default: 8).
`NUMS_MAX_CONTEXT_CHARS` also removes oldest complete turns when the saved
conversation grows beyond its character budget (default: 60000).
If one prompt plus the system instructions exceeds that budget, NUMS rejects
the prompt locally before contacting Ollama and points to the setting to change.
When loading an older history file, NUMS skips an unfinished final turn so a
disconnected tool call does not affect the next request.
If the model disconnects after a tool has run, NUMS records the partial work
and reports that the final result could not be confirmed.
NUMS puts no cap on model round trips or tool calls in one request, and it does
not stop repeated identical calls. A request runs until the model gives a final
answer, so press Ctrl+C to stop one that is looping.

In the interactive terminal, `/status` shows the current model and history
location plus the last run's steps, tool calls, and errors. `/reset` clears the
conversation (including the optional history file), and `/help` lists the commands.
If optional trace writing fails, `/status` reports the trace error while the
assistant still returns its response. Unrecognized slash commands such as a
mistyped `/quit` are reported instead of being sent to the model. Press Ctrl+C
while a request is running to stop it and return to the prompt; the partial turn
is discarded so history never keeps an unanswered tool call. `NUMS_MAX_CONTEXT_CHARS`
must leave room for the system prompt (NUMS reports the minimum at startup), and
`NUMS_HISTORY_FILE` and `NUMS_TRACE_FILE` must be different files.

## Wake phrase

NUMS can stay asleep until you say **“hey numnum.”** Voice recognition and the Qwen response both run locally.

Install the microphone runtime once:

```bash
brew install whisper-cpp
```

Start voice mode:

```bash
uv run nums --voice
```

The first voice launch downloads the English Whisper model automatically if it
is missing or the cached file is incomplete. Downloads have a time limit and
keep a partial file so the next attempt can resume. `uv run nums --setup-voice`
can download it ahead of time.
`--wake` remains an alias for `--voice`. Plain `uv run nums` starts text mode.
Voice mode checks that Qwen can load before it opens the microphone; a model
load failure appears immediately in the terminal.

To start the listener automatically at login and restart it after failures:

```bash
uv run nums --print-service       # inspect the LaunchAgent first
uv run nums --install-service
uv run nums --uninstall-service   # stop it and remove the plist
```

The service writes output to `~/Library/Logs/NUMS.log` and uses the Python
environment and NUMS settings from which it was installed. Reinstall the
service after changing those settings or the microphone runtime path.
If starting a replacement service fails, NUMS restores the previous plist.

Say “hey numnum” and wait for the chime. NUMS stays online after the first command, so you can continue talking to it without repeating the wake phrase. You can also say both together, such as “hey numnum, open Safari.”
The wake phrase must begin a spoken turn; mentioning it later in a sentence
does not wake NUMS.

The microphone stays open while NUMS thinks, so a follow-up you say before it
answers is handled right after. It ignores sound while NUMS is speaking, which
is its own voice. The model stays loaded in Ollama between requests
(`NUMS_KEEP_ALIVE`), so only the first request after a long idle is slow.

When you are finished, say **“aight baby girl, let’s sleep.”** NUMS says good night and returns to wake-only mode. The first launch may trigger a macOS Microphone permission prompt for your terminal.
Say a sleep phrase on its own turn so a request that merely mentions one is
handled as a request.

An active voice session returns to sleep after five idle minutes. Change this
with `NUMS_SESSION_TIMEOUT`, and provide custom sleep phrases separated by `|`
through `NUMS_SLEEP_PHRASES`.

NUMS uses silence-based voice activity detection so it transcribes complete phrases instead of chopping them at fixed intervals. Each spoken turn uses a fresh microphone stream: NUMS closes it before answering and starts a clean one when the response finishes, so its own voice cannot become the next command.

If the wrong microphone is selected, list the capture devices shown when the listener starts and set its number:

```bash
NUMS_CAPTURE_DEVICE=0 uv run nums --voice
```

The default model is `qwen2.5:1.5b-instruct`, a compact model close to the requested 2B size. Override it with `NUMS_MODEL`, for example:

```bash
NUMS_MODEL=qwen2.5:3b-instruct uv run nums --pull
NUMS_MODEL=qwen2.5:3b-instruct uv run nums
```

Set `NUMS_OLLAMA_TIMEOUT` to change the maximum seconds for one model response
(default: 180). Socket and transport failures are reported consistently as
Ollama availability errors. Model responses are bounded before JSON parsing so
a broken local endpoint cannot consume unbounded memory. Model catalog checks
use a separate smaller response bound. The login service keeps the timeout
value set when it is installed.

## Mac access

NUMS runs with the permissions of the Terminal app that launches it. macOS may ask for access when NUMS first touches protected locations or automates another app.

Large file, directory, and command results indicate when NUMS has truncated
the output. File reads include the next character offset so NUMS can request
the remaining text. Directory listings include a next item offset when more
entries are available. Ask for a narrower path or search when that is easier.
File searches can use an optional glob, such as `*.py`, to narrow results.

## Coding tasks

NUMS can inspect a project, make small code changes, and review them with Git.
Give it the project path and a specific request, for example:

```bash
uv run nums "In /absolute/path/to/project, fix the failing parser test, run that test, and show the Git diff"
```

For a focused edit, `replace_in_file` replaces one exact text span and refuses
missing or repeated matches, and files over 5,000,000 characters. `read_file`
and `read_lines` accept only regular files, so a named pipe cannot hang a
request. Command output is streamed through a bounded buffer that keeps the
beginning and end, and a timed-out command is stopped together with any
background processes it started. `git_status` shows changed and untracked files;
`git_diff` shows tracked changes against `HEAD`; `git_log` shows bounded recent
history for a repository or one path; `git_show` inspects one validated revision
and its patch; `git_branches` lists local and remote tips with upstreams;
`git_blame` provides bounded line attribution. NUMS can run project checks
through `shell`. Its coding instructions call for
reporting which checks ran and which were skipped.
`create_directory` creates missing parent directories idempotently.
`append_file` adds exact UTF-8 content with an explicit disk flush while
preserving all existing file content.
`copy_path` copies files, directory trees, or symlinks while refusing existing
destinations and recursive copies into the source tree.
`move_path` performs non-overwriting moves and renames, creates destination
parents, and verifies that the source reached the requested destination.
`set_path_permissions` applies and verifies a three-digit octal mode while
refusing symlinks and special permission bits.
`create_symlink` preserves an exact absolute or relative target and refuses to
replace any existing link destination.

`find_files` discovers project files recursively, honors Git ignore rules, and
supports a glob and result pages. `read_lines` returns numbered code lines and
a next line for longer files. Long individual lines are clipped; use
`read_file` with an offset when their full contents matter. Long command
results retain both the start and end, where failure details often appear.
`path_info` reports type, size, permissions, modification time, and symlink
targets without following the final symlink.
`hash_file` computes SHA-256 with bounded memory for file identity and integrity checks.

These tools support coding workflows, but the bundled 1.5B model has not been
validated as a reliable autonomous coding agent. The tool-use training fixtures
are synthetic; no coding-specific model training or live coding benchmark has
been completed. Review important changes and their test results before use.

## App control

Text and voice requests use the same Mac tools. NUMS can list running apps,
wait for, list, raise, and close an exact named window, inspect pages of its accessibility roles and labels, inspect
menus and submenus, click an exact control or menu item, type into an inspected
text field or the focused control, select an exact option from an inspected
popup control, and press keys or shortcuts.
It can activate an exact running app without accidentally launching a different app.
It can open an exact inspected element's accessibility context menu without guessing screen coordinates.
It can replace or clear the complete value of an exact inspected text control
instead of appending at an uncertain cursor position.
It can wait up to 30 seconds for an exact labeled control to appear, disappear,
become enabled, or become disabled, which makes asynchronous workflows more reliable.
Menu workflows can also wait for an exact item to appear, disappear, enable, or disable.
Window waits can confirm either appearance or disappearance.
Inspection shows disabled controls and menu items, plus exposed values for toggles,
radio buttons, popup controls, sliders, disclosure controls, and steppers.
Focused-control inspection reports which element currently receives keyboard input.
For checkboxes, switches, and disclosure triangles, `set_app_toggle` requests
an explicit on or off state and checks the result.
`select_app_radio` selects an exact radio option and leaves an already selected
option unchanged.
Sliders and steppers can be adjusted in bounded accessibility steps, with the
before and after values returned for verification.
For example, ask `uv run nums "Inspect the front window of Safari"` before
asking it to use a named control. Use the inspected element index when labels
repeat or when a control has no label. UI inspection returns 40 elements by
default; use `offset` for the next page or `limit` (up to 120) for a larger page.
Clicks fail when the front window changes or a target is ambiguous.
Targeted typing also stops if the selected field does not receive focus.
Window titles are listed with indexes so repeated titles can be selected
precisely. Listings also show the main and minimized state, screen position,
and window size. Exact window closing verifies that the window disappeared and reports
when a confirmation dialog blocks it. Keyboard actions support Home, End, Page Up, Page Down, Enter, and
Forward Delete alongside the existing keys and modifiers.
Exact windows can also be minimized or restored with post-action state checks.
Windows that expose the macOS full-screen attribute can enter or leave full screen with state verification.
Window movement accepts bounded coordinates, including negative coordinates for secondary displays, and verifies the final position.
Window resizing accepts bounded width and height values and verifies the final dimensions.

Popup selection rejects ambiguous,
missing, or disabled controls and options.
macOS must allow the process running NUMS to control System Events and use
Accessibility. These tools use the app's accessibility information; controls
with neither a useful role nor a stable inspected index may need app-specific AppleScript.
NUMS does not interpret screenshots or click arbitrary screen coordinates.

For broad access, open **System Settings → Privacy & Security** and grant your terminal only the permissions you actually want it to have, such as:

- Full Disk Access for protected files
- Automation for controlling specific apps with AppleScript
- Accessibility for UI automation scripts you choose to run

macOS permissions remain the outer security boundary. NUMS cannot and should not bypass them.

## Unrestricted execution

NUMS applies no application-level action policy or approval step. Its effective access is the access granted to the Terminal process that launches it. macOS privacy permissions remain the operating-system boundary.

There is no setting that limits which tools NUMS may use.

## Configuration

Surrounding spaces in the Ollama URL are trimmed; embedded whitespace is
rejected. History and trace must name different files, including when two
paths are hard links to the same file.

Login service installation resolves relative model, history, and trace paths
against the installation directory and flushes log output immediately. Reinstall
the service after changing those paths.

One-shot requests keep the answer on stdout and send storage warnings to stderr.
Ctrl+C exits a one-shot request with status 130. If a trace warning says the log
ends with an incomplete record, preserve a copy and repair the final line before
appending more traces.

Every setting is an environment variable read at startup; invalid values stop NUMS
with a message naming the variable.

| Variable | Default | Purpose |
| --- | --- | --- |
| `NUMS_MODEL` | `qwen2.5:1.5b-instruct` | Ollama model name |
| `NUMS_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama host and optional port, with no path |
| `NUMS_OLLAMA_TIMEOUT` | `180` | Seconds to wait for one model response |
| `NUMS_KEEP_ALIVE` | `30m` | How long Ollama keeps the model loaded between requests (`-1` keeps it loaded) |
| `NUMS_HISTORY_FILE` | unset | Opt-in file that keeps conversation history |
| `NUMS_HISTORY_TURNS` | `8` | Recent turns sent to the model |
| `NUMS_MAX_CONTEXT_CHARS` | `60000` | Context budget; must fit the system prompt |
| `NUMS_TRACE_FILE` | unset | Opt-in private log of tool decisions; must differ from the history file |
| `NUMS_TRACE_MAX_BYTES` | `10000000` | Size cap for the trace file |
| `NUMS_SPEAK` | `0` | `1` reads responses aloud |
| `NUMS_WAKE_PHRASE` | `hey numnum` | Phrase that starts a voice session |
| `NUMS_SLEEP_PHRASES` | `go to sleep\|good night nums\|aight baby girl lets sleep` | Phrases that end a voice session, separated by `\|` |
| `NUMS_SESSION_TIMEOUT` | `300` | Idle seconds before a voice session ends |
| `NUMS_WHISPER_MODEL` | `~/.cache/nums/ggml-base.en.bin` | Whisper model file for wake listening |
| `NUMS_CAPTURE_DEVICE` | `-1` | Microphone device index; `-1` uses the default |

## Diagnostics

```bash
uv run nums --doctor
uv run nums --self-test
uv run nums --voice-test
uv run pytest
uv run mypy
```

`--self-test` uses a temporary directory and asks the local model for a
`system_info` tool call. It does not execute the model's proposed action or
modify user files.
`--doctor` also checks whether Ollama can actually produce that tool call,
so a model listed by Ollama but unable to load is reported as a failure. It
also makes a read-only System Events query to check Mac app UI access, and
returns a failure if that check cannot run.
`--voice-test` listens for one sentence for up to 15 seconds and prints the
transcript, providing the final manual check for microphone selection and
recognition quality.

GitHub Actions runs the test suite on macOS with Python 3.11, 3.12, and 3.13
and verifies that the package builds. Release notes are tracked in
[`CHANGELOG.md`](CHANGELOG.md).

## Task harness

NUMS now has a separate harness for completing and verifying multi-step tasks:

```bash
uv run nums-harness list
uv run nums-harness validate
uv run nums-harness run --category files
uv run nums-harness run --case follow-up-note
uv run nums-harness run --allow-code
uv run nums-harness device-check
uv run nums-harness validate --device-suite
uv run nums-harness run --device-suite --allow-device
```

Each run creates fresh workspaces and a private `report.json` plus an offline
`index.html` dashboard under `training/runs/tasks-<timestamp>/`. The dashboard
shows outcomes, verification details, tool actions, replies, and full conversations.
Open its path printed by the command in your browser.

The runner uses the NUMS agent with only the tools offered by each task. It
checks actual file contents and Python test outcomes, then can feed failures
back to the agent for repair. Model steps, tool calls, elapsed time, and repair
attempts share one budget per task. Adjust them with `--steps`, `--tools`,
`--seconds`, and `--repairs`; use `--repairs 0` to measure first-attempt results.

The harness prefers an installed `qwen3:1.7b`; `--model` or `NUMS_MODEL`
overrides that choice. It uses temperature 0, thinking disabled, focused task
instructions, and fresh repair contexts. Two live Qwen 3 runs verified all six
starter tasks after these fixes. These are small synthetic task results, not
a guarantee for arbitrary requests.

Device tasks are separate opt-in TextEdit benchmarks. They control only a
harness-created document window, inspect before/after actions, verify UI and
saved-file outcomes, and close only the fixture document afterward. They require
a logged-in macOS desktop plus Accessibility and Automation permissions.
Missing permissions are reported as `blocked` with zero model actions.
The initial tasks cover typing/replacing text, saving, resizing, minimizing,
restoring, and focusing a window. See [device test status](training/DEVICE_BASELINE.md).

Python verification requires `--allow-code` because it executes fixture and
model-edited Python with your user permissions. Workspace restrictions on file
tools are not an OS sandbox for Python. Use trusted suites and review generated
code when that matters. The starter suite covers files, conversation follow-ups,
and Python bug fixes; success applies to those tasks.

See [the task harness guide](training/TASK_HARNESS.md) for custom suites,
model comparisons, limits, report privacy, and the distinction from first-tool
prediction evaluation.

## Tool-use fine tuning

The [training workflow](training/README.md) validates labeled tool calls, creates
train/validation/test splits, and compares model tool choices without executing
the requested actions. The included examples are synthetic pipeline fixtures;
collect representative reviewed examples before choosing a trained model for NUMS.
To collect real tool decisions for review, opt in with
`NUMS_TRACE_FILE=~/.local/share/nums/usage.nums-trace.jsonl`. Trace growth is
capped at 10 MB by default; change the bound with `NUMS_TRACE_MAX_BYTES`.
When the limit is reached, NUMS keeps answering and reports the trace error in
`/status`.

## Architecture

- `OllamaClient` talks only to the local Ollama HTTP API.
- `Agent` runs the tool-use loop and keeps conversation context in memory.
- `MacTools` provides files, shell, apps, speech, notifications, and AppleScript.
- Tool calls execute directly through `MacTools`.
- `WhisperStream` listens locally and activates the agent only after the wake phrase.

## Current limits

- Wake listening requires the `whisper-cpp` Homebrew package and Microphone permission.
- A 1.5B model is fast and private but may need simple, explicit requests for long workflows.
- Conversation history persists only when `NUMS_HISTORY_FILE` is set.
