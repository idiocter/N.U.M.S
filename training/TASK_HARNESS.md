# NUMS task harness

The task harness executes real tool calls through NUMS's existing agent loop,
checks outcomes, and gives failed verification back to the agent for bounded
repair. It complements the first-tool prediction evaluator in `evaluate.py`.
No weights are trained by this runner.

See [the first live task baseline](TASK_BASELINE.md) for measured results and
failure examples from both installed models.

## Start a run

From the repository root, with Ollama running and your model installed:

```bash
uv run nums-harness list
uv run nums-harness validate
uv run nums-harness run --category files
uv run nums-harness run --case follow-up-note
uv run nums-harness run --allow-code --model qwen3:1.7b
```

The CLI prefers an already installed `qwen3:1.7b` for task execution.
An explicit `--model` or `NUMS_MODEL` takes priority. If Qwen 3 is not
installed, the harness uses the configured NUMS model and does not download
weights. Normal text and voice mode defaults are unchanged. The Python
`run_suite` API always uses the settings passed by its caller.

Harness model requests use temperature 0 and disable thinking. Task prompts
are concise and scoped to the offered tools and workspace. These settings and
the prompt digest are recorded in the report.
Listing and validation require no Ollama connection. Repeat `--case` to select
several cases, or use `--category`. Unknown IDs and empty selections fail.

Run artifacts are saved under `training/runs/tasks-<UTC timestamp>/` by default.
`--out /absolute/path/new-run` selects a new directory. Existing directories
are refused, preserving previous evidence.

## What runs

The bundled suite contains six synthetic tasks:

| Task | Checks |
| --- | --- |
| Create a note | Exact destination, contents, and successful read-back |
| Edit configuration | Exact replacement while preserving other text |
| Copy and move files | Both destinations, source removal, unrelated file preservation |
| Conversation follow-up | A second turn acts on the file created in the first |
| Fix addition | Real unittest assertions and preserved multiplication |
| Fix empty-list average | Empty-list behavior and normal arithmetic |

Each task gets fresh fixtures, a new agent conversation, and a restricted tool
list. Follow-up prompts inside that task share the conversation. The runner
never uses your configured conversation history or trace file.

File tools resolve relative paths inside the task workspace and reject paths
outside it and symlink components. App controls are available through separate
opt-in device fixtures described below. Arbitrary shell, clipboard,
notifications, and personal documents are not exposed by the device suite.

Python execution is opt-in through `--allow-code`. This includes both a
model-requested `run_python_tests` call and final Python verification.
Code runs on the host with your account permissions. File-tool restrictions
do not confine Python's filesystem, network, or process access. Use trusted
fixtures; this is not a security sandbox for adversarial code.

The Python verifier restores the original test fixture before every run,
uses isolated Python mode, disables bytecode writes, and requires at least
one discovered unittest. Modifying a test fixture cannot replace the original
test assertions in the verifier. This does not prevent arbitrary Python code
from manipulating its own process; it is not a tamper-proof grading service.
Place tests at the workspace root, or use properly importable Python packages.

## Budgets and repairs

Defaults per task are 12 model calls, 30 proposed tool actions, 120 seconds,
and 2 verification-driven repair attempts. The budgets cover all initial
prompts and repairs together:

```bash
uv run nums-harness run --category files --steps 8 --tools 16 --seconds 60 --repairs 1
uv run nums-harness run --allow-code --repairs 0
```

A failed check becomes a corrective user turn containing verification data.
Each repair starts a fresh conversation containing the original requests and
current verification failures, so stale completion claims do not crowd out
the corrective action. Previous attempt conversations remain in the report;
model and tool budgets are shared across attempts. Failed exact replacements
in short files include the observed source and guidance to write the complete
corrected source when that tool is available.
The agent must actually change the files or satisfy the check before passing.
Claiming success is insufficient. Tools that return errors do not satisfy a
`tool_used` check.

Deadlines are checked between model and tool calls. Ollama requests use the
remaining time as their timeout; Python subprocesses have a maximum 30-second
timeout bounded by the remaining task budget, rounded up to a whole second.
These are operational limits, not OS-enforced CPU or memory quotas.

Task errors do not prevent later tasks from running. A budget failure remains
a failed task even if some file checks happen to pass. Ctrl+C checkpoints the
interrupted task's partial action history and exits with status 130.

## Read the dashboard

Open `index.html` inside the printed output directory. It works offline and
provides category totals, pass/fail filters, verifier details, tool arguments
and results, assistant replies, and the full conversation. The raw JSON link
opens the corresponding `report.json`.

Reports checkpoint after each task. A running or interrupted report always
shows completed tasks separately from the suite total. A task passes only
when its agent run succeeds and every verifier passes.

The output directory is owner-only; JSON and HTML reports are written
atomically with owner-only permissions. They contain fixture content,
arguments, tool results, and paths. Run artifacts are ignored by Git.
Keep reports private when using personal task data.

Exit status is 0 when all selected tasks pass, 1 when any task fails, 2 for
CLI/setup validation errors, and 130 for interruption.

## Write a suite

Use `--suite /path/to/suite.json` with `list`, `validate`, or `run`:

```json
{
  "version": 1,
  "name": "My file tasks",
  "cases": [{
    "id": "update-note",
    "category": "files",
    "prompts": ["Change draft to final in note.txt, preserving the newline."],
    "files": {"note.txt": "draft\n"},
    "tools": ["read_file", "replace_in_file"],
    "checks": [{"kind": "file_equals", "path": "note.txt", "text": "final\n"}]
  }]
}
```

The entire suite is validated before any workspace is created. Case IDs must
be unique short names; fixture and check paths must be relative and cannot
escape through `..`. Fixture file/directory collisions and duplicate
normalized fixture paths are rejected.

Supported file tools: `read_file`, `read_lines`, `write_file`,
`replace_in_file`, `append_file`, `create_directory`, `list_directory`,
`find_files`, `search_files`, `path_info`, `hash_file`, `copy_path`,
and `move_path`. The extra `run_python_tests` tool accepts no arguments
to run all original fixtures, `{"path":"test_example.py"}`, or
`{"test_files":["test_example.py"]}` to select original test fixtures.
Unknown paths, conflicting selectors, and workspace escapes are rejected.
Final verification always runs every declared check, regardless of which
tests the model selects during execution.

| Check kind | Required fields | Meaning |
| --- | --- | --- |
| `file_equals` | `path`, `text` | Exact UTF-8 contents, including whitespace |
| `file_contains` | `path`, `text` | Literal case-sensitive substring |
| `absent` | `path` | Workspace path does not exist |
| `reply_contains` | `text` | Case-insensitive substring across replies |
| `tool_used` | `tool` | Offered tool returned without an error |
| `python_tests` | `path` | Original fixture's unittest discovery succeeds with at least one test |
| `app_text_equals` | `text` | Actual fixture document text matches exactly |
| `document_saved` | — | Fixture document has no unsaved changes |
| `window_size` | `width`, `height` | Observed window dimensions match within 8 pixels |
| `window_minimized` | boolean `state` | Observed minimization state matches |
| `device_action` | `tool`, `arguments` | Scoped action succeeded with a post-action snapshot |

## Device control

The device suite is separate from the default six file/coding tasks:

```bash
uv run nums-harness validate --device-suite
uv run nums-harness device-check
uv run nums-harness run --device-suite --allow-device --model qwen3:1.7b
```

The first two tasks use dedicated TextEdit plain-text fixture documents.
One replaces document text, saves it, and verifies both application text and
on-disk contents. The other resizes a window, minimizes it, restores it, and
checks geometry, state, action history, and preserved text.

Only a `TextEdit` fixture app and a root-level `NUMS-Harness-*.txt` fixture
are currently supported. For a custom suite add
`"device": {"app": "TextEdit", "document": "NUMS-Harness-Custom.txt"}` to
a case and include that document in `files`. Device cases offer UI tools only;
direct file writes and shell commands cannot satisfy UI tasks.

Supported controls include app/window focus, UI and focused-element inspection,
document text-area clicking, typing and replacement, window movement/resizing,
minimize/restore, and limited menu/keyboard actions. The only permitted shortcuts
are Command-S and Command-A; the only menu actions are File > Save and
Edit > Select All. The fixture must be the front window for text and menu actions.
Clicking or typing requires a role/index or label previously returned by
`inspect_app_ui`; action changes invalidate that inspection.

The runner opens its own fixture document and refuses a pre-existing document
with the same title. Every UI action checks the exact app/window identity and
captures document/window state before and after. It records a final verification
and closes only the fixture document by its exact file path, even after an
interruption. A cleanup failure invalidates the task's pass and is recorded for
inspection. Unsaved fixture changes are discarded on cleanup; saved files remain
in the run directory. Existing personal documents are not closed or edited.

The suite requires a logged-in macOS desktop. Enable the app launching NUMS
(for example your terminal or Codex) under System Settings > Privacy & Security >
Accessibility, and approve Automation access to System Events and TextEdit.
The harness does not change permissions itself.

Fixtures open through macOS Launch Services, followed by a bounded check for the
exact canonical document path. `device.setup_steps` retains native results and
timings for startup stages. If setup stalls, check TextEdit for an open-file or
error dialog; a successful Accessibility probe does not guarantee file opening
or TextEdit Automation succeeds. Partial opens still attempt fixture-only
cleanup, and the reported case time includes startup and cleanup.

`device-check` performs a bounded native readiness probe without contacting
Ollama. It performs an actual Accessibility window read, returning only a count
rather than private window titles. It does not rely on the legacy global
`UI elements enabled` property. Successful reads include
`reason: accessibility_read_succeeded`; failures distinguish
`accessibility_denied`, `automation_denied`, `probe_timeout`,
`no_desktop`, and unexpected `probe_failed` results while preserving the native
error in `probe`. An unfamiliar error is not automatically labeled a permission
denial. It exits 2 when the readiness check fails.
A device run blocked by permission/setup issues still saves private reports:
cases are labeled `blocked`, have zero model calls, and count as unsuccessful.
These are not evidence that a model failed a UI task. Device execution is
disabled unless `--allow-device` is supplied; `--allow-code` does not enable it.
Comparison rejects runs with different device-execution policies.

These controls operate a real desktop. Workspace checks and app/window guards
are operational protections, not an OS sandbox. Device tasks must be trusted.
The starter suite does not establish support for arbitrary apps or full control
of macOS settings. See [the device baseline](DEVICE_BASELINE.md) for the actual
live readiness result.

File-content verification refuses files larger than 2 MB. Use `python_tests`
for behavioral coding checks rather than relying only on source substrings.
`reply_contains` is useful for narrow conversation expectations and does not
prove factual correctness.

## Compare runs

```bash
uv run nums-harness compare --baseline /path/to/baseline/report.json \
  --candidate /path/to/candidate/report.json
```

Comparison requires completed runs with the same suite digest, case IDs,
budgets, and Python-execution policy. It uses case results rather than summary
counts. A candidate is eligible only when at least one task improves and no
previously passing task regresses; JSON output lists both sets.
The comparison also lists changes to prompt digest or model generation
options under `protocol_changes`. Treat those as changes to the execution
protocol when interpreting improvements.

The reports record model name, agent prompt digest, Python version, suite
digest, task budgets, action history, verification, and timing. Check those
details when interpreting results. Model names can be retagged in Ollama;
the runner does not pin model weight digests. Synthetic task results do not
establish general app-control, autonomous coding, or universal capability.
