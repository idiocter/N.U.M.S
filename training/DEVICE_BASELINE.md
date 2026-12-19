# Device harness readiness: 2026-12-16

## Latest live task result

`training/runs/tasks-20261216T023916.291800Z/report.json` completed with
**1/2 tasks passed** after the fixture-open fix. Window resize, minimize, restore,
and text-preservation checks all passed. The text-edit task inspected successfully
but Qwen selected index `1` while the observed AXTextArea was at `2`. The guard
correctly rejected that action. Later reads found the fixture missing; the
report does not establish why it disappeared. Repeated retries exhausted the
model-step budget. This was no longer a fixture-opening permission failure.

The next model adaptation experiment is documented in
[DEVICE_ADAPTATION.md](DEVICE_ADAPTATION.md). Its synthetic next-action results
remain separate from live desktop task success.

## Latest user-run evidence and fixture-open fix

The user's updated Ghostty readiness check succeeded with `AX_READ_OK:1`.
The subsequent `training/runs/tasks-20261216T022830.455638Z/report.json`
recorded both TextEdit tasks as **blocked during fixture setup**, before any
model calls: `Could not open fixture: Command timed out after 10 seconds`.

TextEdit's visible alert explained that it could not open the harness document
because it did not have permission. Opening the same fixture using Launch
Services (`open -a TextEdit <exact-path>`) visibly succeeded. The harness now uses
this normal file-opening route instead of a raw AppleScript POSIX-file open.

Setup records native results and elapsed times for existing-document checks,
Launch Services opening, exact-path document readiness, and initial inspection.
Paths are canonicalized because TextEdit reports `/private/var` for `/var`
aliases. Partial opens trigger exact-path cleanup even when readiness times out;
case timing includes setup and cleanup. Existing fixture documents are still
refused before opening, without attempting to close them.

A separate native smoke check successfully guarded, opened, identified, and
closed a dedicated fixture using the updated scripts. Its Accessibility snapshot
was denied in this chat's shell context (`-25211`). The computer-use tool also
refused access to Ghostty, so the full model-driven suite could not be rerun in
the user's authorized terminal here. No live device pass rate is claimed.

All **928 automated tests** pass, including native AppleScript compilation and
regressions for partial-open cleanup, pre-existing documents, path aliases, and
retained startup evidence. Run the final live check in the same Ghostty terminal
where `device-check` succeeded:

```bash
cd ~/Documents/Projects/NUMS
uv run nums-harness run --device-suite --allow-device --model qwen3:1.7b
```

## Earlier diagnostic correction (historical)

The original probe below used the legacy `UI elements enabled` property.
Its `false` response alone did not establish that a particular terminal lacked
Accessibility permission. The harness now performs a real Accessibility window
read and reports a classified reason plus the original native error.

The updated probe from this chat's execution context returns
`accessibility_denied` and the explicit macOS error
`osascript is not allowed assistive access. (-1728)`.
At that point the user's Ghostty output was from the original probe. The later
successful updated probe and fixture-open failure are documented above.

Blocked case reports now retain the full readiness diagnostic under
`device.preflight`.

The harness now supports two opt-in TextEdit device tasks:

1. Inspect, replace text, save, and verify application text and disk contents.
2. Resize, minimize, restore, focus, and verify window state and preserved text.

## Earlier checks (before the fixture-open fix)

- Automated OS-boundary tests exercise UI actions, independent verification,
  path/app/window restrictions, observed-element targeting, interruption cleanup,
  cleanup failures, missing save operations, and permission blocks.
- The native fixture open/snapshot/close AppleScripts compile successfully with
  macOS `osacompile`. Compilation validates syntax and app terminology; it does
  not establish that app automation is permitted or that a UI workflow succeeds.
- The real readiness probe returns `false` for System Events'
  `UI elements enabled` in this execution context.
- A live run was attempted with `--device-suite --allow-device`.
  Both tasks were correctly recorded as **blocked**, with zero model calls and
  no fixture windows opened. No successful live typing/save/window benchmark
  is claimed.

Private evidence:

- `training/runs/device-readiness-dec16/report.json`
- `training/runs/device-readiness-dec16/index.html`

## Original permission setup (already completed in Ghostty)

Enable the app launching NUMS under **System Settings → Privacy & Security →
Accessibility**. Approve **Automation** access to **System Events** and
**TextEdit** when requested. Run from a logged-in desktop:

```bash
uv run nums-harness device-check
uv run nums-harness run --device-suite --allow-device --model qwen3:1.7b
```

Only a subsequent successful live run can establish device-task pass rates.
The earlier 6/6 result was for file, conversation, and coding tasks; it remains
separate from device-control reliability.
