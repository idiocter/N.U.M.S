# Device harness readiness: 2026-12-16

## Diagnostic correction

The original probe below used the legacy `UI elements enabled` property.
Its `false` response alone did not establish that a particular terminal lacked
Accessibility permission. The harness now performs a real Accessibility window
read and reports a classified reason plus the original native error.

The updated probe from this chat's execution context returns
`accessibility_denied` and the explicit macOS error
`osascript is not allowed assistive access. (-1728)`.
The user's Ghostty output was from the original probe; its actual Accessibility
read result has not yet been established. Permissions for that launch context
must be checked by running the updated `device-check` there.

Blocked case reports now retain the full readiness diagnostic under
`device.preflight`.

The harness now supports two opt-in TextEdit device tasks:

1. Inspect, replace text, save, and verify application text and disk contents.
2. Resize, minimize, restore, focus, and verify window state and preserved text.

## What was actually tested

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

## Required manual step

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
