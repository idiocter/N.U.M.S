# First live task benchmark: 2026-12-04

The task harness executed real file operations and Python unittest verification
against both locally installed models. These six fixed synthetic tasks are
a starter benchmark, not evidence of general Mac or coding reliability.

Both full runs used the same suite SHA-256:
`0e346c358fa160fc1e9e6ed4e6691aa0473e82bbdd7da9e0435f0f422015f641`.
Budgets were 12 model steps, 30 tool calls, 60 seconds per case, and 2
verification-driven repair attempts. Python execution was enabled in both.

| Task | qwen2.5:1.5b-instruct | qwen3:1.7b |
| --- | --- | --- |
| create-note | Fail | Pass |
| precise-edit | Pass | Pass |
| organize-copy | Fail | Fail |
| follow-up-note | Pass | Fail |
| fix-addition | Fail | Pass |
| fix-empty-average | Fail | Fail; model request reached the task deadline |
| **Verified tasks** | **2/6** | **3/6** |

The comparison gate rejected Qwen 3 as a clean upgrade: it improved
`create-note` and `fix-addition` but regressed on `follow-up-note`.
Neither model passed this suite. NUMS's default model was not changed.

Failures included incorrect destination paths, invented tool arguments, edits
that did not match source text, and claims of completion without file changes.
The Python checks exposed unchanged bugs instead of accepting the assistant's
final answer as proof. The repair loop helps create additional attempts but
does not guarantee that a small model can recover.

Qwen 2.5 took approximately 20 seconds across cases; Qwen 3 took approximately
201 seconds. This was one run per model under the current local Ollama defaults,
without repeated trials or deterministic sampling settings. Timing includes
model load and request overhead. Results may vary on a rerun.

Private local evidence:

- `training/runs/tasks-live-dec04-full/report.json`
- `training/runs/tasks-live-dec04-full/index.html`
- `training/runs/tasks-live-dec04-qwen3/report.json`
- `training/runs/tasks-live-dec04-qwen3/index.html`

The raw reports are ignored by Git. Earlier diagnostic runs are also retained
locally; one exposed an incorrect workspace in the harness's system context.
That context was corrected before the full runs recorded above. A subsequent
runner fix labels a model request failing at the deadline as
`budget_exceeded`; the original raw Qwen 3 report records that case as
`error`. Both statuses are failures, so the scores above are unchanged.

Next evidence needed: varied independently reviewed tasks, more cases per
capability, repeated model runs, and separately verified real application
workflows. The older `BASELINE.md` records first-tool prediction only and is
not comparable to this execution benchmark.
