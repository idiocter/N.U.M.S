# Qwen3 device-control adaptation

## Version 2 result: 98/100, one promotion blocker

Version 2 changed only the training and validation data (see
`build_device_data_v2`). The 100 held-out test cases are byte-for-byte the
same as version 1, so all three reports below are directly comparable.

| Measure | Base | v1 adapter | v2 adapter (run a) |
| --- | ---: | ---: | ---: |
| Exact tool and arguments | 34/100 | 47/100 | **98/100** |
| Tool choice | 54/100 | 54/100 | **100/100** |
| Device exact actions | 16/72 | 30/72 | **72/72** |
| General-tool exact actions | 18/28 | 17/28 | **26/28** |
| Malformed responses | 19 | 3 | **0** |
| Premature stops | 7 | 35 | **0** |
| Repeated/looping output | 0 | 22 | **0** |
| Invented tools | 0 | 0 | **0** |

Behavior flags come from `training.mlx_device annotate` (older reports) or are
recorded directly by `evaluate`. v2 run a trained 16 layers for 2000 steps;
the step-1000 checkpoint had the lowest validation loss (0.033) and was frozen
before test evaluation (adapter SHA-256
`c0ac14c7527803a36c16988ce150e51816a4ab0277db778b5aa543b7d4cf8216`).

The candidate still **fails promotion** on one case: for "Show lines 40 through
59" it sent `count: 59` instead of `20`, while the base model was right. The
other miss (`# Draft` heading) fails for the base model too. Six more line-range
training examples were added afterwards. That change was prompted by a test
failure, so a run trained on it is no longer a fully independent measurement
of `lines-read-01`.

Version 2 data, compared with version 1: eight prompt wordings instead of one,
two-digit text-area indices outside the test range (11-16), explicit
"task finished" rows after the final verification, varied recovery errors,
restore/un-minimize phrasing for `set_app_window_minimized`, authored general
requests that fill optional arguments, and three rehearsal copies of the general
seed rows with different offered tools (1,010 train / 115 validation rows).
Training now stops at each pass boundary (1,010 steps) for review; a later pass
resumes with `mlx_lm lora --resume-adapter-file`.

```bash
uv run python -m training.device_adaptation training/private/device-v2-ready --version 2
PYTHONPATH=src:. training/private/mlx-env/bin/python -m training.mlx_device prepare \
  training/private/qwen3-device-base training/private/qwen3-device-base-ollama \
  --data training/private/device-v2-ready --ollama-format
PYTHONPATH=src:. training/private/mlx-env/bin/python -m mlx_lm lora \
  --config training/device_lora_v2.yaml > training/private/device-v2-training.log 2>&1
```

Selection, evaluation and export follow the version 1 commands below with `v2`
paths, `--name nums-device-lora-v2`, and [Modelfile.device-v2](Modelfile.device-v2),
which also caps a reply at 512 tokens. The default NUMS model is unchanged.
These are still synthetic next-action scores, not live desktop tasks.

### Ollama export of v2 run a

The run-a adapter is installed as **`nums-device:qwen3-lora-v2`** (Q8_0 GGUF,
[Modelfile.device-v2](Modelfile.device-v2)). Evaluated through Ollama's chat API
on the same 100 cases (`training.evaluate --no-think`) it scored **98/100 tool
choice but only 57/100 exact**: it usually left out `window` after a few steps.

Partial cause (see "Ollama prompt parity" for the main one): Ollama re-serializes the arguments of earlier tool calls with **sorted
keys** (`app, state, window`), while training history kept schema order
(`app, window, state`). Sending the identical history as text in schema order
restores `window`; sorting that text reproduces the omission. The GGUF weights
are fine: the exact training prompt sent with `raw` generation is correct.
Custom templates cannot reorder keys, and the embedded Jinja template is
rejected when tools are passed. The v2 builder therefore now renders history
arguments with sorted keys in every odd-numbered scenario, so a retrained
adapter sees both orders (since replaced by full parity). **Do not use `nums-device:qwen3-lora-v2` for live
device runs until it is retrained and re-exported.**

### v2 pass 1 on sorted-history data

One pass (1,010 steps) on the sorted-history data. Validation loss fell at
every check: 1.987, 0.115, 0.061, 0.050, 0.041, **0.036** (step 1010,
selected). Under MLX it scored **91/100 exact** (92 tool choice), with 8
premature stops; all 8 answered "Ready.", six of them where the first step should
inspect the app. The test text ends in "is ready.", and a general no-tool row
taught "Reply with the word ready" → "Ready.". That row now uses "okay".
Through Ollama the export scored **68/100 exact** (up from 57): `window`
is still dropped on many later steps, and some general rows lose or misplace
arguments, so Ollama's prompt still differs from training in more than
history key order. Not promoted.

### Ollama prompt parity

Comparing rendered prompts (`_debug_render_only` on `/api/chat`) showed that the
Modelfile printed tools with `{{ .Function }}`, which produces a raw Go struct
(`{resize_app_window Resize one ... {object <nil> <nil> ...`) rather than JSON.
It also added stray newlines and dropped tool calls that came with text.
With the corrected template, the same pass-1 weights score **79/100 exact**
(94 tool choice) through Ollama, up from 68.

Of the remaining misses, 12 were cases MLX got right. Substituting the
training-format tool list into Ollama's prompt fixed 12 of 12; substituting
only the history arguments fixed 6. The weights and conversion are therefore
not the cause. Ollama always sorts property and argument names, compacts the
JSON, moves `required` first, and drops `additionalProperties`, which a
template cannot undo. Training rows now use that layout (`ollama_format`), and
`prepare --ollama-format` makes a base copy whose chat template writes tools
the same way. Rendered prompts are character-identical to Ollama's for all
1,225 train, validation and test rows. No adapter has been trained on this
layout yet. The held-out file itself is unchanged; pass `--ollama-format` to
`training.mlx_device evaluate` to lay its prompts out this way.

The evaluator also had to send earlier tool-call arguments as JSON objects
(Ollama rejects JSON strings with HTTP 400), and gained `--no-think`.

## Version 1

### Measured result: experimental, not promoted

The validation-selected step-40 adapter was trained locally and evaluated on all
100 held-out next-action cases with deterministic MLX generation:

| Measure | Base | Adapted |
| --- | ---: | ---: |
| Exact tool and arguments | 34/100 | 47/100 |
| Tool choice | 54/100 | 54/100 |
| Device exact actions | 16/72 | 30/72 |
| General-tool exact actions | 18/28 | 17/28 |
| Malformed responses | 19 | 3 |

The candidate **fails promotion**: it introduced new response errors on
`none-08`, `ui-inspect-02`, and `window-focus-02`, and regressed on focus,
line-reading, resize, and typing checks. Some no-tool replies also repeat
themselves. No-tool labels only measure absence of an action, so that score
does not establish good response quality. NUMS's default model is unchanged.
These are synthetic MLX next-action measurements, not successful live desktop
tasks or an evaluation of the re-quantized Ollama import.

## Local Ollama candidate

The trained model is installed as **`nums-device:qwen3-lora-v1`**, using a Q8_0
GGUF export and [Modelfile.device-v1](Modelfile.device-v1). The profile retains
the training-compatible ChatML format, explicitly prefills an empty thinking
block, and selects the Qwen3 JSON tool parser. Use `think=false`, as the task
harness already does. A native Safetensors import selected an incompatible
coder renderer, so the final installed candidate uses the GGUF path.

Read-only Ollama probes returned the correct `inspect_app_ui` call for the first
case, but a follow-up restore request invented an unavailable `restore_app_window`
tool. The profile exposes that invalid call for validation instead of silently
losing it. **No model-proposed device actions were executed by these probes.**
The private evidence is `training/runs/device-lora-v1-ollama-final-smoke.json`.
This confirms the import can return tool calls; it does not establish reliable
multi-step device control. NUMS's default remains unchanged.

For a controlled live benchmark in the already-authorized terminal:

```bash
uv run nums-harness run --device-suite --allow-device --model nums-device:qwen3-lora-v1
```

Private evidence under `training/runs/`:

- `device-lora-v1-base-mlx-rescored.json`
- `device-lora-v1-adapted-mlx.json`
- `device-lora-v1-summary.json`

The base generations were rescored with the same strict parser used for the
candidate. Both reports have held-out digest
`b73c320edd1767ef154e55c92e93761cebc60e15555003e4a064b303728eb6fb`.
The frozen adapter is at `training/adapters/device-v1-selected/`, SHA-256
`b305406d99974cb53388c0b9e2e5596ab9070eafaf32f283781f13c05bba8560`.
The trainable adapter contains 2.490 million parameters (0.145% of the base).
Validation loss was 1.598 initially, 0.099 at step 40, 0.193 at step 80,
and 0.159 at step 120. The step-40 checkpoint was selected using validation
only, before the candidate's held-out evaluation.

Further work should add varied, reviewed successful tool trajectories and
explicit checks for premature completion, repeated replies, and general-tool
regressions. This first experiment does not justify changing the default model.

## Experiment

This experiment adapts Qwen3-1.7B locally on Apple silicon using 4-bit LoRA.
Its motivation is the 2026-12-16 live device run: window control passed all
checks, while text replacement chose index `1` despite an inspected AXTextArea
at index `2`. The fixture subsequently disappeared; the report does not establish
why. The model then exhausted its step budget retrying unavailable operations.

## Data

`device_adaptation.py` authors synthetic next-action labels conditioned on prior
tool observations. It covers inspection, observed text-area indices, recovery
from incorrect indices, Command-S, correction of invalid shortcuts, missing
fixtures, and resize/minimize/restore/focus/verification sequences. It also
includes the existing general-tool seed split with small sets of offered tools.
These are authored examples, not recorded successful device actions.

The split contains **370 train / 76 validation / 100 test** records. All stages
from one synthetic scenario stay in the same split. Device training layouts use
indices 2–9; test layouts use 11–16, with different document names, requested
text, and wording. Split variants still share templates; this diagnostic test
cannot establish arbitrary-app capability or independent real-world accuracy.
The existing live harness fixtures are not copied into the training data.

Generated data, base-model cache references, logs, reports, and adapter weights
stay local and untracked. Each split has a SHA-256 digest, and evaluation checks
the existing case fingerprints before inference. Evaluation never executes tools.

## Reproduce

Use a separate environment rather than adding MLX to NUMS's runtime dependencies:

```bash
uv venv --python 3.12 training/private/mlx-env
uv pip install --python training/private/mlx-env/bin/python -r training/mlx-requirements.txt
uv run python -m training.device_adaptation training/private/device-v1-ready
```

The experiment uses `mlx-community/Qwen3-1.7B-4bit`, revision
`3b1b1768f8f8cf8351c712464f906e86c2b8269e`. Download that exact snapshot with
`huggingface_hub.snapshot_download`, then prepare a private tokenizer copy:

```bash
PYTHONPATH=src:. training/private/mlx-env/bin/python -m training.mlx_device prepare \
  /absolute/path/to/downloaded/snapshot training/private/qwen3-device-base \
  --data training/private/device-v1-ready
```

Preparation disables thinking in the training chat template to match the harness's
`think=false` behavior, and verifies that prompt masking aligns for every record.
It copies configuration/tokenizer files and links weights without editing the
shared model cache. Measured maximum sequence length is 2,242 tokens, below the
4,096-token training limit.

Measure the base model before training, using a fresh report path:

```bash
PYTHONPATH=src:. training/private/mlx-env/bin/python -m training.mlx_device evaluate \
  training/private/device-v1-ready/test.jsonl --model training/private/qwen3-device-base \
  --output training/runs/device-lora-v1-base-mlx.json
PYTHONPATH=src:. training/private/mlx-env/bin/python -m mlx_lm lora \
  --config training/device_lora.yaml > training/private/device-v1-training.log 2>&1
PYTHONPATH=src:. training/private/mlx-env/bin/python -m training.mlx_device select \
  training/private/device-v1-training.log training/adapters/device-v1 \
  training/adapters/device-v1-selected
PYTHONPATH=src:. training/private/mlx-env/bin/python -m training.mlx_device evaluate \
  training/private/device-v1-ready/test.jsonl --model training/private/qwen3-device-base \
  --adapter training/adapters/device-v1-selected \
  --output training/runs/device-lora-v1-adapted-mlx.json
```

The recipe trains eight layers with rank-8 adapters, batch size 1, prompt masking,
gradient checkpointing, learning rate 0.0001, and seed 42. It checkpoints every
40 iterations and uses validation data for training feedback. Redirect training
output to the log path used by `select`. The selector freezes the saved checkpoint
with lowest logged validation loss; ties choose the earliest checkpoint. In the
first run, training was interrupted after the iteration-120 validation check
because two successive checks did not improve on iteration 40. The configured
160 iterations are an upper budget, not the selected checkpoint. Test data is
reserved for base/candidate measurement. Model output must contain exactly one
well-formed tool call for a tool label; missing-document labels expect no tool.
Scores measure exact next-tool and argument matching, not completion of a full
desktop task or quality of no-tool explanations.

Use fresh output directories for a new experiment. The builders refuse existing
destinations rather than silently overwriting a prior split or base copy.
The runtime model should only change after a trained candidate is evaluated and
its regressions and live device behavior are checked.

The format and training mechanism follow the
[MLX-LM LoRA documentation](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md).

## Export the selected adapter

The final export used the official llama.cpp converter at revision
`79513e8fbb9d1d668b5d5f085789576aa077b061`, PyTorch 2.16.0, and that revision's
matching `gguf-py` package. These export-only dependencies stay in the private
training environment. From the repository root, after installing the pinned
converter checkout at `training/private/llama.cpp`:

```bash
PYTHONPATH=src:. training/private/mlx-env/bin/python -m mlx_lm fuse \
  --model training/private/qwen3-device-base \
  --adapter-path training/adapters/device-v1-selected \
  --save-path training/fused_model/device-v1 --dequantize
uv pip install --python training/private/mlx-env/bin/python torch==2.16.0
uv pip install --python training/private/mlx-env/bin/python -e training/private/llama.cpp/gguf-py
training/private/mlx-env/bin/python training/private/llama.cpp/convert_hf_to_gguf.py \
  training/fused_model/device-v1 --outfile training/fused_model/device-v1-q8.gguf --outtype q8_0
ollama create nums-device:qwen3-lora-v1 -f training/Modelfile.device-v1
```

The adapter, fused weights, GGUF, converter checkout, and Ollama model remain
local. Git contains the training/evaluation code, import profile, and results
documentation. The 100-case MLX results above must not be attributed to the
GGUF model without running a matching complete evaluation of that export.
