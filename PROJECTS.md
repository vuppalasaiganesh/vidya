# Adaptive models and local projects

These features are experimental. Training, runtime checks and performance measurements are pending.

## Adaptive experts

Choose a profile when preparing a new corpus. The new suffixes are
`-adaptive` and `-adaptive-long` on pilot, small, base and 8b. The pilot,
small and 8b profiles split the feed-forward width across eight experts.
Base uses four for alignment with packed groups. The router selects the
smallest ranked set reaching 85% of probability mass, capped at three
experts per token. This can select one branch on concentrated inputs or
three when the distribution is flat. It does not guarantee 85% coverage.
All expert weights still require storage.

Training counts actual assignments for the balancing loss and uses a
straight-through gradient for a single selected gate. Empty branches still
participate in training for sharded backward. Dense and fixed-count profiles
retain their checkpoint fields. Existing trained weights do not acquire a
trained adaptive router. For a small experiment, branch a matching dense
pilot using the existing [training workflow](WORKFLOWS.md).

```sh
python branch_pilot.py --data DATA --base CHECKPOINT --out NEW_BRANCH --profile pilot-adaptive
```

Continue training with fresh optimizer state. For a new 8B run, select
`--profile 8b-adaptive` or `8b-adaptive-long` during preparation.
The same routing rule is used for full-precision decoding, packed inference
and the native timeline adapter.

## Project workspaces

Run one named project per personal loopback server. The optional exchange
folder must already exist and be separate from the repository, storage and
agent workspace. Use dedicated private folders. For instance, on macOS
or Linux with an existing local bundle and project directories, run

```sh
python chat.py BUNDLE --project atlas --workspace ~/Code/atlas --exchange ~/Handoff/atlas
```

Omit `--workspace` for a project without coding access. Omit `--exchange`
to disable shared drafts. Change projects by restarting with a different
name or use separate ports. The project name and canonical storage,
workspace and handoff paths select the namespace. Changing paths starts a
separate history and library. The default unnamed server keeps its old paths.

Each named project separates library items, corrections, audit log and
browser conversation history. Project data lives under
`STORAGE/projects/NAME/KEY`. Browser history remains local to the browser
origin. A project is an organizational boundary for one user. It provides
no encryption, OS sandbox or multi-user authorization. Existing desktop
and network controls are separate. For API clients, read `project_key`
from the first entry of `GET /v1/models` and send it as `X-Vidya-Project`
on POST requests and library reads. Stale tabs receive HTTP 409. The key
is a namespace identifier and confers no authentication privileges.

In **Studio → Exchange drafts with other apps**, refresh the list and open
a file in the editor. Export by choosing a new filename and confirming.
Other apps can use ordinary UTF-8 Markdown, text, CSV or JSON files in the
same directory. Imports never execute commands, initiate research or
automatically enter memory. Review untrusted text and spreadsheet formulas
before using them. File handoff supports flat filenames, up to 60,000
characters, and lists up to 200 entries. It rejects links on read and
refuses overwrites. Secret detection can miss sensitive content.
The folder requires OS support for directory-relative access without
following symlinks. This integration does not sync devices or accounts.

## Reasoning checks

Checks now cover small arithmetic trees with parentheses and operator
precedence. A restricted parser converts numeric literals to exact fractions.
Code, powers and calls are excluded. A second pass looks for a changed
figure in otherwise matching short phrases within the answer and supplied
sources. Numeric disagreements can be legitimate, for instance when
snapshots come from different periods. Paraphrases can evade comparison.
Auto reasoning can request one extra revision when a draft fails a check.

The `vidya_verification.uncertainty` field gives **review** for warnings,
**partial** for a truncated review, **limited** for recognized checks with
no flags, and **unassessed** when nothing was checked. These labels describe
coverage and warning signals. They are not probabilities of correctness.

## Inference controls

- `--prefill N` sets the prompt processing batch (1–512 tokens). Defaults
  are 32 on CPU and 128 on Metal or CUDA. Larger batches may increase peak
  memory and delay cancellation. The initial batch uses causal attention.
- `--expand-mb N` on a packed GPU model keeps selected frequently used
  projections in FP16 up to N MiB. It defaults to zero. This only budgets
  expanded weights. Packed weights, activations, caches and temporary
  allocations still consume memory. Use separately from `--dense-gpu`.
- The decoder skips worker dispatch for small CPU router matrices, keeps
  unseeded CUDA sampling on device, and transfers a single selected expert
  list per layer during token decoding. Seeded sampling retains a CPU generator.
- Browser replies show elapsed time to first visible text and completion,
  including retrieval and reasoning. Compare identical prompts and settings
  after warmup. Record peak memory and median and tail latency. These
  counters cannot establish answer quality.

## Capability comparison

This is a source review against published capabilities. The recorded
[26.2M TinyStories pilot](recipes/README.md) produced short stories and
struggled with topic constraints. There is no comparable 8B score here.

| Reference | Vidya implementation | Main unresolved gap |
| --- | --- | --- |
| [Claude Opus 5.5](https://www.anthropic.com/claude/opus) coding and agents | Local workspace tools, review, permission checks and recoverable workflows | Reliable completion of long, unfamiliar coding tasks remains unmeasured |
| Opus 5.5 context | 16,384 native positions in the long 8B profile and an [experimental sparse extension](EXTENSIONS.md) | Opus advertises a 1M context window. Retrieval can omit relevant details |
| [Project Astra](https://deepmind.google/models/project-astra/) live perception | Sampled browser vision, voice interruption and an experimental timed clip adapter | Native continuous interaction, object continuity and interruption latency remain unproven |
| Astra memory and apps | Local project history, shared files and optional desktop control | Encrypted note sync only. Cross-device conversation continuity and broad app integration remain open |

For a future comparison, use the same held-out coding tasks, questions,
videos and interruption scripts on each available system. Report successful
tasks, unsupported claims, wrong actions, recovery rates and response delays
separately. Leave unavailable capabilities unscored. Never infer a percentage
of general intelligence from implemented modules.

Deferred regression suite for the new laptop

```sh
python -m unittest test_adaptive_projects test_learning test_inference test_integrations test_live_session test_conversation test_timeline
```
