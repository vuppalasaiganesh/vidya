# Resumable coding and model scaling

Implementation status is experimental. No model training, throughput claims
or device verification accompany this change.

## 6. Coding phases and rollback

Use a disposable workspace and a **new private journal** outside that workspace
and the Vidya source tree. The journal holds original file contents in plaintext
and an adjacent audit log can include code. Keep both private. Never restore
from an untrusted journal. Provide a UTF-8 JSON file containing ordered goals.

```json
["Inspect the parser and summarize missing edge cases", "Add regression cases to the parser tests"]
```

```sh
python missions.py run --workspace PROJECT --journal PRIVATE/run.sqlite --bundle BUNDLE --goals goals.json
python missions.py status --workspace PROJECT --journal PRIVATE/run.sqlite
python missions.py rollback --workspace PROJECT --journal PRIVATE/run.sqlite
```

The run command uses the local model and guard, permits reads and asks about
edits. Only use `--auto-write` on a trusted disposable project if you want to
grant unattended writes. Agent programs, shell commands, desktop actions and
external sends are unavailable in this mode. Each phase receives a short
prior report. Guard budgets, the stop file and a per-phase step limit apply.
A recorded phase means the agent answered without a reported tool failure.
Review the changes independently.

Run again with the same goals and journal to skip recorded phases. An
interrupted or failed phase requires review and explicit `--retry-phase`
to restart that phase. Retrying can repeat earlier work within that phase.
Choose `--rollback-on-failure` to restore the entire journal on a detected
phase failure. Stops, exceptions and process crashes leave the journal
for review. Run the rollback command again if restoration was interrupted.

The SQLite journal records original bytes and mode plus expected hashes
before file replacement. Restore checks all tracked files before writing
and refuses unexpected changes. New files are removed on restore.
Restoration is per file. Empty directories, timestamps, ACLs, extended
attributes and other applications' changes are outside its scope. Do not
edit concurrently. Hash checks cannot exclude every filesystem race.

## 7. Spatial relationships

[Scene tracking](TIMELINE.md) now reports relative image direction,
overlap, and whether two visible centers are approaching or separating.
The tracker keeps up to 32 nearest pairs and supplies up to six in its
text summary. Motion is image-relative and can reflect camera movement.

For metric distances add calibrated normalized pinhole intrinsics and
positive camera-axis depth in meters. The same optional fields work in
timeline rows with labeled detections. Example for `world.py`

```json
{"at":1,"camera":{"fx":1,"fy":1,"cx":0.5,"cy":0.5},"detections":[{"label":"cup","box":[0.25,0.5,0.1,0.2],"depth_m":2},{"label":"book","box":[0.5,0.5,0.2,0.1],"depth_m":2}]}
```

The expected center distance here is 0.5 m. Divide horizontal intrinsics
by image width and vertical ones by height. Depth must come from an
external measurement. The system cannot infer room geometry from a single
ordinary frame.

## 8. Speculative decoding

Start `python chat.py BUNDLE --speculate 4` and set temperature to zero.
The decoder looks for a repeated three-token sequence in the request
and proposes the prior continuation. One causal target-model pass checks
the guesses. Only matching tokens and the target's next prediction are
used. Rejected cache positions are overwritten. After misses the decoder
shrinks its draft and pauses lookup for eight tokens. Successful batches
can increase the draft up to the configured limit of eight.

The index stays inside the request. It uses no additional model or hosted
service. The default is off. Sampling, repetition penalties, sparse mode
and very short outputs bypass speculation. Browser timing includes matched
draft counts when available. Personal API responses use `vidya_speculation`.
Check output parity and wall time before enabling routinely. Batched floating
point computations can change close predictions. Low match rates may cost time.

## 9. Local style preferences

In Chat settings opt into **Learn reply styles in this browser**. Use an
explicit reply style on saved turns. Successful replies update decaying
preference counts for coding, writing, learning or general chat. After two
consistent choices, return to Default to let Vidya select the learned style.
An explicit style always wins. The status shows when a preference was used.

The browser keeps an enable flag and 12 aggregate scores per origin and
project. No prompt text is stored in this preference record. The selected
style becomes part of the normal model prompt. Temporary chats and slash
commands bypass learning. Unchecking pauses use and updates. **Clear learned
styles** deletes the preference record. Saved chat history, corrections,
sync and model training remain separate. Browser storage is accessible to
users of the same browser profile.

## 10. Larger from-scratch configurations

| Base profile | Layers | Width | Query / KV heads | Feed-forward width |
| --- | ---: | ---: | ---: | ---: |
| 13b | 40 | 5120 | 40 / 8 | 16384 |
| 31b | 60 | 6144 | 48 / 8 | 22528 |

Use the [training workflow](WORKFLOWS.md) with the corresponding profile at
corpus preparation. Dense, fixed MoE, adaptive MoE and their long variants
share the existing format. Distributed training requires `--allow-large`
and multiple GPUs with sufficient memory. This switch does not guarantee
the machine will fit the model. These profiles need new training runs.
No existing weights were enlarged. Native media training also requires
explicit large-model opt-in. INT4 and INT8 exports now quantize in tiles to
bound temporary buffers. Export still materializes one source tensor and
its packed result at a time.

## Comparison and deferred checks

The recorded [26.2M TinyStories pilot](recipes/README.md) does not measure
the coding, reasoning or live perception of an 8B checkpoint.

- [Claude Opus 5.5](https://www.anthropic.com/claude/opus) is the coding
  and agent comparison. Vidya has constrained coding workflows, file rollback
  and experimental sparse inference. Its ability to execute long tasks and
  retrieve arbitrary distant details remains unmeasured.
- [Project Astra](https://deepmind.google/models/project-astra/) is the
  live assistant comparison. Vidya has image-plane tracking, optional
  calibrated geometry, rolling native packets and encrypted note sync.
  Continuous cross-device conversations and robust real-world perception
  remain gaps.

On the future test host, build the native packed kernel using the repository
instructions. Run `python -m unittest test_missions_scale test_agents test_safety test_inference test_learning test_timeline`.
Use temporary directories for crash recovery checks. Compare equal prompts
and output budgets with speculation off and on, including nonrepetitive
answers. Verify browser opt-in, project separation, temporary chat exclusion,
explicit overrides, reset and blocked-storage behavior.
