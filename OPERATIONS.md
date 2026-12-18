# Local operations

Experimental, pending validation. Use the engine environment and a trusted
instruction-tuned INT4 or INT8 export in place of BUNDLE. No worker starts
automatically. The worker and chat each load their own copy of the model.
These commands target macOS and Linux.

## Schedule work

```sh
python scheduler.py add --prompt "Write a short study exercise" --every 86400
python scheduler.py add --benchmark quality.json --at 2030-01-02T08:00:00+05:30
python scheduler.py add --research "Recent open data releases"
python scheduler.py list
python scheduler.py worker BUNDLE
```

The worker processes one job at a time. Keep it running while the computer is
awake, or invoke it with `--once` for at most one due job. Without `--at`,
jobs are due immediately. Without `--every`, they run once. Intervals use
elapsed seconds, independent of daylight saving. Missed repeats coalesce into
one run. The worker uses the bundle selected at startup for all jobs.

Research stays queued unless the worker has `--web`. That permission applies
to **all** queued research. Review queries first. Searches send text to
external services and fetch public pages. Secret detection is best effort.
Jobs cannot execute commands, approve actions or operate the desktop.

Use `python scheduler.py history` for the last 100 runs. Use `pause ID`,
`resume ID` or `delete ID` with the same script. Delete removes that job's
history too. Failed and interrupted jobs pause, including unfinished jobs
found at worker restart. The 30-minute timeout and `python safety.py stop`
are cooperative. Pending I/O may finish first. After a stop, run
`python safety.py resume` and restart the worker. Resume paused jobs separately.

## Grant local API permissions

```sh
python access.py issue notebook status chat --hours 8
python access.py list
python chat.py BUNDLE --scoped-keys
# Later, from another terminal
python access.py revoke notebook
```

Store the printed token privately. Send it as an Authorization Bearer token.
Keys are checked on each request. Revocation leaves in-flight requests alone.
Scoped mode requires loopback and an unset VIDYA_API_KEY. It excludes the
browser UI, agent actions, writes and chat extensions including slash commands.
Existing server modes retain their original access rules.

| Scope | Access |
| --- | --- |
| status | Health and model metadata |
| chat | Generate text |
| embed | Compute embeddings |
| search | Read private memory and document matches |

The owner-only directory `~/.vidya/operations` holds key hashes and plaintext
job data. Protect your OS account. Other programs running as you can access
these files. Keep sensitive data out of job arguments and shell history.

## Compare exports

```sh
python quality.py BUNDLE --out ~/before.json
python quality.py NEW_BUNDLE --baseline ~/before.json --out ~/after.json
python -m unittest test_operations
```

Copy quality.json to define a personal suite with unique IDs. Each case uses
greedy decoding up to 64 tokens. Exact matching ignores surrounding whitespace.
Reports include the bundle manifest hash, answers, accuracy, time to first
text, p95 generation time and output tokens per second. Compare speed on the
same hardware under similar load. Loading and tokenization are excluded.
Changed cases or decoding limits invalidate a comparison. Any newly failing
case gives exit code 1 after the new report is saved.

The five examples are smoke checks only. Use [benchmarks.py](benchmarks.py)
for standard academic and coding evaluations. Neither suite establishes
parity with another assistant.

## Agent recovery and inference costs

The shared agent loop validates each batch before dispatch. Invalid calls
and duplicate mutations in a batch send the model back for a revised request
within its step budget. This is input validation only. A later tool failure
does not undo earlier actions. A read tool that raises a connection error
or timeout gets one retry after 250 ms, with another permission and budget
check. Cancellation is cooperative and cannot undo a running command.

The loop blocks identical send, cloud and self-modification attempts after
dispatch in the same run, even after a timeout. Check external state before
trying again. Separate runs and differently worded actions are independent.
The Tasks panel reports counters when the agent supplies them. Denied and
duplicate calls can also appear in failed or skipped totals. Coding checks
report check_failed or check_skipped when the requested command failed or
was declined after an answer.

Packed inference reserves key and value tensors for prompt tokens plus
the reply budget minus one, capped by context. The last sampled token does
not need another forward pass. Each prompt chunk shares its attention mask
across layers. Only the last chunk computes vocabulary logits. Embeddings
use an input-sized cache. When memory and document search use the same
question, they can share its vector within that turn. Reindexing commits
in batches of 32 passages so completed batches survive interruption.

Quality reports now include estimated attention cache bytes, prompt length
and average time to first visible text for nonempty answers. Cache estimates
exclude weights, temporary buffers and allocator overhead. Compare identical
bundles, prompts, generation limits and devices before drawing conclusions
about speed. No speedup has been measured yet.

Deferred checks on the new computer, after installing engine dependencies:

```sh
make
python -m unittest test_continuity test_inference test_agents test_safety test_library test_task_controls
```
