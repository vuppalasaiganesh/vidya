# Experimental extensions

No training, device checks or runtime measurements accompanied this change.
All five paths work independently. They do not require a hosted AI API.

## Sparse inference

Start a packed local server with `python chat.py BUNDLE --million`.
The packed decoder accepts up to 1,048,576 positions including prompt,
control tokens and output. The chat endpoint limits JSON requests to
16,000,000 bytes in this mode. Browser chat still budgets history by bytes.
`GET /v1/models` exposes the original `native_context` and the active
`context`. The existing 8B long profile has a native length of 16,384.

Each query attends to the latest 2,048 positions including itself and
every 2,048th earlier position. A 2,560-slot ring accommodates prompt
chunks up to 512 tokens. Up to 512 additional slots hold landmarks.
A shared causal mask excludes duplicate keys and future positions.
The decoder computes stretched rotary angles per chunk and keeps a bounded
key/value cache. Long inputs still cost time, tokenizer RAM and prompt
storage. This attention pattern cannot recover arbitrary evicted tokens.
It changes position encoding and may regress even on short inputs.

Use ordinary inference for the original attention pattern. Auto skips
extra draft passes above 16,384 sparse tokens. Deep mode can still
repeat the entire prompt. Sparse decoding disables draft cache rewinds.
The extension does not change training, weights or native media decoding.

## Native rolling input

Use a trained [timeline adapter](TIMELINE.md). Start the process with

```sh
python multimodal.py --data DATA --base CHECKPOINT --adapter timeline.pt --rows MEDIA_DIRECTORY --stream
```

Feed one JSON object per line on standard input. The timeline clock is in
seconds. Audio packets start at `at`. Frame times are relative to the
packet start. Provide strictly increasing frame offsets for multiple
images without audio. Packets must not overlap. Questions can accompany
packets or arrive separately.

```jsonl
{"at":0,"frames":["a.png","b.png"],"frame_seconds":[0.2,0.8],"audio":"one-second.wav"}
{"at":1,"question":"What changed when the sound started?"}
{"reset":true}
```

To avoid disk writes, send `rgb` as a list of base64 RGB24 buffers at
128×128 and `pcm` as one base64 little-endian signed mono PCM16 buffer
at 16 kHz. Choose either inline or file inputs per packet. Audio must span
0.1–10 seconds. The session holds up to 16 frames and 100 audio packets
covering the latest ten seconds. Gaps become silence. The encoder runs
only on questions and returns one JSON reply. Reset clears the buffer.
Use trusted media directories and producers. The command opens no sensors,
does not save recordings and does not call tools. Processing is synchronous.
For a live producer, bound queued packets while waiting for answers.
Browser Live continues to use the existing separate speech and vision models.

## Exact reasoning in personal chat

- `/solve 2*x+y=5; x-y=1` returns x = 2 and y = 1. The solver uses
  rational row reduction with a substitution check for unique solutions.
  It also detects inconsistent and underdetermined systems. Use up to
  eight equations and eight variables with explicit multiplication.
- `/prove p; ~p | q |- q` checks entailment. Use parentheses, ~ for
  negation, & for conjunction and | for disjunction. Up to 12 Boolean
  variables are evaluated in parallel using integer bit masks. Invalid
  arguments get a counterexample. Contradictory premises are identified.

Each command accepts a bounded formal input and bypasses generation.
Use plain chat without custom stops, forced JSON or tool definitions.
The commands do not prove unrestricted natural-language claims.

## Cross-device saved memories

This optional CLI synchronizes **all saved memory notes** from one named
project per invocation. Documents, corrections, chats, media and agent
logs stay local. The sync folder must already be shared between devices
through a file-sync service or manual copying. Vidya supplies no transport.
Use a separate key and folder per project. Never share the local SQLite
database or the key through this folder. Every holder of the key can read
and modify snapshots. Local library data remains plaintext.

Install `requirements-sync.txt` in the future test environment. Start a
named project on each device first, for example `python chat.py BUNDLE
--project atlas`. Use matching local `--workspace`, `--storage` and
`--exchange` flags on the sync command if configured for that server.
Choose a private key path outside the source, work and shared directories.
Create the key once on one device.

```sh
python memory_sync.py --project atlas --folder SHARED --key PRIVATE_KEY --new-key
```

Transfer the key separately through a trusted private channel. Restrict it
to the owner. Run the following on both devices, allowing file propagation
between runs. Use one writer per local library.

```sh
python memory_sync.py --project atlas --folder SHARED --key PRIVATE_KEY
```

Each device publishes one Fernet-encrypted snapshot when its state changes.
The group name, random device ID, file size and timestamps remain visible.
Vector clocks identify conflicting edits without relying on device clocks.
Conflicts produce exit code 2 and list affected titles. Review both versions
on their devices and rerun on the chosen device with
`--keep-local "Exact title"`. This can also confirm a local deletion.
Remote deletions require `--accept-deletes`, which applies to all unambiguous
incoming deletions. Old snapshots or backups can retain past note contents.
Keep the key backed up separately. The sync command refuses suspicious or
sensitive-looking notes, but filtering can miss secrets. Restart the server
after importing to rebuild missing semantic vectors if needed.

## macOS controls

Use `python chat.py BUNDLE --computer --allow-app TextEdit` and choose
computer control in Tasks. Native window and menu tools require an explicit
app allowlist and the macOS backend. Accessibility permissions are needed.
After observing the foreground app, Vidya can list its window titles,
raise a uniquely named window or request one of six fixed English menu
actions for zoom, selection and tab navigation. Actions retain existing
control approvals and require a fresh observation afterward.
Available commands depend on the app and OS language. Screen and window
content is treated as untrusted data. No arbitrary scripts are accepted.

## Deferred validation

Run `python -m unittest test_extensions test_integrations test_live_session test_inference test_agents`
on the intended machine. Install the optional sync dependency for the
encrypted round-trip case. Compare normal inference with
`python longcontext.py BUNDLE --million --lengths 1000,16000,64000`
before increasing input sizes. The harness estimates length from characters.
Measure actual tokenizer length, recall at multiple positions, latency and
peak memory separately. Use disposable projects and a test app for live checks.
