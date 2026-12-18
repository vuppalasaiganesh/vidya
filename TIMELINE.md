# Timed media and task recovery

Experimental code. No new trained weights or speed measurements accompany this change.

## Native media

The optional timeline adapter uses Vidya's own frozen token embeddings and
waveform and image encoders. It mixes up to 32 question tokens with visual
patches and time-weighted audio bins. The decoder still receives the full
question. Four learned queries per time point compress the media to at most
64 decoder positions. Audio-only rows use four time points. Decoding allocates
a per-request key/value cache once up to the requested answer budget.
This trades some upfront allocation and spatial detail for fewer copies and
shorter media prefixes. Compare quality on small objects before deployment.

Use a prepared corpus, matching instruction checkpoint and paired JSON lines.
Images are ordered and resized to 128px. Supply up to 16 frames and/or 0.1–10
seconds of mono 16 kHz 16-bit PCM WAV. Paths are relative to the rows file.
Use increasing frame times in seconds from the start of the audio. Omit
timestamps for uniformly spaced samples. The adapter uses the clip as a whole,
so it can see future frames within that clip.

```json
{"frames":["start.png","end.png"],"frame_seconds":[0.1,1.8],"audio":"bell.wav","question":"What happened after the bell?","answer":"The gate opened."}
```

```sh
python multimodal.py --data DATA --base SFT_CHECKPOINT --rows pairs.jsonl --adapter timeline.pt --train --timeline
python multimodal.py --data DATA --base SFT_CHECKPOINT --rows questions.jsonl --adapter timeline.pt
```

Inference detects the adapter version. Older adapters keep their original
layout. Start with a small profile. The 8B profile needs explicit
`--allow-8b` and enough memory for the full decoder and training activations.
This is a clip-based training and inference path. Browser live chat continues
to use separate speech and visual models. It estimates the location and shift
of changed pixels on its existing 32×18 preview. Camera motion can confuse it.
Stopping video discards this temporary motion state.

## Object tracking

To track foreground regions, set `"track_regions":true` and supply
`frame_seconds`. The first frame must be an empty fixed-camera background.
The tracker groups nearby changed cells in subsequent frames. For labeled
objects, supply a detection list per frame instead. Each box contains
normalized center x, center y, width and height, with y increasing downward.

```json
{"frames":["a.png","b.png"],"frame_seconds":[0,0.5],"clip_start":12,"detections":[[{"label":"cup","box":[0.3,0.4,0.1,0.2]}],[{"label":"cup","box":[0.4,0.4,0.1,0.2]}]],"question":"Where did the cup move?"}
```

Row-local tracking is the default. Add `--scene-state runs/desk.sqlite` at
inference for continuity across clips. Create the parent directory first.
Use strictly increasing absolute times (clip_start + frame_seconds) and
a separate database per scene. After decoding, the latest snapshot replaces
the previous one unless another writer has changed it. The database contains
labels, positions, velocities, timestamps and IDs. It stores no pixels,
audio or questions. Use private storage and avoid identifying labels.

For independent tracking, run `python world.py observations.jsonl --state desk.sqlite`
with rows such as `{"at":1,"detections":[{"label":"cup","box":[0.3,0.4,0.1,0.2]}]}`.
The command prints events and summaries. Matching uses label, predicted
center and size. Each track can match only once per frame. Missing tracks
expire after five seconds of observation time. IDs can swap at crossings.
This is short-term motion tracking. It does not identify people, recover
3D geometry or infer unseen events.

## Planning and self-correction

**Tasks** enables planning by default for inspect, edit and computer modes.
Team mode retains its existing specialist planner. Use `--plan` with
`agents.py` or `"plan":true` on the personal agent endpoint.
A tentative plan can be dropped to preserve context. A failed call blocks
the remainder of its batch. With two or more steps left, the agent can
revise its plan once. Failures and changes without a subsequent successful
read trigger a tool-free final review. Reviews are model judgments.
A read can be unrelated to the change. Keep explicit checks for important
outcomes. Tool permissions, cancellation and the stop file still apply.

## Recovering workflows

```sh
python cli.py workflow flow.json --input repo=owner/name --checkpoint runs/brief.json
```

Repeat the same command to resume. Use a private local directory because
checkpoint JSON can contain tool outputs. Each checkpoint has a single-writer
lock and is replaced atomically. The workflow definition, input values and
tool schemas and risk flags must match. Older unversioned checkpoints are
rejected. Review old actions before starting a new run. The fingerprint
cannot detect changes to tool implementations, accounts or external state.

Independent read-only waves can run concurrently. Only temporary connection
and timeout failures on read tools retry, up to three times when configured.
Each retry checks permission. Failed dependencies block downstream steps.
Non-read calls and agent prompts record a pending state before execution.
An interruption or uncertain outcome blocks replay. This protection requires
a checkpoint and does not cover ordinary interactive agent sessions.

After checking the external outcome, a trusted Python host can pass
`reconcile(step_id, record)` as a keyword callback to `Workflow.run`.
Return `("completed", "observed result")` for a confirmed effect or
`("not_run", "")` only after confirming no effect. The latter permits
another attempt under normal permissions. Return None for any uncertainty.
The model and workflow JSON cannot supply this callback.

## Deferred checks

Run `python -m unittest test_timeline test_media_efficiency test_continuity test_workflows_and_github test_improvements test_agents`
in the project environment. Compare decode time, peak memory, temporal
ordering and small-object accuracy using identical clips. Exercise denied
actions, termination during a write, changed inputs, and resumed checkpoints
in a disposable workspace before using real accounts.
