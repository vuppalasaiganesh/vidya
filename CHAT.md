# Local Vidya chat

Source only, awaiting compilation and tests. A trained, instruction-tuned
Vidya bundle is required for real conversations. No model or service starts
by cloning the repository.

## Run later on macOS or Linux

Use Python 3.11 or 3.12, a C++17 compiler and Make. Follow the
[training](ENGINE.md) and [instruction tuning and export](WORKFLOWS.md)
guides first. Export an SFT checkpoint as int4 or int8. The chat engine
checks the vidya-dialogue-v1 template and rejects base-only checkpoints.
Use trusted bundles and build the native library from reviewed source.

```sh
python -m pip install -r requirements-engine.txt
make
python -m unittest -v test_engine test_workflows test_inference
python chat.py /shared/vidya/exports/vidya-pilot-int4 --threads 4
```

Open http://127.0.0.1:8766 in a browser on the same machine. Use Enter to
send or Shift+Enter for a newline. Temperature zero chooses the highest
scoring token. Stop requests cancellation between decoding steps or prompt
chunks. The browser retains partial text when stopped. New chat or reload
clears the display. History reopens saved chats in this browser. Ctrl+C stops the server.

The UI uses local HTML, CSS and JavaScript. [Explicit web commands](EXTRAS.md) require --web and send queries or page requests online. No remote scripts, analytics,
inference provider, account or API key are required. Notes and imported documents persist in the
[local library](LIBRARY.md). Browser extensions, clipboard history and other
software on your device remain outside its control. The loopback server
has no authentication. Keep it private and do not expose it to a network.
One generation runs at a time. Concurrent requests receive HTTP 429.

## Use Vidya from another app

An API is the interface an app uses to send messages and receive a reply.
Vidya implements a small text-only subset of the
[Chat Completions protocol](https://platform.openai.com/docs/api-reference/chat/create).
The local base URL is http://127.0.0.1:8766/v1. Set it explicitly in clients
that support custom endpoints. Use a placeholder such as local only if
a client requires a key. Never supply real provider credentials.

GET /v1/models lists the loaded model. Use vidya-pilot for pilot exports
or vidya-8b for full exports. POST /v1/chat/completions accepts model,
messages, temperature, max_tokens and stream. For a full bundle use

```sh
curl http://127.0.0.1:8766/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"vidya-8b","messages":[{"role":"user","content":"What is a compiler?"}],"temperature":0,"max_tokens":128,"stream":false}'
```

A non-streaming response contains choices[0].message.content. Streaming sends
server-sent events with choices[0].delta.content and a final [DONE]. The
browser uses a separate POST /cancel with the stream ID. An optional system
message can precede alternating user and assistant turns. Send full history
ending in a user turn. Requests may contain up to 128 KiB of JSON.
The server clips the response budget to available context and rejects a
full prompt. It does not silently discard history. [Voice and image controls](MEDIA.md) use separate local routes. Standard external tool schemas, image and audio attachments in chat messages,
the Responses API and other optional OpenAI fields are unsupported.

## Runtime design and limits

- The C++ CPU kernel consumes native packed group-64 weights for each
  projection, including the tied output head. INT4 uses low nibble first
  with offset eight. INT8 uses signed bytes. Dot products use FP32
  activations and accumulation, with one scale per group. These are
  weight-only operations. GPU execution uses PyTorch as described in [device options](DEVICES.md).
- The Python wrapper validates dimensions, dispatches disjoint rows to
  native worker threads and decodes only selected input embedding rows.
  Model matrices remain packed. The existing export.load_bundle function
  remains the separate dense reference implementation.
- Each request owns a fresh grouped-query key/value cache. Prompt chunks
  contain up to 32 tokens and use absolute causal masking. Single-token
  decoding reuses cached positions. The full profile has 2,048 tokens of
  shared context and allocates about 512 MiB for the FP32 cache alone.
  Budget additional memory for packed weights, runtime and temporaries.
  No speed or memory claims have been measured.
- Before scaling up, run the CPU comparison tests, try short pilot
  conversations and verify streaming, cancellation, full-context behavior
  and peak memory. A passing numerical test alone cannot establish chat
  quality. That depends on the trained weights and instruction data.

## Unified assistant

See [live conversations and adaptive reasoning](LIVE.md) for microphone interruptions, camera changes, context fitting and chat branches.

Use the mode selector above the message field. Chat sends a normal message.
Other modes open an editable prompt in Studio, Tasks or the image tools.
Continue transfers only the current draft. You still start the operation
in the selected panel. Chat settings contains memory, document search,
corrections, tools, model review and browser history preferences.

| Mode | Optional server configuration |
| --- | --- |
| Chat, Write a document | Use the local bundle. Some exports need document dependencies. |
| Deep research | --web sends queries online when you start the search |
| Inspect code, Edit code, Software team | --workspace PROJECT |
| Control an app | --computer and the intended --allow-app entries |
| Ask about an image, Live view | --vision-model DIR |
| Create an image | --art-model DIR |

Setup indicators reflect server configuration. They do not check model
quality or hardware support. Dictation uses --speech-model. Camera, screen
and microphone capture require separate user actions. Add draft to chat
or Add answer to chat copies text into the composer for review. Treat web
and tool output as untrusted. Check the text for private data and embedded
instructions before sending it. A long report may exceed the chat context.

## Check evidence

Enabled by default in the browser. Expand the note under a completed
answer to inspect warnings, then compare with Context supplied. History
preserves the original checks when Save chat is on. Studio checks its
original research draft before appending the bibliography. Later edits
do not update those checks.

The local checker compares claims with the supplied excerpts. It checks
numbered references, missing figures, quotations, links, wording overlap
and possible differences in negation. It excludes model review text.
With no evidence it reports that gap. With no citation it can compare
against the available excerpts but cannot attribute the claim to one.
Numbers can refer to the wrong entity. Paraphrases, calculations and
non-English text can trigger false alarms. Sources themselves can be
wrong. These warnings do not establish truth or prevent a reply.

The checker skips headings and fenced code, examines up to 32,000
characters and 100 passages, and shows at most 12 warnings. It runs after
generation with no new searches or model passes. Model review remains
a separate option. For the local API send `"vidya":{"audit":true,"documents":true}`
in the chat body to request document retrieval and evidence checks.
Look for `vidya_audit` at the top level or in a stream event before the
finish event. Scoped keys exclude personal extensions. Cancelled responses
and tool calls may have no report.

Deferred checks on the new laptop include
`python -m unittest test_grounding test_integrations test_library test_studio`.
For a manual check, import a note as a document, ask about one of its
numbers and inspect the excerpt and warnings. Reopen the saved chat.
Try transferring a draft to Studio and back without starting a search.

## Conversation assistance

Open **Chat settings** in browser chat. These controls work with an existing
local model bundle. They do not change weights or increase its context window.

- **Fit conversation to context** and **Prioritize pins and related turns**
  start enabled. Click **Pin exchange** under a question to prioritize it and
  its answer. Pins stay with the chat if saving is on. The browser packs
  pins first, then recent pairs within a 235,000-byte history budget. The
  server keeps system instructions and the new question, then fits up to
  32 pins, the last exchange and relevant earlier exchanges. Rare shared
  terms count more, with extra weight for user wording. Ties favor recency.
  Selected pairs stay in order. Oversized pairs are skipped and the status
  reports omissions. Turn off prioritization for a recent suffix only.
  The selector uses only this conversation. Library and memory remain separate.
- **Verify calculations, dates and figures** starts enabled. Expand the
  independent checks below a reply or a Studio research report. Exact
  fractions check single operations like `3 × 4 = 13` and numeric replies
  to simple arithmetic questions. The calendar checks weekday names next to
  ISO dates. Attribution looks for all figures and matching words in one
  cited passage. These checks run locally without a second model or network
  request. They can miss mistakes, flag rounding or multi-source summaries,
  and cannot determine whether a source is truthful. The verifier inspects
  up to 32,000 characters, 32 excerpts of 8,000 characters and 80 checks.
  The report shows up to 12 findings with warnings first. Zero checks means
  no assessment. Research reports always include this check.
- **Suggest follow-ups** starts off. When enabled, rules rank editable
  drafts using up to four retained user questions, the reply, warnings
  and response cutoffs. Click a suggestion to fill the composer or dismiss
  it. Suggestions never run tools or send messages. Draft choices are
  ephemeral and drawn from fixed text.

### Personal chat API

For a plain conversation with at least one completed exchange, add this
field to the request body for `/v1/chat/completions`.

```json
{"vidya":{"trim":true,"smart":true,"pins":[0],"verify":true,"predict":true}}
```

Pins are zero-based exchange indices in submitted history, excluding the
system message. Omit pins for a first turn. Smart fitting requires trimming
and excludes tool definitions and tool turns. Scoped keys exclude all
personal extensions. These options default off for API clients.

Read `vidya_context` in the first stream event or the JSON response.
`selected_tokens` counts the selected chat before evidence or reasoning.
`recalled` counts exchanges outside an equal-size recent suffix.
`missed_pins` lists submitted pins that could not fit. Look for
`vidya_verification` and `vidya_suggestions` after visible text in a
stream or at the top level in JSON. Tool calls and cancelled replies skip
these post-processing steps.

### Deferred checks

Run `python -m unittest test_conversation test_integrations test_live_session`
in the project environment. In the browser, pin an older turn, resume the
saved chat and check that the pin survives. Try a long conversation with
and without prioritization. Confirm that dismissing a draft sends nothing,
and that selecting one asks before replacing existing text.
