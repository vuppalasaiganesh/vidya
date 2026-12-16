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
