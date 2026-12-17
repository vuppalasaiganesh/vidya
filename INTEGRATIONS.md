# Integrations: function calling, OpenAI clients, embeddings and MCP

Tested with a scripted engine and the official OpenAI Python SDK. Not yet
tested with trained weights. How often the model calls the right tool
depends on instruction tuning with tool examples (see below).

## Use any OpenAI client

Start the server as in [chat setup](CHAT.md), then point a client at it.

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8766/v1", api_key="local")  # key is ignored
client.chat.completions.create(model="vidya-8b", messages=[{"role": "user", "content": "Hi"}])
```

| Route | Supported |
|---|---|
| GET /v1/models | Model id, precision, device, context |
| POST /v1/chat/completions | messages, tools, tool_choice, parallel_tool_calls, stream, stream_options.include_usage, temperature, top_p, seed, stop (up to 4), max_tokens / max_completion_tokens, response_format text or json_object, user. n must be 1; penalties must be 0 |
| POST /v1/embeddings | input as a string or up to 64 strings, encoding_format float or base64 |
| POST /library/search | query, kind (document or memory), limit 1–8 |

Unsupported options are rejected by name rather than silently ignored.
The server is loopback-only and unauthenticated. Anything on this computer can call it.

## Function calling

Send OpenAI `tools`. Vidya answers either with text or with
`finish_reason: "tool_calls"` and `message.tool_calls`. Run the tool in your
application, append a `tool` message with the matching `tool_call_id`, and ask
again. Streaming sends text deltas, then one `tool_calls` delta at the end.
Partial `<tool_call>` markup is never streamed as text.

* `tool_choice: "auto"` (default) lets the model decide.
* `"required"` and `{"type":"function","function":{"name":...}}` prefill the
  start of the call, so even a weak model is steered into the call format.
* `"none"` hides the tools.

Calls are checked against each tool's JSON Schema (type, required, enum,
properties, additionalProperties false, items). Invalid calls are dropped and
reported in `vidya_tool_errors` so your client can retry. Vidya never runs
external tools itself. Built-in tools and the `vidya` options from
[the library guide](LIBRARY.md) still work and can be combined with `tools`.

`response_format: {"type":"json_object"}` starts the reply with `{`. Parse
and validate the result in your application.

## Template and training data

Fine-tuning and inference share [dialogue.py](dialogue.py), so training rows
and live prompts are rendered byte for byte the same way. Conversations
without tools render exactly as before. With tools:

* the tool list (JSON specs and a short instruction) is appended to the system turn;
* each assistant call renders as `<tool_call>{"name":...,"arguments":{...}}</tool_call>` on its own line;
* each result renders as a `tool` turn containing `{"name":...,"content":...}`.

To teach tool use, add rows to the SFT JSONL with an optional `tools` field:

```json
{"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","required":["city"],"properties":{"city":{"type":"string"}}}}}],
 "messages":[{"role":"user","content":"Weather in Pune?"},
  {"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Pune\"}"}}]},
  {"role":"tool","tool_call_id":"c1","content":"31 C, clear"},
  {"role":"assistant","content":"It is 31 C and clear in Pune."}]}
```

Assistant turns are training targets, including their tool calls. Tool results are not.
Also include rows where tools are offered but not needed, so the model learns when to answer directly.

## Model Context Protocol server

[mcp_server.py](mcp_server.py) lets Claude Code, Claude Desktop or any MCP
client use Vidya and your private library. It uses only the standard library
and forwards to the running chat server, so the model is loaded once.

```sh
python chat.py /path/to/vidya-int4 --semantic        # terminal 1
claude mcp add vidya -- python /path/to/vidya/mcp_server.py --port 8766
```

For Claude Desktop add to `claude_desktop_config.json`:

```json
{"mcpServers": {"vidya": {"command": "python", "args": ["/path/to/vidya/mcp_server.py", "--port", "8766"]}}}
```

| Tool | Effect |
|---|---|
| vidya_chat | Ask Vidya, optionally grounded in notes and documents, with sources |
| vidya_search_library | Full-text passages from imported documents or notes |
| vidya_list_library | Titles, kinds and notes in the library |
| vidya_status | Loaded model, precision, device and context |

All four are read-only. No MCP tool saves, edits or deletes library items.
The MCP client sends your library text to whichever model it uses. For
Claude, that includes Anthropic's API.

## Checks

```sh
python -m unittest -v test_integrations
```

The checks cover template rendering, training labels, ordering rules, schema
validation, streaming hold-back, stop sequences, forced calls, embeddings,
library search and a full MCP session against a live server.
