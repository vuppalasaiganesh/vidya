"""vidya-dialogue-v1 rendering shared by instruction tuning and inference.

For Qwen-style bases (a <think> token in the vocabulary) a plain assistant answer opens with an
empty think block; Vidya's own tokenizers are unchanged.

Each turn is `role\\n` + text + `<eos>`. Function calling adds two things
without changing plain conversations:

* Assistant turns that call tools render each call on its own line as
  `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`.
* Results come back as `tool` turns whose text is JSON with name and content.

Tool definitions are appended to the system turn so the model sees them first.
"""
import json
import re
import uuid

OPEN, CLOSE = "<tool_call>", "</tool_call>"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
CALL = re.compile(re.escape(OPEN) + r"(.*?)" + re.escape(CLOSE), re.S)
NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool,
         "object": dict, "array": list, "null": type(None)}


def tool_specs(tools):
    """Validate OpenAI-style function definitions and return compact specs."""
    if tools is None:
        return []
    if not isinstance(tools, list) or not 0 < len(tools) <= 32:
        raise ValueError("Provide between 1 and 32 tools.")
    specs, names = [], set()
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if (not isinstance(fn, dict) or tool.get("type") != "function"
                or set(tool) - {"type", "function"}
                or set(fn) - {"name", "description", "parameters", "strict"}):
            raise ValueError("Each tool must be {type: function, function: {...}}.")
        name = fn.get("name")
        if not isinstance(name, str) or not NAME.match(name) or name in names:
            raise ValueError("Tool names must be unique, 1-64 letters, digits, _ . or -.")
        params = fn.get("parameters", {"type": "object", "properties": {}})
        if not isinstance(params, dict) or params.get("type", "object") != "object":
            raise ValueError(f"Parameters of {name} must be a JSON object schema.")
        description = fn.get("description", "")
        if not isinstance(description, str) or len(description) > 1024:
            raise ValueError(f"Description of {name} must be text up to 1024 characters.")
        names.add(name)
        specs.append(dict(name=name, description=description, parameters=params))
    return specs


def tool_system(specs, choice):
    """System text describing available tools and how to call them."""
    lines = ["You can call these tools. To call one or more, reply only with lines of "
             f'{OPEN}{{"name": "tool_name", "arguments": {{...}}}}{CLOSE}. '
             "Otherwise answer normally. Results arrive in tool turns."]
    lines += [json.dumps(spec, ensure_ascii=False, separators=(",", ":")) for spec in specs]
    if choice == "required":
        lines.append("You must call at least one tool now.")
    elif isinstance(choice, str) and choice not in ("auto", "none"):
        lines.append(f"You must call {choice} now.")
    return "\n".join(lines)


def call_text(calls):
    """Canonical rendering of assistant tool calls."""
    rows = []
    for call in calls:
        fn = call.get("function") if isinstance(call, dict) else None
        if (not isinstance(fn, dict) or call.get("type", "function") != "function"
                or not isinstance(call.get("id"), str) or not isinstance(fn.get("name"), str)):
            raise ValueError("Invalid assistant tool_calls entry.")
        args = fn.get("arguments", "{}")
        try:
            args = json.loads(args) if isinstance(args, str) else args
        except ValueError as exc:
            raise ValueError("Tool call arguments must be a JSON object string.") from exc
        if not isinstance(args, dict):
            raise ValueError("Tool call arguments must be a JSON object.")
        rows.append(OPEN + json.dumps(dict(name=fn["name"], arguments=args),
                                      ensure_ascii=False, separators=(",", ":")) + CLOSE)
    return "\n".join(rows)


def with_reasoning(text, reasoning):
    """Prefix an assistant turn with its step-by-step reasoning in a <think> block.

    Training rows may carry `reasoning` next to `content`; the model then learns
    to think before answering, and inference strips the block (boost.split_thinking).
    """
    if reasoning is None:
        return text
    if not isinstance(reasoning, str) or "<eos>" in reasoning or THINK_CLOSE in reasoning:
        raise ValueError("reasoning must be plain text.")
    reasoning = reasoning.strip()
    return f"{THINK_OPEN}\n{reasoning}\n{THINK_CLOSE}\n\n{text}" if reasoning else text


def turns(messages, tools=None, choice="auto", final="assistant"):
    """Validate a conversation and return (role, text) segments.

    final="assistant" is for training rows that end with the answer;
    final="prompt" is for requests where the assistant speaks next.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("Provide a conversation ending in a user message.")
    specs = tool_specs(tools) if choice != "none" else []
    out, pending, names = [], [], {}
    expected = {"user"}
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError("Invalid message.")
        role, content = msg.get("role"), msg.get("content")
        if role not in expected and not (i == 0 and role == "system"):
            raise ValueError("Use an optional system message, then user turns, assistant turns "
                             "and tool results for each assistant tool call.")
        calls = msg.get("tool_calls") if role == "assistant" else None
        if content is None and calls:
            content = ""
        if not isinstance(content, str) or "<eos>" in content:
            raise ValueError("Each message needs plain text without EOS markers.")
        if role == "tool":
            ident = msg.get("tool_call_id")
            if ident not in pending:
                raise ValueError("Each tool message must answer a pending tool_call_id.")
            pending.remove(ident)
            text = json.dumps(dict(name=names[ident], content=content), ensure_ascii=False)
            expected = {"tool"} if pending else {"assistant"}
        elif role == "assistant" and calls:
            if not isinstance(calls, list) or not 0 < len(calls) <= 16:
                raise ValueError("tool_calls must list 1-16 calls.")
            text = "\n".join(p for p in (content.strip(), call_text(calls)) if p)
            pending = [c["id"] for c in calls]
            if len(set(pending)) != len(pending):
                raise ValueError("Duplicate tool_call_id.")
            names.update({c["id"]: c["function"]["name"] for c in calls})
            expected = {"tool"}
        else:
            text = content.strip()
            if not text:
                raise ValueError("Each message needs plain text without EOS markers.")
            expected = {"system": {"user"}, "user": {"assistant"}, "assistant": {"user"}}[role]
        if role == "assistant":
            text = with_reasoning(text, msg.get("reasoning"))
        out.append([role, text])
    if specs:
        extra = tool_system(specs, choice)
        if out[0][0] == "system":
            out[0][1] += "\n\n" + extra
        else:
            out.insert(0, ["system", extra])
    if final == "assistant":
        if out[-1][0] != "assistant" or pending:
            raise ValueError("Must finish with an assistant turn")
    elif "assistant" not in expected:
        raise ValueError("End the conversation with a user message or tool results.")
    return [tuple(t) for t in out]


# Imported bases have their own end-of-turn markers. Vidya's <eos> starts as a copy of them and,
# with a frozen output layer, keeps scoring exactly the same, so every one must end a reply.
END_MARKERS = ("<eos>", "<|im_end|>", "<|endoftext|>")


def end_ids(tok):
    """Token ids that end a reply: <eos> plus any base-model end markers in the vocabulary."""
    return {i for i in (tok.token_to_id(m) for m in END_MARKERS) if i is not None}


# Qwen-style bases mark an answer given without reasoning by an empty think block. Training every plain
# answer this way, and opening replies with it at chat time, teaches the model when to think: without it a
# small model drafts its answer in a think block and then repeats it.
PLAIN = f"{THINK_OPEN}\n\n{THINK_CLOSE}\n\n"


def thinks(tok):
    """True for tokenizers with <think> as one token (imported Qwen-style bases); False for Vidya's own."""
    return tok.token_to_id(THINK_OPEN) is not None


def reply_ids(tok, think=False):
    """Ids that open an assistant reply: the role header and, for Qwen-style bases, the think block's start.

    think=False opens a plain answer (an empty think block); think=True opens step-by-step reasoning."""
    ids = tok.encode("assistant\n").ids
    if thinks(tok):
        ids += tok.encode(THINK_OPEN + "\n" if think else PLAIN).ids
    return ids


def encode_turns(segments, tok):
    """Token ids for full turns, plus whether each id belongs to an assistant turn."""
    eos = tok.token_to_id("<eos>")
    plain = thinks(tok)
    ids, owners = [], []
    for role, text in segments:
        header = tok.encode(role + "\n").ids
        if plain and role == "assistant" and not text.startswith(THINK_OPEN):
            text = PLAIN + text
        body = tok.encode(text).ids + [eos]
        ids += header + body
        owners += [False] * len(header) + [role == "assistant"] * len(body)
    return ids, owners


def check(value, schema, path="arguments"):
    """Minimal JSON Schema check: type, required, properties, enum, items."""
    if not isinstance(schema, dict):
        return
    kind = schema.get("type")
    kinds = kind if isinstance(kind, list) else [kind] if kind else []
    if kinds and not any(isinstance(value, TYPES.get(k, object))
                         and not (k in ("integer", "number") and isinstance(value, bool))
                         for k in kinds):
        raise ValueError(f"{path} must be {kind}.")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path} must be one of {schema['enum']}.")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                raise ValueError(f"{path}.{key} is required.")
        props = schema.get("properties", {})
        for key, item in value.items():
            if key in props:
                check(item, props[key], f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                raise ValueError(f"{path}.{key} is not allowed.")
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            check(item, schema["items"], f"{path}[{i}]")


def parse_calls(text, specs):
    """Split generated text into (content, tool_calls, errors).

    Calls with unknown names, malformed JSON or schema violations are dropped
    and reported in errors so clients can decide whether to retry.
    """
    by_name = {s["name"]: s for s in specs}
    calls, errors = [], []
    if THINK_CLOSE in text:  # tool calls written while thinking are drafts, not calls
        text = text.split(THINK_CLOSE, 1)[1]
    elif text.lstrip().startswith(THINK_OPEN):
        # Still thinking at the length limit: no answer and no calls yet.
        return "", [], ["the reply ended while still thinking; think more briefly, then act or answer"]
    for raw in CALL.findall(text):
        try:
            obj = json.loads(raw)
            if not isinstance(obj, dict) or obj.get("name") not in by_name:
                raise ValueError("unknown tool")
            args = obj.get("arguments", {})
            if not isinstance(args, dict):
                raise ValueError("arguments must be an object")
            check(args, by_name[obj["name"]]["parameters"])
        except (ValueError, RecursionError) as exc:
            errors.append(f"{raw.strip()[:200]}: {exc}")
            continue
        calls.append(dict(id="call_" + uuid.uuid4().hex[:24], type="function",
                          function=dict(name=obj["name"],
                                        arguments=json.dumps(args, ensure_ascii=False))))
    content = CALL.sub("", text)
    # An unterminated call at the length limit is not content either.
    if OPEN in content:
        tail = content[content.index(OPEN):]
        errors.append(f"{tail.strip()[:200]}: unterminated tool call")
        content = content[:content.index(OPEN)]
    return content.strip(), calls, errors


class Holdback:
    """Stream text while withholding anything that could start a marker.

    Once a tool-call opening or a stop sequence appears, later text is no
    longer streamed. `stopped` reports a stop sequence hit.
    """
    def __init__(self, stops=(), tools=False):
        self.stops = [s for s in stops if s]
        self.tools = tools
        self.markers = self.stops + ([OPEN] if tools else [])
        self.text = ""
        self.sent = 0
        self.stopped = False
        self.calling = False

    def feed(self, piece):
        if self.stopped:
            return ""
        self.text += piece
        cut = len(self.text)
        for stop in self.stops:
            at = self.text.find(stop)
            if at >= 0 and at < cut:
                cut, self.stopped = at, True
        if self.stopped:
            self.text = self.text[:cut]
        if self.tools and OPEN in self.text:
            self.calling = True
            cut = min(cut, self.text.index(OPEN))
        if self.calling or self.stopped:
            return self.emit(cut)
        safe = len(self.text)
        for marker in self.markers:
            for size in range(min(len(marker) - 1, len(self.text)), 0, -1):
                if self.text.endswith(marker[:size]):
                    safe = min(safe, len(self.text) - size)
                    break
        return self.emit(safe)

    def emit(self, upto):
        upto = max(upto, self.sent)
        out = self.text[self.sent:upto]
        self.sent = upto
        return out

    def flush(self):
        if self.calling:
            return ""
        return self.emit(len(self.text))
