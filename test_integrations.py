"""Checks for function calling, API options, embeddings, library search and MCP.

A scripted engine stands in for trained weights, so these verify plumbing and
formats, not how well a trained model chooses tools.
"""
import io
import json
import tempfile
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
import unittest
import unittest.mock
import urllib.error
import urllib.request

import numpy as np
import torch

from chat import Handler, request_args
from dialogue import Holdback, parse_calls, turns
from finetune import encode
from inference import Engine, prompt_ids
from knowledge import Library
import mcp_server
from test_workflows import ByteTokenizer

WEATHER = [dict(type="function", function=dict(
    name="get_weather", description="Current weather",
    parameters=dict(type="object", required=["city"], additionalProperties=False,
                    properties=dict(city=dict(type="string"),
                                    unit=dict(type="string", enum=["c", "f"])))))]
CALL = dict(id="call_1", type="function", function=dict(name="get_weather", arguments='{"city":"Pune"}'))


class FakeEngine:
    name = "vidya-pilot"
    mode = "int4"
    device = torch.device("cpu")

    def __init__(self):
        self.tok = ByteTokenizer()
        self.cfg = SimpleNamespace(context=4096)
        self.script = ["Hello"]
        self.seen = []

    def generate(self, ids, maximum, temperature, cancelled, top_p=1.0, seed=None):
        self.seen.append(dict(ids=ids, top_p=top_p, seed=seed))
        pieces = self.script[:maximum]
        for i, piece in enumerate(pieces):
            yield piece, ("stop" if i + 1 == len(pieces) else None)

    def vector(self, text):
        v = np.zeros(8, dtype="<f4")
        v[len(text) % 8] = 1
        return v


class TemplateChecks(unittest.TestCase):
    def test_plain_format_unchanged(self):
        tok = ByteTokenizer()
        messages = [dict(role="system", content="Be brief"), dict(role="user", content="Hi")]
        self.assertEqual(prompt_ids(messages, tok),
                         [*b"system\n", *b"Be brief", 256, *b"user\n", *b"Hi", 256, *b"assistant\n"])

    def test_tool_round_trip_and_training_labels(self):
        conversation = [dict(role="user", content="Weather in Pune?"),
                        dict(role="assistant", content=None, tool_calls=[CALL]),
                        dict(role="tool", tool_call_id="call_1", content="31 C, clear"),
                        dict(role="assistant", content="It is 31 C and clear in Pune.")]
        segments = turns(conversation, WEATHER)
        self.assertEqual([r for r, _ in segments], ["system", "user", "assistant", "tool", "assistant"])
        self.assertIn('"name":"get_weather"', segments[0][1])
        self.assertEqual(segments[2][1], '<tool_call>{"name":"get_weather","arguments":{"city":"Pune"}}</tool_call>')
        self.assertEqual(json.loads(segments[3][1]), dict(name="get_weather", content="31 C, clear"))
        row, prompts = encode(conversation, ByteTokenizer(), 4096, WEATHER)
        target = bytes(t for t in row[1].tolist() if 0 <= t < 256).decode()
        self.assertIn("<tool_call>", target)
        self.assertIn("It is 31 C", target)
        self.assertNotIn("31 C, clear", target)  # tool output is context, not a target
        self.assertEqual(len(prompts), 1)
        # A prompt may end on tool results; the assistant answers next.
        prompt_ids(conversation[:3], ByteTokenizer(), WEATHER)

    def test_ordering_rules(self):
        bad = [
            [dict(role="user", content="x"), dict(role="tool", tool_call_id="call_1", content="y")],
            [dict(role="user", content="x"), dict(role="assistant", content=None, tool_calls=[CALL]),
             dict(role="user", content="skip the result")],
        ]
        for messages in bad:
            with self.assertRaises(ValueError):
                prompt_ids(messages, ByteTokenizer(), WEATHER)
        with self.assertRaises(ValueError):
            prompt_ids([dict(role="user", content="x")], ByteTokenizer(),
                       [dict(type="function", function=dict(name="bad name"))])

    def test_parse_calls(self):
        text = ('Checking.\n<tool_call>{"name":"get_weather","arguments":{"city":"Pune","unit":"c"}}</tool_call>'
                '<tool_call>{"name":"get_weather","arguments":{"unit":"k"}}</tool_call>'
                '<tool_call>{"name":"rm","arguments":{}}</tool_call><tool_call>{"name":')
        content, calls, errors = parse_calls(text, turns_specs())
        self.assertEqual(content, "Checking.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), dict(city="Pune", unit="c"))
        self.assertEqual(len(errors), 3)

    def test_holdback(self):
        hold = Holdback(["END"], tools=True)
        out = "".join(hold.feed(p) for p in ["Hi <to", "ol_call>{}", "</tool_call>"]) + hold.flush()
        self.assertEqual(out, "Hi ")
        hold = Holdback(["END"])
        out = "".join(hold.feed(p) for p in ["abc E", "N", "D tail"]) + hold.flush()
        self.assertEqual(out, "abc ")
        self.assertTrue(hold.stopped)
        hold = Holdback(["END"])
        self.assertEqual("".join(hold.feed(p) for p in ["a E", "x"]) + hold.flush(), "a Ex")

    def test_top_p_and_seed(self):
        logits = torch.tensor([5.0, 4.0, -10.0, -10.0])
        picks = {Engine.pick(logits, 1.0, 0.5, torch.Generator().manual_seed(s)) for s in range(30)}
        self.assertEqual(picks, {0})
        a = [Engine.pick(logits, 1.0, 1.0, torch.Generator().manual_seed(7)) for _ in range(3)]
        self.assertEqual(len(set(a)), 1)


def turns_specs():
    from dialogue import tool_specs
    return tool_specs(WEATHER)


class RequestChecks(unittest.TestCase):
    def test_options(self):
        engine = FakeEngine()
        base = dict(model=engine.name, messages=[dict(role="user", content="Hi")])
        *_, extra = request_args(dict(base, tools=WEATHER, tool_choice=dict(
            type="function", function=dict(name="get_weather")), stop="###", top_p=0.9, seed=3), engine)
        self.assertTrue(extra["prefill"].startswith('<tool_call>{"name":"get_weather"'))
        self.assertEqual(extra["stops"], ["###"])
        self.assertEqual(request_args(dict(base, response_format=dict(type="json_object")), engine)[4]["prefill"], "{")
        self.assertEqual(request_args(dict(base, tools=WEATHER, tool_choice="none"), engine)[4]["specs"], [])
        for bad in (dict(n=2), dict(top_p=0), dict(stop=["a"]*5), dict(tool_choice="required"),
                    dict(tools=WEATHER, tool_choice=dict(type="function", function=dict(name="x"))),
                    dict(frequency_penalty=0.5), dict(logprobs=True)):
            with self.assertRaises(ValueError):
                request_args(dict(base, **bad), engine)


class ServerChecks(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.engine = FakeEngine()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.engine, self.server.lock, self.server.active = self.engine, threading.Lock(), {}
        self.server.library = Library(folder.name)
        self.server.online = False
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def post(self, path, body, raw=False):
        req = urllib.request.Request(self.base + path, json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as res:
            data = res.read()
        return data.decode() if raw else json.loads(data)

    def chat(self, **kw):
        return dict(model=self.engine.name, messages=[dict(role="user", content="Weather in Pune?")], **kw)

    def test_claim_warnings_match_stream_and_json(self):
        self.server.library.save("document", "Weather", "Pune recorded 25 degrees.")
        self.engine.script = ["Pune recorded 35 degrees [1]."]
        body = self.chat(vidya=dict(documents=True, audit=True))
        path = "/v1/chat/completions"
        report = self.post(path, body)["vidya_audit"]
        self.assertEqual(report["flagged"], 1)
        raw = self.post(path, dict(body, stream=True), raw=True)
        events = [json.loads(line[6:]) for line in raw.split("\n\n") if line.startswith("data: {")]
        self.assertEqual([x["vidya_audit"] for x in events if "vidya_audit" in x], [report])
        self.assertNotIn("vidya_audit", self.post(path, self.chat()))

    def test_context_verification_and_suggestions(self):
        path = "/v1/chat/completions"
        self.engine.script = ["<think>2+2=8</think>6 * 7 = 40"]
        settings = dict(smart=True, trim=True, verify=True, predict=True, pins=[0])
        body = self.chat(vidya=settings)
        body["messages"][:0] = [dict(role="user", content="First"), dict(role="assistant", content="Hi")]
        reply = self.post(path, body)
        self.assertEqual(reply["vidya_context"]["kept"], 1)
        self.assertEqual(reply["vidya_verification"]["checked"], 1)
        self.assertEqual(reply["vidya_verification"]["flagged"], 1)
        self.assertEqual(reply["vidya_suggestions"][0]["title"], "Resolve warnings")
        raw = self.post(path, dict(body, stream=True), raw=True)
        chunks = [json.loads(s[6:]) for s in raw.split("\n\n") if s.startswith("data: {")]
        plain = self.post(path, self.chat())
        for key in ("vidya_verification", "vidya_context", "vidya_suggestions"):
            self.assertEqual([c[key] for c in chunks if key in c], [reply[key]])
            self.assertNotIn(key, plain)
        for invalid in (dict(predict=1), dict(verify="true"), dict(smart=True),
                        dict(trim=True, smart=True, pins=[False])):
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.post(path, self.chat(vidya=invalid))
            self.assertEqual(error.exception.code, 400)

    def test_exact_answers_skip_generation(self):
        body = self.chat(vidya={"effort":"auto"})
        body["messages"][0]["content"] = "/solve 2*x=5"
        response = self.post("/v1/chat/completions", body)
        self.assertIn("5/2", response["choices"][0]["message"]["content"])
        body["messages"][0]["content"] = "/prove a | b |- a"
        raw = self.post("/v1/chat/completions", dict(body, stream=True), raw=True)
        self.assertIn("Counterexample", raw)
        self.assertFalse(self.engine.seen)

    def test_project_binding(self):
        from projects import Project
        project = self.server.project = Project("demo", self.server.library.path.parent)
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.post("/v1/chat/completions", self.chat())
        self.assertEqual(error.exception.code, 409)
        request = urllib.request.Request(self.base + "/v1/chat/completions",
            json.dumps(self.chat()).encode(), headers={"Content-Type": "application/json",
                                                       "X-Vidya-Project": project.key})
        with urllib.request.urlopen(request) as reply:
            self.assertEqual(json.load(reply)["choices"][0]["message"]["content"], "Hello")

    def test_live_isolation(self):
        self.engine.script = ["<think>private draft</think>Visible reply."]
        with unittest.mock.patch("live_session.STOP_FILE") as stop:
            stop.exists.return_value = False
            output = self.post("/live/reply", dict(question="/web example"), raw=True)
        records = [json.loads(line) for line in output.splitlines()]
        self.assertEqual("".join(row.get("text", "") for row in records), "Visible reply.")
        self.assertTrue(records[-1]["done"])
        self.assertFalse(self.server.active)
        self.assertFalse(self.server.lock.locked())

    def test_automatic_approval_requires_server_grant(self):
        self.server.workspace = "."
        with self.assertRaises(urllib.error.HTTPError) as denied:
            self.post("/agents/run", dict(mode="code", task="Edit file", auto=["write"]))
        self.assertEqual(denied.exception.code, 403)

    def test_adaptive_report(self):
        result = self.post("/v1/chat/completions", self.chat(vidya=dict(effort="deep")))
        self.assertEqual(result["vidya_effort"]["passes"], 2)
        self.assertEqual(result["choices"][0]["message"]["content"], "Hello")

    def test_tool_call_response(self):
        self.engine.script = ['<tool_call>{"name":"get_weather",', '"arguments":{"city":"Pune"}}</tool_call>']
        out = self.post("/v1/chat/completions", self.chat(tools=WEATHER))
        choice = out["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertIsNone(choice["message"]["content"])
        self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "get_weather")

    def test_forced_call_stream_and_usage(self):
        self.engine.script = ['{"city":"Pune"}}</tool_call>']
        raw = self.post("/v1/chat/completions", self.chat(
            tools=WEATHER, stream=True, stream_options=dict(include_usage=True), seed=5, top_p=0.8,
            tool_choice=dict(type="function", function=dict(name="get_weather"))), raw=True)
        events = [json.loads(line[6:]) for line in raw.split("\n\n") if line.startswith("data: {")]
        self.assertTrue(raw.rstrip().endswith("[DONE]"))
        self.assertFalse(any(e["choices"] and e["choices"][0]["delta"].get("content") for e in events))
        calls = [e["choices"][0]["delta"]["tool_calls"] for e in events if e["choices"] and "tool_calls" in e["choices"][0]["delta"]]
        self.assertEqual(json.loads(calls[0][0]["function"]["arguments"]), dict(city="Pune"))
        self.assertEqual(events[-2]["choices"][0]["finish_reason"], "tool_calls")
        self.assertIn("usage", events[-1])
        self.assertEqual((self.engine.seen[-1]["seed"], self.engine.seen[-1]["top_p"]), (5, 0.8))

    def test_stop_and_tool_result_turn(self):
        self.engine.script = ["Sunny", " today###", " and more"]
        out = self.post("/v1/chat/completions", dict(model=self.engine.name, stop=["###"], tools=WEATHER, messages=[
            dict(role="user", content="Weather?"), dict(role="assistant", content=None, tool_calls=[CALL]),
            dict(role="tool", tool_call_id="call_1", content="sunny")]))
        self.assertEqual(out["choices"][0]["message"]["content"], "Sunny today")
        self.assertEqual(out["choices"][0]["finish_reason"], "stop")

    def test_embeddings_and_search_and_mcp(self):
        out = self.post("/v1/embeddings", dict(model=self.engine.name, input=["a", "abc"]))
        self.assertEqual([len(d["embedding"]) for d in out["data"]], [8, 8])
        b64 = self.post("/v1/embeddings", dict(model=self.engine.name, input="a", encoding_format="base64"))
        self.assertEqual(len(b64["data"][0]["embedding"]), 44)
        self.server.library.save("document", "Agenda", "The solstice meeting is on Friday.")
        hits = self.post("/library/search", dict(query="solstice"))["results"]
        self.assertEqual(hits[0]["title"], "Agenda")

        # MCP over a fake stdio pipe against the live server.
        self.server.engine.script = ["Friday."]
        bridge = mcp_server.Bridge(self.server.server_port, timeout=10)
        lines = [dict(jsonrpc="2.0", id=1, method="initialize", params=dict(protocolVersion="2025-06-18")),
                 dict(jsonrpc="2.0", method="notifications/initialized"),
                 dict(jsonrpc="2.0", id=2, method="tools/list"),
                 dict(jsonrpc="2.0", id=3, method="tools/call", params=dict(
                     name="vidya_search_library", arguments=dict(query="solstice"))),
                 dict(jsonrpc="2.0", id=4, method="tools/call", params=dict(
                     name="vidya_chat", arguments=dict(prompt="When is the meeting?", documents=True))),
                 dict(jsonrpc="2.0", id=5, method="tools/call", params=dict(
                     name="vidya_chat", arguments=dict(prompt="x", max_tokens=0))),
                 dict(jsonrpc="2.0", id=6, method="nope")]
        out = io.StringIO()
        mcp_server.serve(bridge, io.StringIO("\n".join(map(json.dumps, lines)) + "\nnot json\n"), out)
        replies = [json.loads(l) for l in out.getvalue().splitlines()]
        self.assertEqual([r.get("id") for r in replies], [1, 2, 3, 4, 5, 6, None])
        self.assertEqual(replies[0]["result"]["protocolVersion"], "2025-06-18")
        self.assertEqual(len(replies[1]["result"]["tools"]), 5)
        self.assertIn("Agenda", replies[2]["result"]["content"][0]["text"])
        answer = replies[3]["result"]
        self.assertFalse(answer["isError"])
        self.assertIn("Friday.", answer["content"][0]["text"])
        self.assertIn("Sources:", answer["content"][0]["text"])
        self.assertTrue(replies[4]["result"]["isError"])
        self.assertEqual(replies[5]["error"]["code"], -32601)
        self.assertEqual(replies[6]["error"]["code"], -32700)


    def test_health_auth_json_schema_and_mcp_write(self):
        # /health endpoint works
        with urllib.request.urlopen(self.base + "/health") as res:
            health = json.loads(res.read())
        self.assertTrue(health["ok"])
        self.assertEqual(health["model"], self.engine.name)

        # response_format json_schema validates structured outputs
        schema_fmt = dict(type="json_schema", json_schema=dict(
            name="city_temp",
            schema=dict(type="object", required=["city", "temp"], additionalProperties=False,
                        properties=dict(city=dict(type="string"), temp=dict(type="integer")))))
        self.engine.script = ['"city":"Pune","temp":31}']
        good = self.post("/v1/chat/completions", self.chat(response_format=schema_fmt))
        self.assertNotIn("vidya_schema_error", good)
        self.assertEqual(json.loads(good["choices"][0]["message"]["content"]), dict(city="Pune", temp=31))

        self.engine.script = ['"city":"Pune","temp":"warm"}']
        bad = self.post("/v1/chat/completions", self.chat(response_format=schema_fmt))
        self.assertIn("vidya_schema_error", bad)

        # Optional Bearer token authentication on server + MCP opt-in write mode
        self.server.api_key = "vidya-secret-token"
        self.addCleanup(lambda: setattr(self.server, "api_key", None))
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(self.base + "/v1/models")
        self.assertEqual(ctx.exception.code, 401)

        bridge = mcp_server.Bridge(self.server.server_port, timeout=10, token="vidya-secret-token", allow_write=True)
        lines = [
            dict(jsonrpc="2.0", id=1, method="tools/list"),
            dict(jsonrpc="2.0", id=2, method="tools/call", params=dict(
                name="vidya_save_note", arguments=dict(title="Release", text="All tests green."))),
            dict(jsonrpc="2.0", id=3, method="tools/call", params=dict(name="vidya_health", arguments={})),
        ]
        out = io.StringIO()
        mcp_server.serve(bridge, io.StringIO("\n".join(map(json.dumps, lines)) + "\n"), out)
        replies = [json.loads(l) for l in out.getvalue().splitlines()]
        self.assertEqual(len(replies[0]["result"]["tools"]), 7)
        self.assertFalse(replies[1]["result"]["isError"])
        self.assertIn("Saved note", replies[1]["result"]["content"][0]["text"])
        self.assertIn('"ok": true', replies[2]["result"]["content"][0]["text"])

if __name__ == "__main__":
    unittest.main()
