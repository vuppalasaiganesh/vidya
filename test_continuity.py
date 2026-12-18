"""Deferred checks for correction reuse, agent recovery and query efficiency."""
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from agents import Policy, Tool, run, schema
from feedback import export, forget, recall, record
from knowledge import Library
from local_tools import enrich, options
from test_workflows import ByteTokenizer


class Continuity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.lib = Library(self.root)
        self.engine = SimpleNamespace(tok=ByteTokenizer(), cfg=SimpleNamespace(context=1024))

    def context(self, **opts):
        messages = [dict(role="user", content="What format?")]
        return enrich(self.engine, self.lib, messages, options(opts), threading.Event())[1]

    def test_recall_and_forget(self):
        record(self.lib, "What format?", "Text")
        record(self.lib, "WHAT   FORMAT?", "Markdown")
        self.assertEqual(self.context(), [])
        self.assertEqual(self.context(corrections=True)[0]["text"], "Markdown")
        self.assertIsNone(recall(self.lib, "What format today?"))
        self.assertTrue(forget(Library(self.root), "what format?"))
        self.assertEqual(self.context(corrections=True), [])

    def test_stable_assignments(self):
        def snapshot(name):
            with patch("tokenizers.Tokenizer", return_value=None) as tokenizer:
                tokenizer.from_file.return_value = ByteTokenizer()
                export(self.lib, self.root/name, "unused", 1024)
            return {json.loads(line)["messages"][0]["content"]: split
                    for split in ("train", "valid")
                    for line in (self.root/name/(split+".jsonl")).read_text().splitlines()}

        for i in range(10):
            record(self.lib, f"Q{i}", "original")
        before = snapshot("first")
        self.assertEqual(list(before.values()).count("valid"), 2)
        for i in range(20):
            record(self.lib, f"Q{i}", "updated")
        after = snapshot("second")
        self.assertTrue(before.items() <= after.items())

    def test_shared_query(self):
        self.lib.save("memory", "Style", "Use bullets")
        self.lib.save("document", "Guide", "Format text")
        encoder = Mock(fingerprint="test")
        encoder.vector.return_value = np.array([1., 0.], dtype="<f4")
        self.lib = Library(self.root, encoder)
        self.lib.reindex()
        encoder.vector.reset_mock()
        self.context(memory=True, documents=True)
        encoder.vector.assert_called_once_with("What format?")


def call(name, ident="1", **args):
    return dict(id=ident, function=dict(name=name, arguments=json.dumps(args)))


class Recovery(unittest.TestCase):
    def test_batch_fails_before_write(self):
        write = Mock()
        brain = Mock()
        brain.complete.return_value = ("", [call("write"), call("write", "2", unknown=True)], [])
        out = run(brain, "s", "g", [Tool("write", "", schema(), write, "write")],
                  Policy(allow=("write",)), steps=1)
        self.assertEqual(out["stopped"], "invalid_response")
        write.assert_not_called()

    def test_read_retry_and_send_once(self):
        read = Mock(side_effect=[TimeoutError(), "ok"])
        send = Mock(side_effect=TimeoutError())
        tools = [Tool("fetch", "", schema(), read), Tool("send", "", schema(), send, "send")]
        brain = Mock()
        brain.complete.side_effect = [("", [call("fetch")], []), ("", [call("send")], []),
                                      ("", [call("send", "2")], []), ("Check status", [], [])]
        policy = Policy(allow=("read", "send"))
        out = run(brain, "s", "g", tools, policy)
        self.assertEqual(policy.used, 3)
        self.assertEqual(out["stats"]["retries"], 1)
        self.assertEqual(out["stats"]["duplicates"], 1)
        send.assert_called_once()

    def test_cancel_during_approval(self):
        event = threading.Event()
        write = Mock()
        brain = Mock()
        brain.complete.return_value = ("", [call("write")], [])
        policy = Policy(ask=lambda *args: event.set() or True)
        out = run(brain, "s", "g", [Tool("write", "", schema(), write, "write")], policy, event)
        self.assertEqual(out["stopped"], "cancelled")
        write.assert_not_called()

    def test_shared_budget(self):
        from concurrent.futures import ThreadPoolExecutor
        from safety import Guard
        barrier = threading.Barrier(2)

        def check_args(args):
            barrier.wait(timeout=3)
            return None

        with tempfile.TemporaryDirectory() as folder:
            policy = Guard(budget={"read": 1}, stop_file=Path(folder)/"stop")
            tool = Tool("inspect", "", schema(), lambda: "ok", check=check_args)
            with ThreadPoolExecutor(2) as pool:
                outcomes = list(pool.map(lambda _: policy.permit(tool, {})[0], range(2)))
            self.assertEqual(sum(outcomes), 1)
