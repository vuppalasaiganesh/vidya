"""Deferred unit checks without internet access or model weights."""
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from threading import Event

from compare_answers import decision
from feedback import record
from knowledge import Library
from public_web import target, public_address
from reasoning import agent


class ExtrasChecks(TestCase):
    def test_reviewed_feedback_replaces_same_prompt(self):
        with TemporaryDirectory() as temp:
            library = Library(temp)
            record(library, "How many?", "Two")
            record(library, "how  many?", "Three")
            with library.connect() as db:
                answers = db.execute("SELECT answer FROM corrections").fetchall()
                self.assertEqual([r[0] for r in answers], ["Three"])

    def test_gate(self):
        base = dict(tokens=20, dataset="fixture", loss_nats=1.0, accuracy=0.5)
        self.assertEqual(decision(base, dict(base, loss_nats=.9)), "review_candidate")
        self.assertEqual(decision(base, dict(base, loss_nats=.9, accuracy=.4)), "keep_baseline")
        with self.assertRaises(ValueError):
            decision(base, dict(base, dataset="other"))

    def test_url_rules(self):
        for url in ("file:///etc/hosts", "http://example.org", "https://user@example.org",
                    "https://example.org:444", "https://example.org\\@host/"):
            with self.assertRaises(ValueError):
                target(url)
        for ip in ("127.0.0.1", "192.168.0.1", "169.254.169.254", "::1"):
            with patch("public_web.socket.getaddrinfo", return_value=[(0,0,0,"",(ip,443))]):
                with self.assertRaises(ValueError):
                    public_address("example.org")

    def test_agent_limits(self):
        with patch("reasoning.ask", return_value='{"name":"calc","argument":"2*7"}'):
            rows = agent(None, None, "calculate", False, Event())
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["text"], "2*7 = 14")
        with patch("reasoning.ask", return_value='{"name":"web","argument":"secret"}'):
            self.assertFalse(agent(None, None, "task", True, Event()))
        with patch("reasoning.ask", side_effect=[
                '{"name":"calc","argument":"%d"}' % i for i in range(5)]):
            self.assertEqual(len(agent(None, None, "task", True, Event())), 4)
