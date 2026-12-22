"""Deferred unit checks for local chat assistance."""
from types import SimpleNamespace
from unittest import TestCase

from conversation import next_steps, select_context
from dialogue import encode_turns, turns
from verification import verify


class Tokenizer:
    def token_to_id(self, name):
        return 256 if name == "<eos>" else None

    def encode(self, text):
        return SimpleNamespace(ids=list(text.encode()))


class ContextChecks(TestCase):
    def setUp(self):
        self.engine = SimpleNamespace(tok=Tokenizer(), cfg=SimpleNamespace(context=240))
        self.messages = [dict(role="system", content="Be brief")]
        for topic in ["saturn", "garden", "recent"]:
            self.messages.extend([dict(role="user", content=topic),
                                  dict(role="assistant", content="x"*35)])
        self.messages.append(dict(role="user", content="Saturn rings"))

    def test_recall_and_pin(self):
        for pins, index in [([], 1), ([1], 3)]:
            kept, ids, info = select_context(self.messages, self.engine, pins, 60)
            self.assertEqual(kept, self.messages[:1]+self.messages[index:index+2]+self.messages[-3:])
            expected = encode_turns(turns(kept, final="prompt"), self.engine.tok)[0]
            self.assertEqual(ids, expected+list(b"assistant\n"))
            self.assertLessEqual(len(ids), 180)
            self.assertEqual(info["missed_pins"], [])

    def test_pin_does_not_displace_required_turns(self):
        self.messages[2]["content"] = "a"*1000
        kept, _, info = select_context(self.messages, self.engine, [0], 60)
        self.assertEqual(info["missed_pins"], [0])
        self.assertEqual(kept, self.messages[:1]+self.messages[3:])
        for pins in [[True], [-1], [3], [1, 1], ["1"]]:
            with self.assertRaises(ValueError):
                select_context(self.messages, self.engine, pins, 60)


class VerificationChecks(TestCase):
    def test_math(self):
        report = verify("0.1 + 0.2 = 0.3. 8 / 0 = 1. 12 × 2 = 21. `2+2=3`")
        self.assertEqual((report["checked"], report["flagged"]), (3, 2))
        self.assertEqual(verify("40", question="What is 6 * 7?")["flagged"], 1)
        self.assertEqual(verify("No arithmetic here")["checked"], 0)
        self.assertTrue(verify("1+2=3\n"*81)["truncated"])

    def test_dates(self):
        report = verify("Thursday, 2024-02-29. 2024-02-29 is Friday. Monday 2025-02-29.")
        self.assertEqual((report["checked"], report["flagged"]), (3, 2))

    def test_misattribution(self):
        sources = [dict(text="Pune recorded 25 degrees. Delhi reached 35 degrees.")]
        self.assertEqual(verify("Pune recorded 35 degrees [1].", sources)["flagged"], 1)
        self.assertEqual(verify("Pune recorded 25 degrees [1].", sources)["flagged"], 0)


class DraftChecks(TestCase):
    def test_fixed_drafts(self):
        messages = [dict(role="user", content="debug /web private-string")]
        drafts = next_steps(messages, "error", "length", dict(flagged=1))
        self.assertEqual([d["title"] for d in drafts], ["Continue", "Resolve warnings", "Find the cause"])
        self.assertNotIn("private-string", str(drafts))
        self.assertEqual(next_steps([dict(role="user", content="hello")], "hi", "stop"), [])
