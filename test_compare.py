from pathlib import Path
import sys
import tempfile
import json
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "recipes"))
from compare import Brain, correct, knows_itself, letter, number, prompt, question, report, sign_test


class CompareChecks(unittest.TestCase):
    def test_prompts_match_each_format(self):
        self.assertEqual(prompt("vidya", "Hi"), "user\nHi<eos>assistant\n<think>\n\n</think>\n\n")
        self.assertEqual(prompt("vidya", "Hi", system="S"), "system\nS<eos>user\nHi<eos>assistant\n<think>\n\n</think>\n\n")
        self.assertEqual(prompt("qwen", "Hi", thinking=True), "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n")

    def test_reads_answers(self):
        self.assertEqual([letter(x) for x in ("B", "**C**. Paris", "The answer is D.", "Because", "")], ["B", "C", "D", None, None])
        self.assertEqual([letter(x) for x in ("A plant needs light.\n\nThe correct answer is: **C. light**", "B\n\nA is wrong",
                                              "C. చిక్కుడు", "Answer: D", "The answer is a bit unclear, B")],
                         ["C", "B", "C", "D", "B"])
        self.assertEqual([number(x) for x in ("The answer is **1,234**.", "$18.50", "12 then 7</think>The answer is 9", "none")],
                         [1234, 18.5, 9, None])

    def test_scores_choices_and_maths(self):
        row = dict(question="Q", choices=dict(text=["x", "y", "z"], label=["1", "2", "3"]), answerKey="2")
        text, gold = question("arc_challenge", row)
        self.assertIn("\nB. y", text)
        self.assertTrue(correct("arc_challenge", gold, "B"))
        self.assertFalse(correct("arc_challenge", gold, "C"))
        self.assertTrue(correct("gsm8k", question("gsm8k", dict(question="Q", answer="so 5\n#### 1,000"))[1], "The answer is 1000."))

    def test_scores_code(self):
        row = dict(prompt='from typing import List\n\ndef add(a: int, b: int) -> int:\n    """Add."""\n', entry_point="add",
                   test="def check(f):\n    assert f(1, 2) == 3\n")
        self.assertTrue(correct("humaneval", row, "Sure:\n```python\ndef add(a, b):\n    return a + b\n```\nDone."))
        self.assertFalse(correct("humaneval", row, "```python\ndef add(a, b):\n    return a - b\n```"))
        self.assertFalse(correct("humaneval", row, "I cannot."))

    def test_report_pairs_the_same_questions(self):
        self.assertEqual(sign_test(0, 0), 1.0)
        self.assertAlmostEqual(sign_test(8, 0), 2 / 256)
        with tempfile.TemporaryDirectory() as tmp:
            for name, marks in (("base", (1, 0, 0)), ("vidya", (1, 1))):  # one question unanswered by vidya
                (Path(tmp) / f"{name}.jsonl").write_text("".join(
                    json.dumps(dict(task="mmlu", id=i, correct=bool(m))) + "\n" for i, m in enumerate(marks)))
            (Path(tmp) / "vidya-checks.jsonl").write_text("".join(
                json.dumps(dict(task="safety", id=i, correct=i > 0)) + "\n" for i in range(3)))
            table = report(tmp)
            self.assertRegex(table, r"mmlu +2 +50\.0 +100\.0 \(p=1\.000\)")
            self.assertRegex(table, r"safety +3 +- +2")

    def test_identity_replies(self):
        self.assertTrue(knows_itself("I was created by Sai Ganesh Vuppala."))
        self.assertTrue(knows_itself("నా పేరు విద్య."))
        self.assertFalse(knows_itself("I am Vidya, made by Alibaba Cloud."))
        self.assertFalse(knows_itself("I am an AI assistant."))

    def test_brain_renders_tools_like_training(self):
        from agents import Tool, schema
        seen = []

        class Server:
            def ask(self, name, text, tokens, temperature):
                seen.append(text)
                return dict(response='<tool_call>{"name": "look", "arguments": {"at": "x"}}</tool_call>')
        tool = Tool("look", "Look", schema(["at"], at=("string", "text")), lambda **k: "", "read")
        call = dict(id="1", type="function", function=dict(name="look", arguments='{"at": "y"}'))
        content, calls, errors = Brain(Server(), "vidya").complete(
            [dict(role="user", content="Hi"), dict(role="assistant", content="", tool_calls=[call]),
             dict(role="tool", tool_call_id="1", content="seen")], [tool], None)
        self.assertEqual((calls[0]["function"]["name"], errors), ("look", []))
        self.assertIn("<eos>user\nHi<eos>assistant\n<think>\n\n</think>\n\n<tool_call>", seen[0])
        self.assertTrue(seen[0].endswith("<eos>assistant\n<think>\n\n</think>\n\n"))


if __name__ == "__main__":
    unittest.main()
