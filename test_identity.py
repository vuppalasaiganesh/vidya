import unittest
from datetime import date

from identity import CREATOR, asks_about_creator, claims_other_identity, identity, with_identity


def user(text):
    return [dict(role="user", content=text)]


class IdentityChecks(unittest.TestCase):
    def test_names_creator_and_date(self):
        text = identity(date(2026, 12, 21))
        self.assertIn(CREATOR, text)
        self.assertIn("December 21, 2026", text)
        self.assertNotIn("Alibaba", text)
        self.assertNotIn("Qwen", text)
        self.assertNotIn("2026", identity(dated=False))

    def test_profile_only_when_asked(self):
        self.assertTrue(asks_about_creator(user("Tell me about your creator.")))
        self.assertTrue(asks_about_creator(user("Who is Sai Ganesh?")))
        self.assertFalse(asks_about_creator(user("Write a poem about rain")))
        asked = with_identity(user("Who made you?"))[0]["content"]
        plain = with_identity(user("What is 2 + 2?"))[0]["content"]
        self.assertIn("Amazon Connect", asked)
        self.assertNotIn("Amazon Connect", plain)
        self.assertIn("AWS architect", identity(dated=False, profile="short"))

    def test_keeps_callers_system_message(self):
        out = with_identity([dict(role="system", content="Be brief."), *user("Hi")])
        self.assertEqual(len(out), 2)
        self.assertTrue(out[0]["content"].endswith("Be brief."))
        self.assertIn(CREATOR, out[0]["content"])
        self.assertEqual(with_identity(out), out)

    def test_no_contact_details(self):
        for text in (identity(profile=True), identity(dated=False, profile="short")):
            self.assertNotIn("@", text)
        self.assertIn("contact details are private", identity(profile=True))

    def test_stays_short(self):
        # A long list of skills and limits gets copied back as the answer; training teaches those instead.
        self.assertIn("good at writing code", identity())
        self.assertLess(len(identity(dated=False, profile="short").split()), 70)
        self.assertIn("do not know today's date", identity(dated=False))
        self.assertNotIn("do not know today's date", identity())
        self.assertEqual(identity(tools=True), identity())
        # The creator's job stays out of the plain identity, or the model claims it as its own skills.
        self.assertNotIn("architect", identity())
        self.assertIn("search the web", identity(web=True))
        self.assertNotIn("search the web", identity())

    def test_training_examples_are_not_recited(self):
        import collections
        import sys
        sys.path.insert(0, "recipes")
        from safety_data import generate
        said = lambda item: [m["content"] for m in item["messages"] if m["role"] in ("user", "assistant") and m.get("content")]
        pairs = collections.Counter((s[0], s[-1]) for s in map(said, generate(3000)))
        self.assertLessEqual(max(pairs.values()), 2)  # uncapped, some repeated over 100 times

    def test_other_identities_filtered_from_training(self):
        said = lambda a: claims_other_identity(dict(messages=[*user("q"), dict(role="assistant", content=a)]))
        self.assertTrue(said("I am a large language model developed by Alibaba Group."))
        self.assertTrue(said("I'm ChatGPT, a model trained by OpenAI."))
        self.assertFalse(said("You can compare ChatGPT and Claude for coding."))
        self.assertFalse(said(f"I'm Vidya, created by {CREATOR}."))


if __name__ == "__main__":
    unittest.main()
