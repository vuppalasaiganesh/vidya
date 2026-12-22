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
        self.assertIn("Amazon Connect", identity(dated=False, profile="short"))

    def test_keeps_callers_system_message(self):
        out = with_identity([dict(role="system", content="Be brief."), *user("Hi")])
        self.assertEqual(len(out), 2)
        self.assertTrue(out[0]["content"].endswith("Be brief."))
        self.assertIn(CREATOR, out[0]["content"])
        self.assertEqual(with_identity(out), out)

    def test_no_contact_details(self):
        for text in (identity(profile=True), identity(dated=False, profile="short")):
            self.assertNotIn("@", text)
            self.assertIn("contact details are private", text)

    def test_skills_and_limits(self):
        self.assertIn("you can code", identity())
        self.assertIn("cannot browse", identity())
        self.assertNotIn("cannot browse", identity(tools=True))
        self.assertIn("cannot browse", with_identity(user("Hi"))[0]["content"])
        self.assertNotIn("cannot browse", with_identity(user("Hi"), tools=True)[0]["content"])

    def test_other_identities_filtered_from_training(self):
        said = lambda a: claims_other_identity(dict(messages=[*user("q"), dict(role="assistant", content=a)]))
        self.assertTrue(said("I am a large language model developed by Alibaba Group."))
        self.assertTrue(said("I'm ChatGPT, a model trained by OpenAI."))
        self.assertFalse(said("You can compare ChatGPT and Claude for coding."))
        self.assertFalse(said(f"I'm Vidya, created by {CREATOR}."))


if __name__ == "__main__":
    unittest.main()
