import sys
import types
import unittest
from unittest import mock

from public_web import lookup, wants_web, web_query


def chat(*texts):
    return [dict(role="user" if i % 2 == 0 else "assistant", content=t) for i, t in enumerate(texts)]


class WebIntentChecks(unittest.TestCase):
    def test_current_information_goes_to_the_web(self):
        for text in ("find the latest documentation from aws connect and give me", "What's the weather in Pune today?",
                     "Any news on the Artemis mission?", "Summarize https://docs.aws.amazon.com/connect/",
                     "can you search the web for Python 3.14 release notes"):
            self.assertTrue(wants_web(chat(text)), text)

    def test_ordinary_questions_stay_local(self):
        for text in ("write a function to search a list", "what is recursion?", "Who are you?",
                     "/research quantum dots", "Explain binary search"):
            self.assertFalse(wants_web(chat(text)), text)

    def test_follow_up_borrows_the_topic(self):
        msgs = chat("find the latest documentation from aws connect and give me", "I can't browse.",
                    "can you webscrape and tell me")
        self.assertTrue(wants_web(msgs))
        self.assertEqual(web_query(msgs), "the latest documentation from aws connect")


class LookupChecks(unittest.TestCase):
    def test_falls_back_to_the_next_engine(self):
        tried = []

        class DDGS:
            def __init__(self, timeout):
                pass

            def text(self, query, backend, max_results):
                tried.append(backend)
                if backend == "bing":
                    raise RuntimeError("No results found.")
                return [dict(title="Amazon Connect", href="https://docs.aws.amazon.com/connect/", body="Docs")]

        with mock.patch.dict(sys.modules, ddgs=types.SimpleNamespace(DDGS=DDGS)):
            rows = lookup("Amazon Connect documentation")
        self.assertEqual(tried, ["bing", "duckduckgo"])
        self.assertEqual(rows[0]["url"], "https://docs.aws.amazon.com/connect/")


if __name__ == "__main__":
    unittest.main()
