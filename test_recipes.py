"""Checks for the TinyStories pilot recipe."""
import importlib.util
from pathlib import Path
import random
import unittest

spec = importlib.util.spec_from_file_location("tinystories", Path(__file__).with_name("recipes") / "tinystories.py")
tinystories = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tinystories)


class RecipeChecks(unittest.TestCase):
    def test_clean(self):
        raw = "Lily said, â€œI didnâ€™t know!â€ Then— she smiled…  CafÃ©"
        self.assertEqual(tinystories.clean(raw), 'Lily said, "I didn\'t know!" Then- she smiled... Café')

    def test_prompt_words_are_whole_words(self):
        story = "Tom couldn't find his kite. The kite was under a tree near the river."
        for seed in range(40):
            prompt, answer = tinystories.prompt_for(story, random.Random(seed))
            self.assertNotIn('"couldn"', prompt)
            self.assertTrue(answer in story or story.endswith(answer))


if __name__ == "__main__":
    unittest.main()
