"""Offline checks for local operations, no model or network required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import access
import quality
import scheduler


class Operations(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name) / "private"

    def test_scopes_and_revocation(self):
        db = access.keys(self.folder)
        self.addCleanup(db.close)
        header = "Bearer " + access.issue(db, "client", ["chat"], 1)

        def check(path):
            return access.authorize(header, "POST", path, self.folder)

        self.assertEqual(check("/v1/chat/completions"), 200)
        for path in ("/library/search", "/agents/run", "/future"):
            self.assertEqual(check(path), 403)
        with db:
            db.execute("DELETE FROM keys")
        self.assertEqual(check("/v1/chat/completions"), 401)

    def test_schedule(self):
        db = scheduler.queue(self.folder)
        self.addCleanup(db.close)
        scheduler.enqueue(db, "research", "rain", 1, 0)
        scheduler.enqueue(db, "prompt", "hello", 10, 60)
        self.assertIsNone(scheduler.claim(db, 9, False))
        job, run = scheduler.claim(db, 130, False)
        self.assertEqual(job["kind"], "prompt")
        self.assertIsNone(scheduler.claim(db, 130, False))
        scheduler.finish(db, job, run, "ok", "hello", 131)
        self.assertIsNone(scheduler.claim(db, 189, False))
        self.assertEqual(scheduler.claim(db, 190, False)[0]["due"], 190)
        self.assertEqual(scheduler.claim(db, 190, True)[0]["kind"], "research")

    def test_regression(self):
        before = dict(suite="a", accuracy=1, cases=[dict(id="x", passed=True)])
        after = dict(suite="a", accuracy=0, cases=[dict(id="x", passed=False)])
        self.assertEqual(quality.compare(after, before)["regressions"], ["x"])
        with self.assertRaises(ValueError):
            quality.compare(dict(after, suite="b"), before)
