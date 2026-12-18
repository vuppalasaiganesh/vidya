"""Deferred tests for queue races and handoffs. No GPU or network needed."""
from pathlib import Path
import tempfile
import unittest

from training_coordinator import claim, enqueue, finish, job, segment
from training_store import Store, artifact


class CoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.state = dict(mode="train", step=0, chunk=4, plan=dict(steps=7), jobs=[job("audit")])
        self.state["jobs"].append(segment(self.state, 0, None))

    def take(self, kind, now=1):
        _, info = claim(self.state, kind, "node", 10, now)
        return info

    def complete(self, info, result, now=2):
        index, task, _ = info
        finish(self.state, index, task["token"], result, now)

    def test_parallel_evaluation_and_training(self):
        self.assertIsNone(self.take("train"))
        self.complete(self.take("audit"), {"verified": True})
        first = self.take("train")
        self.assertIsNone(self.take("train"))
        self.complete(first, dict(step=3, ref="older"))
        evaluation = self.take("evaluate")
        second = self.take("train")
        self.assertEqual((second[1]["start"], second[1]["end"]), (3, 7))
        self.complete(second, dict(step=7, ref="latest"))
        self.complete(evaluation, dict(loss_nats=1.0))
        self.assertEqual(self.state["head"], "latest")
        self.assertIsNone(self.take("train"))

    def test_lease_expiration(self):
        first = self.take("audit")
        stale = first[1]["token"]
        replacement = self.take("audit", now=11)
        with self.assertRaises(ValueError):
            finish(self.state, 0, stale, {}, 12)
        self.complete(replacement, {}, now=12)
        self.assertIsNone(self.take("audit", now=13))

    def test_adapter_continuation(self):
        self.state = dict(mode="adapt", jobs=[])
        enqueue(self.state, "first")
        self.complete(self.take("adapt"), dict(paused=True, ref="partial"))
        with self.assertRaises(ValueError):
            enqueue(self.state, "second")
        next_work = self.take("adapt")
        self.assertEqual(next_work[1]["parent"], "partial")
        self.complete(next_work, dict(paused=False, ref="accepted"))
        enqueue(self.state, "second")
        self.assertEqual(self.take("adapt")[1]["parent"], "accepted")

    def test_atomic_publish_and_checksum(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            store = Store(str(root/"private"))
            source = root/"weights.distcp"
            source.write_bytes(b"example")
            ref, files = artifact([source])
            self.assertTrue(store.commit(None, dict(head=ref), files))
            self.assertFalse(store.commit(None, {}, {}))
            self.assertEqual(store.read()[0]["head"], ref)
            path = store.fetch(ref, root/"cache")/source.name
            self.assertEqual(path.read_bytes(), source.read_bytes())
            (store.root/next(iter(files))).write_bytes(b"corruption")
            with self.assertRaises(ValueError):
                store.fetch(ref, root/"retry")


if __name__ == "__main__":
    unittest.main()
