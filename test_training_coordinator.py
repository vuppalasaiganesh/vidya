"""Deferred tests for queue races and handoffs. No GPU or network needed."""
from pathlib import Path
import tempfile
import unittest

from training_coordinator import (claim, control, enqueue, failed, finish, job,
                                  receipt, recover, renew, segment, status)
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

    def test_pause_drains_and_renewal_cannot_revive_expiry(self):
        index, task, _ = self.take("audit")
        token = task["token"]
        control(self.state, "pause")
        renew(self.state, index, token, 10, 8)
        self.assertEqual(task["expires"], 18)
        with self.assertRaises(ValueError):
            renew(self.state, index, token, 10, 18)
        finish(self.state, index, token, {"verified": True}, 12)
        self.assertIsNone(self.take("train", 13))
        control(self.state, "resume")
        self.assertIsNotNone(self.take("train", 14))

    def test_failure_budget_and_stale_failure(self):
        for now in (1, 62, 363):
            index, task, _ = self.take("audit", now)
            token = task["token"]
            failed(self.state, index, token, ValueError("private detail"), now+1)
            self.assertNotIn("private detail", str(task))
            self.assertIsNone(self.take("audit", now+2))
        self.assertEqual(status(task, 9999), "blocked")
        control(self.state, "retry", index)
        self.take("audit", 10000)
        self.assertEqual(failed(self.state, index, token, RuntimeError(), 10001), (None, None))
        self.assertEqual(status(task, 10001), "leased")

    def unpublished(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        store = Store(str(root/"store"))
        state = dict(mode="adapt", jobs=[])
        enqueue(state, "snapshot")
        _, (index, task, _) = claim(state, "adapt", "node", 10, 1)
        output = root/"learning.safetensors"
        output.write_bytes(b"adapter")
        ref, files = artifact([output])
        receipt(root, index, task, dict(ref=ref, paused=True, accepted=0), files)
        store.commit(None, state, {})
        return store, root

    def test_upload_recovery_is_idempotent(self):
        store, root = self.unpublished()
        self.assertEqual(recover(store, root), "Recovered checkpoint")
        self.assertEqual(recover(store, root), "Already published")
        state, _ = store.read()
        self.assertEqual(len(state["jobs"]), 2)
        self.assertEqual(state["jobs"][1]["parent"], state["head"])

    def test_recovery_rejects_corruption_and_reassignment(self):
        store, root = self.unpublished()
        (root/"learning.safetensors").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            recover(store, root)
        (root/"learning.safetensors").write_bytes(b"adapter")
        store.update(lambda s: claim(s, "adapt", "new", 10, 12))
        with self.assertRaises(ValueError):
            recover(store, root)
        self.assertNotIn("head", store.read()[0])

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
