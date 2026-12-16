"""Deferred unit checks using a temporary library and a scripted tool selector."""
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest

from knowledge import Library
from local_tools import calculate, enrich, invoke, options
from test_workflows import ByteTokenizer


class LibraryChecks(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.lib = Library(folder.name)
        self.engine = SimpleNamespace(tok=ByteTokenizer(), cfg=SimpleNamespace(context=2048))
        self.messages = [dict(role="user", content="When is the solstice meeting?")]

    def test_persistence_and_deletion(self):
        item = self.lib.save("memory", "Style", "Use concise answers.")
        reopened = Library(self.lib.path.parent)
        self.assertEqual(reopened.recall("answers")[0]["id"], item)
        reopened.delete(item)
        self.assertEqual(self.lib.items(), [])
        self.assertEqual(self.lib.search("answers", "memory"), [])

    def test_replace_and_rank(self):
        item = self.lib.save("document", "Minutes", "first "*120+"solstice")
        self.assertEqual(self.lib.search("solstice", "document")[0]["part"], 2)
        self.assertEqual(item, self.lib.save("document", "Minutes", "Equinox plans"))
        self.assertFalse(self.lib.search("solstice", "document"))
        self.assertEqual(len(self.lib.search('"equinox" OR (', "document")), 1)

    def test_selection_and_budget(self):
        self.lib.save("document", "Agenda", "Solstice meeting is on Friday.")
        self.lib.save("memory", "Format", "Use tables.")
        def context(**flags):
            return enrich(self.engine, self.lib, self.messages, options(flags), Event())
        self.assertFalse(context()[1])
        ids, refs = context(documents=True)
        self.assertEqual([r["title"] for r in refs], ["Agenda"])
        self.assertLessEqual(len(ids), 2048-128)
        self.assertEqual(context(memory=True)[1][0]["title"], "Format")
        self.engine.cfg.context = 100
        self.assertFalse(context(documents=True)[1])

    def test_tools(self):
        self.assertEqual(calculate("3 * (2 + 5)"), "21")
        for expr in ("open('file')", "2**30", "1/0", "1e400", "True"):
            with self.assertRaises(ValueError):
                calculate(expr)
        with self.assertRaises(ValueError):
            invoke(dict(name="search", argument="private"), self.lib, False)
        with self.assertRaises(ValueError):
            invoke(dict(name="delete", argument="1"), self.lib, True)
        self.engine.generate = lambda *args: iter([('{"name":"calc","argument":"4+5"}', "stop")])
        _, refs = enrich(self.engine, self.lib, self.messages, options({"tools":True}), Event())
        self.assertEqual(refs[0]["text"], "4+5 = 9")
        self.engine.generate = lambda *args: iter([("invalid JSON", "stop")])
        self.assertFalse(enrich(self.engine, self.lib, self.messages, options({"tools":True}), Event())[1])


if __name__ == "__main__":
    unittest.main()
