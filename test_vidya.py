import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
import vidya


class Tests(unittest.TestCase):
    def test_local_settings(self):
        with TemporaryDirectory() as path:
            env = vidya.environment(path)
            self.assertEqual(env["OLLAMA_NO_CLOUD"], "1")
            self.assertEqual(env["OLLAMA_HOST"], "127.0.0.1:11439")
        with self.assertRaises(ValueError):
            vidya.environment(".")

    @patch("vidya.subprocess.run")
    def test_no_implicit_download(self, run):
        vidya.configure({}, [], False)
        run.assert_not_called()

    @patch("vidya.subprocess.run")
    @patch("vidya.shutil.disk_usage")
    def test_space_guard_and_install(self, usage, run):
        env = {"OLLAMA_MODELS": "/example"}
        usage.return_value.free = 1
        with self.assertRaises(ValueError):
            vidya.configure(env, [], True)
        run.assert_not_called()
        usage.return_value.free = 10 * 2**30
        vidya.configure(env, [], True)
        self.assertEqual([c.args[0][:3] for c in run.call_args_list],
                         [["ollama", "pull", "qwen3:8b"], ["ollama", "create", "vidya:8b"]])

    @patch("vidya.request")
    def test_chat(self, req):
        req.return_value = {"choices": [{"message": {"content": "hello"}}]}
        self.assertEqual(vidya.ask("hi"), "hello")
        path, body, _ = req.call_args.args
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(body["model"], "vidya:8b")
