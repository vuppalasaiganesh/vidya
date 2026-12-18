"""Validation tests for upgraded browser.py and remote_browser.py (no torch required)."""
import json
import os
from pathlib import Path
import threading
import unittest
import urllib.error
import urllib.request

from browser import Browser, ELEMENTS_JS, FakeBackend
from remote_browser import DockerBrowserSession, RemotePlaywrightBackend, RemoteTakeoverBridge
from safety import Guard

NO_STOP = Path("/nonexistent/STOP")


def guard(**kw):
    return Guard(stop_file=NO_STOP, **kw)


class UpgradedBrowserChecks(unittest.TestCase):
    def setUp(self):
        self.backend = FakeBackend(
            pages={
                "https://app.example.com/": (
                    "Dashboard Home",
                    [
                        dict(id=1, tag="input", type="password", label="Password", name="pw", autocomplete="current-password"),
                        dict(id=2, tag="select", type="", label="Region", name="region",
                             options=[dict(value="us-east-1", label="US East"), dict(value="eu-west-1", label="EU West")]),
                        dict(id=3, tag="a", type="", label="Settings", href="https://app.example.com/settings"),
                        dict(id=4, tag="a", type="", label="Evil Redirect", href="https://app.example.com/bounce"),
                    ],
                ),
                "https://app.example.com/settings": ("Settings Page", []),
                "https://evil.other.com/phish": ("Phish Page", []),
                "about:blank": ("", []),
            },
            redirects={"https://app.example.com/bounce": "https://evil.other.com/phish"},
            png=b"\x89PNG\r\n\x1a\nFAKEPNG",
        )
        self.browser = Browser(self.backend, domains=("app.example.com",), allow_private=True)
        self.browser.open("https://app.example.com/")
        self.browser.elements()
        self.tools = {t.name: t for t in self.browser.tools()}

    def test_redirect_to_disallowed_domain_is_blocked(self):
        with self.assertRaises(ValueError) as ctx:
            self.tools["click"].run(element=4)
        self.assertIn("Blocked redirect", str(ctx.exception))
        self.assertEqual(self.backend.url(), "about:blank")

    def test_press_key_blocked_when_sensitive_field_focused(self):
        self.backend.focused = dict(tag="input", type="password", label="Password", name="pw", autocomplete="current-password")
        g = guard(allow=("read", "network", "control"), ask=lambda *a: False)
        ok, reason = g.permit(self.tools["press_key"], {"keys": "a"})
        self.assertFalse(ok)
        self.assertIn("sensitive field", reason)
        # Safe navigation keys (Tab/Escape) remain allowed so agent can leave the field.
        self.assertTrue(g.permit(self.tools["press_key"], {"keys": "Tab"})[0])
        self.assertTrue(g.permit(self.tools["press_key"], {"keys": "Escape"})[0])

    def test_select_history_wait_and_tabs(self):
        out = self.tools["select_option"].run(element=2, value="us-east-1")
        self.assertIn("us-east-1", out)
        self.assertEqual(self.backend.selected[2], "us-east-1")

        self.tools["click"].run(element=3)
        self.assertEqual(self.backend.url(), "https://app.example.com/settings")
        self.tools["navigate_history"].run(direction="back")
        self.assertEqual(self.backend.url(), "https://app.example.com/")
        self.tools["navigate_history"].run(direction="forward")
        self.assertEqual(self.backend.url(), "https://app.example.com/settings")

        self.assertIn("Settings", self.tools["wait_for"].run(text="Settings", seconds=0.1))

        self.tools["manage_tabs"].run(action="new", url="https://app.example.com/")
        tab_list = self.tools["manage_tabs"].run(action="list")
        self.assertIn("[0]", tab_list)
        self.assertIn("[1]*", tab_list)
        self.tools["manage_tabs"].run(action="switch", index=0)
        self.assertEqual(self.backend.url(), "https://app.example.com/settings")
        self.tools["manage_tabs"].run(action="close", index=1)
        self.assertEqual(len(self.backend.tabs()), 1)

    def test_elements_js_traverses_shadow_dom_and_iframes(self):
        self.assertIn("shadowRoot", ELEMENTS_JS)
        self.assertIn("IFRAME", ELEMENTS_JS)


class _StubPage:
    def __init__(self):
        self.url = "about:blank"

    def title(self):
        return "Stub"


class _StubContext:
    def __init__(self):
        self.pages = []
        self.closed = False

    def new_page(self):
        p = _StubPage()
        self.pages.append(p)
        return p

    def close(self):
        self.closed = True


class _StubBrowser:
    def __init__(self):
        self.closed = False
        self.contexts = []

    def new_context(self, **kw):
        c = _StubContext()
        self.contexts.append(c)
        return c

    def close(self):
        self.closed = True


class _StubChromium:
    def __init__(self):
        self.calls = []
        self.browser = _StubBrowser()

    def connect_over_cdp(self, endpoint, **kw):
        self.calls.append(("cdp", endpoint, kw))
        return self.browser

    def connect(self, endpoint, **kw):
        self.calls.append(("ws", endpoint, kw))
        return self.browser


class _StubPlaywright:
    def __init__(self):
        self.chromium = _StubChromium()
        self.stopped = False

    def stop(self):
        self.stopped = True


class RemoteBrowserChecks(unittest.TestCase):
    def test_remote_playwright_cdp_and_ws_modes(self):
        os.environ["VIDYA_RB_TOKEN"] = "tok123"
        self.addCleanup(lambda: os.environ.pop("VIDYA_RB_TOKEN", None))

        pw_cdp = _StubPlaywright()
        rb_cdp = RemotePlaywrightBackend(
            "http://127.0.0.1:9222",
            headers={"Authorization": "Bearer $VIDYA_RB_TOKEN"},
            _playwright_factory=lambda: pw_cdp,
        )
        self.assertEqual(rb_cdp.mode, "cdp")
        self.assertEqual(pw_cdp.chromium.calls[0][0], "cdp")
        self.assertEqual(pw_cdp.chromium.calls[0][2]["headers"]["Authorization"], "Bearer tok123")
        self.assertTrue(rb_cdp.ping())
        self.assertTrue(rb_cdp.health()["ok"])
        rb_cdp.close()
        self.assertTrue(pw_cdp.chromium.browser.contexts[0].closed)
        # Never kills the shared remote browser process.
        self.assertFalse(pw_cdp.chromium.browser.closed)
        self.assertTrue(pw_cdp.stopped)

        pw_ws = _StubPlaywright()
        rb_ws = RemotePlaywrightBackend("ws://browser.internal:3000/playwright", _playwright_factory=lambda: pw_ws)
        self.assertEqual(rb_ws.mode, "ws")
        self.assertEqual(pw_ws.chromium.calls[0][0], "ws")
        rb_ws.close()

        with self.assertRaises(ValueError):
            RemotePlaywrightBackend("ftp://invalid.example.com", _playwright_factory=lambda: _StubPlaywright())

    def test_takeover_bridge_round_trip_and_auth(self):
        backend = FakeBackend({"https://app.example.com/": ("Login", [])}, png=b"\x89PNGDATA")
        backend.goto("https://app.example.com/")
        bridge = RemoteTakeoverBridge(backend, host="127.0.0.1", port=0, token="secret-takeover-token")
        bridge.start()
        self.addCleanup(bridge.close)
        base = f"http://127.0.0.1:{bridge.port}"

        # Unauthorized requests are rejected with 403.
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(base + "/status")
        self.assertEqual(ctx.exception.code, 403)

        auth = {"Authorization": "Bearer secret-takeover-token"}
        with urllib.request.urlopen(urllib.request.Request(base + "/frame", headers=auth)) as res:
            self.assertEqual(res.read(), b"\x89PNGDATA")

        # Start a blocking hand_over() call on a worker thread and complete it via HTTP!
        done_flag = []
        worker = threading.Thread(target=lambda: (bridge.hand_over("Finish 2FA", timeout=5), done_flag.append(True)))
        worker.start()

        # Wait briefly until waiting flag is visible on /status
        for _ in range(30):
            with urllib.request.urlopen(urllib.request.Request(base + "/status", headers=auth)) as res:
                st = json.loads(res.read())
            if st["waiting"]:
                break
        self.assertTrue(st["waiting"])
        self.assertEqual(st["reason"], "Finish 2FA")

        for route, payload in [("/click", {"x": 120, "y": 45}), ("/type", {"text": "123456"}),
                               ("/key", {"keys": "Enter"}), ("/done", {})]:
            req = urllib.request.Request(base + route, data=json.dumps(payload).encode(),
                                         headers={**auth, "Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req) as res:
                self.assertEqual(res.status, 200)

        worker.join(timeout=3)
        self.assertEqual(done_flag, [True])
        self.assertEqual(backend.pointer_clicks, [(120, 45)])
        self.assertEqual(backend.raw_typed, ["123456"])
        self.assertEqual(backend.pressed, ["Enter"])

    def test_takeover_rejects_cross_site_requests(self):
        backend = FakeBackend({"https://app.example.com/": ("Login", [])}, png=b"png")
        backend.goto("https://app.example.com/")
        bridge = RemoteTakeoverBridge(backend)  # localhost, no token given: one is generated
        bridge.start()
        self.addCleanup(bridge.close)
        self.assertIn("token=", bridge.url)
        base = f"http://127.0.0.1:{bridge.port}"

        def post(path, headers):
            req = urllib.request.Request(base + path, data=b'{"text": "x"}', headers=headers, method="POST")
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req)
            return ctx.exception.code

        # A web page can send a simple no-cors POST, but cannot add headers or JSON content type.
        self.assertEqual(post("/type", {"Content-Type": "text/plain"}), 403)
        self.assertEqual(post(f"/type?token={bridge.token}", {"Content-Type": "text/plain"}), 403)
        auth = {"Authorization": f"Bearer {bridge.token}"}
        self.assertEqual(post("/type", {**auth, "Content-Type": "text/plain"}), 415)
        self.assertEqual(post("/type", {**auth, "Content-Type": "application/json", "Host": "evil.example"}), 403)
        self.assertEqual(backend.raw_typed, [])

    def test_docker_session_missing_binary(self):
        session = DockerBrowserSession(docker_bin="nonexistent_docker_binary_xyz")
        with self.assertRaises(RuntimeError):
            session.start()


if __name__ == "__main__":
    unittest.main()
