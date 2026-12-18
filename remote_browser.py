"""Remote browser backend, containerized Chromium launcher, and live human-takeover bridge.

Connects Vidya's Browser to a remote Chromium instance over Chrome DevTools
Protocol (CDP) or a Playwright WebSocket server—whether running in Docker, on a
remote workstation, or on a hosted browser service—and provides a lightweight
local/remote web viewer so a person can take over for sign-ins, 2FA, or CAPTCHAs.

    # Connect to an existing remote CDP or Playwright server:
    python assistant.py BUNDLE "Check my AWS billing" --remote-browser http://127.0.0.1:9222

    # Launch an isolated Docker Chromium container with a live takeover UI on port 8788:
    python assistant.py BUNDLE "Inspect the dashboard" --browser-docker --takeover-port 8788
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import secrets
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from browser import PlaywrightBackend

TAKEOVER_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vidya Remote Browser</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 0; background: #111418; color: #e8eef5; }
  header { display: flex; gap: 10px; align-items: center; padding: 10px 14px; background: #1a1f27; border-bottom: 1px solid #2b323d; flex-wrap: wrap; }
  .url { flex: 1; min-width: 220px; font-family: ui-monospace, monospace; font-size: 13px; color: #9ecbff; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .banner { background: #3b2a0a; border-bottom: 1px solid #8a6116; color: #ffd98a; padding: 10px 14px; display: none; align-items: center; justify-content: space-between; gap: 12px; }
  .controls { display: flex; gap: 8px; padding: 8px 14px; background: #161b22; border-bottom: 1px solid #2b323d; flex-wrap: wrap; }
  input[type=text] { flex: 1; min-width: 180px; background: #0d1117; color: #e8eef5; border: 1px solid #30363d; border-radius: 6px; padding: 6px 10px; }
  button { background: #238636; color: #fff; border: 0; border-radius: 6px; padding: 6px 12px; cursor: pointer; font-weight: 600; }
  button.sec { background: #30363d; }
  main { display: flex; justify-content: center; padding: 12px; }
  #screen { max-width: 100%; border: 1px solid #30363d; border-radius: 6px; cursor: crosshair; background: #000; }
</style></head><body>
<header><strong>Vidya Remote Browser</strong><span id="url" class="url">Loading...</span>
  <button class="sec" onclick="refreshFrame()">Refresh</button>
</header>
<div id="banner" class="banner"><span id="reason"></span><button onclick="finishTakeover()">Done — Resume Vidya</button></div>
<div class="controls">
  <input id="textInput" type="text" placeholder="Type text into focused field (sent directly by you)..." />
  <button onclick="sendText()">Type</button>
  <button class="sec" onclick="sendKey('Enter')">Enter</button>
  <button class="sec" onclick="sendKey('Tab')">Tab</button>
  <button class="sec" onclick="sendKey('Backspace')">Backspace</button>
  <button class="sec" onclick="sendKey('Escape')">Esc</button>
</div>
<main><img id="screen" alt="Remote browser viewport" /></main>
<script>
const token = new URLSearchParams(location.search).get('token') || '';
const headers = token ? {'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'} : {'Content-Type': 'application/json'};
const img = document.getElementById('screen');
function authUrl(path) { return token ? path + (path.includes('?') ? '&' : '?') + 'token=' + encodeURIComponent(token) : path; }
async function refreshStatus() {
  try {
    const r = await fetch(authUrl('/status'));
    if (!r.ok) return;
    const s = await r.json();
    document.getElementById('url').textContent = s.url || 'about:blank';
    const b = document.getElementById('banner');
    if (s.waiting) { b.style.display = 'flex'; document.getElementById('reason').textContent = 'Vidya paused: ' + s.reason; }
    else { b.style.display = 'none'; }
  } catch (_) {}
}
function refreshFrame() { img.src = authUrl('/frame?t=' + Date.now()); }
img.addEventListener('click', async (ev) => {
  const rect = img.getBoundingClientRect();
  const x = Math.round((ev.clientX - rect.left) * (img.naturalWidth / rect.width));
  const y = Math.round((ev.clientY - rect.top) * (img.naturalHeight / rect.height));
  await fetch('/click', {method: 'POST', headers, body: JSON.stringify({x, y})});
  setTimeout(() => { refreshFrame(); refreshStatus(); }, 250);
});
async function sendText() {
  const el = document.getElementById('textInput');
  if (!el.value) return;
  await fetch('/type', {method: 'POST', headers, body: JSON.stringify({text: el.value})});
  el.value = '';
  setTimeout(refreshFrame, 200);
}
async function sendKey(keys) {
  await fetch('/key', {method: 'POST', headers, body: JSON.stringify({keys})});
  setTimeout(() => { refreshFrame(); refreshStatus(); }, 200);
}
async function finishTakeover() {
  await fetch('/done', {method: 'POST', headers, body: JSON.stringify({})});
  refreshStatus();
}
refreshFrame(); refreshStatus();
setInterval(() => { refreshFrame(); refreshStatus(); }, 1500);
</script></body></html>"""


def _validate_endpoint(endpoint):
    u = urlsplit(str(endpoint))
    if u.scheme not in ("ws", "wss", "http", "https") or not u.hostname:
        raise ValueError("Remote browser endpoint must be a ws(s):// or http(s):// URL.")
    return str(endpoint)


def _expand_headers(headers):
    return {str(k): os.path.expandvars(str(v)) for k, v in (headers or {}).items()}


class RemotePlaywrightBackend(PlaywrightBackend):
    """Connects Vidya's Browser to a remote Chromium over CDP or Playwright WebSocket."""

    def __init__(self, endpoint, mode="auto", headers=None, timeout=30.0,
                 viewport=(1280, 800), max_elements=200, text_limit=24000, _playwright_factory=None):
        self.endpoint = _validate_endpoint(endpoint)
        self.mode = self._resolve_mode(self.endpoint, mode)
        self.headers = _expand_headers(headers)
        self.timeout_ms = int(max(1.0, float(timeout)) * 1000)
        self.viewport = dict(width=int(viewport[0]), height=int(viewport[1]))
        self.max_elements = max_elements
        self.text_limit = text_limit
        self._playwright_factory = _playwright_factory
        self._owns_context = False
        self.pw = None
        self._browser = None
        self.context = None
        self.page = None
        self._connect()

    @staticmethod
    def _resolve_mode(endpoint, mode):
        if mode in ("cdp", "ws"):
            return mode
        if mode != "auto":
            raise ValueError("mode must be 'auto', 'cdp', or 'ws'.")
        u = urlsplit(endpoint)
        if u.scheme in ("http", "https") or "/devtools/" in u.path:
            return "cdp"
        return "ws"

    def _connect(self):
        if self._playwright_factory is not None:
            self.pw = self._playwright_factory()
        else:
            from playwright.sync_api import sync_playwright
            self.pw = sync_playwright().start()
        kwargs = dict(timeout=self.timeout_ms)
        if self.headers:
            kwargs["headers"] = self.headers
        if self.mode == "cdp":
            self._browser = self.pw.chromium.connect_over_cdp(self.endpoint, **kwargs)
        else:
            self._browser = self.pw.chromium.connect(self.endpoint, **kwargs)
        self.context = self._browser.new_context(viewport=self.viewport)
        self._owns_context = True
        self.page = self.context.new_page()

    def ping(self):
        try:
            _ = self.page.url
            return True
        except Exception:
            return False

    def health(self):
        alive = self.ping()
        return dict(ok=alive, mode=self.mode, endpoint=self.endpoint,
                    url=self.page.url if alive else None,
                    tabs=len(self.context.pages) if alive else 0)

    def reconnect(self):
        self.close()
        self._connect()

    def close(self):
        # Close only Vidya's context; never kill the shared remote browser server.
        try:
            if self._owns_context and self.context is not None:
                self.context.close()
        finally:
            self.context = None
            self.page = None
            if self.pw is not None:
                try:
                    self.pw.stop()
                finally:
                    self.pw = None
                    self._browser = None


class DockerBrowserSession:
    """Runs an isolated remote Chromium CDP container on 127.0.0.1 and tears it down cleanly."""

    DEFAULT_IMAGE = "chromedp/headless-shell:latest"

    def __init__(self, image=DEFAULT_IMAGE, port=9222, memory="1g", shm_size="512m",
                 ready_timeout=30.0, docker_bin="docker"):
        self.image = image
        self.port = int(port)
        self.memory = memory
        self.shm_size = shm_size
        self.ready_timeout = float(ready_timeout)
        self.docker_bin = docker_bin
        self.container_id = None
        self.endpoint = f"http://127.0.0.1:{self.port}"

    def start(self):
        if shutil.which(self.docker_bin) is None:
            raise RuntimeError(f"{self.docker_bin} is not installed or not on PATH.")
        cmd = [
            self.docker_bin, "run", "--rm", "-d",
            "-p", f"127.0.0.1:{self.port}:9222",
            "--memory", self.memory,
            "--shm-size", self.shm_size,
            self.image,
        ]
        done = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise RuntimeError(f"Failed to start browser container: {done.stderr.strip() or done.stdout.strip()}")
        self.container_id = done.stdout.strip().splitlines()[0]
        self._wait_ready()
        return self.endpoint

    def _wait_ready(self):
        deadline = time.monotonic() + self.ready_timeout
        url = f"{self.endpoint}/json/version"
        last_err = None
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(url, timeout=2) as res:
                    if res.status == 200:
                        return json.loads(res.read())
            except (urllib.error.URLError, OSError, ValueError) as exc:
                last_err = exc
            time.sleep(0.25)
        self.close()
        raise TimeoutError(f"Remote browser container did not become ready at {url}: {last_err}")

    def close(self):
        if self.container_id:
            subprocess.run([self.docker_bin, "rm", "-f", self.container_id],
                           capture_output=True, text=True, check=False)
            self.container_id = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.close()


class RemoteTakeoverBridge:
    """Lightweight HTTP viewer & takeover controller for a headless/remote browser.

    Plug `bridge.hand_over` directly into `Browser(..., hand_over=bridge.hand_over)`.
    When Vidya calls `hand_over(reason)`, the bridge pauses the agent until the
    human finishes interacting via the web UI and clicks "Done — Resume Vidya".
    """

    def __init__(self, backend, host="127.0.0.1", port=0, token=None):
        self.backend = backend
        self.host = host
        # Always require a token: without one, any web page open on this machine could
        # send requests to localhost and drive the browser Vidya controls.
        self.token = token or secrets.token_urlsafe(24)
        self._lock = threading.Lock()
        self._waiting = False
        self._reason = ""
        self._done_event = threading.Event()
        self._server = None
        self._thread = None
        self.port = int(port)

    @property
    def url(self):
        base = f"http://{self.host}:{self.port}/"
        return f"{base}?token={self.token}"

    def start(self):
        bridge = self

        class TakeoverHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _authorized(self, header_only=False):
                # Reject other host names so DNS rebinding cannot reach this server.
                host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
                if host not in {bridge.host.lower(), "127.0.0.1", "localhost", "::1"}:
                    self.send_error(403, "Unexpected Host header.")
                    return False
                auth = self.headers.get("Authorization", "")
                if secrets.compare_digest(auth.encode(), f"Bearer {bridge.token}".encode()):
                    return True
                if not header_only:  # the page and its screenshots load with ?token=
                    for part in urlsplit(self.path).query.split("&"):
                        if secrets.compare_digest(part.encode(), f"token={bridge.token}".encode()):
                            return True
                self.send_error(403, "Invalid or missing takeover token.")
                return False

            def _send(self, code, mime, data):
                self.send_response(code)
                self.send_header("Content-Type", mime)
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if not self._authorized():
                    return
                route = urlsplit(self.path).path
                if route == "/":
                    return self._send(200, "text/html; charset=utf-8", TAKEOVER_HTML.encode("utf-8"))
                if route == "/frame":
                    with bridge._lock:
                        png = bridge.backend.screenshot()
                    return self._send(200, "image/png", png)
                if route == "/status":
                    with bridge._lock:
                        tabs = bridge.backend.tabs() if hasattr(bridge.backend, "tabs") else []
                        payload = dict(url=bridge.backend.url(), waiting=bridge._waiting,
                                       reason=bridge._reason, tabs=tabs)
                    return self._send(200, "application/json", json.dumps(payload).encode("utf-8"))
                self.send_error(404)

            def do_POST(self):
                # Header token plus a JSON content type: browsers cannot send either cross-site
                # without a CORS preflight, which this server never approves.
                if not self._authorized(header_only=True):
                    return
                if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
                    return self._send(415, "application/json", b'{"error":"Use application/json."}')
                route = urlsplit(self.path).path
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length)) if length > 0 else {}
                    if not isinstance(body, dict):
                        raise ValueError("Expected JSON object.")
                except ValueError as exc:
                    return self._send(400, "application/json", json.dumps({"error": str(exc)}).encode())
                with bridge._lock:
                    if route == "/click":
                        if not hasattr(bridge.backend, "mouse_click"):
                            return self._send(501, "application/json", b'{"error":"mouse_click unsupported"}')
                        bridge.backend.mouse_click(body["x"], body["y"])
                    elif route == "/type":
                        if not hasattr(bridge.backend, "type_text"):
                            return self._send(501, "application/json", b'{"error":"type_text unsupported"}')
                        bridge.backend.type_text(str(body.get("text", "")))
                    elif route == "/key":
                        bridge.backend.press(str(body.get("keys", "")))
                    elif route == "/done":
                        bridge._waiting = False
                        bridge._reason = ""
                        bridge._done_event.set()
                    else:
                        return self.send_error(404)
                return self._send(200, "application/json", b'{"ok":true}')

        self._server = ThreadingHTTPServer((self.host, self.port), TakeoverHandler)
        self.port = self._server.server_port
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def hand_over(self, reason, timeout=300.0):
        with self._lock:
            self._waiting = True
            self._reason = str(reason)
            self._done_event.clear()
        print(f"\n[Vidya remote takeover] {reason}\nOpen {self.url} and click 'Done — Resume Vidya'.", flush=True)
        finished = self._done_event.wait(timeout=timeout)
        with self._lock:
            self._waiting = False
            self._reason = ""
        if not finished:
            raise TimeoutError(f"Remote takeover timed out after {timeout:.0f}s.")

    def close(self):
        self._done_event.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
