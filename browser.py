"""A real web browser for Vidya (local or remote Playwright), with guard rails.

Vidya opens pages, reads them, lists the interactive elements (including open
Shadow DOM and same-origin iframes), clicks, selects options, types, manages
tabs, and scrolls, like a person would, for tasks such as working in the AWS
console or a web app. Rules:

* Page text is untrusted data. Typing into password, card or one-time-code
  fields is refused (including via press_key on a focused sensitive field);
  sign-ins are left to the person (`hand_over`).
* Submitting forms, sending, buying, deleting and similar buttons are risk
  `send`, so a person approves each one.
* Private and local addresses are blocked unless allowed, both before
  navigation and after redirects; --allow-domain limits browsing to listed sites.

    pip install playwright && playwright install chromium
"""
import ipaddress
import re
import socket
import time
from urllib.parse import urlsplit

from agents import Tool, schema

SENSITIVE_FIELD = re.compile(r"(?i)(password|passcode|pass-word|card.?number|cc-?num|cvv|cvc|security code|"
                             r"one.?time|otp|2fa|verification code|ssn|social security|routing|iban|secret)")
OUTWARD = re.compile(r"(?i)\b(submit|send|post|publish|pay|purchase|buy|order|checkout|confirm|delete|remove|"
                     r"terminate|destroy|launch|create|deploy|apply|transfer|sign up|register|accept|agree|approve)\b")
SAFE_NAV_KEYS = {"Tab", "Shift+Tab", "Escape", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight",
                 "PageUp", "PageDown", "Home", "End"}

ELEMENTS_JS = """(maxElements = 200) => {
  const out = []; let n = 0;
  const selector = 'a,button,input,select,textarea,[role=button],[role=link],[role=menuitem],[role=tab],[contenteditable=true]';
  function walk(root, framePath) {
    if (!root || n >= maxElements) return;
    let nodes;
    try { nodes = root.querySelectorAll('*'); } catch (_) { return; }
    for (const el of nodes) {
      if (n >= maxElements) break;
      if (el.matches && el.matches(selector)) {
        const r = el.getBoundingClientRect();
        const style = getComputedStyle(el);
        if (r.width >= 2 && r.height >= 2 && style.visibility !== 'hidden' && style.display !== 'none') {
          n += 1;
          el.setAttribute('data-vidya', String(n));
          const tag = el.tagName.toLowerCase();
          const label = (el.getAttribute('aria-label') || el.innerText || el.value || el.placeholder
                         || el.name || el.title || '').trim().replace(/\\s+/g, ' ').slice(0, 80);
          const item = {
            id: n, tag, type: el.type || el.getAttribute('role') || '',
            name: el.name || '', autocomplete: el.autocomplete || '',
            label, href: el.href || '', frame: framePath
          };
          if (tag === 'select') {
            item.options = Array.from(el.options || []).slice(0, 30).map(o => ({
              value: o.value, label: (o.text || '').trim().slice(0, 60), selected: !!o.selected
            }));
          }
          if (typeof el.checked === 'boolean' && (el.type === 'checkbox' || el.type === 'radio')) {
            item.checked = el.checked;
          }
          if (el.disabled) item.disabled = true;
          out.push(item);
        }
      }
      if (el.shadowRoot) walk(el.shadowRoot, framePath);
      if (el.tagName === 'IFRAME') {
        try {
          if (el.contentDocument) walk(el.contentDocument, framePath ? framePath + '>' + (el.name || el.id || 'iframe') : (el.name || el.id || 'iframe'));
        } catch (_) {}
      }
    }
  }
  walk(document, '');
  return out;
}"""

ACTIVE_ELEMENT_JS = """() => {
  let el = document.activeElement;
  while (el) {
    if (el.shadowRoot && el.shadowRoot.activeElement) {
      el = el.shadowRoot.activeElement;
      continue;
    }
    if (el.tagName === 'IFRAME') {
      try {
        if (el.contentDocument && el.contentDocument.activeElement) {
          el = el.contentDocument.activeElement;
          continue;
        }
      } catch (_) {}
    }
    break;
  }
  if (!el || el === document.body || el === document.documentElement) return null;
  const label = (el.getAttribute('aria-label') || el.placeholder || el.name || el.title || '').trim().slice(0, 80);
  return {tag: el.tagName.toLowerCase(), type: el.type || el.getAttribute('role') || '',
          name: el.name || '', autocomplete: el.autocomplete || '', label};
}"""


def allowed_url(url, domains=(), allow_private=False):
    u = urlsplit(url)
    if u.scheme not in ("https", "http") or not u.hostname:
        raise ValueError("Only http(s) pages can be opened.")
    host = u.hostname.lower()
    if domains and not any(host == d or host.endswith("." + d) for d in domains):
        raise ValueError(f"{host} is not in the allowed sites: {', '.join(domains)}.")
    if not allow_private:
        for record in socket.getaddrinfo(host, u.port or 443, type=socket.SOCK_STREAM):
            addr = ipaddress.ip_address(record[4][0])
            if not addr.is_global:
                raise ValueError("Private or local addresses are blocked (use --allow-private for local apps).")
    if u.scheme == "http" and not allow_private:
        raise ValueError("Use https:// for public sites.")
    return url


def _is_sensitive_element(e):
    if not e:
        return False
    return bool(e.get("type") == "password" or SENSITIVE_FIELD.search(
        " ".join(str(e.get(k, "")) for k in ("label", "name", "autocomplete", "type"))))


class PlaywrightBackend:
    def __init__(self, headless=False, profile=None, max_elements=200, text_limit=24000):
        from playwright.sync_api import sync_playwright
        self.max_elements = max_elements
        self.text_limit = text_limit
        self.pw = sync_playwright().start()
        self._browser = None
        if profile:  # a dedicated Vidya profile folder, never your everyday browser profile
            self.context = self.pw.chromium.launch_persistent_context(profile, headless=headless)
        else:
            self._browser = self.pw.chromium.launch(headless=headless)
            self.context = self._browser.new_context()
        self.page = self.context.pages[0] if self.context.pages else self.context.new_page()

    def _locator(self, ident):
        sel = f"[data-vidya='{ident}']"
        loc = self.page.locator(sel)
        if loc.count() > 0:
            return loc.first
        for frame in self.page.frames:
            floc = frame.locator(sel)
            if floc.count() > 0:
                return floc.first
        return loc.first

    def goto(self, url):
        self.page.goto(url, wait_until="domcontentloaded", timeout=30000)

    def url(self):
        return self.page.url

    def text(self):
        return self.page.title() + "\n" + self.page.inner_text("body")[:self.text_limit]

    def elements(self):
        return self.page.evaluate(ELEMENTS_JS, self.max_elements)

    def active_element(self):
        try:
            return self.page.evaluate(ACTIVE_ELEMENT_JS)
        except Exception:
            return None

    def click(self, ident):
        self._locator(ident).click(timeout=10000)
        self.page.wait_for_load_state("domcontentloaded")

    def mouse_click(self, x, y):
        self.page.mouse.click(float(x), float(y))

    def fill(self, ident, text):
        self._locator(ident).fill(text, timeout=10000)

    def type_text(self, text):
        self.page.keyboard.type(text)

    def select(self, ident, value):
        loc = self._locator(ident)
        try:
            loc.select_option(value=value, timeout=10000)
        except Exception:
            loc.select_option(label=value, timeout=10000)

    def press(self, keys):
        self.page.keyboard.press(keys)

    def scroll(self, amount):
        self.page.mouse.wheel(0, amount)

    def go_back(self):
        self.page.go_back(wait_until="domcontentloaded", timeout=15000)

    def go_forward(self):
        self.page.go_forward(wait_until="domcontentloaded", timeout=15000)

    def wait(self, text=None, seconds=1.0):
        ms = int(max(0.1, min(15.0, float(seconds))) * 1000)
        if text:
            self.page.get_by_text(text).first.wait_for(state="visible", timeout=ms)
        else:
            self.page.wait_for_timeout(ms)

    def tabs(self):
        pages = self.context.pages
        return [dict(index=i, url=p.url, title=p.title(), active=(p is self.page))
                for i, p in enumerate(pages)]

    def switch_tab(self, index):
        pages = self.context.pages
        if not 0 <= index < len(pages):
            raise ValueError(f"Tab index {index} out of range (0..{len(pages) - 1}).")
        self.page = pages[index]
        self.page.bring_to_front()

    def new_tab(self, url=None):
        self.page = self.context.new_page()
        if url:
            self.goto(url)

    def close_tab(self, index=None):
        pages = self.context.pages
        if len(pages) <= 1:
            raise ValueError("Cannot close the last open tab.")
        target = self.page if index is None else pages[index]
        target.close()
        remaining = self.context.pages
        if target is self.page and remaining:
            self.page = remaining[-1]

    def screenshot(self):
        return self.page.screenshot(type="png")

    def close(self):
        self.context.close()
        if self._browser is not None:
            self._browser.close()
        self.pw.stop()


class FakeBackend:
    """Scripted pages for tests: {url: (text, [elements])}."""
    def __init__(self, pages, redirects=None, png=b""):
        self.pages = pages
        self.redirects = dict(redirects or {})
        self.current = None
        self.typed, self.clicked, self.selected = {}, [], {}
        self.pressed, self.pointer_clicks, self.raw_typed = [], [], []
        self.history, self.hist_pos = [], -1
        self._tabs = [None]
        self._tab_idx = 0
        self.focused = None
        self._png = png

    def goto(self, url):
        final = self.redirects.get(url, url)
        self.current = final
        self._tabs[self._tab_idx] = final
        self.history = self.history[:self.hist_pos + 1] + [final]
        self.hist_pos = len(self.history) - 1

    def url(self):
        return self.current

    def text(self):
        return self.pages.get(self.current, ("", []))[0]

    def elements(self):
        return self.pages.get(self.current, ("", []))[1]

    def active_element(self):
        return self.focused

    def click(self, ident):
        self.clicked.append(ident)
        elem = next(e for e in self.elements() if e["id"] == ident)
        self.focused = elem
        target = elem.get("href")
        if target:
            final = self.redirects.get(target, target)
            if final in self.pages or target in self.redirects:
                self.goto(target)

    def mouse_click(self, x, y):
        self.pointer_clicks.append((x, y))

    def fill(self, ident, text):
        self.typed[ident] = text
        self.focused = next((e for e in self.elements() if e["id"] == ident), None)

    def type_text(self, text):
        self.raw_typed.append(text)

    def select(self, ident, value):
        self.selected[ident] = value

    def press(self, keys):
        self.pressed.append(keys)

    def scroll(self, amount):
        pass

    def go_back(self):
        if self.hist_pos > 0:
            self.hist_pos -= 1
            self.current = self.history[self.hist_pos]
            self._tabs[self._tab_idx] = self.current

    def go_forward(self):
        if self.hist_pos + 1 < len(self.history):
            self.hist_pos += 1
            self.current = self.history[self.hist_pos]
            self._tabs[self._tab_idx] = self.current

    def wait(self, text=None, seconds=1.0):
        if text and text not in self.text():
            raise TimeoutError(f"Timed out waiting for text: {text}")

    def tabs(self):
        return [dict(index=i, url=u or "about:blank", title=(self.pages.get(u, ("", []))[0].splitlines()[0] if u in self.pages else ""),
                     active=(i == self._tab_idx)) for i, u in enumerate(self._tabs)]

    def switch_tab(self, index):
        if not 0 <= index < len(self._tabs):
            raise ValueError(f"Tab index {index} out of range.")
        self._tab_idx = index
        self.current = self._tabs[index]

    def new_tab(self, url=None):
        self._tabs.append(None)
        self._tab_idx = len(self._tabs) - 1
        self.current = None
        if url:
            self.goto(url)

    def close_tab(self, index=None):
        if len(self._tabs) <= 1:
            raise ValueError("Cannot close the last open tab.")
        idx = self._tab_idx if index is None else index
        if not 0 <= idx < len(self._tabs):
            raise ValueError(f"Tab index {idx} out of range.")
        self._tabs.pop(idx)
        self._tab_idx = min(self._tab_idx, len(self._tabs) - 1)
        self.current = self._tabs[self._tab_idx]

    def screenshot(self):
        return self._png

    def close(self):
        pass


class Browser:
    def __init__(self, backend, domains=(), allow_private=False, describe=None, hand_over=None, open_chars=8000):
        self.b, self.domains, self.allow_private = backend, tuple(domains), allow_private
        self.describe, self.hand_over_fn = describe, hand_over
        self.open_chars = open_chars
        self.seen = {}
        self._last_element = None

    def _element(self, ident):
        if ident not in self.seen:
            raise ValueError("Unknown element; call elements first (ids change when the page changes).")
        return self.seen[ident]

    def _verify_current_url(self):
        current = self.b.url()
        if not current or current == "about:blank":
            return
        try:
            allowed_url(current, self.domains, self.allow_private)
        except ValueError as exc:
            try:
                self.b.goto("about:blank")
            except Exception:
                pass
            self.seen = {}
            raise ValueError(f"Blocked redirect to {current}: {exc}") from exc

    def _format_element(self, e):
        line = f"[{e['id']}] {e['tag']}{'/' + e['type'] if e['type'] else ''} {e['label']!r}"
        if e.get("href"):
            line += f" -> {e['href'][:80]}"
        if e.get("options"):
            opts = ", ".join(o.get("label") or o.get("value", "") for o in e["options"][:8])
            line += f" [options: {opts}]"
        if e.get("frame"):
            line += f" (frame: {e['frame']})"
        return line

    def _preview(self, limit=12):
        try:
            items = self.b.elements()
        except Exception:
            self.seen = {}
            return ""
        self.seen = {e["id"]: e for e in items}
        if not items:
            return ""
        lines = [self._format_element(e) for e in items[:limit]]
        more = f"\n... ({len(items) - limit} more; call elements to filter)" if len(items) > limit else ""
        return "\n\nInteractive elements:\n" + "\n".join(lines) + more

    def open(self, url):
        self.b.goto(allowed_url(url, self.domains, self.allow_private))
        self._verify_current_url()
        self._last_element = None
        preview = self._preview()
        return f"Opened {self.b.url()}\n\n" + self.b.text()[:self.open_chars] + preview

    def read(self):
        return f"{self.b.url()}\n\n{self.b.text()}"

    def elements(self, query=None):
        self.seen = {e["id"]: e for e in self.b.elements()}
        lines = [(e, self._format_element(e)) for e in self.seen.values()]
        if not lines:
            return "No elements."
        q = (query or "").strip().lower()
        if q:
            tokens = [t for t in re.findall(r"[a-z0-9_.-]+", q) if t]
            matched = []
            for e, line in lines:
                blob = " ".join(str(e.get(k, "")) for k in ("label", "name", "href", "tag", "type")).lower()
                if q in blob or any(tok in blob for tok in tokens):
                    matched.append(line)
            if matched:
                return "\n".join(matched)
            return f"No elements matched {query!r}; top elements on page:\n" + "\n".join(l for _, l in lines[:20])
        return "\n".join(l for _, l in lines)

    def click(self, element):
        e = self._element(element)
        if str(e.get("href", "")).startswith("http"):
            allowed_url(e["href"], self.domains, self.allow_private)
        self.b.click(element)
        self._verify_current_url()
        self._last_element = e
        preview = self._preview()
        return f"Clicked [{element}] {e['label']!r}. Now at {self.b.url()}." + preview

    def type_into(self, element, text):
        e = self._element(element)
        self.b.fill(element, text)
        self._last_element = e
        return f"Typed into [{element}] {e['label']!r}."

    def select_option(self, element, value):
        e = self._element(element)
        if not hasattr(self.b, "select"):
            raise ValueError("This browser backend does not support select_option.")
        self.b.select(element, value)
        self._last_element = e
        return f"Selected {value!r} in [{element}] {e['label']!r}."

    def press(self, keys):
        if not re.fullmatch(r"[A-Za-z0-9+]{1,30}", keys):
            raise ValueError("Use key names like Enter, Tab, Escape or Control+A.")
        self.b.press(keys)
        return f"Pressed {keys}."

    def scroll(self, amount=800):
        self.b.scroll(max(-5000, min(5000, int(amount))))
        return "Scrolled."

    def navigate_history(self, direction):
        if direction == "back":
            self.b.go_back()
        elif direction == "forward":
            self.b.go_forward()
        else:
            raise ValueError("direction must be 'back' or 'forward'.")
        self._verify_current_url()
        self.seen = {}
        self._last_element = None
        return f"Navigated {direction}. Now at {self.b.url()}."

    def wait_for(self, text=None, seconds=1.0):
        secs = max(0.1, min(15.0, float(seconds)))
        if hasattr(self.b, "wait"):
            self.b.wait(text=text, seconds=secs)
        else:
            time.sleep(secs)
        return f"Waited for {text!r}." if text else f"Waited {secs:.1f}s."

    def manage_tabs(self, action, index=None, url=None):
        if not hasattr(self.b, "tabs"):
            raise ValueError("This browser backend does not support tab management.")
        if action == "list":
            rows = [f"[{t['index']}]{'*' if t['active'] else ''} {t['url']} {t['title']!r}" for t in self.b.tabs()]
            return "\n".join(rows) or "No tabs."
        if action == "new":
            target = allowed_url(url, self.domains, self.allow_private) if url else None
            self.b.new_tab(target)
            if target:
                self._verify_current_url()
            self.seen = {}
            return f"Opened new tab at {self.b.url() or 'about:blank'}."
        if action == "switch":
            if index is None:
                raise ValueError("Provide tab index to switch to.")
            self.b.switch_tab(int(index))
            self._verify_current_url()
            self.seen = {}
            return f"Switched to tab {index} ({self.b.url()})."
        if action == "close":
            self.b.close_tab(int(index) if index is not None else None)
            self.seen = {}
            return f"Closed tab. Active tab is now {self.b.url()}."
        raise ValueError("action must be list, new, switch, or close.")

    def look(self, question="Describe this page."):
        if not self.describe:
            return "No vision model configured; use read and elements instead."
        return self.describe(self.b.screenshot(), question)

    def hand_over(self, reason):
        if self.hand_over_fn:
            self.hand_over_fn(reason)
            return "The person finished the step. Call read or elements to continue."
        return "Ask the person to do this step themselves: " + reason

    # Guard checks -------------------------------------------------------------
    def check_typing(self, args):
        e = self.seen.get(args.get("element"))
        if _is_sensitive_element(e):
            return "that field takes a password, payment or verification code; the person must type it"
        return None

    def check_press_key(self, args):
        keys = str(args.get("keys", ""))
        if keys in SAFE_NAV_KEYS:
            return None
        active = self.b.active_element() if hasattr(self.b, "active_element") else None
        if _is_sensitive_element(active) or _is_sensitive_element(self._last_element):
            return "a sensitive field (password, payment or verification code) is focused; use hand_over instead"
        return None

    def tools(self):
        def click(element):
            e = self._element(element)
            text_blob = " ".join(str(e.get(k, "")) for k in ("label", "name"))
            if OUTWARD.search(text_blob) or e.get("type") == "submit":
                return (f"[{element}] {e['label']!r} submits or changes something. Use confirm_click so the "
                        "person can approve it.")
            return self.click(element)
        return [
            Tool("open_page", "Open a web page in the browser.", schema(["url"], url=("string", "URL")),
                 self.open, "network", untrusted=True),
            Tool("read_page_text", "Read the current page's text.", schema(), self.read, "read", untrusted=True),
            Tool("elements", "List clickable and typable elements with ids (including iframes and Shadow DOM).",
                 schema(query=("string", "Optional keyword to filter elements")), self.elements, "read", untrusted=True),
            Tool("click", "Click a link, tab or menu item by id (not submit/buy/delete buttons).",
                 schema(["element"], element=("integer", "Element id")), click, "control"),
            Tool("confirm_click", "Click a button that submits, creates, sends, buys or deletes. Needs approval.",
                 schema(["element"], element=("integer", "Element id")), self.click, "send",
                 explain=lambda a: f"click {self.seen.get(a.get('element'), {}).get('label', '?')!r} on {self.b.url()}"),
            Tool("type_into", "Type text into a field by id. Never for passwords or payment details.",
                 schema(["element", "text"], element=("integer", "Element id"), text=("string", "Text")),
                 self.type_into, "control", check=self.check_typing),
            Tool("select_option", "Select an option in a <select> dropdown by value or visible label.",
                 schema(["element", "value"], element=("integer", "Element id"), value=("string", "Option value or label")),
                 self.select_option, "control"),
            Tool("press_key", "Press a key such as Enter or Tab.", schema(["keys"], keys=("string", "Key")),
                 self.press, "control", check=self.check_press_key),
            Tool("scroll_page", "Scroll down (positive) or up (negative).",
                 schema(amount=("integer", "Pixels")), self.scroll, "control"),
            Tool("navigate_history", "Go back or forward in browser history.",
                 schema(["direction"], direction=("string", "back or forward", {"enum": ["back", "forward"]})),
                 self.navigate_history, "control"),
            Tool("wait_for", "Wait for text to appear or pause briefly for dynamic content.",
                 schema(text=("string", "Optional visible text to wait for"), seconds=("number", "Max seconds (0.1-15)")),
                 self.wait_for, "read"),
            Tool("manage_tabs", "List, open, switch, or close browser tabs.",
                 schema(["action"], action=("string", "list, new, switch, or close", {"enum": ["list", "new", "switch", "close"]}),
                        index=("integer", "Tab index for switch/close"), url=("string", "Optional URL for new tab")),
                 self.manage_tabs, "control"),
            Tool("look", "Ask the vision model about a screenshot of the page.",
                 schema(question=("string", "Question")), self.look, "read", untrusted=True),
            Tool("hand_over", "Ask the person to do a step themselves, such as signing in.",
                 schema(["reason"], reason=("string", "What they need to do")), self.hand_over, "read"),
        ]
