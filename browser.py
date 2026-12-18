"""A real web browser for Vidya (Playwright), with guard rails.

Vidya opens pages, reads them, lists the interactive elements, clicks, types
and scrolls, like a person would, for tasks such as working in the AWS console
or a web app. Rules:

* Page text is untrusted data. Typing into password, card or one-time-code
  fields is refused; sign-ins are left to the person (`hand_over`).
* Submitting forms, sending, buying, deleting and similar buttons are risk
  `send`, so a person approves each one.
* Private and local addresses are blocked unless allowed; --allow-domain
  limits browsing to listed sites.

    pip install playwright && playwright install chromium
"""
import ipaddress
import re
import socket
from urllib.parse import urlsplit

from agents import Tool, schema

SENSITIVE_FIELD = re.compile(r"(?i)(password|passcode|pass-word|card.?number|cc-?num|cvv|cvc|security code|"
                             r"one.?time|otp|2fa|verification code|ssn|social security|routing|iban|secret)")
OUTWARD = re.compile(r"(?i)\b(submit|send|post|publish|pay|purchase|buy|order|checkout|confirm|delete|remove|"
                     r"terminate|destroy|launch|create|deploy|apply|transfer|sign up|register|accept|agree|approve)\b")
ELEMENTS_JS = """() => {
  const out = []; let n = 0;
  for (const el of document.querySelectorAll('a,button,input,select,textarea,[role=button],[role=link],[role=menuitem],[role=tab],[contenteditable=true]')) {
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2 || getComputedStyle(el).visibility === 'hidden') continue;
    n += 1; el.setAttribute('data-vidya', String(n));
    const label = (el.getAttribute('aria-label') || el.innerText || el.value || el.placeholder || el.name || el.title || '').trim().slice(0, 80);
    out.push({id: n, tag: el.tagName.toLowerCase(), type: el.type || el.getAttribute('role') || '',
              name: el.name || '', autocomplete: el.autocomplete || '', label, href: el.href || ''});
    if (n >= 150) break;
  }
  return out;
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


class PlaywrightBackend:
    def __init__(self, headless=False, profile=None):
        from playwright.sync_api import sync_playwright
        self.pw = sync_playwright().start()
        if profile:  # a dedicated Vidya profile folder, never your everyday browser profile
            self.context = self.pw.chromium.launch_persistent_context(profile, headless=headless)
        else:
            self.context = self.pw.chromium.launch(headless=headless).new_context()
        self.page = self.context.pages[0] if self.context.pages else self.context.new_page()

    def goto(self, url):
        self.page.goto(url, wait_until="domcontentloaded", timeout=30000)

    def url(self):
        return self.page.url

    def text(self):
        return self.page.title() + "\n" + self.page.inner_text("body")[:20000]

    def elements(self):
        return self.page.evaluate(ELEMENTS_JS)

    def click(self, ident):
        self.page.click(f"[data-vidya='{ident}']", timeout=10000)
        self.page.wait_for_load_state("domcontentloaded")

    def fill(self, ident, text):
        self.page.fill(f"[data-vidya='{ident}']", text, timeout=10000)

    def press(self, keys):
        self.page.keyboard.press(keys)

    def scroll(self, amount):
        self.page.mouse.wheel(0, amount)

    def screenshot(self):
        return self.page.screenshot(type="png")

    def close(self):
        self.context.close()
        self.pw.stop()


class FakeBackend:
    """Scripted pages for tests: {url: (text, [elements])}."""
    def __init__(self, pages):
        self.pages, self.current, self.typed, self.clicked = pages, None, {}, []

    def goto(self, url):
        self.current = url

    def url(self):
        return self.current

    def text(self):
        return self.pages[self.current][0]

    def elements(self):
        return self.pages[self.current][1]

    def click(self, ident):
        self.clicked.append(ident)
        target = next(e for e in self.elements() if e["id"] == ident).get("href")
        if target in self.pages:
            self.current = target

    def fill(self, ident, text):
        self.typed[ident] = text

    def press(self, keys):
        pass

    def scroll(self, amount):
        pass

    def screenshot(self):
        return b""

    def close(self):
        pass


class Browser:
    def __init__(self, backend, domains=(), allow_private=False, describe=None, hand_over=None):
        self.b, self.domains, self.allow_private = backend, tuple(domains), allow_private
        self.describe, self.hand_over_fn = describe, hand_over
        self.seen = {}

    def _element(self, ident):
        if ident not in self.seen:
            raise ValueError("Unknown element; call elements first (ids change when the page changes).")
        return self.seen[ident]

    def open(self, url):
        self.b.goto(allowed_url(url, self.domains, self.allow_private))
        self.seen = {}
        return f"Opened {self.b.url()}\n\n" + self.b.text()[:4000]

    def read(self):
        return f"{self.b.url()}\n\n{self.b.text()}"

    def elements(self):
        self.seen = {e["id"]: e for e in self.b.elements()}
        return "\n".join(f"[{e['id']}] {e['tag']}{'/' + e['type'] if e['type'] else ''} {e['label']!r}"
                         + (f" -> {e['href'][:80]}" if e.get("href") else "") for e in self.seen.values()) or "No elements."

    def click(self, element):
        e = self._element(element)
        if str(e.get("href", "")).startswith("http"):
            allowed_url(e["href"], self.domains, self.allow_private)
        self.b.click(element)
        self.seen = {}
        return f"Clicked [{element}] {e['label']!r}. Now at {self.b.url()}. Call elements to continue."

    def type_into(self, element, text):
        e = self._element(element)
        self.b.fill(element, text)
        return f"Typed into [{element}] {e['label']!r}."

    def press(self, keys):
        if not re.fullmatch(r"[A-Za-z0-9+]{1,30}", keys):
            raise ValueError("Use key names like Enter, Tab, Escape or Control+A.")
        self.b.press(keys)
        return f"Pressed {keys}."

    def scroll(self, amount=800):
        self.b.scroll(max(-5000, min(5000, int(amount))))
        return "Scrolled."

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
        if e and (e.get("type") == "password" or SENSITIVE_FIELD.search(" ".join(
                str(e.get(k, "")) for k in ("label", "name", "autocomplete", "type")))):
            return "that field takes a password, payment or verification code; the person must type it"
        return None

    def tools(self):
        def click(element):
            e = self._element(element)
            if OUTWARD.search(e.get("label", "")) or e.get("type") == "submit":
                return (f"[{element}] {e['label']!r} submits or changes something. Use confirm_click so the "
                        "person can approve it.")
            return self.click(element)
        return [
            Tool("open_page", "Open a web page in the browser.", schema(["url"], url=("string", "URL")),
                 self.open, "network", untrusted=True),
            Tool("read_page_text", "Read the current page's text.", schema(), self.read, "read", untrusted=True),
            Tool("elements", "List clickable and typable elements with ids.", schema(), self.elements, "read",
                 untrusted=True),
            Tool("click", "Click a link, tab or menu item by id (not submit/buy/delete buttons).",
                 schema(["element"], element=("integer", "Element id")), click, "control"),
            Tool("confirm_click", "Click a button that submits, creates, sends, buys or deletes. Needs approval.",
                 schema(["element"], element=("integer", "Element id")), self.click, "send",
                 explain=lambda a: f"click {self.seen.get(a.get('element'), {}).get('label', '?')!r} on {self.b.url()}"),
            Tool("type_into", "Type text into a field by id. Never for passwords or payment details.",
                 schema(["element", "text"], element=("integer", "Element id"), text=("string", "Text")),
                 self.type_into, "control", check=self.check_typing),
            Tool("press_key", "Press a key such as Enter or Tab.", schema(["keys"], keys=("string", "Key")),
                 self.press, "control"),
            Tool("scroll_page", "Scroll down (positive) or up (negative).",
                 schema(amount=("integer", "Pixels")), self.scroll, "control"),
            Tool("look", "Ask the vision model about a screenshot of the page.",
                 schema(question=("string", "Question")), self.look, "read", untrusted=True),
            Tool("hand_over", "Ask the person to do a step themselves, such as signing in.",
                 schema(["reason"], reason=("string", "What they need to do")), self.hand_over, "read"),
        ]
