"""Opt-in public search and static HTTPS text extraction."""
import ipaddress
import re
import socket
from urllib.parse import quote, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser
import zlib

AGENT = "VidyaReader"
LIMIT = 1_000_000
REDIRECTS = {301, 302, 303, 307, 308}


def public_input(value):
    from safety import has_secret, normalize_text, redact
    from urllib.parse import unquote
    decoded = normalize_text(unquote(value))
    if has_secret(decoded) or redact(decoded) != decoded:
        raise ValueError("Remove private keys, passwords or payment data before web use.")


def target(url):
    if not isinstance(url, str) or len(url) > 2000 or re.search(r"[\s\\\x00-\x1f]", url):
        raise ValueError("Use a public HTTPS URL.")
    public_input(url)
    u = urlsplit(url)
    if (u.scheme != "https" or not u.hostname or u.username is not None
            or u.password is not None or u.port not in (None, 443) or "%" in u.hostname):
        raise ValueError("Only public HTTPS pages on port 443 are supported.")
    return u


def public_address(host):
    records = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    for record in records:
        addr = ipaddress.ip_address(record[4][0])
        if not addr.is_global or addr.is_multicast or addr.is_reserved or getattr(addr, "ipv4_mapped", None):
            raise ValueError("Non-public destination blocked.")
    return records[0][4][0]


def _decode_body(data, encoding):
    enc = (encoding or "identity").split(",")[0].strip().lower()
    if enc in ("", "identity"):
        raw = data
    elif enc == "gzip":
        try:
            decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
            raw = decomp.decompress(data, LIMIT + 1)
            if len(raw) > LIMIT or decomp.unconsumed_tail:
                raise ValueError("Page too large.")
        except zlib.error as exc:
            raise ValueError("Invalid gzip response.") from exc
    else:
        raise ValueError("Unsupported content encoding.")
    if len(raw) > LIMIT:
        raise ValueError("Page too large.")
    return raw.decode("utf-8", errors="replace")


def read_page(url, max_redirects=3):
    import urllib3
    from bs4 import BeautifulSoup
    current = url
    for hop in range(max_redirects + 1):
        u = target(current)
        host = u.hostname.encode("idna").decode("ascii")
        ip = public_address(host)
        # Connect to the validated address and retain the original TLS identity.
        pool = urllib3.HTTPSConnectionPool(ip, port=443, server_hostname=host,
            assert_hostname=host, cert_reqs="CERT_REQUIRED", timeout=urllib3.Timeout(connect=4, read=6))
        def fetch(path, robots=False):
            response = pool.urlopen("GET", path, headers={"Host": host, "User-Agent": AGENT,
                "Accept-Encoding": "gzip, identity"}, redirect=False, retries=False, preload_content=False)
            try:
                if robots and response.status == 404:
                    return None, ""
                if not robots and response.status in REDIRECTS:
                    location = response.headers.get("Location")
                    if not location:
                        raise ValueError("Page redirected without Location.")
                    return urljoin(current, location), None
                if response.status != 200:
                    raise ValueError("Page unavailable or redirected. Use its final public URL.")
                if not robots and response.headers.get("Content-Type", "").split(";")[0].lower() not in (
                        "text/html", "text/plain", "application/xhtml+xml"):
                    raise ValueError("Only HTML and text pages are supported.")
                data = response.read(LIMIT + 1, decode_content=False)
                if len(data) > LIMIT:
                    raise ValueError("Page too large.")
                return None, _decode_body(data, response.headers.get("Content-Encoding", "identity"))
            finally:
                response.close()
        try:
            policy = RobotFileParser()
            _, robots_text = fetch("/robots.txt", True)
            policy.parse(robots_text.splitlines())
            if not policy.can_fetch(AGENT, current) or policy.crawl_delay(AGENT):
                raise ValueError("Site crawling policy does not permit this fetch.")
            path = urlunsplit(("", "", u.path or "/", u.query, ""))
            redirect_to, html = fetch(quote(path, safe="/%?=&+;:@,~!-._"))
        finally:
            pool.close()
        if redirect_to is not None:
            if hop >= max_redirects:
                raise ValueError("Too many redirects.")
            current = redirect_to
            continue
        soup = BeautifulSoup(html, "html.parser")
        title = soup.title.get_text(" ", strip=True) if soup.title else host
        for node in soup.select("script,style,nav,footer,header,form,noscript,iframe,svg"):
            node.decompose()
        body = (soup.find("article") or soup.find("main") or soup).get_text(" ", strip=True)
        return source(title, current, body)
    raise ValueError("Too many redirects.")


def source(title, url, text):
    def plain(s):
        return " ".join(s.replace("<eos>", "").split())
    return dict(kind="web", title=plain(title)[:90], url=url, text=plain(text)[:6000])


BACKENDS = ("bing", "duckduckgo", "google", "brave")

# A question needs the web when it asks for something current or for something to be looked up.
# Plain "search" is not enough: "write a function to search a list" is a coding question.
WEB_INTENT = re.compile(
    r"(?i)\b(latest|newest|current(ly)?|recent(ly)?|today'?s?|this (week|month|year)|right now|news|"
    r"release notes?|documentation|docs|price|weather|score|look (it |this |that )?up|google|"
    r"search (for|the web|the internet|online|it)|browse|web ?scrap\w*|scrape|on the (web|internet)|online)\b"
    r"|https?://")
FOLLOW_UP = re.compile(r"(?i)^\W*(can you |could you |please |pls )?(search|look|find|check|web ?scrap\w*|scrape|"
                       r"browse|google)\b")


def wants_web(messages):
    """True when the latest user message asks for current information or a web lookup."""
    question = messages[-1].get("content", "") if messages and isinstance(messages[-1], dict) else ""
    return isinstance(question, str) and not question.lstrip().startswith("/") and bool(WEB_INTENT.search(question))


def web_query(messages):
    """A search query from the conversation. A short follow-up ("can you search it?") borrows the topic
    from the previous user message."""
    users = [m["content"] for m in messages if isinstance(m, dict) and m.get("role") == "user"
             and isinstance(m.get("content"), str)]
    query = users[-1].strip() if users else ""
    if len(users) > 1 and (len(query.split()) <= 6 or FOLLOW_UP.match(query)):
        query = users[-2].strip() + " " + query
    filler = r"(?i)\b(can you|could you|please|pls|and|tell me|give me|for me|find|search( for)?|look up|webscrape|scrape)\b"
    query = re.sub(r"\s+", " ", re.sub(filler, " ", query)).strip(" ?.!")
    return query[:300] or (users[-1][:300] if users else "")


def lookup(query):
    public_input(query)
    from ddgs import DDGS
    if not 0 < len(query.strip()) <= 300:
        raise ValueError("Enter a search query up to 300 characters.")
    results, last = [], None
    for backend in BACKENDS * 2:  # engines fail for a while at times (DuckDuckGo did in Dec 2026): try each twice
        try:
            results = DDGS(timeout=8).text(query, backend=backend, max_results=5)
        except Exception as exc:
            last = exc
            continue
        if results:
            break
    if not results and last:
        raise last
    rows = []
    for result in results:
        url = result.get("href", "")
        try:
            target(url)
        except ValueError:
            continue
        rows.append(source(result.get("title") or url, url, result.get("body") or ""))
    return rows


def research(command, argument, event):
    try:
        if command == "/read":
            results = [read_page(argument)]
        else:
            results = lookup(argument)
            if command == "/research":
                for idx, row in enumerate(results[:2]):
                    if event.is_set():
                        break
                    try:
                        page = read_page(row["url"])
                        if page["text"]:
                            results[idx] = page
                    except Exception:
                        continue  # Keep the attributed search snippet when the page is unavailable.
        if not results:
            raise ValueError("No results")
        return results
    except ImportError as exc:
        raise ValueError("Install requirements-extras.txt for web access.") from exc
    except Exception as exc:
        raise ValueError("No readable web results. Check the URL, site rules or connection.") from exc
