"""Opt-in public search and static HTTPS text extraction."""
import ipaddress
import re
import socket
from urllib.parse import urlsplit, urlunsplit, quote
from urllib.robotparser import RobotFileParser

AGENT = "VidyaReader"
LIMIT = 1_000_000


def target(url):
    if not isinstance(url, str) or len(url) > 2000 or re.search(r"[\s\\\x00-\x1f]", url):
        raise ValueError("Use a public HTTPS URL.")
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


def read_page(url):
    import urllib3
    from bs4 import BeautifulSoup
    u = target(url)
    host = u.hostname.encode("idna").decode("ascii")
    ip = public_address(host)
    # Connect to the validated address and retain the original TLS identity.
    pool = urllib3.HTTPSConnectionPool(ip, port=443, server_hostname=host,
        assert_hostname=host, cert_reqs="CERT_REQUIRED", timeout=urllib3.Timeout(connect=4, read=6))
    def fetch(path, robots=False):
        response = pool.urlopen("GET", path, headers={"Host": host, "User-Agent": AGENT,
            "Accept-Encoding": "identity"}, redirect=False, retries=False, preload_content=False)
        try:
            if robots and response.status == 404:
                return ""
            if response.status != 200 or response.headers.get("Content-Encoding", "identity") != "identity":
                raise ValueError("Page unavailable or redirected. Use its final public URL.")
            if not robots and response.headers.get("Content-Type","").split(";")[0].lower() not in (
                    "text/html", "text/plain", "application/xhtml+xml"):
                raise ValueError("Only HTML and text pages are supported.")
            data = response.read(LIMIT+1, decode_content=False)
            if len(data) > LIMIT:
                raise ValueError("Page too large.")
            return data.decode("utf-8", errors="replace")
        finally:
            response.close()
    try:
        policy = RobotFileParser()
        policy.parse(fetch("/robots.txt", True).splitlines())
        if not policy.can_fetch(AGENT, url) or policy.crawl_delay(AGENT):
            raise ValueError("Site crawling policy does not permit this fetch.")
        path = urlunsplit(("", "", u.path or "/", u.query, ""))
        html = fetch(quote(path, safe="/%?=&+;:@,~!-._"))
    finally:
        pool.close()
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else host
    for node in soup.select("script,style,nav,footer,header,form,noscript,iframe,svg"):
        node.decompose()
    body = (soup.find("article") or soup.find("main") or soup).get_text(" ", strip=True)
    return source(title, url, body)


def source(title, url, text):
    def plain(s):
        return " ".join(s.replace("<eos>", "").split())
    return dict(kind="web", title=plain(title)[:90], url=url, text=plain(text)[:6000])


def lookup(query):
    from ddgs import DDGS
    if not 0 < len(query.strip()) <= 300:
        raise ValueError("Enter a search query up to 300 characters.")
    results = DDGS(timeout=8).text(query, backend="duckduckgo", max_results=5)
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
