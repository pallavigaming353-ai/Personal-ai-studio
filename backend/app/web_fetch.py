"""Bounded public-web fetching with DNS-pinned connections and manual redirects.

Only HTTP(S) pages resolving exclusively to globally routable IP addresses are fetched.
Every redirect is revalidated and connected to a previously validated IP address.
"""
from __future__ import annotations

import ipaddress
import socket
import ssl
from html.parser import HTMLParser
from http.client import HTTPConnection, HTTPSConnection
from urllib.parse import urljoin, urlsplit, urlunsplit
from datetime import datetime, timezone
from typing import Any

MAX_RESPONSE_BYTES = 2_000_000
MAX_REDIRECTS = 4
REQUEST_TIMEOUT_SECONDS = 12
ALLOWED_CONTENT_TYPES = {"text/html", "application/xhtml+xml"}


class FetchRejected(ValueError):
    """The URL or response violated the public-web fetch policy."""


class _PinnedHTTPConnection(HTTPConnection):
    def __init__(self, host: str, port: int, pinned_ip: str, timeout: float):
        super().__init__(host, port, timeout=timeout)
        self.pinned_ip = pinned_ip

    def connect(self):
        self.sock = socket.create_connection((self.pinned_ip, self.port), self.timeout)


class _PinnedHTTPSConnection(HTTPSConnection):
    def __init__(self, host: str, port: int, pinned_ip: str, timeout: float):
        super().__init__(host, port, timeout=timeout)
        self.pinned_ip = pinned_ip

    def connect(self):
        raw = socket.create_connection((self.pinned_ip, self.port), self.timeout)
        context = ssl.create_default_context()
        self.sock = context.wrap_socket(raw, server_hostname=self.host)


def _resolve_public(host: str, port: int) -> list[str]:
    try:
        literal = ipaddress.ip_address(host)
        addresses = [str(literal)]
    except ValueError:
        try:
            records = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise FetchRejected("The destination hostname could not be resolved.") from exc
        addresses = list(dict.fromkeys(record[4][0] for record in records))
    if not addresses:
        raise FetchRejected("The destination hostname has no address records.")
    parsed = [ipaddress.ip_address(value.split("%", 1)[0]) for value in addresses]
    if any(not address.is_global for address in parsed):
        raise FetchRejected("The destination resolves to a non-public or restricted IP address.")
    return addresses


def validate_public_url(url: str) -> tuple[str, int, str, str]:
    try:
        parts = urlsplit(url)
        if parts.scheme.lower() not in {"http", "https"}:
            raise FetchRejected("Only HTTP and HTTPS URLs are supported.")
        if not parts.hostname or parts.username or parts.password:
            raise FetchRejected("The URL must contain a hostname and no embedded credentials.")
        host = parts.hostname.encode("idna").decode("ascii").lower()
        port = parts.port or (443 if parts.scheme.lower() == "https" else 80)
        if port not in {80, 443}:
            raise FetchRejected("Only standard HTTP and HTTPS ports are permitted.")
        addresses = _resolve_public(host, port)
        path = parts.path or "/"
        if parts.query:
            path += "?" + parts.query
        return parts.scheme.lower(), port, host, path
    except (UnicodeError, ValueError) as exc:
        if isinstance(exc, FetchRejected):
            raise
        raise FetchRejected("The URL is malformed or not permitted.") from exc


class _ReadableHTML(HTMLParser):
    BLOCKED = {"script", "style", "noscript", "svg", "canvas", "iframe", "form"}
    BLOCKS = {"p", "div", "article", "section", "main", "br", "li", "h1", "h2", "h3", "h4", "tr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocked_depth = 0
        self.parts: list[str] = []
        self.meta: dict[str, str] = {}
        self.title_parts: list[str] = []
        self.in_title = False
        self.canonical: str | None = None

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag in self.BLOCKED:
            self.blocked_depth += 1
            return
        if self.blocked_depth:
            return
        if tag == "title":
            self.in_title = True
        if tag == "meta":
            key = (values.get("property") or values.get("name") or "").lower()
            value = values.get("content", "").strip()
            if key and value and len(value) <= 500 and len(self.meta) < 30:
                self.meta[key] = value
        if tag == "link" and "canonical" in (values.get("rel") or "").lower():
            self.canonical = values.get("href")
        if tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.BLOCKED and self.blocked_depth:
            self.blocked_depth -= 1
        if tag == "title":
            self.in_title = False
        if tag in self.BLOCKS and not self.blocked_depth:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.blocked_depth:
            return
        clean = " ".join(data.split())
        if not clean:
            return
        if self.in_title:
            self.title_parts.append(clean)
        self.parts.append(clean)


def _request_once(url: str, accept: str = "text/html,application/xhtml+xml") -> tuple[int, dict[str, str], bytes, str]:
    scheme, port, host, path = validate_public_url(url)
    ip = _resolve_public(host, port)[0]
    connection_cls = _PinnedHTTPSConnection if scheme == "https" else _PinnedHTTPConnection
    connection = connection_cls(host, port, ip, REQUEST_TIMEOUT_SECONDS)
    try:
        connection.putrequest("GET", path, skip_host=True, skip_accept_encoding=True)
        host_header = f"[{host}]" if ":" in host else host
        default_port = 443 if scheme == "https" else 80
        if port != default_port:
            host_header = f"{host_header}:{port}"
        connection.putheader("Host", host_header)
        connection.putheader("User-Agent", "ASTRAResearchBot/1.0 (+public-web-research)")
        connection.putheader("Accept", accept)
        connection.putheader("Accept-Encoding", "identity")
        connection.putheader("Connection", "close")
        connection.endheaders()
        response = connection.getresponse()
        headers = {key.lower(): value for key, value in response.getheaders()}
        body = response.read(MAX_RESPONSE_BYTES + 1)
        if len(body) > MAX_RESPONSE_BYTES:
            raise FetchRejected("The webpage exceeded the 2 MB response limit.")
        return response.status, headers, body, url
    finally:
        connection.close()


def fetch_and_extract(url: str) -> dict[str, Any]:
    current = url
    redirects = 0
    while True:
        status, headers, body, fetched_url = _request_once(current)
        if status in {301, 302, 303, 307, 308}:
            location = headers.get("location")
            if not location or redirects >= MAX_REDIRECTS:
                raise FetchRejected("The webpage exceeded the redirect limit or returned an invalid redirect.")
            current = urljoin(current, location)
            validate_public_url(current)
            redirects += 1
            continue
        if status < 200 or status >= 300:
            raise FetchRejected(f"The webpage returned HTTP {status}.")
        content_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type not in ALLOWED_CONTENT_TYPES:
            raise FetchRejected("The webpage did not return an allowed HTML content type.")
        charset = "utf-8"
        try:
            raw = body.decode(charset, errors="replace")
        except LookupError:
            raw = body.decode("utf-8", errors="replace")
        parser = _ReadableHTML()
        parser.feed(raw)
        text = " ".join(" ".join(parser.parts).split())
        if len(text) < 200:
            raise FetchRejected("The webpage contained too little readable text to use as evidence.")
        import hashlib
        from urllib.parse import urlsplit as _split
        extracted_content = text[:100000]
        digest = hashlib.sha256(extracted_content.encode("utf-8")).hexdigest()
        canonical = urljoin(fetched_url, parser.canonical) if parser.canonical else fetched_url
        try:
            _, _, canonical_host, _ = validate_public_url(canonical)
            if canonical_host != urlsplit(fetched_url).hostname:
                canonical = fetched_url
        except FetchRejected:
            canonical = fetched_url
        published = next((parser.meta[key] for key in (
            "article:published_time", "datepublished", "date", "pubdate"
        ) if parser.meta.get(key)), None)
        return {
            "original_url": url,
            "final_url": fetched_url,
            "canonical_url": canonical,
            "domain": _split(fetched_url).hostname,
            "title": " ".join(parser.title_parts)[:500] or parser.meta.get("og:title") or None,
            "published_at": published,
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "content": extracted_content,
            "content_sha256": digest,
            "content_type": content_type,
            "extraction_status": "EXTRACTED",
            "extraction_quality": "usable" if len(text) >= 1000 else "limited",
            "metadata": parser.meta,
        }
