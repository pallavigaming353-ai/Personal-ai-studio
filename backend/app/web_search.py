"""Replaceable public-web search providers for ASTRA.

SearXNG is an optional self-hosted adapter. RSS feeds are optional, explicitly
configured public feeds; neither adapter implies a guaranteed free hosted tier.
"""
from __future__ import annotations

import os
import re
import time
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Protocol
from http.client import HTTPException as HTTPProtocolError
from urllib.parse import urljoin, urlsplit

from .web_fetch import FetchRejected, _request_once, validate_public_url

_PROVIDER_LOCK = threading.Lock()
_PROVIDER_LAST_CALL: dict[str, float] = {}


def _pace_provider(name: str, minimum_interval: float = 0.5) -> None:
    with _PROVIDER_LOCK:
        now = time.monotonic()
        wait = minimum_interval - (now - _PROVIDER_LAST_CALL.get(name, 0.0))
        if wait > 0:
            time.sleep(wait)
        _PROVIDER_LAST_CALL[name] = time.monotonic()


@dataclass
class SearchHit:
    title: str
    url: str
    snippet: str = ""
    published_at: str | None = None
    provider: str = ""


class SearchProvider(Protocol):
    name: str

    def search(self, query: str, limit: int = 8) -> list[SearchHit]: ...


class SearchUnavailable(RuntimeError):
    pass


class SearXNGProvider:
    name = "searxng"

    def __init__(self, base_url: str):
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("ASTRA_SEARXNG_URL must be an absolute HTTP(S) URL.")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("ASTRA_SEARXNG_URL must be a clean base URL.")
        self.base_url = base_url.rstrip("/")

    def search(self, query: str, limit: int = 8) -> list[SearchHit]:
        # The endpoint is an administrator-configured service, not a user URL.
        import httpx
        payload = None
        last_error = None
        for attempt in range(2):
            try:
                _pace_provider(self.name)
                response = httpx.get(
                    self.base_url + "/search",
                    params={"q": query, "format": "json", "language": "all"},
                    timeout=8.0,
                    follow_redirects=False,
                    trust_env=False,
                    headers={"User-Agent": "ASTRAResearch/1.0"},
                )
                if response.status_code == 429 or response.status_code >= 500:
                    if attempt == 0:
                        time.sleep(0.5)
                        continue
                response.raise_for_status()
                if len(response.content) > 1_000_000:
                    raise SearchUnavailable("Search provider response exceeded the 1 MB limit.")
                payload = response.json()
                break
            except (httpx.HTTPError, ValueError) as exc:
                last_error = exc
                if attempt == 0:
                    time.sleep(0.25)
                    continue
        if payload is None:
            raise SearchUnavailable("Configured SearXNG search service is unavailable.") from last_error
        if not isinstance(payload, dict) or not isinstance(payload.get("results", []), list):
            raise SearchUnavailable("Search provider returned an invalid response.")
        hits = []
        for item in payload.get("results", [])[:limit]:
            if not isinstance(item, dict):
                continue
            url = item.get("url")
            title = item.get("title")
            if not isinstance(url, str) or not isinstance(title, str):
                continue
            try:
                parts = urlsplit(url)
                if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password:
                    continue
            except ValueError:
                continue
            hits.append(SearchHit(
                title=title[:500], url=url,
                snippet=str(item.get("content") or "")[:1000],
                published_at=item.get("publishedDate") if isinstance(item.get("publishedDate"), str) else None,
                provider=self.name,
            ))
        return hits


class RSSFeedProvider:
    name = "rss"

    def __init__(self, feed_urls: list[str]):
        self.feed_urls = feed_urls

    def search(self, query: str, limit: int = 8) -> list[SearchHit]:
        terms = [word.lower() for word in re.findall(r"[\w'-]{2,}", query, re.UNICODE)]
        hits: list[SearchHit] = []
        for feed_url in self.feed_urls[:20]:
            try:
                _pace_provider(self.name, minimum_interval=0.15)
                current_url = feed_url
                for redirect_index in range(4):
                    status, headers, body, final_url = _request_once(current_url, accept="application/rss+xml,application/atom+xml,application/xml,text/xml")
                    if status not in {301, 302, 303, 307, 308}:
                        break
                    location = headers.get("location")
                    if not location:
                        raise FetchRejected("RSS feed redirect had no destination.")
                    current_url = urljoin(current_url, location)
                    validate_public_url(current_url)
                content_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if status < 200 or status >= 300 or content_type not in {
                    "application/rss+xml", "application/atom+xml", "application/xml", "text/xml"
                }:
                    continue
                root = ET.fromstring(body)
            except (FetchRejected, ET.ParseError, OSError, ValueError, HTTPProtocolError):
                continue
            for node in root.iter():
                tag = node.tag.rsplit("}", 1)[-1].lower()
                if tag not in {"item", "entry"}:
                    continue
                fields = {}
                for child in list(node):
                    key = child.tag.rsplit("}", 1)[-1].lower()
                    fields[key] = (child.text or "").strip()
                    if key == "link" and not fields[key]:
                        fields[key] = child.attrib.get("href", "")
                title = fields.get("title", "")
                link = fields.get("link", "")
                summary = fields.get("description") or fields.get("summary") or ""
                haystack = (title + " " + summary).lower()
                if not link or not title or (terms and not any(term in haystack for term in terms)):
                    continue
                hits.append(SearchHit(
                    title=title[:500], url=urljoin_safe(final_url, link),
                    snippet=summary[:1000],
                    published_at=fields.get("pubdate") or fields.get("published") or fields.get("updated"),
                    provider=self.name,
                ))
                if len(hits) >= limit:
                    return hits
        return hits


def urljoin_safe(base: str, link: str) -> str:
    from urllib.parse import urljoin
    return urljoin(base, link)


def configured_providers() -> list[SearchProvider]:
    providers: list[SearchProvider] = []
    searx_url = os.getenv("ASTRA_SEARXNG_URL", "").strip()
    if searx_url:
        providers.append(SearXNGProvider(searx_url))
    feeds = [item.strip() for item in os.getenv("ASTRA_RESEARCH_RSS_FEEDS", "").split(",") if item.strip()]
    if feeds:
        providers.append(RSSFeedProvider(feeds))
    return providers


def discover(query: str, limit: int = 8) -> tuple[list[SearchHit], list[dict]]:
    try:
        providers = configured_providers()
    except ValueError as exc:
        raise SearchUnavailable("Live search provider configuration is invalid.") from exc
    if not providers:
        raise SearchUnavailable(
            "No live search provider is configured. Set ASTRA_SEARXNG_URL to an administrator-managed "
            "SearXNG instance and/or ASTRA_RESEARCH_RSS_FEEDS to comma-separated public RSS/Atom feed URLs."
        )
    hits: list[SearchHit] = []
    diagnostics = []
    seen = set()
    for provider in providers:
        try:
            results = provider.search(query, limit=limit)
            diagnostics.append({"provider": provider.name, "status": "available", "result_count": len(results)})
            for hit in results:
                key = hit.url.split("#", 1)[0].rstrip("/")
                if key not in seen:
                    seen.add(key)
                    hits.append(hit)
        except SearchUnavailable as exc:
            diagnostics.append({"provider": provider.name, "status": "unavailable", "reason": str(exc)})
    return hits[:limit], diagnostics
