"""Replaceable public-web search providers for ASTRA.

SearXNG is an optional self-hosted adapter. RSS feeds are optional, explicitly
configured public feeds; neither adapter implies a guaranteed free hosted tier.
"""
from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlencode, urlsplit, urlunsplit
from datetime import datetime, timezone

from .web_fetch import FetchRejected, _request_once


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
        try:
            response = httpx.get(
                self.base_url + "/search",
                params={"q": query, "format": "json", "language": "all"},
                timeout=8.0,
                follow_redirects=False,
                trust_env=False,
                headers={"User-Agent": "ASTRAResearch/1.0"},
            )
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise SearchUnavailable("Configured SearXNG search service is unavailable.") from exc
        hits = []
        for item in payload.get("results", [])[:limit]:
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
                published_at=item.get("publishedDate"),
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
                status, headers, body, final_url = _request_once(feed_url)
                content_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if status < 200 or status >= 300 or content_type not in {
                    "application/rss+xml", "application/atom+xml", "application/xml", "text/xml"
                }:
                    continue
                root = ET.fromstring(body)
            except (FetchRejected, ET.ParseError, OSError, ValueError):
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
    providers = configured_providers()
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
