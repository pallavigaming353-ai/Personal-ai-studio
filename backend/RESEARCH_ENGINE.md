# ASTRA Live Research Engine

## Current implementation

The live research path is:
1. plan_research() generates bounded queries while preserving the user's original language.
2. web_search.py discovers URLs through configured provider adapters.
3. web_fetch.py resolves public addresses, pins the selected IP for the connection, follows redirects manually, and revalidates each destination.
4. HTML extraction removes active/script-like elements and extracts readable text and selected metadata.
5. evidence_store.ingest_live_source() inserts, reuses, or refreshes evidence in the existing owner/project-scoped PostgreSQL ledger.
6. The existing BM25-style lexical retriever ranks the stored evidence and checks SHA-256 integrity.
7. The existing evidence-answer endpoint drafts a cited response using the configured ASTRA model. Model unavailability does not fabricate a synthesis.

No database migration is required by this implementation.

## Search configuration

Both settings are optional and read from the backend process environment:
- ASTRA_SEARXNG_URL — base URL of an administrator-managed SearXNG instance.
- ASTRA_RESEARCH_RSS_FEEDS — comma-separated list of public RSS/Atom feed URLs.

Example (illustrative values only):

    ASTRA_SEARXNG_URL=http://searxng.internal:8080
    ASTRA_RESEARCH_RSS_FEEDS=https://example.org/news.rss,https://example.net/updates.xml

For SearXNG, enable JSON output in its settings.yml under search.formats, then verify that /search?q=...&format=json returns a JSON result object. JSON output may be disabled on public instances. See https://docs.searxng.org/dev/search_api.html.

SearXNG is open-source software under AGPL-3.0. The software has no API subscription fee, but a self-hosted deployment still consumes compute/network resources. Its upstream search engines may rate-limit or challenge cloud-hosted IP addresses. Public instances are not assumed to be stable or to expose JSON. See https://github.com/searxng/searxng.

RSS/Atom feeds are source-specific and only discover entries published by the configured feeds. They are not general web search.

## Fetch security boundary

The fetcher currently:
- accepts only HTTP(S) on ports 80/443;
- rejects embedded URL credentials;
- resolves hostnames and rejects any non-global destination address;
- connects to the selected resolved IP rather than resolving the hostname again during connection;
- uses TLS certificate verification with the original hostname as SNI;
- validates every redirect and applies a redirect limit;
- limits response bodies to 2 MB and accepts only HTML/XHTML for page extraction;
- uses bounded socket timeouts;
- applies a process-local limit of six research requests per authenticated user per minute and provider request pacing;
- does not execute JavaScript or webpage instructions.

This does not replace network-level egress controls. Deployments should additionally block private, link-local, metadata and internal network ranges at the network boundary.

## Evidence and provenance

Live evidence is stored in the existing astra_evidence_sources table. Existing columns preserve canonical URL, publisher/domain, title, extracted content, SHA-256, publication time, access time and project/owner scope. The provenance note records the discovery query, original URL, provider, extraction quality and bounded metadata.

Same-owner/project canonical URLs are serialized with a PostgreSQL advisory transaction lock. Identical content is reused; changed content refreshes the existing record and hash. The system does not delete previous records or change schema.

Fetched content remains untrusted evidence. The system does not authenticate publishers or promote page text into user memory.

## Current limitations

- No provider is enabled by default. Without one, ASTRA reports that live search is unavailable and continues local evidence retrieval.
- The current research request is synchronous. The frontend reports that the request is running and renders provider/fetch diagnostics after completion; it does not yet stream each backend stage.
- Retrieval is BM25-style lexical ranking, not semantic/vector retrieval.
- Source freshness is surfaced as a date-based signal and a small ranking adjustment; it is not a guarantee that content remains current.
- Citation labels are checked against retrieved source IDs. Claim-to-excerpt entailment is not automatically proven.
- Search result snippets are discovery metadata only; source evidence is obtained from fetched pages.
- The research request limiter is in-memory and process-local; horizontally scaled deployments need a shared limiter for a global quota.
- A real preview acceptance test still requires a configured provider and a successful authenticated run against the preview service.

## Required environment setup

Set the optional search variables on the preview API service only after choosing and operating the search endpoint/feed URLs. Do not set them on production. No API key, paid search plan, or new database schema is required by the current code.