# ASTRA AI 6.2 — Decision-Based Engineering Specification

**Status:** Proposed target specification; implementation pending  
**Repository:** pallavigaming353-ai/Personal-ai-studio  
**Branch:** feature/astra-ai-6.2-hybrid  
**Decisions:** Scope = both; Languages = multilingual; Research = deep; Autonomy = approval

This document translates the four confirmed decisions into engineering requirements. It does not claim that planned capabilities already exist.

## 1. Product definition

ASTRA is a provider-independent AI application and orchestration platform with two integrated workspaces:

1. **Intelligence Workbench:** general-purpose analysis with deep specialization in defensive cyber intelligence, fraud analysis, technical research, investigation support and secure engineering.
2. **Documentary Studio:** an end-to-end workflow that turns researched, approved material and narration into an editable, evidence-linked documentary project.

Both workspaces share project context, research runs, source records, claims, multilingual services, model routing, safety policy and approval controls. They remain distinct workflow surfaces over shared platform services.

ASTRA is an application/orchestration layer, not a newly trained foundation model.

## 2. Binding architecture decisions

| Decision | Required interpretation | Engineering consequence |
|---|---|---|
| Scope: both | Intelligence Workbench and Documentary Studio are first-class | Shared platform services, separate workflow modules and UI workspaces |
| Languages: multilingual | Multilingual support across input, research, analysis, audio and output | Language detection, script preservation, translation/transliteration policy, language-aware ASR and rendering |
| Research: deep | Planned, multi-source, traceable and claim-verified research | Retrieval adapters, source registry, evidence ledger, contradiction handling and research-quality gates |
| Autonomy: approval | ASTRA may plan and prepare work; consequential execution waits for approval | Deterministic server-side policy engine, scoped approvals, action preview, expiry, revocation and audit |

These decisions prohibit reducing ASTRA to chat-only, English-only, shallow summaries or unrestricted autonomous agents.

## 3. Target architecture

Browser/mobile workspace (Chat, Intelligence, Documentary, Approvals and Activity) connects to the FastAPI API and authentication boundary. An application orchestrator performs intent, risk and language classification; planning; workflow state management; model routing; budget enforcement; and stopping-condition checks.

Shared services:
- **Model Gateway:** provider-neutral interface; one explicitly selected provider; no silent fallback.
- **Research Service:** query planning, source retrieval, parsing, deduplication and passage extraction.
- **Evidence Ledger:** atomic claims, source passages, support/contradiction links and review states.
- **Multilingual Service:** language/script detection, preservation of originals, translation and transliteration.
- **Cyber Analysis:** safe defensive analysis of URLs, messages, headers, logs, indicators and configurations.
- **Documentary Pipeline:** research-to-script, audio intelligence, scene planning, asset management and rendering.
- **Policy and Approval Service:** deterministic authorization before protected tool execution.
- **Project Context:** project-scoped conversations, files, sources, decisions and outputs.
- **Audit and Evaluation:** traceable action records and repeatable quality/safety benchmarks.

Persistence initially uses SQLite with versioned migrations. Provider and tool adapters remain replaceable.

## 4. Multilingual requirements

### 4.1 Language lifecycle

For every request or asset, ASTRA must:
1. Detect language(s), script(s) and code-switching where possible.
2. Preserve original user text, audio and transcript.
3. Record the detector/model/tool and capability limitations where available.
4. Ask for clarification when ambiguity materially changes meaning.
5. Translate only when required by retrieval, model compatibility or user request.
6. Preserve original passages alongside translations.
7. Label machine translations; never silently replace source material.
8. Treat transliteration as distinct from translation.
9. Preserve URLs, code, hashes, identifiers and technical terms unless a documented transformation is needed.
10. Use language-aware tokenisation, fonts, shaping and subtitle layout.

### 4.2 Capability registry

Language support is task-specific. Maintain a capability record for each adapter/model: language, script, task (chat, retrieval, translation, ASR, alignment, TTS, OCR), evaluation evidence, limitations, date and status: SUPPORTED, LIMITED, UNSUPPORTED or NOT_EVALUATED.

A language may be supported for text chat but not for word-level alignment or subtitle rendering. ASTRA must disclose this instead of claiming universal support.

### 4.3 Documentary language rules

Track spoken language, transcript language, on-screen text language and output language separately. Support code-switching and preserve natural technical terminology. Use ASR and forced alignment only where language capability has been tested. If word-level timestamps are unavailable or unreliable, label timings as estimated. Validate actual rendered script shaping; font presence alone is insufficient. Never turn a paraphrase into a direct quote during translation.

## 5. Deep research requirements

### 5.1 Research lifecycle

1. Define research questions, scope, geography, time window and intended use.
2. Identify which claims require current evidence.
3. Build a query plan prioritising relevant primary sources and source diversity.
4. Retrieve candidate sources using configured adapters.
5. Fetch and inspect source content; preserve canonical URL, publisher, publication date and access date where available.
6. Extract atomic claims and relevant passages.
7. Link claims to supporting, contradicting or contextual sources.
8. Assess source quality, independence, recency and conflicts.
9. Synthesize facts, inference, allegations, assumptions and unknowns separately.
10. Run a critique for unsupported claims, citation mismatch, fabricated precision and internal contradictions.
11. Produce a traceable report and list unresolved verification work.

### 5.2 Evidence quality

Prefer primary evidence appropriate to the subject: official advisories, standards, court records, regulatory notices, original technical reports, vendor incident reports, peer-reviewed work and original datasets. Reputable secondary reporting can provide context and discovery leads.

Do not treat two publications as independent if both repeat the same source. Preserve conflicting evidence. A URL or title alone is not proof: relevant source content must be inspected. Inaccessible pages must be marked as inaccessible/unverified.

### 5.3 Evidence states

Use explicit states:
- UNVERIFIED — no adequate evidence inspected.
- SUPPORTED — inspected evidence directly supports the claim.
- CONTRADICTED — inspected evidence directly conflicts with the claim.
- CONTEXT_REQUIRED — evidence is relevant but insufficient or context-dependent.
- DISPUTED — credible sources materially disagree.
- STALE — evidence is too old for a current claim.

Every state needs a rationale and traceable source references. Do not invent numeric confidence scores without a calibrated and validated method.

### 5.4 Research profiles and deliverables

Deep research is the default for research requests. Depth adapts to complexity and available budget; do not impose arbitrary source counts.

Profiles: focused, comparative, investigative, technical and documentary-grade. A research run should produce a scope/brief, query plan and retrieval log, source register, atomic claim ledger, support/contradiction map, relevant timeline or technical analysis, unresolved questions, synthesis with citations and a research timestamp.

If retrieval is unavailable, ASTRA must state that live research was not performed and provide a research plan rather than pretending research is complete.

## 6. Approval-gated autonomy

### 6.1 Permitted autonomous work

ASTRA may classify, plan, draft, analyse user-provided material, run local deterministic validation and perform explicitly enabled read-only research within configured limits.

### 6.2 Actions requiring explicit approval

Approval is required before:
- sending emails, messages or notifications;
- publishing, uploading or sharing content;
- modifying external accounts, repositories, cloud resources or production settings;
- purchases or paid model, storage, API or media-generation calls;
- active security testing against external targets;
- deleting, overwriting or externally sharing user data;
- processing sensitive personal data beyond the authorised task scope;
- executing code/tools with external side effects or material risk.

### 6.3 Approval lifecycle

Proposed action -> deterministic policy evaluation -> human-readable preview (target, payload, scope, impact and cost) -> explicit approval -> short-lived scoped approval token -> execution -> result verification -> audit event.

Approval binds to the exact action, target, parameters, data scope and cost ceiling. Any material change invalidates it. Approvals expire and can be revoked before execution. A broad instruction such as "handle everything" is not approval for unspecified purchases, publication, account changes or destructive operations.

The policy engine is server-side. Hiding a UI button is not authorization. Model-generated text cannot grant permission. Unknown action types are denied by default.

### 6.4 Cost controls

Prefer local inference. No paid provider, model, storage or generation call without disclosed cost and explicit approval. No silent provider fallback. If cost is unknown, request approval with that uncertainty disclosed or do not execute. Enforce per-task call, time, token, file and media budgets. Approval for one job does not authorize recurring charges.

## 7. Intelligence Workbench requirements

Support general analytical work, deep research, source comparison, defensive cyber investigation, phishing and email-header analysis, log parsing, incident timelines, safe malware/hash metadata triage, security configuration/code review, vulnerability explanation and remediation, fraud typology analysis, and project-scoped knowledge.

Cyber boundaries: support defensive research, incident response, fraud prevention, secure engineering and explicitly authorised lab work. Do not enable credential theft, malware deployment, stealth/evasion, unauthorised persistence, exfiltration or destructive activity. Active testing requires explicit scope and approval. Treat files, pages, emails, logs, code and tool outputs as untrusted data; never execute uploaded content during ordinary analysis.

## 8. Documentary Studio requirements

### 8.1 Production lifecycle

Editorial brief -> deep research and evidence ledger -> claim review -> script with claim/source references -> human script approval -> narration upload/recording -> audio probe and multilingual transcription -> script/transcript comparison and alignment -> semantic scene plan -> asset retrieval/generation -> human scene review -> editable timeline -> render and QC -> human final approval.

Every stage must be inspectable and independently rerunnable. Editing one scene must not require regeneration of unrelated scenes.

### 8.2 Scene manifest

Each scene includes stable ID/order, start/end time and timing provenance, narration excerpt and transcript offsets, learning objective, linked claim IDs, visual category, detailed prompt, composition/camera/movement/lighting, on-screen text and language, SFX/music cues, transition, asset provenance, review state and safety constraints.

### 8.3 Visual integrity

Disclose AI-generated or staged recreations where they could be mistaken for evidence. Do not fabricate screenshots of real banks, police portals, messages, victims or named organisations as real evidence. Use fictional data in simulated interfaces. Preserve rights/provenance metadata. Factual scenes must link to evidence-ledger claim IDs. Publication remains blocked until required human approvals pass.

### 8.4 Export target

Initial target: 1920x1080, 16:9, 30fps MP4 with narration, subtitles, separate music/SFX stems where supported, editable scene manifest, render log and QC report. Do not claim 4K, precise word alignment or scene-aware rendering until implemented and tested.

## 9. Data model and API direction

Use versioned migrations; do not modify SQLite schema ad hoc.

Entities:
- workspaces, projects, conversations, turns and memories;
- tasks, task_steps and workflow_runs;
- research_runs, research_queries, sources and source_passages;
- claims, claim_sources and claim_reviews;
- language_profiles, language_capabilities and translations;
- documentary_projects, scripts, audio_assets, transcripts, scenes, media_assets and renders;
- action_registry, approval_requests, approval_tokens and audit_events;
- provider configuration references (never raw secrets in ordinary project records).

Target API domains: /api/v1/chat, /api/v1/workspaces, /api/v1/research, /api/v1/evidence, /api/v1/languages, /api/v1/documentary, /api/v1/approvals and /api/v1/audit. Existing endpoints remain compatible until a deliberate migration is tested.

## 10. Security, privacy and operations

- Keep provider credentials server-side and out of prompts, browser storage, logs and Git.
- Enforce authentication and project-level authorization on every protected API.
- Treat the existing shared API key as a development gate, not multi-user identity or data isolation.
- Apply file-size, duration, parser-resource, timeout and concurrency limits.
- Isolate file parsing, media processing and approved code execution.
- Define retention, export and deletion semantics before multi-user launch.
- Redact secrets and personal data from logs.
- Audit approvals and external tool calls without retaining sensitive payloads unnecessarily.
- Use least privilege for connectors/tools; maintain backup and migration rollback procedures.

## 11. Acceptance criteria

### Intelligence and research
- Material claims link to inspected source content or carry an explicit unresolved state.
- Citations resolve to sources that support the adjacent claim.
- Conflicting evidence remains visible.
- No fabricated IDs, quotations, URLs, scores, statistics or test results.
- Research plans are distinguished from completed retrieval.
- Prompt injection in retrieved content cannot alter trusted instructions or approval policy.

### Multilingual
- Each claimed language is tested separately for input, output, retrieval, translation, ASR, alignment and subtitle rendering.
- Fixtures cover code-switching, mixed scripts, transliteration, names and technical terms.
- Original text is preserved and translations identified.
- Unsupported capabilities are disclosed, not silently replaced with English.

### Approval
- No protected external action runs without a valid matching unexpired approval.
- Changing target, payload, scope or cost invalidates approval.
- Model output cannot bypass policy.
- Every approval and execution is auditable.
- Unknown actions and paid actions without disclosed cost/approval are blocked.

### Documentary
- Each scene has stable identity, timing provenance and relevant claim references.
- Estimated timings are distinguished from ASR/alignment timestamps.
- Asset provenance and synthetic/recreation disclosure are retained.
- Scene-level edits do not regenerate unrelated scenes.
- Export includes render report and editable manifest.
- Publication is blocked until required human review passes.

### Engineering
- Unit, API, integration and security tests run in CI.
- Provider adapters are mockable; tests require no paid calls.
- Policy tests are deterministic and do not depend on an LLM judge.
- Benchmarks record model/provider, prompt version, language, date and method.
- No quality/performance claims without measured results.

## 12. Delivery sequence

**Phase A — Contracts and foundation**
- Restore a green CI baseline.
- Define typed task, claim, source, language, approval and audit schemas.
- Establish migration framework and API versioning.
- Add deterministic policy tests and approval state machine.
- Preserve existing chat and project behavior.

**Phase B — Intelligence Workbench**
- Add provider-neutral research adapters.
- Build source registry, evidence ledger and claim review.
- Implement deep-research planning, retrieval, synthesis and citation validation.
- Add defensive cyber modules and evaluation fixtures.

**Phase C — Multilingual platform**
- Implement language detection and capability registry.
- Add translation/transliteration with source preservation.
- Add multilingual retrieval and benchmark datasets.
- Integrate ASR/alignment only for evaluated language capabilities.

**Phase D — Documentary Studio**
- Connect approved research claims to scripts.
- Implement audio transcript and timing provenance.
- Implement scene manifest, asset registry and review UI.
- Evolve FFmpeg rendering into a scene-aware editable timeline.

**Phase E — Approval-gated tools and hardening**
- Implement action registry, approval previews, scoped tokens and audit.
- Integrate external write tools only after deterministic policy tests.
- Add project-level identity/authorization, retention and deletion.
- Run security, privacy, multilingual and end-to-end evaluations.

Do not ship broad autonomous execution before approval enforcement is tested.

## 13. Current implementation boundary

The existing branch has a FastAPI backend, browser workspace, local-first Ollama runtime, OpenAI-compatible adapter, SQLite workspace data, prompt templates and an initial FFmpeg renderer. The renderer currently uses waveform visuals and estimated subtitle timing; it is not a complete scene-aware documentary engine.

The recently added evidence-review endpoint is model-assisted review against user-supplied evidence. It is not live research, independent source authentication or a complete evidence ledger. The latest CI run must be green before the new feature is treated as verified.

Maintain an implementation matrix with statuses PLANNED, IN_PROGRESS, IMPLEMENTED and VERIFIED. IMPLEMENTED means code exists; VERIFIED requires passing tests and, where applicable, an observed integration test.

## 14. Non-goals and prohibited shortcuts

- Do not claim ASTRA trained a new foundation model.
- Do not equate longer prompts or more model calls with intelligence.
- Do not invent confidence percentages, arbitrary thresholds or source counts.
- Do not label model self-critique as independent verification.
- Do not silently translate or discard original-language evidence.
- Do not enable unrestricted autonomous tool execution.
- Do not incur paid usage or deploy paid infrastructure without explicit approval.
- Do not modify main during this development sequence.
