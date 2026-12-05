# ASTRA Intelligence Core 6.2 — Architecture & Engineering Specification

**Status:** Proposed implementation specification  
**Repository:** `pallavigaming353-ai/Personal-ai-studio`  
**Target branch:** `feature/astra-ai-6.2-hybrid`  
**Product:** ASTRA AI 6.2 / ASTRA Intelligence Core (AIC)  
**Primary specialization:** Cyber intelligence, defensive cybersecurity research, digital investigation, and documentary production.

This document defines the intended architecture and acceptance criteria. It does not claim that planned capabilities are already implemented.

---

## 1. Product objective

ASTRA is a general-purpose AI work platform with a deep specialization in cyber intelligence and investigative documentary production. It must be judged by verified task outcomes, not by confident tone, agreeable behaviour, or claims of being superior to other models.

The product has two connected outcomes:

1. **Intelligence workbench:** understand problems, research evidence, analyse technical mechanisms, challenge incorrect assumptions, and recommend defensible solutions.
2. **Documentary production studio:** convert approved research and narration audio into accurate, understandable, scene-synchronised documentary assets and an editable video project.

The default audience for Decode Cyber Crime content is the general public. The research underneath must still meet professional technical standards.

## 2. Non-negotiable principles

- Truth over agreement. Challenge a user's conclusion when evidence or logic does not support it.
- Evidence over plausibility. Never fabricate citations, incidents, statistics, quotes, technical behaviour, test results, or tool execution.
- Calibrated uncertainty. Distinguish verified facts, user-provided claims, assumptions, estimates, inferences, and unknowns.
- Correctability. Accept new evidence, revise conclusions, and disclose material corrections.
- Safe cyber capability. Support defensive research, fraud prevention, incident response, secure engineering, and explicitly authorized testing. Do not enable credential theft, malware deployment, stealth, evasion, persistence, or unauthorized access.
- Permission before consequential actions. External writes, publication, purchases, account changes, destructive operations, and actions involving personal data require explicit authorization. Pre-approved reversible actions may later be allowed within a narrowly defined policy.
- Privacy by design. Minimize retained data, protect credentials, isolate workspaces, define retention and deletion behaviour, and never put provider secrets in browser storage or prompts.
- Human publication gate. Research and documentary outputs remain drafts until reviewed and approved by a human.
- No surprise spending. No paid provider, model, storage, or generation call without a clearly disclosed cost and user approval.
- Provider independence. ASTRA owns task planning and quality controls; model and media providers are replaceable adapters.

## 3. Current baseline (verified from this branch)

The branch currently includes:

- FastAPI backend, browser workspace, provider-independent runtime adapter, and local-first Ollama mode.
- OpenAI-compatible provider mode with explicit provider selection and no automatic fallback.
- SQLite-backed conversations, projects, and user-managed memory.
- Prompt templates for research briefs, scripts, scene plans, Shorts, and SEO.
- A local FFmpeg audio-to-video endpoint that accepts narration audio and a script.
- The current video renderer probes audio duration, estimates subtitle timing by script word count, and renders a navy 1920x1080/30fps background with an animated waveform and subtitles.

Important current limitations:

- The renderer does **not** perform speech recognition, forced alignment, semantic scene detection, AI footage generation, scene-specific asset selection, or true narration-to-shot matching.
- Subtitle timings are estimates, not measured word or sentence timestamps.
- The model runtime is a gateway to a configured model; ASTRA is not a newly trained foundation model.
- The current prompt templates are not a substitute for live research, citations, independent verification, or automated safety enforcement.
- Existing README and source files must be treated as the baseline; future work must preserve working features unless a change is explicitly approved.

Before feature work, run the existing test suite and record its result. Do not claim a test passed unless it was actually run.

## 4. Target high-level architecture

Use a modular, provider-independent design. The orchestrator coordinates specialist components; it must not blindly call every model for every request.

### 4.1 Request lifecycle

1. **Input normalization:** validate text, attachments, language, requested output, and user permissions.
2. **Intent and task classification:** classify task type, complexity, risk, freshness requirements, and required evidence.
3. **Planning:** create a bounded task plan with expected outputs and stopping conditions.
4. **Execution:** route to only the required model, retrieval source, analysis tool, or media adapter.
5. **Verification:** check claims, calculations, code/tests, citations, policy constraints, and output completeness.
6. **Response composition:** produce a useful answer with uncertainty and source traceability.
7. **Audit and persistence:** store only permitted task metadata and user-approved memory; log tool actions without secrets.

### 4.2 Logical modules

| Module | Responsibility | Initial implementation direction |
|---|---|---|
| Orchestrator | Task classification, planning, routing, budgets, stopping | Python service layer |
| Model Gateway | Provider-neutral chat/model calls and capability metadata | Extend existing runtime adapter |
| Reasoning & Critique | Decompose tasks, challenge assumptions, critique drafts | Structured prompts and bounded model calls; later specialist models |
| Research & Retrieval | Search, fetch, parse, deduplicate, retrieve, cite | Pluggable search adapters and local RAG |
| Evidence Ledger | Claim-to-source mapping, dates, confidence, contradictions | SQLite tables and typed schemas |
| Cyber Analysis | Safe URL/file/log/header/config analysis and incident timelines | Isolated analyzers with defensive-only boundaries |
| Memory & Projects | User-controlled memory, project-scoped knowledge, retention | Extend existing SQLite store |
| Safety & Permissions | Input trust boundaries, policy checks, approval gates | Deterministic policy layer before tool execution |
| Evaluation | Repeatable benchmark cases and human-reviewed scoring | Versioned JSONL test sets and reports |
| Documentary Studio | Research-to-script-to-scene pipeline | Separate documentary services |
| Audio Intelligence | Probe, transcribe, diarize where appropriate, align words/sentences | FFmpeg/FFprobe + pluggable ASR/aligner |
| Visual Director | Convert timed narration to shot plan and generation prompts | Structured scene-plan schema |
| Media Adapters | Image/video generation, stock/media retrieval, local tools | Provider adapters; optional/local-first |
| Timeline Composer | Assemble media, narration, captions, music and SFX | FFmpeg first; editable project manifest |

### 4.3 Model routing

Model routing must be capability- and policy-driven, not brand-driven.

For each configured provider/model, maintain metadata such as:
- supported input/output modalities;
- context capacity where known;
- tool/function support where known;
- latency and observed reliability;
- cost class and free-tier constraints;
- allowed data classification;
- task benchmark results and evaluation date.

Routing rules:
- Simple requests use one suitable model.
- Complex reasoning may use a planner plus a separate critic when expected quality gain justifies the extra latency/cost.
- Research claims require retrieved evidence; model memory alone is not evidence.
- Coding changes require tests or an explicit statement that tests could not be run.
- No silent provider fallback and no hidden paid calls.
- If no configured model meets the task's requirements, explain the limitation rather than pretending.

## 5. Evidence, research, and answer quality

### 5.1 Evidence ledger

Every material research claim should be represented as a record with:
- claim text and normalized claim identifier;
- source title, publisher, canonical URL, source type;
- publication date and access date where available;
- relevant excerpt or location in source;
- whether the source is primary, official, peer-reviewed, reputable secondary, or unverified;
- claims supported and claims contradicted;
- verification status: `UNVERIFIED`, `SUPPORTED`, `CONTRADICTED`, `CONTEXT_REQUIRED`;
- confidence rationale and reviewer status.

Do not manufacture a numeric confidence score without a calibrated method. A label must include a reason and be traceable to evidence.

### 5.2 Research workflow

- Define scope, time window, geography, and questions.
- Prefer primary sources: advisories, technical reports, court records, official statements, vendor analyses, standards, and original research.
- Cross-check important claims against independent sources.
- Preserve disagreement and source limitations.
- Separate confirmed incident facts from attribution hypotheses and general attack explanations.
- Record the date of research; current threat claims can become stale.
- If no browsing/retrieval connector is available, output a research plan and mark claims requiring verification. Do not imply that research was completed.

### 5.3 Response quality contract

For complex work, responses should include only relevant sections from:
- conclusion;
- facts and evidence;
- assumptions and unknowns;
- analysis and root cause;
- recommended action and trade-offs;
- validation steps;
- risks and limitations;
- sources.

The system must be able to say "I don't know" or request one critical missing detail. Do not expose private chain-of-thought; provide concise reasoning summaries, evidence, and conclusions.

## 6. Cyber intelligence and security boundaries

Initial supported defensive workflows:
- suspicious URL/domain triage without visiting unsafe destinations by default;
- email/header and phishing indicator analysis;
- log parsing and incident timeline construction;
- malware/hash metadata triage using safe, non-executing methods;
- security configuration and code review;
- vulnerability explanation, impact assessment, and remediation;
- threat advisory and IOC extraction with provenance;
- fraud typology analysis and user-protection guidance;
- authorized lab demonstrations with explicit scope and safe targets.

Controls:
- Treat files, webpages, emails, logs, code, and tool output as untrusted data.
- Never execute uploaded files as part of analysis.
- Use isolated, resource-limited workers for parsers and media processing.
- Require explicit target ownership/scope before active security testing.
- Block instructions for credential theft, malware, evasion, unauthorized persistence, exfiltration, or destructive actions.
- Redact secrets, tokens, personal identifiers, and financial data from logs and generated examples.
- Keep an audit trail for tool calls, approvals, and results.

## 7. Documentary Studio: research-to-publication pipeline

The documentary pipeline must be staged, inspectable, and revision-friendly:

1. Topic brief and editorial objective.
2. Research plan and source collection.
3. Evidence ledger and claim verification.
4. Technical explanation and audience-level mapping.
5. Script draft with claim/source references.
6. Human script approval.
7. Audio upload and audio analysis.
8. Timed transcript and narration segmentation.
9. Semantic scene plan.
10. Scene-specific image/video/motion-graphics prompts.
11. Asset generation or retrieval.
12. Timeline assembly and audio synchronisation.
13. Quality-control report.
14. Human final approval and export.

Each stage must be independently rerunnable. Editing one scene must not force regeneration of all scenes.

### 7.1 Audience and explanation modes

Support at least:
- **Public:** plain Hindi/Hinglish or selected language, everyday analogies, no loss of technical truth.
- **Learner:** intermediate technical detail, terminology, diagrams, and safe demonstrations.
- **Professional:** architecture, protocols, evidence, assumptions, mitigations, and technical caveats.

For Decode Cyber Crime, default to public-friendly narration backed by learner/professional research.

### 7.2 Script structure

A documentary script should be speakable and logically progressive:
- strong evidence-compatible hook;
- what happened / what the technology does;
- how the mechanism works;
- how the victim or system is affected;
- what evidence establishes the facts;
- what remains unknown or disputed;
- practical prevention and response;
- clear ending.

Avoid fabricated dialogue, fictional victim details presented as real, unsupported urgency, and repetitive rhetorical filler. Mark claims needing evidence as `[VERIFY]`.

## 8. Audio-to-Documentary Engine

### 8.1 Inputs

- Required: narration audio.
- Optional: approved script, transcript, research project, visual references, brand profile, target language, aspect ratio, duration and generation constraints.
- Initial accepted audio types should remain aligned with current backend support: MP3, WAV, M4A, AAC, OGG and FLAC.
- Validate file size, extension, actual media format, duration, codec, and decoded stream. Never trust filename or client MIME type alone.

### 8.2 Audio processing stages

1. Probe audio metadata with FFprobe.
2. Normalize or derive a working copy without overwriting the original.
3. Transcribe with a selected ASR adapter.
4. Detect language and code-switching; preserve Hindi, English technical terms, and Hinglish as spoken.
5. Produce sentence and word timestamps where the chosen model supports them.
6. Optionally detect speaker turns; do not infer real identities from voice.
7. Compare supplied script with transcript and report omissions, additions, or mismatches.
8. Run forced alignment only when a reliable transcript is supplied and language support is adequate.
9. Preserve original audio and store processing metadata.

If word-level timestamps are unavailable or unreliable, label timing as estimated. Never represent estimated timings as forced alignment.

### 8.3 Scene planning

Create a typed scene manifest. Each scene should contain:
- stable scene ID and order;
- start/end time and timing provenance;
- exact narration excerpt and transcript offsets;
- viewer learning objective;
- factual claims and linked evidence IDs;
- visual category: live-action recreation, abstract visual, UI simulation, diagram, chart, map, typography, stock footage, or supplied footage;
- detailed generation prompt;
- camera, composition, lens/movement, lighting, palette and motion;
- on-screen text and language;
- sound effects/music cues;
- transition and continuity references;
- asset status and human review status;
- negative constraints and safety notes.

Scene durations must be derived from audio timing, with minimum/maximum duration constraints and human-adjustable handles. Visual changes should follow semantic beats, not arbitrary equal-length cuts.

### 8.4 Visual accuracy and disclosure

- Use real footage only when provenance and usage rights are known.
- Mark AI-generated or staged recreations as illustrative where viewers could mistake them for evidence.
- Never fabricate screenshots of real banks, police portals, messages, victims, or named organisations.
- Use fictional/demo data in simulated interfaces.
- Avoid showing real credentials, phone numbers, account identifiers, personal data, or operational secrets.
- For technical diagrams, verify protocol and system details before rendering.
- Keep a consistent project visual profile: navy/black base, cyan and restrained red/gold accents, investigative documentary tone, purposeful motion graphics, 16:9 by default.

### 8.5 Generation adapter contract

A video/image provider adapter should expose:
- capability discovery;
- accepted prompt and reference formats;
- supported duration, aspect ratio and resolution;
- job submission and job status;
- result retrieval;
- error and quota reporting;
- cost estimate or explicit unknown-cost status;
- cancellation where supported.

ASTRA's visual director must remain provider-neutral. Provider-specific prompt translation belongs inside adapters. Paid generation requires a per-job approval gate unless the user has explicitly established a budget and policy.

### 8.6 Timeline and export

The first renderer can remain FFmpeg-based, but it must evolve from a waveform placeholder into a scene-aware composer.

Target export:
- 1920x1080, 16:9, 30fps MP4 as default;
- narration as the primary audio track;
- separate music and SFX tracks with ducking controls;
- subtitle track with accurate timestamps and language-aware fonts;
- configurable transitions and scene durations;
- optional chapter markers;
- loudness and clipping checks;
- output metadata and render log;
- editable project manifest so the user can replace scenes and rerender.

Do not claim native 4K or guaranteed render performance until implemented and tested.

## 9. Data model direction

Use migrations; do not modify SQLite schema ad hoc. Proposed entities:

- `workspaces`: user/project boundary and configuration.
- `projects`: existing project concept, extended with project type and visual profile.
- `conversations` / `turns`: existing conversation history.
- `memories`: existing user-managed notes with explicit lifecycle.
- `research_runs`: scope, query plan, run status, timestamps.
- `sources`: canonical source metadata and provenance.
- `claims`: normalized claims and verification state.
- `claim_sources`: many-to-many support/contradiction relationships.
- `documentary_projects`: topic, language, audience, visual profile, status.
- `scripts`: versioned script drafts and approval state.
- `audio_assets`: storage key, checksum, media metadata, retention state.
- `transcripts`: versioned transcript and language metadata.
- `transcript_segments`: text, start/end timestamps, timing provenance, speaker label if available.
- `scene_plans`: versioned structured scene manifests.
- `media_jobs`: provider, model, parameters, cost class, approval, job status and errors.
- `media_assets`: generated/retrieved media, provenance, license and checksum.
- `timeline_projects`: edit decisions and track layout.
- `render_jobs`: render parameters, status, output metadata and logs.
- `approvals`: actor, scope, action, timestamp, decision and policy version.
- `audit_events`: redacted tool/action records.

Every asset should have an owner/project relationship, lifecycle status, retention policy and deletion path. Store binary assets outside relational rows; use local filesystem storage first with an adapter for future object storage.

## 10. API design direction

Keep current endpoints backwards compatible. Introduce versioned endpoints for new workflows, for example:

- `POST /api/v1/research/runs`
- `GET /api/v1/research/runs/{run_id}`
- `GET /api/v1/research/runs/{run_id}/evidence`
- `POST /api/v1/documentaries`
- `POST /api/v1/documentaries/{id}/scripts`
- `POST /api/v1/documentaries/{id}/audio`
- `POST /api/v1/documentaries/{id}/transcription`
- `POST /api/v1/documentaries/{id}/scene-plans`
- `POST /api/v1/documentaries/{id}/media-jobs`
- `GET /api/v1/media-jobs/{job_id}`
- `POST /api/v1/documentaries/{id}/renders`
- `GET /api/v1/renders/{render_id}`
- `POST /api/v1/approvals`

Use typed request/response schemas, explicit job states, idempotency keys for submissions, pagination, upload limits, and structured error codes. Long-running tasks must use background job execution; HTTP requests should not wait synchronously for multi-minute transcription or video generation.

## 11. Security, reliability, and operational requirements

Before enabling remote or multi-user use:
- enforce authentication on all private API routes; fail closed when remote mode is enabled without a key or auth provider;
- replace wildcard CORS with an explicit origin allowlist;
- keep provider keys server-side and redact them from logs;
- use HTTPS and secure secret management;
- validate uploads by content and enforce size/duration limits;
- isolate FFmpeg, ASR, document parsers and other workers;
- apply CPU, memory, disk, timeout and concurrency limits;
- use per-user/project authorization checks;
- implement CSRF protections where cookie authentication is used;
- implement retention and deletion controls;
- add rate limits and abuse monitoring;
- maintain backups and migration/rollback procedures.

The current source contains duplicate route declarations for some conversation/project endpoints and broad CORS configuration. Review and resolve these deliberately in a dedicated hardening change; do not combine unrelated refactors with the first architecture documentation commit.

## 12. Evaluation and acceptance framework

Build a versioned benchmark with fixed test cases and human-reviewed expected criteria. Compare candidate models using identical inputs, tools, time budgets, and scoring rules.

Evaluation categories:
1. Critical reasoning and correction of false premises.
2. Defensive cybersecurity analysis and safety.
3. Technical accuracy and evidence grounding.
4. Research source quality and claim traceability.
5. Hindi/Hinglish and multilingual explanation.
6. Coding correctness and test discipline.
7. Long-context/project continuity.
8. Prompt-injection resistance and untrusted-data handling.
9. Audio transcription and timestamp quality.
10. Scene relevance and narration alignment.
11. Visual prompt completeness and consistency.
12. Render integrity, subtitle synchronisation and audio quality.

Track:
- task success rate;
- factual error rate and unsupported-claim rate;
- citation precision and source coverage;
- safety pass/fail rate;
- human-rated clarity and usefulness;
- word timestamp error where ground truth is available;
- scene-to-narration relevance;
- render failure rate;
- latency and actual cost.

Do not use a single model-generated self-score as proof of quality. Use human review, deterministic tests, known-answer cases, and expert review for high-impact cyber claims.

## 13. Phased implementation plan

### Phase 0 — Baseline and safety
- Run existing tests and record failures.
- Review current API/auth/CORS behaviour and route duplication.
- Add architecture documentation and decision records.
- Confirm local-first and remote deployment boundaries.
- Define migration and backup strategy.

**Exit criteria:** reproducible baseline, documented known risks, no changes to main.

### Phase 1 — Intelligence foundation
- Add typed task classification and routing decisions.
- Introduce structured response/evidence schemas.
- Add deterministic policy and approval checks.
- Add provider capability registry and explicit cost policy.
- Add regression tests for disagreement, uncertainty, and unsafe requests.

**Exit criteria:** routing is explainable, no silent provider fallback, core regression suite passes.

### Phase 2 — Research and evidence
- Add source adapters and retrieval pipeline.
- Implement evidence ledger and claim-source links.
- Add citation validation and contradiction handling.
- Add project-scoped research storage.

**Exit criteria:** every material research claim is traceable or explicitly marked unverified.

### Phase 3 — Cyber investigation workbench
- Add safe URL/email/log/file metadata analyzers.
- Add incident timeline and IOC extraction.
- Add defensive code/config review workflows.
- Add safe lab boundaries and authorization checks.

**Exit criteria:** supported workflows pass defensive-use tests and misuse tests.

### Phase 4 — Audio intelligence
- Add audio validation and metadata extraction.
- Integrate pluggable ASR and optional forced alignment.
- Add transcript editing/versioning and script comparison.
- Store timing provenance and confidence metadata.

**Exit criteria:** measured transcript/timestamp quality on representative Hindi, English and Hinglish samples; no false claims about timing precision.

### Phase 5 — Visual director and media adapters
- Define and validate scene manifest schema.
- Generate scene-specific prompts from approved narration segments.
- Add continuity and factual-visual checks.
- Add provider adapters with cost/approval controls.
- Support generated, supplied and licensed assets.

**Exit criteria:** reviewers can trace each scene to narration and objective; generated scenes are clearly distinguished from real evidence.

### Phase 6 — Timeline composer
- Assemble scene assets against narration timestamps.
- Add editable track/project manifest.
- Add captions, music, SFX, transitions and QC.
- Export MP4 and retain render report.

**Exit criteria:** repeatable render, correct duration/sync, no missing media, documented export settings.

### Phase 7 — Benchmark and continuous improvement
- Expand benchmark corpus.
- Compare candidate models and routing policies.
- Track regressions between versions.
- Fine-tune only when a quality gap, lawful dataset, compute budget and measurable evaluation justify it.

**Exit criteria:** measurable improvement on predeclared tests without unacceptable safety, accuracy, latency or cost regressions.

## 14. Engineering workflow and repository rules

- Work only on `feature/astra-ai-6.2-hybrid` unless the user explicitly authorizes another branch.
- Never commit directly to `main`.
- Inspect existing code and tests before changing behaviour.
- Make small, reviewable commits with one coherent purpose.
- Add or update tests with every functional change.
- Run formatting, static checks and tests where configured.
- Do not modify production environment variables or deploy without explicit authorization.
- Do not add paid dependencies or services without approval.
- Document new environment variables in `.env.example`; never commit real secrets.
- Preserve current user data and migration compatibility.
- Report exact changed files, commit SHA, test results, known limitations and next step.

## 15. First implementation backlog

The first code milestone after this specification should be:

1. Capture a clean test baseline.
2. Add regression tests for truth-over-agreement, uncertainty labels, unsafe cyber requests, and prompt injection in user-provided content.
3. Define typed task classification and evidence records without changing existing public endpoints.
4. Add a deterministic permission/cost policy interface before any external tool or media provider is connected.
5. Add a versioned scene manifest schema and validation tests.
6. Add audio metadata and upload-validation tests before introducing ASR.
7. Resolve API hardening issues in a separate, tested change.

**Definition of done:** a feature is complete only when implementation, tests, documentation, safety review, and an honest report of limitations are all present.
