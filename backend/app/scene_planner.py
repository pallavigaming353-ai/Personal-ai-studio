from __future__ import annotations

import re
from typing import Any

MAX_SCRIPT_CHARS = 100_000
MAX_SCENES = 20
WORDS_PER_MINUTE = 135

_VISUAL_RULES = [
    (("whatsapp", "message", "sms", "text", "link", "url", "otp"), "Close-up of a suspicious message on a smartphone; highlight the sender, link and urgency cues"),
    (("bank", "upi", "payment", "account", "transaction", "money", "rupee"), "Banking or UPI interface with a transaction flow; use fictional, non-identifying data"),
    (("phone", "mobile", "sim", "call", "number", "caller"), "Smartphone call screen or SIM/network graphic; keep all numbers fictional"),
    (("police", "complaint", "cybercrime", "investigation", "report"), "Cybercrime investigation desk, complaint workflow or evidence-board graphic"),
    (("ai", "artificial intelligence", "deepfake", "voice", "face", "model"), "AI waveform, synthetic media analysis or neural-network motion graphic"),
    (("password", "login", "credential", "account", "phishing"), "Login form or credential-flow diagram with sensitive fields obscured"),
    (("server", "network", "data", "website", "database", "code"), "Abstract server, network topology or browser-request flow animation"),
    (("court", "law", "legal", "government", "regulation"), "Neutral legal-document or public-institution visual; avoid implying a specific case"),
]

def _sentences(script: str) -> list[str]:
    cleaned = re.sub(r"\\s+", " ", script).strip()
    return [part.strip() for part in re.split(r"(?<=[.!?।])\\s+", cleaned) if part.strip()]

def _visual_direction(text: str) -> str:
    lowered = text.casefold()
    for keywords, direction in _VISUAL_RULES:
        if any(word in lowered for word in keywords):
            return direction
    return "Use a restrained investigative documentary visual: dark navy environment, cyan data accents and one clear focal object; do not invent evidence"

def build_scene_plan(script: str, visual_count: int = 0) -> dict[str, Any]:
    """Create a transparent, deterministic first-pass scene breakdown from narration."""
    if not isinstance(script, str) or not script.strip():
        raise ValueError("Paste a narration script before creating a scene plan.")
    if len(script) > MAX_SCRIPT_CHARS:
        raise ValueError(f"Script must be {MAX_SCRIPT_CHARS:,} characters or fewer.")
    if isinstance(visual_count, bool) or not isinstance(visual_count, int) or not 0 <= visual_count <= MAX_SCENES:
        raise ValueError(f"Visual count must be between 0 and {MAX_SCENES}.")
    sentences = _sentences(script)
    if not sentences:
        raise ValueError("The script does not contain usable narration.")
    words = sum(len(s.split()) for s in sentences)
    target_count = visual_count or max(1, min(MAX_SCENES, (words + 44) // 45))
    target_count = min(target_count, len(sentences))
    total_words = sum(len(s.split()) for s in sentences)
    target_words = max(1, total_words / target_count)
    groups: list[list[str]] = []
    current: list[str] = []
    current_words = 0
    for sentence in sentences:
        sentence_words = len(sentence.split())
        remaining_groups = target_count - len(groups)
        if current and len(groups) < target_count - 1 and current_words >= target_words and remaining_groups > 1:
            groups.append(current)
            current, current_words = [], 0
        current.append(sentence)
        current_words += sentence_words
    if current:
        groups.append(current)
    # Merge any excess groups defensively; never exceed the requested scene count.
    while len(groups) > target_count:
        groups[-2].extend(groups[-1])
        groups.pop()
    scenes = []
    for index, group in enumerate(groups):
        narration = " ".join(group)
        scene_words = len(narration.split())
        title_words = narration.split()[:7]
        title = " ".join(title_words).strip(" ,;:-")
        if len(title) > 64:
            title = title[:61].rsplit(" ", 1)[0] + "..."
        scenes.append({
            "scene_number": index + 1,
            "asset_index": index if visual_count else None,
            "narration_excerpt": narration,
            "title": title or f"Scene {index + 1}",
            "visual_direction": _visual_direction(narration),
            "estimated_duration_seconds": round(max(2.5, scene_words / WORDS_PER_MINUTE * 60), 1),
            "motion": ("slow_zoom", "pan_left", "pan_right", "static")[index % 4],
        })
    return {
        "planner": "deterministic_v1",
        "planning_note": "First-pass suggestions from sentence grouping and keyword rules. Not semantic model output, not verified evidence, and not generated footage.",
        "word_count": words,
        "estimated_narration_seconds": round(words / WORDS_PER_MINUTE * 60, 1),
        "scene_count": len(scenes),
        "scenes": scenes,
    }
