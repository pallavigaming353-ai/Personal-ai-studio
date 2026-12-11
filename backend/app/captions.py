from __future__ import annotations

import re

CAPTION_STYLES = {
    "cinematic": {"active": "&H006FB6D9", "font": "DejaVu Sans", "scale": 100},
    "investigative": {"active": "&H00E6D771", "font": "DejaVu Sans", "scale": 96},
    "breaking_news": {"active": "&H007777FF", "font": "DejaVu Sans", "scale": 104},
    "minimal": {"active": "&H00E6D771", "font": "DejaVu Sans", "scale": 92},
}

GOLD = "&H006FB6D9"
CYAN = "&H00E6D771"
RED = "&H007777FF"
WHITE = "&H00FFFFFF"

def _ass_time(seconds: float) -> str:
    centiseconds = max(0, round(seconds * 100))
    hours, remainder = divmod(centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    whole_seconds, cs = divmod(remainder, 100)
    return f"{hours}:{minutes:02}:{whole_seconds:02}.{cs:02}"

def _escape_ass(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")

def _word_colour(word: str, style: str = "cinematic") -> str:
    if style == "minimal":
        return WHITE
    token = re.sub(r"[^\w]", "", word, flags=re.UNICODE).lower()
    red_terms = ("fraud", "scam", "attack", "hacked", "चोरी", "धोखा", "फ्रॉड", "खतरा", "खतरनाक", "सावधान")
    cyan_terms = ("ai", "otp", "upi", "kyc", "sim", "deepfake", "डेटा", "लिंक", "पासवर्ड", "बैंक")
    if any(term in token for term in red_terms):
        return RED
    if any(term in token for term in cyan_terms):
        return CYAN
    if token.isupper() and len(token) > 1:
        return GOLD
    return WHITE

def build_animated_ass(script: str, duration: float, aspect_ratio: str = "16:9", style: str = "cinematic") -> str:
    """Create stable, word-timed ASS captions with karaoke emphasis and subtle cue transitions."""
    if style not in CAPTION_STYLES:
        raise ValueError("Unknown caption style.")
    cleaned = re.sub(r"\s+", " ", script).strip()
    if not cleaned or duration <= 0:
        raise ValueError("A non-empty script and positive audio duration are required.")
    words = cleaned.split()
    groups: list[list[str]] = []
    current: list[str] = []
    for word in words:
        current.append(word)
        if len(current) >= 5 or re.search(r"[.!?।,:;]$", word):
            groups.append(current)
            current = []
    if current:
        groups.append(current)

    weights = [sum(max(1, len(re.sub(r"[^\w]", "", word, flags=re.UNICODE))) for word in group) for group in groups]
    total_weight = max(1, sum(weights))
    width, height = (1920, 1080) if aspect_ratio == "16:9" else (1080, 1920) if aspect_ratio == "9:16" else (1080, 1080)
    font_size = 58 if aspect_ratio == "16:9" else 54 if aspect_ratio == "9:16" else 52
    margin_v = 105 if aspect_ratio == "16:9" else 220 if aspect_ratio == "9:16" else 120
    config = CAPTION_STYLES[style]
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{config['font']},{font_size},&H00FFFFFF,{config['active']},&H00101828,&H88000000,1,0,0,0,{config['scale']},{config['scale']},0,0,1,3,1,2,90,90,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    cursor = 0.0
    for index, (group, weight) in enumerate(zip(groups, weights)):
        cue_start = cursor
        cue_end = duration if index == len(groups) - 1 else cursor + duration * weight / total_weight
        cue_span = max(0.01, cue_end - cue_start)
        word_weights = [max(1, len(re.sub(r"[^\w]", "", word, flags=re.UNICODE))) for word in group]
        total_word_weight = sum(word_weights)
        karaoke = []
        for word, word_weight in zip(group, word_weights):
            centiseconds = max(1, round(cue_span * word_weight / total_word_weight * 100))
            colour = _word_colour(word, style)
            karaoke.append("{\\kf" + str(centiseconds) + "\\1c" + colour + "&}" + _escape_ass(word))
        text = "{\\an2\\fad(110,100)\\fscx96\\fscy96\\t(0,140,\\fscx100\\fscy100)}" + " ".join(karaoke)
        events.append(f"Dialogue: 0,{_ass_time(cue_start)},{_ass_time(cue_end)},Default,,0,0,0,,{text}")
        cursor = cue_end
    return header + "\n".join(events) + "\n"


def build_animated_ass_from_words(
    words: list[dict],
    duration: float,
    aspect_ratio: str = "16:9",
    style: str = "cinematic",
) -> str:
    """Build animated captions from Whisper word timestamps, not estimated pacing."""
    if style not in CAPTION_STYLES:
        raise ValueError("Unknown caption style.")
    if duration <= 0 or not words:
        raise ValueError("Word timestamps and a positive duration are required.")
    width, height = (1920, 1080) if aspect_ratio == "16:9" else (1080, 1920) if aspect_ratio == "9:16" else (1080, 1080)
    font_size = 58 if aspect_ratio == "16:9" else 54 if aspect_ratio == "9:16" else 52
    margin_v = 105 if aspect_ratio == "16:9" else 220 if aspect_ratio == "9:16" else 120
    config = CAPTION_STYLES[style]
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{config['font']},{font_size},&H00FFFFFF,{config['active']},&H00101828,&H88000000,1,0,0,0,{config['scale']},{config['scale']},0,0,1,3,1,2,90,90,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    normalized = []
    for item in words:
        token = str(item.get("text", "")).strip()
        try:
            start = max(0.0, float(item["start"]))
            end = min(duration, float(item["end"]))
        except (KeyError, TypeError, ValueError):
            continue
        if token and end > start and start < duration:
            normalized.append({"text": token, "start": start, "end": end})
    if not normalized:
        raise ValueError("No valid word timestamps were supplied.")
    for offset in range(0, len(normalized), 5):
        group = normalized[offset:offset + 5]
        cue_start = group[0]["start"]
        cue_end = group[-1]["end"]
        karaoke = []
        for word_index, word in enumerate(group):
            next_start = group[word_index + 1]["start"] if word_index + 1 < len(group) else word["end"]
            centiseconds = max(1, round((next_start - word["start"]) * 100))
            colour = _word_colour(word["text"], style)
            karaoke.append("{\\\\kf" + str(centiseconds) + "\\\\1c" + colour + "&}" + _escape_ass(word["text"]))
        text = "{\\an2\\fad(70,80)\\fscx96\\fscy96\\t(0,120,\\fscx100\\fscy100)}" + " ".join(karaoke)
        events.append(f"Dialogue: 0,{_ass_time(cue_start)},{_ass_time(cue_end)},Default,,0,0,0,,{text}")
    return header + "\n".join(events) + "\n"
