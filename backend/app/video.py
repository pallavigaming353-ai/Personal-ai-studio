from __future__ import annotations

import re
import shutil
import subprocess
import uuid
from pathlib import Path

from fastapi import HTTPException

ROOT_DIR = Path(__file__).resolve().parents[2]
VIDEO_JOBS_DIR = ROOT_DIR / "workspaces" / "video_jobs"
MAX_AUDIO_BYTES = 100 * 1024 * 1024
ALLOWED_AUDIO_SUFFIXES = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}


def _srt_time(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, millis = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02},{millis:03}"


def build_estimated_subtitles(script: str, duration: float) -> str:
    """Split supplied script into readable subtitle cues using word-weighted estimates."""
    cleaned = re.sub(r"\s+", " ", script).strip()
    if not cleaned or duration <= 0:
        raise ValueError("A non-empty script and positive audio duration are required.")
    sentences = re.split(r"(?<=[.!?।])\s+", cleaned)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        words = sentence.split()
        while len(words) > 12:
            part, words = words[:12], words[12:]
            if current:
                chunks.append(current)
                current = ""
            chunks.append(" ".join(part))
        piece = " ".join(words)
        if not piece:
            continue
        if current and len((current + " " + piece).split()) > 12:
            chunks.append(current)
            current = piece
        else:
            current = (current + " " + piece).strip()
    if current:
        chunks.append(current)
    weights = [max(1, len(chunk.split())) for chunk in chunks]
    total_words = sum(weights)
    cues = []
    cursor = 0.0
    for index, (chunk, weight) in enumerate(zip(chunks, weights), start=1):
        start = cursor
        end = duration if index == len(chunks) else cursor + duration * weight / total_words
        cues.append(f"{index}\n{_srt_time(start)} --> {_srt_time(end)}\n{chunk}\n")
        cursor = end
    return "\n".join(cues)


def _probe_duration(audio_path: Path, ffprobe: str) -> float:
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)],
        capture_output=True, text=True, timeout=30, check=False,
    )
    if result.returncode != 0:
        raise HTTPException(status_code=422, detail="The uploaded audio could not be read. Check that it is a valid audio file.")
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Could not determine the audio duration.") from exc
    if not 1 <= duration <= 7200:
        raise HTTPException(status_code=422, detail="Audio must be between 1 second and 2 hours.")
    return duration


def _canvas_for_aspect_ratio(aspect_ratio: str) -> tuple[int, int, int, int, int]:
    layouts = {
        "16:9": (1920, 1080, 1500, 180, 760),
        "9:16": (1080, 1920, 840, 160, 1390),
        "1:1": (1080, 1080, 840, 150, 730),
    }
    if aspect_ratio not in layouts:
        raise HTTPException(status_code=422, detail="Aspect ratio must be 16:9, 9:16 or 1:1.")
    return layouts[aspect_ratio]


def render_documentary_video(
    audio_bytes: bytes,
    audio_name: str,
    script: str,
    title: str = "Decode Cyber Crime Documentary",
    aspect_ratio: str = "16:9",
) -> tuple[Path, dict]:
    if not audio_bytes:
        raise HTTPException(status_code=422, detail="Upload a narration audio file.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio file exceeds the 100 MB upload limit.")
    suffix = Path(audio_name).suffix.lower()
    if suffix not in ALLOWED_AUDIO_SUFFIXES:
        raise HTTPException(status_code=415, detail="Supported audio formats: MP3, WAV, M4A, AAC, OGG and FLAC.")
    if not script.strip():
        raise HTTPException(status_code=422, detail="Paste the documentary narration to generate subtitles.")
    title = re.sub(r"\\s+", " ", title).strip()[:120]
    if not title:
        raise HTTPException(status_code=422, detail="Enter a documentary title.")
    width, height, wave_width, wave_height, wave_y = _canvas_for_aspect_ratio(aspect_ratio)
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise HTTPException(
            status_code=503,
            detail="FFmpeg and FFprobe are required for local rendering. Install a Windows FFmpeg build, add its bin folder to PATH, then restart the ASTRA backend.",
        )
    job_dir = VIDEO_JOBS_DIR / uuid.uuid4().hex
    job_dir.mkdir(parents=True, exist_ok=False)
    audio_path = job_dir / f"narration{suffix}"
    subtitle_path = job_dir / "captions.srt"
    title_path = job_dir / "title.txt"
    output_path = job_dir / f"astra_documentary_{aspect_ratio.replace(':', 'x')}.mp4"
    audio_path.write_bytes(audio_bytes)
    title_path.write_text(title, encoding="utf-8")
    duration = _probe_duration(audio_path, ffprobe)
    subtitle_path.write_text(build_estimated_subtitles(script, duration), encoding="utf-8")
    font_size = 26 if aspect_ratio == "16:9" else 34
    brand_size = 20 if aspect_ratio == "16:9" else 25
    filter_graph = (
        "[0:v]drawgrid=width=80:height=80:thickness=1:color=0x26354b@0.28,"
        "drawbox=x=0:y=0:w=iw:h=7:color=0xD9B66F@0.95:t=fill,"
        f"drawtext=text='DECODE CYBER CRIME':fontcolor=0xD9B66F:fontsize={brand_size}:"
        "x=70:y=60:shadowcolor=black@0.6:shadowx=2:shadowy=2,"
        f"drawtext=textfile=title.txt:fontcolor=white:fontsize={font_size + 12}:"
        "x=(w-text_w)/2:y=h*0.15:box=1:boxcolor=0x101827@0.78:boxborderw=22[base];"
        f"[1:a]showwaves=s={wave_width}x{wave_height}:mode=line:rate=30:colors=0xD9B66F,format=rgba[waves];"
        f"[base][waves]overlay=(W-w)/2:{wave_y},"
        f"subtitles=captions.srt:force_style='FontName=Arial,FontSize={font_size},"
        "PrimaryColour=&H00FFFFFF,OutlineColour=&H00101828,BorderStyle=1,"
        f"Outline=2,Shadow=0,Alignment=2,MarginV={65 if aspect_ratio == '16:9' else 100}'[v]"
    )
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"color=c=0x0B1422:s={width}x{height}:r=30:d={duration:.3f}",
        "-i", str(audio_path), "-filter_complex", filter_graph,
        "-map", "[v]", "-map", "1:a:0", "-c:v", "libx264",
        "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", "30",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags",
        "+faststart", str(output_path),
    ]
    result = subprocess.run(command, cwd=job_dir, capture_output=True, text=True, timeout=7200, check=False)
    if result.returncode != 0 or not output_path.exists():
        message = result.stderr[-1600:] if result.stderr else "Unknown FFmpeg error."
        raise HTTPException(
            status_code=500,
            detail="FFmpeg could not render this project. Confirm your FFmpeg build includes libass and the showwaves filter. " + message,
        )
    return output_path, {
        "duration_seconds": round(duration, 2),
        "resolution": f"{width}x{height}",
        "aspect_ratio": aspect_ratio,
        "title": title,
        "frame_rate": 30,
        "subtitle_timing": "estimated_from_script_word_count",
        "render_style": "navy_background_animated_audio_waveform",
    }
