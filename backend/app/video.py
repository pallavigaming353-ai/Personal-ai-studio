from __future__ import annotations

import re
import os
import shutil
import subprocess
import uuid
import queue
import tempfile
import threading
import time
from pathlib import Path

from fastapi import HTTPException

from .scene_timeline import build_scene_timeline
from .captions import build_animated_ass, build_animated_ass_from_words, CAPTION_STYLES

ROOT_DIR = Path(__file__).resolve().parents[2]
VIDEO_JOBS_DIR = Path(os.environ.get("ASTRA_VIDEO_JOBS_DIR", str(ROOT_DIR / "workspaces" / "video_jobs"))).expanduser().resolve()
MAX_AUDIO_BYTES = 100 * 1024 * 1024
MAX_VISUAL_FILES = 20
MAX_VISUAL_BYTES = 15 * 1024 * 1024
MAX_TOTAL_VISUAL_BYTES = 100 * 1024 * 1024
ALLOWED_VISUAL_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".mp4", ".mov", ".m4v", ".webm"}
VIDEO_VISUAL_SUFFIXES = {".mp4", ".mov", ".m4v", ".webm"}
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




def _detect_silence_midpoints(audio_path: Path, ffmpeg: str) -> list[float]:
    """Return quiet-gap midpoints; failure is non-fatal and keeps estimated timing."""
    try:
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-nostats", "-i", str(audio_path),
             "-vn", "-af", "silencedetect=noise=-35dB:d=0.30", "-f", "null", "-"],
            capture_output=True, text=True, timeout=180, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode not in (0, 255):
        return []
    starts = re.findall(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)", result.stderr)
    ends = re.findall(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)", result.stderr)
    intervals = []
    for start, end in zip(starts, ends):
        left, right = float(start), float(end)
        if right > left:
            intervals.append((left + right) / 2)
    return intervals


def align_scene_timeline_to_silence(
    timeline: list[dict],
    silence_midpoints: list[float],
    audio_duration: float,
    tolerance_seconds: float = 1.5,
) -> tuple[list[dict], int]:
    """Snap scene cuts to nearby quiet gaps without changing scene order or count."""
    if len(timeline) < 2 or not silence_midpoints:
        return timeline, 0
    boundaries = [float(scene["end_seconds"]) for scene in timeline[:-1]]
    aligned = []
    previous = 0.0
    count = len(timeline)
    for index, boundary in enumerate(boundaries):
        remaining = count - index - 1
        candidates = [
            point for point in silence_midpoints
            if abs(point - boundary) <= tolerance_seconds
            and point - previous >= 1.5
            and audio_duration - point >= 1.5 * remaining
        ]
        chosen = min(candidates, key=lambda point: abs(point - boundary)) if candidates else boundary
        if chosen - previous < 1.5 or audio_duration - chosen < 1.5 * remaining:
            chosen = boundary
        aligned.append(chosen)
        previous = chosen
    result = []
    start = 0.0
    for index, scene in enumerate(timeline):
        end = aligned[index] if index < len(aligned) else audio_duration
        item = dict(scene)
        item["start_seconds"] = round(start, 3)
        item["end_seconds"] = round(end, 3)
        result.append(item)
        start = end
    return result, sum(abs(aligned[i] - boundaries[i]) > 0.001 for i in range(len(boundaries)))


def _canvas_for_aspect_ratio(aspect_ratio: str) -> tuple[int, int, int, int, int]:
    layouts = {
        "16:9": (1920, 1080, 1500, 180, 760),
        "9:16": (1080, 1920, 840, 160, 1390),
        "1:1": (1080, 1080, 840, 150, 730),
    }
    if aspect_ratio not in layouts:
        raise HTTPException(status_code=422, detail="Aspect ratio must be 16:9, 9:16 or 1:1.")
    return layouts[aspect_ratio]


def _validate_visual_assets(visuals: list[tuple[bytes, str]]) -> None:
    if len(visuals) > MAX_VISUAL_FILES:
        raise HTTPException(status_code=413, detail=f"Upload no more than {MAX_VISUAL_FILES} visual assets.")
    total = 0
    for data, name in visuals:
        if Path(name).suffix.lower() not in ALLOWED_VISUAL_SUFFIXES:
            raise HTTPException(status_code=415, detail="Visual assets must be JPG, JPEG, PNG or WEBP images.")
        if not data or len(data) > MAX_VISUAL_BYTES:
            raise HTTPException(status_code=413, detail="Each visual asset must be between 1 byte and 15 MB.")
        total += len(data)
    if total > MAX_TOTAL_VISUAL_BYTES:
        raise HTTPException(status_code=413, detail="Visual assets exceed the 100 MB combined upload limit.")


def render_documentary_video(
    audio_bytes: bytes,
    audio_name: str,
    script: str,
    title: str = "Decode Cyber Crime Documentary",
    aspect_ratio: str = "16:9",
    visuals: list[tuple[bytes, str]] | None = None,
    scene_timeline_json: str | None = None,
    caption_style: str = "cinematic",
    background_music: tuple[bytes, str] | None = None,
    sound_effect: tuple[bytes, str] | None = None,
    music_volume: float = 0.18,
    sfx_volume: float = 0.65,
    sfx_start_seconds: float = 0.0,
    duck_music: bool = True,
    render_mode: str = "final",
    progress_callback=None,
    cancel_event: threading.Event | None = None,
    owner_id: str | None = None,
    word_timestamps: list[dict] | None = None,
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
    title = re.sub(r"\s+", " ", title).strip()[:120]
    if not title:
        raise HTTPException(status_code=422, detail="Enter a documentary title.")
    if render_mode not in {"preview", "final"}:
        raise HTTPException(status_code=422, detail="Render mode must be preview or final.")
    width, height, wave_width, wave_height, wave_y = _canvas_for_aspect_ratio(aspect_ratio)
    if render_mode == "preview":
        width, height = width // 2, height // 2
        wave_width, wave_height, wave_y = wave_width // 2, wave_height // 2, wave_y // 2
    visual_assets = visuals or []
    _validate_visual_assets(visual_assets)
    for track, label in ((background_music, "Background music"), (sound_effect, "Sound effect")):
        if track is not None:
            track_bytes, track_name = track
            if Path(track_name).suffix.lower() not in ALLOWED_AUDIO_SUFFIXES:
                raise HTTPException(status_code=415, detail=f"{label} must be MP3, WAV, M4A, AAC, OGG or FLAC.")
            if not track_bytes or len(track_bytes) > MAX_AUDIO_BYTES:
                raise HTTPException(status_code=413, detail=f"{label} must be between 1 byte and 100 MB.")
    if not 0 <= music_volume <= 1.5 or not 0 <= sfx_volume <= 1.5:
        raise HTTPException(status_code=422, detail="Music and SFX volume must be between 0 and 1.5.")
    if not 0 <= sfx_start_seconds <= 86400:
        raise HTTPException(status_code=422, detail="SFX start time must be between 0 and 86400 seconds.")
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise HTTPException(
            status_code=503,
            detail="FFmpeg and FFprobe are required on the connected ASTRA backend. Install FFmpeg on the backend host and restart the service.",
        )
    if not owner_id:
        raise HTTPException(status_code=401, detail="Authenticated ASTRA owner is required for video rendering.")
    try:
        owner_folder = uuid.UUID(owner_id).hex
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=401, detail="Invalid ASTRA owner identity.") from exc
    job_dir = VIDEO_JOBS_DIR / "owners" / owner_folder / uuid.uuid4().hex
    job_dir.mkdir(parents=True, exist_ok=False)
    audio_path = job_dir / f"narration{suffix}"
    subtitle_path = job_dir / "captions.ass"
    title_path = job_dir / "title.txt"
    output_path = job_dir / f"astra_documentary_{aspect_ratio.replace(':', 'x')}.mp4"
    audio_path.write_bytes(audio_bytes)
    music_path = None
    sfx_path = None
    if background_music is not None:
        music_path = job_dir / f"background_music{Path(background_music[1]).suffix.lower()}"
        music_path.write_bytes(background_music[0])
    if sound_effect is not None:
        sfx_path = job_dir / f"sound_effect{Path(sound_effect[1]).suffix.lower()}"
        sfx_path.write_bytes(sound_effect[0])
    title_path.write_text(title, encoding="utf-8")
    duration = _probe_duration(audio_path, ffprobe)
    if sfx_start_seconds > duration:
        raise HTTPException(status_code=422, detail="SFX start time cannot be later than the narration duration.")
    timeline = build_scene_timeline(scene_timeline_json, len(visual_assets), duration)
    silence_midpoints = _detect_silence_midpoints(audio_path, ffmpeg) if timeline else []
    timeline, aligned_cut_count = align_scene_timeline_to_silence(timeline, silence_midpoints, duration)
    if caption_style not in CAPTION_STYLES:
        raise HTTPException(status_code=422, detail="Caption style must be cinematic, investigative, breaking_news or minimal.")
    subtitle_text = (build_animated_ass_from_words(word_timestamps, duration, aspect_ratio, caption_style)
                     if word_timestamps else build_animated_ass(script, duration, aspect_ratio, caption_style))
    subtitle_path.write_text(subtitle_text, encoding="utf-8")

    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-progress", "pipe:1", "-stats_period", "1", "-nostats", "-y"]
    filter_parts: list[str] = []
    if timeline:
        scene_labels = []
        for scene_number, scene in enumerate(timeline):
            asset_index = scene["asset_index"]
            data, name = visual_assets[asset_index]
            image_path = job_dir / f"visual_{scene_number:02d}{Path(name).suffix.lower()}"
            image_path.write_bytes(data)
            scene_duration = scene["end_seconds"] - scene["start_seconds"]
            is_video_clip = image_path.suffix.lower() in VIDEO_VISUAL_SUFFIXES
            if is_video_clip:
                # Loop short source clips so the requested scene interval is always covered.
                command.extend(["-stream_loop", "-1", "-i", str(image_path)])
            else:
                command.extend([
                    "-loop", "1", "-framerate", "30", "-t",
                    f"{scene_duration:.3f}", "-i", str(image_path),
                ])
            label = f"scene{scene_number}"
            if is_video_clip:
                visual_filter = (
                    f"[{scene_number}:v:0]trim=duration={scene_duration:.3f},"
                    f"setpts=PTS-STARTPTS,scale={width}:{height}:"
                    f"force_original_aspect_ratio=increase,crop={width}:{height},"
                    "fps=30,setsar=1"
                )
            elif scene["motion"] == "static":
                visual_filter = (
                    f"scale={width}:{height}:force_original_aspect_ratio=increase,"
                    f"crop={width}:{height},fps=30,setsar=1,setpts=PTS-STARTPTS"
                )
            else:
                zoom = (
                    "min(zoom+0.00035,1.08)"
                    if scene["motion"] == "slow_zoom"
                    else "min(zoom+0.0002,1.06)"
                )
                frame_span = max(1, round(scene_duration * 30) - 1)
                if scene["motion"] == "pan_left":
                    pan_x = f"(iw-iw/zoom)*(1-min(on/{frame_span},1))"
                elif scene["motion"] == "pan_right":
                    pan_x = f"(iw-iw/zoom)*min(on/{frame_span},1)"
                else:
                    pan_x = "iw/2-(iw/zoom/2)"
                visual_filter = (
                    f"scale={width}:{height}:force_original_aspect_ratio=increase,"
                    f"crop={width}:{height},zoompan=z='{zoom}':"
                    f"x='{pan_x}':y='ih/2-(ih/zoom/2)':d=1:"
                    f"s={width}x{height}:fps=30,setsar=1,setpts=PTS-STARTPTS"
                )
            graphic = scene.get("graphic", "none")
            graphic_start = 0.35
            graphic_end = max(graphic_start + 0.2, min(scene_duration, 4.5))
            graphic_enable = f"between(t,{graphic_start:.2f},{graphic_end:.2f})"
            if graphic != "none":
                label_path = job_dir / f"graphic_{scene_number:02d}.txt"
                label_text = {
                    "notification": "SECURITY ALERT  |  NEW MESSAGE\nVerify the sender before you act",
                    "message_reveal": "INCOMING MESSAGE\nYour account will be blocked. Verify now.",
                    "evidence_highlight": "DIGITAL EVIDENCE  /  REVIEW REQUIRED",
                    "data_chart": "INCIDENT ANALYSIS  /  ILLUSTRATIVE DATA",
                }[graphic]
                label_path.write_text(label_text, encoding="utf-8")
                if graphic == "evidence_highlight":
                    visual_filter += (
                        f",drawbox=x={int(width * 0.09)}:y={int(height * 0.28)}:w={int(width * 0.82)}:h={int(height * 0.34)}:"
                        f"color=0xFF3B4E@0.95:t=6:enable='{graphic_enable}'"
                    )
                elif graphic == "data_chart":
                    visual_filter += (
                        f",drawbox=x={int(width * 0.14)}:y={int(height * 0.60)}:w={int(width * 0.18)}:h={int(height * 0.19)}:color=0xD9B66F@0.90:t=fill:enable='{graphic_enable}'"
                        f",drawbox=x={int(width * 0.40)}:y={int(height * 0.48)}:w={int(width * 0.18)}:h={int(height * 0.31)}:color=0x35C5D8@0.90:t=fill:enable='{graphic_enable}'"
                        f",drawbox=x={int(width * 0.66)}:y={int(height * 0.34)}:w={int(width * 0.18)}:h={int(height * 0.45)}:color=0xFF5364@0.90:t=fill:enable='{graphic_enable}'"
                    )
                else:
                    slide_x = "w*0.06"
                    visual_filter += (
                        f",drawbox=x={int(width * 0.06)}:y={int(height * 0.12)}:w={int(width * 0.88)}:h={int(height * 0.25)}:"
                        f"color=0x101827@0.94:t=fill:enable='{graphic_enable}'"
                    )
                text_x = "'-w*0.84+w*0.94*min(t*30/14,1)'" if graphic in {"notification", "message_reveal"} else "w*0.10"
                visual_filter += (
                    f",drawtext=textfile={label_path.name}:fontcolor=white:"
                    f"fontsize={max(20, int(width * 0.022))}:line_spacing=12:"
                    f"x={text_x}:y=h*0.17:expansion=none:"
                    f"alpha='min((t-0.35)/0.35,1)':enable='{graphic_enable}'"
                )
            if scene["title"]:
                scene_title_path = job_dir / f"scene_{scene_number:02d}.txt"
                scene_title_path.write_text(scene["title"], encoding="utf-8")
                visual_filter += (
                    f",drawtext=textfile={scene_title_path.name}:fontcolor=white:"
                    f"fontsize={30 if aspect_ratio == '16:9' else 38}:expansion=none:"
                    "x=70:y=h*0.78:box=1:boxcolor=0x101827@0.78:"
                    "boxborderw=18:shadowcolor=black@0.5:shadowx=2:shadowy=2"
                )
            visual_filter += ",format=yuv420p,settb=AVTB"
            if is_video_clip:
                filter_parts.append(f"{visual_filter}[{label}]")
            else:
                filter_parts.append(f"[{scene_number}:v]{visual_filter}[{label}]")
            scene_labels.append(f"[{label}]")
        transitions = [scene.get("transition", "cut") for scene in timeline[1:]]
        if any(transition != "cut" for transition in transitions):
            current_label = scene_labels[0]
            composite_duration = timeline[0]["end_seconds"] - timeline[0]["start_seconds"]
            padding_duration = 0.0
            transition_names = {"fade": "fade", "wipeleft": "wipeleft", "dissolve": "dissolve", "cut": "fade"}
            for scene_index in range(1, len(timeline)):
                transition = timeline[scene_index].get("transition", "cut")
                scene_duration = timeline[scene_index]["end_seconds"] - timeline[scene_index]["start_seconds"]
                transition_duration = 0.001 if transition == "cut" else max(
                    0.001, min(0.35, composite_duration * 0.4, scene_duration * 0.4)
                )
                offset = max(0.0, composite_duration - transition_duration)
                next_label = f"transition{scene_index}"
                filter_parts.append(
                    f"{current_label}{scene_labels[scene_index]}xfade="
                    f"transition={transition_names[transition]}:duration={transition_duration:.3f}:"
                    f"offset={offset:.3f}[{next_label}]"
                )
                current_label = f"[{next_label}]"
                composite_duration += scene_duration - transition_duration
                padding_duration += transition_duration
            filter_parts.append(
                f"{current_label}tpad=stop_mode=clone:stop_duration={padding_duration:.3f}[rawbase]"
            )
        else:
            filter_parts.append(
                "".join(scene_labels) + f"concat=n={len(timeline)}:v=1:a=0[rawbase]"
            )
        base_label = "[rawbase]"
        audio_index = len(timeline)
    else:
        command.extend([
            "-f", "lavfi", "-i",
            f"color=c=0x0B1422:s={width}x{height}:r=30:d={duration:.3f}",
        ])
        base_label = "[0:v]"
        audio_index = 1

    command.extend(["-i", str(audio_path)])
    music_index = None
    sfx_index = None
    next_input_index = audio_index + 1
    if music_path is not None:
        music_index = next_input_index
        command.extend(["-stream_loop", "-1", "-i", str(music_path)])
        next_input_index += 1
    if sfx_path is not None:
        sfx_index = next_input_index
        command.extend(["-i", str(sfx_path)])
    audio_filters = [f"[{audio_index}:a]aresample=48000,asetpts=PTS-STARTPTS[narration]"]
    audio_label = "narration"
    if music_index is not None:
        audio_filters.append(
            f"[{music_index}:a]aresample=48000,volume={music_volume:.3f},"
            f"atrim=duration={duration:.3f},asetpts=PTS-STARTPTS[music]"
        )
        if duck_music:
            audio_filters.append("[narration]asplit=2[narration_main][narration_key]")
            audio_filters.append(
                "[music][narration_key]sidechaincompress=threshold=0.025:ratio=8:"
                "attack=20:release=450[ducked_music]"
            )
            audio_filters.append(
                "[narration_main][ducked_music]amix=inputs=2:duration=first:"
                "dropout_transition=0[mixed_audio]"
            )
        else:
            audio_filters.append(
                "[narration][music]amix=inputs=2:duration=first:"
                "dropout_transition=0[mixed_audio]"
            )
        audio_label = "mixed_audio"
    if sfx_index is not None:
        delay_ms = round(sfx_start_seconds * 1000)
        audio_filters.append(
            f"[{sfx_index}:a]aresample=48000,volume={sfx_volume:.3f},"
            f"adelay=delays={delay_ms}:all=1,atrim=duration={duration:.3f},"
            "asetpts=PTS-STARTPTS[sfx_track]"
        )
        audio_filters.append(
            f"[{audio_label}][sfx_track]amix=inputs=2:duration=first:"
            "dropout_transition=0[final_audio]"
        )
        audio_label = "final_audio"
    filter_parts.extend(audio_filters)
    font_size = 26 if aspect_ratio == "16:9" else 34
    brand_size = 20 if aspect_ratio == "16:9" else 25
    filter_parts.append(
        f"{base_label}drawgrid=width=80:height=80:thickness=1:color=0x26354b@0.28,"
        "drawbox=x=0:y=0:w=iw:h=7:color=0xD9B66F@0.95:t=fill,"
        f"drawtext=text='DECODE CYBER CRIME':fontcolor=0xD9B66F:fontsize={brand_size}:"
        "x=70:y=60:shadowcolor=black@0.6:shadowx=2:shadowy=2,"
        f"drawtext=textfile=title.txt:fontcolor=white:fontsize={font_size + 12}:expansion=none:"
        "x=(w-text_w)/2:y=h*0.15:box=1:boxcolor=0x101827@0.78:boxborderw=22[base]"
    )
    filter_parts.append(
        f"[{audio_label}]asplit=2[wave_audio][output_audio];"
        f"[wave_audio]showwaves=s={wave_width}x{wave_height}:mode=line:rate=30:"
        "colors=0xD9B66F,format=rgba[waves]"
    )
    filter_parts.append(
        f"[base][waves]overlay=(W-w)/2:{wave_y},"
        "subtitles=captions.ass[v]"
    )
    command.extend([
        "-filter_complex", ";".join(filter_parts),
        "-map", "[v]", "-map", "[output_audio]", "-c:v", "libx264",
        "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", "30",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags",
        "+faststart", str(output_path),
    ])
    progress_queue: queue.Queue = queue.Queue()
    with tempfile.TemporaryFile(mode="w+b") as error_log:
        process = subprocess.Popen(
            command, cwd=job_dir, stdout=subprocess.PIPE, stderr=error_log,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        def _read_progress():
            try:
                for line in process.stdout:
                    progress_queue.put(line.rstrip("\\r\\n"))
            finally:
                progress_queue.put(None)
        reader = threading.Thread(target=_read_progress, daemon=True)
        reader.start()
        reported = 0
        started = time.monotonic()
        try:
            while process.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    process.terminate()
                    try:
                        process.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
                    raise HTTPException(status_code=409, detail="Render cancelled by user.")
                if time.monotonic() - started > 7200:
                    process.kill()
                    process.wait(timeout=5)
                    raise HTTPException(status_code=504, detail="FFmpeg render exceeded the two-hour execution limit.")
                try:
                    line = progress_queue.get(timeout=0.25)
                except queue.Empty:
                    continue
                if line is None:
                    continue
                if line.startswith("out_time_ms="):
                    try:
                        elapsed = int(line.split("=", 1)[1]) / 1_000_000
                        percent = max(1, min(99, int(elapsed / duration * 100)))
                        if percent > reported:
                            reported = percent
                            if progress_callback:
                                progress_callback(percent, "Encoding video")
                    except (ValueError, ZeroDivisionError):
                        pass
                elif line == "progress=end":
                    reported = 100
                    if progress_callback:
                        progress_callback(100, "Finalizing MP4")
            reader.join(timeout=2)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
        error_log.seek(0)
        error_text = error_log.read().decode("utf-8", errors="replace")
        return_code = process.returncode
    if return_code != 0 or not output_path.exists():
        message = error_text[-1600:] if error_text else "Unknown FFmpeg error."
        raise HTTPException(
            status_code=500,
            detail="FFmpeg could not render this project. Confirm the backend FFmpeg build includes libass, drawtext, drawgrid, zoompan, showwaves and libx264. " + message,
        )
    return output_path, {
        "duration_seconds": round(duration, 2),
        "resolution": f"{width}x{height}",
        "render_mode": render_mode,
        "aspect_ratio": aspect_ratio,
        "title": title,
        "frame_rate": 30,
        "visual_assets": len(visual_assets),
        "video_clip_assets": sum(1 for _, name in visual_assets if Path(name).suffix.lower() in VIDEO_VISUAL_SUFFIXES),
        "scene_count": len(timeline),
        "scene_timeline": timeline,
        "audio_alignment": "silence_aware" if aligned_cut_count else "estimated_timing_fallback",
        "aligned_scene_cuts": aligned_cut_count,
        "subtitle_timing": "whisper_word_timestamps" if word_timestamps else "estimated_word_weighted_karaoke",
        "caption_style": caption_style,
        "render_style": "timed_scene_timeline_with_animated_motion_graphics_and_animated_captions" if timeline else "navy_motion_background_with_animated_captions",
        "motion_graphics": sorted({scene.get("graphic", "none") for scene in timeline if scene.get("graphic", "none") != "none"}),
        "transitions": sorted({scene.get("transition", "cut") for scene in timeline if scene.get("transition", "cut") != "cut"}),
        "background_music": background_music is not None,
        "music_ducking": background_music is not None and duck_music,
        "sound_effect": sound_effect is not None,
    }
