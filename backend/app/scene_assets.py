from __future__ import annotations

import io
import re
from typing import Any

from PIL import Image, ImageDraw, ImageFont

WIDTH = 1280
HEIGHT = 720
MAX_SCENES = 20
MAX_DIRECTION_CHARS = 500
MAX_TITLE_CHARS = 100


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, size: int, fill=(235, 242, 250)):
    safe_text = text[:100].encode("ascii", "replace").decode("ascii")
    draw.text(xy, safe_text, font=_font(size), fill=fill)


def _base() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (WIDTH, HEIGHT))
    pixels = image.load()
    for y in range(HEIGHT):
        blend = y / max(1, HEIGHT - 1)
        color = (int(9 + 8 * blend), int(15 + 13 * blend), int(27 + 22 * blend))
        for x in range(WIDTH):
            pixels[x, y] = color
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH, 8), fill=(217, 182, 111))
    draw.rectangle((42, 42, WIDTH - 42, HEIGHT - 42), outline=(42, 58, 78), width=2)
    _label(draw, (72, 58), "ASTRA DOCUMENTARY STUDIO  /  VISUAL CONCEPT", 24, (217, 182, 111))
    return image, draw


def _draw_phone(draw: ImageDraw.ImageDraw):
    draw.rounded_rectangle((470, 150, 810, 620), radius=38, fill=(18, 29, 46), outline=(112, 215, 230), width=5)
    draw.rounded_rectangle((495, 190, 785, 570), radius=18, fill=(8, 15, 27), outline=(48, 67, 90), width=2)
    draw.rounded_rectangle((520, 225, 760, 295), radius=12, fill=(34, 52, 75))
    _label(draw, (540, 248), "INCOMING MESSAGE", 22, (112, 215, 230))
    draw.rounded_rectangle((520, 320, 760, 430), radius=12, fill=(28, 43, 63))
    _label(draw, (540, 340), "Urgent account notice", 22)
    _label(draw, (540, 378), "Review sender and URL", 18, (255, 141, 141))
    draw.rounded_rectangle((540, 455, 740, 505), radius=10, fill=(117, 214, 161))
    _label(draw, (575, 470), "VERIFY FIRST", 22, (9, 20, 30))


def _draw_network(draw: ImageDraw.ImageDraw, index: int):
    nodes = [(230, 300), (500, 190), (770, 310), (1030, 190), (500, 510), (850, 530)]
    edges = [(0, 1), (1, 2), (2, 3), (1, 4), (2, 5), (4, 5)]
    for a, b in edges:
        draw.line((nodes[a], nodes[b]), fill=(60, 117, 143), width=5)
    for i, (x, y) in enumerate(nodes):
        color = (217, 182, 111) if i == index % len(nodes) else (112, 215, 230)
        draw.ellipse((x - 34, y - 34, x + 34, y + 34), fill=(19, 42, 61), outline=color, width=5)
        _label(draw, (x - 10, y - 12), str(i + 1), 24, color)


def _draw_banking(draw: ImageDraw.ImageDraw):
    cards = [(145, 220, 430, 470), (500, 220, 780, 470), (850, 220, 1135, 470)]
    labels = ["MESSAGE", "PAYMENT", "ACCOUNT"]
    for index, bounds in enumerate(cards):
        draw.rounded_rectangle(bounds, radius=18, fill=(20, 34, 53), outline=(112, 215, 230), width=3)
        _label(draw, (bounds[0] + 28, bounds[1] + 35), labels[index], 28, (217, 182, 111))
        for row in range(3):
            y = bounds[1] + 100 + row * 48
            draw.rounded_rectangle((bounds[0] + 28, y, bounds[2] - 28, y + 14), radius=6, fill=(48 + row * 8, 68 + row * 8, 91 + row * 8))
        if index < 2:
            draw.line((bounds[2] + 18, 345, cards[index + 1][0] - 18, 345), fill=(112, 215, 230), width=5)
            draw.polygon([(cards[index + 1][0] - 30, 333), (cards[index + 1][0] - 10, 345), (cards[index + 1][0] - 30, 357)], fill=(112, 215, 230))


def _draw_wave(draw: ImageDraw.ImageDraw):
    center = 390
    points = []
    for x in range(150, 1130, 8):
        envelope = 0.25 + 0.75 * abs(((x * 17) % 173) / 86.5 - 1)
        y = center + int((55 + (x % 91)) * envelope * (1 if (x // 8) % 2 else -1))
        points.append((x, y))
    draw.line(points, fill=(112, 215, 230), width=5)
    draw.line((150, center, 1130, center), fill=(217, 182, 111), width=2)


def generate_scene_visual(title: str, visual_direction: str, scene_number: int) -> bytes:
    """Render an original illustrative documentary graphic, not photographic evidence."""
    if not isinstance(title, str) or len(title) > MAX_TITLE_CHARS:
        raise ValueError("Scene title must be 100 characters or fewer.")
    if not isinstance(visual_direction, str) or len(visual_direction) > MAX_DIRECTION_CHARS:
        raise ValueError("Visual direction must be 500 characters or fewer.")
    if isinstance(scene_number, bool) or not isinstance(scene_number, int) or not 1 <= scene_number <= MAX_SCENES:
        raise ValueError("Scene number must be between 1 and 20.")

    image, draw = _base()
    direction = visual_direction.casefold()
    if any(word in direction for word in ("smartphone", "message", "sms", "whatsapp", "phone")):
        _draw_phone(draw)
    elif any(word in direction for word in ("bank", "upi", "payment", "transaction")):
        _draw_banking(draw)
    elif any(word in direction for word in ("network", "server", "database", "browser", "topology")):
        _draw_network(draw, scene_number)
    elif any(word in direction for word in ("waveform", "synthetic media", "neural", "ai ")):
        _draw_wave(draw)
        for x in range(200, 1100, 180):
            draw.ellipse((x - 22, 180, x + 22, 224), fill=(20, 43, 62), outline=(217, 182, 111), width=3)
    elif any(word in direction for word in ("investigation", "evidence", "complaint", "legal", "document")):
        for index in range(4):
            x = 240 + index * 210
            draw.rounded_rectangle((x, 210 + (index % 2) * 42, x + 150, 470 + (index % 2) * 42), radius=10, fill=(22, 36, 55), outline=(112, 215, 230), width=3)
            for row in range(4):
                y = 245 + (index % 2) * 42 + row * 42
                draw.line((x + 22, y, x + 125, y), fill=(75, 101, 128), width=4)
        for index in range(3):
            draw.line((390 + index * 210, 340, 450 + index * 210, 380), fill=(217, 182, 111), width=3)
    else:
        _draw_network(draw, scene_number)

    safe_title = re.sub(r"\s+", " ", title).strip() or f"SCENE {scene_number:02d}"
    _label(draw, (74, 590), safe_title.upper()[:64], 34, (245, 247, 251))
    draw.rounded_rectangle((74, 645, 1206, 684), radius=8, fill=(34, 24, 25), outline=(255, 141, 141), width=2)
    _label(draw, (94, 655), "ILLUSTRATIVE GRAPHIC  •  NOT REAL SCREENSHOTS OR VERIFIED EVIDENCE", 20, (255, 171, 171))
    output = io.BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()
