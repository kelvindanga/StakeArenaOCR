"""Generate a small eFootball-style screenshot PNG for smoke tests."""

import io
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/opencode/screenshot.png")

font_candidates = [
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
]
font_path = next((p for p in font_candidates if Path(p).exists()), None)
font = ImageFont.truetype(font_path, 72) if font_path else ImageFont.load_default(size=72)

image = Image.new("RGB", (1280, 720), "white")
draw = ImageDraw.Draw(image)
draw.text((80, 120), "FINAL SCORE", fill="black", font=font)
draw.text((80, 260), "StakeArena 2 - 1 Rivals", fill="black", font=font)
draw.text((80, 380), "Possession 58%", fill="black", font=font)
buffer = io.BytesIO()
image.save(buffer, format="PNG")
out.write_bytes(buffer.getvalue())
print(f"wrote {out} ({len(buffer.getvalue())} bytes)")