"""Render static/app.ico (desktop window + taskbar icon) from the favicon design.

Same shapes as the inline SVG favicon in static/index.html (32-unit grid),
drawn 32x oversampled with Pillow and downsampled, so no SVG renderer is
needed.  Re-run after changing the favicon:

    .venv/Scripts/python.exe scripts/make_app_icon.py
"""
from pathlib import Path

from PIL import Image, ImageDraw

BG = "#202126"
ACCENT = "#cf9a52"
SCALE = 32                       # 32 單位 × 32 = 1024 px 畫布
OUT = Path(__file__).resolve().parent.parent / "static" / "app.ico"
STATIC_DIR = OUT.parent
SIZES = [16, 24, 32, 48, 64, 128, 256]
PWA_PNG_SIZES = [180, 192, 512]


def u(*values: float) -> list[float]:
    return [v * SCALE for v in values]


def render(size: int = 256, *, opaque_bg: bool = False) -> Image.Image:
    base = BG if opaque_bg else (0, 0, 0, 0)
    img = Image.new("RGBA", (32 * SCALE, 32 * SCALE), base)
    d = ImageDraw.Draw(img)
    # 外框:rect x=1.6 w=28.8 rx=9,stroke 2.2 置中 → 外緣內縮 0.5、內緣內縮 2.7
    d.rounded_rectangle(u(0.5, 0.5, 31.5, 31.5), radius=10.1 * SCALE, fill=ACCENT)
    d.rounded_rectangle(u(2.7, 2.7, 29.3, 29.3), radius=7.9 * SCALE, fill=BG)
    d.rounded_rectangle(u(8, 8.6, 24, 11.2), radius=1.3 * SCALE, fill=ACCENT)
    d.polygon([tuple(u(x, y)) for x, y in
               ((8, 23.4), (13, 16.2), (16.6, 20.4), (21, 12.6), (24, 23.4))], fill=ACCENT)
    return img.resize((size, size), Image.LANCZOS)


if __name__ == "__main__":
    render(256).save(OUT, sizes=[(s, s) for s in SIZES])
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
    icons_dir = STATIC_DIR / "icons"
    icons_dir.mkdir(exist_ok=True)
    for s in PWA_PNG_SIZES:
        png = icons_dir / f"icon-{s}.png"
        # iOS apple-touch-icon fills transparent corners black; use opaque BG for 180px.
        render(s, opaque_bg=(s == 180)).save(png, format="PNG", optimize=True)
        print(f"wrote {png} ({png.stat().st_size} bytes)")
