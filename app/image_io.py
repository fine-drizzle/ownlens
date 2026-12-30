"""One canonical orientation/color conversion for every image pipeline."""
from __future__ import annotations

from PIL import Image, ImageOps


def oriented_rgb(image: Image.Image,
                 background: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """Apply EXIF orientation and return a detached RGB image.

    Palette images can store per-entry transparency as a byte string. Pillow
    intentionally warns when those images are converted straight to RGB,
    because that discards alpha ambiguously. Convert to RGBA first and flatten
    it onto a deterministic background so thumbnails and every embedding path
    see the same pixels without emitting a warning.
    """
    oriented = ImageOps.exif_transpose(image)
    has_alpha = oriented.mode in ("RGBA", "LA")
    palette_transparency = oriented.mode == "P" and "transparency" in oriented.info
    if has_alpha or palette_transparency:
        rgba = oriented.convert("RGBA")
        base = Image.new("RGBA", rgba.size, (*background, 255))
        return Image.alpha_composite(base, rgba).convert("RGB")
    return oriented.convert("RGB")
