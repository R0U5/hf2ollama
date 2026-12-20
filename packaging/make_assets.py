#!/usr/bin/env python3
"""Generate hf2ollama's installer assets: icon and wizard images.

Usage (from packaging/):
    python make_assets.py --accent "#2563EB" --out-dir assets

The icon is a blue rounded square with a white "h" mark. No external fonts
or network access; Pillow only.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ICON_SIZES = (16, 24, 32, 48, 64, 128, 256)
WIZARD_SIZES = (164, 55, 110)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=max(8, size))
    except TypeError:
        return ImageFont.load_default()


def _hex_rgb(value: str) -> tuple[int, int, int]:
    value = value.strip().lstrip("#")
    if len(value) != 6:
        raise SystemExit(f"accent must be #RRGGBB, got {value!r}")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def icon_image(size: int, accent: tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    radius = max(2, int(size * 0.22))
    draw.rounded_rectangle([0, 0, size - 1, size - 1], radius=radius, fill=accent + (255,))
    font = _font(int(size * 0.58))
    draw.text((size / 2, size / 2 + size * 0.02), "h", fill=(255, 255, 255, 255), anchor="mm", font=font)
    return img


def wizard_image(width: int, height: int, accent: tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([0, 0, width - 1, height - 1], radius=max(4, min(width, height) // 20), fill=accent + (255,))
    title_font = _font(int(min(width, height) * 0.11))
    sub_font = _font(int(min(width, height) * 0.055))
    draw.text((width / 2, height * 0.38), "hf2ollama", fill=(255, 255, 255, 255), anchor="mm", font=title_font)
    draw.text(
        (width / 2, height * 0.52),
        "Hugging Face to Ollama",
        fill=(255, 255, 255, 235),
        anchor="mm",
        font=sub_font,
    )
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate hf2ollama installer assets.")
    parser.add_argument("--accent", default="#2563EB", help="#RRGGBB brand color")
    parser.add_argument("--icon", default=None,
                        help="Optional source image for the icon; default is the generated mark")
    parser.add_argument("--out-dir", default="assets", help="Output directory")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    accent = _hex_rgb(args.accent)

    icon = None
    if args.icon and os.path.exists(args.icon):
        icon = Image.open(args.icon).convert("RGBA")
        if icon.size != (256, 256):
            icon = icon.resize((256, 256), Image.Resampling.LANCZOS)
    else:
        icon = icon_image(256, accent)
    icon.save(out / "hf2ollama.ico", format="ICO", sizes=[(s, s) for s in ICON_SIZES])
    (out / "hf2ollama-164x314.png").parent.mkdir(parents=True, exist_ok=True)
    wizard_image(164, 314, accent).save(out / "hf2ollama-164x314.png", format="PNG")
    wizard_image(55, 55, accent).save(out / "hf2ollama-55x55.png", format="PNG")
    wizard_image(110, 110, accent).save(out / "hf2ollama-110x110.png", format="PNG")

    print(f"wrote {out / 'hf2ollama.ico'}")
    print(f"wrote {out / 'hf2ollama-164x314.png'}")
    print(f"wrote {out / 'hf2ollama-55x55.png'}")
    print(f"wrote {out / 'hf2ollama-110x110.png'}")


if __name__ == "__main__":
    main()