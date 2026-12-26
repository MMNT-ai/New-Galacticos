"""Generate Obsidian + Electric Lime icons for New Galacticos desktop shortcuts."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


LAUNCHER_DIR = Path(__file__).resolve().parent


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def build_launch_icon(out_path: Path) -> None:
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Outer obsidian rounded badge
    pad = 12
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=58,
        fill=(11, 16, 30, 255),
        outline=(200, 255, 77, 255),
        width=8,
    )

    # Subtle violet inner ring accent
    draw.rounded_rectangle(
        [pad + 14, pad + 14, size - pad - 14, size - pad - 14],
        radius=46,
        outline=(139, 123, 255, 115),
        width=3,
    )

    # Electric lime football pitch diamond accent at bottom center
    cx, cy = size // 2, 188
    draw.polygon(
        [(cx, cy - 16), (cx + 24, cy), (cx, cy + 16), (cx - 24, cy)],
        fill=(63, 216, 255, 220),
    )

    # Crisp NG monogram
    font = _load_font(104)
    text = "NG"
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (size - tw) // 2 - bbox[0]
    ty = 56 - bbox[1]
    draw.text((tx, ty), text, font=font, fill=(200, 255, 77, 255))

    # Small cyan top dot
    draw.ellipse([size - 58, 34, size - 36, 56], fill=(200, 255, 77, 255))

    img.save(out_path, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])


def build_stop_icon(out_path: Path) -> None:
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = 14
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=58,
        fill=(18, 12, 24, 255),
        outline=(255, 107, 147, 255),
        width=9,
    )

    # Crisp stop square
    sq = 84
    left = (size - sq) // 2
    draw.rounded_rectangle(
        [left, left, left + sq, left + sq],
        radius=16,
        fill=(255, 107, 147, 255),
    )

    img.save(out_path, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])


def build_reset_icon(out_path: Path) -> None:
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = 14
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=58,
        fill=(11, 18, 32, 255),
        outline=(63, 216, 255, 255),
        width=9,
    )

    # Crisp circular reload/reset arc
    arc_pad = 64
    draw.arc(
        [arc_pad, arc_pad, size - arc_pad, size - arc_pad],
        start=35,
        end=315,
        fill=(63, 216, 255, 255),
        width=20,
    )
    # Arrowhead at top-right of the arc
    draw.polygon(
        [(188, 60), (196, 112), (144, 96)],
        fill=(200, 255, 77, 255),
    )

    img.save(out_path, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])


def main() -> None:
    build_launch_icon(LAUNCHER_DIR / "new_galacticos.ico")
    build_stop_icon(LAUNCHER_DIR / "stop_new_galacticos.ico")
    build_reset_icon(LAUNCHER_DIR / "reset_new_galacticos.ico")
    print("Generated launcher icons successfully.")


if __name__ == "__main__":
    main()
