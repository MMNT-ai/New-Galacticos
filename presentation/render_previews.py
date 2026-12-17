"""Render actual PowerPoint slides to high-res PNG previews via PowerPoint COM automation."""
from __future__ import annotations

from pathlib import Path
import win32com.client

PPTX = Path(r"W:\Football Project\New Galacticos\presentation\New_Galacticos_DEPI_Story.pptx")
OUT_DIR = Path(r"W:\Football Project\New Galacticos\presentation\previews")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def render_pptx_to_pngs() -> None:
    ppt = win32com.client.Dispatch("PowerPoint.Application")
    try:
        # Open ReadOnly=True, Untitled=False, WithWindow=False so it stays silent
        pres = ppt.Presentations.Open(str(PPTX), True, False, False)
        try:
            for idx in range(1, pres.Slides.Count + 1):
                out_png = OUT_DIR / f"slide_{idx:02d}.png"
                pres.Slides(idx).Export(str(out_png), "PNG", 1920, 1080)
                print(f"Rendered {out_png.name} ({out_png.stat().st_size // 1024} KB)")
        finally:
            pres.Close()
    finally:
        ppt.Quit()


if __name__ == "__main__":
    render_pptx_to_pngs()
