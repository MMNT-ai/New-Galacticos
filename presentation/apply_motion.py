"""Apply sleek native Microsoft PowerPoint Slide Transitions via COM (zero in-slide click animations).

Follows pptx-pro-workshop-v2 workflow:
- Reads untouched static build from presentation/working/deck-static.pptx
- Applies native <p:transition> between slides (PushLeft on Act shifts, FadeSmoothly within acts)
- Ensures 0 in-slide click animations per user preference (1 click = next slide)
- Writes final deck to presentation/final/New_Galacticos_DEPI_Story.pptx + presentation/New_Galacticos_DEPI_Story.pptx
- Exports 1920x1080 PNG previews, builds contact_sheet_final.png, and runs OOXML XML verification.
"""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
from PIL import Image
import win32com.client

BASE = Path(r"W:\Football Project\New Galacticos\presentation")
STATIC_PPTX = BASE / "working" / "deck-static.pptx"
FINAL_DIR = BASE / "final"
FINAL_PPTX = FINAL_DIR / "New_Galacticos_DEPI_Story.pptx"
ROOT_PPTX = BASE / "New_Galacticos_DEPI_Story.pptx"
PREVIEWS = BASE / "previews"
RENDERS = BASE / "renders"

FINAL_DIR.mkdir(parents=True, exist_ok=True)
PREVIEWS.mkdir(parents=True, exist_ok=True)
RENDERS.mkdir(parents=True, exist_ok=True)

# PowerPoint COM Native Slide Transition Constants
PP_EFFECT_FADE_SMOOTHLY = 3849
PP_EFFECT_PUSH_LEFT = 3844

# Major Act-opening slides get crisp PushLeft; in-chapter slides get FadeSmoothly
ACT_PUSH_SLIDES = {2, 4, 6, 11, 13, 14}


def verify_ooxml(pptx_path: Path) -> None:
    with zipfile.ZipFile(pptx_path, "r") as zf:
        slide_files = sorted(
            [n for n in zf.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml")],
            key=lambda s: int(s.split("slide")[-1].split(".")[0]),
        )
        transitions_found = 0
        timings_found = 0
        for sf in slide_files:
            xml = zf.read(sf).decode("utf-8", errors="ignore")
            if "<p:transition" in xml:
                transitions_found += 1
            if "<p:timing" in xml:
                timings_found += 1
        print(f"OOXML_CHECK: slides={len(slide_files)} | <p:transition>={transitions_found}/{len(slide_files)} | <p:timing>={timings_found}")


def build_contact_sheet(out_path: Path, count: int = 14) -> None:
    imgs = [Image.open(PREVIEWS / f"slide_{i:02d}.png").resize((480, 270), Image.LANCZOS) for i in range(1, count + 1)]
    cols, rows, pad = 4, 4, 16
    sheet = Image.new("RGB", (cols * 480 + (cols + 1) * pad, rows * 270 + (rows + 1) * pad), (226, 232, 240))
    for idx, im in enumerate(imgs):
        r, c = divmod(idx, cols)
        sheet.paste(im, (pad + c * (480 + pad), pad + r * (270 + pad)))
    sheet.save(out_path)
    print(f"CONTACT_SHEET: Saved {out_path}")


def main() -> None:
    shutil.copy2(STATIC_PPTX, FINAL_PPTX)

    ppt = win32com.client.Dispatch("PowerPoint.Application")
    try:
        pres = ppt.Presentations.Open(str(FINAL_PPTX), False, False, False)
        try:
            for idx in range(1, pres.Slides.Count + 1):
                sl = pres.Slides(idx)

                # 1. Remove ALL in-slide click animations so every slide appears complete immediately
                seq = sl.TimeLine.MainSequence
                while seq.Count > 0:
                    seq.Item(1).Delete()

                # 2. Apply sleek native Slide Transition between slides
                tr = sl.SlideShowTransition
                tr.AdvanceOnClick = True
                tr.AdvanceOnTime = False
                if idx in ACT_PUSH_SLIDES:
                    tr.EntryEffect = PP_EFFECT_PUSH_LEFT
                    tr.Duration = 0.60
                else:
                    tr.EntryEffect = PP_EFFECT_FADE_SMOOTHLY
                    tr.Duration = 0.45

                out_png = PREVIEWS / f"slide_{idx:02d}.png"
                sl.Export(str(out_png), "PNG", 1920, 1080)
                t_name = "PushLeft (0.60s)" if idx in ACT_PUSH_SLIDES else "FadeSmoothly (0.45s)"
                print(f"Slide {idx:02d}: transition={t_name} | in-slide animations=0")

            pres.Save()
        finally:
            pres.Close()
    finally:
        ppt.Quit()

    shutil.copy2(FINAL_PPTX, ROOT_PPTX)
    verify_ooxml(FINAL_PPTX)
    build_contact_sheet(RENDERS / "contact_sheet_final.png", count=14)
    print(f"SUCCESS: Final deck -> {FINAL_PPTX} (mirrored to {ROOT_PPTX})")


if __name__ == "__main__":
    main()
