# Motion & Interactivity Plan — New Galácticos DEPI Deck

## 1. Motion Philosophy (User-Approved)
- **Transitions between slides ONLY (`0` in-slide click-to-reveal animations).**
- Every slide opens immediately complete so `1 click = next slide` during the live DEPI defense — zero awkward multi-click pauses inside a slide.
- Static build (`working/deck-static.pptx`) is preserved separately from the transitioned delivery deck (`final/New_Galacticos_DEPI_Story.pptx`).

## 2. Native Slide Transition Language
| Slides | Narrative Role | Native PowerPoint Transition | Duration |
|---|---|---|---|
| Slide 01 | Opening Cover & Dilemma | `Fade Smoothly` (`ppEffectFadeSmoothly`) | `0.45s` |
| Slides 02, 04, 06, 11, 13, 14 | Major Act / Chapter Transitions | `Push Left` (`ppEffectPushLeft`) | `0.60s` |
| Slides 03, 05, 07, 08, 09, 10, 12 | In-Chapter Continuation & Deep Dives | `Fade Smoothly` (`ppEffectFadeSmoothly`) | `0.45s` |

## 3. Native Interactive Elements (`84` Slide-Jump Links + Silent Live Launch)
- **Interactive Chapter Navigation Bar** (Slides `02–14`): Clicking `Story` (Slide 1), `Data` (Slide 4), `ML / DL` (Slide 6), `CV` (Slide 11), `Platform` (Slide 13), or `Live` (Slide 14) jumps straight to that chapter.
- **Clickable Notebook Cards** (Slide `06`): Clicking Notebook 01 / 02 / 03 jumps directly to Slides `07`, `08`, or `09`.
- **Stealth 1-Click Website Launch** (Slide `14`): Clicking **"Open New Galácticos Website →"** invokes `..\launcher\launch_live_demo.vbs` -> `silent_demo_launch.py` (`pythonw.exe`, `0` CMD windows), opening `http://localhost:3010` directly if live or showing branded `launching.html` while silently starting FastAPI (`:8010`) + Next.js (`:3010`).

## 4. Verification Protocol
- Verify `<p:transition>` present on all `14/14` slides and `<p:timing>` = `0` via OOXML zip inspection.
- Open in Microsoft PowerPoint via COM (`apply_motion.py`) with zero repair warnings and export `1920x1080` PNG previews + `contact_sheet_final.png`.
