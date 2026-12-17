"""Build New Galacticos DEPI Storytelling Presentation (Editable PPTX, 16:9 Light Theme).

Co-created step by step following pptx-collaboration-skills.
Currently implements Act I (Slides 1-3: Cover & Dilemma, Problem Unpacked, Enter New Galacticos).
"""
from __future__ import annotations

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

BASE = Path(r"W:\Football Project\New Galacticos\presentation")
ASSETS = BASE / "assets"
WORKING_DIR = BASE / "working"
FINAL_DIR = BASE / "final"
WORKING_DIR.mkdir(parents=True, exist_ok=True)
FINAL_DIR.mkdir(parents=True, exist_ok=True)
STATIC_PPTX = WORKING_DIR / "deck-static.pptx"
OUT_PPTX = BASE / "New_Galacticos_DEPI_Story.pptx"

# Exact New Galacticos Light Mode Design Tokens (from frontend/src/app/globals.css)
C_BG_HERO = RGBColor(0xF4, 0xF5, 0xF9)   # Seamless match with Nano Banana illustration
C_BG = RGBColor(0xF5, 0xF7, 0xFB)        # --bg
C_CARD = RGBColor(0xFF, 0xFF, 0xFF)      # --panel
C_PANEL2 = RGBColor(0xF8, 0xFA, 0xFC)    # --panel-2
C_INK = RGBColor(0x10, 0x17, 0x2A)       # --ink
C_MUTED = RGBColor(0x5B, 0x65, 0x79)     # --muted
C_FAINT = RGBColor(0x6C, 0x77, 0x8B)     # --faint
C_LINE = RGBColor(0xE3, 0xE8, 0xF1)      # --line
C_GREEN = RGBColor(0x5F, 0x9C, 0x00)     # --lime (light)
C_GREEN_BG = RGBColor(0xEE, 0xF6, 0xE2)
C_VIOLET = RGBColor(0x6B, 0x5C, 0xE0)    # --violet (light)
C_VIOLET_BG = RGBColor(0xF1, 0xEF, 0xFD)
C_ROSE = RGBColor(0xD9, 0x3A, 0x6B)      # --pink (light)
C_ROSE_BG = RGBColor(0xFD, 0xF0, 0xF4)

FONT = "Segoe UI"


def set_slide_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill: RGBColor, line: RGBColor | None = None, line_pt: float = 1.0, rounded: bool = True, radius: float = 0.08):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        sh.adjustments[0] = radius
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line is not None:
        sh.line.color.rgb = line
        sh.line.width = Pt(line_pt)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def add_textbox(slide, x, y, w, h, text: str, size: float, color: RGBColor = C_INK, bold: bool = False, italic: bool = False, align=PP_ALIGN.LEFT, line_spacing: float = 1.2, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return tb


def add_eyebrow(slide, x, y, text: str, color: RGBColor = C_GREEN):
    """Clean Swiss editorial eyebrow: short accent rule + crisp uppercase label (no generic pill clutter)."""
    add_rect(slide, x, y + 0.14, 0.28, 0.035, fill=color, line=None, rounded=True, radius=0.5)
    return add_textbox(slide, x + 0.36, y, 4.4, 0.30, text, size=9.2, color=color, bold=True, valign=MSO_ANCHOR.MIDDLE)


def add_pill(slide, x, y, w, h, text: str, bg: RGBColor, fg: RGBColor, size: float = 10.5):
    sh = add_rect(slide, x, y, w, h, fill=bg, line=None, rounded=True, radius=0.5)
    tf = sh.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.12)
    tf.margin_right = Inches(0.12)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.color.rgb = fg
    return sh


CHAPTER_TABS = [
    ("Story", 0, 0.72),
    ("Data", 3, 0.66),
    ("ML / DL", 5, 0.84),
    ("CV", 10, 0.56),
    ("Platform", 12, 0.86),
    ("Live", 13, 0.64),
]

# Deferred slide-jump links: list of (shape, target_slide_0based_idx)
_PENDING_JUMPS: list[tuple[object, int]] = []


def _chapter_for_slide(slide_num: int) -> str:
    if slide_num <= 3:
        return "Story"
    if slide_num <= 5:
        return "Data"
    if slide_num <= 10:
        return "ML / DL"
    if slide_num <= 12:
        return "CV"
    if slide_num == 13:
        return "Platform"
    return "Live"


def add_chapter_nav(slide, slide_num: int) -> None:
    """Add interactive clickable chapter-jump pills in the top-right header."""
    active = _chapter_for_slide(slide_num)
    gap = 0.08
    total_w = sum(w for _, _, w in CHAPTER_TABS) + gap * (len(CHAPTER_TABS) - 1)
    # On Slide 14 the comic sits on the right, so place nav neatly next to the top-left badge
    start_x = 3.60 if slide_num == 14 else (12.68 - total_w)
    y = 0.43
    cx = start_x
    for label, target_idx, w in CHAPTER_TABS:
        is_act = (label == active)
        bg = C_GREEN if is_act else C_CARD
        fg = C_CARD if is_act else C_MUTED
        border = None if is_act else C_LINE
        sh = add_rect(slide, cx, y, w, 0.30, fill=bg, line=border, line_pt=0.75, rounded=True, radius=0.5)
        sh.name = f"NAV_PILL_{label}"
        tf = sh.text_frame
        tf.word_wrap = False
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = Inches(0.04)
        tf.margin_right = Inches(0.04)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = label
        r.font.name = FONT
        r.font.size = Pt(8.2)
        r.font.bold = is_act
        r.font.color.rgb = fg
        _PENDING_JUMPS.append((sh, target_idx))
        cx += w + gap


def add_footer(slide, slide_num: int, total_label: str = "New Galácticos · DEPI"):
    add_chapter_nav(slide, slide_num)
    r_line = add_rect(slide, 0.65, 6.95, 12.03, 0.012, fill=C_LINE, line=None, rounded=False)
    r_line.name = "FOOTER_LINE"
    t1 = add_textbox(slide, 0.65, 7.03, 6.5, 0.3, f"{total_label}  |  Khaled Rabbah & Mohamed Mostafa", size=9.5, color=C_FAINT)
    t1.name = "FOOTER_LEFT"
    t2 = add_textbox(slide, 11.4, 7.03, 1.28, 0.3, f"{slide_num:02d}", size=9.5, color=C_FAINT, bold=True, align=PP_ALIGN.RIGHT)
    t2.name = "FOOTER_NUM"


def set_notes(slide, text: str) -> None:
    ns = slide.notes_slide
    ns.notes_text_frame.text = text


# ==============================================================================
# SLIDE 1 — COVER & THE SCOUT'S DILEMMA (WITH DEPI + MCIT LOGOS + NANO BANANA)
# ==============================================================================
def build_slide_01(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_BG_HERO)

    # Top institutional logo bar: DEPI (left) + MCIT Ministry (right)
    depi_path = ASSETS / "depi_logo.png"
    mcit_path = ASSETS / "mcit_logo.png"
    slide.shapes.add_picture(str(depi_path), Inches(0.65), Inches(0.36), height=Inches(0.84))
    slide.shapes.add_picture(str(mcit_path), Inches(10.85), Inches(0.36), height=Inches(0.84))
    add_rect(slide, 0.65, 1.32, 12.03, 0.014, fill=C_LINE, line=None, rounded=False)

    # Right panel: Nano Banana minimalist scout dilemma illustration (blends seamlessly into #F4F5F9)
    hero_path = ASSETS / "hero_scout_dilemma.jpg"
    slide.shapes.add_picture(str(hero_path), Inches(6.55), Inches(1.55), width=Inches(6.25))

    # Left panel: Brand Identity + Storytelling Opening Questions
    add_pill(slide, 0.65, 1.62, 3.35, 0.34, "AI FOOTBALL SCOUTING  ·  DEPI", bg=C_GREEN_BG, fg=C_GREEN, size=9.5)

    # Brand Title + Green Dot Accent
    add_rect(slide, 0.65, 2.36, 0.14, 0.14, fill=C_GREEN, line=None, rounded=True, radius=0.5)
    add_textbox(slide, 0.90, 2.02, 5.6, 0.72, "New Galácticos", size=38, color=C_INK, bold=True)
    add_textbox(
        slide, 0.65, 2.82, 5.7, 0.68,
        "From Scouting by Chance to Scouting with Clarity.",
        size=16.5, color=C_MUTED, bold=False, line_spacing=1.25
    )

    # Storytelling Hook Questions Card (3 crisp questions the scout asks)
    add_textbox(slide, 0.65, 3.65, 5.5, 0.32, "EVERY SCOUTING JOURNEY STARTS WITH THE SAME QUESTIONS:", size=9.2, color=C_VIOLET, bold=True)

    questions = [
        ("01", "Was that brilliant match real consistency — or just one lucky day?"),
        ("02", "How many stadiums and academies can one scout possibly reach?"),
        ("03", "Out of hundreds of players, who actually fits our coach's system?"),
    ]
    y_q = 4.04
    for num, q_text in questions:
        add_rect(slide, 0.65, y_q, 5.65, 0.64, fill=C_CARD, line=C_LINE, line_pt=1.0, rounded=True, radius=0.16)
        add_pill(slide, 0.80, y_q + 0.15, 0.46, 0.34, num, bg=C_VIOLET_BG, fg=C_VIOLET, size=9.5)
        add_textbox(slide, 1.38, y_q + 0.04, 4.78, 0.56, q_text, size=11.3, color=C_INK, bold=False, line_spacing=1.18, valign=MSO_ANCHOR.MIDDLE)
        y_q += 0.76

    # Presenters / Authors footer line
    add_rect(slide, 0.65, 6.58, 12.03, 0.014, fill=C_LINE, line=None, rounded=False)
    add_textbox(slide, 0.65, 6.72, 7.2, 0.35, "Engineered & Presented by  Khaled Rabbah  &  Mohamed Mostafa", size=11, color=C_INK, bold=True)
    add_textbox(slide, 8.8, 6.72, 3.88, 0.35, "Digital Egypt Pioneers Initiative (DEPI)", size=10.5, color=C_MUTED, align=PP_ALIGN.RIGHT)

    set_notes(
        slide,
        "افتتاحية الـ Storytelling (حوالي 45 ثانية):\n"
        "- نبدأ من غير أي كلام تقني؛ نشاور على الكشاف في الصورة.\n"
        "- تخيل إنك كشاف كرة قاعد في مدرج بتتفرج على ماتش، وشايف 22 لاعب قدامك... وعندك أسئلة كتير بتدور في دماغك في نفس اللحظة:\n"
        "  1) هل اللاعب اللي تألق النهارده ده مستواه حقيقي ولا مجرد صدفة ماتش واحد؟\n"
        "  2) كام ملعب وأكاديمية أقدر أروحها بنفسي خلال الموسم؟\n"
        "  3) ومن وسط مئات اللاعبين، مين فعلاً اللي يناسب طريقة لعب المدرب؟\n"
        "- من الحيرة دي بالظبط بدأت فكرة مشروعنا: New Galácticos."
    )


# ==============================================================================
# SLIDE 2 — THE PROBLEM UNPACKED (WHY TRADITIONAL SCOUTING LEAVES TALENT TO CHANCE)
# ==============================================================================
def build_slide_02(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_BG)

    add_eyebrow(slide, 0.65, 0.44, "01  ·  THE REAL PROBLEM", color=C_ROSE)
    add_textbox(
        slide, 0.65, 0.84, 11.8, 0.60,
        "Traditional Scouting Still Leaves Talent Discovery to Chance",
        size=28, color=C_INK, bold=True
    )
    add_textbox(
        slide, 0.65, 1.46, 11.4, 0.42,
        "Before data and AI, finding one right player meant fighting luck, geography, and endless hours of manual watching.",
        size=13.2, color=C_MUTED
    )

    # Editorial 2x2 Hairline Matrix (open breathing space — breaks generic rounded-card monotony)
    add_rect(slide, 0.65, 2.04, 12.03, 3.68, fill=C_CARD, line=C_LINE, line_pt=1.0, rounded=True, radius=0.04)
    # Crisp internal crosshair dividers
    add_rect(slide, 6.66, 2.26, 0.015, 3.24, fill=C_LINE, line=None, rounded=False)
    add_rect(slide, 0.92, 3.88, 11.48, 0.015, fill=C_LINE, line=None, rounded=False)

    cards = [
        (
            "01", "Random Visits & Luck",
            "Scouts travel to matches hoping to spot a standout. A career-changing decision often begins with being in the right stadium on the right day.",
            C_ROSE
        ),
        (
            "02", "Repeated Trips Just to Confirm",
            "One strong match is never enough proof. Scouts must attend match after match for the same player just to verify it was consistency, not luck.",
            C_VIOLET
        ),
        (
            "03", "Geographic Blind Spots",
            "Human scouts can only cover familiar academies and a handful of stadiums. Talented players in smaller leagues or distant regions stay invisible.",
            C_VIOLET
        ),
        (
            "04", "Wasted Time & Massive Noise",
            "To find one player who matches a coach's tactical need, scouts must sit through hundreds of players and dozens of hours of unindexed footage.",
            C_ROSE
        ),
    ]

    coords = [
        (0.92, 2.22), (6.96, 2.22),
        (0.92, 4.06), (6.96, 4.06),
    ]
    for (num, title, desc, accent), (cx, cy) in zip(cards, coords):
        add_textbox(slide, cx, cy, 0.68, 0.46, num, size=22, color=accent, bold=True)
        add_textbox(slide, cx + 0.66, cy + 0.06, 4.82, 0.36, title, size=14.5, color=C_INK, bold=True)
        add_textbox(slide, cx + 0.66, cy + 0.48, 4.82, 0.96, desc, size=11.3, color=C_MUTED, line_spacing=1.28)

    # Bottom Editorial Consequence Strip (clean left accent rule, no heavy outer red box)
    add_rect(slide, 0.65, 5.96, 12.03, 0.78, fill=C_ROSE_BG, line=None, rounded=True, radius=0.14)
    add_rect(slide, 0.65, 5.96, 0.09, 0.78, fill=C_ROSE, line=None, rounded=False)
    add_textbox(slide, 0.94, 6.06, 1.85, 0.56, "THE DOUBLE LOSS", size=9.6, color=C_ROSE, bold=True, valign=MSO_ANCHOR.MIDDLE)
    add_textbox(
        slide, 2.75, 6.06, 9.72, 0.56,
        "Coaches & clubs risk wrong signings and slow decisions — while genuinely talented players outside famous academies never get seen.",
        size=12.2, color=C_INK, bold=True, line_spacing=1.2, valign=MSO_ANCHOR.MIDDLE
    )

    add_footer(slide, 2)
    set_notes(
        slide,
        "شرح المشكلة (حوالي دقيقة):\n"
        "- الكشافة زمان كانت بتواجه 4 عقبات حقيقية:\n"
        "  1) العشوائية والصدفة: عشان توصل للاعب، كان الموضوع بيبدأ بصدفة وجودك في الملعب.\n"
        "  2) تكرار المشاهدة: لازم تحضرله كذا ماتش عشان تتأكد إن مستواه مش ضربة حظ.\n"
        "  3) المحدودية الجغرافية: الكشاف بيروح أكاديميات وملاعب معينة بس، فباقي الدوريات في الظل.\n"
        "  4) عشوائية الوقت والضوضاء: بتتفرج على عدد ضخم من اللاعبين عشان تلاقي واحد بس يناسب المدرب.\n"
        "- النتيجة الخسارة المزدوجة: المدرب بيقل عنده احتمال الاختيار الصح، واللاعب الموهوب فرصته بتضيع."
    )


# ==============================================================================
# SLIDE 3 — ENTER NEW GALACTICOS (NOW IT'S OUR TURN — ZERO TECH JARGON)
# ==============================================================================
def build_slide_03(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_BG)

    add_eyebrow(slide, 0.65, 0.44, "02  ·  THE TURNING POINT", color=C_GREEN)
    add_textbox(
        slide, 0.65, 0.88, 11.8, 0.62,
        "Now It's Our Turn: Meet New Galácticos",
        size=28, color=C_INK, bold=True
    )
    add_textbox(
        slide, 0.65, 1.50, 12.03, 0.42,
        "We built New Galácticos to replace guesswork with clarity — giving every club sharper decisions and every player a fair shot.",
        size=13.2, color=C_MUTED
    )

    # Left Column: Before (Traditional Scouting)
    add_rect(slide, 0.65, 2.18, 5.55, 3.45, fill=C_CARD, line=C_LINE, line_pt=1.0, rounded=True, radius=0.05)
    add_pill(slide, 0.92, 2.42, 2.45, 0.32, "BEFORE  ·  BY CHANCE", bg=C_PANEL2, fg=C_MUTED, size=9.2)
    old_items = [
        "A handful of local stadiums & familiar academies",
        "Weeks of repeat trips to confirm one player",
        "Judged by vague labels ('Midfielder', 'Forward') or raw goals",
        "Expensive mistakes for clubs; hidden talent stays unseen",
    ]
    yy = 2.94
    for it in old_items:
        add_rect(slide, 0.95, yy + 0.11, 0.10, 0.10, fill=C_FAINT, line=None, rounded=True, radius=0.5)
        add_textbox(slide, 1.18, yy, 4.8, 0.50, it, size=12, color=C_MUTED, line_spacing=1.22)
        yy += 0.62

    # Center Arrow Pill
    add_pill(slide, 6.32, 3.68, 0.70, 0.46, "→", bg=C_GREEN, fg=C_CARD, size=18)

    # Right Column: Now (New Galacticos)
    add_rect(slide, 7.14, 2.18, 5.54, 3.45, fill=C_CARD, line=C_GREEN, line_pt=1.6, rounded=True, radius=0.05)
    add_pill(slide, 7.40, 2.42, 2.85, 0.32, "NOW  ·  NEW GALÁCTICOS", bg=C_GREEN_BG, fg=C_GREEN, size=9.2)
    new_items = [
        "Wide visibility across leagues — from Europe to Egypt",
        "Objective scouting profiles ready in seconds, not months",
        "Understands how a player actually plays inside the coach's system",
        "Fair discovery for rising players + smarter, faster club decisions",
    ]
    yy = 2.94
    for it in new_items:
        add_rect(slide, 7.43, yy + 0.11, 0.10, 0.10, fill=C_GREEN, line=None, rounded=True, radius=0.5)
        add_textbox(slide, 7.66, yy, 4.82, 0.50, it, size=12, color=C_INK, bold=True, line_spacing=1.22)
        yy += 0.62

    # Bottom 3 Core Promises (Zero Tech Jargon)
    pillars = [
        ("See Further", "Spot overlooked players across 36+ leagues & local competitions."),
        ("Judge Fairly", "Evaluate tactical role, playing style, and upside — not just hype."),
        ("Watch Smarter", "Turn raw match video into clear player insight without endless rewatching."),
    ]
    px = 0.65
    for title, desc in pillars:
        add_rect(slide, px, 5.84, 3.84, 0.94, fill=C_CARD, line=C_LINE, line_pt=1.0, rounded=True, radius=0.12)
        add_textbox(slide, px + 0.20, 5.94, 3.44, 0.30, title, size=12.5, color=C_GREEN, bold=True)
        add_textbox(slide, px + 0.20, 6.24, 3.44, 0.46, desc, size=10.2, color=C_MUTED, line_spacing=1.18)
        px += 4.095

    add_footer(slide, 3)
    set_notes(
        slide,
        "لحظة الدخول والتعريف بينا (حوالي 45 ثانية — بدون كلام Tech لسه):\n"
        "- هنا جه دورنا: إحنا خالد رباح ومحمد مصطفى، وعملنا New Galácticos عشان نغيّر المعادلة من 'الصدفة' لـ 'الوضوح'.\n"
        "- بدل ما الكشاف يبقى محصور في كام ملعب ويقعد أسابيع يتأكد، المنصة بتديله 3 حاجات واضحة:\n"
        "  1) يشوف أبعد (دوريات كتير من أوروبا للدوري المصري).\n"
        "  2) يحكم بعدل (يعرف دور اللاعب الحقيقي جوه الملعب وأسلوب لعبه مش بس عدد أهدافه).\n"
        "  3) يتفرج بذكاء (يطلع خلاصة واضحة من فيديو الماتش من غير ما يضيع ساعات).\n"
        "- السؤال المنطقي دلوقتي: إزاي بنعمل ده فعليًا؟ ده اللي هنبدأ نكشفه في الجزء الجاي."
    )


# ==============================================================================
# SLIDE 4 — THE DATA HUNT & RAW DATA REALITY
# ==============================================================================
def build_slide_04(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_BG)

    add_eyebrow(slide, 0.65, 0.44, "03  ·  THE DATA REALITY", color=C_VIOLET)
    add_textbox(
        slide, 0.65, 0.88, 12.0, 0.62,
        "First Step to Solving Any Problem: Real Facts — Not Guesswork",
        size=27, color=C_INK, bold=True
    )
    add_textbox(
        slide, 0.65, 1.50, 12.0, 0.42,
        "No single public source had everything a scout needs — so we collected the data ourselves, and immediately hit raw-data reality.",
        size=13.2, color=C_MUTED
    )

    # LEFT COLUMN: Data Acquisition (No single source -> Scraping + APIs)
    add_rect(slide, 0.65, 2.15, 4.35, 3.65, fill=C_CARD, line=C_VIOLET, line_pt=1.4, rounded=True, radius=0.05)
    add_pill(slide, 0.90, 2.38, 2.55, 0.32, "STEP 1  ·  DATA COLLECTION", bg=C_VIOLET_BG, fg=C_VIOLET, size=9.0)
    add_textbox(slide, 0.90, 2.82, 3.85, 0.42, "Built From Scratch", size=17, color=C_INK, bold=True)
    add_textbox(
        slide, 0.90, 3.24, 3.85, 0.72,
        "Because no single database combined tactical stats, profiles, and valuations, we built our own pipeline:",
        size=11.0, color=C_MUTED, line_spacing=1.25
    )

    sources = [
        ("API-Football", "36 leagues of detailed match & per-90 event statistics"),
        ("2024 Historical", "Intentionally focused on 2024 data — you'll see why in ML"),
        ("Web Scraping", "Player profiles, portraits & market-value pools"),
    ]
    sy = 4.04
    for s_title, s_desc in sources:
        add_rect(slide, 0.90, sy, 3.85, 0.48, fill=C_PANEL2, line=C_LINE, line_pt=0.8, rounded=True, radius=0.16)
        add_textbox(slide, 1.04, sy + 0.03, 1.35, 0.42, s_title, size=10.2, color=C_INK, bold=True, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(slide, 2.35, sy + 0.03, 2.32, 0.42, s_desc, size=9.2, color=C_MUTED, line_spacing=1.1, valign=MSO_ANCHOR.MIDDLE)
        sy += 0.56

    # Bridge Arrow
    add_pill(slide, 5.14, 3.74, 0.62, 0.44, "→", bg=C_VIOLET, fg=C_CARD, size=17)

    # RIGHT COLUMN: Raw Data Reality (3 stacked horizontal cards)
    add_textbox(slide, 5.92, 2.12, 6.7, 0.34, "STEP 2  ·  WHAT WE DISCOVERED INSIDE THE RAW DATA:", size=9.5, color=C_ROSE, bold=True)

    issues = [
        (
            "01", "Players With Zero Real Minutes",
            "Thousands of squad-listed players barely stepped on the pitch — keeping them would flood scouting and distort every benchmark.",
            C_ROSE, C_ROSE_BG
        ),
        (
            "02", "Critical Nulls & Misleading Columns",
            "Important fields had heavy missingness. Several columns we expected to help had so many nulls they would actively break the models.",
            C_ROSE, C_ROSE_BG
        ),
        (
            "03", "Duplicate Meaning in Different Forms",
            "Multiple columns repeated the exact same fact — such as Birth Date and Player Age — adding noise without new football information.",
            C_VIOLET, C_VIOLET_BG
        ),
    ]
    iy = 2.52
    for num, ititle, idesc, acc, tint in issues:
        add_rect(slide, 5.92, iy, 6.76, 1.00, fill=C_CARD, line=C_LINE, line_pt=1.0, rounded=True, radius=0.10)
        add_rect(slide, 5.94, iy + 0.16, 0.07, 0.68, fill=acc, line=None, rounded=True, radius=0.4)
        add_pill(slide, 6.16, iy + 0.14, 0.46, 0.30, num, bg=tint, fg=acc, size=9.2)
        add_textbox(slide, 6.74, iy + 0.10, 5.75, 0.36, ititle, size=13.5, color=C_INK, bold=True)
        add_textbox(slide, 6.16, iy + 0.48, 6.32, 0.46, idesc, size=10.5, color=C_MUTED, line_spacing=1.2)
        iy += 1.14

    # Bottom Takeaway Bar
    add_rect(slide, 0.65, 6.02, 12.03, 0.72, fill=C_CARD, line=C_LINE, line_pt=1.0, rounded=True, radius=0.14)
    add_pill(slide, 0.85, 6.22, 1.55, 0.32, "KEY LESSON", bg=C_VIOLET_BG, fg=C_VIOLET, size=9.0)
    add_textbox(
        slide, 2.56, 6.10, 9.9, 0.54,
        "Raw football data is never model-ready. Cleaning, filtering active minutes, and auditing every column came before writing a single ML model.",
        size=11.8, color=C_INK, bold=True, valign=MSO_ANCHOR.MIDDLE
    )

    add_footer(slide, 4)
    set_notes(
        slide,
        "رحلة البحث عن الداتا وصدمة الداتا الخام (حوالي دقيقة):\n"
        "- عشان نحل المشكلة بجد، أول حاجة احتجناها هي داتا وحقائق نثق فيها.\n"
        "- دورنا ومالقيناش مصدر واحد جاهز تقدر تبني عليه قرار، فجمعناها بنفسنا عن طريق Web Scraping و APIs زي API-Football عبر 36 دوري.\n"
        "- وهنا تفصيلة مهمة خليها في بالك: ركزنا نجيب داتا تاريخية قديمة شوية من سنة 2024 — ومش هقولك ليه دلوقتي، هنكشف السبب في جزء الـ ML!\n"
        "- لكن بمجرد ما فتحنا الداتا الخام اتصدمنا بـ 3 حقائق:\n"
        "  1) فيه لاعيبة كتير جداً موجودة في القوائم بس ملعبوش ماتشات حقيقية.\n"
        "  2) فيه Nulls في أماكن حساسة، وأعمدة كنا فاكرين إنها هتساعد لكن الفقد فيها كان ضخم جداً وممكن يبوّظ الموديل.\n"
        "  3) وأعمدة مكررة بتقول نفس المعلومة بشكلين مختلفين (زي تاريخ الميلاد والسن).\n"
        "- ده خلانا ناخد أهم قرار هندسي قبل ما نبدأ الموديلات... (ننقل على Slide 5)."
    )


# ==============================================================================
# SLIDE 5 — THE CRUCIAL SPLIT: PRODUCT CONTEXT VS ML SIGNAL
# ==============================================================================
def build_slide_05(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_BG)

    add_eyebrow(slide, 0.65, 0.44, "04  ·  WHERE THE REAL PROJECT BEGAN", color=C_GREEN)
    add_textbox(
        slide, 0.65, 0.88, 12.0, 0.62,
        "Not Every Useful Column Belongs Inside Machine Learning",
        size=27, color=C_INK, bold=True
    )
    add_textbox(
        slide, 0.65, 1.50, 12.0, 0.42,
        "One of our most important design choices was separating player identity for the platform from pure on-pitch signal for AI.",
        size=13.2, color=C_MUTED
    )

    # Top unified source pill bar
    add_rect(slide, 3.65, 2.08, 6.03, 0.56, fill=C_CARD, line=C_LINE, line_pt=1.0, rounded=True, radius=0.22)
    add_textbox(
        slide, 3.80, 2.12, 5.73, 0.48,
        "Cleaned & Audited Scouting Dataset   (24,757 Records Across Dual Pools)",
        size=11.5, color=C_INK, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE
    )

    # Subtle downward split connectors
    add_rect(slide, 3.45, 2.66, 0.02, 0.24, fill=C_LINE, line=None, rounded=False)
    add_rect(slide, 9.88, 2.66, 0.02, 0.24, fill=C_GREEN, line=None, rounded=False)
    add_rect(slide, 3.45, 2.66, 6.45, 0.02, fill=C_LINE, line=None, rounded=False)

    # LEFT CARD: Keep for Product / UI (Scouts Need Identity)
    add_rect(slide, 0.65, 2.92, 5.72, 2.92, fill=C_CARD, line=C_VIOLET, line_pt=1.3, rounded=True, radius=0.05)
    add_pill(slide, 0.90, 3.14, 3.15, 0.32, "KEEP FOR THE PLATFORM (UI)", bg=C_VIOLET_BG, fg=C_VIOLET, size=9.2)
    add_textbox(slide, 0.90, 3.54, 5.2, 0.38, "Helps Scouts Recognize & Contact", size=15.5, color=C_INK, bold=True)

    ui_cols = [
        ("Player Name & Photo", "17,365 profile cards & visual portraits for instant recognition"),
        ("Club, League & Bio", "Team history, nationality, age, and market valuation context"),
        ("Why NOT in ML?", "Prevents models from memorizing famous names or club prestige"),
    ]
    uy = 4.02
    for ut, ud in ui_cols:
        add_rect(slide, 0.90, uy + 0.08, 0.10, 0.10, fill=C_VIOLET, line=None, rounded=True, radius=0.5)
        add_textbox(slide, 1.12, uy, 4.98, 0.24, ut, size=11.2, color=C_INK, bold=True)
        add_textbox(slide, 1.12, uy + 0.23, 4.98, 0.28, ud, size=9.8, color=C_MUTED)
        uy += 0.56

    # RIGHT CARD: Feed to ML Models (Pure On-Pitch Signal)
    add_rect(slide, 6.96, 2.92, 5.72, 2.92, fill=C_CARD, line=C_GREEN, line_pt=1.6, rounded=True, radius=0.05)
    add_pill(slide, 7.21, 3.14, 3.30, 0.32, "FEED TO ML MODELS (SIGNAL)", bg=C_GREEN_BG, fg=C_GREEN, size=9.2)
    add_textbox(slide, 7.21, 3.54, 5.2, 0.38, "Judges Pure On-Pitch Behavior", size=15.5, color=C_INK, bold=True)

    ml_cols = [
        ("7,033 Active Outfield Players", "Filtered clean reference corpus across 36 domestic leagues"),
        ("41 Clean Performance Features", "Per-90 passing, shooting, dribbling, duels & team-share ratios"),
        ("Zero Leakage & Smart Nulls", "Redundant & high-null columns dropped; unattempted ratios preserved"),
    ]
    my = 4.02
    for mt, md in ml_cols:
        add_rect(slide, 7.21, my + 0.08, 0.10, 0.10, fill=C_GREEN, line=None, rounded=True, radius=0.5)
        add_textbox(slide, 7.43, my, 4.98, 0.24, mt, size=11.2, color=C_INK, bold=True)
        add_textbox(slide, 7.43, my + 0.23, 4.98, 0.28, md, size=9.8, color=C_MUTED)
        my += 0.56

    # Bottom Milestone Banner ("From here, the real project began")
    add_rect(slide, 0.65, 6.02, 12.03, 0.74, fill=C_GREEN_BG, line=C_GREEN, line_pt=1.2, rounded=True, radius=0.14)
    add_pill(slide, 0.85, 6.23, 2.35, 0.32, "THE REAL STARTING LINE", bg=C_GREEN, fg=C_CARD, size=9.0)
    add_textbox(
        slide, 3.38, 6.10, 9.05, 0.56,
        "Once we separated who a player is from how they actually play on the pitch — the real AI project began.",
        size=12.5, color=C_INK, bold=True, valign=MSO_ANCHOR.MIDDLE
    )

    add_footer(slide, 5)
    set_notes(
        slide,
        "الفصل الحاسم وبداية المشروع الحقيقي (حوالي دقيقة):\n"
        "- هنا وصلنا لنقطة فارقة في التفكير الهندسي: مش كل عمود مفيد للموقع ينفع يدخل للموديل!\n"
        "- على الشمال: اسم اللاعب، صورته، ناديه، جنسيته وتفاصيله الشخصية — دي أعمدة مهمة جداً للمشروع وللكشاف على الشاشة، لكن لو دخلت الـ ML الموديل هيتحيز للأسماء الكبيرة والأندية المشهورة.\n"
        "- على اليمين: صفينا الداتا على 7,033 لاعب ميدان فعّال، بـ 41 ميزة أداء صافية جوه الملعب (تمريرات، تسديد، مراوغة، التحامات، ونسبة مشاركته مع فريقه) بعد ما شيلنا الأعمدة المكررة واللي فيها فقد عالي.\n"
        "- ومن اللحظة دي — لما فصلنا 'مين اللاعب' عن 'إزاي بيلعب' — بدأ المشروع الحقيقي."
    )


# ==============================================================================
# SLIDE 6 — WHY 2024 HISTORICAL DATA + THE 3 PRODUCTION ML/DL NOTEBOOKS
# ==============================================================================
def build_slide_06(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_BG)

    add_eyebrow(slide, 0.65, 0.44, "05  ·  THE ML & DL ENGINE", color=C_GREEN)
    add_textbox(
        slide, 0.65, 0.84, 12.03, 0.56,
        "Three ML/DL Notebooks — Trained on 2024 Data to Prove Real Impact",
        size=24, color=C_INK, bold=True
    )

    # Top Reveal Banner (Why 2024 historical data?)
    add_rect(slide, 0.65, 1.54, 12.03, 0.86, fill=C_VIOLET_BG, line=C_VIOLET, line_pt=1.2, rounded=True, radius=0.14)
    add_pill(slide, 0.86, 1.81, 2.25, 0.32, "WHY 2024 DATA?", bg=C_VIOLET, fg=C_CARD, size=9.0)
    add_textbox(
        slide, 3.28, 1.62, 9.20, 0.70,
        "Remember why we focused on 2024 historical data? Training on past seasons lets us test whether our ML & DL scouting decisions actually predicted real-world breakouts — proof we will reveal later in the story.",
        size=11.3, color=C_INK, bold=True, line_spacing=1.22, valign=MSO_ANCHOR.MIDDLE
    )

    # 3 Notebook Cards Side-by-Side
    notebooks = [
        (
            "NOTEBOOK 01",
            "Tactical Role Classifier",
            "What job does he really do?",
            "Replaces generic labels (DEF / MID / FWD) with 11 exact tactical roles — from Deep-Lying Playmaker to Poacher.",
            "Soft-voting ensemble:\nPLRMultiTaskRoleNet + CatBoost +\nXGBoost + LightGBM",
            C_GREEN, C_GREEN_BG
        ),
        (
            "NOTEBOOK 02",
            "Playing Style Matching",
            "Who plays like our target?",
            "Maps all 7,033 players onto a 43-D Hybrid Tactical Space to discover affordable style twins across 36 leagues.",
            "32-D Denoising Metric Autoencoder +\n11-D Hellinger Role Posteriors\n(Cosine similarity 0–100%)",
            C_VIOLET, C_VIOLET_BG
        ),
        (
            "NOTEBOOK 03",
            "U23 Breakout Detector",
            "Will this prospect become elite?",
            "Zero-shot trained strictly on Seniors (Age > 23, n=5,510) and evaluated unseen on U23 talents (n=1,457).",
            "PLRBreakoutNet + GBDTs + Platt\ncalibrated xRating + Usage-Blind\npath for short video clips",
            C_GREEN, C_GREEN_BG
        ),
    ]

    nx = 0.65
    for nb_idx, (badge, title, question, body, stack, acc, tint) in enumerate(notebooks):
        card_sh = add_rect(slide, nx, 2.62, 3.84, 4.10, fill=C_CARD, line=acc, line_pt=1.2, rounded=True, radius=0.06)
        _PENDING_JUMPS.append((card_sh, 6 + nb_idx))  # Click card -> jump to Slides 07, 08, 09
        pill_sh = add_pill(slide, nx + 0.22, 2.86, 1.55, 0.30, badge, bg=tint, fg=acc, size=8.8)
        _PENDING_JUMPS.append((pill_sh, 6 + nb_idx))
        add_textbox(slide, nx + 0.22, 3.28, 3.40, 0.42, title, size=15.5, color=C_INK, bold=True)
        add_textbox(slide, nx + 0.22, 3.70, 3.40, 0.32, question, size=11.0, color=acc, bold=True)
        add_textbox(slide, nx + 0.22, 4.08, 3.40, 1.25, body, size=10.8, color=C_MUTED, line_spacing=1.28)
        # Compact bottom tech-pill box
        add_rect(slide, nx + 0.20, 5.46, 3.44, 1.06, fill=C_PANEL2, line=C_LINE, line_pt=0.8, rounded=True, radius=0.12)
        add_textbox(slide, nx + 0.32, 5.52, 3.20, 0.94, stack, size=9.6, color=C_INK, line_spacing=1.25, valign=MSO_ANCHOR.MIDDLE)
        nx += 4.095

    add_footer(slide, 6)
    set_notes(
        slide,
        "كشف سر داتا 2024 وعرض الـ 3 Notebooks (حوالي دقيقة وربع):\n"
        "- فاكرين في Slide 4 لما قلنا ركزنا على داتا 2024؟ السبب إننا عايزين نختبر قرارات الـ ML و DL بتاعتنا على أرض الواقع ونشوف هل اللاعبين اللي رشحتهم الموديلات فعلاً أثبتوا نفسهم بعدها ولا لأ — وده هنوريهولكم عملي قدام!\n"
        "- قسمنا شغل الذكاء الاصطناعي لـ 3 Notebooks متخصصة، كل واحد بيجاوب على سؤال كشافة حقيقي:\n"
        "  1) Tactical Role Classifier: بدل ما أقول 'لاعب وسط'، بيصنفه لـ 11 دور تكتيكي دقيق بدمج Deep Learning (PLR) مع CatBoost وXGBoost وLightGBM.\n"
        "  2) Playing Style Matching: بيحط الـ 7,033 لاعب في فضاء 43 بُعد عشان يجيبلك شبيه أي نجم في دوري أرخص.\n"
        "  3) U23 Breakout Detector: الأذكى — اتدرب على اللاعبين الكبار فقط (فوق 23 سنة) واختبرناه Zero-Shot على الشباب تحت 23 عشان يتوقع مين هيبقى Elite بدون أي تحيز للسن."
    )


# ==============================================================================
# SLIDE 7 — NOTEBOOK 1 DEEP DIVE: TACTICAL ROLE CLASSIFIER
# ==============================================================================
def build_slide_07_nb1(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_BG)

    add_eyebrow(slide, 0.65, 0.42, "NOTEBOOK 01  ·  TACTICAL ROLE", color=C_GREEN)
    add_textbox(
        slide, 0.65, 0.82, 12.03, 0.56,
        "Notebook 1: Replacing 'Midfielder' With 11 Exact Tactical Roles",
        size=25, color=C_INK, bold=True
    )
    add_textbox(
        slide, 0.65, 1.40, 12.03, 0.38,
        "Combines neural tabular embeddings (PLRMultiTaskRoleNet) with 3 gradient-boosted tree families under legal position masking.",
        size=12.4, color=C_MUTED
    )

    # Left Card: Real Matplotlib Chart (Ensemble Weights + Holdout Scores)
    add_rect(slide, 0.65, 1.94, 7.25, 4.76, fill=C_CARD, line=C_LINE, line_pt=1.0, rounded=True, radius=0.04)
    slide.shapes.add_picture(str(ASSETS / "chart_nb1_roles.png"), Inches(0.80), Inches(2.14), width=Inches(6.95))
    add_textbox(
        slide, 0.85, 5.95, 6.85, 0.60,
        "Why blend 4 models? CatBoost (42.3%) & XGBoost (33.1%) nail sharp per-90 thresholds, while PLRNet (23.8%) learns a smooth 64-D bottleneck for secondary adaptability.",
        size=10.2, color=C_MUTED, line_spacing=1.22
    )

    # Right Card: Compact 11-Role Taxonomy Table
    add_rect(slide, 8.12, 1.94, 4.56, 4.76, fill=C_CARD, line=C_GREEN, line_pt=1.3, rounded=True, radius=0.05)
    add_pill(slide, 8.36, 2.16, 2.45, 0.30, "11 OUTFIELD ROLES", bg=C_GREEN_BG, fg=C_GREEN, size=8.8)

    groups = [
        ("FWD  (4 Roles)", "Wide Forward Dribbler · Deep-Lying Forward · Poacher Finisher · Target Man", C_GREEN),
        ("MID  (4 Roles)", "Advanced Playmaker 10 · Box-to-Box · Deep-Lying Regista · Ball-Winning Destroyer", C_VIOLET),
        ("DEF  (3 Roles)", "Attacking Fullback/Wingback · Ball-Playing Defender · Stopper Defender", RGBColor(0x0E, 0x8F, 0xB0)),
    ]
    gy = 2.62
    for g_title, g_roles, g_col in groups:
        add_rect(slide, 8.36, gy, 4.08, 1.02, fill=C_PANEL2, line=C_LINE, line_pt=0.8, rounded=True, radius=0.12)
        add_rect(slide, 8.38, gy + 0.16, 0.06, 0.70, fill=g_col, line=None, rounded=True, radius=0.4)
        add_textbox(slide, 8.56, gy + 0.08, 3.75, 0.28, g_title, size=11.0, color=g_col, bold=True)
        add_textbox(slide, 8.56, gy + 0.36, 3.75, 0.58, g_roles, size=9.6, color=C_INK, line_spacing=1.2)
        gy += 1.14

    add_textbox(
        slide, 8.36, 6.08, 4.08, 0.48,
        "Holdout (n = 1,055): Top-1 85.1% · Top-2 98.6% · Log-Loss 0.347",
        size=9.6, color=C_GREEN, bold=True, line_spacing=1.2
    )

    add_footer(slide, 7)
    set_notes(
        slide,
        "Notebook 1 — مصنف الأدوار التكتيكية (حوالي 50 ثانية):\n"
        "- بدل ما نقول 'خط وسط' وخلاص، الموديل الأول بيقسم لاعبي الميدان لـ 11 دور تكتيكي حقيقي (4 هجوم، 4 وسط، 3 دفاع).\n"
        "- زي ما شايفين في الرسم الشمال: دمجنا 4 موديلات بأوزان متعلمة على الـ OOF — CatBoost (42.3%) وXGBoost (33.1%) عشان الحدود الحادة، وPLRNet (23.8%) عشان يتعلم تمثيل مستمر بيدينا كمان الدور الثانوي.\n"
        "- النتيجة على 1,055 لاعب الموديل ما شافهمش: 85.1% Top-1 و 98.6% Top-2."
    )


# ==============================================================================
# SLIDE 8 — NOTEBOOK 2 DEEP DIVE: PLAYING STYLE MATCHING (NO Same-Pos@5 100%)
# ==============================================================================
def build_slide_08_nb2(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_BG)

    add_eyebrow(slide, 0.65, 0.42, "NOTEBOOK 02  ·  STYLE MATCHING", color=C_VIOLET)
    add_textbox(
        slide, 0.65, 0.82, 12.03, 0.56,
        "Notebook 2: Finding Affordable Tactical Twins in a 43-D Space",
        size=25, color=C_INK, bold=True
    )
    add_textbox(
        slide, 0.65, 1.40, 12.03, 0.38,
        "Fuses a 32-D Denoising Metric Autoencoder (64% weight) with 11-D Hellinger role posteriors (36% weight) on a unit hypersphere.",
        size=12.4, color=C_MUTED
    )

    # Left Card: Real 2-D UMAP Plot of 7,033 Players
    add_rect(slide, 0.65, 1.94, 6.75, 4.76, fill=C_CARD, line=C_LINE, line_pt=1.0, rounded=True, radius=0.04)
    slide.shapes.add_picture(str(ASSETS / "chart_nb2_umap.png"), Inches(0.82), Inches(2.08), width=Inches(6.40))

    # Right Column: How It Works + Verified Retrieval Table (WITHOUT Same-Pos@5 100%)
    add_rect(slide, 7.62, 1.94, 5.06, 2.28, fill=C_CARD, line=C_VIOLET, line_pt=1.3, rounded=True, radius=0.05)
    add_pill(slide, 7.86, 2.14, 2.55, 0.30, "HOW THE 43-D SPACE WORKS", bg=C_VIOLET_BG, fg=C_VIOLET, size=8.8)

    steps_nb2 = [
        ("32-D Metric Autoencoder", "Learns smooth style shape with SupCon + decorrelation."),
        ("11-D Hellinger Role Embed", "Square-root role probabilities prevent mixing playmakers with destroyers."),
        ("Filtered Cross-League Search", "Filter any star's twins by league (e.g., Egypt), max age, or budget."),
    ]
    sy = 2.56
    for st, sd in steps_nb2:
        add_rect(slide, 7.86, sy + 0.08, 0.09, 0.09, fill=C_VIOLET, line=None, rounded=True, radius=0.5)
        add_textbox(slide, 8.06, sy, 4.42, 0.22, st, size=10.6, color=C_INK, bold=True)
        add_textbox(slide, 8.06, sy + 0.21, 4.42, 0.28, sd, size=9.4, color=C_MUTED)
        sy += 0.52

    # Verified Benchmark Table (Clean 3-row table — NO Same-Pos@5 100%)
    add_rect(slide, 7.62, 4.40, 5.06, 2.30, fill=C_CARD, line=C_LINE, line_pt=1.0, rounded=True, radius=0.05)
    add_textbox(slide, 7.86, 4.54, 4.55, 0.30, "VERIFIED OUT-OF-SAMPLE RETRIEVAL (n = 7,033)", size=9.2, color=C_INK, bold=True)

    rows_nb2 = [
        ("Role Overlap@5", "97.3%", "Top-5 twins share primary or secondary role", C_VIOLET),
        ("Same-Role@5", "82.0%", "Exact primary tactical role match in Top-5", C_GREEN),
        ("Cosine Silhouette", "0.515", "Clean cluster separation across 11 roles", RGBColor(0x0E, 0x8F, 0xB0)),
    ]
    ry = 4.92
    for m_lbl, m_val, m_desc, col in rows_nb2:
        add_rect(slide, 7.86, ry, 4.58, 0.50, fill=C_PANEL2, line=C_LINE, line_pt=0.7, rounded=True, radius=0.14)
        add_textbox(slide, 8.00, ry + 0.04, 1.55, 0.42, m_lbl, size=10.2, color=C_INK, bold=True, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(slide, 9.52, ry + 0.04, 0.82, 0.42, m_val, size=12.5, color=col, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(slide, 10.38, ry + 0.04, 1.98, 0.42, m_desc, size=8.6, color=C_MUTED, line_spacing=1.1, valign=MSO_ANCHOR.MIDDLE)
        ry += 0.58

    add_footer(slide, 8)
    set_notes(
        slide,
        "Notebook 2 — مطابقة أسلوب اللعب واكتشاف الأشباه (حوالي 50 ثانية):\n"
        "- على الشمال دي خريطة UMAP حقيقية للـ 7,033 لاعب في فضاء الـ 43 بُعد (وإحنا محددين ميسي كمثال لنقطة بحث).\n"
        "- دمجنا 32 بُعد من Metric Autoencoder مع 11 بُعد Hellinger لاحتمالات الدور التكتيكي عشان الشبيه يكون شبه النجم في الأسلوب والدور فعلاً.\n"
        "- وبنقدر نفلتر الأشباه بأي دوري وسن وميزانية — والنتايج على بيانات غير مرئية: 97.3% Role Overlap@5، و82.0% تطابق دور أساسي، وSilhouette = 0.515."
    )


# ==============================================================================
# SLIDE 9 — NOTEBOOK 3 DEEP DIVE: ZERO-SHOT U23 BREAKOUT DETECTOR
# ==============================================================================
def build_slide_09_nb3(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_BG)

    add_eyebrow(slide, 0.65, 0.42, "NOTEBOOK 03  ·  U23 BREAKOUT & xRATING", color=C_GREEN)
    add_textbox(
        slide, 0.65, 0.82, 12.03, 0.56,
        "Notebook 3: Zero-Shot U23 Breakout Detection Without Age Leakage",
        size=25, color=C_INK, bold=True
    )
    add_textbox(
        slide, 0.65, 1.40, 12.03, 0.38,
        "Trained strictly on Seniors (Age > 23, n=5,510) and tested zero-shot on unseen U23 prospects (n=1,457) with Platt calibration.",
        size=12.4, color=C_MUTED
    )

    # Left Card: Real 2-panel Chart (U23 Holdout Metrics + Confidence Saturation)
    add_rect(slide, 0.65, 1.94, 7.25, 4.76, fill=C_CARD, line=C_LINE, line_pt=1.0, rounded=True, radius=0.04)
    slide.shapes.add_picture(str(ASSETS / "chart_nb3_u23.png"), Inches(0.80), Inches(2.14), width=Inches(6.95))
    add_textbox(
        slide, 0.85, 5.95, 6.85, 0.60,
        "Calibrated probability (ECE = 0.014, Brier = 0.0526) + exponential sample-minute damping stops short 30-minute flukes from triggering Strong Fit.",
        size=10.2, color=C_MUTED, line_spacing=1.22
    )

    # Right Card: Full-Season vs Usage-Blind Video Path Comparison Table
    add_rect(slide, 8.12, 1.94, 4.56, 4.76, fill=C_CARD, line=C_GREEN, line_pt=1.3, rounded=True, radius=0.05)
    add_pill(slide, 8.36, 2.16, 2.90, 0.30, "SEASON vs. VIDEO INFERENCE", bg=C_GREEN_BG, fg=C_GREEN, size=8.8)

    comp_rows = [
        ("Training Split", "Seniors Only (Age > 23 · n = 5,510)", "Zero age leakage into features"),
        ("Senior 80th Cutoffs", "DEF 7.038 · FWD 7.097 · MID 7.107", "Objective elite rating target"),
        ("Full-Season Path", "ROC-AUC 0.943 · RMSE 0.108 (R² 0.732)", "PLRBreakoutNet + Cat + LGB + XGB"),
        ("Usage-Blind Video", "ROC-AUC 0.921 (no season mins needed)", "Auto-routed for CV video clips"),
    ]
    cy = 2.62
    for c_k, c_v, c_s in comp_rows:
        add_rect(slide, 8.36, cy, 4.08, 0.90, fill=C_PANEL2, line=C_LINE, line_pt=0.8, rounded=True, radius=0.12)
        add_textbox(slide, 8.52, cy + 0.06, 3.76, 0.24, c_k, size=9.6, color=C_MUTED, bold=True)
        add_textbox(slide, 8.52, cy + 0.30, 3.76, 0.28, c_v, size=10.6, color=C_INK, bold=True)
        add_textbox(slide, 8.52, cy + 0.58, 3.76, 0.24, c_s, size=8.9, color=C_GREEN)
        cy += 0.98

    add_footer(slide, 9)
    set_notes(
        slide,
        "Notebook 3 — كاشف المواهب الصاعدة تحت 23 سنة (حوالي 50 ثانية):\n"
        "- ليه الموديل ده مختلف؟ لأننا دربناه على الكبار بس (فوق 23 سنة — 5,510 لاعب) من غير ما ندخل عمود السن أصلاً، وبعدين اختبرناه Zero-Shot على 1,457 لاعب تحت 23 سنة.\n"
        "- حقق ROC-AUC = 0.943 وخطأ تقييم RMSE = 0.108 فقط، ومعايرة احتمالات ممتازة (ECE = 0.014).\n"
        "- وكمان عملنا مسار Usage-Blind بيحقق 0.921 AUC عشان نقدر نقيّم اللاعب حتى من مجرد فيديو ماتش بدون إحصائيات موسم كامل، مع منحنى ثقة يمنع أي لقطة قصيرة إنها تخدع القرار."
    )


# ==============================================================================
# SLIDE 10 — VERIFIED OUT-OF-SAMPLE SUMMARY & WHY OUR MODELS EXCELLED
# ==============================================================================
def build_slide_10_summary(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_BG)

    add_eyebrow(slide, 0.65, 0.44, "06  ·  VERIFIED MODEL EVIDENCE", color=C_GREEN)
    add_textbox(
        slide, 0.65, 0.84, 12.03, 0.56,
        "Verified Out-of-Sample Results — And Why Our Models Excelled",
        size=24.5, color=C_INK, bold=True
    )
    add_textbox(
        slide, 0.65, 1.44, 12.0, 0.40,
        "Every number below is measured on strict unseen holdout splits — no inflated training scores, no data leakage.",
        size=12.8, color=C_MUTED
    )

    # TOP ROW: 3 Editorial Hero KPI Panels (bold top accent rule + generous whitespace, no heavy borders)
    metrics = [
        (
            "MODEL 1  ·  TACTICAL ROLE",
            "85.1%",
            "Top-1 Role Accuracy (11 Roles)",
            "Top-2 Acc: 98.6%  ·  Macro-F1: 0.827\nLog-Loss: 0.347  (n = 1,055 unseen test)",
            C_GREEN
        ),
        (
            "MODEL 2  ·  STYLE TWINS",
            "97.3%",
            "Role Overlap@5 Precision",
            "Same-Role@5: 82.0%  ·  Silhouette: 0.515\n43-D Hybrid Space  (n = 7,033 players)",
            C_VIOLET
        ),
        (
            "MODEL 3  ·  ZERO-SHOT U23",
            "0.943",
            "Unseen U23 ROC-AUC",
            "Usage-Blind Video AUC: 0.921  ·  ECE: 0.014\nxRating RMSE: 0.108  ·  R²: 0.732  (n = 1,457)",
            C_GREEN
        ),
    ]
    mx = 0.65
    for tag, big_num, big_lbl, sub_lines, acc in metrics:
        add_rect(slide, mx, 1.98, 3.84, 2.22, fill=C_CARD, line=C_LINE, line_pt=0.9, rounded=True, radius=0.05)
        add_rect(slide, mx + 0.22, 2.00, 3.40, 0.055, fill=acc, line=None, rounded=False)
        add_textbox(slide, mx + 0.22, 2.16, 3.40, 0.24, tag, size=8.6, color=acc, bold=True)
        add_textbox(slide, mx + 0.22, 2.42, 3.40, 0.72, big_num, size=38, color=C_INK, bold=True)
        add_textbox(slide, mx + 0.22, 3.16, 3.40, 0.30, big_lbl, size=11.6, color=acc, bold=True)
        add_textbox(slide, mx + 0.22, 3.48, 3.40, 0.58, sub_lines, size=9.4, color=C_MUTED, line_spacing=1.24)
        mx += 4.095

    # BOTTOM SECTION: Editorial 2x2 Hairline Grid for Why They Excelled (no 4 stacked boxes!)
    add_textbox(slide, 0.65, 4.38, 11.8, 0.30, "FOUR ENGINEERING DECISIONS BEHIND THIS ACCURACY", size=9.4, color=C_MUTED, bold=True)
    add_rect(slide, 0.65, 4.70, 12.03, 0.015, fill=C_LINE, line=None, rounded=False)
    add_rect(slide, 6.66, 4.84, 0.015, 1.88, fill=C_LINE, line=None, rounded=False)

    reasons = [
        (
            "01", "Smart MNAR Handling",
            "Unattempted ratios stayed NaN with within-position medians — never fake zeros that distort finishing or dribbling.",
            C_GREEN
        ),
        (
            "02", "Neural + GBDT Synergy",
            "Paired sharp tree thresholds (CatBoost / XGBoost) with periodic Fourier neural embeddings (PLRNet) in one ensemble.",
            C_VIOLET
        ),
        (
            "03", "Zero Age Leakage",
            "Training Model 3 strictly on seniors (Age > 23) forced it to learn real on-pitch impact instead of memorizing youth hype.",
            C_GREEN
        ),
        (
            "04", "Calibrated Confidence",
            "Platt scaling (ECE = 0.014) + sample-minute damping ensures a lucky 30-minute cameo never triggers a false Strong Fit.",
            C_VIOLET
        ),
    ]
    r_coords = [
        (0.65, 4.82), (6.92, 4.82),
        (0.65, 5.82), (6.92, 5.82),
    ]
    for (r_num, r_title, r_desc, acc), (rx, ry) in zip(reasons, r_coords):
        add_textbox(slide, rx, ry + 0.04, 0.44, 0.32, r_num, size=13, color=acc, bold=True)
        add_textbox(slide, rx + 0.44, ry + 0.04, 5.30, 0.28, r_title, size=11.8, color=C_INK, bold=True)
        add_textbox(slide, rx + 0.44, ry + 0.34, 5.30, 0.52, r_desc, size=9.9, color=C_MUTED, line_spacing=1.2)

    add_footer(slide, 10)
    set_notes(
        slide,
        "ملخص النتائج الموثقة وليه الموديلات طلعت قوية بالشكل ده (حوالي دقيقة):\n"
        "- دي الصورة الكاملة لنتايج الـ 3 موديلات على بيانات Holdout ما شافوهاش في التدريب:\n"
        "  • Model 1: 85.1% Top-1 و 98.6% Top-2 على 11 دور تكتيكي.\n"
        "  • Model 2: 97.3% Role Overlap@5 و 82.0% Same-Role@5 و Silhouette = 0.515.\n"
        "  • Model 3: 0.943 ROC-AUC على 1,457 لاعب U23 غير مرئي (و 0.921 على مسار الفيديو)، و RMSE = 0.108.\n"
        "- والسر في الـ 4 قرارات الهندسية: معالجة MNAR الصح، دمج Neural + GBDT، منع تسريب السن، ومعايرة الثقة."
    )


# ==============================================================================
# SLIDE 11 — THE 41-FEATURE PARADOX & ENTERING COMPUTER VISION
# ==============================================================================
def build_slide_11_cv_problem(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_BG)

    add_eyebrow(slide, 0.65, 0.42, "07  ·  ENTERING COMPUTER VISION", color=C_VIOLET)
    add_textbox(
        slide, 0.65, 0.82, 12.03, 0.56,
        "Wait — Who Has 41 Stats Ready for an Unknown Player?",
        size=25.5, color=C_INK, bold=True
    )
    add_textbox(
        slide, 0.65, 1.40, 12.03, 0.40,
        "If a scout already had 41 clean numbers on a player, they wouldn't need us. That realization pushed us into Computer Vision.",
        size=12.6, color=C_MUTED
    )

    # Left Column: Clean Editorial Numbered Steps separated by hairlines (zero repetitive card boxes)
    cv_cards = [
        (
            "01", "The Hardest Chapter",
            "Reading raw match video is a whole new problem: the system must recognize players, the tiny ball, referees, and pitch boundaries automatically.",
            C_ROSE
        ),
        (
            "02", "The Smart ~70% Shortcut (Roboflow Sports)",
            "Building a sports-vision dataset from scratch takes months. Open football-trained models for detection + pitch dimensions saved ~70% of baseline CV effort.",
            C_GREEN
        ),
        (
            "03", "Why That Mattered",
            "Instead of reinventing basic detection, we focused our engineering on the real match-video problem: tracking one player reliably across time.",
            C_VIOLET
        ),
    ]
    cy = 2.06
    for idx_c, (num, ctitle, cdesc, acc) in enumerate(cv_cards):
        add_textbox(slide, 0.65, cy, 0.60, 0.42, num, size=20, color=acc, bold=True)
        add_textbox(slide, 1.32, cy + 0.04, 4.95, 0.34, ctitle, size=13.6, color=C_INK, bold=True)
        add_textbox(slide, 1.32, cy + 0.42, 4.95, 0.90, cdesc, size=10.8, color=C_MUTED, line_spacing=1.26)
        if idx_c < 2:
            add_rect(slide, 0.65, cy + 1.44, 5.62, 0.014, fill=C_LINE, line=None, rounded=False)
        cy += 1.60

    # Right Column: Nano Banana Minimalist Detection Problem Visual
    add_rect(slide, 6.62, 1.98, 6.06, 4.70, fill=C_CARD, line=C_LINE, line_pt=1.0, rounded=True, radius=0.04)
    slide.shapes.add_picture(str(ASSETS / "cv_detect_problem.jpg"), Inches(6.78), Inches(2.08), width=Inches(5.74))

    # Clean visual legend strip at bottom of image card
    leg_items = [
        (C_GREEN, "Players"),
        (C_VIOLET, "Ball"),
        (C_MUTED, "Referee"),
        (C_GREEN, "Pitch Dimensions"),
    ]
    lx = 6.95
    for col, lbl in leg_items:
        add_rect(slide, lx, 6.32, 0.12, 0.12, fill=col, line=None, rounded=True, radius=0.5)
        add_textbox(slide, lx + 0.18, 6.24, 1.28, 0.28, lbl, size=9.4, color=C_INK, bold=True, valign=MSO_ANCHOR.MIDDLE)
        lx += 1.38

    add_footer(slide, 11)
    set_notes(
        slide,
        "مفارقة الـ 41 عمود وبداية الـ Computer Vision (حوالي دقيقة):\n"
        "- هنا سألنا نفسنا سؤال صريح: هل منطقي نطلب من كشاف يجمع 41 رقم للاعب مجهول عشان يختبره؟ ما هو لو معاه الـ 41 رقم دول هيبقى عارف كل تفاصيل اللاعب أصلاً!\n"
        "- من هنا نقلنا المشروع لحتة تانية خالص: Computer Vision — وده أعقد جزء في المشروع.\n"
        "- محتاجين نشوف اللاعب والكورة والحكم وأبعاد الملعب من الفيديو نفسه، ودي مشكلة وداتا تانية خالص. لحسن الحظ Roboflow Sports وفر نماذج جاهزة متدربة على الكورة وأبعاد الملعب وفرت علينا حوالي 70% من شغل البداية.\n"
        "- بس لسه المشكلة الأصعب ما اتحلتش... لأن ده فيديو مش صورة ثابتة! (ننقل على Slide 12)."
    )


# ==============================================================================
# SLIDE 12 — THE VIDEO CHALLENGE: TRACKING ONE PLAYER ACROSS TIME -> SPEED & 41 COLS
# ==============================================================================
def build_slide_12_cv_tracking(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_BG)

    add_eyebrow(slide, 0.65, 0.42, "08  ·  TRACKING & MOTION", color=C_GREEN)
    add_textbox(
        slide, 0.65, 0.82, 12.03, 0.56,
        "A Match Isn't One Photo — Locking One Player Across Every Second",
        size=25, color=C_INK, bold=True
    )
    add_textbox(
        slide, 0.65, 1.40, 12.03, 0.40,
        "Once we hold the same player ID and the ball across frames, movement across the pitch turns directly into speed and match stats.",
        size=12.6, color=C_MUTED
    )

    # Left Column: Nano Banana Minimalist Tracking & Speed Visual
    add_rect(slide, 0.65, 1.98, 6.06, 4.70, fill=C_CARD, line=C_LINE, line_pt=1.0, rounded=True, radius=0.04)
    slide.shapes.add_picture(str(ASSETS / "cv_track_speed_problem.jpg"), Inches(0.81), Inches(2.08), width=Inches(5.74))
    add_textbox(
        slide, 0.88, 6.22, 5.60, 0.36,
        "Same Player ID locked across frames  →  Position(t)  →  Speed, Distance & Events",
        size=9.6, color=C_GREEN, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE
    )

    # Right Column: Clean Editorial Numbered Steps separated by hairlines
    track_steps = [
        (
            "01", "The Video Identity Trap",
            "In a 30-fps broadcast, players cross paths and cameras pan nonstop. Plain detection forgets who each player was one second ago.",
            C_ROSE
        ),
        (
            "02", "Persistent IDs With ByteTrack + Visual Lock",
            "ByteTrack keeps the exact same ID on our target player and the ball frame after frame — backed by visual ReID checks so crowded scenes don't flip identities.",
            C_VIOLET
        ),
        (
            "03", "Pixels → Speed, Distance & 41 ML Features",
            "Projecting each tracked step onto calibrated pitch dimensions lets us measure real speed (km/h), distance, passes, and dribbles — feeding straight into Models 1–3.",
            C_GREEN
        ),
    ]
    ty = 2.06
    for idx_t, (num, ttitle, tdesc, acc) in enumerate(track_steps):
        add_textbox(slide, 6.96, ty, 0.60, 0.42, num, size=20, color=acc, bold=True)
        add_textbox(slide, 7.64, ty + 0.04, 5.04, 0.34, ttitle, size=13.4, color=C_INK, bold=True)
        add_textbox(slide, 7.64, ty + 0.42, 5.04, 0.90, tdesc, size=10.8, color=C_MUTED, line_spacing=1.26)
        if idx_t < 2:
            add_rect(slide, 6.96, ty + 1.44, 5.72, 0.014, fill=C_LINE, line=None, rounded=False)
        ty += 1.60

    add_footer(slide, 12)
    set_notes(
        slide,
        "تحدي الفيديو: ثبات الهوية والسرعة (حوالي دقيقة):\n"
        "- في الفيديو كل ثانية فيها عشرات الفريمات، اللعيبة بتقطع قدام بعض والكاميرا بتتحرك — إزاي نحافظ على نفس اللاعب بنفس الـ ID طول الوقت؟\n"
        "- حلينا ده باستخدام ByteTrack مع تثبيت بصري للهوية عشان يفضل ماسك نفس اللاعب والكورة فريم ورا فريم.\n"
        "- وبمجرد ما عرفنا مكان اللاعب على أبعاد الملعب في كل ثانية، نقدر نحسب سرعته الحقيقية بالكيلومتر/ساعة، والمسافة اللي جراها، والتمريرات والمراوغات — ونغذي بيهم نفس الـ 41 عمود بتوع موديلات الـ ML أوتوماتيك!"
    )


# ==============================================================================
# SLIDE 13 — FROM BLACK TERMINAL (CLI) TO ONE UNIFIED WEB PLATFORM
# ==============================================================================
def build_slide_13_platform(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_BG)

    add_eyebrow(slide, 0.65, 0.42, "09  ·  FROM SCRIPTS TO PRODUCT", color=C_GREEN)
    add_textbox(
        slide, 0.65, 0.82, 12.03, 0.56,
        "No Scout Works Inside a Black Terminal — One Unified Platform",
        size=25, color=C_INK, bold=True
    )
    add_textbox(
        slide, 0.65, 1.40, 12.03, 0.40,
        "Powerful ML models and CV pipelines stay academic if they live in cmd and notebooks. We unified everything into one local web workstation.",
        size=12.4, color=C_MUTED
    )

    # LEFT CARD: Why CLI / cmd Is Not a Product
    add_rect(slide, 0.65, 2.00, 4.35, 3.82, fill=C_CARD, line=C_LINE, line_pt=1.0, rounded=True, radius=0.05)
    add_pill(slide, 0.90, 2.22, 2.40, 0.30, "THE CLI REALITY", bg=C_ROSE_BG, fg=C_ROSE, size=8.8)

    # Mini stylized terminal box inside the light card
    add_rect(slide, 0.90, 2.66, 3.85, 1.50, fill=C_INK, line=None, rounded=True, radius=0.08)
    # 3 tiny window dots
    add_rect(slide, 1.06, 2.80, 0.10, 0.10, fill=C_ROSE, line=None, rounded=True, radius=0.5)
    add_rect(slide, 1.22, 2.80, 0.10, 0.10, fill=RGBColor(0xF5, 0x9E, 0x0B), line=None, rounded=True, radius=0.5)
    add_rect(slide, 1.38, 2.80, 0.10, 0.10, fill=C_GREEN, line=None, rounded=True, radius=0.5)
    add_textbox(
        slide, 1.06, 3.00, 3.55, 1.05,
        "C:\\> python run_role_model.py\nC:\\> python find_twins.py --id 154\nC:\\> python track_video.py match.mp4\n> Waiting for raw JSON output...",
        size=9.2, color=RGBColor(0xE2, 0xE8, 0xF0), line_spacing=1.28
    )

    add_textbox(slide, 0.90, 4.32, 3.85, 0.34, "Unusable for Real Football Staff", size=12.8, color=C_INK, bold=True)
    add_textbox(
        slide, 0.90, 4.68, 3.85, 0.96,
        "Coaches and scouts need visual clarity — not Python commands, disconnected notebooks, or raw terminal logs.",
        size=10.5, color=C_MUTED, line_spacing=1.26
    )

    # Center Arrow
    add_pill(slide, 5.16, 3.68, 0.64, 0.44, "→", bg=C_GREEN, fg=C_CARD, size=17)

    # RIGHT CARD: One Unified Local Web Workstation (Next.js 15 + FastAPI)
    add_rect(slide, 5.96, 2.00, 6.72, 3.82, fill=C_CARD, line=C_GREEN, line_pt=1.5, rounded=True, radius=0.05)
    add_pill(slide, 6.22, 2.22, 3.65, 0.30, "ONE LOCAL WORKSTATION  ·  FASTAPI + NEXT.JS", bg=C_GREEN_BG, fg=C_GREEN, size=8.8)

    mods = [
        ("Unified FastAPI Backend", "31 live REST endpoints connecting ML Models 1–3, CV worker, and RAG locally on one machine.", C_GREEN),
        ("Interactive Scouting Web App", "Clean Light/Dark & EN/AR UI for exploring 24,757 players, dual radars, and style twins.", C_VIOLET),
        ("Click-to-Track Video Studio", "Upload any clip, pick the player visually on screen, and get speed + 41-col ML reports.", C_GREEN),
        ("Local-First & Zero Lock-In", "Runs locally on laptop CPU (ML) + GPU (CV) today — ready to scale to club servers next.", C_VIOLET),
    ]
    my = 2.66
    for m_title, m_desc, col in mods:
        add_rect(slide, 6.22, my, 6.20, 0.68, fill=C_PANEL2, line=C_LINE, line_pt=0.7, rounded=True, radius=0.14)
        add_rect(slide, 6.24, my + 0.14, 0.06, 0.40, fill=col, line=None, rounded=True, radius=0.4)
        add_textbox(slide, 6.44, my + 0.06, 5.84, 0.24, m_title, size=11.0, color=C_INK, bold=True)
        add_textbox(slide, 6.44, my + 0.31, 5.84, 0.30, m_desc, size=9.4, color=C_MUTED)
        my += 0.76

    # Bottom Teaser Bar (Bridges directly into Platform Features + 2024 Proof!)
    add_rect(slide, 0.65, 6.02, 12.03, 0.72, fill=C_VIOLET_BG, line=C_VIOLET, line_pt=1.1, rounded=True, radius=0.14)
    add_pill(slide, 0.85, 6.22, 1.55, 0.32, "COMING NEXT", bg=C_VIOLET, fg=C_CARD, size=9.0)
    add_textbox(
        slide, 2.56, 6.09, 9.90, 0.56,
        "Inside the platform: our AI Scouting Agent, custom data tools, and finally — the real-world proof behind our 2024 historical data.",
        size=11.6, color=C_INK, bold=True, valign=MSO_ANCHOR.MIDDLE
    )

    add_footer(slide, 13)
    set_notes(
        slide,
        "التحول من CLI لمنصة ويب موحدة (حوالي 50 ثانية):\n"
        "- بعد ما بنينا الـ 3 موديلات والـ Computer Vision، سألنا نفسنا: هل منطقي نخلي الكشاف أو المدرب يفتح شاشة cmd سودة ويكتب أوامر بايثون عشان يقيّم لاعب؟ طبعاً لأ، ده مش منتج احترافي.\n"
        "- فجمعنا كل الشغل في مكان واحد: Website تفاعلي بالكامل مبني على Next.js و FastAPI شغال Local حالياً على جهاز واحد (الـ ML على الـ CPU والـ CV على الـ GPU).\n"
        "- وده مش بس واجهة عرض — فيه إمكانيات تانية كتير جوه الموقع لسه هنعرضها دلوقتي، ومعاها اللحظة اللي استنيناها: إثبات قرارات داتا 2024 على أرض الواقع!"
    )


# ==============================================================================
# SLIDE 14 — LIVE DEMO TIME: SEAMLESS 1-CLICK WEBSITE LAUNCH + COMIC MEME
# ==============================================================================
def build_slide_14_live_demo(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_BG)

    add_eyebrow(slide, 0.65, 0.42, "10  ·  LIVE DEMO TIME", color=C_GREEN)
    add_textbox(
        slide, 0.65, 0.82, 7.65, 0.58,
        "Enough Slides — Let's Open the Website!",
        size=27, color=C_INK, bold=True
    )
    add_textbox(
        slide, 0.65, 1.44, 7.60, 0.62,
        "Unlike the meme on the right, we know exactly how our models work — let's jump straight into the live platform and reveal our 2024 proof.",
        size=12.4, color=C_MUTED, line_spacing=1.25
    )

    # LEFT: Clean Executive Live Walkthrough Card (NO terminals or commands exposed!)
    add_rect(slide, 0.65, 2.24, 7.60, 2.94, fill=C_CARD, line=C_LINE, line_pt=1.0, rounded=True, radius=0.05)
    add_pill(slide, 0.90, 2.44, 2.75, 0.30, "WHAT WE'LL EXPLORE LIVE", bg=C_VIOLET_BG, fg=C_VIOLET, size=8.8)

    walk_items = [
        ("01", "The 2024 Historical Proof", "Real prospects our 2024 models flagged early — and what actually happened next.", C_GREEN, C_GREEN_BG),
        ("02", "Interactive Scouting & AI Agent", "Style twins across leagues, custom data comparison, and live conversational scouting.", C_VIOLET, C_VIOLET_BG),
        ("03", "Video-to-Stats CV Studio", "Click any player on match video and watch tracking turn into a full scouting report.", C_GREEN, C_GREEN_BG),
    ]
    wy = 2.88
    for num, w_title, w_desc, acc, tint in walk_items:
        add_rect(slide, 0.90, wy, 7.10, 0.66, fill=C_PANEL2, line=C_LINE, line_pt=0.7, rounded=True, radius=0.14)
        add_pill(slide, 1.04, wy + 0.18, 0.44, 0.30, num, bg=tint, fg=acc, size=9.0)
        add_textbox(slide, 1.60, wy + 0.06, 6.24, 0.25, w_title, size=11.4, color=C_INK, bold=True)
        add_textbox(slide, 1.60, wy + 0.31, 6.24, 0.28, w_desc, size=9.6, color=C_MUTED)
        wy += 0.74

    # BIG CLICKABLE 1-CLICK SILENT LAUNCHER BUTTON (auto-boots backend + frontend invisibly & opens website!)
    cta = add_rect(slide, 0.65, 5.44, 7.60, 0.98, fill=C_GREEN, line=None, rounded=True, radius=0.18)
    cta.name = "LIVE_DEMO_CTA"
    cta.click_action.hyperlink.address = r"..\launcher\launch_live_demo.vbs"
    tf_cta = cta.text_frame
    tf_cta.word_wrap = True
    tf_cta.vertical_anchor = MSO_ANCHOR.MIDDLE
    p_cta = tf_cta.paragraphs[0]
    p_cta.alignment = PP_ALIGN.CENTER
    r_cta = p_cta.add_run()
    r_cta.text = "Open New Galácticos Website   →"
    r_cta.font.name = FONT
    r_cta.font.size = Pt(17.5)
    r_cta.font.bold = True
    r_cta.font.color.rgb = C_CARD

    # RIGHT: Comic Meme Framed Cleanly (aspect 495x619 = 0.80 -> h=5.55, w=4.44)
    add_rect(slide, 8.52, 0.56, 4.16, 6.12, fill=C_CARD, line=C_LINE, line_pt=1.2, rounded=True, radius=0.05)
    slide.shapes.add_picture(str(ASSETS / "demo_comic.jpg"), Inches(8.66), Inches(0.72), width=Inches(3.88))
    add_textbox(
        slide, 8.66, 5.72, 3.88, 0.82,
        "\"We don't know how!\"\n— Good thing our scouting models are transparent & verified. Let's demo live!",
        size=9.5, color=C_MUTED, italic=True, align=PP_ALIGN.CENTER, line_spacing=1.2, valign=MSO_ANCHOR.MIDDLE
    )

    add_footer(slide, 14)
    set_notes(
        slide,
        "الانتقال للعرض العملي المباشر على الموقع (Live Demo):\n"
        "- نضحك مع اللجنة على الكوميك ('الشركات مش عارفة موديلاتها بتشتغل إزاي — بس إحنا عارفين كل معادلة وكل رقم في مشروعنا!').\n"
        "- نضغط على الزرار الأخضر (Open New Galácticos Website) — هيشغّل السيرفرات في الخلفية بصمت كامل من غير أي شاشة تيرمينال ويفتح الموقع أوتوماتيك!\n"
        "- نوري اللجنة لايف:\n"
        "  1) إثبات قرارات داتا 2024 عمليًا على الموقع.\n"
        "  2) الـ AI Scouting Agent، Style Twins، و Your Data.\n"
        "  3) الـ CV Video Studio."
    )


def main() -> None:
    _PENDING_JUMPS.clear()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    build_slide_01(prs)
    build_slide_02(prs)
    build_slide_03(prs)
    build_slide_04(prs)
    build_slide_05(prs)
    build_slide_06(prs)
    build_slide_07_nb1(prs)
    build_slide_08_nb2(prs)
    build_slide_09_nb3(prs)
    build_slide_10_summary(prs)
    build_slide_11_cv_problem(prs)
    build_slide_12_cv_tracking(prs)
    build_slide_13_platform(prs)
    build_slide_14_live_demo(prs)

    # Wire all native interactive slide-jump hyperlinks cleanly
    for sh, target_idx in _PENDING_JUMPS:
        if 0 <= target_idx < len(prs.slides):
            sh.click_action.target_slide = prs.slides[target_idx]

    prs.save(str(STATIC_PPTX))
    prs.save(str(OUT_PPTX))
    print(f"SUCCESS: Wrote static deck {STATIC_PPTX} & {OUT_PPTX} ({len(prs.slides)} slides, {len(_PENDING_JUMPS)} interactive slide-jump links)")


if __name__ == "__main__":
    main()
