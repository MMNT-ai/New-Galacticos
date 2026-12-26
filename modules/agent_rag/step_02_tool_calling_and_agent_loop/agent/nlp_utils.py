"""Bilingual (Arabic/English) NLP helpers: tag sanitization, player aliases & filter extraction."""

from __future__ import annotations

import re
from typing import Optional


def _strip_think_tags(text: str) -> str:
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text or "", flags=re.IGNORECASE)
    # Strip leaked raw tool-call control tokens emitted by some open models (e.g., Inkling / Qwen / DeepSeek)
    cleaned = re.sub(r"<\|message_model\|>[\s\S]*?(?:<\|end_message\|>|$)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<\|content_invoke_tool_json\|>[\s\S]*?(?:<\|end_message\|>|$)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<tool_call>[\s\S]*?(?:</tool_call>|$)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<\|[a-z0-9_]+\|>", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _normalize_arabic_player_alias(raw: str) -> str:
    """Translate common Arabic player names into Latin spelling for repository lookup."""
    mapping = {
        "ميسي": "Messi",
        "ليونيل ميسي": "Lionel Messi",
        "محمد صلاح": "Mohamed Salah",
        "صلاح": "Mohamed Salah",
        "مبابي": "Kylian Mbappe",
        "كيليان مبابي": "Kylian Mbappe",
        "هالاند": "Erling Haaland",
        "يامال": "Lamine Yamal",
        "لامين يامال": "Lamine Yamal",
        "بيلينجهام": "Jude Bellingham",
        "فينيسيوس": "Vinicius",
        "فيني": "Vinicius",
        "ساكا": "Bukayo Saka",
        "مودريتش": "Modric",
        "كروس": "Kroos",
        "دي بروين": "De Bruyne",
        "رودري": "Rodri",
        "بيدري": "Pedri",
        "جافي": "Gavi",
        "فودين": "Phil Foden",
        "بالمر": "Cole Palmer",
        "مرموش": "Omar Marmoush",
        "عمر مرموش": "Omar Marmoush",
        "زيزو": "Zizo",
        "امام عاشور": "Emam Ashour",
        "إمام عاشور": "Emam Ashour",
        "وسام ابو علي": "Wessam Abou Ali",
        "مصطفى محمد": "Mostafa Mohamed",
        "حكيمي": "Hakimi",
        "رونالدو": "Cristiano Ronaldo",
        "نيمار": "Neymar",
        "هاري كين": "Harry Kane",
        "كين": "Harry Kane",
        "ليفاندوفسكي": "Lewandowski",
        "رافينيا": "Raphinha",
        "برونو": "Bruno Fernandes",
        "فيرتز": "Florian Wirtz",
        "موسيالا": "Jamal Musiala",
    }
    s = raw.strip()
    for ar, en in sorted(mapping.items(), key=lambda kv: -len(kv[0])):
        if ar in s:
            return en
    return s


def _extract_geo_from_text(text: str) -> tuple[Optional[str], Optional[str]]:
    """Detect league or country filter from Arabic/English user prompt."""
    t = text.lower()
    geo_map = [
        (["الدوري المصري", "المصري", "مصر", "egypt", "egyptian", "egy"], "Egypt", "Egypt"),
        (["الدوري السعودي", "السعودي", "السعودية", "روشن", "saudi", "ksa"], "Saudi", "Saudi"),
        (["الدوري المغربي", "المغربي", "المغرب", "البطولة", "morocco", "botola"], "Morocco", "Morocco"),
        (["الدوري القطري", "القطري", "قطر", "qatar"], "Qatar", "Qatar"),
        (["الدوري الانجليزي", "الانجليزي", "البريميرليج", "premier league eng", "england"], "Premier League", "England"),
        (["الدوري الاسباني", "الاسباني", "لاليغا", "la liga", "spain"], "La Liga", "Spain"),
        (["الدوري الايطالي", "الايطالي", "سيري", "serie a", "italy"], "Serie A", "Italy"),
        (["الدوري الالماني", "الالماني", "بوندسليجا", "bundesliga", "germany"], "Bundesliga", "Germany"),
        (["الدوري الفرنسي", "الفرنسي", "ligue 1", "france"], "Ligue 1", "France"),
        (["البرازيل", "البرازيلي", "brazil"], "Brazil", "Brazil"),
        (["الارجنتين", "argentina"], "Argentina", "Argentina"),
        (["البرتغال", "البرتغالي", "portugal"], "Portugal", "Portugal"),
        (["هولندا", "الهولندي", "eredivisie", "netherlands", "dutch"], "Eredivisie", "Netherlands"),
        (["تركيا", "التركي", "turkey"], "Turkey", "Turkey"),
        (["بلجيكا", "belgium"], "Belgium", "Belgium"),
        (["امريكا", "mls", "usa"], "MLS", "USA"),
    ]
    for keywords, lg, ct in geo_map:
        if any(k in t or k in text for k in keywords):
            return lg, ct
    return None, None


def _extract_age_budget_pos(text: str) -> tuple[Optional[int], Optional[float], Optional[str]]:
    max_age: Optional[int] = None
    max_val_m: Optional[float] = None
    pos: Optional[str] = None

    m_age = re.search(r"(?:تحت|أقل من|اقل من|under|below|u-?|<=?)\s*(\d{2})\b", text, re.IGNORECASE)
    if m_age:
        v = int(m_age.group(1))
        if 16 <= v <= 38:
            max_age = v
    elif any(k in text.lower() for k in ("u23", "تحت 23", "شاب", "ناشئ", "شباب")):
        max_age = 23
    elif "u21" in text.lower():
        max_age = 21

    m_val = re.search(r"(?:€|بـ?|تحت|under|budget|ميزانية|اقل من|أقل من)\s*(\d+(?:\.\d+)?)\s*(?:m|مليون|million)", text, re.IGNORECASE)
    if m_val:
        max_val_m = float(m_val.group(1))

    t_low = text.lower()
    if any(k in t_low or k in text for k in ("مهاجم", "جناح", "striker", "winger", "forward", "fwd", "fw")):
        pos = "FW"
    elif any(k in t_low or k in text for k in ("وسط", "صانع العاب", "صانع ألعاب", "midfielder", "playmaker", "mid", "mf", "cdm", "cam")):
        pos = "MF"
    elif any(k in t_low or k in text for k in ("مدافع", "ظهير", "defender", "fullback", "center back", "cb", "def", "df")):
        pos = "DF"
    return max_age, max_val_m, pos
