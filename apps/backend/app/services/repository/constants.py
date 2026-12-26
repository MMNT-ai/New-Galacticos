"""League power rankings, position maps & numeric cleaning helpers for dual-pool scouting data."""

from __future__ import annotations

import math
import sys
from typing import Any, Optional

import pandas as pd

from ...core.config import settings

if str(settings.ml_dir) not in sys.path:
    sys.path.insert(0, str(settings.ml_dir))
from src.preprocessing import normalize_text  # noqa: E402


CSV_TO_ML_POSITION: dict[str, str] = {"DF": "DEF", "MF": "MID", "FW": "FWD"}

# Exact (league, country) power rankings calibrated on the 0-100 Opta/UEFA tier scale
LEAGUE_COUNTRY_POWER: dict[tuple[str, str], float] = {
    ("Premier League", "ENG"): 95.0,
    ("LaLiga", "ESP"): 91.5,
    ("Bundesliga", "GER"): 90.5,
    ("Serie A", "ITA"): 90.5,
    ("Ligue 1", "FRA"): 86.5,
    ("Série A", "BRA"): 84.5,
    ("Liga Portugal", "POR"): 82.0,
    ("Eredivisie", "NED"): 80.5,
    ("First Division A", "BEL"): 80.0,
    ("Liga Profesional", "ARG"): 79.0,
    ("Süper Lig", "TUR"): 77.0,
    ("MLS", "USA"): 76.0,
    ("1. Liga", "CZE"): 75.5,
    ("Super League 1", "GRE"): 75.0,
    ("Ekstraklasa", "POL"): 74.5,
    ("Superligaen", "DEN"): 74.0,
    ("Eliteserien", "NOR"): 73.5,
    ("2. Bundesliga", "GER"): 73.0,
    ("LaLiga2", "ESP"): 72.5,
    ("Bundesliga", "AUT"): 72.0,
    ("J. League", "JPN"): 72.0,
    ("Premier League", "RUS"): 71.5,
    ("Serie B", "ITA"): 71.0,
    ("HNL", "CRO"): 71.0,
    ("Premiership", "SCO"): 70.5,
    ("Ligue 2", "FRA"): 70.5,
    ("Allsvenskan", "SWE"): 70.0,
    ("Serie A", "ECU"): 70.0,
    ("Saudi Pro League", "KSA"): 69.5,
    ("K League 1", "KOR"): 68.5,
    ("League One", "ENG"): 68.5,
    ("Eerste Divisie", "NED"): 68.0,
    ("Primera Division", "CHI"): 68.0,
    ("1. Lig", "TUR"): 68.0,
    ("Liga I", "ROU"): 67.5,
    ("Super Liga", "SRB"): 67.5,
    ("Pro League", "UAE"): 67.5,
    ("First Division B", "BEL"): 67.0,
    ("1. Division", "DEN"): 67.0,
    ("Premier League", "EGY"): 66.5,
    ("3. Liga", "GER"): 66.0,
    ("A-League", "AUS"): 66.0,
    ("Ligat ha'Al", "ISR"): 66.0,
    ("League Two", "ENG"): 65.5,
    ("Qatar Stars League", "QAT"): 65.0,
    ("Premier Soccer League", "RSA"): 65.0,
    ("Veikkausliiga", "FIN"): 64.5,
    ("Super League", "CHN"): 64.0,
    ("Primera Division", "BOL"): 63.5,
    ("Primera Division", "VEN"): 63.5,
    ("Premier Division", "IRL"): 63.0,
    ("Besta deildin", "ISL"): 62.5,
    ("K League 2", "KOR"): 62.0,
    ("J. League 3", "JPN"): 61.0,
}


def _clean_float(val: Any, digits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        if not math.isfinite(f):
            return None
        return round(f, digits)
    except (TypeError, ValueError):
        return None


def _clean_int(val: Any) -> Optional[int]:
    f = _clean_float(val, 2)
    return int(round(f)) if f is not None else None


def _safe_pct(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or den is None or den <= 0.0:
        return None
    val = (num / den) * 100.0
    if not math.isfinite(val):
        return None
    return round(min(100.0, max(0.0, val)), 4)


def _league_display(league: Any, country: Any) -> str:
    lg = str(league or "").strip()
    ct = str(country or "").strip() if pd.notna(country) else ""
    return f"{lg} ({ct})" if ct else lg


def _league_power(league: Any, country: Any) -> float:
    lg = str(league or "").strip()
    ct = str(country or "").strip() if pd.notna(country) else ""
    if (lg, ct) in LEAGUE_COUNTRY_POWER:
        return LEAGUE_COUNTRY_POWER[(lg, ct)]
    for (k_lg, _), score in LEAGUE_COUNTRY_POWER.items():
        if k_lg == lg:
            return score
    return 68.0
