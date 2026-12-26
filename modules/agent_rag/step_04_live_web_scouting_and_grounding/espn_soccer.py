"""Live zero-CAPTCHA grounded football statistics fetcher via ESPN's public Soccer API."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
import urllib.parse
import urllib.request
from typing import Any, Optional

logger = logging.getLogger(__name__)

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json",
}


def _norm(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s or "")
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower().strip()


def _http_json(url: str, timeout: int = 8) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _parse_height_cm(raw: Any) -> Optional[float]:
    if not raw:
        return None
    s = str(raw).strip()
    m = re.match(r"(\d+)\s*'\s*(\d+(?:\.\d+)?)", s)
    if m:
        feet, inches = float(m.group(1)), float(m.group(2))
        cm = round((feet * 12.0 + inches) * 2.54, 1)
        return cm if 140.0 <= cm <= 225.0 else None
    m_cm = re.search(r"(\d{3}(?:\.\d+)?)\s*cm", s, flags=re.I)
    if m_cm:
        cm = float(m_cm.group(1))
        return cm if 140.0 <= cm <= 225.0 else None
    return None


def _parse_weight_kg(raw: Any) -> Optional[float]:
    if not raw:
        return None
    s = str(raw).strip()
    m_lb = re.search(r"(\d+(?:\.\d+)?)\s*lb", s, flags=re.I)
    if m_lb:
        kg = round(float(m_lb.group(1)) * 0.453592, 1)
        return kg if 45.0 <= kg <= 130.0 else None
    m_kg = re.search(r"(\d+(?:\.\d+)?)\s*kg", s, flags=re.I)
    if m_kg:
        kg = float(m_kg.group(1))
        return kg if 45.0 <= kg <= 130.0 else None
    return None


def _map_espn_position(pos_name: str) -> Optional[str]:
    low = (pos_name or "").lower()
    if any(k in low for k in ("forward", "striker", "wing", "attacker")):
        return "FWD"
    if any(k in low for k in ("midfield", "playmaker")):
        return "MID"
    if any(k in low for k in ("defend", "back", "sweeper")):
        return "DEF"
    return None


def _league_slug_to_country(slug: str) -> Optional[str]:
    prefix = (slug or "").split(".")[0].lower()
    return {
        "eng": "GB",
        "esp": "ES",
        "ger": "DE",
        "ita": "IT",
        "fra": "FR",
        "ned": "NL",
        "por": "PT",
        "bra": "BR",
        "arg": "AR",
        "usa": "US",
        "mex": "MX",
        "tur": "TR",
        "sco": "GB",
        "bel": "BE",
        "ksa": "SA",
        "egy": "EG",
    }.get(prefix)


def _fetch_core_season_stats(league_slug: str, year: int, athlete_id: str) -> dict[str, float]:
    url = (
        f"https://sports.core.api.espn.com/v2/sports/soccer/leagues/{urllib.parse.quote(league_slug)}"
        f"/seasons/{year}/types/1/athletes/{athlete_id}/statistics/0"
    )
    data = _http_json(url, timeout=8)
    out: dict[str, float] = {}
    for cat in (data.get("splits") or {}).get("categories") or []:
        for st in cat.get("stats") or []:
            name = st.get("name")
            val = st.get("value")
            if name and isinstance(val, (int, float)):
                out[str(name)] = float(val)
    return out


def fetch_espn_player_stats(player_name: str, club_hint: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Search ESPN Soccer API for a player and return verified live season stats + citation."""
    q_clean = player_name.strip()
    if not q_clean:
        return None
    try:
        # Try clean ASCII-normalized query as well as original if accents exist
        sr = _http_json(
            "https://site.web.api.espn.com/apis/common/v3/search?"
            + urllib.parse.urlencode({"query": q_clean, "limit": 10, "type": "player"}),
            timeout=8,
        )
        items = [it for it in (sr.get("items") or []) if str(it.get("sport") or "").lower() == "soccer"]
        if not items and _norm(q_clean) != q_clean.lower():
            sr = _http_json(
                "https://site.web.api.espn.com/apis/common/v3/search?"
                + urllib.parse.urlencode({"query": _norm(q_clean), "limit": 10, "type": "player"}),
                timeout=8,
            )
            items = [it for it in (sr.get("items") or []) if str(it.get("sport") or "").lower() == "soccer"]
        if not items:
            return None

        target_norm = _norm(q_clean)
        club_norm = _norm(club_hint or "")

        def _score_item(it: dict[str, Any]) -> float:
            dn = _norm(str(it.get("displayName") or ""))
            score = 0.0
            if dn == target_norm:
                score += 100.0
            elif target_norm in dn or dn in target_norm:
                score += 65.0
            else:
                q_toks = set(target_norm.split())
                d_toks = set(dn.split())
                score += 30.0 * (len(q_toks & d_toks) / max(1, len(q_toks)))
            if club_norm:
                rels = json.dumps(it.get("teamRelationships") or []).lower()
                if club_norm in _norm(rels):
                    score += 40.0
            return score

        items.sort(key=_score_item, reverse=True)
        chosen = items[0]
        athlete_id = str(chosen.get("id") or "")
        if not athlete_id:
            return None

        # Fetch athlete bio & career stats index
        bio_resp = _http_json(f"https://site.web.api.espn.com/apis/common/v3/sports/soccer/athletes/{athlete_id}", timeout=8)
        ath = bio_resp.get("athlete") or {}
        stats_resp = _http_json(f"https://site.web.api.espn.com/apis/common/v3/sports/soccer/athletes/{athlete_id}/stats", timeout=8)

        # Collect candidate club league seasons (prefer domestic/continental leagues over friendlies)
        candidates: list[tuple[int, int, str, str]] = []
        seen_sy: set[tuple[str, int]] = set()
        for cat in stats_resp.get("categories") or []:
            for entry in cat.get("statistics") or []:
                lslug = str(entry.get("leagueSlug") or "")
                s_obj = entry.get("season") or {}
                yr = s_obj.get("year")
                dname = str(s_obj.get("displayName") or lslug)
                if not lslug or not isinstance(yr, int) or (lslug, yr) in seen_sy:
                    continue
                seen_sy.add((lslug, yr))
                low_slug = lslug.lower()
                is_friendly = "friendly" in low_slug or "allstar" in low_slug
                is_intl = low_slug.startswith("fifa.") or low_slug.startswith("conmebol.") or low_slug.startswith("uefa.euro")
                priority = 0 if is_friendly else (1 if is_intl else 2)
                candidates.append((priority, yr, lslug, dname))

        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        if not candidates:
            return None

        # Inspect top 3 candidate seasons from ESPN Core API and pick the richest recent club season
        best_pack: Optional[tuple[float, str, int, str, dict[str, float]]] = None
        for prio, yr, lslug, dname in candidates[:4]:
            try:
                core = _fetch_core_season_stats(lslug, yr, athlete_id)
            except Exception:
                continue
            mins = core.get("minutes") or 0.0
            if mins <= 0.0:
                continue
            # Prefer club league seasons with solid sample (>= 450 min); otherwise prefer largest minutes among recent club seasons
            rank_score = (prio * 10_000.0) + (yr * 20.0 if mins >= 450 else 0.0) + min(mins, 3400.0)
            if best_pack is None or rank_score > best_pack[0]:
                best_pack = (rank_score, lslug, yr, dname, core)
            if prio == 2 and mins >= 600.0 and core.get("totalPasses", 0.0) > 0:
                break

        if best_pack is None:
            return None

        _, best_slug, best_year, best_display, core = best_pack
        canonical = str(ath.get("displayName") or chosen.get("displayName") or q_clean)
        pos_name = str((ath.get("position") or {}).get("name") or "")
        pos_group = _map_espn_position(pos_name)
        team_name = str((ath.get("team") or {}).get("displayName") or "")
        age_raw = ath.get("age")
        age_int = int(age_raw) if isinstance(age_raw, (int, float)) and 14 <= int(age_raw) <= 48 else None
        height_cm = _parse_height_cm(ath.get("displayHeight"))
        weight_kg = _parse_weight_kg(ath.get("displayWeight"))
        headshot = (ath.get("headshot") or {}).get("href")
        country_code = _league_slug_to_country(best_slug)
        profile_url = f"https://www.espn.com/soccer/player/_/id/{athlete_id}"

        # Clean league name by stripping leading year prefix (e.g. "2025-26 English Premier League" -> "English Premier League")
        league_clean = re.sub(r"^\d{4}(?:-\d{2,4})?\s+", "", best_display).strip() or best_slug
        season_str = f"{best_year}-{str(best_year + 1)[-2:]}"

        def _opt(key: str) -> Optional[float]:
            v = core.get(key)
            return round(float(v), 3) if v is not None else None

        structured = {
            "data_found": True,
            "unavailable_reason": None,
            "canonical_name": canonical,
            "season": season_str,
            "team": team_name or None,
            "league": league_clean,
            "country_code": country_code,
            "age": age_int,
            "position": pos_name or pos_group,
            "position_group": pos_group,
            "height_cm": height_cm,
            "weight_kg": weight_kg,
            "appearances": int(round(core["appearances"])) if core.get("appearances") is not None else None,
            "minutes": _opt("minutes"),
            "rating": None,
            "goals_total": _opt("totalGoals"),
            "assists_total": _opt("goalAssists"),
            "penalty_goals_total": _opt("penaltyKickGoals"),
            "shots_total": _opt("totalShots"),
            "shots_on_target_total": _opt("shotsOnTarget"),
            "key_passes_total": _opt("shotAssists"),
            "passes_total": _opt("totalPasses"),
            "dribbles_attempts_total": None,
            "dribbles_success_total": None,
            "tackles_total": _opt("totalTackles"),
            "interceptions_total": _opt("interceptions"),
            "blocks_total": _opt("blockedShots"),
            "duels_total": _opt("duels"),
            "duels_won_total": _opt("duelsWon"),
            "fouls_drawn_total": _opt("foulsSuffered"),
            "fouls_committed_total": _opt("foulsCommitted"),
            "yellow_cards_total": _opt("yellowCards"),
            "red_cards_total": _opt("redCards"),
            "is_per90_already": False,
            "source_urls": [profile_url],
        }

        lines = [
            f"[ESPN Official Soccer API — {canonical}] ({profile_url})",
            f"Season: {best_display} ({season_str}) | Club: {team_name} | League: {league_clean} ({country_code or 'INTL'})",
            f"Age: {age_int} | Position: {pos_name} ({pos_group}) | Height: {height_cm} cm | Weight: {weight_kg} kg",
            f"Appearances: {structured['appearances']} | Starts: {int(core.get('starts', 0))} | Minutes Played: {structured['minutes']}",
            f"Season Totals (NOT per-90): Goals={structured['goals_total']}, Assists={structured['assists_total']}, "
            f"Shots={structured['shots_total']}, Shots on Target={structured['shots_on_target_total']}, "
            f"Key Passes (Shot Assists)={structured['key_passes_total']}, Total Passes={structured['passes_total']}, "
            f"Tackles={structured['tackles_total']}, Interceptions={structured['interceptions_total']}, "
            f"Blocks={structured['blocks_total']}, Duels Total={structured['duels_total']}, Duels Won={structured['duels_won_total']}, "
            f"Fouls Drawn={structured['fouls_drawn_total']}, Fouls Committed={structured['fouls_committed_total']}, "
            f"Yellow Cards={structured['yellow_cards_total']}, Red Cards={structured['red_cards_total']}.",
        ]
        return {
            "grounded_text": "\n".join(lines),
            "citation": {
                "title": f"{canonical} — {best_display} Stats (ESPN)",
                "url": profile_url,
                "publisher": "espn.com",
            },
            "photo_url": headshot,
            "structured": structured,
        }
    except Exception as exc:
        logger.debug("ESPN Soccer lookup failed for %s: %s", player_name, exc)
        return None


def _parse_eur_value_str(raw: str) -> Optional[float]:
    """Parse '€80.00m', '€850k', '€1.2bn' into raw EUR float."""
    m = re.search(r"€\s*(\d+(?:[.,]\d+)?)\s*(bn|m|k|million|thousand)?", raw, flags=re.I)
    if not m:
        return None
    num = float(m.group(1).replace(",", "."))
    unit = (m.group(2) or "").lower()
    if unit == "bn":
        return round(num * 1_000_000_000.0, 2)
    if unit in ("m", "million"):
        return round(num * 1_000_000.0, 2)
    if unit in ("k", "thousand"):
        return round(num * 1_000.0, 2)
    return None


def fetch_live_market_value_and_bio(
    player_name: str,
    club_hint: Optional[str] = None,
) -> dict[str, Any]:
    """Fetch live current market value (€) via DuckDuckGo/Transfermarkt snippets + Wikipedia current bio.

    Zero-CAPTCHA, short timeouts (<= 6s each), strict zero-fabrication: returns None if unverified.
    """
    import html as _html

    q_clean = (player_name or "").strip()
    out: dict[str, Any] = {
        "market_value_eur": None,
        "market_value_display": None,
        "market_value_source": None,
        "wiki_title": None,
        "wiki_summary": None,
        "wiki_url": None,
        "sources": [],
    }
    if not q_clean:
        return out

    # 1. Wikipedia lead extract (current club, nationality, position, recent transfers)
    try:
        wp_search = _http_json(
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": f"{q_clean} {club_hint or ''} footballer".strip(),
                    "srlimit": 2,
                    "format": "json",
                }
            ),
            timeout=6,
        )
        hits = (wp_search.get("query") or {}).get("search") or []
        if hits:
            title = str(hits[0].get("title") or "").strip()
            if title:
                sum_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(title.replace(' ', '_'))}"
                sdata = _http_json(sum_url, timeout=6)
                extract = str(sdata.get("extract") or "").strip()
                wurl = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
                out["wiki_title"] = title
                out["wiki_summary"] = extract[:520] if extract else None
                out["wiki_url"] = wurl
                out["sources"].append({"title": f"{title} — Wikipedia", "url": wurl, "publisher": "en.wikipedia.org"})
    except Exception as exc:
        logger.debug("Wikipedia live bio lookup failed for %s: %s", q_clean, exc)

    # 2. DuckDuckGo HTML snippet for Transfermarkt current market value
    try:
        ddg_q = f"{q_clean} {club_hint or ''} transfermarkt market value".strip()
        ddg_url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": ddg_q})
        req = urllib.request.Request(ddg_url, headers=_HEADERS)
        with urllib.request.urlopen(req, timeout=6) as resp:
            page = resp.read().decode("utf-8", errors="replace")

        links = re.findall(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', page, flags=re.S | re.I)
        bodies = re.findall(
            r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>|<div[^>]+class="result__snippet"[^>]*>(.*?)</div>',
            page,
            flags=re.S | re.I,
        )
        tm_candidates: list[tuple[int, float, str, str]] = []
        for idx, (href, raw_title) in enumerate(links[:6]):
            clean_href = _html.unescape(href)
            if "uddg=" in clean_href:
                pq = urllib.parse.parse_qs(urllib.parse.urlparse(clean_href).query)
                if pq.get("uddg"):
                    clean_href = urllib.parse.unquote(pq["uddg"][0])
            snip_raw = (bodies[idx][0] or bodies[idx][1] or "") if idx < len(bodies) else ""
            snip_txt = _html.unescape(re.sub(r"<[^>]+>", " ", snip_raw)).strip()
            title_txt = _html.unescape(re.sub(r"<[^>]+>", " ", raw_title)).strip()
            combined = f"{title_txt} {snip_txt}"
            is_tm = "transfermarkt" in clean_href.lower() or "transfermarkt" in title_txt.lower()
            # Prefer explicit market value phrase first, else any €Xm/€Xk hit on a Transfermarkt result
            m_mv = re.search(
                r"(?:market\s+value[^€]{0,40}|current\s+market\s+value[^€]{0,40}|worth[^€]{0,20})(€\s*\d+(?:[.,]\d+)?\s*(?:bn|m|k|million|thousand))",
                combined,
                flags=re.I,
            )
            val_str = m_mv.group(1) if m_mv else None
            if not val_str:
                m_any = re.search(r"(€\s*\d+(?:[.,]\d+)?\s*(?:bn|m|k|million|thousand))", combined, flags=re.I)
                if m_any and (is_tm or "market value" in combined.lower() or "fotmob" in clean_href.lower() or "sofascore" in clean_href.lower()):
                    val_str = m_any.group(1)
            if val_str:
                eur = _parse_eur_value_str(val_str)
                if eur is not None and 25_000.0 <= eur <= 350_000_000.0:
                    prio = 3 if (is_tm and m_mv) else (2 if is_tm else 1)
                    tm_candidates.append((prio, eur, val_str.strip(), clean_href))

        if tm_candidates:
            tm_candidates.sort(key=lambda x: x[0], reverse=True)
            _, best_eur, best_str, best_url = tm_candidates[0]
            out["market_value_eur"] = best_eur
            out["market_value_display"] = f"€{best_eur / 1_000_000.0:.2f}M" if best_eur >= 1_000_000 else f"€{best_eur / 1_000.0:.0f}K"
            out["market_value_source"] = best_url
            domain = urllib.parse.urlparse(best_url).netloc or "web"
            out["sources"].append({"title": f"{q_clean} — Market Value ({domain})", "url": best_url, "publisher": domain})
    except Exception as exc:
        logger.debug("DuckDuckGo market value lookup failed for %s: %s", q_clean, exc)

    return out
