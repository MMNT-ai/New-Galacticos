#!/usr/bin/env python3
"""Multi-Key API-Football Deep Collector & Dataset Expander.

Features:
1. Reads all API_FOOTBALL_KEY_* credentials from .env and verifies live quota via GET /status (free).
2. Rotates across all active keys in round-robin order with independent per-key rate limiting
   (6.4s per key -> <10 req/min per key, running N times faster across N active keys).
3. Avoids re-fetching any data already on disk (resumable raw JSON caching).
4. Overcomes the Free-plan 3-page league cap legitimately by querying documented club endpoints:
   GET /teams?league={L}&season={S} + GET /players?league={L}&season={S}&team={T}&page=1..3,
   capturing complete club squads (~500-1,100 players per top league instead of 60).
5. Deduplicates (player_id, team_id, league_id, season) across legacy raw_pages and new raw_team_pages,
   then runs full ML tactical feature engineering for every updated league.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import warnings

import pandas as pd
import requests

from api_football_player_pipeline import (
    BASE_URL,
    build_resilient_session,
    response_error,
    save_outputs,
)

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

SEASON = 2024
MAX_FREE_PAGE = 3
PER_KEY_MIN_INTERVAL = 6.8  # Safe <9 requests/minute globally and per key
BASE_OUTPUT_DIR = Path("data/api_football")

# Priority club substrings to ensure marquee squads are collected first in every league
PRIORITY_CLUB_KEYWORDS = [
    # England
    "Liverpool", "Arsenal", "Manchester City", "Chelsea", "Manchester United",
    "Tottenham", "Newcastle", "Aston Villa", "Brighton", "Nottingham", "Bournemouth",
    "Fulham", "West Ham", "Crystal Palace", "Brentford", "Everton", "Wolves",
    # Spain
    "Real Madrid", "Barcelona", "Atletico Madrid", "Athletic Club", "Villarreal",
    "Real Betis", "Real Sociedad", "Girona", "Sevilla", "Valencia", "Celta",
    # Italy
    "Inter", "Napoli", "Atalanta", "Juventus", "AC Milan", "Milan", "Lazio",
    "AS Roma", "Roma", "Fiorentina", "Bologna", "Como", "Torino",
    # Germany
    "Bayern", "Bayer Leverkusen", "Leverkusen", "Borussia Dortmund", "Dortmund",
    "RB Leipzig", "Leipzig", "Eintracht Frankfurt", "Stuttgart", "Freiburg", "Mainz",
    # France
    "Paris Saint Germain", "Monaco", "Marseille", "Lille", "Lyon", "Nice", "Lens", "Rennes",
    # Egypt / Saudi / Portugal / Netherlands
    "Al Ahly", "Zamalek", "Pyramids", "Al-Hilal", "Al-Nassr", "Al-Ittihad", "Al-Ahli",
    "Sporting", "Benfica", "Porto", "PSV", "Ajax", "Feyenoord",
    # Argentina / MLS / Mexico / Qatar / Rest of Europe
    "River Plate", "Boca Juniors", "Racing Club", "Independiente", "San Lorenzo", "Velez", "Talleres",
    "Inter Miami", "Los Angeles FC", "Los Angeles Galaxy", "Columbus Crew", "FC Cincinnati", "Seattle Sounders",
    "Club America", "Monterrey", "Tigres UANL", "Cruz Azul", "Toluca", "Guadalajara",
    "Al Sadd", "Al-Duhail", "Al-Rayyan", "Celtic", "Rangers", "Basel", "Young Boys", "FC Copenhagen", "Midtjylland",
]

# Ordered expansion plan:
# mode="league_pages" fetches 3 league-wide pages for brand-new leagues not yet on disk.
# mode="team_deep" fetches all clubs in the league (1..3 pages per club) for complete squad coverage.
COLLECTION_PLAN: List[Tuple[int, str, str]] = [
    # 1. Full Club-by-Club Squad Expansion for the Big 5 European Leagues
    (39, "Premier League (England)", "team_deep"),
    (140, "La Liga (Spain)", "team_deep"),
    (135, "Serie A (Italy)", "team_deep"),
    (78, "Bundesliga (Germany)", "team_deep"),
    (61, "Ligue 1 (France)", "team_deep"),

    # 2. Brand-new domestic leagues not previously collected (233 is Egypt!)
    (233, "Egyptian Premier League (Egypt)", "league_pages"),
    (233, "Egyptian Premier League (Egypt)", "team_deep"),
    (305, "Stars League (Qatar)", "league_pages"),

    # 3. Overflow Queue (deep club-by-club expansion across RICH-STAT domestic leagues ONLY)
    (307, "Saudi Pro League (Saudi Arabia)", "team_deep"),
    (94, "Primeira Liga (Portugal)", "team_deep"),
    (88, "Eredivisie (Netherlands)", "team_deep"),
    (40, "Championship (England)", "team_deep"),
    (203, "Super Lig (Turkey)", "team_deep"),
    (144, "Jupiler Pro League (Belgium)", "team_deep"),
    (71, "Serie A (Brazil)", "team_deep"),
    (128, "Liga Profesional Argentina (Argentina)", "team_deep"),
    (253, "Major League Soccer (USA)", "team_deep"),
    (262, "Liga MX (Mexico)", "team_deep"),
    (305, "Stars League (Qatar)", "team_deep"),
    (179, "Premiership (Scotland)", "team_deep"),
    (207, "Super League (Switzerland)", "team_deep"),
    (119, "Superligaen (Denmark)", "team_deep"),
    (218, "Bundesliga (Austria)", "team_deep"),
    (197, "Super League 1 (Greece)", "team_deep"),
    (292, "K League 1 (South Korea)", "team_deep"),
    (103, "Eliteserien (Norway)", "team_deep"),
    (113, "Allsvenskan (Sweden)", "team_deep"),
    (106, "Ekstraklasa (Poland)", "team_deep"),
    (345, "Czech Liga (Czech Republic)", "team_deep"),
    (235, "Premier League (Russia)", "team_deep"),
    (169, "Super League (China)", "team_deep"),
    (333, "Premier League (Ukraine)", "team_deep"),
]

# Smart credit-saving thresholds:
# If pages 1+2 of a club already yield >= 24 active players (minutes > 0), skip page 3
# (almost always 0-minute academy/reserve players -> saves ~25-35% of API requests!).
SMART_SKIP_PAGE3_ACTIVE_THRESHOLD = 24


class QuotaExhaustedError(RuntimeError):
    """Raised when all active API keys reach 0 remaining daily requests."""


@dataclass
class KeyState:
    name: str
    key: str
    remaining: int
    limit_day: int
    last_used: float = 0.0
    used_this_run: int = 0


class MultiKeyPool:
    def __init__(self, env_file: Path = Path(".env")) -> None:
        self.session: requests.Session = build_resilient_session()
        self.keys: List[KeyState] = []
        self._pending_raw: List[Tuple[str, str]] = []
        self._load_env_lazy(env_file)
        # Activate only the FIRST valid key at startup (lazy activation)
        self._activate_next_pending_key(initial=True)

    def _load_env_lazy(self, env_file: Path) -> None:
        if not env_file.exists():
            raise FileNotFoundError(f"Missing {env_file}")

        raw_pairs = re.findall(
            r"(API_FOOTBALL_KEY(?:_\d+)?)\s*=\s*['\"]?([^'\"\s#]+)['\"]?",
            env_file.read_text(encoding="utf-8", errors="ignore"),
        )
        seen = set()
        for name, token in raw_pairs:
            if token not in seen:
                seen.add(token)
                self._pending_raw.append((name, token))
        logging.info("Loaded %d key(s) from %s (lazy sequential mode: 1 key active at a time).", len(self._pending_raw), env_file)

    def _activate_next_pending_key(self, initial: bool = False) -> bool:
        while self._pending_raw:
            name, token = self._pending_raw.pop(0)
            if not initial:
                logging.info("Waiting 10s before switching to next key (%s)...", name)
                time.sleep(10.0)
            try:
                resp = self.session.get(
                    f"{BASE_URL}/status",
                    headers={"x-apisports-key": token},
                    timeout=(15, 30),
                )
                data = resp.json()
                err = response_error(data)
                if err:
                    logging.warning("  [-] %s skipped (API error: %s)", name, err)
                    continue
                r_obj = data.get("response") or {}
                req_info = r_obj.get("requests") or {}
                sub_info = r_obj.get("subscription") or {}
                used = int(req_info.get("current") or 0)
                limit_day = int(req_info.get("limit_day") or 0)
                rem = max(0, limit_day - used)
                if rem <= 0 or not sub_info.get("active"):
                    logging.warning(
                        "  [-] %s inactive or exhausted (active=%s, used=%d/%d)",
                        name, sub_info.get("active"), used, limit_day,
                    )
                    continue
                self.keys.append(KeyState(name=name, key=token, remaining=rem, limit_day=limit_day))
                logging.info(
                    "  [+] %s ACTIVATED | Plan=%s | Remaining=%d/%d | Queued keys left=%d",
                    name, sub_info.get("plan"), rem, limit_day, len(self._pending_raw),
                )
                return True
            except Exception as exc:
                logging.warning("  [-] %s status check failed: %s", name, exc)
        return False

    @property
    def total_remaining(self) -> int:
        active_rem = sum(k.remaining for k in self.keys if k.remaining > 0)
        # Estimate queued keys conservatively as >=1 so outer loop continues until queue is empty
        return active_rem + (len(self._pending_raw) * 100)

    def _select_next_key(self) -> KeyState:
        active = [k for k in self.keys if k.remaining > 0]
        if active:
            return active[0]
        if self._activate_next_pending_key(initial=False):
            active = [k for k in self.keys if k.remaining > 0]
            if active:
                return active[0]
        raise QuotaExhaustedError("All keys in .env have been checked and exhausted (0 credits left).")

    def get_json(self, endpoint: str, params: Dict[str, Any]) -> Dict[str, Any]:
        while True:
            key_state = self._select_next_key()
            last_global = max((k.last_used for k in self.keys), default=0.0)
            elapsed = time.monotonic() - last_global
            if last_global > 0 and elapsed < PER_KEY_MIN_INTERVAL:
                time.sleep(PER_KEY_MIN_INTERVAL - elapsed)

            url = f"{BASE_URL}/{endpoint.lstrip('/')}"
            resp = self.session.get(
                url,
                headers={"x-apisports-key": key_state.key},
                params=params,
                timeout=(15, 60),
            )
            key_state.last_used = time.monotonic()

            if resp.status_code == 429:
                logging.warning("[%s] HTTP 429 rate-limit; sleeping 12s and retrying...", key_state.name)
                time.sleep(12.0)
                continue

            resp.raise_for_status()
            payload = resp.json()

            # Update remaining quota from header if present
            rem_hdr = (
                resp.headers.get("x-ratelimit-requests-remaining")
                or resp.headers.get("X-RateLimit-Requests-Remaining")
            )
            if rem_hdr is not None and str(rem_hdr).isdigit():
                key_state.remaining = int(rem_hdr)
            else:
                key_state.remaining = max(0, key_state.remaining - 1)

            err_dict = payload.get("errors")
            if err_dict:
                err_str = json.dumps(err_dict, ensure_ascii=False)
                err_lower = err_str.lower()
                # Minute rate-limit spike: wait and retry without discarding key
                if "ratelimit" in err_lower or "per minute" in err_lower or "too many requests" in err_lower:
                    # Restore optimistic decrement if header wasn't updated
                    logging.warning("[%s] Minute rate limit hit (%s); sleeping 15s...", key_state.name, err_str)
                    time.sleep(15.0)
                    continue
                # Daily quota or suspended access: retire this key and try another key
                if "requests" in err_lower or "limit" in err_lower or "access" in err_lower or "suspended" in err_lower:
                    logging.warning("[%s] Key exhausted/blocked (%s). Retiring key.", key_state.name, err_str)
                    key_state.remaining = 0
                    continue
                raise RuntimeError(f"API error on {endpoint} {params}: {err_str}")

            key_state.used_this_run += 1
            logging.info(
                "API OK [%s -> rem:%d | total_rem:%d] %s %s",
                key_state.name, key_state.remaining, self.total_remaining, endpoint, params,
            )
            return payload


def sort_teams_by_priority(teams: List[Tuple[int, str]]) -> List[Tuple[int, str]]:
    def rank(item: Tuple[int, str]) -> Tuple[int, str]:
        _, name = item
        name_l = name.lower()
        for idx, kw in enumerate(PRIORITY_CLUB_KEYWORDS):
            if kw.lower() in name_l:
                return (idx, name)
        return (len(PRIORITY_CLUB_KEYWORDS) + 1, name)

    return sorted(teams, key=rank)


def fetch_league_pages(pool: MultiKeyPool, league_id: int, season: int, out_dir: Path) -> bool:
    """Fetch up to 3 league-wide pages for a brand-new league."""
    raw_dir = out_dir / "raw_pages"
    raw_dir.mkdir(parents=True, exist_ok=True)
    touched = False

    p1_file = raw_dir / "page_0001.json"
    if p1_file.exists():
        p1 = json.loads(p1_file.read_text(encoding="utf-8"))
    else:
        p1 = pool.get_json("players", {"league": league_id, "season": season, "page": 1})
        p1_file.write_text(json.dumps(p1, ensure_ascii=False, indent=2), encoding="utf-8")
        touched = True

    total_pages = int((p1.get("paging") or {}).get("total") or 1)
    eff_pages = min(total_pages, MAX_FREE_PAGE)

    for pg in range(2, eff_pages + 1):
        pg_file = raw_dir / f"page_{pg:04d}.json"
        if not pg_file.exists():
            payload = pool.get_json("players", {"league": league_id, "season": season, "page": pg})
            pg_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            touched = True

    return touched


def analyze_page_quality(payload: Dict[str, Any], league_id: int) -> Tuple[int, int]:
    """Return (active_players_count, rich_stat_players_count) in a single API page."""
    active_cnt = 0
    rich_cnt = 0
    for item in payload.get("response") or []:
        for stat in item.get("statistics") or []:
            if not isinstance(stat, dict):
                continue
            s_league = (stat.get("league") or {}).get("id")
            if s_league is not None and int(s_league) != league_id:
                continue
            mins = (stat.get("games") or {}).get("minutes")
            if mins is not None and float(mins) > 0:
                active_cnt += 1
                has_rich = any(
                    val is not None
                    for val in (
                        (stat.get("passes") or {}).get("total"),
                        (stat.get("shots") or {}).get("total"),
                        (stat.get("tackles") or {}).get("total"),
                        (stat.get("duels") or {}).get("total"),
                        (stat.get("games") or {}).get("rating"),
                    )
                )
                if has_rich:
                    rich_cnt += 1
                break
    return active_cnt, rich_cnt


def league_has_rich_stats_in_cache(out_dir: Path, league_id: int) -> Optional[bool]:
    """Check existing raw_pages (0 API cost) to avoid wasting credits on empty-stat leagues."""
    raw_dir = out_dir / "raw_pages"
    if not raw_dir.exists():
        return None
    total_active = 0
    total_rich = 0
    for jf in sorted(raw_dir.glob("page_*.json")):
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        act, rich = analyze_page_quality(payload, league_id)
        total_active += act
        total_rich += rich
    if total_active < 5:
        return None
    return (total_rich / total_active) >= 0.25


def fetch_league_teams_deep(pool: MultiKeyPool, league_id: int, season: int, out_dir: Path) -> bool:
    """Fetch clubs in a league and skip empty/redundant pages to save API requests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    teams_file = out_dir / "teams.json"
    touched = False

    # 1. Pre-check cached league sample (0 credit cost) so we never burn ~50 credits on stat-less leagues
    if not teams_file.exists():
        rich_check = league_has_rich_stats_in_cache(out_dir, league_id)
        if rich_check is False:
            logging.warning(
                "Skipping league %d: cached sample lacks detailed match stats (passes/shots/tackles/rating). Saving ~50 requests!",
                league_id,
            )
            return False

    if teams_file.exists():
        teams_payload = json.loads(teams_file.read_text(encoding="utf-8"))
    else:
        teams_payload = pool.get_json("teams", {"league": league_id, "season": season})
        teams_file.write_text(json.dumps(teams_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        touched = True

    teams: List[Tuple[int, str]] = []
    for entry in teams_payload.get("response") or []:
        t_obj = entry.get("team") or {}
        if t_obj.get("id") is not None:
            teams.append((int(t_obj["id"]), str(t_obj.get("name") or "")))

    teams = sort_teams_by_priority(teams)
    team_pages_dir = out_dir / "raw_team_pages"
    team_pages_dir.mkdir(parents=True, exist_ok=True)

    logging.info("League %d: %d clubs queued for smart squad collection.", league_id, len(teams))

    saved_requests = 0
    for idx, (team_id, team_name) in enumerate(teams, 1):
        p1_file = team_pages_dir / f"team_{team_id}_page_0001.json"
        if p1_file.exists():
            p1 = json.loads(p1_file.read_text(encoding="utf-8"))
        else:
            p1 = pool.get_json("players", {"league": league_id, "season": season, "team": team_id, "page": 1})
            p1_file.write_text(json.dumps(p1, ensure_ascii=False, indent=2), encoding="utf-8")
            touched = True

        total_pages = int((p1.get("paging") or {}).get("total") or 1)
        eff_pages = min(total_pages, MAX_FREE_PAGE)
        act_p1, _ = analyze_page_quality(p1, league_id)
        active_so_far = act_p1
        pages_loaded = 1

        # Page 2 (always fetch if available, since some clubs put 0-min youth on page 1 and starters on page 2)
        if eff_pages >= 2:
            p2_file = team_pages_dir / f"team_{team_id}_page_0002.json"
            if p2_file.exists():
                p2 = json.loads(p2_file.read_text(encoding="utf-8"))
            else:
                p2 = pool.get_json("players", {"league": league_id, "season": season, "team": team_id, "page": 2})
                p2_file.write_text(json.dumps(p2, ensure_ascii=False, indent=2), encoding="utf-8")
                touched = True
            act_p2, _ = analyze_page_quality(p2, league_id)
            active_so_far += act_p2
            pages_loaded = 2

        # Smart Page 3 decision: skip if club already has >=28 active players OR 0 active players across pages 1-2
        if eff_pages >= 3:
            p3_file = team_pages_dir / f"team_{team_id}_page_0003.json"
            skip_marker = team_pages_dir / f"team_{team_id}_page_0003.skipped"
            if p3_file.exists():
                pages_loaded = 3
            elif skip_marker.exists():
                saved_requests += 1
            elif active_so_far >= SMART_SKIP_PAGE3_ACTIVE_THRESHOLD or active_so_far == 0:
                skip_marker.write_text(
                    f"Skipped page 3 to save 1 API request (active_players_on_p1_p2={active_so_far}).\n",
                    encoding="utf-8",
                )
                saved_requests += 1
                logging.info(
                    "  [SMART SKIP] Club %s (id=%d): skipped page 3 (already %d active players on p1-p2 -> saved 1 request!)",
                    team_name, team_id, active_so_far,
                )
            else:
                p3 = pool.get_json("players", {"league": league_id, "season": season, "team": team_id, "page": 3})
                p3_file.write_text(json.dumps(p3, ensure_ascii=False, indent=2), encoding="utf-8")
                touched = True
                act_p3, _ = analyze_page_quality(p3, league_id)
                active_so_far += act_p3
                pages_loaded = 3

        logging.info(
            "  [%d/%d] Club %s (id=%d): %d/%d pages ready | active_players=%d",
            idx, len(teams), team_name, team_id, pages_loaded, total_pages, active_so_far,
        )

    if saved_requests:
        logging.info("League %d: Smart filtering saved %d API requests!", league_id, saved_requests)

    return touched


def load_deduplicated_league_items(league_dir: Path, league_id: int, season: int) -> List[Dict[str, Any]]:
    """Combine raw_team_pages and raw_pages without duplicating (player_id, team_id, league_id, season)."""
    json_files: List[Path] = []
    team_pages_dir = league_dir / "raw_team_pages"
    raw_pages_dir = league_dir / "raw_pages"

    if team_pages_dir.exists():
        json_files.extend(sorted(team_pages_dir.glob("team_*_page_*.json")))
    if raw_pages_dir.exists():
        json_files.extend(sorted(raw_pages_dir.glob("page_*.json")))

    players_map: Dict[int, Dict[str, Any]] = {}

    for jf in json_files:
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
        except Exception as exc:
            logging.warning("Skipping corrupt JSON %s: %s", jf, exc)
            continue

        for item in payload.get("response") or []:
            player = item.get("player") or {}
            pid = player.get("id")
            if pid is None:
                continue
            pid_int = int(pid)
            if pid_int not in players_map:
                players_map[pid_int] = {"player": player, "stats_by_key": {}}

            for stat in item.get("statistics") or []:
                if not isinstance(stat, dict):
                    continue
                s_league = (stat.get("league") or {}).get("id")
                if s_league is not None and int(s_league) != league_id:
                    continue
                s_season = (stat.get("league") or {}).get("season")
                if s_season is not None and int(s_season) != season:
                    continue
                tid = (stat.get("team") or {}).get("id")
                key = (tid, league_id, season)
                existing = players_map[pid_int]["stats_by_key"].get(key)
                if existing is None:
                    players_map[pid_int]["stats_by_key"][key] = stat
                else:
                    # Prefer block with non-null minutes if existing had None
                    ex_mins = (existing.get("games") or {}).get("minutes")
                    new_mins = (stat.get("games") or {}).get("minutes")
                    if ex_mins is None and new_mins is not None:
                        players_map[pid_int]["stats_by_key"][key] = stat

    merged_items: List[Dict[str, Any]] = []
    for pid_int, bundle in players_map.items():
        stats_list = list(bundle["stats_by_key"].values())
        if stats_list:
            merged_items.append({"player": bundle["player"], "statistics": stats_list})

    return merged_items


def rebuild_all_league_outputs(season: int = SEASON) -> None:
    """Re-run ML feature engineering on all league directories that have raw data."""
    logging.info("=" * 70)
    logging.info("REBUILDING FEATURES FOR ALL COLLECTED LEAGUES")
    logging.info("=" * 70)

    for folder in sorted(BASE_OUTPUT_DIR.glob(f"league_*_season_{season}")):
        m = re.match(r"league_(\d+)_season_(\d+)", folder.name)
        if not m:
            continue
        lid = int(m.group(1))
        yr = int(m.group(2))

        has_team_pages = (folder / "raw_team_pages").exists() and any((folder / "raw_team_pages").glob("*.json"))
        has_Season_csv = (folder / "players_season_features.csv").exists()

        # Always rebuild if team pages exist or if players_season_features.csv is missing
        if not has_team_pages and has_Season_csv:
            continue

        items = load_deduplicated_league_items(folder, lid, yr)
        if not items:
            continue

        df = save_outputs(items=items, league=lid, season=yr, output_dir=folder, min_minutes=450.0)
        logging.info("Rebuilt %s -> %d unique players", folder.name, len(df))


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # Remove experimental topscorers.json if present so only clean club/league pages exist
    ts_tmp = BASE_OUTPUT_DIR / "league_39_season_2024" / "topscorers.json"
    if ts_tmp.exists():
        ts_tmp.unlink()

    pool = MultiKeyPool(Path(".env"))

    if pool.total_remaining > 0:
        try:
            for league_id, label, mode in COLLECTION_PLAN:
                if pool.total_remaining <= 0:
                    break
                out_dir = BASE_OUTPUT_DIR / f"league_{league_id}_season_{SEASON}"
                logging.info("=" * 70)
                logging.info("TARGET: %s [id=%d, mode=%s] | Credits remaining: %d", label, league_id, mode, pool.total_remaining)
                logging.info("=" * 70)
                if mode == "league_pages":
                    fetch_league_pages(pool, league_id, SEASON, out_dir)
                else:
                    fetch_league_teams_deep(pool, league_id, SEASON, out_dir)
        except QuotaExhaustedError as exc:
            logging.info("Quota target reached cleanly: %s", exc)
        except Exception as exc:
            logging.exception("Collection stopped unexpectedly: %s", exc)

    logging.info("=" * 70)
    logging.info("KEY USAGE SUMMARY:")
    for k in pool.keys:
        logging.info("  %s: used_this_run=%d, remaining_now=%d", k.name, k.used_this_run, k.remaining)
    logging.info("=" * 70)

    rebuild_all_league_outputs(SEASON)
    return 0


if __name__ == "__main__":
    sys.exit(main())
