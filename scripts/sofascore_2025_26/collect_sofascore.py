"""Collect Sofascore 2025/26 player season totals for the 36 training
leagues and build the exact 41-column model input.

Sofascore's JSON API returns 403 to plain HTTP clients, so requests are
made from inside a real Chromium page on sofascore.com (the same route
the site itself uses, and the approach ScraperFC uses). Requests are
sequential/polite, everything is cached under cache/, and the script is
resumable: rerunning it skips cached responses. If Sofascore answers
403/429 the script stops that league and reports it instead of trying
to work around the block.

Usage:
    pip install playwright pandas
    playwright install chromium
    python collect_sofascore.py                 # all 36 leagues
    python collect_sofascore.py --leagues epl   # one league (smoke test)
    python collect_sofascore.py --skip-profiles # no height/weight/age

Outputs (output/):
    sofascore_raw_2025_26.csv        raw counts, all positions/minutes
    sofascore_features_2025_26.csv   IDs + optional + INPUT_COLS_41
    coverage_report.md               per-league rows/coverage/gaps
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from build_features import build
from leagues import LEAGUES, LIGA_MX_TOURNAMENTS, SEASON_LABEL

ROOT = Path(__file__).parent
CACHE = ROOT / "cache"
OUTPUT = ROOT / "output"
API = "https://www.sofascore.com/api/v1"
DELAY_S = 0.35

STAT_FIELDS = [
    "appearances", "matchesStarted", "minutesPlayed",
    "goals", "assists", "penaltyGoals",
    "totalShots", "shotsOnTarget", "keyPasses", "totalPasses",
    "totalContest", "successfulDribbles",
    "tackles", "interceptions", "outfielderBlocks",
    "totalDuelsWon", "duelLost", "wasFouled", "fouls",
    "yellowCards", "redCards", "directRedCards", "yellowRedCards",
    "rating",
]


class BlockedError(RuntimeError):
    pass


class SofascoreBrowser:
    def __init__(self, headless: bool = False):
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        self.browser = self._pw.chromium.launch(headless=headless)
        self.page = self.browser.new_page()
        self.page.goto("https://www.sofascore.com/",
                       wait_until="domcontentloaded", timeout=60000)
        self.page.wait_for_timeout(3000)

    def close(self):
        self.browser.close()
        self._pw.stop()

    def get_json(self, path: str, use_cache: bool = True):
        cache_file = CACHE / (hashlib.sha256(path.encode()).hexdigest()
                              + ".json")
        if use_cache and cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))
        url = API + path
        result = self.page.evaluate(
            """async (url) => {
                const r = await fetch(url, {headers: {accept: 'application/json'}});
                return {status: r.status, body: await r.text()};
            }""", url)
        time.sleep(DELAY_S)
        if result["status"] in (403, 429):
            raise BlockedError(f"HTTP {result['status']} for {path}")
        if result["status"] != 200:
            raise RuntimeError(f"HTTP {result['status']} for {path}: "
                               f"{result['body'][:200]}")
        data = json.loads(result["body"])
        CACHE.mkdir(exist_ok=True)
        cache_file.write_text(json.dumps(data), encoding="utf-8")
        return data

    def get_profiles(self, player_ids: list[int]) -> dict[int, dict]:
        """Player bio (height/weight/DOB/position), cached per player.
        Small concurrency pool inside the page; stops on 403/429."""
        profiles: dict[int, dict] = {}
        todo = []
        for pid in player_ids:
            f = CACHE / f"player_{pid}.json"
            if f.exists():
                profiles[pid] = json.loads(f.read_text(encoding="utf-8"))
            else:
                todo.append(pid)
        print(f"  profiles: {len(profiles)} cached, {len(todo)} to fetch")
        for i in range(0, len(todo), 4):
            batch = todo[i:i + 4]
            results = self.page.evaluate(
                """async (ids) => Promise.all(ids.map(async (id) => {
                    const r = await fetch(
                      `https://www.sofascore.com/api/v1/player/${id}`,
                      {headers: {accept: 'application/json'}});
                    return {id, status: r.status, body: await r.text()};
                }))""", batch)
            time.sleep(DELAY_S)
            for res in results:
                if res["status"] in (403, 429):
                    raise BlockedError(
                        f"HTTP {res['status']} fetching player profiles "
                        f"({len(profiles)} done, cached; rerun to resume)")
                if res["status"] != 200:
                    continue
                data = json.loads(res["body"])
                profiles[res["id"]] = data
                (CACHE / f"player_{res['id']}.json").write_text(
                    json.dumps(data), encoding="utf-8")
            if (i // 4) % 50 == 0 and todo:
                print(f"  profiles fetched {min(i + 4, len(todo))}/{len(todo)}")
        return profiles


def pick_season(seasons: list[dict], label: str) -> dict | None:
    """Exact label first ('25/26', '2025'); otherwise a unique label
    containing the same years ('2025/2026', 'Primera LPF 2025')."""
    for s in seasons:
        if str(s.get("year", "")).strip() == label:
            return s
    if label == "25/26":
        needles = ["2025/2026", "2025/26", "25/26"]
    else:
        needles = [label]
    matches = [s for s in seasons
               if any(n in str(s.get("year", "")) for n in needles)
               and "2026/2027" not in str(s.get("year", ""))
               and "26/27" not in str(s.get("year", ""))]
    # A bare calendar year must not match a split-season label.
    if label == "2025":
        matches = [s for s in matches
                   if "/" not in str(s.get("year", ""))]
    return matches[0] if len(matches) == 1 else None


def collect_tournament(browser, league, tournament_id, season_label,
                       report) -> list[dict]:
    key, name, power, _tid, _kind, expect = league
    meta = browser.get_json(f"/unique-tournament/{tournament_id}")
    ut = meta.get("uniqueTournament", {})
    ut_name = ut.get("name", "")
    category = (ut.get("category") or {}).get("name", "")
    if not any(alt in ut_name.lower() for alt in expect.split("|")):
        raise RuntimeError(
            f"{key}: tournament {tournament_id} is '{ut_name}' "
            f"({category}), expected name containing '{expect}' — "
            f"refusing to collect the wrong competition")
    seasons = browser.get_json(
        f"/unique-tournament/{tournament_id}/seasons").get("seasons", [])
    season = pick_season(seasons, season_label)
    if season is None:
        labels = [str(s.get("year")) for s in seasons[:8]]
        raise RuntimeError(
            f"{key}: season '{season_label}' not found for {ut_name}; "
            f"available labels start with {labels}")
    season_id = season["id"]
    report.append(f"- {key}: {ut_name} ({category}), season "
                  f"{season_label} id={season_id}")

    rows, offset = [], 0
    fields = "%2C".join(STAT_FIELDS)
    while True:
        path = (f"/unique-tournament/{tournament_id}/season/{season_id}"
                f"/statistics?limit=100&offset={offset}"
                f"&accumulation=total&fields={fields}"
                f"&filters=position.in.G~D~M~F")
        data = browser.get_json(path)
        results = data.get("results", [])
        for r in results:
            player = r.get("player", {})
            team = r.get("team", {})
            duels_won = r.get("totalDuelsWon")
            duel_lost = r.get("duelLost")
            rows.append({
                "league_key": key, "league_name": name,
                "league_power_rating": power,
                "season_label": season_label,
                "sofascore_tournament_id": tournament_id,
                "sofascore_season_id": season_id,
                "player_id": player.get("id"),
                "player_name": player.get("name"),
                "team_id": team.get("id"), "team_name": team.get("name"),
                "position_code": player.get("position"),
                "appearances": r.get("appearances"),
                "matches_started": r.get("matchesStarted"),
                "minutes_played": r.get("minutesPlayed"),
                "goals": r.get("goals"), "assists": r.get("assists"),
                "penalty_goals": r.get("penaltyGoals"),
                "total_shots": r.get("totalShots"),
                "shots_on_target": r.get("shotsOnTarget"),
                "key_passes": r.get("keyPasses"),
                "total_passes": r.get("totalPasses"),
                "dribbles_attempts": r.get("totalContest"),
                "dribbles_success": r.get("successfulDribbles"),
                "tackles": r.get("tackles"),
                "interceptions": r.get("interceptions"),
                "blocks": r.get("outfielderBlocks"),
                "duels_won": duels_won,
                "duels_total": (None if duels_won is None and duel_lost is None
                                else (duels_won or 0) + (duel_lost or 0)),
                "fouls_drawn": r.get("wasFouled"),
                "fouls_committed": r.get("fouls"),
                "yellow_cards": r.get("yellowCards"),
                # redCards is the total (direct + second-yellow); the two
                # components are kept in the raw file for audit.
                "red_cards": r.get("redCards"),
                "direct_red_cards": r.get("directRedCards"),
                "yellow_red_cards": r.get("yellowRedCards"),
                "rating": r.get("rating"),
            })
        page, pages = data.get("page", 1), data.get("pages", 1)
        if page >= pages or not results:
            break
        offset += 100
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leagues", help="comma-separated league keys")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--skip-profiles", action="store_true",
                    help="skip height/weight/DOB (they stay NaN)")
    args = ap.parse_args()

    selected = LEAGUES
    if args.leagues:
        wanted = set(args.leagues.split(","))
        selected = [l for l in LEAGUES if l[0] in wanted]

    missing_ids = [l[0] for l in selected
                   if l[3] is None and l[4] != "mexico"]
    if missing_ids:
        print("WARNING: no verified Sofascore ID yet, skipping:",
              ", ".join(missing_ids))

    CACHE.mkdir(exist_ok=True)
    OUTPUT.mkdir(exist_ok=True)
    report = [f"# Sofascore 2025/26 coverage — "
              f"{datetime.now(timezone.utc).isoformat()}", ""]
    browser = SofascoreBrowser(headless=args.headless)
    all_rows: list[dict] = []
    try:
        for league in selected:
            key, _name, _power, tid, kind, _expect = league
            if tid is None and kind != "mexico":
                continue
            print(f"[{key}] collecting…")
            try:
                if kind == "mexico":
                    # Apertura 2025 + Clausura 2026; season labels on
                    # Sofascore vary, so match by year inside the label.
                    for part, mtid in LIGA_MX_TOURNAMENTS.items():
                        year = "2025" if part == "apertura" else "2026"
                        seasons = browser.get_json(
                            f"/unique-tournament/{mtid}/seasons"
                        ).get("seasons", [])
                        match = [s for s in seasons
                                 if year in str(s.get("year", ""))]
                        if len(match) != 1:
                            labels = [str(s.get("year")) for s in seasons[:8]]
                            raise RuntimeError(
                                f"liga_mx {part}: expected one season "
                                f"label containing {year}, labels: {labels}")
                        rows = collect_tournament(
                            browser, league, mtid,
                            str(match[0]["year"]), report)
                        all_rows += rows
                        print(f"  {part}: {len(rows)} rows")
                else:
                    rows = collect_tournament(
                        browser, league, tid, SEASON_LABEL[kind], report)
                    all_rows += rows
                    print(f"  {len(rows)} rows")
            except (BlockedError, RuntimeError) as e:
                print(f"  !! {e}")
                report.append(f"- {key}: FAILED — {e}")

        raw = pd.DataFrame(all_rows)
        if raw.empty:
            print("No rows collected; see report.")
            (OUTPUT / "coverage_report.md").write_text(
                "\n".join(report), encoding="utf-8")
            return 1

        # Profiles only for players who will reach the output.
        raw["height_cm"] = None
        raw["weight_kg"] = None
        raw["date_of_birth"] = None
        if not args.skip_profiles:
            outfield = raw[raw["position_code"].isin(["D", "M", "F"])
                           & (raw["minutes_played"] >= 450)]
            # position may be missing in statistics rows; then profile
            # position decides, so include unknown-position high-minute
            # players too.
            unknown = raw[raw["position_code"].isna()
                          & (raw["minutes_played"] >= 450)]
            ids = sorted(set(outfield["player_id"].dropna().astype(int))
                         | set(unknown["player_id"].dropna().astype(int)))
            profiles = browser.get_profiles(ids)
            bio = {}
            for pid, data in profiles.items():
                p = data.get("player", {})
                dob = p.get("dateOfBirthTimestamp")
                bio[pid] = {
                    "height_cm": p.get("height"),
                    "weight_kg": p.get("weight"),
                    "date_of_birth": (
                        datetime.fromtimestamp(dob, timezone.utc)
                        .date().isoformat() if dob else None),
                    "position_code": p.get("position"),
                }
            for col in ["height_cm", "weight_kg", "date_of_birth"]:
                raw[col] = raw["player_id"].map(
                    lambda pid: bio.get(pid, {}).get(col))
            raw["position_code"] = raw.apply(
                lambda r: r["position_code"] or bio.get(
                    r["player_id"], {}).get("position_code"), axis=1)
    finally:
        browser.close()

    raw_path = OUTPUT / "sofascore_raw_2025_26.csv"
    raw.to_csv(raw_path, index=False)
    features = build(raw)
    feat_path = OUTPUT / "sofascore_features_2025_26.csv"
    features.to_csv(feat_path, index=False)

    report += ["", f"Raw rows: {len(raw)}  |  Output rows "
               f"(DEF/MID/FWD, >=450 min): {len(features)}", "",
               "| league | raw | output | height% | weight% | dob% |",
               "|---|---|---|---|---|---|"]
    for key, grp in features.groupby("league_key"):
        raw_n = (raw["league_key"] == key).sum()
        report.append(
            f"| {key} | {raw_n} | {len(grp)} | "
            f"{grp['height_cm'].notna().mean() * 100:.0f} | "
            f"{grp['weight_kg'].notna().mean() * 100:.0f} | "
            f"{grp['date_of_birth'].notna().mean() * 100:.0f} |")
    done = set(features["league_key"])
    missing = [l[0] for l in selected if l[0] not in done]
    if missing:
        report += ["", "Leagues with NO output rows: " + ", ".join(missing)]
    (OUTPUT / "coverage_report.md").write_text("\n".join(report),
                                               encoding="utf-8")
    print(f"\nWrote {raw_path}\nWrote {feat_path} ({len(features)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
