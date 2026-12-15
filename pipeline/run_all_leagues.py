#!/usr/bin/env python3
"""Batch runner: fetch player data for many leagues to use all available API credits."""

from pathlib import Path
import subprocess
import sys
import time

# League ID -> Name (season 2024)
LEAGUES = [
    # Top 5 European Leagues
    # (39, "Premier League"),  # Already fetched
    (140, "La Liga (Spain)"),
    (135, "Serie A (Italy)"),
    (78, "Bundesliga (Germany)"),
    (61, "Ligue 1 (France)"),
    # Champions League & Europa
    (2, "UEFA Champions League"),
    (3, "UEFA Europa League"),
    # Other European Leagues
    (94, "Primeira Liga (Portugal)"),
    (88, "Eredivisie (Netherlands)"),
    (203, "Super Lig (Turkey)"),
    (144, "Pro League (Belgium)"),
    (179, "Premiership (Scotland)"),
    (197, "Super League (Greece)"),
    (218, "Tippeligaen (Norway)"),
    (113, "Allsvenskan (Sweden)"),
    (119, "Superligaen (Denmark)"),
    (106, "Ekstraklasa (Poland)"),
    # Americas
    (253, "MLS (USA)"),
    (71, "Serie A (Brazil)"),
    (128, "Primera Division (Argentina)"),
    (262, "Liga MX (Mexico)"),
    # Middle East & Africa
    (307, "Egyptian Premier League"),
    (848, "Saudi Pro League"),
    (551, "UAE Pro League"),
    # Asia
    (169, "J-League (Japan)"),
    (292, "K-League (South Korea)"),
    # More European
    (333, "Premier League (Ukraine)"),
    (235, "Premier Liga (Russia)"),
    (103, "Eliteserien (Finland)"),
    (207, "Super League (Switzerland)"),
    (345, "Czech First League"),
    (271, "Bundesliga (Austria)"),
]

SEASON = 2024
PYTHON = sys.executable
SCRIPT = str(Path(__file__).resolve().parent / "api_football_player_pipeline.py")

success_count = 0
fail_count = 0
credits_used = 0

print(f"=" * 70)
print(f"  BATCH RUNNER: {len(LEAGUES)} leagues x 3 pages = {len(LEAGUES)*3} credits needed")
print(f"=" * 70)

for i, (league_id, league_name) in enumerate(LEAGUES, 1):
    print(f"\n{'='*70}")
    print(f"  [{i}/{len(LEAGUES)}] League {league_id}: {league_name} (Season {SEASON})")
    print(f"  Credits used so far: {credits_used}")
    print(f"{'='*70}")

    cmd = [
        PYTHON, SCRIPT,
        "--league", str(league_id),
        "--season", str(SEASON),
        "--max-pages", "3",
        "--delay", "6.5",
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )

        # Print key log lines
        for line in (result.stderr + result.stdout).split("\n"):
            if any(kw in line for kw in ["INFO", "ERROR", "WARNING", "remaining"]):
                print(f"  {line.strip()}")

        if "DONE" in result.stderr or "DONE" in result.stdout:
            success_count += 1
            credits_used += 3
            print(f"  ✓ SUCCESS — {league_name}")
        elif "error" in result.stderr.lower() or result.returncode != 0:
            fail_count += 1
            # Still count credits if some pages were fetched
            if "Fetched page" in result.stderr:
                fetched = result.stderr.count("Fetched page")
                credits_used += fetched
                print(f"  ✗ PARTIAL FAIL ({fetched} pages fetched) — {league_name}")
            else:
                print(f"  ✗ FAIL — {league_name}")
        else:
            success_count += 1
            credits_used += 3

    except subprocess.TimeoutExpired:
        fail_count += 1
        print(f"  ✗ TIMEOUT — {league_name}")
    except Exception as e:
        fail_count += 1
        print(f"  ✗ ERROR: {e} — {league_name}")

    # Small extra delay between leagues
    if i < len(LEAGUES):
        time.sleep(1)

print(f"\n{'='*70}")
print(f"  BATCH COMPLETE")
print(f"  Leagues succeeded: {success_count}/{len(LEAGUES)}")
print(f"  Leagues failed:    {fail_count}/{len(LEAGUES)}")
print(f"  Total credits used: ~{credits_used}")
print(f"{'='*70}")
