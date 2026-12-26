#!/usr/bin/env python3
"""New Galacticos — One-Command Project Health, Architecture & Bug Doctor.

Checks:
  1. Core files, datasets, and persisted ML artifacts
  2. Live BUG-001 check: API Football <-> NextGen market-value name collisions
  3. Live BUG-002 check: Short-video vs full-season confidence curve inversion
  4. Code-health audit: monolith files (>=700 lines) & silent `except: pass` blocks
  5. Syntax check across tracked Python files & local Markdown link integrity
"""

from __future__ import annotations

import math
import py_compile
import re
import sys
import urllib.parse
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "apps"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def section(title: str) -> None:
    print(f"\n{'=' * 72}\n  {title}\n{'=' * 72}")


def check_artifacts() -> int:
    section("1. CORE ARTIFACTS & DATASETS")
    required = [
        "data/nextgen-players-all-4830cb4d.csv",
        "modules/ml_dl/Data/master_players_outfield_clean.csv",
        "modules/ml_dl/artifacts/tactical_role_classifier/model.joblib",
        "modules/ml_dl/artifacts/tactical_role_classifier/metadata.json",
        "modules/ml_dl/artifacts/playing_style_matching/model.joblib",
        "modules/ml_dl/artifacts/playing_style_matching/metadata.json",
        "modules/ml_dl/artifacts/u23_breakout_detector/model.joblib",
        "modules/ml_dl/artifacts/u23_breakout_detector/metadata.json",
        "apps/backend/app/main.py",
        "apps/frontend/package.json",
    ]
    missing = 0
    for rel in required:
        p = ROOT / rel
        if p.is_file():
            print(f"  [OK]   {rel} ({p.stat().st_size / 1e6:.2f} MB)")
        else:
            print(f"  [MISS] {rel}")
            missing += 1
    return missing


def check_name_collisions() -> int:
    section("2. DATA INTEGRITY AUDIT — BUG-001 (Market-Value Name Collisions)")
    try:
        import pandas as pd
        from backend.app.services.csv_repository import PlayerCSVRepository, normalize_text
    except Exception as exc:
        print(f"  [WARN] Could not import pandas/repository: {exc}")
        return 0

    repo = PlayerCSVRepository(ROOT / "data/nextgen-players-all-4830cb4d.csv")
    collisions = []
    for _, r in repo.api_df.iterrows():
        mv = r.get("market_value_eur")
        if pd.isna(mv) or mv is None or float(mv) < 5_000_000:
            continue
        nm = str(r.get("name") or "")
        tm = str(r.get("team") or "")
        age = r.get("age")
        lg = str(r.get("league") or "")
        lp = float(r.get("league_power_rating") or 70.0)
        ng = repo.find_best_by_name(nm, team_hint=tm)
        if ng is None:
            continue
        ng_tm = str(ng.get("team") or "")
        ng_age = ng.get("age")
        ng_lg = str(ng.get("league") or "")
        tm_n, ng_tm_n = normalize_text(tm), normalize_text(ng_tm)
        same_team = bool(
            tm_n and ng_tm_n and (tm_n in ng_tm_n or ng_tm_n in tm_n or any(t in ng_tm_n for t in tm_n.split() if len(t) >= 4))
        )
        age_diff = abs(float(ng_age) - float(age)) if (pd.notna(ng_age) and age is not None) else 0.0
        is_single = len(normalize_text(nm).split()) == 1
        if not same_team and (age_diff >= 3.0 or (lp <= 72.0 and float(mv) >= 15_000_000) or (is_single and age_diff >= 2.0)):
            collisions.append((nm, age, tm, lg, ng.get("name"), ng_age, ng_tm, ng_lg, float(mv) / 1e6))

    status = "FAIL" if collisions else "OK"
    print(f"  [{status}] Suspicious >=€5M cross-team collisions: {len(collisions)}")
    for c in sorted(collisions, key=lambda x: -x[8])[:10]:
        print(f"         AF: {c[0]} ({c[1]}y, {c[2]}) <-> NG: {c[4]} ({c[5]}y, {c[6]}, €{c[8]:.1f}M)")
    if len(collisions) > 10:
        print(f"         ... and {len(collisions) - 10} more.")
    return len(collisions)


def check_confidence_curve() -> int:
    section("3. ML DECISION CONFIDENCE AUDIT — BUG-002 (Video vs Season)")
    ml_file = ROOT / "modules/ml_dl/services/ml/decision.py"
    if not ml_file.is_file():
        ml_file = ROOT / "apps/backend/app/services/ml_service.py"
    txt = ml_file.read_text(encoding="utf-8", errors="ignore")
    # Evaluate current formula live if present
    m_vid = re.search(r"12\.0\s*\+\s*73\.0\s*\*\s*\(1\.0\s*-\s*math\.exp\(-mins\s*/\s*([0-9.]+)\)\)", txt)
    m_sea = re.search(r"22\.0\s*\+\s*74\.0\s*\*\s*\(1\.0\s*-\s*math\.exp\(-mins\s*/\s*([0-9.]+)\)\)", txt)
    if m_vid and m_sea:
        dv = float(m_vid.group(1))
        ds = float(m_sea.group(1))
        v20 = min(85.0, max(12.0, 12.0 + 73.0 * (1.0 - math.exp(-20.0 / dv))))
        s20 = min(96.0, max(20.0, 22.0 + 74.0 * (1.0 - math.exp(-20.0 / ds))))
        print(f"  At 20 minutes -> video={v20:.1f}% vs season={s20:.1f}% (divisors: video=/{dv}, season=/{ds})")
        if v20 > s20 + 5.0:
            print("  [FAIL] Short-video confidence is MUCH higher than same-duration season stats!")
            return 1
        print("  [OK]   Video confidence does not exceed season confidence.")
        return 0
    print("  [INFO] Custom confidence formula detected — inspect ml_service.py::_compute_decision manually.")
    return 0


def check_code_health() -> tuple[int, int]:
    section("4. ARCHITECTURE & CODE HEALTH (Monoliths & Silent Exceptions)")
    monoliths: list[tuple[int, str]] = []
    silent_passes: list[str] = []
    compile_errors: list[tuple[str, str]] = []

    skip_parts = {"node_modules", ".next", ".git", "__pycache__", ".venv", "depi project"}
    for folder in ["apps/backend/app", "apps/frontend/src", "modules/ml_dl/src", "modules/ml_dl/services", "modules/cv/step_01_detection_of_football", "modules/cv/step_02_tracking_and_reid", "modules/cv/step_03_pitch_homography_and_calibration", "modules/cv/step_05_chunked_video_orchestration", "modules/cv/step_04_event_extraction_and_41_features/pitch_replay/scouting_features", "modules/agent_rag/step_01_llm_provider_routing", "modules/agent_rag/step_02_tool_calling_and_agent_loop", "modules/agent_rag/step_03_local_rag_engine", "modules/agent_rag/step_04_live_web_scouting_and_grounding", "pipeline"]:
        base = ROOT / folder
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix not in (".py", ".ts", ".tsx"):
                continue
            if any(part in skip_parts for part in p.parts):
                continue
            rel = p.relative_to(ROOT).as_posix()
            lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
            if len(lines) >= 700:
                monoliths.append((len(lines), rel))
            if p.suffix == ".py":
                try:
                    py_compile.compile(str(p), doraise=True)
                except Exception as exc:
                    compile_errors.append((rel, str(exc)))
                for i, l in enumerate(lines, 1):
                    if re.match(r"^except\s*(Exception)?\s*:", l.strip()):
                        nxt = lines[i].strip() if i < len(lines) else ""
                        if nxt == "pass":
                            silent_passes.append(rel)

    print(f"  Python compile errors : {len(compile_errors)}")
    for rel, err in compile_errors:
        print(f"    [FAIL] {rel}: {err}")

    print(f"  Monolith files (>=700): {len(monoliths)}")
    for n, rel in sorted(monoliths, reverse=True):
        print(f"    [DEBT] {n:5d} lines | {rel}")

    print(f"  Silent `except: pass` : {len(silent_passes)}")
    for rel, cnt in Counter(silent_passes).most_common(10):
        print(f"    [DEBT] {cnt}x | {rel}")

    return len(compile_errors), len(silent_passes)


def check_md_links() -> int:
    section("5. DOCUMENTATION LINK INTEGRITY (README + ARCHITECTURE GUIDE)")
    broken = []
    for name in ["README.md", "ARCHITECTURE_AND_DEBUG_GUIDE.md"]:
        doc = ROOT / name
        if not doc.is_file():
            continue
        txt = doc.read_text(encoding="utf-8", errors="ignore")
        for m in re.findall(r"\]\(([^)]+)\)", txt):
            if m.startswith(("http://", "https://", "#", "mailto:", "file://")):
                continue
            cand = (doc.parent / urllib.parse.unquote(m.split("#")[0])).resolve()
            if not cand.exists():
                broken.append((name, m))
    if broken:
        for doc_n, link in broken:
            print(f"  [FAIL] {doc_n} -> {link}")
    else:
        print("  [OK]   0 broken relative links in root docs.")
    return len(broken)


def main() -> None:
    missing = check_artifacts()
    collisions = check_name_collisions()
    conf_bug = check_confidence_curve()
    comp_errs, silent_cnt = check_code_health()
    broken_links = check_md_links()

    section("SUMMARY")
    print(f"  Missing core files     : {missing}")
    print(f"  Python compile errors  : {comp_errs}")
    print(f"  Broken root doc links  : {broken_links}")
    print(f"  BUG-001 collisions     : {collisions} (fix in apps/backend/app/services/repository/search.py:find_best_by_name)")
    print(f"  BUG-002 conf inversion : {'DETECTED' if conf_bug else 'OK'} (fix in modules/ml_dl/services/ml/decision.py:_compute_decision)")
    print(f"  DEBT-001 except:pass   : {silent_cnt} (replace with logger.debug)")
    print("\n  See ARCHITECTURE_AND_DEBUG_GUIDE.md for the full fault-localization map.")


if __name__ == "__main__":
    main()
