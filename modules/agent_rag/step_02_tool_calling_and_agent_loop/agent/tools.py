"""Allowlisted scouting tool implementations (search, profile, twins, compare, XI, RAG, live web, squad fit)."""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from backend.app.schemas.api import (
    ComparePlayerEntry,
    ComparePlayersResponse,
    DatasetPoolKind,
    PlayerSummary,
    StyleTwinItem,
)
from backend.app.services.csv_repository import PlayerCSVRepository, normalize_text
from modules.agent_rag.services.espn_soccer import fetch_espn_player_stats, fetch_live_market_value_and_bio
from backend.app.services.gemini_lookup import GroundedPlayerStats, _grounded_to_ml_vector, _infer_league_power
from backend.app.services.ml_service import MLScoutingService
from backend.app.services.scouting_extras import build_budget_xi
from modules.agent_rag.services.scouting_rag import ScoutingRAGIndex
from .nlp_utils import _normalize_arabic_player_alias
from .prompts import COMPARE_METRICS

logger = logging.getLogger(__name__)


def build_player_comparison(
    player_ids: list[int],
    *,
    report_builder: Callable[[int], Any],
) -> ComparePlayersResponse:
    entries: list[ComparePlayerEntry] = []
    for pid in player_ids[:4]:
        rep = report_builder(int(pid))
        p = rep.player
        m = rep.models
        ex = rep.extras
        stats_clean: dict[str, Optional[float]] = {}
        for mk in COMPARE_METRICS:
            k = mk["key"]
            v = p.rating if k == "rating" else rep.current_season_stats.get(k)
            stats_clean[k] = round(float(v), 2) if isinstance(v, (int, float)) else None
        entries.append(
            ComparePlayerEntry(
                player=p,
                primary_role=(m.tactical_role.primary_role if m else p.position),
                secondary_role=(m.tactical_role.secondary_role if m else None),
                x_rating=(m.u23_breakout.x_rating if m else None),
                breakout_prob_pct=(m.u23_breakout.breakout_prob_pct if m else None),
                decision_score=(m.decision.decision_score if m else None),
                recommendation=(m.decision.recommendation if m else None),
                stats=stats_clean,
                percentiles=rep.cohort_percentiles,
                value_verdict=(ex.value_model.verdict if ex else None),
            )
        )

    notes: list[str] = []
    if len(entries) >= 2:
        by_dec = [e for e in entries if e.decision_score is not None]
        if by_dec:
            best = max(by_dec, key=lambda x: x.decision_score or 0.0)
            notes.append(f"Highest Decision Score: {best.player.name} ({best.decision_score:.1f}/100, {best.recommendation}).")
        by_xr = [e for e in entries if e.x_rating is not None]
        if by_xr:
            best_xr = max(by_xr, key=lambda x: x.x_rating or 0.0)
            notes.append(f"Highest Model 3 xRating: {best_xr.player.name} ({best_xr.x_rating:.2f}).")
        by_mv = [e for e in entries if e.player.market_value_eur and e.player.market_value_eur > 0]
        if len(by_mv) >= 2:
            cheapest = min(by_mv, key=lambda x: x.player.market_value_eur or 1e12)
            notes.append(
                f"Lowest Market Valuation: {cheapest.player.name} (€{cheapest.player.market_value_eur/1e6:.2f}M)."  # type: ignore[operator]
            )
    return ComparePlayersResponse(players=entries, metric_keys=COMPARE_METRICS, summary_notes=notes)


def _execute_tool(
    name: str,
    args: dict[str, Any],
    *,
    repo: PlayerCSVRepository,
    ml: MLScoutingService,
    rag: ScoutingRAGIndex,
    report_builder: Callable[[int], Any],
    collected_players: list[PlayerSummary],
    collected_similar: list[StyleTwinItem],
    collected_comparison: list[ComparePlayersResponse],
    collected_rag: list[str],
    active_player_id: Optional[int],
) -> tuple[str, dict[str, Any]]:
    """Run an allowlisted agent tool safely and return (human_summary, json_payload)."""
    if name == "find_similar_players":
        pid = args.get("player_id")
        pname = args.get("player_name")
        if not pid and not pname and active_player_id:
            pid = active_player_id
        if pname:
            pname = _normalize_arabic_player_alias(str(pname))
        ref = repo.resolve_player(player_id=pid, player_name=pname, dataset="all")
        if ref is None:
            return f"Player not found: {pname or pid}", {"error": f"Reference player '{pname or pid}' not found in API Football or NextGen datasets."}
        if not ref.ml_supported:
            return f"{ref.name} is a goalkeeper (outside outfield ML models).", {"error": f"{ref.name} is a GK; outfield Model 2 covers DEF/MID/FWD."}

        rep = report_builder(ref.player_id)
        max_val_eur = float(args["max_value_m"]) * 1_000_000.0 if args.get("max_value_m") is not None else None
        dataset = str(args.get("dataset") or "all")
        if dataset not in ("all", "api_football", "nextgen"):
            dataset = "all"

        items, ref_role, checked = ml.find_similar_players(
            rep.ml_feature_vector_41,
            repo=repo,
            exclude_name=ref.name,
            exclude_player_id=ref.player_id,
            dataset=dataset,
            league=args.get("league"),
            country=args.get("country"),
            position_group=args.get("position_group"),
            tactical_role=args.get("tactical_role"),
            min_age=args.get("min_age"),
            max_age=args.get("max_age"),
            max_value_eur=max_val_eur,
            min_minutes=int(args.get("min_minutes") or 0),
            same_position_only=bool(args.get("same_position_only", True)),
            limit=min(15, max(1, int(args.get("limit") or 8))),
        )
        # If strict same_position + min_minutes returned 0, relax min_minutes once automatically
        if not items and int(args.get("min_minutes") or 0) > 0:
            items, ref_role, checked = ml.find_similar_players(
                rep.ml_feature_vector_41,
                repo=repo,
                exclude_name=ref.name,
                exclude_player_id=ref.player_id,
                dataset=dataset,
                league=args.get("league"),
                country=args.get("country"),
                position_group=args.get("position_group"),
                tactical_role=args.get("tactical_role"),
                min_age=args.get("min_age"),
                max_age=args.get("max_age"),
                max_value_eur=max_val_eur,
                min_minutes=0,
                same_position_only=bool(args.get("same_position_only", True)),
                limit=min(15, max(1, int(args.get("limit") or 8))),
            )
        collected_similar.extend(items[:8])
        for it in items[:6]:
            s = repo.get_summary(it.player_id)
            if s is not None:
                collected_players.append(s)
        summary = f"Found {len(items)} style twins for {ref.name} ({ref_role}) across {checked:,} candidates."
        return summary, {
            "reference_player": {
                "player_id": ref.player_id,
                "name": ref.name,
                "team": ref.team,
                "league": ref.league,
                "position_group": ref.ml_position_group,
                "primary_role": ref_role,
                "age": ref.age,
                "rating": ref.rating,
            },
            "candidates_checked": checked,
            "matches": [
                {
                    "player_id": it.player_id,
                    "name": it.player_name,
                    "age": it.player_age,
                    "team": it.teams_played,
                    "league": it.league_name_clean,
                    "country": it.country,
                    "role": it.primary_tactical_role,
                    "similarity_pct": it.cosine_similarity_score,
                    "rating": it.games_rating,
                    "minutes": it.minutes,
                    "goals_p90": it.goals_p90,
                    "assists_p90": it.assists_p90,
                    "market_value_m": round(it.market_value_eur / 1e6, 2) if it.market_value_eur else None,
                    "dataset": it.dataset_source,
                }
                for it in items
            ],
        }

    if name == "search_players":
        raw_ds = str(args.get("dataset") or "all")
        max_val_eur = float(args["max_value_m"]) * 1_000_000.0 if args.get("max_value_m") is not None else None
        q_str = _normalize_arabic_player_alias(str(args.get("q") or "")).strip()
        limit_n = min(15, max(1, int(args.get("limit") or 8)))
        # When searching by player name, ALWAYS prioritize exact name relevance and include 0-min players across BOTH pools!
        effective_sort = "relevance" if q_str else str(args.get("sort_by") or "rating")
        effective_min_mins = 0 if q_str else int(args.get("min_minutes") or 0)

        def _run_pool(pool: DatasetPoolKind):
            return repo.search(
                q=q_str,
                dataset=pool,
                league=args.get("league"),
                country=args.get("country"),
                position_group=args.get("position_group"),
                tactical_role=args.get("tactical_role"),
                min_age=args.get("min_age"),
                max_age=args.get("max_age"),
                max_value_eur=max_val_eur,
                min_minutes=effective_min_mins,
                min_rating=args.get("min_rating"),
                sort_by=effective_sort,
                page=1,
                page_size=limit_n,
            )

        merged_items: list[PlayerSummary] = []
        total_matches = 0
        ds_label = raw_ds

        if raw_ds == "all" or q_str:
            r_ng = _run_pool("nextgen")
            r_af = _run_pool("api_football")
            total_matches = r_ng.total + r_af.total
            ds_label = "all (API FB + NextGen)"
            q_norm = normalize_text(q_str) if q_str else ""

            def _name_rank(p: PlayerSummary) -> tuple[int, float]:
                pn = normalize_text(p.name)
                if q_norm:
                    if pn == q_norm:
                        tier = 0
                    elif pn.startswith(q_norm + " ") or pn.startswith(q_norm):
                        tier = 1
                    elif q_norm in pn.split():
                        tier = 2
                    else:
                        tier = 3
                else:
                    tier = 2
                return (tier, -(p.rating or 0.0))

            seen_keys: set[tuple[str, str]] = set()
            combined = list(r_af.items) + list(r_ng.items)
            combined.sort(key=_name_rank)
            for p in combined:
                k = (normalize_text(p.name), normalize_text(p.team))
                if k in seen_keys:
                    continue
                seen_keys.add(k)
                merged_items.append(p)
                if len(merged_items) >= limit_n:
                    break
        else:
            ds_one: DatasetPoolKind = "api_football" if raw_ds == "api_football" else "nextgen"
            res = _run_pool(ds_one)
            if res.total == 0:
                alt_ds: DatasetPoolKind = "nextgen" if ds_one == "api_football" else "api_football"
                alt = _run_pool(alt_ds)
                if alt.total > 0:
                    res = alt
                    ds_one = alt_ds
            merged_items = list(res.items[:limit_n])
            total_matches = res.total
            ds_label = ds_one

        # Only push cards into collected_players if q_str matched or explicit filters were given
        if merged_items and (q_str or args.get("league") or args.get("country") or args.get("position_group") or args.get("max_age") or max_val_eur):
            if q_str:
                collected_players[:] = merged_items[:6] + [x for x in collected_players if x.player_id not in {m.player_id for m in merged_items[:6]}]
            else:
                collected_players.extend(merged_items[:6])

        summary = f"Searched {ds_label} for '{q_str or '*'}': {total_matches:,} matches (showing top {len(merged_items)})."
        return summary, {
            "dataset": ds_label,
            "query": q_str,
            "total": total_matches,
            "players": [
                {
                    "player_id": p.player_id,
                    "name": p.name,
                    "age": p.age,
                    "team": p.team,
                    "league": p.league,
                    "country": p.country,
                    "position": p.position,
                    "rating": p.rating,
                    "minutes": p.minutes,
                    "goals_p90": p.goals_p90,
                    "assists_p90": p.assists_p90,
                    "chances_created_p90": p.chances_created_p90,
                    "tackles_p90": p.tackles_p90,
                    "market_value_m": round(p.market_value_eur / 1e6, 2) if p.market_value_eur else None,
                }
                for p in merged_items
            ],
        }

    if name == "get_player_profile":
        pid = args.get("player_id")
        pname = _normalize_arabic_player_alias(str(args.get("player_name") or "")) if args.get("player_name") else None
        if not pid and not pname and active_player_id:
            pid = active_player_id
        p = repo.resolve_player(player_id=pid, player_name=pname, dataset=str(args.get("dataset") or "all"))
        if p is None:
            return f"Player not found: {pname or pid}", {"error": f"Player '{pname or pid}' not found in local datasets."}
        rep = report_builder(p.player_id)
        collected_players.append(rep.player)
        m = rep.models
        ex = rep.extras
        summary = f"Loaded full ML scouting report for {rep.player.name} ({rep.player.team})."
        return summary, {
            "player_id": rep.player.player_id,
            "name": rep.player.name,
            "age": rep.player.age,
            "team": rep.player.team,
            "league": rep.player.league,
            "country": rep.player.country,
            "position": rep.player.position,
            "market_value_m": round(rep.player.market_value_eur / 1e6, 2) if rep.player.market_value_eur else None,
            "rating": rep.player.rating,
            "minutes": rep.player.minutes,
            "stats": rep.current_season_stats,
            "tactical_role": m.tactical_role.model_dump() if m else None,
            "u23_breakout": m.u23_breakout.model_dump() if m else None,
            "decision": m.decision.model_dump() if m else None,
            "top_twins": [
                {"name": t.player_name, "team": t.teams_played, "league": t.league_name_clean, "similarity_pct": t.cosine_similarity_score}
                for t in (m.style_matching.tactical_twins[:5] if m else [])
            ],
            "value_verdict": ex.value_model.model_dump() if ex else None,
            "strengths": [s.model_dump() for s in (ex.strengths[:4] if ex else [])],
            "weaknesses": [w.model_dump() for w in (ex.weaknesses[:3] if ex else [])],
        }

    if name == "compare_players":
        ids: list[int] = [int(i) for i in (args.get("player_ids") or [])]
        for nm in (args.get("player_names") or []):
            p = repo.resolve_player(player_name=_normalize_arabic_player_alias(str(nm)), dataset="all")
            if p is not None and p.player_id not in ids:
                ids.append(p.player_id)
        if len(ids) < 2 and active_player_id and active_player_id not in ids:
            ids.insert(0, active_player_id)
        if len(ids) < 2:
            return "Need at least 2 valid players to compare.", {"error": "Could not resolve at least 2 players to compare."}
        comp = build_player_comparison(ids[:4], report_builder=report_builder)
        collected_comparison.append(comp)
        for e in comp.players:
            collected_players.append(e.player)
        names_str = " vs ".join(e.player.name for e in comp.players)
        return f"Compared {names_str}.", comp.model_dump()

    if name == "build_budget_xi":
        formation = str(args.get("formation") or "4-3-3")
        budget_m = float(args.get("budget_m") or 50.0)
        max_age = int(args.get("max_age") or 25)
        xi = build_budget_xi(
            repo,
            formation=formation,
            budget_eur=budget_m * 1_000_000.0,
            max_age=max_age,
            league=args.get("league"),
            country=args.get("country"),
        )
        for s in xi.slots[:6]:
            collected_players.append(s.player)
        summary = f"Built {xi.formation} Budget XI (€{xi.total_spent_eur/1e6:.1f}M / €{budget_m:.0f}M, avg rating {xi.avg_rating:.2f})."
        return summary, {
            "formation": xi.formation,
            "max_age": xi.max_age,
            "budget_m": round(xi.budget_eur / 1e6, 2),
            "spent_m": round(xi.total_spent_eur / 1e6, 2),
            "avg_rating": xi.avg_rating,
            "slots": [
                {
                    "slot": s.slot,
                    "player_id": s.player.player_id,
                    "name": s.player.name,
                    "age": s.player.age,
                    "team": s.player.team,
                    "league": s.player.league,
                    "rating": s.player.rating,
                    "market_value_m": round((s.player.market_value_eur or 0) / 1e6, 2),
                }
                for s in xi.slots
            ],
        }

    if name == "rag_scouting_search":
        q = str(args.get("query") or "")
        top_k = min(8, max(2, int(args.get("top_k") or 5)))
        docs = rag.search_knowledge(q, top_k=min(4, top_k))
        players = rag.search_players_semantic(q, top_k=top_k)
        for d in docs:
            if d["source"] not in collected_rag:
                collected_rag.append(d["source"])
        summary = f"Retrieved {len(docs)} knowledge chunks and {len(players)} player profiles from local RAG."
        return summary, {"knowledge": docs, "players": players}

    if name == "web_scout_player":
        pname = _normalize_arabic_player_alias(str(args.get("player_name") or "")).strip()
        if not pname and active_player_id is not None:
            ap = repo.resolve_player(player_id=active_player_id, dataset="all")
            if ap is not None:
                pname = ap.name
        if not pname:
            return "Please specify a player name to scout online.", {"found": False, "error": "player_name is required"}

        club_hint = args.get("club_hint")
        pos_override = args.get("position_override")

        # 1. Cross-check local API Football (2024 baseline) & NextGen (2025/26 market value)
        local_af = repo.resolve_player(player_name=pname, dataset="api_football")
        local_ng = repo.resolve_player(player_name=pname, dataset="nextgen")

        # 2. Fetch live ESPN Soccer stats + live Market Value (Transfermarkt/DDG) & Wikipedia Bio in parallel
        from concurrent.futures import ThreadPoolExecutor

        espn_raw: Optional[dict[str, Any]] = None
        web_extras: dict[str, Any] = {}
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_espn = ex.submit(fetch_espn_player_stats, pname, club_hint)
            f_web = ex.submit(fetch_live_market_value_and_bio, pname, club_hint)
            try:
                espn_raw = f_espn.result(timeout=14)
            except Exception as exc:
                logger.debug("web_scout_player ESPN error: %s", exc)
            try:
                web_extras = f_web.result(timeout=14) or {}
            except Exception as exc:
                logger.debug("web_scout_player web extras error: %s", exc)

        sources: list[dict[str, str]] = []
        if espn_raw and isinstance(espn_raw.get("citation"), dict):
            sources.append(espn_raw["citation"])
        for src in web_extras.get("sources") or []:
            if isinstance(src, dict) and src.get("url") and all(s.get("url") != src["url"] for s in sources):
                sources.append(src)

        structured = (espn_raw or {}).get("structured") if isinstance(espn_raw, dict) else None
        mv_eur = web_extras.get("market_value_eur")
        mv_source = "live_web_transfermarkt" if mv_eur else None
        if mv_eur is None and local_ng is not None and local_ng.market_value_eur:
            mv_eur = float(local_ng.market_value_eur)
            mv_source = "nextgen_2025_26"
        mv_display = (
            f"€{mv_eur / 1_000_000.0:.2f}M"
            if (mv_eur and mv_eur >= 1_000_000)
            else (f"€{mv_eur / 1_000.0:.0f}K" if mv_eur else None)
        )

        # Track 2024 API Football historical baseline vs Live Now!
        historical_2024: Optional[dict[str, Any]] = None
        if local_af is not None:
            historical_2024 = {
                "player_id": local_af.player_id,
                "name": local_af.name,
                "club_2024": local_af.team,
                "league_2024": local_af.league,
                "age_2024": local_af.age,
                "rating_2024": local_af.rating,
                "goals_p90_2024": local_af.goals_p90,
                "assists_p90_2024": local_af.assists_p90,
            }
            collected_players.append(local_af)
        elif local_ng is not None:
            collected_players.append(local_ng)

        if structured and structured.get("minutes") and float(structured["minutes"]) > 0:
            # Build exact 41-column ML vector & run all 3 production ML/DL models LIVE!
            parsed = GroundedPlayerStats.model_validate(structured)
            pos_final = pos_override or parsed.position_group or (local_af.ml_position_group if local_af else None) or (local_ng.ml_position_group if local_ng else None) or "MID"
            ml_row_41, raw_display, prov, usage_cols = _grounded_to_ml_vector(parsed, position_override=pos_final)  # type: ignore[arg-type]
            observed_41 = {k: v for k, v in ml_row_41.items() if v is not None}
            observed_count = len(observed_41)
            lp = _infer_league_power(parsed.league, parsed.country_code)

            models_summary: dict[str, Any] = {}
            try:
                m_out = ml.predict_all(
                    ml_row_41,
                    player_name=parsed.canonical_name or pname,
                    age=float(parsed.age or (local_ng.age if local_ng and local_ng.age else 22.0)),
                    league_power_rating=lp,
                    usage_cols=usage_cols,
                    sample_minutes=float(parsed.minutes or 0.0),
                    is_video_sample=False,
                )
                models_summary = {
                    "tactical_role": {
                        "primary_role": m_out.tactical_role.primary_role,
                        "secondary_role": m_out.tactical_role.secondary_role,
                        "confidence_pct": round(float(m_out.tactical_role.primary_prob_pct), 1),
                    },
                    "style_twins": [
                        {
                            "name": tw.player_name,
                            "team": tw.teams_played,
                            "league": tw.league_name_clean,
                            "similarity_pct": round(float(tw.cosine_similarity_score), 1),
                            "role": tw.primary_tactical_role,
                        }
                        for tw in (m_out.style_matching.tactical_twins or [])[:5]
                    ],
                    "u23_breakout": {
                        "x_rating": round(float(m_out.u23_breakout.x_rating), 2),
                        "breakout_prob_pct": round(float(m_out.u23_breakout.breakout_prob_pct), 1),
                        "elite_cutoff": round(float(m_out.u23_breakout.senior_q80_cutoff), 3),
                        "cohort_note": m_out.u23_breakout.cohort_note,
                    },
                    "decision": {
                        "decision_score": round(float(m_out.decision.decision_score), 1),
                        "recommendation": m_out.decision.recommendation,
                        "sample_confidence_pct": round(float(m_out.decision.sample_confidence_pct), 1),
                    },
                }
            except Exception as ml_exc:
                logger.warning("Live web ML inference failed for %s: %s", pname, ml_exc)

            canonical = parsed.canonical_name or pname
            club_now = parsed.team or "Unknown"
            league_now = parsed.league or "Unknown"
            summary = (
                f"Live web scout for {canonical}: {club_now} ({league_now}, {parsed.season}), "
                f"Market Value {mv_display or 'unlisted'}, {observed_count}/41 ML features observed, 3 ML models executed."
            )
            return summary, {
                "found": True,
                "canonical_name": canonical,
                "current_club": club_now,
                "current_league": league_now,
                "season": parsed.season,
                "age": parsed.age,
                "position": parsed.position,
                "position_group": pos_final,
                "height_cm": parsed.height_cm,
                "weight_kg": parsed.weight_kg,
                "market_value_eur": mv_eur,
                "market_value_display": mv_display,
                "market_value_source": mv_source,
                "wiki_summary": web_extras.get("wiki_summary"),
                "live_season_totals": {
                    "appearances": parsed.appearances,
                    "minutes": parsed.minutes,
                    "goals": parsed.goals_total,
                    "assists": parsed.assists_total,
                    "shots": parsed.shots_total,
                    "shots_on_target": parsed.shots_on_target_total,
                    "key_passes": parsed.key_passes_total,
                    "passes": parsed.passes_total,
                    "tackles": parsed.tackles_total,
                    "interceptions": parsed.interceptions_total,
                    "duels_total": parsed.duels_total,
                    "duels_won": parsed.duels_won_total,
                    "yellow_cards": parsed.yellow_cards_total,
                },
                "live_per90": raw_display,
                "observed_features_count": observed_count,
                "total_ml_features": 41,
                "ml_features_41": ml_row_41 if args.get("include_all_41_features", True) else observed_41,
                "ml_models": models_summary,
                "historical_api_fb_2024": historical_2024,
                "sources": sources,
            }

        # Fallback: Wikipedia/Transfermarkt bio & value found even if ESPN lacked season match totals
        if web_extras.get("wiki_summary") or mv_eur:
            summary = f"Found live web bio & market value ({mv_display or 'unlisted'}) for {pname}, though live ESPN match totals were unavailable."
            return summary, {
                "found": True,
                "partial_bio_only": True,
                "canonical_name": web_extras.get("wiki_title") or pname,
                "market_value_eur": mv_eur,
                "market_value_display": mv_display,
                "market_value_source": mv_source,
                "wiki_summary": web_extras.get("wiki_summary"),
                "historical_api_fb_2024": historical_2024,
                "sources": sources,
                "note": "Current-season granular match totals were not indexed on ESPN; showing verified live bio, market value, and 2024 baseline if available.",
            }

        return f"No live web stats found for {pname}.", {"found": False, "note": f"Could not verify live online data for {pname}.", "historical_api_fb_2024": historical_2024}

    if name == "evaluate_squad_fit":
        pname = _normalize_arabic_player_alias(str(args.get("player_name") or "")).strip()
        pid = args.get("player_id")
        formation = str(args.get("formation") or "4-3-3")
        team_style = str(args.get("team_style") or "balanced").strip()
        budget_m = float(args["budget_m"]) if args.get("budget_m") is not None else None
        use_live_web = bool(args.get("use_live_web", False))

        # Resolve local player if present
        p_local = repo.resolve_player(player_id=pid, player_name=pname or None, dataset="all")
        if p_local is None and not pname and active_player_id is not None:
            p_local = repo.resolve_player(player_id=active_player_id, dataset="all")
            if p_local is not None:
                pname = p_local.name

        web_payload: Optional[dict[str, Any]] = args.get("_precomputed_web") if isinstance(args.get("_precomputed_web"), dict) else None
        if web_payload is None and (use_live_web or p_local is None):
            _, web_payload = _execute_tool(
                "web_scout_player",
                {"player_name": pname or (p_local.name if p_local else ""), "include_all_41_features": False},
                repo=repo,
                ml=ml,
                rag=rag,
                report_builder=report_builder,
                collected_players=collected_players,
                collected_similar=collected_similar,
                collected_comparison=collected_comparison,
                collected_rag=collected_rag,
                active_player_id=active_player_id,
            )

        # Pull metrics either from live web ML inference or local full report
        role_name = "Unknown"
        sec_role = None
        x_rating: Optional[float] = None
        breakout_pct: Optional[float] = None
        decision_score: Optional[float] = None
        recommendation = "Monitor"
        mv_eur: Optional[float] = None
        age_val: Optional[float] = None
        club_val = "Unknown"
        league_val = "Unknown"
        twins_alt: list[dict[str, Any]] = []
        sources_fit: list[dict[str, str]] = []
        display_name = pname

        if web_payload and web_payload.get("found") and web_payload.get("ml_models"):
            m = web_payload["ml_models"]
            display_name = web_payload.get("canonical_name") or pname
            club_val = web_payload.get("current_club") or "Unknown"
            league_val = web_payload.get("current_league") or "Unknown"
            age_val = web_payload.get("age")
            mv_eur = web_payload.get("market_value_eur")
            role_name = (m.get("tactical_role") or {}).get("primary_role", "Unknown")
            sec_role = (m.get("tactical_role") or {}).get("secondary_role")
            x_rating = (m.get("u23_breakout") or {}).get("x_rating")
            breakout_pct = (m.get("u23_breakout") or {}).get("breakout_prob_pct")
            decision_score = (m.get("decision") or {}).get("decision_score")
            recommendation = (m.get("decision") or {}).get("recommendation") or "Monitor"
            twins_alt = m.get("style_twins") or []
            sources_fit = web_payload.get("sources") or []
        elif p_local is not None:
            rep = report_builder(p_local.player_id)
            collected_players.append(rep.player)
            display_name = rep.player.name
            club_val = rep.player.team
            league_val = rep.player.league
            age_val = rep.player.age
            mv_eur = rep.player.market_value_eur
            if web_payload and web_payload.get("market_value_eur"):
                mv_eur = web_payload["market_value_eur"]
                sources_fit = web_payload.get("sources") or []
            if rep.models:
                role_name = rep.models.tactical_role.primary_role
                sec_role = rep.models.tactical_role.secondary_role
                x_rating = rep.models.u23_breakout.x_rating
                breakout_pct = rep.models.u23_breakout.breakout_prob_pct
                decision_score = rep.models.decision.decision_score
                recommendation = rep.models.decision.recommendation
                twins_alt = [
                    {
                        "name": t.player_name,
                        "team": t.teams_played,
                        "league": t.league_name_clean,
                        "similarity_pct": round(float(t.cosine_similarity_score), 1),
                    }
                    for t in (rep.models.style_matching.tactical_twins or [])[:4]
                ]
        else:
            return f"Could not evaluate squad fit for '{pname}' — not found locally or online.", {"found": False}

        # Map exact 11-role taxonomy -> ideal slot inside formation
        role_slot_map = {
            "Poacher_Finisher": {"4-3-3": "ST (Central Striker)", "4-2-3-1": "ST (Lone #9)", "3-5-2": "ST (Strike Pair)", "3-4-3": "ST", "4-4-2": "ST"},
            "Target_Man": {"4-3-3": "ST (Focal #9)", "4-2-3-1": "ST (Hold-Up #9)", "3-5-2": "ST (Target #9)", "3-4-3": "ST", "4-4-2": "ST"},
            "Deep_Lying_Forward": {"4-3-3": "False 9 / ST", "4-2-3-1": "ST / #10 Link", "3-5-2": "Second Striker", "3-4-3": "False 9", "4-4-2": "Second Striker"},
            "Wide_Forward_Dribbler": {"4-3-3": "RW / LW (Inverted Winger)", "4-2-3-1": "RAM / LAM (Wide Forward)", "3-5-2": "Needs Wing-Back conversion (Caution)", "3-4-3": "RW / LW (Inside Forward)", "4-4-2": "RM / LM"},
            "Advanced_Playmaker_10": {"4-3-3": "Attacking #8 / Half-Space RCM", "4-2-3-1": "CAM (#10 — Ideal Fit!)", "3-5-2": "CAM / #10 behind 2 STs", "3-4-3": "Inside 10 / Inverted Winger", "4-4-2": "Needs #10 pocket (Caution)"},
            "Box_to_Box": {"4-3-3": "RCM / LCM (#8 — Ideal Fit!)", "4-2-3-1": "Double Pivot #8", "3-5-2": "RCM / LCM (#8 — Ideal Fit!)", "3-4-3": "CM Pivot", "4-4-2": "CM"},
            "Deep_Lying_Regista": {"4-3-3": "CDM (#6 Regista — Ideal Fit!)", "4-2-3-1": "Deep Pivot #6", "3-5-2": "CDM (#6 — Ideal Fit!)", "3-4-3": "CM Pivot", "4-4-2": "Deep CM"},
            "Ball_Winning_Destroyer": {"4-3-3": "CDM (#6 Anchor — Ideal Fit!)", "4-2-3-1": "Destroyer Pivot #6", "3-5-2": "CDM (#6)", "3-4-3": "Holding CM", "4-4-2": "Defensive CM"},
            "Attacking_Fullback_Wingback": {"4-3-3": "RB / LB (Overlapping Fullback)", "4-2-3-1": "RB / LB", "3-5-2": "RWB / LWB (Ideal Fit!)", "3-4-3": "RWB / LWB (Ideal Fit!)", "4-4-2": "RB / LB"},
            "Ball_Playing_Defender": {"4-3-3": "LCB / RCB (Build-up CB)", "4-2-3-1": "LCB / RCB", "3-5-2": "Central / Wide CB (Ideal Fit!)", "3-4-3": "Wide CB", "4-4-2": "CB"},
            "Stopper_Defender": {"4-3-3": "RCB / LCB (Duel Stopper)", "4-2-3-1": "CB", "3-5-2": "Central CB", "3-4-3": "Central CB", "4-4-2": "CB"},
        }
        ideal_slot = (role_slot_map.get(role_name) or {}).get(formation, role_name.replace("_", " "))

        strengths: list[str] = []
        risks: list[str] = []
        if decision_score is not None and decision_score >= 68:
            strengths.append(f"High Partnership Decision Score ({decision_score:.1f}/100 — {recommendation}).")
        elif decision_score is not None and decision_score < 50:
            risks.append(f"Modest Decision Score ({decision_score:.1f}/100) — needs deeper video/match verification.")
        if x_rating is not None and x_rating >= 7.05:
            strengths.append(f"Elite Model 3 xRating ({x_rating:.2f}), beating Senior 80th-percentile quality threshold.")
        elif x_rating is not None and x_rating < 6.75:
            risks.append(f"Below-elite Model 3 xRating ({x_rating:.2f}) — better suited as depth/rotation than instant starter.")
        if breakout_pct is not None and breakout_pct >= 60:
            strengths.append(f"Strong U23 Breakout Probability ({breakout_pct:.1f}%) — high resale & ceiling upside.")
        if "Caution" in ideal_slot:
            risks.append(f"Natural role ({role_name.replace('_', ' ')}) is not a native fit for {formation} without tactical adjustment.")
        else:
            strengths.append(f"Natural tactical fit at {ideal_slot} inside a {formation} setup.")

        budget_ok: Optional[bool] = None
        if budget_m is not None and mv_eur is not None:
            mv_m = mv_eur / 1_000_000.0
            budget_ok = mv_m <= budget_m
            if budget_ok:
                strengths.append(f"Fits budget cleanly (€{mv_m:.2f}M ≤ €{budget_m:.1f}M).")
            else:
                risks.append(f"Exceeds budget (€{mv_m:.2f}M > €{budget_m:.1f}M) — consider cheaper Model 2 Style Twins.")

        # Final Coach Verdict
        if budget_ok is False:
            verdict = "TOO EXPENSIVE — Sign a Model 2 Style Twin Instead"
        elif (decision_score or 0) >= 65 and "Caution" not in ideal_slot:
            verdict = "YES — Strong Tactical & Squad Fit"
        elif (decision_score or 0) >= 52:
            verdict = "CONDITIONAL — Good Rotation / System-Dependent Fit"
        else:
            verdict = "PASS / MONITOR — Needs Further Verification"

        summary = f"Squad fit verdict for {display_name} in {formation}: {verdict} (Slot: {ideal_slot})."
        return summary, {
            "found": True,
            "player": display_name,
            "current_club": club_val,
            "current_league": league_val,
            "age": age_val,
            "market_value_m": round(mv_eur / 1_000_000.0, 2) if mv_eur else None,
            "formation": formation,
            "team_style": team_style,
            "verdict": verdict,
            "recommended_slot": ideal_slot,
            "primary_role": role_name.replace("_", " "),
            "secondary_role": sec_role.replace("_", " ") if sec_role else None,
            "x_rating": x_rating,
            "breakout_prob_pct": breakout_pct,
            "decision_score": decision_score,
            "budget_ok": budget_ok,
            "strengths": strengths,
            "risks": risks,
            "alternative_twins": twins_alt,
            "sources": sources_fit,
        }

    if name == "get_video_attack_chains":
        import json as _json
        from backend.app.core.config import settings as _settings

        jobs_dir = _settings.jobs_dir
        req_jid = str(args.get("job_id") or "").strip()
        target_report = None
        if req_jid:
            cand_r = jobs_dir / req_jid / "report.json"
            if cand_r.is_file():
                target_report = cand_r
        elif jobs_dir.is_dir():
            reports = [p / "report.json" for p in jobs_dir.iterdir() if p.is_dir() and (p / "report.json").is_file()]
            reports.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            for rp in reports:
                try:
                    data_chk = _json.loads(rp.read_text(encoding="utf-8"))
                    if (data_chk.get("tactical_summary") or {}).get("pass_chains"):
                        target_report = rp
                        break
                except Exception:
                    continue
            if target_report is None and reports:
                target_report = reports[0]

        if target_report is None:
            return "No completed video analysis reports found.", {"found": False, "error": "No completed video job found."}

        rep_data = _json.loads(target_report.read_text(encoding="utf-8"))
        ts = rep_data.get("tactical_summary") or {}
        job_info = rep_data.get("job") or {}
        tel = rep_data.get("telemetry") or {}
        chains = ts.get("pass_chains") or []
        longest = max(chains, key=lambda c: (int(c.get("passes_count", 0)), float(c.get("total_distance_m", 0.0)))) if chains else None
        summary_msg = (
            f"Loaded {len(chains)} pass chain(s) from job {job_info.get('job_id')} "
            f"({job_info.get('video_filename')}). Longest: {longest['passes_count']} passes / {longest['total_distance_m']} m."
            if longest
            else f"Job {job_info.get('job_id')} has no multi-pass chains recorded."
        )
        return summary_msg, {
            "found": True,
            "job_id": job_info.get("job_id"),
            "video_filename": job_info.get("video_filename"),
            "player_name": job_info.get("player_name"),
            "duration_sec": job_info.get("duration_sec"),
            "target_visibility_pct": tel.get("target_visibility_pct"),
            "top_speed_kmh": tel.get("top_speed_kmh"),
            "distance_per90_km": tel.get("distance_per90_km"),
            "home_space_control_pct": ts.get("home_space_control_pct"),
            "away_space_control_pct": ts.get("away_space_control_pct"),
            "home_defensive_line_m": ts.get("home_defensive_line_m"),
            "away_defensive_line_m": ts.get("away_defensive_line_m"),
            "home_xt": ts.get("home_xt"),
            "away_xt": ts.get("away_xt"),
            "progressive_passes_total": ts.get("progressive_passes_total"),
            "progressive_carries_total": ts.get("progressive_carries_total"),
            "pass_network_url": ts.get("pass_network_url"),
            "pass_network_edges": (ts.get("pass_network_edges") or [])[:25],
            "all_players_stats": (ts.get("all_players_stats") or [])[:22],
            "pass_chains_count": len(chains),
            "longest_pass_chain": longest,
            "pass_chains": chains,
            "attack_map_url": ts.get("attack_map_url"),
        }

    return f"Unknown tool: {name}", {"error": f"Tool '{name}' is not allowlisted."}
