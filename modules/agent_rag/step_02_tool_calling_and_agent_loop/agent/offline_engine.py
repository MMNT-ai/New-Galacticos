"""Deterministic zero-hallucination offline scouting agent with multi-turn memory & live web support."""

from __future__ import annotations

import re
from typing import Any, Callable, Optional

from backend.app.schemas.api import (
    AgentChatMessage,
    AgentChatResponse,
    AgentToolTrace,
    ComparePlayersResponse,
    DatasetPoolKind,
    PlayerSummary,
    StyleTwinItem,
)
from backend.app.services.csv_repository import PlayerCSVRepository
from backend.app.services.ml_service import MLScoutingService
from modules.agent_rag.services.scouting_rag import ScoutingRAGIndex
from .nlp_utils import (
    _extract_age_budget_pos,
    _extract_geo_from_text,
    _normalize_arabic_player_alias,
)
from .tools import _execute_tool


def _run_offline_deterministic_agent(
    user_text: str,
    *,
    lang: str,
    active_player_id: Optional[int],
    active_dataset: DatasetPoolKind,
    repo: PlayerCSVRepository,
    ml: MLScoutingService,
    rag: ScoutingRAGIndex,
    report_builder: Callable[[int], Any],
    history: Optional[list[AgentChatMessage]] = None,
) -> AgentChatResponse:
    """Deterministic zero-hallucination Scouting Agent when no external LLM key is active or LLM fails."""
    is_ar = lang == "ar" or bool(re.search(r"[\u0600-\u06FF]", user_text))
    traces: list[AgentToolTrace] = []
    rec_players: list[PlayerSummary] = []
    sim_items: list[StyleTwinItem] = []
    comp_list: list[ComparePlayersResponse] = []
    rag_sources: list[str] = []

    lg_filter, ct_filter = _extract_geo_from_text(user_text)
    max_age, max_val_m, pos_filter = _extract_age_budget_pos(user_text)
    t_low = user_text.lower().strip()

    # 0. Casual greeting / small-talk guard (never run player search on "اهلا" or "hi")
    greeting_hits = (
        "اهلا", "أهلا", "اهلين", "السلام", "ازيك", "إزيك", "عامل ايه", "صباح", "مساء",
        "مرحبا", "هاي", "هلو", "ما تكلمني", "اتكلم", "تكلمني", "مين انت", "انت مين",
        "hi", "hello", "hey", "how are you", "who are you",
    )
    if len(t_low) <= 45 and any(g in t_low or g in user_text for g in greeting_hits) and not (lg_filter or ct_filter or max_age or max_val_m or pos_filter):
        greet_reply = (
            "أهلاً بيك يا باشا! 👋 أنا وكيل الكشافة الذكي الخاص بـ **New Galácticos**.\n\n"
            "قولي بتدور على إيه النهاردة وأنا أساعدك فوراً من الداتا الحقيقية (24,757 لاعب + 3 نماذج ML):\n"
            "- **شبيه أي نجم بفلتر دوري وسن:** مثلاً *\"هات لاعب مشابه لميسي في الدوري المصري تحت 24\"*\n"
            "- **مقارنة مباشرة بين لاعبين:** مثلاً *\"قارن بين محمد صلاح ولامين يامال\"*\n"
            "- **كشافة مفلترة:** مثلاً *\"أفضل جناح تحت 23 سنة في الدوري المصري\"*\n"
            "- **بناء تشكيلة بميزانية:** مثلاً *\"اعمل تشكيلة 4-3-3 بـ 40 مليون\"*"
            if is_ar
            else "Hey! 👋 I'm the **New Galácticos** Chief AI Scouting Agent.\n\n"
            "Tell me what you're looking for — I'm connected directly to **API FB (7,033)**, **NextGen (17,724)**, and all 3 ML models:\n"
            "- **Filtered Style Twins:** *\"Find players similar to Messi in Egypt under 24\"*\n"
            "- **Head-to-Head Compare:** *\"Compare Lamine Yamal vs Bukayo Saka\"*\n"
            "- **Budget XI Builder:** *\"Build a €40M U23 4-3-3 XI\"*"
        )
        return AgentChatResponse(
            reply=greet_reply,
            provider_used="grounded_offline_agent",
            suggested_followups=[
                "هات لاعب مشابه لميسي في الدوري المصري تحت 25 سنة" if is_ar else "Find players similar to Messi in Egypt under 25",
                "قارن بين Lamine Yamal و Bukayo Saka" if is_ar else "Compare Lamine Yamal vs Bukayo Saka",
            ],
        )

    # 0.5 Live Internet Scouting & Coach Squad-Fit Intent
    # Triggers when the user asks to search online ("دور عليه على النت"), check current club/value/stats ("بقى فين / سعره كام / أرقامه دلوقتي"),
    # inspect the 41 ML features live, or check if a player fits the squad ("هل ينفعنا في التشكيلة ولا لا").
    web_triggers = (
        "على النت", "النت", "انترنت", "إنترنت", "اونلاين", "أونلاين", "بقى فين", "راح فين",
        "بيلعب فين", "سعره", "قيمته", "ارقامه دلوقتي", "أرقامه دلوقتي", "حالي", "حاليا", "حالياً",
        "41 معلومة", "41 عمود", "41 feature", "transfermarkt", "espn",
        "online", "internet", "web", "live stats", "current club", "market value", "where is", "playing now",
    )
    fit_triggers = (
        "ينفعنا", "ينفعني", "ينفع", "في التشكيلة", "في التشكيله", "مناسب لينا", "مناسب للفريق",
        "نشتريه", "نتعاقد", "fit our", "squad fit", "fit the", "should we sign", "worth signing",
    )
    wants_web = any(k in t_low or k in user_text for k in web_triggers)
    wants_fit = any(k in t_low or k in user_text for k in fit_triggers)

    if wants_web or wants_fit:
        # Resolve target player: (1) explicit Latin or Arabic alias inside prompt, (2) active player on screen
        target_name = ""
        # Check known Arabic aliases first
        alias_hit = _normalize_arabic_player_alias(user_text)
        if alias_hit != user_text.strip():
            target_name = alias_hit
        else:
            # Extract Latin name tokens (ignoring technical/trigger English words)
            stop_en = {
                "online", "internet", "web", "live", "stats", "current", "club", "market", "value",
                "where", "is", "he", "now", "playing", "search", "find", "scout", "check", "for",
                "about", "player", "transfermarkt", "espn", "api", "football", "nextgen", "fit",
                "our", "squad", "team", "formation", "should", "we", "sign", "him", "worth", "does",
                "the", "in", "on", "of", "and", "or", "with", "under", "budget", "features", "ml",
                "model", "models", "price", "cost", "worth", "tell", "me", "please", "look", "up",
            }
            latin_tokens = [
                tok for tok in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'\-]{1,}", user_text)
                if tok.lower() not in stop_en
            ]
            if latin_tokens:
                target_name = " ".join(latin_tokens[:4])
            elif active_player_id is not None:
                ap = repo.resolve_player(player_id=active_player_id, dataset="all")
                if ap is not None:
                    target_name = ap.name
            else:
                # Try Arabic pattern: "دور على <الاسم> على النت" / "اللاعب <الاسم>"
                m_ar = re.search(
                    r"(?:دور\s+على|ابحث\s+عن|اللاعب|تقرير|سعر|ارقام|أرقام)\s+([^\d,،؟?]+?)(?:\s+(?:على|في|بقى|راح|سعره|قيمته|دلوقتي|هل|ينفع|وهل|$))",
                    user_text,
                )
                if m_ar:
                    cand = m_ar.group(1).strip()
                    if cand not in ("عليه", "عنه", "اللاعب", "ده", "هذا"):
                        target_name = _normalize_arabic_player_alias(cand)

        if not target_name and active_player_id is not None:
            ap = repo.resolve_player(player_id=active_player_id, dataset="all")
            if ap is not None:
                target_name = ap.name

        # Conversation memory fallback: extract the last player (and club hint!) discussed in previous chat turns
        target_club_hint: Optional[str] = None
        if not target_name and history:
            for prev_msg in reversed(history[:-1][-6:]):
                txt = prev_msg.content or ""
                # Match bold player heading from prior assistant reply: "**Player Name** (Club · League"
                m_prev = re.search(r"\*\*([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'\.\-\s]{1,40}?)\*\*\s*\(([^·,\)]+)", txt)
                if m_prev:
                    cand_prev = m_prev.group(1).strip()
                    if cand_prev.lower() not in ("new galácticos", "new galacticos", "model 1", "model 2", "model 3"):
                        target_name = cand_prev
                        target_club_hint = m_prev.group(2).strip() or None
                        break
                # Or match an Arabic alias or Latin player name in a prior user turn
                if prev_msg.role == "user":
                    al_prev = _normalize_arabic_player_alias(txt)
                    if al_prev != txt.strip():
                        target_name = al_prev
                        break
                    p_prev = repo.resolve_player(player_name=txt.strip(), dataset="all")
                    if p_prev is not None:
                        target_name = p_prev.name
                        target_club_hint = p_prev.team
                        break

        if target_name:
            form_m = re.search(r"(4-3-3|4-2-3-1|3-5-2|3-4-3|4-4-2)", user_text)
            formation_req = form_m.group(1) if form_m else "4-3-3"

            web_payload: Optional[dict[str, Any]] = None
            if wants_web:
                w_args: dict[str, Any] = {"player_name": target_name, "include_all_41_features": True}
                if target_club_hint:
                    w_args["club_hint"] = target_club_hint
                w_sum, web_payload = _execute_tool(
                    "web_scout_player", w_args, repo=repo, ml=ml, rag=rag, report_builder=report_builder,
                    collected_players=rec_players, collected_similar=sim_items,
                    collected_comparison=comp_list, collected_rag=rag_sources, active_player_id=active_player_id,
                )
                traces.append(AgentToolTrace(tool="web_scout_player", arguments=w_args, summary=w_sum))

            fit_payload: Optional[dict[str, Any]] = None
            if wants_fit:
                f_args: dict[str, Any] = {
                    "player_name": target_name,
                    "formation": formation_req,
                    "use_live_web": wants_web,
                }
                if web_payload and web_payload.get("found"):
                    f_args["_precomputed_web"] = web_payload
                if max_val_m is not None:
                    f_args["budget_m"] = max_val_m
                f_sum, fit_payload = _execute_tool(
                    "evaluate_squad_fit", f_args, repo=repo, ml=ml, rag=rag, report_builder=report_builder,
                    collected_players=rec_players, collected_similar=sim_items,
                    collected_comparison=comp_list, collected_rag=rag_sources, active_player_id=active_player_id,
                )
                traces.append(AgentToolTrace(tool="evaluate_squad_fit", arguments={k: v for k, v in f_args.items() if not k.startswith("_")}, summary=f_sum))

            lines: list[str] = []
            if web_payload and web_payload.get("found"):
                cname = web_payload.get("canonical_name") or target_name
                cclub = web_payload.get("current_club") or ("غير محدد" if is_ar else "Unlisted")
                clg = web_payload.get("current_league") or ""
                cseason = web_payload.get("season") or ""
                cage = web_payload.get("age")
                cmv = web_payload.get("market_value_display") or ("غير مسجلة أونلاين" if is_ar else "Not listed online")
                lines.append(f"### 🌐 {'كشافة حية من الإنترنت — ' if is_ar else 'Live Internet Scouting — '}{cname}")
                lines.append("")
                lines.append(
                    f"- **{'النادي الحالي والدوري' if is_ar else 'Current Club & League'}:** **{cclub}**"
                    + (f" · {clg}" if clg else "")
                    + (f" ({cseason})" if cseason else "")
                )
                lines.append(f"- **{'القيمة السوقية الحالية (السعر)' if is_ar else 'Live Market Value'}:** **{cmv}**" + (f" · {'السن' if is_ar else 'Age'}: `{cage}`" if cage else ""))

                hist = web_payload.get("historical_api_fb_2024")
                if hist:
                    lines.append(
                        f"- **{'مقارنة مع داتا API Football (2024)' if is_ar else '2024 API Football Progression'}:** "
                        f"{hist['club_2024']} ({hist['league_2024']}, Rating `{hist.get('rating_2024') or '—'}`) → **{cclub}**"
                    )

                if web_payload.get("wiki_summary"):
                    lines.append(f"- **{'ملخص حديث' if is_ar else 'Current Bio'}:** {web_payload['wiki_summary'][:260]}...")

                tots = web_payload.get("live_season_totals") or {}
                if tots.get("minutes"):
                    lines.append("")
                    lines.append(f"#### 📊 {'أرقامه الحية في الموسم الحالي' if is_ar else 'Live Current-Season Stats'}")
                    lines.append(
                        f"- **{'المشاركات والدقائق' if is_ar else 'Apps / Minutes'}:** `{tots.get('appearances') or '—'}` apps · `{tots.get('minutes')}` mins\n"
                        f"- **{'الأهداف والتمريرات الحاسمة' if is_ar else 'Goals / Assists'}:** `{tots.get('goals') or 0}` G · `{tots.get('assists') or 0}` A · "
                        f"Shots `{tots.get('shots') or '—'}` (On Target `{tots.get('shots_on_target') or '—'}`)\n"
                        f"- **{'التمرير والدفاع' if is_ar else 'Passing & Defending'}:** Passes `{tots.get('passes') or '—'}` · Key Passes `{tots.get('key_passes') or '—'}` · "
                        f"Tackles `{tots.get('tackles') or '—'}` · Interceptions `{tots.get('interceptions') or '—'}`"
                    )

                m_live = web_payload.get("ml_models") or {}
                obs_n = web_payload.get("observed_features_count")
                if m_live:
                    tr = m_live.get("tactical_role") or {}
                    u23 = m_live.get("u23_breakout") or {}
                    dec = m_live.get("decision") or {}
                    tws = m_live.get("style_twins") or []
                    tw_txt = ", ".join(f"**{t['name']}** ({t['similarity_pct']}%)" for t in tws[:4]) or "—"
                    lines.append("")
                    lines.append(f"#### 🤖 {'تحليل الـ 3 موديلات على الـ 41 ميزة' if is_ar else 'Live 3-Model ML Inference (41-Feature Vector)'} (`{obs_n}/41` {'مرصود حي والباقي عبر PositionGroupImputer' if is_ar else 'observed live'})")
                    lines.append(f"- **Model 1 ({'الدور التكتيكي' if is_ar else 'Tactical Role'}):** `{str(tr.get('primary_role', '—')).replace('_', ' ')}` ({tr.get('confidence_pct', '—')}%) · Secondary: `{str(tr.get('secondary_role', '—')).replace('_', ' ')}`")
                    lines.append(f"- **Model 2 ({'أقرب الأشباه' if is_ar else 'Top Style Twins'}):** {tw_txt}")
                    lines.append(f"- **Model 3 (xRating & U23 Breakout):** xRating **{u23.get('x_rating', '—')}** (Elite Cutoff `{u23.get('elite_cutoff', '—')}`) · Breakout **{u23.get('breakout_prob_pct', '—')}%**")
                    lines.append(f"- **Decision Engine:** **{dec.get('decision_score', '—')}/100** ({dec.get('recommendation', '—')})")

                f41 = web_payload.get("ml_features_41") or {}
                if f41:
                    obs_pairs = [f"`{k}`: **{v}**" for k, v in f41.items() if v is not None][:14]
                    if obs_pairs:
                        lines.append("")
                        lines.append(f"#### 🧩 {'عينة من الـ 41 ميزة المستخرجة (Per-90 & Ratios)' if is_ar else 'Extracted 41-Feature ML Vector Highlights'}")
                        lines.append(" · ".join(obs_pairs))

            if fit_payload and fit_payload.get("found"):
                lines.append("")
                lines.append(f"#### 🏟️ {'قرار المدرب: هل ينفعنا في التشكيلة؟' if is_ar else 'Coach Squad-Fit Verdict'} (`{fit_payload['formation']}`)")
                lines.append(f"- **{'القرار النهائي' if is_ar else 'Verdict'}:** **{fit_payload['verdict']}**")
                lines.append(f"- **{'أفضل مركز له في التشكيلة' if is_ar else 'Best Slot in Formation'}:** `{fit_payload['recommended_slot']}` (Role: `{fit_payload['primary_role']}`)")
                for s_item in fit_payload.get("strengths") or []:
                    lines.append(f"  - ✅ {s_item}")
                for r_item in fit_payload.get("risks") or []:
                    lines.append(f"  - ⚠️ {r_item}")
                alts = fit_payload.get("alternative_twins") or []
                if alts:
                    alt_str = ", ".join(f"**{a['name']}** ({a['team']}, {a['similarity_pct']}%)" for a in alts[:3])
                    lines.append(f"- **{'بدائل شبيهة (Model 2)' if is_ar else 'Style-Twin Alternatives'}:** {alt_str}")

            all_sources = (web_payload.get("sources") if web_payload else []) or (fit_payload.get("sources") if fit_payload else []) or []
            if all_sources:
                lines.append("")
                lines.append(f"**{'المصادر الموثقة الحية' if is_ar else 'Verified Live Sources'}:** " + " · ".join(f"[{s.get('publisher') or s.get('title')}]({s['url']})" for s in all_sources[:4] if s.get("url")))

            if lines:
                return AgentChatResponse(
                    reply="\n".join(lines),
                    provider_used="grounded_live_web_agent",
                    tools_called=traces,
                    recommended_players=rec_players[:6],
                    rag_sources=[s["url"] for s in all_sources if s.get("url")],
                    suggested_followups=[
                        f"قارن بين {target_name} و Mohamed Salah" if is_ar else f"Compare {target_name} vs Mohamed Salah",
                        f"هل {target_name} ينفعنا في تشكيلة 4-2-3-1؟" if is_ar else f"Does {target_name} fit a 4-2-3-1 formation?",
                    ],
                )

    # 1. Comparison Intent
    is_compare = any(k in t_low or k in user_text for k in ("compare", " vs ", "versus", "قارن", "مقارنة", "مقارنه", "ولا ", "أفضل من", "افضل من"))
    if is_compare:
        # Try splitting around vs / و / مع / and / ,
        cleaned = re.sub(r"(?:قارن\s*(?:بين|لي)?|مقارنة\s*(?:بين)?|compare\s*(?:between)?)", "", user_text, flags=re.IGNORECASE).strip()
        parts = [p.strip(" ؟?!.,") for p in re.split(r"\s+(?:vs\.?|versus|and|و|مع|ولا)\s+|,", cleaned, flags=re.IGNORECASE) if len(p.strip()) >= 2]
        resolved_names: list[str] = []
        for pt in parts[:4]:
            en_pt = _normalize_arabic_player_alias(pt)
            p_hit = repo.resolve_player(player_name=en_pt, dataset="all")
            if p_hit is not None and p_hit.name not in resolved_names:
                resolved_names.append(p_hit.name)
        if len(resolved_names) >= 2 or (len(resolved_names) == 1 and active_player_id):
            args = {"player_names": resolved_names}
            summary, payload = _execute_tool(
                "compare_players", args, repo=repo, ml=ml, rag=rag, report_builder=report_builder,
                collected_players=rec_players, collected_similar=sim_items,
                collected_comparison=comp_list, collected_rag=rag_sources, active_player_id=active_player_id,
            )
            traces.append(AgentToolTrace(tool="compare_players", arguments=args, summary=summary))
            if comp_list:
                comp = comp_list[0]
                lines = [
                    f"**{'مقارنة مباشرة (ML + Stats)' if is_ar else 'Head-to-Head Scouting Comparison'}**",
                    "",
                ]
                for e in comp.players:
                    mv_s = f"€{e.player.market_value_eur/1e6:.1f}M" if e.player.market_value_eur else "N/A"
                    lines.append(
                        f"- **{e.player.name}** ({e.player.team} · {e.player.league}, Age {e.player.age or '—'}, {mv_s}): "
                        f"Role `{(e.primary_role or '').replace('_', ' ')}` · Rating **{e.player.rating or '—'}** · "
                        f"xRating **{e.x_rating or '—'}** · Decision **{e.decision_score or '—'}/100** · "
                        f"G/90 `{e.stats.get('goals_p90')}` · A/90 `{e.stats.get('assists_p90')}` · KP/90 `{e.stats.get('chances_created_p90')}`"
                    )
                if comp.summary_notes:
                    lines.append("")
                    lines.extend(f"• {n}" for n in comp.summary_notes)
                return AgentChatResponse(
                    reply="\n".join(lines),
                    provider_used="grounded_offline_agent",
                    tools_called=traces,
                    recommended_players=rec_players[:6],
                    comparison=comp,
                    rag_sources=rag_sources,
                    suggested_followups=[
                        f"Find players similar to {comp.players[0].player.name} under €15M" if not is_ar else f"هات لاعيبة شبه {comp.players[0].player.name} في الدوري المصري",
                        "Build a €40M U23 4-3-3 XI" if not is_ar else "اعمل تشكيلة 4-3-3 تحت 23 سنة بميزانية 40 مليون",
                    ],
                )

    # 2. Similarity Intent ("مشابه لـ ميسي في الدوري المصري تحت 24" / "similar to Messi in Egypt")
    is_similar = any(k in t_low or k in user_text for k in ("similar", "like ", "twin", "replacement", "شبيه", "مشابه", "شبه", "زي ", "مثل ", "بديل"))
    if is_similar:
        # Extract reference player name cleanly
        ref_candidate: Optional[str] = None
        m_sim = re.search(
            r"(?:similar\s+to|like|replacement\s+for|twin\s+of|مشابه\s*(?:لـ|ل|لي)?|شبيه\s*(?:لـ|ل|لي)?|شبه|زي|مثل|بديل)\s+([^\d,،]+?)(?:\s+(?:في|in|from|تحت|under|اقل|أقل|بـ|with|age|من|بميزانية)|$)",
            user_text,
            flags=re.IGNORECASE,
        )
        if m_sim:
            ref_candidate = _normalize_arabic_player_alias(m_sim.group(1).strip())
        if not ref_candidate:
            ref_candidate = _normalize_arabic_player_alias(user_text)
        # Verify reference player exists or fallback to active_player_id
        ref_p = repo.resolve_player(player_name=ref_candidate, dataset="all") if ref_candidate else None
        if ref_p is None and active_player_id:
            ref_p = repo.resolve_player(player_id=active_player_id, dataset="all")
        if ref_p is not None:
            args = {
                "player_id": ref_p.player_id,
                "player_name": ref_p.name,
                "dataset": "all",
                "league": lg_filter,
                "country": ct_filter,
                "position_group": pos_filter,
                "max_age": max_age,
                "max_value_m": max_val_m,
                "min_minutes": 180,
                "limit": 8,
            }
            summary, payload = _execute_tool(
                "find_similar_players", args, repo=repo, ml=ml, rag=rag, report_builder=report_builder,
                collected_players=rec_players, collected_similar=sim_items,
                collected_comparison=comp_list, collected_rag=rag_sources, active_player_id=active_player_id,
            )
            traces.append(AgentToolTrace(tool="find_similar_players", arguments={k: v for k, v in args.items() if v is not None}, summary=summary))
            matches = payload.get("matches") or []
            filt_desc = ", ".join(
                x for x in [
                    f"League/Country: {lg_filter or ct_filter}" if (lg_filter or ct_filter) else "",
                    f"Age ≤ {max_age}" if max_age else "",
                    f"Value ≤ €{max_val_m}M" if max_val_m else "",
                ] if x
            ) or ("All Leagues" if not is_ar else "كل الدوريات")
            if matches:
                top1 = matches[0]
                top_val_str = f"€{top1['market_value_m']}M" if top1.get("market_value_m") else ("قيمة غير مسجلة" if is_ar else "unlisted value")
                header = (
                    f"### أقرب اللاعبين ستايل لـ {ref_p.name}\n\n"
                    f"تم تحليل **{payload.get('candidates_checked', 0):,}** مرشح عبر **Model 2** وفق الفلاتر ({filt_desc}). "
                    f"يتصدر القائمة **{top1['name']}** ({top1['team']}) بنسبة تطابق **{top1['similarity_pct']}%** "
                    f"(تقييم `{top1.get('rating') or '—'}` · {top_val_str})."
                    if is_ar
                    else f"### Closest Style Twins to {ref_p.name}\n\n"
                    f"Scanned **{payload.get('candidates_checked', 0):,}** candidates via **Model 2** ({filt_desc}). "
                    f"**{top1['name']}** ({top1['team']}) leads with **{top1['similarity_pct']}%** tactical similarity "
                    f"(Rating `{top1.get('rating') or '—'}` · {top_val_str})."
                )
                lines = [header, ""]
                for idx, it in enumerate(matches[:5], 1):
                    age_s = f"{int(round(it['age']))}y" if it.get("age") is not None else "—"
                    mv_s = f"€{it['market_value_m']}M" if it.get("market_value_m") else "—"
                    parts_m = [f"**{it['similarity_pct']}% match**"]
                    if it.get("rating") is not None:
                        parts_m.append(f"Rating `{it['rating']}`")
                    if it.get("goals_p90") is not None:
                        parts_m.append(f"G/90 `{it['goals_p90']}`")
                    if it.get("assists_p90") is not None:
                        parts_m.append(f"A/90 `{it['assists_p90']}`")
                    lines.append(
                        f"{idx}. **{it['name']}** ({it['team']} · {it['league']}, {age_s}, {mv_s}) — " + " · ".join(parts_m)
                    )
                if len(matches) > 5:
                    lines.append("")
                    lines.append(
                        f"> تم عرض أفضل 5 ملخصات بالأعلى مع البطاقات التفاعلية الكاملة بالأسفل — اضغط على أي لاعب لفتح التقرير الكامل أو المقارنة."
                        if is_ar
                        else f"> Showing top 5 highlights above with full interactive scouting cards below — click any player to open their full ML report."
                    )
                return AgentChatResponse(
                    reply="\n".join(lines),
                    provider_used="grounded_offline_agent",
                    tools_called=traces,
                    recommended_players=rec_players[:6],
                    similar_results=sim_items[:8],
                    rag_sources=rag_sources,
                    suggested_followups=[
                        f"قارن بين {matches[0]['name']} و {matches[1]['name']}" if (is_ar and len(matches) >= 2) else (f"Compare {matches[0]['name']} vs {matches[1]['name']}" if len(matches) >= 2 else f"Tell me more about {matches[0]['name']}"),
                        f"هات تقرير {matches[0]['name']} الكامل" if is_ar else f"Show full scouting report for {matches[0]['name']}",
                    ],
                )
            else:
                msg = (
                    f"ملقيناش لاعبين مطابقين لكل الفلاتر ({filt_desc}) لشبيه **{ref_p.name}**. جرب توسيع السن أو اختيار كل الدوريات."
                    if is_ar
                    else f"No players matched all filters ({filt_desc}) for **{ref_p.name}**. Try relaxing the age or league filter."
                )
                return AgentChatResponse(
                    reply=msg,
                    provider_used="grounded_offline_agent",
                    tools_called=traces,
                    suggested_followups=[f"Similar to {ref_p.name} in all leagues" if not is_ar else f"لاعب مشابه لـ {ref_p.name} في كل الدوريات"],
                )

    # 3. Budget XI Intent
    if any(k in t_low or k in user_text for k in ("budget xi", "starting xi", "تشكيلة", "تشكيله", "4-3-3", "4-2-3-1", "3-4-3", "squad")):
        form_m = re.search(r"(4-3-3|4-2-3-1|3-4-3)", user_text)
        args = {
            "formation": form_m.group(1) if form_m else "4-3-3",
            "budget_m": max_val_m or 50.0,
            "max_age": max_age or 25,
            "league": lg_filter,
            "country": ct_filter,
        }
        summary, payload = _execute_tool(
            "build_budget_xi", args, repo=repo, ml=ml, rag=rag, report_builder=report_builder,
            collected_players=rec_players, collected_similar=sim_items,
            collected_comparison=comp_list, collected_rag=rag_sources, active_player_id=active_player_id,
        )
        traces.append(AgentToolTrace(tool="build_budget_xi", arguments={k: v for k, v in args.items() if v is not None}, summary=summary))
        lines = [
            f"**{payload['formation']} Budget XI** (€{payload['spent_m']}M / €{payload['budget_m']}M · Avg Rating **{payload['avg_rating']}**):",
            "",
        ]
        for s in payload.get("slots", []):
            lines.append(f"- `{s['slot']}` **{s['name']}** ({s['team']}, Age {s['age']}, €{s['market_value_m']}M, Rating {s['rating']})")
        return AgentChatResponse(
            reply="\n".join(lines),
            provider_used="grounded_offline_agent",
            tools_called=traces,
            recommended_players=rec_players[:6],
            suggested_followups=["Compare top two forwards in this XI", "Build a €25M U21 4-2-3-1 XI"],
        )

    # 4. RAG / Methodology / Platform Knowledge Questions
    if any(k in t_low or k in user_text for k in ("model ", "موديل", "xgboost", "catboost", "homography", "yolo", "rf-detr", "rfdetr", "41 feature", "mnar", "xrating", "how does", "ازاي", "شرح", "taxonomy", "roles")):
        args = {"query": user_text, "top_k": 4}
        summary, payload = _execute_tool(
            "rag_scouting_search", args, repo=repo, ml=ml, rag=rag, report_builder=report_builder,
            collected_players=rec_players, collected_similar=sim_items,
            collected_comparison=comp_list, collected_rag=rag_sources, active_player_id=active_player_id,
        )
        traces.append(AgentToolTrace(tool="rag_scouting_search", arguments=args, summary=summary))
        docs = payload.get("knowledge") or []
        if docs:
            lines = [f"**{'إجابة موثّقة من قاعدة المعرفة (Local RAG)' if is_ar else 'Grounded Answer from Local RAG Knowledge Base'}**", ""]
            for d in docs[:3]:
                lines.append(f"### {d['title']}\n{d['text']}\n*(Source: `{d['source']}`)*\n")
            return AgentChatResponse(
                reply="\n".join(lines),
                provider_used="grounded_offline_agent",
                tools_called=traces,
                rag_sources=rag_sources,
                suggested_followups=["Find players similar to Messi in Egypt", "Compare Lamine Yamal vs Bukayo Saka"],
            )

    # 5. Filtered Player Search OR Single Player Profile
    if lg_filter or ct_filter or max_age or max_val_m or pos_filter:
        args = {
            "dataset": "nextgen" if (max_val_m or lg_filter == "Egypt") else active_dataset,
            "league": lg_filter,
            "country": ct_filter,
            "position_group": pos_filter,
            "max_age": max_age,
            "max_value_m": max_val_m,
            "min_minutes": 200,
            "sort_by": "rating",
            "limit": 8,
        }
        summary, payload = _execute_tool(
            "search_players", args, repo=repo, ml=ml, rag=rag, report_builder=report_builder,
            collected_players=rec_players, collected_similar=sim_items,
            collected_comparison=comp_list, collected_rag=rag_sources, active_player_id=active_player_id,
        )
        traces.append(AgentToolTrace(tool="search_players", arguments={k: v for k, v in args.items() if v is not None}, summary=summary))
        players = payload.get("players") or []
        if players:
            lines = [f"**{'نتائج البحث المفلترة' if is_ar else 'Filtered Scouting Results'}** ({payload['total']:,} total):", ""]
            for i, p in enumerate(players, 1):
                mv_s = f"€{p['market_value_m']}M" if p.get("market_value_m") else "—"
                lines.append(
                    f"{i}. **{p['name']}** ({p['team']} · {p['league']}, Age {p.get('age') or '—'}, {mv_s}) — "
                    f"Rating **{p.get('rating') or '—'}** · G/90 `{p.get('goals_p90')}` · A/90 `{p.get('assists_p90')}`"
                )
            return AgentChatResponse(
                reply="\n".join(lines),
                provider_used="grounded_offline_agent",
                tools_called=traces,
                recommended_players=rec_players[:6],
                suggested_followups=[
                    f"Compare {players[0]['name']} vs {players[1]['name']}" if len(players) >= 2 else f"Profile of {players[0]['name']}",
                    f"Find players similar to {players[0]['name']}" if not is_ar else f"هات لاعيبة شبيهة لـ {players[0]['name']}",
                ],
            )

    # 6. Active Player or Named Player Profile Fallback + RAG
    en_alias = _normalize_arabic_player_alias(user_text)
    p_hit = repo.resolve_player(player_id=active_player_id, player_name=(en_alias if not active_player_id else None), dataset="all")
    if p_hit is None:
        rag_p = rag.search_players_semantic(user_text, top_k=3)
        if rag_p:
            p_hit = repo.resolve_player(player_id=rag_p[0]["player_id"])

    if p_hit is not None:
        args = {"player_id": p_hit.player_id}
        summary, payload = _execute_tool(
            "get_player_profile", args, repo=repo, ml=ml, rag=rag, report_builder=report_builder,
            collected_players=rec_players, collected_similar=sim_items,
            collected_comparison=comp_list, collected_rag=rag_sources, active_player_id=active_player_id,
        )
        traces.append(AgentToolTrace(tool="get_player_profile", arguments=args, summary=summary))
        role = (payload.get("tactical_role") or {}).get("primary_role", p_hit.position).replace("_", " ")
        dec = payload.get("decision") or {}
        u23 = payload.get("u23_breakout") or {}
        twins = payload.get("top_twins") or []
        twin_str = ", ".join(f"{t['name']} ({t['similarity_pct']}%)" for t in twins[:3]) or "—"
        reply = (
            f"**{p_hit.name}** ({p_hit.team} · {p_hit.league}, Age {p_hit.age or '—'})\n\n"
            f"- **Tactical Role:** {role}\n"
            f"- **Rating / xRating:** {p_hit.rating or '—'} / {u23.get('x_rating', '—')}\n"
            f"- **Decision Score:** {dec.get('decision_score', '—')}/100 ({dec.get('recommendation', '—')})\n"
            f"- **Output / 90:** Goals `{p_hit.goals_p90}` · Assists `{p_hit.assists_p90}` · Key Passes `{p_hit.chances_created_p90}`\n"
            f"- **Top Style Twins:** {twin_str}"
        )
        return AgentChatResponse(
            reply=reply,
            provider_used="grounded_offline_agent",
            tools_called=traces,
            recommended_players=rec_players[:6],
            suggested_followups=[
                f"Find players similar to {p_hit.name} in Egypt under 24" if not is_ar else f"هات لاعب مشابه لـ {p_hit.name} في الدوري المصري تحت 24",
                f"Compare {p_hit.name} with Mohamed Salah" if not is_ar else f"قارن بين {p_hit.name} و محمد صلاح",
            ],
        )

    # Final fallback: helpful onboarding prompt
    help_msg = (
        "أهلاً بك في **New Galácticos AI Scouting Agency**! تقدر تسألني مباشرة عن:\n"
        "- **شبيه أي لاعب بفلتر دوري وسن:** مثلاً `هات لاعب مشابه لميسي في الدوري المصري تحت 24 سنة`\n"
        "- **مقارنة بين لاعبين:** مثلاً `قارن بين Lamine Yamal و Bukayo Saka`\n"
        "- **بحث مفلتر:** مثلاً `أفضل جناح تحت 23 سنة في الدوري المصري`\n"
        "- **بناء تشكيلة بميزانية:** مثلاً `اعمل تشكيلة 4-3-3 تحت 25 سنة بميزانية 40 مليون`"
        if is_ar
        else "Welcome to **New Galácticos AI Scouting Agency**! Try asking:\n"
        "- **Filtered Style Twins:** `Find players similar to Messi in the Egyptian Premier League under 24`\n"
        "- **Head-to-Head Comparison:** `Compare Lamine Yamal vs Bukayo Saka`\n"
        "- **Filtered Scouting Search:** `Best U23 winger in Saudi Pro League under €15M`\n"
        "- **Budget XI:** `Build a €40M U23 4-3-3 XI`"
    )
    return AgentChatResponse(
        reply=help_msg,
        provider_used="grounded_offline_agent",
        suggested_followups=[
            "لاعب مشابه لميسي في الدوري المصري تحت 24" if is_ar else "Players similar to Messi in Egyptian Premier League under 24",
            "قارن بين Lamine Yamal و Bukayo Saka" if is_ar else "Compare Lamine Yamal vs Bukayo Saka",
        ],
    )
