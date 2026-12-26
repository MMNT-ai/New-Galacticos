"""Pluggable AI Scouting Analyst & Anti-Hallucination Player Q&A (supports Gemini, OpenAI-Compatible APIs, and Offline mode)."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Literal, Optional

from backend.app.core.config import settings
from backend.app.schemas.api import AnalystMode, FullPlayerReport


MISSING_ASK = [
    ("second_nat", re.compile(r"(second\s+nationality|dual\s+nationality|other\s+passport|جواز\s*(تاني|ثاني)|جنسيتين|جنسية\s*تانية)", re.I)),
    ("birth", re.compile(r"(birthplace|place\s+of\s+birth|\bborn\b|origin|اتولد|مولود|محل\s*الميلاد|بلد\s*الأصل)", re.I)),
    ("contract", re.compile(r"(contract|wages?|salary|agent|release\s+clause|عقد|راتب|أجر|وكيل|شرط\s*جزائي)", re.I)),
    ("injury", re.compile(r"(injur|fitness\s+record|إصاب|اصاب|مصاب)", re.I)),
    ("personal", re.compile(r"(religion|wife|children|family|دين|متزوج|عائلة|أطفال)", re.I)),
]


def _check_missing_guard(q: str, lang: str) -> Optional[str]:
    ar = lang == "ar"
    for key, rx in MISSING_ASK:
        if rx.search(q):
            if key == "second_nat":
                return (
                    "الجنسية التانية أو الباسبور الإضافي مش متسجل في بيانات اللاعب الحالية."
                    if ar
                    else "Second nationality or additional passport details are not recorded in the player's dataset."
                )
            if key == "birth":
                return (
                    "محل الميلاد والأصل مش متسجلين في بيانات اللاعب؛ المتاح فقط بيانات النادي والدوري (ودولة الدوري)."
                    if ar
                    else "Place of birth and origin are not in the dataset; only current club, league, and league country are stored."
                )
            if key == "contract":
                return (
                    "بيانات العقد والراتب والوكيل والشرط الجزائي غير متوفرة في الداتا (المتاح هو القيمة السوقية التقديرية فقط)."
                    if ar
                    else "Contract length, wages, agent, and release clause are not in the dataset (only estimated market value is recorded)."
                )
            if key == "injury":
                return (
                    "سجل الإصابات مش موجود في بيانات اللاعب الحالية."
                    if ar
                    else "Injury history is not recorded in the player's dataset."
                )
            return (
                "البيانات الشخصية والعائلية غير متاحة في ملف الكشافة الرياضي."
                if ar
                else "Personal or family information is not stored in the scouting dataset."
            )
    return None


def _build_grounded_context(report: FullPlayerReport) -> str:
    p = report.player
    ex = report.extras
    md = report.models
    lines = [
        f"Player: {p.name} | Age: {p.age} | Club: {p.team} | League: {p.league} (Power: {p.league_power_rating:.1f}/100)",
        f"Position: {p.position} ({p.position_group} -> ML {p.ml_position_group}) | Height: {p.height_cm} cm | Foot: {p.foot or 'not available'}",
        f"Market Value EUR: {p.market_value_eur} | Minutes: {p.minutes} | Appearances: {p.appearances} | Rating: {p.rating}",
        f"Per-90 Stats: Goals={p.goals_p90}, Assists={p.assists_p90}, xG={p.xg_p90}, Shots={p.shots_p90}, Chances={p.chances_created_p90}, Passes={p.passes_p90}, Tackles={p.tackles_p90}",
    ]
    if md:
        lines.append(
            f"Model 1 Role: Primary={md.tactical_role.primary_role} ({md.tactical_role.primary_prob_pct:.1f}%), "
            f"Secondary={md.tactical_role.secondary_role} ({md.tactical_role.secondary_prob_pct:.1f}%)"
        )
        twins_str = ", ".join(f"#{i+1} {t.player_name} ({t.teams_played}, {t.cosine_similarity_score:.1f}%)" for i, t in enumerate(md.style_matching.tactical_twins[:5]))
        lines.append(f"Model 2 Twins: {twins_str}")
        lines.append(
            f"Model 3 Breakout & Decision: xRating={md.u23_breakout.x_rating:.2f} (Senior q80={md.u23_breakout.senior_q80_cutoff:.2f}), "
            f"Breakout={md.u23_breakout.breakout_prob_pct:.1f}%, Decision={md.decision.recommendation} ({md.decision.decision_score:.1f}/100, Sample Conf={md.decision.sample_confidence_pct:.1f}%)"
        )
    if ex:
        st_s = ", ".join(f"{s.label}={s.value} (P{int(round(s.percentile or 0))})" for s in ex.strengths)
        wk_s = ", ".join(f"{w.label}={w.value} (P{int(round(w.percentile or 0))})" for w in ex.weaknesses)
        lines.append(f"Strengths: {st_s or 'none'} | Weaknesses: {wk_s or 'none'}")
        lines.append(f"Market Value Model: Verdict={ex.value_model.verdict}, CheapRank={ex.value_model.cheap_rank}/100, OutputPct={ex.value_model.output_pct}, ValuePct={ex.value_model.value_pct}")
        lines.append("Risk Flags: " + (", ".join(f"{r.flag} ({r.value})" for r in ex.risk_flags) or "None"))
    return "\n".join(lines)


def _deterministic_analyst(report: FullPlayerReport, mode: AnalystMode, lang: Literal["en", "ar"]) -> str:
    p = report.player
    md = report.models
    ex = report.extras
    ar = lang == "ar"

    mv_m = f"€{p.market_value_eur / 1_000_000:.1f}M" if p.market_value_eur else ("غير متاح" if ar else "not available")
    role_txt = md.tactical_role.primary_role.replace("_", " ") if md else p.position
    role_pct = f"{md.tactical_role.primary_prob_pct:.1f}%" if md else "N/A"
    sec_txt = md.tactical_role.secondary_role.replace("_", " ") if md else "N/A"
    sec_pct = f"{md.tactical_role.secondary_prob_pct:.1f}%" if md else "N/A"
    twin0 = md.style_matching.tactical_twins[0] if (md and md.style_matching.tactical_twins) else None

    if mode == "blueprint":
        st = ", ".join(f"{s.label} (P{int(round(s.percentile or 0))})" for s in (ex.strengths[:3] if ex else [])) or ("متوازن" if ar else "balanced output")
        wk = ", ".join(f"{w.label} (P{int(round(w.percentile or 0))})" for w in (ex.weaknesses[:2] if ex else [])) or ("بدون نقاط ضعف حادة" if ar else "no sharp deficits")
        act_m = report.current_season_stats.get("active_minutes")
        if p.minutes is not None:
            mins_en = f"{p.minutes} minutes"
            mins_ar = f"{p.minutes} دقيقة"
        elif act_m is not None:
            mins_en = f"a {float(act_m):.2f}-minute tracked video sample"
            mins_ar = f"عينة فيديو متتبعة مدتها {float(act_m):.2f} دقيقة"
        else:
            mins_en = "the observed sample"
            mins_ar = "العينة المرصودة"
        if ar:
            return (
                f"يلعب {p.name} ({p.age or '?'} سنة، {p.team} في {p.league}) بدور تكتيكي أساسي `{role_txt}` بنسبة ثقة {role_pct} "
                f"مع قابلية للتحول إلى `{sec_txt}` بملاءمة {sec_pct}. "
                f"في {mins_ar} بتقييم {p.rating or 'غير متاح'} وقيمة سوقية {mv_m}. "
                f"أبرز نقاط القوة الإحصائية مقارنة بمركزه: {st}، بينما تظهر أضعف الجوانب في: {wk}."
            )
        return (
            f"{p.name} ({p.age or '?'}y, {p.team} in {p.league}) profiles primarily as a {role_txt} ({role_pct}), "
            f"with secondary adaptability toward {sec_txt} ({sec_pct} fit). "
            f"Across {mins_en} (rating {p.rating or 'not available'}, valuation {mv_m}), "
            f"his standout strengths are {st}, while relative trailing areas sit in {wk}."
        )

    if mode == "twin":
        if not twin0:
            return "بيانات التوائم غير متاحة لهذا المركز." if ar else "Outfield style twins are unavailable for this position."
        if ar:
            return (
                f"أقرب توأم أسلوب لعب عالمي هو {twin0.player_name} ({twin0.teams_played} - {twin0.league_name_clean}) "
                f"بنسبة تشابه {twin0.cosine_similarity_score:.1f}% في فضاء الخصائص التكتيكي والـ Autoencoder (7,033 لاعب). "
                f"يتشارك اللاعبان بصمة حركة متقاربة في دور `{twin0.primary_tactical_role.replace('_', ' ')}` مع تقييم مرجعي {twin0.games_rating or 'غير متاح'}."
            )
        return (
            f"Closest statistical twin across the 7,033-player reference gallery is {twin0.player_name} ({twin0.teams_played}, {twin0.league_name_clean}) "
            f"at {twin0.cosine_similarity_score:.1f}% cosine similarity. Both share comparable distribution and volume footprints "
            f"under the {twin0.primary_tactical_role.replace('_', ' ')} archetype."
        )

    if mode == "bargain":
        vm = ex.value_model if ex else None
        if ar:
            return (
                f"تقييم الصفقة السعري: `{vm.verdict if vm else 'غير متاح'}` "
                f"(ترتيب القيمة مقابل الإنتاج: {vm.cheap_rank if vm and vm.cheap_rank is not None else 'غير متاح'}/100 مقارنة بـ {vm.peers_count if vm else 0} لاعب في نفس المركز والعمر). "
                f"نسبة الإنتاج {vm.output_pct if vm and vm.output_pct is not None else '؟'} مقابل شريحة سعرية {vm.value_pct if vm and vm.value_pct is not None else '؟'}% وقيمة سوقية {mv_m}"
                + (f" مع تقييم جودة متوقع xRating = {md.u23_breakout.x_rating:.2f}." if md else ".")
            )
        return (
            f"Market Value Verdict: {vm.verdict if vm else 'Unavailable'} "
            f"(Cheapness rank {vm.cheap_rank if vm and vm.cheap_rank is not None else 'not available'}/100 across {vm.peers_count if vm else 0} positional peers). "
            f"Average output sits at P{int(round(vm.output_pct or 50))} against a P{int(round(vm.value_pct or 50))} valuation tier ({mv_m})"
            + (f", backed by ML xRating {md.u23_breakout.x_rating:.2f}." if md else ".")
        )

    # redflag
    flags = ", ".join(f"{r.flag} ({r.value})" for r in (ex.risk_flags if ex else []))
    if ar:
        return (
            f"فحص المخاطر وجودة العينة: "
            + (flags if flags else "لا توجد إشارات خطر حادة في حجم الدقائق أو جودة الدوري.")
            + (f" درجة الثقة الإحصائية للعينة هي {md.decision.sample_confidence_pct:.1f}% وقرار الموديل المجمّع `{md.decision.recommendation}` ({md.decision.decision_score:.1f}/100)." if md else "")
        )
    return (
        "Quantitative Risk Audit: "
        + (flags if flags else "No severe sample-size or competition-tier red flags detected.")
        + (f" Sample confidence stands at {md.decision.sample_confidence_pct:.1f}% with an aggregate recommendation of {md.decision.recommendation} ({md.decision.decision_score:.1f}/100)." if md else "")
    )


def _call_configured_llm(system_prompt: str, user_prompt: str) -> tuple[Optional[str], str]:
    from modules.agent_rag.services.llm_router import is_local_ollama_url, is_slow_reasoning_model, llm_chat

    rt = settings.get_ai_runtime()
    provider = rt["provider"] or "none"
    api_key = rt["api_key"]
    base_url = rt.get("base_url")
    if provider == "none" or (not api_key and not is_local_ollama_url(base_url)):
        return None, "offline_grounded_engine"

    model_id = rt["model"] or ("gemini-2.5-flash" if provider == "gemini" else "gpt-4o-mini")
    slow = is_slow_reasoning_model(model_id)
    res = llm_chat(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model_id=model_id,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=2048 if slow else 1024,
        timeout=120 if slow else 25,
    )
    if res.ok and res.content:
        return res.content, f"litellm:{provider}:{model_id}"
    return None, "offline_grounded_fallback"


def generate_analyst_text(report: FullPlayerReport, mode: AnalystMode, lang: Literal["en", "ar"]) -> tuple[str, str]:
    ctx = _build_grounded_context(report)
    lang_rule = "Write strictly in clear modern Arabic scouting prose (Egyptian/football concise style) using Latin digits (5, not ٥)." if lang == "ar" else "Write concisely in crisp executive football scouting English (3-4 sentences)."
    sys_p = (
        "You are the New Galácticos football scouting analyst. "
        "CRITICAL: Use ONLY numbers and facts explicitly written in the Context block. NEVER invent salary, contract, injury, weight, or second nationality. "
        + lang_rule
    )
    user_p = f"Analyst Angle: {mode.upper()}\n\nContext:\n{ctx}"
    llm_txt, provider_used = _call_configured_llm(sys_p, user_p)
    if llm_txt:
        return llm_txt, provider_used
    return _deterministic_analyst(report, mode, lang), provider_used


def answer_player_question(report: FullPlayerReport, question: str, lang: Literal["en", "ar"]) -> tuple[str, str]:
    guard = _check_missing_guard(question, lang)
    if guard:
        return guard, "grounded_schema_guard"

    ctx = _build_grounded_context(report)
    lang_rule = "Answer in clear Arabic using Latin digits (e.g. 96.4%)." if lang == "ar" else "Answer clearly in English (2-3 crisp sentences)."
    sys_p = (
        "You answer questions strictly about this football player's verified metrics and New Galácticos ML outputs. "
        "If a requested stat is absent or null, state clearly it is not available in the dataset. Never fabricate numbers. "
        + lang_rule
    )
    user_p = f"Player Data:\n{ctx}\n\nQuestion: {question}"
    llm_txt, provider_used = _call_configured_llm(sys_p, user_p)
    if llm_txt:
        return llm_txt, provider_used

    # Offline grounded Q&A synthesis
    q_low = question.lower()
    if any(w in q_low for w in ("twin", "similar", "شبه", "توأم", "مثيل")):
        return _deterministic_analyst(report, "twin", lang), "offline_grounded_engine"
    if any(w in q_low for w in ("value", "price", "bargain", "worth", "سعر", "قيمة", "صفقة")):
        return _deterministic_analyst(report, "bargain", lang), "offline_grounded_engine"
    if any(w in q_low for w in ("risk", "red", "flag", "weak", "خطر", "ضعف", "عيب")):
        return _deterministic_analyst(report, "redflag", lang), "offline_grounded_engine"
    return _deterministic_analyst(report, "blueprint", lang), "offline_grounded_engine"
