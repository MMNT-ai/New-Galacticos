"""Multi-round LiteLLM conversational orchestrator with same-provider auto-failover & RAG grounding."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable, Optional

from backend.app.core.config import settings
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
from modules.agent_rag.services.llm_router import _build_litellm_kwargs, is_local_ollama_url
from backend.app.services.ml_service import MLScoutingService
from backend.app.services.photo_index import PhotoIndex
from modules.agent_rag.services.scouting_rag import ScoutingRAGIndex
from .nlp_utils import _strip_think_tags
from .offline_engine import _run_offline_deterministic_agent
from .prompts import AGENT_SYSTEM_PROMPT, AGENT_TOOLS_SCHEMA
from .tools import _execute_tool

logger = logging.getLogger(__name__)


def run_scouting_agent_chat(
    messages: list[AgentChatMessage],
    *,
    lang: str,
    active_player_id: Optional[int],
    active_dataset: DatasetPoolKind,
    max_tool_rounds: int,
    repo: PlayerCSVRepository,
    ml: MLScoutingService,
    photos: PhotoIndex,
    rag: ScoutingRAGIndex,
    report_builder: Callable[[int], Any],
) -> AgentChatResponse:
    """Execute a full multi-turn conversational Scouting Agent turn (LiteLLM + RAG + Tools -> Offline fallback)."""
    latest_user = ""
    for m in reversed(messages):
        if m.role == "user":
            latest_user = m.content.strip()
            break

    rt = settings.get_ai_runtime()
    api_key = str(rt.get("api_key") or "").strip()
    provider = str(rt.get("provider") or "none")
    base_url = rt.get("base_url")
    model_id = str(rt.get("model") or rt.get("model_name") or "").strip()
    can_call_llm = (provider != "none") and (bool(api_key) or is_local_ollama_url(base_url))

    if not can_call_llm or not model_id:
        return _run_offline_deterministic_agent(
            latest_user,
            lang=lang,
            active_player_id=active_player_id,
            active_dataset=active_dataset,
            repo=repo,
            ml=ml,
            rag=rag,
            report_builder=report_builder,
            history=messages,
        )

    # Pre-fetch lightweight local RAG context to ground the LLM immediately
    rag_docs = rag.search_knowledge(latest_user, top_k=2)
    rag_sources = [d["source"] for d in rag_docs]
    rag_context_str = "\n".join(f"- [{d['source']}]: {d['text']}" for d in rag_docs) if rag_docs else "None"

    active_ctx = ""
    if active_player_id is not None:
        ap = repo.resolve_player(player_id=active_player_id, dataset="all")
        if ap is not None:
            active_ctx = f"\nActive player currently open on screen: {ap.name} (player_id={ap.player_id}, {ap.team}, {ap.league})."

    sys_msg = (
        f"{AGENT_SYSTEM_PROMPT}\n"
        f"Preferred UI language: {'Arabic' if lang == 'ar' else 'English'}. Active dataset pill: {active_dataset}.{active_ctx}\n\n"
        f"Relevant Local RAG Knowledge:\n{rag_context_str}"
    )

    llm_messages: list[dict[str, Any]] = [{"role": "system", "content": sys_msg}]
    for msg in messages[-14:]:
        llm_messages.append({"role": msg.role, "content": msg.content})

    traces: list[AgentToolTrace] = []
    rec_players: list[PlayerSummary] = []
    sim_items: list[StyleTwinItem] = []
    comp_list: list[ComparePlayersResponse] = []

    # Build smart same-provider failover chain when primary model hits 503/429 queue overload (e.g. NVIDIA NIM kimi queue)
    candidate_models: list[str] = [model_id]
    b_low = str(base_url or "").lower()
    if "nvidia.com" in b_low:
        avail = set(rt.get("available_models") or [])
        nim_fast_fallbacks = [
            "nvidia/nemotron-3.5-lightning-30b-a3b",
            "qwen/qwen4-35b-a3b",
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
            "z-ai/glm-5.3-flash",
            "minimaxai/minimax-m3.1-flash",
            "nvidia/nemotron-3.5-bolt-e4b",
        ]
        for fb in nim_fast_fallbacks:
            if fb != model_id and (not avail or fb in avail):
                candidate_models.append(fb)
        candidate_models = candidate_models[:3]

    def _call_with_failover(
        msgs: list[dict[str, Any]],
        *,
        with_tools: bool,
        active_model: str,
        temp: float = 0.3,
    ) -> tuple[Any, str]:
        import litellm

        ordered = [active_model] + [m for m in candidate_models if m != active_model]
        last_err: Optional[Exception] = None
        for idx_m, cand_m in enumerate(ordered):
            kw = _build_litellm_kwargs(
                provider=provider,
                api_key=api_key or None,
                base_url=base_url,
                model_id=cand_m,
                messages=msgs,
                temperature=temp,
                max_tokens=1600,
                timeout=35 if idx_m == 0 and len(ordered) > 1 else 60,
            )
            kw["num_retries"] = 0
            if with_tools:
                kw["tools"] = AGENT_TOOLS_SCHEMA
                kw["tool_choice"] = "auto"
            try:
                return litellm.completion(**kw), cand_m
            except Exception as exc:
                last_err = exc
                err_s = str(exc).lower()
                is_queue_or_rate = any(
                    k in err_s
                    for k in ("503", "429", "serviceunavailable", "ratelimit", "queue", "max_wait_ms", "timeout", "overloaded")
                )
                if is_queue_or_rate and idx_m + 1 < len(ordered):
                    logger.warning(
                        "LLM model `%s` busy/unavailable (%s); auto-failing over to `%s`.",
                        cand_m,
                        type(exc).__name__,
                        ordered[idx_m + 1],
                    )
                    continue
                if with_tools and not is_queue_or_rate:
                    # Endpoint may reject `tools` parameter -> retry once as plain chat on same model
                    logger.info("Tool-calling call rejected on `%s` (%s); retrying plain chat.", cand_m, type(exc).__name__)
                    kw.pop("tools", None)
                    kw.pop("tool_choice", None)
                    try:
                        return litellm.completion(**kw), cand_m
                    except Exception as exc2:
                        last_err = exc2
                        if idx_m + 1 < len(ordered):
                            continue
                raise
        raise last_err or RuntimeError("All candidate LLM models failed.")

    try:
        import litellm

        litellm.suppress_debug_info = True
        active_model_used = model_id
        final_reply = ""
        seen_tool_sigs: set[str] = set()
        for _round in range(max_tool_rounds):
            resp, active_model_used = _call_with_failover(
                llm_messages,
                with_tools=True,
                active_model=active_model_used,
                temp=0.3,
            )
            choice = resp.choices[0]
            msg_obj = choice.message
            tool_calls = getattr(msg_obj, "tool_calls", None) or []
            content_text = str(getattr(msg_obj, "content", "") or "")

            if not tool_calls:
                final_reply = _strip_think_tags(content_text)
                break

            # Guard against models looping the exact same tool call repeatedly (e.g. inkling-2-mini)
            fresh_calls = []
            for tc in tool_calls[:4]:
                sig = f"{tc.function.name}:{tc.function.arguments or '{}'}"
                if sig not in seen_tool_sigs:
                    seen_tool_sigs.add(sig)
                    fresh_calls.append(tc)
            if not fresh_calls:
                logger.info("Model `%s` repeated identical tool calls; breaking to final synthesis.", active_model_used)
                break

            # Append assistant message with tool_calls
            llm_messages.append(
                {
                    "role": "assistant",
                    "content": _strip_think_tags(content_text),
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in fresh_calls
                    ],
                }
            )

            for tc in fresh_calls:
                fn_name = tc.function.name
                try:
                    fn_args = json.loads(tc.function.arguments or "{}")
                    if not isinstance(fn_args, dict):
                        fn_args = {}
                except Exception:
                    fn_args = {}
                summary, payload = _execute_tool(
                    fn_name,
                    fn_args,
                    repo=repo,
                    ml=ml,
                    rag=rag,
                    report_builder=report_builder,
                    collected_players=rec_players,
                    collected_similar=sim_items,
                    collected_comparison=comp_list,
                    collected_rag=rag_sources,
                    active_player_id=active_player_id,
                )
                traces.append(AgentToolTrace(tool=fn_name, arguments=fn_args, summary=summary))
                llm_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": fn_name,
                        "content": json.dumps(payload, ensure_ascii=False)[:10000],
                    }
                )

        if not final_reply:
            # Final synthesis turn without tools
            resp2, active_model_used = _call_with_failover(
                llm_messages,
                with_tools=False,
                active_model=active_model_used,
                temp=0.25,
            )
            final_reply = _strip_think_tags(str(getattr(resp2.choices[0].message, "content", "") or ""))

        # If model emitted ONLY leaked tool-call tags (so cleaned final_reply is empty), synthesize cleanly from verified results!
        if not final_reply:
            is_ar_fb = lang == "ar" or bool(re.search(r"[\u0600-\u06FF]", latest_user))
            if rec_players:
                uniq_fb: list[PlayerSummary] = []
                seen_fb: set[int] = set()
                for p in rec_players:
                    if p.player_id not in seen_fb:
                        seen_fb.add(p.player_id)
                        uniq_fb.append(p)
                hdr = f"### {'اللاعبين المطابقين لـ' if is_ar_fb else 'Matching Players for'} `{latest_user}`"
                fb_lines = [hdr, ""]
                for i, p in enumerate(uniq_fb[:6], 1):
                    mv_s = f"€{p.market_value_eur/1e6:.1f}M" if p.market_value_eur else "—"
                    fb_lines.append(
                        f"{i}. **{p.name}** ({p.team} · {p.league}, Age {p.age or '—'}, {mv_s}) — "
                        f"Rating **{p.rating or '—'}** · G/90 `{p.goals_p90}` · A/90 `{p.assists_p90}`"
                    )
                final_reply = "\n".join(fb_lines)
            else:
                raise RuntimeError("Empty or raw-tag-only reply from LLM")

        model_label = (
            f"litellm:{active_model_used} (auto-failover from {model_id})"
            if active_model_used != model_id
            else f"litellm:{active_model_used or provider}"
        )

        # Deduplicate recommended players
        uniq_players: list[PlayerSummary] = []
        seen_ids: set[int] = set()
        for p in rec_players:
            if p.player_id not in seen_ids:
                seen_ids.add(p.player_id)
                uniq_players.append(p)

        is_ar = lang == "ar" or bool(re.search(r"[\u0600-\u06FF]", latest_user))
        followups: list[str] = []
        if len(uniq_players) >= 2:
            followups.append(
                f"قارن بين {uniq_players[0].name} و {uniq_players[1].name}"
                if is_ar
                else f"Compare {uniq_players[0].name} vs {uniq_players[1].name}"
            )
        if uniq_players:
            followups.append(
                f"هات تقرير {uniq_players[0].name} الكامل"
                if is_ar
                else f"Give me the full tactical breakdown of {uniq_players[0].name}"
            )

        return AgentChatResponse(
            reply=final_reply,
            provider_used=model_label,
            tools_called=traces,
            recommended_players=uniq_players[:6],
            similar_results=sim_items[:8],
            comparison=(comp_list[-1] if comp_list else None),
            rag_sources=rag_sources,
            suggested_followups=followups[:3],
        )
    except Exception as exc:
        logger.warning("Live LLM Agent failed (%s); falling back to grounded offline agent.", exc)
        fallback = _run_offline_deterministic_agent(
            latest_user,
            lang=lang,
            active_player_id=active_player_id,
            active_dataset=active_dataset,
            repo=repo,
            ml=ml,
            rag=rag,
            report_builder=report_builder,
            history=messages,
        )
        fallback.provider_used = f"grounded_offline_fallback ({type(exc).__name__})"
        return fallback
