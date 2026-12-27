"""Unified LiteLLM provider router for Gemini, Groq, OpenRouter, Cerebras, Mistral, SambaNova, HF, Ollama & OpenAI."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Known provider presets (free-tier friendly + local Ollama + OpenAI)
PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "gemini": {
        "label": "Gemini Free",
        "provider": "gemini",
        "base_url": None,
        "default_model": "gemini-2.5-flash",
        "key_optional": False,
    },
    "groq": {
        "label": "Groq Free",
        "provider": "openai_compatible",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
        "key_optional": False,
    },
    "openrouter": {
        "label": "OpenRouter",
        "provider": "openai_compatible",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "google/gemini-2.5-flash",
        "key_optional": False,
    },
    "nvidia": {
        "label": "NVIDIA NIM",
        "provider": "openai_compatible",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "default_model": "meta/llama-3.3-70b-instruct",
        "key_optional": False,
    },
    "cerebras": {
        "label": "Cerebras Free",
        "provider": "openai_compatible",
        "base_url": "https://api.cerebras.ai/v1",
        "default_model": "llama-3.3-70b",
        "key_optional": False,
    },
    "mistral": {
        "label": "Mistral Free",
        "provider": "openai_compatible",
        "base_url": "https://api.mistral.ai/v1",
        "default_model": "mistral-small-latest",
        "key_optional": False,
    },
    "sambanova": {
        "label": "SambaNova Free",
        "provider": "openai_compatible",
        "base_url": "https://api.sambanova.ai/v1",
        "default_model": "Meta-Llama-3.3-70B-Instruct",
        "key_optional": False,
    },
    "huggingface": {
        "label": "HF Free",
        "provider": "openai_compatible",
        "base_url": "https://router.huggingface.co/v1",
        "default_model": "meta-llama/Llama-3.3-70B-Instruct",
        "key_optional": False,
    },
    "ollama": {
        "label": "Ollama Local",
        "provider": "openai_compatible",
        "base_url": "http://127.0.0.1:11434/v1",
        "default_model": "llama3.2",
        "key_optional": True,
    },
    "openai": {
        "label": "OpenAI",
        "provider": "openai_compatible",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "key_optional": False,
    },
}


def is_local_ollama_url(base_url: Optional[str]) -> bool:
    low = (base_url or "").strip().lower()
    return ("11434" in low) or ("ollama" in low)


def is_slow_reasoning_model(model_id: Optional[str]) -> bool:
    low = (model_id or "").strip().lower()
    return any(
        tok in low
        for tok in ("kimi", "moonshot", "deepseek-r", "-r1", "/r1", "qwq", "thinking", "reason", "inkling", "gpt-oss", "qwen3", "o1", "o3", "o4")
    )


def _strip_chat_suffix(base_url: str) -> str:
    b = base_url.strip().rstrip("/")
    if b.endswith("/chat/completions"):
        b = b[: -len("/chat/completions")]
    return b


@dataclass
class LLMChatResult:
    ok: bool
    content: str = ""
    reasoning: str = ""
    citations: list[dict[str, str]] = field(default_factory=list)
    finish_reason: str = ""
    model_used: str = ""
    error: str = ""


def _build_litellm_kwargs(
    *,
    provider: str,
    api_key: Optional[str],
    base_url: Optional[str],
    model_id: str,
    messages: list[dict[str, Any]],
    temperature: float = 0.1,
    max_tokens: int = 1200,
    timeout: int = 35,
    json_mode: bool = False,
    web_search: bool = False,
) -> dict[str, Any]:
    """Build unified LiteLLM completion kwargs that work reliably across all providers."""
    clean_model = model_id.strip()
    base = _strip_chat_suffix(base_url) if base_url else ""
    is_openrouter = "openrouter.ai" in base.lower()
    is_nvidia = "nvidia.com" in base.lower()
    is_ollama = is_local_ollama_url(base)
    is_reasoning = is_slow_reasoning_model(clean_model)
    eff_timeout = max(timeout, 120) if is_reasoning else timeout

    kwargs: dict[str, Any] = {
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "timeout": eff_timeout,
        "num_retries": 0,
        "drop_params": True,
    }

    if provider == "gemini":
        litellm_model = clean_model if clean_model.startswith("gemini/") else f"gemini/{clean_model}"
        kwargs["model"] = litellm_model
        kwargs["api_key"] = api_key
        if web_search:
            kwargs["tools"] = [{"googleSearch": {}}]
    elif is_openrouter:
        eff = clean_model
        if web_search and ":online" not in eff:
            eff = f"{eff}:online"
        # Use openrouter/ prefix so LiteLLM handles OpenRouter headers & annotations natively
        kwargs["model"] = eff if eff.startswith("openrouter/") else f"openrouter/{eff}"
        kwargs["api_key"] = api_key
        kwargs["extra_headers"] = {
            "HTTP-Referer": "http://localhost:3010",
            "X-Title": "New Galacticos",
        }
        if is_nvidia and ("kimi" in clean_model.lower() or "moonshot" in clean_model.lower()) and max_tokens <= 64:
            # Fast-path verification ping for Kimi on NVIDIA NIM (avoids 45s chain-of-thought on "OK")
            kwargs["extra_body"] = {"chat_template_kwargs": {"thinking": False}}
        extra_body: dict[str, Any] = {}
        if web_search:
            extra_body["plugins"] = [{"id": "web", "max_results": 5}]
        if is_reasoning:
            extra_body["reasoning"] = {"effort": "low"}
        if extra_body:
            kwargs["extra_body"] = extra_body
    else:
        # Uniform OpenAI-compatible routing via openai/<model> + explicit api_base
        # Works cleanly for Groq, Cerebras, Mistral, SambaNova, HuggingFace, Ollama, Together, OpenAI, etc.
        # even for newly released model IDs not yet in LiteLLM's static registry.
        kwargs["model"] = clean_model if clean_model.startswith("openai/") else f"openai/{clean_model}"
        kwargs["api_base"] = base or "https://api.openai.com/v1"
        kwargs["api_key"] = api_key or ("ollama" if is_ollama else "")
        kwargs["extra_headers"] = {
            "HTTP-Referer": "http://localhost:3010",
            "X-Title": "New Galacticos",
        }
        if is_nvidia and ("kimi" in clean_model.lower() or "moonshot" in clean_model.lower()) and max_tokens <= 64:
            # Fast-path verification ping for Kimi on NVIDIA NIM (avoids 45s chain-of-thought on "OK")
            kwargs["extra_body"] = {"chat_template_kwargs": {"thinking": False}}
        elif is_nvidia and "nemotron" in clean_model.lower():
            # Prevent Nemotron NIM models from burning max_tokens on reasoning_content and returning empty content
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    if json_mode and not (is_openrouter and web_search):
        kwargs["response_format"] = {"type": "json_object"}

    return kwargs


def _extract_citations_from_response(resp: Any) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[str] = set()

    def _add(url: str, title: str = "") -> None:
        u = (url or "").strip()
        if u.startswith("http") and u not in seen:
            seen.add(u)
            out.append({"url": u, "title": (title or u).strip()})

    try:
        raw_dict = resp.model_dump() if hasattr(resp, "model_dump") else (dict(resp) if isinstance(resp, dict) else {})
    except Exception:
        raw_dict = {}

    for u in raw_dict.get("citations") or []:
        if isinstance(u, str):
            _add(u)
        elif isinstance(u, dict) and u.get("url"):
            _add(str(u["url"]), str(u.get("title") or ""))

    choices = raw_dict.get("choices") or []
    if choices:
        msg = choices[0].get("message") or {}
        for ann in msg.get("annotations") or []:
            if isinstance(ann, dict):
                uc = ann.get("url_citation")
                if isinstance(uc, dict) and uc.get("url"):
                    _add(str(uc["url"]), str(uc.get("title") or ""))
                elif ann.get("url"):
                    _add(str(ann["url"]), str(ann.get("title") or ""))
        for pf in ("provider_specific_fields",):
            psf = msg.get(pf) or {}
            if isinstance(psf, dict):
                for ann in psf.get("annotations") or []:
                    if isinstance(ann, dict):
                        uc = ann.get("url_citation") or ann
                        if isinstance(uc, dict) and uc.get("url"):
                            _add(str(uc["url"]), str(uc.get("title") or ""))

    # Gemini grounding metadata if surfaced in LiteLLM hidden/provider fields
    for gm_key in ("vertex_ai_grounding_metadata", "grounding_metadata"):
        gm_list = raw_dict.get(gm_key) or []
        if isinstance(gm_list, dict):
            gm_list = [gm_list]
        for gm in gm_list:
            if not isinstance(gm, dict):
                continue
            for ch in gm.get("groundingChunks") or gm.get("grounding_chunks") or []:
                web = ch.get("web") if isinstance(ch, dict) else None
                if isinstance(web, dict) and web.get("uri"):
                    _add(str(web["uri"]), str(web.get("title") or web.get("domain") or ""))

    return out


def llm_chat(
    *,
    provider: str,
    api_key: Optional[str],
    base_url: Optional[str],
    model_id: str,
    messages: list[dict[str, Any]],
    temperature: float = 0.1,
    max_tokens: int = 1200,
    timeout: int = 35,
    json_mode: bool = False,
    web_search: bool = False,
) -> LLMChatResult:
    """Execute a unified chat completion through LiteLLM with safe param dropping & clean extraction."""
    try:
        import litellm

        litellm.drop_params = True
        litellm.suppress_debug_info = True
    except ImportError as exc:
        return LLMChatResult(ok=False, error=f"litellm package not installed: {exc}")

    kwargs = _build_litellm_kwargs(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model_id=model_id,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        json_mode=json_mode,
        web_search=web_search,
    )

    try:
        resp = litellm.completion(**kwargs)
        choice = resp.choices[0]
        msg = choice.message
        raw_content = getattr(msg, "content", None)
        if isinstance(raw_content, list):
            content = "\n".join(str(p.get("text") or "") for p in raw_content if isinstance(p, dict)).strip()
        else:
            content = str(raw_content or "").strip()

        reasoning = str(
            getattr(msg, "reasoning_content", None)
            or getattr(msg, "reasoning", None)
            or ""
        ).strip()
        finish = str(getattr(choice, "finish_reason", "") or "")
        cits = _extract_citations_from_response(resp)

        return LLMChatResult(
            ok=True,
            content=content,
            reasoning=reasoning,
            citations=cits,
            finish_reason=finish,
            model_used=str(getattr(resp, "model", None) or model_id),
        )
    except Exception as exc:
        err_str = str(exc)
        logger.warning("LiteLLM call failed (%s / %s): %s", provider, model_id, err_str[:220])
        return LLMChatResult(ok=False, model_used=model_id, error=err_str[:420])


def llm_ping(
    *,
    provider: str,
    api_key: Optional[str],
    base_url: Optional[str],
    model_id: str,
    timeout: int = 12,
) -> tuple[bool, str]:
    """Fast 1-turn live verification ping through LiteLLM (adaptive timeout for slow Kimi/reasoning models)."""
    slow = is_slow_reasoning_model(model_id)
    ping_timeout = max(timeout, 60) if slow else timeout
    ping_tokens = 64 if slow else 16
    res = llm_chat(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model_id=model_id,
        messages=[{"role": "user", "content": "Reply with: OK"}],
        temperature=0.0,
        max_tokens=ping_tokens,
        timeout=ping_timeout,
        json_mode=False,
        web_search=False,
    )
    if res.ok:
        return True, "OK"
    # If provider rejected chat_template_kwargs on ping, retry cleanly once without extra_body
    if slow and ("400" in res.error or "chat_template_kwargs" in res.error or "extra" in res.error.lower()):
        res2 = llm_chat(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model_id=model_id,
            messages=[{"role": "user", "content": "OK"}],
            temperature=0.0,
            max_tokens=128,
            timeout=ping_timeout,
            json_mode=False,
            web_search=False,
        )
        if res2.ok:
            return True, "OK"
        return False, res2.error
    return False, res.error
