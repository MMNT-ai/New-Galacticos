"""Application configuration, BOM-safe .env loading, and flexible AI API key state for New Galácticos."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Literal, Optional


ROOT_DIR = Path(__file__).resolve().parents[4]
AIProviderKind = Literal["gemini", "openai_compatible", "none"]


def _load_dotenv_bom_safe(env_path: Path) -> None:
    if not env_path.is_file():
        return
    try:
        content = env_path.read_text(encoding="utf-8-sig")
    except OSError:
        return
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip().lstrip("\ufeff")
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ and val:
            os.environ[key] = val


_load_dotenv_bom_safe(ROOT_DIR / ".env")


def _resolve_path(env_name: str, default_rel: str) -> Path:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return (ROOT_DIR / default_rel).resolve()
    p = Path(raw)
    return p.resolve() if p.is_absolute() else (ROOT_DIR / p).resolve()


@dataclass
class AppSettings:
    root_dir: Path = ROOT_DIR
    nextgen_csv: Path = field(default_factory=lambda: _resolve_path("SCOUTING_NEXTGEN_CSV", "data/nextgen-players-all-4830cb4d.csv"))
    master_outfield_csv: Path = field(default_factory=lambda: _resolve_path("SCOUTING_MASTER_OUTFIELD_CSV", "modules/ml_dl/Data/master_players_outfield_clean.csv"))
    master_profiles_csv: Path = field(default_factory=lambda: _resolve_path("SCOUTING_MASTER_PROFILES_CSV", "modules/ml_dl/Data/master_players_profiles.csv"))
    ml_dir: Path = field(default_factory=lambda: (ROOT_DIR / "modules" / "ml_dl").resolve())
    ml_artifacts_dir: Path = field(default_factory=lambda: _resolve_path("ML_ARTIFACTS_DIR", "modules/ml_dl/artifacts"))
    pitch_replay_dir: Path = field(default_factory=lambda: (ROOT_DIR / "modules" / "cv" / "step_04_event_extraction_and_41_features" / "pitch_replay").resolve())
    jobs_dir: Path = field(default_factory=lambda: _resolve_path("JOBS_STORAGE_DIR", "apps/backend/data/jobs"))
    photos_dir: Path = field(default_factory=lambda: _resolve_path("PHOTOS_INDEX_DIR", "apps/backend/data/photos"))
    ai_config_file: Path = field(default_factory=lambda: _resolve_path("AI_CONFIG_STORAGE_FILE", "apps/backend/data/ai_config.local.json"))
    cors_origins: list[str] = field(
        default_factory=lambda: [
            o.strip()
            for o in os.environ.get(
                "CORS_ORIGINS",
                "http://localhost:3010,http://127.0.0.1:3010",
            ).split(",")
            if o.strip()
        ]
    )
    max_upload_mb: int = field(default_factory=lambda: int(os.environ.get("MAX_UPLOAD_MB", "500")))
    gemini_model_lookup: str = field(default_factory=lambda: os.environ.get("GEMINI_LOOKUP_MODEL", "gemini-3.5-flash"))
    gemini_model_vlm: str = field(default_factory=lambda: os.environ.get("GEMINI_VLM_MODEL", "gemini-3.5-flash"))

    _lock: RLock = field(default_factory=RLock, init=False, repr=False)
    _runtime_provider: AIProviderKind = field(default="none", init=False, repr=False)
    _runtime_ai_key: str | None = field(default=None, init=False, repr=False)
    _runtime_base_url: str | None = field(default=None, init=False, repr=False)
    _runtime_model: str | None = field(default=None, init=False, repr=False)
    _runtime_gemini_key: str | None = field(default=None, init=False, repr=False)
    _last_verified: bool | None = field(default=None, init=False, repr=False)
    _last_verify_message: str | None = field(default=None, init=False, repr=False)
    _available_models: list[str] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        gem_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        ai_key = (os.environ.get("AI_API_KEY") or "").strip()
        env_prov = (os.environ.get("AI_PROVIDER") or "").strip().lower()
        env_base = (os.environ.get("AI_BASE_URL") or "").strip() or None
        env_model = (os.environ.get("AI_MODEL") or "").strip() or None

        if gem_key:
            self._runtime_gemini_key = gem_key
        if ai_key:
            self._runtime_ai_key = ai_key
            self._runtime_provider = "openai_compatible" if env_prov == "openai_compatible" else "gemini"
            if self._runtime_provider == "gemini" and not self._runtime_gemini_key:
                self._runtime_gemini_key = ai_key
        elif gem_key:
            self._runtime_ai_key = gem_key
            self._runtime_provider = "gemini"

        self._runtime_base_url = env_base
        self._runtime_model = env_model or (self.gemini_model_lookup if self._runtime_provider == "gemini" else "gpt-4o-mini")
        self._load_persisted_ai_config()

    def _is_default_live_config_under_pytest(self) -> bool:
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            return False
        default_live = (ROOT_DIR / "apps" / "backend" / "data" / "ai_config.local.json").resolve()
        try:
            return self.ai_config_file.resolve() == default_live
        except OSError:
            return True

    def _load_persisted_ai_config(self) -> None:
        """Restore the user's saved AI provider & API key across restarts from local gitignored JSON."""
        if self._is_default_live_config_under_pytest():
            return
        cfg_path = self.ai_config_file
        if not cfg_path.is_file():
            return
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(data, dict):
            return
        prov = str(data.get("provider") or "none").strip().lower()
        if prov not in ("gemini", "openai_compatible"):
            return
        api_key = self._clean_api_key(data.get("api_key"))
        base_url = (str(data.get("base_url") or "").strip()) or None
        model_name = (str(data.get("model_name") or "").strip()) or None
        is_ollama = bool(base_url and ("11434" in base_url or "ollama" in base_url.lower()))
        if not api_key and not is_ollama:
            return
        self.set_ai_config(
            provider=prov,  # type: ignore[arg-type]
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            persist=False,
        )
        saved_models = data.get("available_models")
        if isinstance(saved_models, list):
            with self._lock:
                self._available_models = [str(m) for m in saved_models if m][:60]

    def _save_persisted_ai_config(self) -> None:
        """Atomically persist active AI config to local gitignored JSON (or delete when cleared)."""
        if self._is_default_live_config_under_pytest():
            return
        cfg_path = self.ai_config_file
        with self._lock:
            prov = self._runtime_provider
            key = self._runtime_ai_key
            base = self._runtime_base_url
            model = self._runtime_model
            models = list(self._available_models[:60])
        try:
            if prov == "none" or not key:
                if cfg_path.is_file():
                    cfg_path.unlink()
                return
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "provider": prov,
                "api_key": key,
                "base_url": base,
                "model_name": model,
                "available_models": models,
            }
            tmp_path = cfg_path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp_path, cfg_path)
        except OSError:
            pass

    def get_gemini_api_key(self) -> str | None:
        with self._lock:
            if self._runtime_gemini_key:
                return self._runtime_gemini_key
            if self._runtime_provider == "gemini" and self._runtime_ai_key:
                return self._runtime_ai_key
            env_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            return env_key.strip() if env_key and env_key.strip() else None

    def set_gemini_api_key(self, api_key: str | None) -> None:
        cleaned = self._clean_api_key(api_key)
        if not cleaned:
            self.set_ai_config(provider="none", api_key=None)
            return
        self.set_ai_config(provider="gemini", api_key=cleaned)

    @staticmethod
    def _clean_api_key(raw: str | None) -> str | None:
        if not raw:
            return None
        s = raw.strip().strip('"').strip("'").strip()
        if s.lower().startswith("bearer "):
            s = s[7:].strip()
        return s or None

    def masked_gemini_key(self) -> dict[str, object]:
        key = self.get_gemini_api_key()
        if not key:
            return {"configured": False, "masked_key": None, "source": "none"}
        tail = key[-4:] if len(key) >= 4 else "****"
        src = "env" if (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")) == key else "ui_session"
        return {"configured": True, "masked_key": f"••••••••{tail}", "source": src}

    def set_ai_config(
        self,
        *,
        provider: AIProviderKind,
        api_key: str | None,
        base_url: str | None = None,
        model_name: str | None = None,
        persist: bool = True,
    ) -> None:
        with self._lock:
            eff_provider = provider
            eff_base = (base_url or "").strip() or None
            eff_model = (model_name or "").strip() or None
            is_local_ollama = bool(eff_base and ("11434" in eff_base or "ollama" in eff_base.lower()))

            cleaned = self._clean_api_key(api_key)
            # Local Ollama does not require a real API key
            if is_local_ollama and not cleaned and provider != "none":
                cleaned = "ollama"
            # When updating model/base_url while an external key is already active, keep existing key unless clearing ("none")
            if provider != "none" and not cleaned and self._runtime_ai_key:
                cleaned = self._runtime_ai_key
            if provider == "none" or not cleaned:
                self._runtime_provider = "none"
                self._runtime_ai_key = None
                self._runtime_base_url = None
                self._runtime_model = None
                self._runtime_gemini_key = None
                self._last_verified = None
                self._last_verify_message = None
                self._available_models = []
                if persist:
                    self._save_persisted_ai_config()
                return

            # Auto-detect unmistakable API key prefixes so users don't get stuck on wrong provider presets
            if cleaned.startswith("gsk_"):
                eff_provider = "openai_compatible"
                if not eff_base or any(h in eff_base for h in ("openrouter", "openai.com", "cerebras", "mistral", "sambanova", "huggingface", "11434")):
                    eff_base = "https://api.groq.com/openai/v1"
                if not eff_model or "gemini" in eff_model or eff_model.startswith("gpt-"):
                    eff_model = "llama-3.3-70b-versatile"
            elif cleaned.startswith("sk-or-"):
                eff_provider = "openai_compatible"
                if not eff_base or any(h in eff_base for h in ("groq", "openai.com", "cerebras", "mistral", "sambanova", "huggingface", "11434")):
                    eff_base = "https://openrouter.ai/api/v1"
                if not eff_model or eff_model.startswith("gemini"):
                    eff_model = "google/gemini-3.5-flash"
            elif cleaned.startswith("nvapi-"):
                eff_provider = "openai_compatible"
                if not eff_base or "nvidia.com" not in eff_base:
                    eff_base = "https://integrate.api.nvidia.com/v1"
                if not eff_model or "gemini" in eff_model or eff_model.startswith("gpt-"):
                    eff_model = "meta/llama-3.3-70b-instruct"
            elif cleaned.startswith("csk-"):
                eff_provider = "openai_compatible"
                if not eff_base or "cerebras" not in eff_base:
                    eff_base = "https://api.cerebras.ai/v1"
                if not eff_model or "gemini" in eff_model or eff_model.startswith("gpt-"):
                    eff_model = "llama-3.3-70b"
            elif cleaned.startswith("hf_"):
                eff_provider = "openai_compatible"
                if not eff_base or "huggingface" not in eff_base:
                    eff_base = "https://router.huggingface.co/v1"
                if not eff_model or "gemini" in eff_model or eff_model.startswith("gpt-"):
                    eff_model = "meta-llama/Llama-3.3-70B-Instruct"
            elif cleaned.startswith("AIza"):
                eff_provider = "gemini"
                eff_base = None
                if not eff_model or "/" in eff_model or eff_model.startswith("llama") or eff_model.startswith("gpt-"):
                    eff_model = self.gemini_model_lookup
            elif cleaned.startswith("sk-proj-") or cleaned.startswith("sk-svcacct-") or (cleaned.startswith("sk-") and not eff_base):
                eff_provider = "openai_compatible"
                if not eff_base or any(h in eff_base for h in ("groq.com", "openrouter.ai", "cerebras", "mistral", "sambanova", "huggingface", "11434")):
                    eff_base = "https://api.openai.com/v1"
                if not eff_model or "gemini" in eff_model or "llama" in eff_model or "/" in eff_model:
                    eff_model = "gpt-4o-mini"

            self._runtime_provider = eff_provider
            self._runtime_ai_key = cleaned
            self._runtime_base_url = eff_base
            self._runtime_model = eff_model or (
                self.gemini_model_lookup if eff_provider == "gemini" else "gpt-4o-mini"
            )
            if eff_provider == "gemini":
                self._runtime_gemini_key = cleaned
            else:
                self._runtime_gemini_key = (os.environ.get("GEMINI_API_KEY") or "").strip() or None
            self._last_verified = None
            self._last_verify_message = None
            if persist:
                self._save_persisted_ai_config()

    def _record_verify(self, ok: bool, msg: str, models: list[str] | None = None) -> tuple[bool, str]:
        with self._lock:
            self._last_verified = ok
            self._last_verify_message = msg
            if models is not None:
                self._available_models = models[:60]
        if ok and self._runtime_provider != "none" and self._runtime_ai_key:
            self._save_persisted_ai_config()
        return ok, msg

    @staticmethod
    def _discover_gemini_models(key: str) -> tuple[list[str], str | None]:
        """Fetch live generateContent-capable models directly from Google Gemini API."""
        try:
            from google import genai
        except ImportError as exc:
            return [], f"google-genai package missing: {exc}"
        try:
            client = genai.Client(api_key=key)
            raw_ids: list[str] = []
            for m in client.models.list():
                name = str(getattr(m, "name", "") or "")
                if name.startswith("models/"):
                    name = name[7:]
                if not name or not (name.startswith("gemini-") or name.startswith("gemma-")):
                    continue
                low = name.lower()
                if any(tok in low for tok in ("embedding", "imagen", "veo", "aqa", "tts", "audio", "robotics", "computer-use", "-image", "nano-banana", "live-preview", "omni-")):
                    continue
                methods = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
                if methods and not any("generatecontent" in str(a).lower() for a in methods):
                    continue
                raw_ids.append(name)
            priority = (
                "gemini-3.8-flash",
                "gemini-3.6-flash",
                "gemini-3.5-flash",
                "gemini-4-hydrogen",
                "gemini-helium",
                "gemini-3.5-flash-lite",
                "gemma-4-31b-it",
                "gemma-4-26b-a4b-it",
                "gemini-2.5-flash",
                "gemini-2.5-flash-lite",
            )
            ranked = [p for p in priority if p in raw_ids]
            rest = sorted([r for r in set(raw_ids) if r not in ranked], reverse=True)
            return ranked + rest, None
        except Exception as exc:
            return [], str(exc)[:220]

    def list_live_models(
        self,
        *,
        provider: AIProviderKind | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> dict[str, object]:
        """Query the provider's live /models endpoint without mutating saved credentials."""
        rt = self.get_ai_runtime()
        cleaned = self._clean_api_key(api_key) or rt.get("api_key")
        eff_prov: AIProviderKind = provider or (rt.get("provider") or "none")  # type: ignore[assignment]
        eff_base = (base_url or "").strip() or rt.get("base_url") or None
        is_local_ollama = bool(eff_base and ("11434" in eff_base or "ollama" in eff_base.lower()))
        if is_local_ollama and not cleaned:
            cleaned = "ollama"

        if cleaned:
            if cleaned.startswith("gsk_"):
                eff_prov = "openai_compatible"
                eff_base = "https://api.groq.com/openai/v1"
            elif cleaned.startswith("sk-or-"):
                eff_prov = "openai_compatible"
                eff_base = "https://openrouter.ai/api/v1"
            elif cleaned.startswith("nvapi-"):
                eff_prov = "openai_compatible"
                eff_base = "https://integrate.api.nvidia.com/v1"
            elif cleaned.startswith("csk-"):
                eff_prov = "openai_compatible"
                eff_base = "https://api.cerebras.ai/v1"
            elif cleaned.startswith("hf_"):
                eff_prov = "openai_compatible"
                eff_base = "https://router.huggingface.co/v1"
            elif cleaned.startswith("AIza"):
                eff_prov = "gemini"
                eff_base = None
            elif cleaned.startswith("sk-proj-") or cleaned.startswith("sk-svcacct-"):
                eff_prov = "openai_compatible"
                if not eff_base:
                    eff_base = "https://api.openai.com/v1"

        if (not cleaned and not is_local_ollama) or eff_prov == "none":
            return {
                "provider": eff_prov,
                "models": [],
                "fetched_live": False,
                "error": "Paste or save an API key first (or choose Ollama Local) to fetch live available models.",
            }

        if eff_prov == "gemini":
            models, err = self._discover_gemini_models(cleaned or "")
            if models:
                with self._lock:
                    if rt.get("api_key") == cleaned:
                        self._available_models = models[:60]
                return {"provider": "gemini", "models": models[:60], "fetched_live": True, "error": None}
            return {"provider": "gemini", "models": [], "fetched_live": False, "error": err or "Could not fetch Gemini models."}

        base = (eff_base or "https://api.openai.com/v1").rstrip("/")
        models = self._discover_openai_models(base, cleaned or "ollama")
        if not models and is_local_ollama:
            try:
                ollama_root = base[:-3] if base.endswith("/v1") else base
                req_ol = urllib.request.Request(f"{ollama_root}/api/tags", method="GET")
                with urllib.request.urlopen(req_ol, timeout=5) as resp:
                    odata = json.loads(resp.read().decode("utf-8"))
                models = [str(m.get("name")) for m in (odata.get("models") or []) if isinstance(m, dict) and m.get("name")]
            except Exception:
                models = []
        if models:
            with self._lock:
                if rt.get("api_key") == cleaned or is_local_ollama:
                    self._available_models = models[:60]
            return {"provider": "openai_compatible", "models": models[:60], "fetched_live": True, "error": None}
        return {
            "provider": "openai_compatible",
            "models": [],
            "fetched_live": False,
            "error": (
                "Ollama not detected on localhost:11434 — start Ollama (`ollama serve`) or pick a cloud free provider."
                if is_local_ollama
                else f"Could not fetch live models from {base}/models (check API key or base URL)."
            ),
        }

    @staticmethod
    def _discover_openai_models(base: str, key: str) -> list[str]:
        """Fetch active chat-capable models from GET {base}/models using the provided API key."""
        models_url = f"{base[:-17]}/models" if base.endswith("/chat/completions") else f"{base}/models"
        req = urllib.request.Request(
            models_url,
            headers={
                "Authorization": f"Bearer {key}",
                "User-Agent": "Mozilla/5.0 (compatible; NewGalacticos/2.0)",
                "HTTP-Referer": "http://localhost:3010",
                "X-Title": "New Galacticos",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return []

        raw_list = data.get("data") if isinstance(data, dict) else None
        if not isinstance(raw_list, list):
            return []

        skip_tokens = (
            "whisper", "tts", "dall-e", "embedding", "moderation", "guard",
            "transcribe", "realtime", "audio", "image", "sora", "babbage", "davinci", "search-preview",
            ":batch", "nano-banana",
        )
        priority_order = (
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "meta/llama-3.3-70b-instruct",
            "meta/llama-3.1-70b-instruct",
            "qwen/qwen2.5-72b-instruct",
            "nvidia/llama-3.1-nemotron-70b-instruct",
            "google/gemini-2.5-flash",
            "openai/gpt-5.4-mini",
            "openai/gpt-4o-mini",
            "google/gemma-4-31b-it:free",
            "google/gemma-4-26b-a4b-it:free",
            "meta-llama/llama-4-scout-17b-16e-instruct",
            "qwen/qwen3-32b",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "gpt-4o-mini",
            "gpt-4.1-mini",
            "gpt-4.1-nano",
            "gpt-4o",
            "meta-llama/llama-3.3-70b-instruct:free",
            "deepseek/deepseek-chat-v3-0324:free",
        )
        ids: list[str] = []
        for item in raw_list:
            mid = str(item.get("id") or "") if isinstance(item, dict) else ""
            if not mid or mid.startswith("~"):
                continue
            low = mid.lower()
            if any(tok in low for tok in skip_tokens):
                continue
            ids.append(mid)

        ranked: list[str] = [p for p in priority_order if p in ids]
        free_or_mini = [m for m in ids if (":free" in m.lower() or "mini" in m.lower() or "instant" in m.lower()) and m not in ranked]
        rest = [m for m in ids if m not in ranked and m not in free_or_mini]
        return ranked + free_or_mini + rest

    @staticmethod
    def _ping_openai_chat(url: str, key: str, model_id: str) -> tuple[bool, int, str]:
        payload = json.dumps({
            "model": model_id,
            "messages": [{"role": "user", "content": "OK"}],
            "max_tokens": 5,
            "temperature": 0,
        }).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
                "User-Agent": "Mozilla/5.0 (compatible; NewGalacticos/2.0)",
                "HTTP-Referer": "http://localhost:3010",
                "X-Title": "New Galacticos",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                return (200 <= resp.status < 300), resp.status, "OK"
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:260]
            except Exception:
                pass
            return False, exc.code, (err_body or str(exc.reason))
        except Exception as exc:
            return False, 0, str(exc)

    def verify_ai_connection(self) -> tuple[bool, str]:
        """Run a unified, fast 1-turn live check through LiteLLM (<=12s, zero retries)."""
        from ..services.llm_router import is_local_ollama_url, llm_ping

        rt = self.get_ai_runtime()
        prov = rt.get("provider") or "none"
        key = rt.get("api_key")
        base = (rt.get("base_url") or "").strip() or None
        is_ollama = is_local_ollama_url(base)
        if prov == "none" or (not key and not is_ollama):
            return self._record_verify(True, "Offline grounded analytics active (no external API key required).", [])

        discovered_res = self.list_live_models(provider=prov, api_key=key, base_url=base)  # type: ignore[arg-type]
        discovered = list(discovered_res.get("models") or [])  # type: ignore[arg-type]

        chosen = rt.get("model") or ("gemini-2.5-flash" if prov == "gemini" else (discovered[0] if discovered else "llama-3.3-70b-versatile"))
        ok, err_msg = llm_ping(
            provider=prov,
            api_key=key,
            base_url=base,
            model_id=chosen,
            timeout=12,
        )
        if ok:
            models_out = list(dict.fromkeys([chosen] + discovered))
            label = "Google Gemini" if prov == "gemini" else (base or "LiteLLM")
            return self._record_verify(True, f"Connected via LiteLLM to {label} using `{chosen}`.", models_out)

        up = err_msg.upper()
        if "401" in up or "API_KEY_INVALID" in up or "INVALID_API_KEY" in up or "UNAUTHORIZED" in up:
            return self._record_verify(False, f"Invalid or revoked API key for `{chosen}`. Check the key and retry.", discovered)
        if "FREE TIER" in up or "BILLING" in up or "PROJECT-UNAVAILABLE" in up:
            return self._record_verify(
                False,
                "Google AI Studio rejected Free Tier for this key (403). Switch to Groq Free, Cerebras Free, Mistral Free, OpenRouter, or Ollama Local right here.",
                discovered,
            )

        if any(tok in up for tok in ("404", "NOT_FOUND", "MODEL_NOT_FOUND", "DOES NOT EXIST", "400", "403")) and discovered:
            for alt in [m for m in discovered if m != chosen][:2]:
                ok_alt, _ = llm_ping(provider=prov, api_key=key, base_url=base, model_id=alt, timeout=12)
                if ok_alt:
                    with self._lock:
                        self._runtime_model = alt
                    return self._record_verify(
                        True,
                        f"Model `{chosen}` was unavailable on your key, so LiteLLM auto-switched to `{alt}`!",
                        discovered,
                    )

        if "429" in up or "RESOURCE_EXHAUSTED" in up or "RATE LIMIT" in up or "QUOTA" in up:
            return self._record_verify(
                False,
                f"Quota / rate limit reached (429) for `{chosen}`. Pick another live model from the dropdown or switch to Groq / Cerebras / Mistral Free.",
                discovered,
            )

        return self._record_verify(False, f"LiteLLM connection failed for `{chosen}`: {err_msg[:260]}", discovered)

    def get_ai_runtime(self) -> dict[str, object]:
        with self._lock:
            return {
                "provider": self._runtime_provider,
                "api_key": self._runtime_ai_key,
                "base_url": self._runtime_base_url,
                "model": self._runtime_model,
                "available_models": list(self._available_models),
            }

    def ai_status(self) -> dict[str, object]:
        with self._lock:
            key = self._runtime_ai_key
            if not key or self._runtime_provider == "none":
                return {
                    "configured": False,
                    "provider": "none",
                    "masked_key": None,
                    "base_url": self._runtime_base_url,
                    "model_name": self._runtime_model,
                    "source": "none",
                    "verified": self._last_verified,
                    "verify_message": self._last_verify_message,
                    "available_models": [],
                }
            tail = key[-4:] if len(key) >= 4 else "****"
            env_key = os.environ.get("AI_API_KEY") or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            src = "env" if env_key and env_key.strip() == key else "ui_session"
            return {
                "configured": True,
                "provider": self._runtime_provider,
                "masked_key": f"••••••••{tail}",
                "base_url": self._runtime_base_url,
                "model_name": self._runtime_model,
                "source": src,
                "verified": self._last_verified,
                "verify_message": self._last_verify_message,
                "available_models": list(self._available_models),
            }


settings = AppSettings()
