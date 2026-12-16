"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { AlertCircle, AlertTriangle, CheckCircle2, ChevronDown, Download, KeyRound, Loader2, RefreshCw, ShieldCheck, Trash2, X } from "lucide-react";
import { fetchLiveAiModels, getBudgetXI, saveAiConfig, testAiConfig } from "@/lib/api";
import { DICT } from "@/lib/i18n";
import type { AIProviderKind, BudgetXIResponse } from "@/types/scouting";
import { useApp } from "./AppContext";
import { AvatarTile } from "./AvatarTile";

export function AiConfigModal() {
  const { aiModalOpen, setAiModalOpen, aiStatus, setAiStatus } = useApp();
  const [provider, setProvider] = useState<AIProviderKind>(aiStatus.provider === "openai_compatible" ? "openai_compatible" : "gemini");
  const [apiKey, setApiKey] = useState("");
  const [baseUrl, setBaseUrl] = useState(aiStatus.base_url || "https://api.groq.com/openai/v1");
  const [modelName, setModelName] = useState(aiStatus.model_name || "gemini-2.5-flash");
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [liveModels, setLiveModels] = useState<string[]>(aiStatus.available_models || []);
  const [fetchedLive, setFetchedLive] = useState<boolean>((aiStatus.available_models || []).length > 0);
  const [loadingModels, setLoadingModels] = useState(false);
  const [modelsErr, setModelsErr] = useState<string | null>(null);
  const [modelDropOpen, setModelDropOpen] = useState(false);
  const modelBoxRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!aiModalOpen) return;
    if (aiStatus.provider === "openai_compatible") {
      setProvider("openai_compatible");
      if (aiStatus.base_url) setBaseUrl(aiStatus.base_url);
      if (aiStatus.model_name) setModelName(aiStatus.model_name);
    } else if (aiStatus.provider === "gemini") {
      setProvider("gemini");
      if (aiStatus.model_name) setModelName(aiStatus.model_name);
    }
    if (aiStatus.available_models && aiStatus.available_models.length > 0) {
      setLiveModels(aiStatus.available_models);
      setFetchedLive(true);
    }
  }, [aiModalOpen, aiStatus.provider, aiStatus.base_url, aiStatus.model_name, aiStatus.available_models]);

  useEffect(() => {
    function handleOutside(e: MouseEvent) {
      if (modelBoxRef.current && !modelBoxRef.current.contains(e.target as Node)) {
        setModelDropOpen(false);
      }
    }
    document.addEventListener("mousedown", handleOutside);
    return () => document.removeEventListener("mousedown", handleOutside);
  }, []);

  const isLocalOllama = provider === "openai_compatible" && (baseUrl.includes("11434") || baseUrl.toLowerCase().includes("ollama"));

  async function refreshModels(opts?: { prov?: AIProviderKind; key?: string; base?: string }) {
    const useProv = opts?.prov ?? provider;
    const useKey = (opts?.key ?? apiKey).trim();
    const useBase = (opts?.base ?? baseUrl).trim();
    const useOllama = useProv === "openai_compatible" && (useBase.includes("11434") || useBase.toLowerCase().includes("ollama"));
    if (!useKey && !aiStatus.configured && !useOllama) {
      setModelsErr("Paste an API key first (or select Ollama Local) to load live models.");
      return;
    }
    setLoadingModels(true);
    setModelsErr(null);
    try {
      const res = await fetchLiveAiModels({
        provider: useProv,
        api_key: useKey || null,
        base_url: useProv === "openai_compatible" ? useBase : null,
      });
      if (res.models && res.models.length > 0) {
        setLiveModels(res.models);
        setFetchedLive(res.fetched_live);
        setModelsErr(null);
      } else {
        setFetchedLive(false);
        setModelsErr(res.error || "No live models returned for this key.");
      }
    } catch (err) {
      setFetchedLive(false);
      setModelsErr(err instanceof Error ? err.message : "Failed to fetch live models.");
    } finally {
      setLoadingModels(false);
    }
  }

  // Auto-detect provider from pasted key prefix and live-fetch models cleanly
  useEffect(() => {
    if (!aiModalOpen) return;
    const cleaned = apiKey.trim();
    if (cleaned.length < 16) return;
    let nextProv: AIProviderKind = provider;
    let nextBase = baseUrl;
    if (cleaned.startsWith("gsk_")) {
      nextProv = "openai_compatible";
      nextBase = "https://api.groq.com/openai/v1";
      setProvider("openai_compatible");
      setBaseUrl(nextBase);
    } else if (cleaned.startsWith("sk-or-")) {
      nextProv = "openai_compatible";
      nextBase = "https://openrouter.ai/api/v1";
      setProvider("openai_compatible");
      setBaseUrl(nextBase);
    } else if (cleaned.startsWith("nvapi-")) {
      nextProv = "openai_compatible";
      nextBase = "https://integrate.api.nvidia.com/v1";
      setProvider("openai_compatible");
      setBaseUrl(nextBase);
    } else if (cleaned.startsWith("csk-")) {
      nextProv = "openai_compatible";
      nextBase = "https://api.cerebras.ai/v1";
      setProvider("openai_compatible");
      setBaseUrl(nextBase);
    } else if (cleaned.startsWith("hf_")) {
      nextProv = "openai_compatible";
      nextBase = "https://router.huggingface.co/v1";
      setProvider("openai_compatible");
      setBaseUrl(nextBase);
    } else if (cleaned.startsWith("AIza")) {
      nextProv = "gemini";
      setProvider("gemini");
    } else if (cleaned.startsWith("sk-proj-")) {
      nextProv = "openai_compatible";
      nextBase = "https://api.openai.com/v1";
      setProvider("openai_compatible");
      setBaseUrl(nextBase);
    }
    const t = setTimeout(() => {
      refreshModels({ prov: nextProv, key: cleaned, base: nextBase });
    }, 550);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [apiKey, aiModalOpen]);

  const filteredModels = useMemo(() => {
    const q = modelName.trim().toLowerCase();
    if (!q) return liveModels;
    const exactOrSub = liveModels.filter((m) => m.toLowerCase().includes(q));
    return exactOrSub.length > 0 ? exactOrSub : liveModels;
  }, [liveModels, modelName]);

  const modelAvailability: "available" | "missing" | "unknown" = useMemo(() => {
    if (!fetchedLive || liveModels.length === 0) return "unknown";
    const cur = modelName.trim();
    if (!cur) return "unknown";
    return liveModels.includes(cur) ? "available" : "missing";
  }, [fetchedLive, liveModels, modelName]);

  if (!aiModalOpen) return null;

  async function handleSave(e: React.FormEvent) {
    e.preventDefault();
    const cleanedKey = apiKey.trim();
    if (!cleanedKey && !aiStatus.configured && !isLocalOllama) {
      setError("Paste your API key first (or pick Ollama Local for keyless offline models).");
      return;
    }
    setSaving(true);
    setError(null);
    try {
      const next = await saveAiConfig({
        provider,
        api_key: cleanedKey || null,
        base_url: provider === "openai_compatible" ? baseUrl.trim() : null,
        model_name: modelName.trim() || null,
        verify: true,
      });
      setAiStatus(next);
      if (next.provider === "openai_compatible") {
        setProvider("openai_compatible");
        if (next.base_url) setBaseUrl(next.base_url);
      } else if (next.provider === "gemini") {
        setProvider("gemini");
      }
      if (next.model_name) setModelName(next.model_name);
      setApiKey("");
      if (next.verified !== false) {
        setAiModalOpen(false);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save AI configuration");
    } finally {
      setSaving(false);
    }
  }

  async function handleTest() {
    setTesting(true);
    setError(null);
    try {
      const next = await testAiConfig();
      setAiStatus(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Connection test failed");
    } finally {
      setTesting(false);
    }
  }

  async function handleClear() {
    setSaving(true);
    setError(null);
    try {
      const next = await saveAiConfig({ provider: "none", api_key: null, verify: false });
      setAiStatus(next);
      setApiKey("");
    } finally {
      setSaving(false);
    }
  }

  type PresetId = "gemini" | "groq" | "openrouter" | "nvidia" | "cerebras" | "mistral" | "sambanova" | "huggingface" | "ollama" | "openai";

  const PRESETS: { id: PresetId; label: string; free: boolean; match: () => boolean; hint: string }[] = [
    { id: "gemini", label: "Gemini", free: true, match: () => provider === "gemini", hint: "AIza..." },
    { id: "groq", label: "Groq", free: true, match: () => provider === "openai_compatible" && baseUrl.includes("groq.com"), hint: "gsk_..." },
    { id: "openrouter", label: "OpenRouter", free: true, match: () => provider === "openai_compatible" && baseUrl.includes("openrouter"), hint: "sk-or-..." },
    { id: "nvidia", label: "NVIDIA NIM", free: true, match: () => provider === "openai_compatible" && baseUrl.includes("nvidia.com"), hint: "nvapi-..." },
    { id: "cerebras", label: "Cerebras", free: true, match: () => provider === "openai_compatible" && baseUrl.includes("cerebras"), hint: "csk-..." },
    { id: "mistral", label: "Mistral", free: true, match: () => provider === "openai_compatible" && baseUrl.includes("mistral"), hint: "Mistral key..." },
    { id: "sambanova", label: "SambaNova", free: true, match: () => provider === "openai_compatible" && baseUrl.includes("sambanova"), hint: "SambaNova key..." },
    { id: "huggingface", label: "HuggingFace", free: true, match: () => provider === "openai_compatible" && baseUrl.includes("huggingface"), hint: "hf_..." },
    { id: "ollama", label: "Ollama Local", free: true, match: () => isLocalOllama, hint: "No key needed (local)" },
    { id: "openai", label: "OpenAI", free: false, match: () => provider === "openai_compatible" && baseUrl.includes("openai.com"), hint: "sk-proj-..." },
  ];

  function pickPreset(preset: PresetId) {
    setError(null);
    setModelsErr(null);
    if (preset === "gemini") {
      setProvider("gemini");
      setModelName("gemini-2.5-flash");
    } else if (preset === "groq") {
      setProvider("openai_compatible");
      setBaseUrl("https://api.groq.com/openai/v1");
      setModelName("llama-3.3-70b-versatile");
    } else if (preset === "openrouter") {
      setProvider("openai_compatible");
      setBaseUrl("https://openrouter.ai/api/v1");
      setModelName("google/gemini-2.5-flash");
    } else if (preset === "nvidia") {
      setProvider("openai_compatible");
      setBaseUrl("https://integrate.api.nvidia.com/v1");
      setModelName("meta/llama-3.3-70b-instruct");
    } else if (preset === "cerebras") {
      setProvider("openai_compatible");
      setBaseUrl("https://api.cerebras.ai/v1");
      setModelName("llama-3.3-70b");
    } else if (preset === "mistral") {
      setProvider("openai_compatible");
      setBaseUrl("https://api.mistral.ai/v1");
      setModelName("mistral-small-latest");
    } else if (preset === "sambanova") {
      setProvider("openai_compatible");
      setBaseUrl("https://api.sambanova.ai/v1");
      setModelName("Meta-Llama-3.3-70B-Instruct");
    } else if (preset === "huggingface") {
      setProvider("openai_compatible");
      setBaseUrl("https://router.huggingface.co/v1");
      setModelName("meta-llama/Llama-3.3-70B-Instruct");
    } else if (preset === "ollama") {
      setProvider("openai_compatible");
      setBaseUrl("http://127.0.0.1:11434/v1");
      setModelName("llama3.2");
      refreshModels({ prov: "openai_compatible", key: "ollama", base: "http://127.0.0.1:11434/v1" });
    } else {
      setProvider("openai_compatible");
      setBaseUrl("https://api.openai.com/v1");
      setModelName("gpt-4o-mini");
    }
  }

  const activePresetHint = PRESETS.find((p) => p.match())?.hint || "Paste API key...";

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-md">
      <div className="ng-pop ng-panel max-h-[92vh] w-full max-w-xl overflow-y-auto p-6 shadow-2xl">
        <div className="flex items-start justify-between">
          <div className="flex items-center gap-3">
            <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-[rgba(200,255,77,0.12)] text-[var(--lime)]">
              <KeyRound className="h-5 w-5" />
            </span>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="font-display text-lg font-bold text-[var(--ink)]">AI API Key Hub</h2>
                <span className="rounded-full border border-[rgba(63,216,255,0.35)] bg-[rgba(63,216,255,0.1)] px-2 py-0.5 text-[10px] font-bold text-[var(--cyan)]">
                  LiteLLM Unified
                </span>
              </div>
              <p className="text-xs text-[var(--muted)]">
                All free &amp; pro providers via LiteLLM — live model availability check + zero-retry fast verify.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setAiModalOpen(false)}
            className="rounded-full border border-[var(--line)] p-1.5 text-[var(--muted)] hover:text-[var(--ink)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="ng-panel-sm mt-4 space-y-2 p-3 text-xs">
          {aiStatus.configured ? (
            <>
              <div className="flex items-center justify-between gap-2">
                <span
                  className={`inline-flex items-center gap-1.5 font-semibold ${
                    aiStatus.verified === false ? "text-[var(--pink)]" : "text-[var(--lime)]"
                  }`}
                >
                  {aiStatus.verified === false ? (
                    <AlertCircle className="h-4 w-4 shrink-0" />
                  ) : (
                    <CheckCircle2 className="h-4 w-4 shrink-0" />
                  )}
                  {aiStatus.provider} ({aiStatus.masked_key}) · {aiStatus.model_name}
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={handleTest}
                    disabled={testing || saving}
                    className="inline-flex items-center gap-1 rounded-lg border border-[var(--cyan)] px-2 py-1 text-[11px] font-semibold text-[var(--cyan)]"
                  >
                    {testing ? <Loader2 className="h-3 w-3 animate-spin" /> : <ShieldCheck className="h-3 w-3" />}
                    Test
                  </button>
                  <button
                    type="button"
                    onClick={handleClear}
                    disabled={saving || testing}
                    className="inline-flex items-center gap-1 rounded-lg border border-[var(--pink)] px-2 py-1 text-[11px] font-semibold text-[var(--pink)]"
                  >
                    <Trash2 className="h-3 w-3" /> Clear
                  </button>
                </div>
              </div>
              {aiStatus.verify_message && (
                <div
                  className={`rounded-lg px-2.5 py-2 text-[11px] leading-relaxed ${
                    aiStatus.verified === false
                      ? "bg-[rgba(255,107,147,0.12)] text-[var(--pink)]"
                      : "bg-[rgba(200,255,77,0.1)] text-[var(--lime)]"
                  }`}
                >
                  {aiStatus.verify_message}
                </div>
              )}
            </>
          ) : (
            <span className="text-[var(--muted)]">
              No external AI key active — ML Models 1–3, CV Video, Analyst Tabs &amp; Q&amp;A currently run 100% locally offline.
            </span>
          )}
        </div>

        <form onSubmit={handleSave} className="mt-4 space-y-3 text-xs">
          <div>
            <label className="mb-1.5 block font-semibold text-[var(--muted)]">
              Free &amp; Cloud Providers <span className="font-normal text-[var(--faint)]">(auto-detected by key prefix)</span>
            </label>
            <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3">
              {PRESETS.map((p) => {
                const active = p.match();
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => pickPreset(p.id)}
                    className={`flex items-center justify-between gap-1 rounded-xl border px-2.5 py-2 text-[11px] font-bold transition ${
                      active
                        ? "border-[var(--lime)] bg-[rgba(200,255,77,0.12)] text-[var(--lime)]"
                        : "border-[var(--line)] bg-[var(--panel-2)]/60 text-[var(--muted)] hover:border-[var(--line-2)] hover:text-[var(--ink)]"
                    }`}
                  >
                    <span className="truncate">{p.label}</span>
                    {p.free && (
                      <span
                        className={`shrink-0 rounded-full px-1.5 py-0.2 text-[9px] font-bold ${
                          active ? "bg-[var(--lime)] text-[#080b12]" : "bg-[rgba(63,216,255,0.12)] text-[var(--cyan)]"
                        }`}
                      >
                        FREE
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <label className="mb-1 block font-semibold text-[var(--muted)]">
              API Key{" "}
              {isLocalOllama ? (
                <span className="font-normal text-[var(--lime)]">(not required for Ollama Local)</span>
              ) : aiStatus.configured ? (
                <span className="font-normal text-[var(--faint)]">(leave blank to keep active key)</span>
              ) : null}
            </label>
            <input
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder={
                isLocalOllama
                  ? "Optional — Ollama runs locally without an API key"
                  : aiStatus.configured
                    ? `Active: ${aiStatus.masked_key} (paste new key to replace)`
                    : activePresetHint
              }
              className="w-full rounded-xl border border-[var(--line-2)] bg-[var(--panel-2)] px-3 py-2.5 text-[var(--ink)] focus:border-[var(--lime)] focus:outline-none"
            />
          </div>

          {provider === "openai_compatible" && (
            <div>
              <label className="mb-1 block font-semibold text-[var(--muted)]">Base URL</label>
              <input
                type="text"
                value={baseUrl}
                onChange={(e) => setBaseUrl(e.target.value)}
                placeholder="https://api.groq.com/openai/v1"
                className="w-full rounded-xl border border-[var(--line-2)] bg-[var(--panel-2)] px-3 py-2 text-[var(--ink)] focus:outline-none"
              />
            </div>
          )}

          <div ref={modelBoxRef} className="relative">
            <div className="mb-1 flex items-center justify-between gap-2">
              <label className="font-semibold text-[var(--muted)]">
                Model ID <span className="font-normal text-[var(--faint)]">(type to search or pick live)</span>
              </label>
              <div className="flex items-center gap-2">
                {modelAvailability === "available" && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-[rgba(200,255,77,0.12)] px-2 py-0.5 text-[10px] font-bold text-[var(--lime)]">
                    <CheckCircle2 className="h-3 w-3" /> Live &amp; Available
                  </span>
                )}
                {modelAvailability === "missing" && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-[rgba(255,107,147,0.14)] px-2 py-0.5 text-[10px] font-bold text-[var(--pink)]">
                    <AlertTriangle className="h-3 w-3" /> Removed / Not on key
                  </span>
                )}
                <button
                  type="button"
                  onClick={() => refreshModels()}
                  disabled={loadingModels}
                  className="inline-flex items-center gap-1 rounded-lg border border-[var(--line-2)] px-2 py-0.5 text-[10px] font-semibold text-[var(--cyan)] hover:border-[var(--cyan)]"
                  title="Fetch live available models from provider"
                >
                  <RefreshCw className={`h-3 w-3 ${loadingModels ? "animate-spin" : ""}`} />
                  {loadingModels ? "Loading..." : liveModels.length > 0 ? `${liveModels.length} live` : "Fetch live"}
                </button>
              </div>
            </div>

            <div className="relative flex items-center">
              <input
                type="text"
                value={modelName}
                onFocus={() => setModelDropOpen(true)}
                onChange={(e) => {
                  setModelName(e.target.value);
                  setModelDropOpen(true);
                }}
                placeholder="Type or select a live model..."
                className={`w-full rounded-xl border bg-[var(--panel-2)] py-2.5 pe-9 ps-3 text-[var(--ink)] focus:outline-none ${
                  modelAvailability === "missing"
                    ? "border-[var(--pink)] focus:border-[var(--pink)]"
                    : "border-[var(--line-2)] focus:border-[var(--lime)]"
                }`}
              />
              <button
                type="button"
                onClick={() => setModelDropOpen((v) => !v)}
                aria-label="Toggle model list"
                className="absolute end-2.5 text-[var(--muted)] hover:text-[var(--ink)]"
              >
                <ChevronDown className={`h-4 w-4 transition ${modelDropOpen ? "rotate-180" : ""}`} />
              </button>
            </div>

            {modelAvailability === "missing" && liveModels.length > 0 && (
              <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 rounded-lg bg-[rgba(255,107,147,0.1)] px-2.5 py-1.5 text-[11px] text-[var(--pink)]">
                <span>Model &ldquo;{modelName}&rdquo; is deprecated or not enabled on this key.</span>
                <button
                  type="button"
                  onClick={() => {
                    setModelName(liveModels[0]);
                    setModelDropOpen(false);
                  }}
                  className="rounded-md bg-[var(--lime)] px-2 py-0.5 text-[10px] font-bold text-[#080b12]"
                >
                  Switch to {liveModels[0]}
                </button>
              </div>
            )}

            {modelsErr && <div className="mt-1 text-[11px] text-[var(--muted)]">{modelsErr}</div>}

            {modelDropOpen && filteredModels.length > 0 && (
              <div className="ng-pop absolute start-0 top-full z-50 mt-1.5 max-h-52 w-full overflow-y-auto rounded-xl border border-[var(--line-2)] bg-[var(--panel)] p-1 shadow-2xl">
                {filteredModels.map((m) => {
                  const selected = m === modelName;
                  return (
                    <button
                      key={m}
                      type="button"
                      onClick={() => {
                        setModelName(m);
                        setModelDropOpen(false);
                      }}
                      className={`flex w-full items-center justify-between rounded-lg px-2.5 py-1.5 text-start text-xs transition ${
                        selected
                          ? "bg-[rgba(200,255,77,0.14)] font-bold text-[var(--lime)]"
                          : "text-[var(--ink)] hover:bg-[var(--panel-2)]"
                      }`}
                    >
                      <span className="truncate">{m}</span>
                      {selected && <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[var(--lime)]" />}
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {error && <div className="text-[var(--pink)]">{error}</div>}

          <button type="submit" disabled={saving || testing} className="ng-cta w-full rounded-full py-2.5 text-xs">
            {saving ? "Verifying & Saving..." : "Save & Verify API Key"}
          </button>
        </form>
      </div>
    </div>
  );
}

export function BudgetXIModal() {
  const { xiModalOpen, setXiModalOpen, maxAge, lang } = useApp();
  const dict = DICT[lang];
  const [formation, setFormation] = useState("4-3-3");
  const [budgetM, setBudgetM] = useState(50);
  const [data, setData] = useState<BudgetXIResponse | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!xiModalOpen) return;
    setLoading(true);
    getBudgetXI({ formation, budget_eur: budgetM * 1_000_000, max_age: maxAge })
      .then(setData)
      .catch(() => {})
      .finally(() => setLoading(false));
  }, [xiModalOpen, formation, budgetM, maxAge]);

  if (!xiModalOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-md">
      <div className="ng-pop ng-panel max-h-[90vh] w-full max-w-4xl overflow-y-auto p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-display text-xl font-bold text-[var(--ink)]">{dict.xiTitle}</h2>
            <p className="text-xs text-[var(--muted)]">{dict.xiIntro}</p>
          </div>
          <button
            type="button"
            onClick={() => setXiModalOpen(false)}
            className="rounded-full border border-[var(--line)] px-3 py-1.5 text-xs font-semibold text-[var(--muted)] hover:text-[var(--ink)]"
          >
            {dict.close}
          </button>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-[var(--line)] bg-[var(--panel-2)] p-4 text-xs">
          <div className="flex gap-2">
            {["4-3-3", "4-2-3-1", "3-4-3"].map((f) => (
              <button
                key={f}
                type="button"
                onClick={() => setFormation(f)}
                className={`rounded-full px-3.5 py-1.5 font-bold ${
                  formation === f ? "bg-[var(--lime)] text-[#080b12]" : "border border-[var(--line)] text-[var(--muted)]"
                }`}
              >
                {f}
              </button>
            ))}
          </div>

          <label className="flex items-center gap-3">
            <span className="text-[var(--muted)]">Budget:</span>
            <input
              type="range"
              min={15}
              max={150}
              step={5}
              value={budgetM}
              onChange={(e) => setBudgetM(Number(e.target.value))}
              className="accent-[var(--lime)]"
            />
            <span className="font-display font-bold text-[var(--lime)] tabular-nums">€{budgetM}M</span>
          </label>
        </div>

        {loading ? (
          <div className="flex h-52 items-center justify-center">
            <Loader2 className="h-6 w-6 animate-spin text-[var(--lime)]" />
          </div>
        ) : (
          data && (
            <>
              <div className="mt-3 flex flex-wrap gap-4 text-xs text-[var(--muted)]">
                <span>
                  Spent: <strong className="text-[var(--lime)] tabular-nums">€{(data.total_spent_eur / 1e6).toFixed(1)}M</strong>
                </span>
                <span>
                  Remaining: <strong className="text-[var(--ink)] tabular-nums">€{(data.remaining_eur / 1e6).toFixed(1)}M</strong>
                </span>
                <span>
                  Avg Rating: <strong className="text-[var(--cyan)] tabular-nums">{data.avg_rating.toFixed(2)}</strong>
                </span>
                <span>
                  Max Age: <strong className="text-[var(--ink)] tabular-nums">&le;{data.max_age}y</strong>
                </span>
              </div>

              <div className="mt-4 grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
                {data.slots.map((s) => (
                  <Link
                    key={s.slot}
                    href={`/players/${s.player.player_id}`}
                    onClick={() => setXiModalOpen(false)}
                    className="ng-card-hover flex items-center gap-3 rounded-2xl border border-[var(--line)] bg-[var(--panel-2)] p-3"
                  >
                    <span className="font-display flex h-8 w-10 shrink-0 items-center justify-center rounded-lg bg-[rgba(200,255,77,0.12)] text-[11px] font-bold text-[var(--lime)]">
                      {s.slot}
                    </span>
                    <AvatarTile name={s.player.name} photoUrl={s.player.photo_url} size="sm" />
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-xs font-bold text-[var(--ink)]">{s.player.name}</div>
                      <div className="truncate text-[11px] text-[var(--faint)]">
                        {s.player.team} · {s.player.age}y · {s.player.rating?.toFixed(2) ?? "N/A"}
                      </div>
                    </div>
                    <span className="shrink-0 text-[11px] font-bold text-[var(--lime)] tabular-nums">
                      €{((s.player.market_value_eur || 0) / 1e6).toFixed(1)}M
                    </span>
                  </Link>
                ))}
              </div>
            </>
          )
        )}
      </div>
    </div>
  );
}

export function ShortlistModal() {
  const { shortlistModalOpen, setShortlistModalOpen, shortlist, toggleShortlist, lang } = useApp();
  const dict = DICT[lang];

  if (!shortlistModalOpen) return null;

  function exportCsv() {
    const header = ["player_id", "name", "age", "team", "league", "position", "rating", "market_value_eur", "goals_p90", "assists_p90"];
    const rows = shortlist.map((p) =>
      [p.player_id, p.name, p.age ?? "", p.team, p.league, p.position, p.rating ?? "", p.market_value_eur ?? "", p.goals_p90 ?? "", p.assists_p90 ?? ""]
        .map((v) => `"${String(v).replace(/"/g, '""')}"`)
        .join(",")
    );
    const blob = new Blob([[header.join(","), ...rows].join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "new-galacticos-shortlist.csv";
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-md">
      <div className="ng-pop ng-panel max-h-[86vh] w-full max-w-2xl overflow-y-auto p-6">
        <div className="flex items-center justify-between">
          <h2 className="font-display text-lg font-bold text-[var(--ink)]">
            {dict.shortlistBtn} ({shortlist.length})
          </h2>
          <div className="flex gap-2">
            {shortlist.length > 0 && (
              <button
                type="button"
                onClick={exportCsv}
                className="inline-flex items-center gap-1.5 rounded-full border border-[var(--line-2)] px-3 py-1 text-xs font-semibold text-[var(--lime)]"
              >
                <Download className="h-3.5 w-3.5" /> {dict.exportCsv}
              </button>
            )}
            <button
              type="button"
              onClick={() => setShortlistModalOpen(false)}
              className="rounded-full border border-[var(--line)] px-3 py-1 text-xs text-[var(--muted)]"
            >
              {dict.close}
            </button>
          </div>
        </div>

        <div className="mt-4 space-y-2.5">
          {shortlist.length === 0 ? (
            <p className="py-8 text-center text-xs text-[var(--muted)]">
              No players saved yet. Open any player profile and click &ldquo;{dict.addShortlist}&rdquo;.
            </p>
          ) : (
            shortlist.map((p) => (
              <div
                key={p.player_id}
                className="flex items-center justify-between gap-3 rounded-2xl border border-[var(--line)] bg-[var(--panel-2)] p-3"
              >
                <Link
                  href={`/players/${p.player_id}`}
                  onClick={() => setShortlistModalOpen(false)}
                  className="flex min-w-0 flex-1 items-center gap-3"
                >
                  <AvatarTile name={p.name} photoUrl={p.photo_url} size="sm" />
                  <div className="min-w-0">
                    <div className="truncate text-sm font-bold text-[var(--ink)]">{p.name}</div>
                    <div className="truncate text-[11px] text-[var(--faint)]">
                      {p.team} · {p.league} · {p.age ?? "?"}y · {p.market_value_eur ? `€${(p.market_value_eur / 1e6).toFixed(1)}M` : "N/A"}
                    </div>
                  </div>
                </Link>
                <button
                  type="button"
                  onClick={() => toggleShortlist(p)}
                  className="rounded-full border border-[var(--line)] px-2.5 py-1 text-xs text-[var(--pink)] hover:bg-[rgba(255,107,147,0.1)]"
                >
                  ✕
                </button>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
