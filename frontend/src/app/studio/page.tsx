"use client";

import React, { Suspense, useEffect, useState } from "react";
import { useSearchParams, useRouter } from "next/navigation";
import {
  AlertCircle,
  CheckCircle2,
  Database,
  Download,
  FileSpreadsheet,
  KeyRound,
  Loader2,
  SlidersHorizontal,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import {
  customTemplateCsvUrl,
  evaluateCustomPlayer,
  lookupPlayerViaGemini,
  uploadCustomCsv,
} from "@/lib/api";
import { loadJsonPref, saveJsonPref } from "@/lib/cookies";
import type {
  CustomCsvUploadResponse,
  FullPlayerReport,
  PositionML,
} from "@/types/scouting";
import { useApp } from "@/components/AppContext";
import { NewGalacticosReport } from "@/components/NewGalacticosReport";
import { HeadToHeadCompare } from "@/components/HeadToHeadCompare";

interface ManualStatField {
  key: string;
  label: string;
  placeholder: string;
  group: "attack" | "pass" | "defend";
  isPct?: boolean;
}

const MANUAL_FIELDS: ManualStatField[] = [
  { key: "goals_per90", label: "Goals / 90", placeholder: "0.35", group: "attack" },
  { key: "assists_per90", label: "Assists / 90", placeholder: "0.28", group: "attack" },
  { key: "shots_per90", label: "Shots / 90", placeholder: "2.40", group: "attack" },
  { key: "shots_on_per90", label: "Shots on Target / 90", placeholder: "1.10", group: "attack" },
  { key: "passes_per90", label: "Passes / 90", placeholder: "54.0", group: "pass" },
  { key: "key_passes_per90", label: "Key Passes / 90", placeholder: "2.20", group: "pass" },
  { key: "pass_accuracy_pct", label: "Pass Accuracy %", placeholder: "86.0", group: "pass", isPct: true },
  { key: "dribbles_att_per90", label: "Dribbles Attempted / 90", placeholder: "3.50", group: "pass" },
  { key: "dribbles_success_per90", label: "Dribbles Won / 90", placeholder: "2.20", group: "pass" },
  { key: "tackles_per90", label: "Tackles / 90", placeholder: "2.10", group: "defend" },
  { key: "interceptions_per90", label: "Interceptions / 90", placeholder: "1.30", group: "defend" },
  { key: "blocks_per90", label: "Blocks / 90", placeholder: "0.40", group: "defend" },
  { key: "duels_total_per90", label: "Duels Total / 90", placeholder: "11.0", group: "defend" },
  { key: "duels_won_per90", label: "Duels Won / 90", placeholder: "6.40", group: "defend" },
  { key: "fouls_drawn_per90", label: "Fouls Drawn / 90", placeholder: "1.80", group: "defend" },
  { key: "fouls_committed_per90", label: "Fouls Committed / 90", placeholder: "1.00", group: "defend" },
];

function StudioInner() {
  const sp = useSearchParams();
  const router = useRouter();
  const { lang, aiStatus, setAiModalOpen } = useApp();

  const initialTab = sp.get("tab") === "data" ? "data" : "ai";
  const [activeTab, setActiveTab] = useState<"ai" | "data">(initialTab);
  const [dataMode, setDataMode] = useState<"csv" | "manual">("manual");

  useEffect(() => {
    const t = sp.get("tab");
    if (t === "data" || t === "ai") setActiveTab(t);
  }, [sp]);

  function switchTab(next: "ai" | "data") {
    setActiveTab(next);
    router.replace(`/studio?tab=${next}`, { scroll: false });
  }

  // --- AI Scout State ---
  const [aiQuery, setAiQuery] = useState("");
  const [aiClub, setAiClub] = useState("");
  const [aiPos, setAiPos] = useState<"" | PositionML>("");
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);
  const [aiReport, setAiReport] = useState<FullPlayerReport | null>(null);

  async function handleAiScout(e: React.FormEvent) {
    e.preventDefault();
    const cleaned = aiQuery.trim();
    if (!cleaned) return;
    setAiLoading(true);
    setAiError(null);
    try {
      const res = await lookupPlayerViaGemini({
        player_name: cleaned,
        club_hint: aiClub.trim() || undefined,
        position_hint: aiPos || undefined,
      });
      if (res.status === "found" && res.report) {
        setAiReport(res.report);
      } else {
        setAiError(res.message || "Could not retrieve verified player stats.");
      }
    } catch (err) {
      setAiError(err instanceof Error ? err.message : "AI Scout lookup failed.");
    } finally {
      setAiLoading(false);
    }
  }

  // --- Your Data: Manual State ---
  const [mName, setMName] = useState("");
  const [mPos, setMPos] = useState<PositionML>("MID");
  const [mAge, setMAge] = useState("21");
  const [mTeam, setMTeam] = useState("");
  const [mLeague, setMLeague] = useState("");
  const [mMinutes, setMMinutes] = useState("1500");
  const [mHeight, setMHeight] = useState("180");
  const [mWeight, setMWeight] = useState("74");
  const [mLpr, setMLpr] = useState("80");
  const [mValueM, setMValueM] = useState("");
  const [mStats, setMStats] = useState<Record<string, string>>({});
  const [manualLoading, setManualLoading] = useState(false);
  const [manualError, setManualError] = useState<string | null>(null);
  const [customReport, setCustomReport] = useState<FullPlayerReport | null>(null);
  const [studioHydrated, setStudioHydrated] = useState(false);

  useEffect(() => {
    const saved = loadJsonPref<{
      dataMode?: "csv" | "manual";
      aiQuery?: string;
      aiClub?: string;
      aiPos?: "" | PositionML;
      mName?: string;
      mPos?: PositionML;
      mAge?: string;
      mTeam?: string;
      mLeague?: string;
      mMinutes?: string;
      mHeight?: string;
      mWeight?: string;
      mLpr?: string;
      mValueM?: string;
      mStats?: Record<string, string>;
    }>("studio_form", {});
    if (saved.dataMode === "csv" || saved.dataMode === "manual") setDataMode(saved.dataMode);
    if (saved.aiQuery) setAiQuery(saved.aiQuery);
    if (saved.aiClub) setAiClub(saved.aiClub);
    if (saved.aiPos !== undefined) setAiPos(saved.aiPos);
    if (saved.mName) setMName(saved.mName);
    if (saved.mPos) setMPos(saved.mPos);
    if (saved.mAge) setMAge(saved.mAge);
    if (saved.mTeam) setMTeam(saved.mTeam);
    if (saved.mLeague) setMLeague(saved.mLeague);
    if (saved.mMinutes) setMMinutes(saved.mMinutes);
    if (saved.mHeight) setMHeight(saved.mHeight);
    if (saved.mWeight) setMWeight(saved.mWeight);
    if (saved.mLpr) setMLpr(saved.mLpr);
    if (saved.mValueM) setMValueM(saved.mValueM);
    if (saved.mStats && typeof saved.mStats === "object") setMStats(saved.mStats);
    setStudioHydrated(true);
  }, []);

  useEffect(() => {
    if (!studioHydrated) return;
    saveJsonPref("studio_form", {
      dataMode,
      aiQuery,
      aiClub,
      aiPos,
      mName,
      mPos,
      mAge,
      mTeam,
      mLeague,
      mMinutes,
      mHeight,
      mWeight,
      mLpr,
      mValueM,
      mStats,
    });
  }, [studioHydrated, dataMode, aiQuery, aiClub, aiPos, mName, mPos, mAge, mTeam, mLeague, mMinutes, mHeight, mWeight, mLpr, mValueM, mStats]);

  // --- Your Data: CSV Batch State ---
  const [csvLoading, setCsvLoading] = useState(false);
  const [csvError, setCsvError] = useState<string | null>(null);
  const [csvBatch, setCsvBatch] = useState<CustomCsvUploadResponse | null>(null);

  function loadSamplePreset(kind: "mid" | "fwd") {
    if (kind === "mid") {
      setMName("Youssef El-Masry");
      setMPos("MID");
      setMAge("21");
      setMTeam("Cairo Athletic");
      setMLeague("Egyptian Premier League");
      setMMinutes("1850");
      setMHeight("179");
      setMWeight("73");
      setMLpr("78");
      setMValueM("4.5");
      setMStats({
        goals_per90: "0.28",
        assists_per90: "0.34",
        shots_per90: "2.1",
        shots_on_per90: "0.9",
        passes_per90: "56.4",
        key_passes_per90: "2.4",
        pass_accuracy_pct: "86.5",
        dribbles_att_per90: "3.8",
        dribbles_success_per90: "2.5",
        tackles_per90: "2.1",
        interceptions_per90: "1.4",
        blocks_per90: "0.4",
        duels_total_per90: "11.2",
        duels_won_per90: "6.8",
        fouls_drawn_per90: "1.9",
        fouls_committed_per90: "1.1",
      });
    } else {
      setMName("Mateo Silva");
      setMPos("FWD");
      setMAge("20");
      setMTeam("Club Atletico Sur");
      setMLeague("Liga Profesional");
      setMMinutes("1620");
      setMHeight("182");
      setMWeight("76");
      setMLpr("82");
      setMValueM("8.0");
      setMStats({
        goals_per90: "0.62",
        assists_per90: "0.22",
        shots_per90: "3.4",
        shots_on_per90: "1.6",
        passes_per90: "24.8",
        key_passes_per90: "1.3",
        pass_accuracy_pct: "78.0",
        dribbles_att_per90: "4.2",
        dribbles_success_per90: "2.3",
        tackles_per90: "0.7",
        interceptions_per90: "0.3",
        blocks_per90: "0.1",
        duels_total_per90: "9.8",
        duels_won_per90: "4.9",
        fouls_drawn_per90: "2.1",
        fouls_committed_per90: "0.9",
      });
    }
  }

  async function handleManualSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!mName.trim()) {
      setManualError(lang === "ar" ? "اكتب اسم اللاعب أولاً." : "Enter a player name first.");
      return;
    }
    setManualLoading(true);
    setManualError(null);
    try {
      const parsedStats: Record<string, number | null> = {};
      for (const f of MANUAL_FIELDS) {
        const raw = (mStats[f.key] || "").trim();
        if (raw !== "") {
          const num = Number(raw);
          if (!Number.isNaN(num)) {
            parsedStats[f.key] = f.isPct ? Math.max(0, Math.min(100, num)) : num;
          }
        }
      }
      const rep = await evaluateCustomPlayer({
        player_name: mName.trim(),
        position_group: mPos,
        age: Number(mAge) || 22,
        team: mTeam.trim() || "Custom Club",
        league: mLeague.trim() || "Custom Input",
        height_cm: mHeight.trim() ? Number(mHeight) : null,
        weight_kg: mWeight.trim() ? Number(mWeight) : null,
        league_power_rating: Number(mLpr) || 78,
        minutes: mMinutes.trim() ? Number(mMinutes) : null,
        market_value_eur: mValueM.trim() ? Number(mValueM) * 1_000_000 : null,
        stats: parsedStats,
      });
      setCustomReport(rep);
    } catch (err) {
      setManualError(err instanceof Error ? err.message : "Failed to evaluate custom player.");
    } finally {
      setManualLoading(false);
    }
  }

  async function handleCsvFile(file: File | null) {
    if (!file) return;
    setCsvLoading(true);
    setCsvError(null);
    try {
      const res = await uploadCustomCsv(file);
      setCsvBatch(res);
      if (res.reports.length > 0) {
        setCustomReport(res.reports[0]);
      }
    } catch (err) {
      setCsvError(err instanceof Error ? err.message : "CSV upload failed.");
    } finally {
      setCsvLoading(false);
    }
  }

  return (
    <main className="relative z-10 mx-auto max-w-[1260px] space-y-6 px-4 py-7 pb-24 sm:px-6">
      {/* Top Hero Header */}
      <div className="ng-panel flex flex-wrap items-center justify-between gap-4 p-6">
        <div>
          <div className="inline-flex items-center gap-2 rounded-full border border-[var(--line-2)] bg-[var(--panel-2)] px-3 py-1 text-[10.5px] font-bold uppercase tracking-widest text-[var(--lime)]">
            <span className="ng-pulse" />
            {lang === "ar" ? "استوديو الكشاف المرن · AI + بياناتك" : "CUSTOM SCOUTING STUDIO · AI & YOUR DATA"}
          </div>
          <h1 className="mt-2.5 font-display text-2xl font-bold tracking-tight text-[var(--ink)] sm:text-3xl">
            {activeTab === "ai"
              ? lang === "ar"
                ? "AI Scout — استكشف أي لاعب بالذكاء الاصطناعي وقارنه"
                : "AI Scout — Find Any Player & Benchmark Live"
              : lang === "ar"
                ? "بياناتك — ارفع CSV أو دخل الأرقام وقارنها بـ API FB و NextGen"
                : "Your Data — Upload CSV or Enter Stats & Compare"}
          </h1>
          <p className="mt-1 max-w-2xl text-xs text-[var(--muted)] sm:text-sm">
            {activeTab === "ai"
              ? lang === "ar"
                ? "اسأل الـ LLM يجيبلك بيانات أي لاعب في العالم، شغّل عليه الـ 3 موديلات ML، وقارنه رأساً برأس مع API FB و NextGen."
                : "Ask your configured LLM to scout any player worldwide, run all 3 ML models on them, and compare head-to-head against API FB & NextGen."
              : lang === "ar"
                ? "ارفع ملف CSV للاعبينك أو دخل الأرقام يدوياً (أي خانة فاضية بتتعامل كـ MNAR بدون تأليف) وشغّل الـ 3 موديلات وقارنهم بـ API FB و NextGen."
                : "Upload your own scouting CSV or type stats directly (blank fields stay MNAR-safe with zero fabrication) and compare live against API FB & NextGen."}
          </p>
        </div>

        {/* Mode Switch */}
        <div className="flex rounded-2xl border border-[var(--line-2)] bg-[var(--panel-2)] p-1 text-xs font-bold">
          <button
            type="button"
            onClick={() => switchTab("ai")}
            className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-2 transition ${
              activeTab === "ai"
                ? "bg-[var(--violet)] text-white shadow-lg"
                : "text-[var(--muted)] hover:text-[var(--ink)]"
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" />
            AI Scout
          </button>
          <button
            type="button"
            onClick={() => switchTab("data")}
            className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-2 transition ${
              activeTab === "data"
                ? "bg-[var(--lime)] text-[#080b12] shadow-lg"
                : "text-[var(--muted)] hover:text-[var(--ink)]"
            }`}
          >
            <Database className="h-3.5 w-3.5" />
            {lang === "ar" ? "بياناتك" : "Your Data"}
          </button>
        </div>
      </div>

      {/* ================= TAB 1: AI SCOUT ================= */}
      {activeTab === "ai" && (
        <div className="space-y-6">
          <form onSubmit={handleAiScout} className="ng-panel space-y-4 p-6">
            {!aiStatus.configured && (
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[rgba(255,107,147,0.3)] bg-[rgba(255,107,147,0.08)] px-4 py-3 text-xs">
                <span className="inline-flex items-center gap-2 text-[var(--pink)]">
                  <AlertCircle className="h-4 w-4 shrink-0" />
                  {lang === "ar"
                    ? "محتاج تضيف مفتاح AI (Gemini / Groq مجاني / OpenRouter / OpenAI) عشان AI Scout يشتغل."
                    : "Configure an AI API key (Gemini, Groq Free, OpenRouter, or OpenAI) to activate live AI Scout."}
                </span>
                <button
                  type="button"
                  onClick={() => setAiModalOpen(true)}
                  className="inline-flex items-center gap-1.5 rounded-full bg-[var(--lime)] px-3.5 py-1.5 text-xs font-bold text-[#080b12]"
                >
                  <KeyRound className="h-3.5 w-3.5" />
                  {lang === "ar" ? "إعداد مفتاح AI" : "Configure AI Key"}
                </button>
              </div>
            )}

            <div className="grid gap-3 md:grid-cols-12">
              <div className="md:col-span-5">
                <label className="mb-1 block text-xs font-semibold text-[var(--muted)]">
                  {lang === "ar" ? "اسم اللاعب" : "Player Name"}
                </label>
                <input
                  type="text"
                  required
                  value={aiQuery}
                  onChange={(e) => setAiQuery(e.target.value)}
                  placeholder="e.g. Lamine Yamal, Omar Marmoush, Estevao..."
                  className="w-full rounded-xl border border-[var(--line-2)] bg-[var(--panel-2)] px-3.5 py-2.5 text-sm text-[var(--ink)] focus:border-[var(--violet)] focus:outline-none"
                />
              </div>
              <div className="md:col-span-3">
                <label className="mb-1 block text-xs font-semibold text-[var(--muted)]">
                  {lang === "ar" ? "النادي (اختياري)" : "Club Hint (Optional)"}
                </label>
                <input
                  type="text"
                  value={aiClub}
                  onChange={(e) => setAiClub(e.target.value)}
                  placeholder="e.g. Barcelona, Man City..."
                  className="w-full rounded-xl border border-[var(--line-2)] bg-[var(--panel-2)] px-3.5 py-2.5 text-sm text-[var(--ink)] focus:border-[var(--violet)] focus:outline-none"
                />
              </div>
              <div className="md:col-span-2">
                <label className="mb-1 block text-xs font-semibold text-[var(--muted)]">
                  {lang === "ar" ? "المركز (اختياري)" : "Position"}
                </label>
                <select
                  value={aiPos}
                  onChange={(e) => setAiPos(e.target.value as "" | PositionML)}
                  className="w-full rounded-xl border border-[var(--line-2)] bg-[var(--panel-2)] px-3 py-2.5 text-sm text-[var(--ink)] focus:border-[var(--violet)] focus:outline-none"
                >
                  <option value="">Auto</option>
                  <option value="DEF">DEF</option>
                  <option value="MID">MID</option>
                  <option value="FWD">FWD</option>
                </select>
              </div>
              <div className="flex items-end md:col-span-2">
                <button
                  type="submit"
                  disabled={aiLoading}
                  className="ng-cta flex w-full items-center justify-center gap-2 rounded-xl py-2.5 text-xs"
                >
                  {aiLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
                  {aiLoading ? "Scouting..." : lang === "ar" ? "استكشف الآن" : "Scout Player"}
                </button>
              </div>
            </div>

            {aiError && (
              <div className="rounded-xl bg-[rgba(255,107,147,0.12)] px-3.5 py-2.5 text-xs text-[var(--pink)]">
                {aiError}
              </div>
            )}
          </form>

          {aiReport && (
            <div className="space-y-6">
              <HeadToHeadCompare targetReport={aiReport} lang={lang} />
              <NewGalacticosReport report={aiReport} />
            </div>
          )}
        </div>
      )}

      {/* ================= TAB 2: YOUR DATA (CSV + MANUAL) ================= */}
      {activeTab === "data" && (
        <div className="space-y-6">
          <div className="ng-panel p-6">
            {/* Sub-tab Switcher: Manual Input vs Upload CSV */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--line)] pb-4">
              <div className="flex rounded-full border border-[var(--line-2)] bg-[var(--panel-2)] p-1 text-xs font-bold">
                <button
                  type="button"
                  onClick={() => setDataMode("manual")}
                  className={`inline-flex items-center gap-1.5 rounded-full px-4 py-1.5 transition ${
                    dataMode === "manual"
                      ? "bg-[var(--lime)] text-[#080b12]"
                      : "text-[var(--muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  <SlidersHorizontal className="h-3.5 w-3.5" />
                  {lang === "ar" ? "إدخال الأرقام يدوياً" : "Enter Stats Manually"}
                </button>
                <button
                  type="button"
                  onClick={() => setDataMode("csv")}
                  className={`inline-flex items-center gap-1.5 rounded-full px-4 py-1.5 transition ${
                    dataMode === "csv"
                      ? "bg-[var(--cyan)] text-[#080b12]"
                      : "text-[var(--muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  <FileSpreadsheet className="h-3.5 w-3.5" />
                  {lang === "ar" ? "رفع ملف CSV" : "Upload CSV File"}
                </button>
              </div>

              {dataMode === "manual" ? (
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <button
                    type="button"
                    onClick={() => loadSamplePreset("mid")}
                    className="rounded-full border border-[var(--line-2)] bg-[var(--panel-2)] px-3 py-1 font-semibold text-[var(--muted)] hover:border-[var(--lime)] hover:text-[var(--lime)]"
                  >
                    + Sample MID
                  </button>
                  <button
                    type="button"
                    onClick={() => loadSamplePreset("fwd")}
                    className="rounded-full border border-[var(--line-2)] bg-[var(--panel-2)] px-3 py-1 font-semibold text-[var(--muted)] hover:border-[var(--cyan)] hover:text-[var(--cyan)]"
                  >
                    + Sample FWD
                  </button>
                </div>
              ) : (
                <a
                  href={customTemplateCsvUrl()}
                  download="new_galacticos_template.csv"
                  className="inline-flex items-center gap-1.5 rounded-full border border-[var(--cyan)] px-3.5 py-1.5 text-xs font-bold text-[var(--cyan)] hover:bg-[rgba(63,216,255,0.1)]"
                >
                  <Download className="h-3.5 w-3.5" />
                  {lang === "ar" ? "تحميل قالب CSV جاهز" : "Download CSV Template"}
                </a>
              )}
            </div>

            {/* SUB-TAB A: MANUAL INPUT */}
            {dataMode === "manual" && (
              <form onSubmit={handleManualSubmit} className="mt-5 space-y-5">
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
                  <div className="lg:col-span-2">
                    <label className="mb-1 block text-xs font-semibold text-[var(--muted)]">
                      {lang === "ar" ? "اسم اللاعب *" : "Player Name *"}
                    </label>
                    <input
                      type="text"
                      required
                      value={mName}
                      onChange={(e) => setMName(e.target.value)}
                      placeholder="e.g. Ahmed Hassan"
                      className="w-full rounded-xl border border-[var(--line-2)] bg-[var(--panel-2)] px-3 py-2 text-xs text-[var(--ink)] focus:border-[var(--lime)] focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-semibold text-[var(--muted)]">
                      {lang === "ar" ? "المركز *" : "Position *"}
                    </label>
                    <select
                      value={mPos}
                      onChange={(e) => setMPos(e.target.value as PositionML)}
                      className="w-full rounded-xl border border-[var(--line-2)] bg-[var(--panel-2)] px-3 py-2 text-xs font-bold text-[var(--ink)] focus:border-[var(--lime)] focus:outline-none"
                    >
                      <option value="DEF">DEF (Defender)</option>
                      <option value="MID">MID (Midfielder)</option>
                      <option value="FWD">FWD (Forward)</option>
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-semibold text-[var(--muted)]">
                      {lang === "ar" ? "السن" : "Age"}
                    </label>
                    <input
                      type="number"
                      min={14}
                      max={45}
                      value={mAge}
                      onChange={(e) => setMAge(e.target.value)}
                      className="w-full rounded-xl border border-[var(--line-2)] bg-[var(--panel-2)] px-3 py-2 text-xs text-[var(--ink)] tabular-nums focus:border-[var(--lime)] focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-semibold text-[var(--muted)]">
                      {lang === "ar" ? "الدقائق" : "Minutes"}
                    </label>
                    <input
                      type="number"
                      min={0}
                      max={6000}
                      value={mMinutes}
                      onChange={(e) => setMMinutes(e.target.value)}
                      className="w-full rounded-xl border border-[var(--line-2)] bg-[var(--panel-2)] px-3 py-2 text-xs text-[var(--ink)] tabular-nums focus:border-[var(--lime)] focus:outline-none"
                    />
                  </div>
                </div>

                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
                  <div>
                    <label className="mb-1 block text-xs font-semibold text-[var(--muted)]">{lang === "ar" ? "النادي" : "Club"}</label>
                    <input
                      type="text"
                      value={mTeam}
                      onChange={(e) => setMTeam(e.target.value)}
                      placeholder="Custom Club"
                      className="w-full rounded-xl border border-[var(--line-2)] bg-[var(--panel-2)] px-3 py-2 text-xs text-[var(--ink)] focus:border-[var(--lime)] focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-semibold text-[var(--muted)]">{lang === "ar" ? "الدوري" : "League"}</label>
                    <input
                      type="text"
                      value={mLeague}
                      onChange={(e) => setMLeague(e.target.value)}
                      placeholder="Custom League"
                      className="w-full rounded-xl border border-[var(--line-2)] bg-[var(--panel-2)] px-3 py-2 text-xs text-[var(--ink)] focus:border-[var(--lime)] focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-semibold text-[var(--muted)]">Height (cm)</label>
                    <input
                      type="number"
                      value={mHeight}
                      onChange={(e) => setMHeight(e.target.value)}
                      className="w-full rounded-xl border border-[var(--line-2)] bg-[var(--panel-2)] px-3 py-2 text-xs text-[var(--ink)] tabular-nums focus:border-[var(--lime)] focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-semibold text-[var(--muted)]">League Power (40-100)</label>
                    <input
                      type="number"
                      min={40}
                      max={100}
                      step="0.5"
                      value={mLpr}
                      onChange={(e) => setMLpr(e.target.value)}
                      className="w-full rounded-xl border border-[var(--line-2)] bg-[var(--panel-2)] px-3 py-2 text-xs text-[var(--ink)] tabular-nums focus:border-[var(--lime)] focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-semibold text-[var(--muted)]">Value (€M)</label>
                    <input
                      type="number"
                      min={0}
                      step="0.1"
                      value={mValueM}
                      onChange={(e) => setMValueM(e.target.value)}
                      placeholder="e.g. 5.0"
                      className="w-full rounded-xl border border-[var(--line-2)] bg-[var(--panel-2)] px-3 py-2 text-xs text-[var(--ink)] tabular-nums focus:border-[var(--lime)] focus:outline-none"
                    />
                  </div>
                </div>

                {/* Per-90 Stats Grid */}
                <div>
                  <div className="mb-2 flex items-center justify-between">
                    <span className="text-xs font-bold uppercase tracking-wider text-[var(--lime)]">
                      {lang === "ar" ? "إحصائيات لكل 90 دقيقة (اترك أي خانة غير متوفرة فارغة)" : "Per-90 & Percentage Stats (Leave unavailable metrics blank — MNAR safe)"}
                    </span>
                  </div>
                  <div className="grid gap-2.5 sm:grid-cols-2 md:grid-cols-4">
                    {MANUAL_FIELDS.map((f) => (
                      <div key={f.key}>
                        <label className="mb-1 block text-[11px] font-medium text-[var(--muted)]">{f.label}</label>
                        <input
                          type="number"
                          step="0.01"
                          value={mStats[f.key] ?? ""}
                          onChange={(e) => setMStats((prev) => ({ ...prev, [f.key]: e.target.value }))}
                          placeholder={f.placeholder}
                          className="w-full rounded-xl border border-[var(--line)] bg-[var(--panel-2)] px-3 py-1.5 text-xs text-[var(--ink)] tabular-nums placeholder-[var(--faint)] focus:border-[var(--lime)] focus:outline-none"
                        />
                      </div>
                    ))}
                  </div>
                </div>

                {manualError && (
                  <div className="rounded-xl bg-[rgba(255,107,147,0.12)] px-3.5 py-2 text-xs text-[var(--pink)]">
                    {manualError}
                  </div>
                )}

                <div className="flex justify-end">
                  <button
                    type="submit"
                    disabled={manualLoading}
                    className="ng-cta inline-flex items-center gap-2 rounded-full px-6 py-2.5 text-xs"
                  >
                    {manualLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <CheckCircle2 className="h-4 w-4" />}
                    {manualLoading
                      ? "Running 3 ML Models..."
                      : lang === "ar"
                        ? "شغّل الـ 3 موديلات وقارن الآن"
                        : "Run 3 ML Models & Compare"}
                  </button>
                </div>
              </form>
            )}

            {/* SUB-TAB B: UPLOAD CSV */}
            {dataMode === "csv" && (
              <div className="mt-5 space-y-4">
                <label className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-[var(--line-2)] bg-[var(--panel-2)]/60 p-8 text-center transition hover:border-[var(--cyan)]">
                  <UploadCloud className="h-9 w-9 text-[var(--cyan)]" />
                  <span className="mt-2 font-display text-sm font-bold text-[var(--ink)]">
                    {csvLoading
                      ? "Evaluating CSV through 3 ML/DL models..."
                      : lang === "ar"
                        ? "اضغط لاختيار ملف CSV (حتى 50 لاعب في المرة)"
                        : "Click to upload a .csv file (up to 50 outfield players per batch)"}
                  </span>
                  <span className="mt-1 text-xs text-[var(--muted)]">
                    Supports standard 41-feature columns or simple aliases (`player_name`, `position_group`, `age`, `goals_p90`, `passes_p90`, etc.)
                  </span>
                  <input
                    type="file"
                    accept=".csv,text/csv"
                    disabled={csvLoading}
                    onChange={(e) => handleCsvFile(e.target.files?.[0] || null)}
                    className="hidden"
                  />
                </label>

                {csvError && (
                  <div className="rounded-xl bg-[rgba(255,107,147,0.12)] px-3.5 py-2 text-xs text-[var(--pink)]">
                    {csvError}
                  </div>
                )}

                {csvBatch && (
                  <div className="space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-[rgba(200,255,77,0.08)] px-4 py-2.5 text-xs">
                      <span className="font-bold text-[var(--lime)]">
                        Evaluated {csvBatch.evaluated_count} / {csvBatch.total_rows} players through all 3 ML models.
                      </span>
                      {csvBatch.skipped_count > 0 && (
                        <span className="text-[var(--pink)]">{csvBatch.skipped_count} skipped</span>
                      )}
                    </div>

                    {csvBatch.warnings.length > 0 && (
                      <div className="rounded-xl border border-[var(--line)] bg-[var(--panel-2)] p-3 text-[11px] text-[var(--muted)]">
                        {csvBatch.warnings.map((w, i) => (
                          <div key={i}>• {w}</div>
                        ))}
                      </div>
                    )}

                    <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
                      {csvBatch.reports.map((rep) => {
                        const active = customReport?.report_id === rep.report_id;
                        return (
                          <button
                            key={rep.report_id}
                            type="button"
                            onClick={() => setCustomReport(rep)}
                            className={`ng-card-hover flex flex-col rounded-2xl border p-3.5 text-start transition ${
                              active
                                ? "border-[var(--lime)] bg-[rgba(200,255,77,0.08)]"
                                : "border-[var(--line)] bg-[var(--panel-2)]"
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="truncate font-display text-sm font-bold text-[var(--ink)]">{rep.player.name}</span>
                              <span className="rounded-full bg-[var(--panel)] px-2 py-0.5 text-[10px] font-bold text-[var(--lime)]">
                                {rep.player.ml_position_group}
                              </span>
                            </div>
                            <div className="mt-0.5 text-[11px] text-[var(--muted)]">
                              {rep.player.team} · {rep.player.age ?? "?"}y · {rep.models?.tactical_role.primary_role}
                            </div>
                            <div className="mt-2 flex items-center justify-between text-[11px] font-bold tabular-nums">
                              <span className="text-[var(--cyan)]">Decision {rep.models?.decision.decision_score.toFixed(1)}</span>
                              <span className="text-[var(--lime)]">Breakout {rep.models?.u23_breakout.breakout_prob_pct.toFixed(1)}%</span>
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {customReport && (
            <div className="space-y-6">
              <HeadToHeadCompare targetReport={customReport} lang={lang} />
              <NewGalacticosReport report={customReport} />
            </div>
          )}
        </div>
      )}
    </main>
  );
}

export default function StudioPage() {
  return (
    <Suspense fallback={<div className="p-8 text-center text-xs text-[var(--muted)]">Loading Studio...</div>}>
      <StudioInner />
    </Suspense>
  );
}
