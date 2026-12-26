"use client";

import React, { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { ArrowRight, Bot, ChevronDown, Database, KeyRound, Moon, Search, Sparkles, Star, Sun, Video } from "lucide-react";
import { searchPlayers } from "@/lib/api";
import { DICT } from "@/lib/i18n";
import type { AnalystMode, PlayerSummary } from "@/types/scouting";
import { useApp } from "./AppContext";

export function TopShell() {
  const {
    theme,
    toggleTheme,
    lang,
    toggleLang,
    analystMode,
    setAnalystMode,
    datasetPool,
    setDatasetPool,
    maxAge,
    setMaxAge,
    maxBudgetM,
    setMaxBudgetM,
    applyBarFilters,
    setApplyBarFilters,
    shortlist,
    aiStatus,
    setAiModalOpen,
    setXiModalOpen,
    setShortlistModalOpen,
  } = useApp();

  const router = useRouter();
  const pathname = usePathname();
  const dict = DICT[lang];

  const [query, setQuery] = useState("");
  const [results, setResults] = useState<PlayerSummary[]>([]);
  const [total, setTotal] = useState<number | null>(null);
  const [openSuggest, setOpenSuggest] = useState(false);
  const [searching, setSearching] = useState(false);
  const [modeMenuOpen, setModeMenuOpen] = useState(false);

  const searchWrapRef = useRef<HTMLDivElement>(null);
  const modeWrapRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    function handleOut(e: MouseEvent) {
      if (searchWrapRef.current && !searchWrapRef.current.contains(e.target as Node)) {
        setOpenSuggest(false);
      }
      if (modeWrapRef.current && !modeWrapRef.current.contains(e.target as Node)) {
        setModeMenuOpen(false);
      }
    }
    document.addEventListener("mousedown", handleOut);
    return () => document.removeEventListener("mousedown", handleOut);
  }, []);

  useEffect(() => {
    const cleaned = query.trim();
    if (cleaned.length < 2) {
      setResults([]);
      setTotal(null);
      return;
    }
    const ctrl = new AbortController();
    const timer = setTimeout(async () => {
      setSearching(true);
      try {
        const res = await searchPlayers(
          {
            q: cleaned,
            dataset: datasetPool,
            sort_by: "relevance",
            page: 1,
            page_size: 7,
          },
          ctrl.signal
        );
        setResults(res.items);
        setTotal(res.total);
        setOpenSuggest(true);
      } catch {
        // abort ignored
      } finally {
        setSearching(false);
      }
    }, 200);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  }, [query, datasetPool]);

  function submitSearch(e: React.FormEvent) {
    e.preventDefault();
    const cleaned = query.trim();
    setOpenSuggest(false);
    const sp = new URLSearchParams();
    sp.set("dataset", datasetPool);
    if (cleaned) sp.set("q", cleaned);
    // Only apply Age/Value caps when user explicitly enabled the filter toggle (never silently hide Messi/Salah!)
    if (applyBarFilters) {
      sp.set("max_age", String(maxAge));
      sp.set("max_value_m", String(maxBudgetM));
    }
    router.push(`/players?${sp.toString()}`);
  }

  const modeOrder: AnalystMode[] = ["blueprint", "twin", "bargain", "redflag"];

  return (
    <>
      <header className="no-print sticky top-0 z-40 border-b border-[var(--line)] bg-[color:var(--bg)]/85 backdrop-blur-md">
        <div className="mx-auto flex max-w-[1260px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          {/* Brand */}
          <Link href="/" className="flex items-center gap-2.5 text-sm font-bold tracking-[0.18em] text-[var(--ink)]">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--lime)] shadow-[0_0_14px_var(--lime)]" />
            <span className="font-display">{dict.brand}</span>
          </Link>

          {/* Desktop Search Pill + Age/Value Filters */}
          <div ref={searchWrapRef} className="relative hidden flex-1 items-center gap-2 md:flex md:max-w-xl">
            <form
              onSubmit={submitSearch}
              className="flex flex-1 items-center gap-2 rounded-full border border-[var(--line-2)] bg-[var(--panel-2)] py-1.5 pe-1.5 ps-4 transition focus-within:border-[var(--lime)]"
            >
              <Search className="h-4 w-4 shrink-0 text-[var(--faint)]" />
              <input
                type="text"
                value={query}
                onFocus={() => query.trim().length >= 2 && setOpenSuggest(true)}
                onChange={(e) => setQuery(e.target.value)}
                placeholder={dict.searchPlaceholder}
                className="w-full bg-transparent text-xs text-[var(--ink)] placeholder-[var(--faint)] focus:outline-none"
              />
              <button
                type="submit"
                aria-label="Search"
                className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[var(--lime)] text-[#080b12] transition hover:scale-105"
              >
                <ArrowRight className="h-4 w-4" />
              </button>
            </form>

            {/* Filter Pills: Toggleable Age & Value (€M) persisted in cookies */}
            <button
              type="button"
              onClick={() => setApplyBarFilters(!applyBarFilters)}
              title={lang === "ar" ? "تفعيل/تعطيل فلتر السن والميزانية في البحث السريع" : "Toggle Age & Value cap during quick search"}
              className={`rounded-full border px-2.5 py-1.5 text-[10.5px] font-bold transition ${
                applyBarFilters
                  ? "border-[var(--lime)] bg-[rgba(200,255,77,0.14)] text-[var(--lime)]"
                  : "border-[var(--line)] bg-[var(--panel)] text-[var(--faint)] hover:text-[var(--ink)]"
              }`}
            >
              {applyBarFilters ? "Cap ON" : "Cap OFF"}
            </button>
            <label
              className={`flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-[11px] transition ${
                applyBarFilters
                  ? "border-[rgba(200,255,77,0.4)] bg-[var(--panel)] text-[var(--ink)]"
                  : "border-[var(--line)] bg-[var(--panel)] text-[var(--faint)] opacity-75"
              }`}
            >
              <span>{dict.fAgeShort}</span>
              <input
                type="number"
                min={16}
                max={45}
                value={maxAge}
                onChange={(e) => {
                  setMaxAge(Math.max(16, Math.min(45, Number(e.target.value) || 25)));
                  setApplyBarFilters(true);
                }}
                className="w-9 bg-transparent text-center font-bold text-[var(--lime)] tabular-nums focus:outline-none"
              />
            </label>
            <label
              className={`flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-[11px] transition ${
                applyBarFilters
                  ? "border-[rgba(200,255,77,0.4)] bg-[var(--panel)] text-[var(--ink)]"
                  : "border-[var(--line)] bg-[var(--panel)] text-[var(--faint)] opacity-75"
              }`}
            >
              <span>{dict.fValueShort}</span>
              <input
                type="number"
                min={1}
                max={300}
                value={maxBudgetM}
                onChange={(e) => {
                  setMaxBudgetM(Math.max(1, Math.min(300, Number(e.target.value) || 30)));
                  setApplyBarFilters(true);
                }}
                className="w-10 bg-transparent text-center font-bold text-[var(--lime)] tabular-nums focus:outline-none"
              />
            </label>

            {/* Live Autocomplete Suggestions */}
            {openSuggest && (
              <div className="ng-pop absolute start-0 top-full z-50 mt-2 w-full max-w-md overflow-hidden rounded-2xl border border-[var(--line-2)] bg-[var(--panel)] shadow-2xl">
                {searching ? (
                  <div className="px-4 py-3 text-xs text-[var(--muted)]">Searching...</div>
                ) : results.length > 0 ? (
                  <div className="divide-y divide-[var(--line)]">
                    {results.map((p) => (
                      <Link
                        key={p.player_id}
                        href={`/players/${p.player_id}`}
                        onClick={() => setOpenSuggest(false)}
                        className="flex items-center justify-between px-4 py-2.5 text-xs transition hover:bg-[rgba(200,255,77,0.06)]"
                      >
                        <div>
                          <div className="font-display font-semibold text-[var(--ink)]">{p.name}</div>
                          <div className="text-[11px] text-[var(--faint)]">
                            {p.team} · {p.league} · {p.age ?? "?"}y
                          </div>
                        </div>
                        <span className="rounded-full border border-[var(--line)] bg-[var(--panel-2)] px-2.5 py-0.5 text-[10px] font-bold text-[var(--lime)] tabular-nums">
                          {p.position_group} {p.rating ? `· ${p.rating.toFixed(2)}` : ""}
                        </span>
                      </Link>
                    ))}
                    <button
                      type="button"
                      onClick={submitSearch}
                      className="flex w-full items-center justify-between bg-[var(--panel-2)] px-4 py-2 text-[11px] font-semibold text-[var(--lime)]"
                    >
                      <span>View all {total} matches</span>
                      <ArrowRight className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ) : (
                  <div className="p-4 text-xs">
                    <p className="font-semibold text-[var(--ink)]">
                      &ldquo;{query.trim()}&rdquo; {dict.notFound}
                    </p>
                    <div className="mt-2.5 flex gap-2">
                      <button
                        type="button"
                        onClick={submitSearch}
                        className="rounded-full bg-[var(--lime)] px-3 py-1 text-[11px] font-bold text-[#080b12]"
                      >
                        Try Web Lookup
                      </button>
                      <Link
                        href={`/analyze?player=${encodeURIComponent(query.trim())}`}
                        onClick={() => setOpenSuggest(false)}
                        className="rounded-full border border-[var(--line-2)] px-3 py-1 text-[11px] font-semibold text-[var(--ink)]"
                      >
                        Upload Video CV
                      </Link>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Right Action Controls */}
          <div className="flex items-center gap-1.5 sm:gap-2">
            {/* 4-Mode Data Source Switch: API FB · NextGen · AI Scout · Your Data */}
            <div className="flex items-center rounded-full border border-[var(--line-2)] bg-[var(--panel)] p-0.5 text-[10.5px] font-bold shadow-sm">
              <button
                type="button"
                title={dict.dsApiDesc}
                onClick={() => {
                  setDatasetPool("api_football");
                  if (pathname.startsWith("/studio")) router.push("/players?dataset=api_football");
                }}
                className={`rounded-full px-2.5 py-1 transition ${
                  !pathname.startsWith("/studio") && datasetPool === "api_football"
                    ? "bg-[var(--lime)] text-[#080b12] shadow-sm"
                    : "text-[var(--muted)] hover:text-[var(--ink)]"
                }`}
              >
                {dict.dsApiShort}
              </button>
              <button
                type="button"
                title={dict.dsNextDesc}
                onClick={() => {
                  setDatasetPool("nextgen");
                  if (pathname.startsWith("/studio")) router.push("/players?dataset=nextgen");
                }}
                className={`rounded-full px-2.5 py-1 transition ${
                  !pathname.startsWith("/studio") && datasetPool === "nextgen"
                    ? "bg-[var(--cyan)] text-[#080b12] shadow-sm"
                    : "text-[var(--muted)] hover:text-[var(--ink)]"
                }`}
              >
                {dict.dsNextShort}
              </button>
              <Link
                href="/studio?tab=ai"
                title={dict.dsAiScoutDesc}
                className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 transition ${
                  pathname.startsWith("/studio")
                    ? "bg-[var(--violet)] text-white shadow-sm"
                    : "text-[var(--muted)] hover:text-[var(--ink)]"
                }`}
              >
                <Sparkles className="h-3 w-3" />
                <span>{dict.dsAiScoutShort}</span>
              </Link>
              <Link
                href="/studio?tab=data"
                title={dict.dsYourDataDesc}
                className="inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-[var(--muted)] transition hover:bg-[rgba(200,255,77,0.12)] hover:text-[var(--lime)]"
              >
                <Database className="h-3 w-3" />
                <span>{dict.dsYourDataShort}</span>
              </Link>
            </div>

            <Link
              href="/agent"
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-bold transition ${
                pathname.startsWith("/agent")
                  ? "border-[var(--cyan)] bg-[rgba(63,216,255,0.14)] text-[var(--cyan)] shadow-[0_0_16px_rgba(63,216,255,0.2)]"
                  : "border-[var(--line)] bg-[var(--panel)] text-[var(--ink)] hover:border-[var(--cyan)] hover:text-[var(--cyan)]"
              }`}
              title={lang === "ar" ? "وكيل الكشافة الذكي (RAG + حوار + مقارنات)" : "AI Scouting Agency (RAG + Multi-Turn Chat + Tools)"}
            >
              <Bot className="h-3.5 w-3.5" />
              <span>{lang === "ar" ? "الوكيل الذكي" : "AI Agent"}</span>
            </Link>

            <Link
              href="/players"
              className={`hidden rounded-full px-3 py-1.5 text-xs font-semibold transition sm:inline-flex ${
                pathname.startsWith("/players")
                  ? "bg-[var(--panel-2)] text-[var(--lime)] border border-[var(--line-2)]"
                  : "text-[var(--muted)] hover:text-[var(--ink)]"
              }`}
            >
              {dict.explorerNav}
            </Link>

            <Link
              href="/analyze"
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-semibold transition ${
                pathname.startsWith("/analyze")
                  ? "border-[var(--lime)] bg-[rgba(200,255,77,0.1)] text-[var(--lime)]"
                  : "border-[var(--line)] bg-[var(--panel)] text-[var(--muted)] hover:text-[var(--ink)]"
              }`}
            >
              <Video className="h-3.5 w-3.5" />
              <span className="hidden lg:inline">{dict.videoNav}</span>
            </Link>

            {/* Analyst Mode Selector */}
            <div ref={modeWrapRef} className="relative">
              <button
                type="button"
                onClick={() => setModeMenuOpen((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded-full border border-[var(--line)] bg-[var(--panel)] px-3 py-1.5 text-xs font-semibold text-[var(--ink)] hover:border-[var(--line-2)]"
              >
                <span className="h-2 w-2 rounded-full bg-[var(--lime)]" />
                <span className="hidden sm:inline">{dict.modes[analystMode].title}</span>
                <ChevronDown className="h-3 w-3 text-[var(--faint)]" />
              </button>
              {modeMenuOpen && (
                <div className="ng-pop absolute end-0 top-full z-50 mt-2 w-64 rounded-2xl border border-[var(--line-2)] bg-[var(--panel)] p-2 shadow-2xl">
                  {modeOrder.map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => {
                        setAnalystMode(m);
                        setModeMenuOpen(false);
                      }}
                      className={`flex w-full flex-col rounded-xl px-3 py-2 text-start text-xs transition ${
                        analystMode === m ? "bg-[rgba(200,255,77,0.08)] text-[var(--lime)]" : "text-[var(--ink)] hover:bg-[var(--panel-2)]"
                      }`}
                    >
                      <span className="font-bold">{dict.modes[m].title}</span>
                      <span className="text-[11px] text-[var(--faint)]">{dict.modes[m].sub}</span>
                    </button>
                  ))}
                </div>
              )}
            </div>

            <button
              type="button"
              onClick={() => setXiModalOpen(true)}
              className="rounded-full border border-[var(--line)] bg-[var(--panel)] px-2.5 py-1.5 text-xs font-bold text-[var(--muted)] hover:border-[var(--line-2)] hover:text-[var(--ink)]"
              title={dict.budgetXiBtn}
            >
              XI
            </button>

            <button
              type="button"
              onClick={() => setShortlistModalOpen(true)}
              className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-1.5 text-xs font-bold ${
                shortlist.length > 0
                  ? "border-[var(--lime)] text-[var(--lime)]"
                  : "border-[var(--line)] text-[var(--muted)]"
              } bg-[var(--panel)]`}
              title={dict.shortlistBtn}
            >
              <Star className="h-3.5 w-3.5" />
              <span className="tabular-nums">{shortlist.length}</span>
            </button>

            <button
              type="button"
              onClick={() => setAiModalOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-full border border-[var(--line)] bg-[var(--panel)] px-2.5 py-1.5 text-xs font-semibold text-[var(--ink)] hover:border-[var(--line-2)]"
              title={dict.apiKeyBtn}
            >
              <span className={`h-2 w-2 rounded-full ${aiStatus.configured ? "bg-[var(--lime)]" : "bg-[var(--pink)]"}`} />
              <KeyRound className="h-3.5 w-3.5" />
              <span className="hidden lg:inline">{dict.apiKeyBtn}</span>
            </button>

            <button
              type="button"
              onClick={toggleTheme}
              aria-label="Toggle theme"
              className="flex h-8 w-8 items-center justify-center rounded-full border border-[var(--line)] bg-[var(--panel)] text-[var(--muted)] hover:text-[var(--ink)]"
            >
              {theme === "dark" ? <Sun className="h-4 w-4 text-[var(--lime)]" /> : <Moon className="h-4 w-4" />}
            </button>

            <button
              type="button"
              onClick={toggleLang}
              className="flex items-center gap-1 rounded-full border border-[var(--line)] bg-[var(--panel)] px-2.5 py-1.5 text-[11px] font-bold"
            >
              <span className={lang === "en" ? "text-[var(--lime)]" : "text-[var(--faint)]"}>EN</span>
              <span className="text-[var(--faint)]">/</span>
              <span className={lang === "ar" ? "text-[var(--lime)]" : "text-[var(--faint)]"}>AR</span>
            </button>
          </div>
        </div>
      </header>

      {/* Mobile Bottom Dock matching Section 5 */}
      <div
        className="no-print fixed bottom-0 left-0 right-0 z-40 border-t border-[var(--line)] bg-[color:var(--bg)]/95 px-3 py-2.5 backdrop-blur-md md:hidden"
        style={{ paddingBottom: "calc(10px + env(safe-area-inset-bottom))" }}
      >
        <form onSubmit={submitSearch} className="flex items-center gap-2">
          <div className="flex flex-1 items-center gap-2 rounded-full border border-[var(--line-2)] bg-[var(--panel-2)] px-3 py-1.5">
            <Search className="h-3.5 w-3.5 text-[var(--faint)]" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={dict.searchPlaceholder}
              className="w-full bg-transparent text-xs text-[var(--ink)] focus:outline-none"
            />
          </div>
          <label className="flex items-center gap-1 rounded-full border border-[var(--line)] bg-[var(--panel)] px-2.5 py-1.5 text-[10px] text-[var(--faint)]">
            <span>{dict.fAgeShort}</span>
            <input
              type="number"
              value={maxAge}
              onChange={(e) => setMaxAge(Number(e.target.value) || 25)}
              className="w-7 bg-transparent text-center font-bold text-[var(--lime)] focus:outline-none"
            />
          </label>
          <button
            type="submit"
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[var(--lime)] text-[#080b12]"
          >
            <ArrowRight className="h-4 w-4" />
          </button>
        </form>
      </div>
    </>
  );
}
