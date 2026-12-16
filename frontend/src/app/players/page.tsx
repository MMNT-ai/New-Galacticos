"use client";

import React, { Suspense, useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import {
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  Filter,
  Loader2,
  RotateCcw,
  Search,
  Sparkles,
  Users,
} from "lucide-react";
import { findSimilarPlayers, getFilterOptions, searchPlayers } from "@/lib/api";
import { loadJsonPref, saveJsonPref } from "@/lib/cookies";
import type {
  DatasetPoolKind,
  FilterOptions,
  PlayerSearchResponse,
  SimilarPlayersResponse,
} from "@/types/scouting";
import { useApp } from "@/components/AppContext";
import { DICT } from "@/lib/i18n";
import { AvatarTile } from "@/components/AvatarTile";
import { MissingPlayerFallback } from "@/components/MissingPlayerFallback";

interface SavedExplorerPrefs {
  posGroup?: string;
  league?: string;
  country?: string;
  tacticalRole?: string;
  minAge?: string;
  maxAgeLocal?: string;
  maxValueM?: string;
  minMinutes?: string;
  minRating?: string;
  sortBy?: string;
  similarRefName?: string;
  similarDataset?: "all" | "api_football" | "nextgen";
  samePosOnly?: boolean;
}

function ExplorerInner() {
  const router = useRouter();
  const sp = useSearchParams();
  const { lang, datasetPool, setDatasetPool, maxAge, maxBudgetM, applyBarFilters } = useApp();
  const dict = DICT[lang];
  const isAr = lang === "ar";

  const [mode, setMode] = useState<"browse" | "similar">(sp.get("similar_to") ? "similar" : "browse");
  const [queryInput, setQueryInput] = useState(sp.get("q") ?? "");
  const [appliedQuery, setAppliedQuery] = useState(sp.get("q") ?? "");

  // Rich Filter State (persisted in cookies + synced with URL)
  const [posGroup, setPosGroup] = useState(sp.get("position_group") ?? "");
  const [league, setLeague] = useState(sp.get("league") ?? "");
  const [country, setCountry] = useState(sp.get("country") ?? "");
  const [tacticalRole, setTacticalRole] = useState(sp.get("tactical_role") ?? "");
  const [minAge, setMinAge] = useState(sp.get("min_age") ?? "");
  const [maxAgeLocal, setMaxAgeLocal] = useState(sp.get("max_age") ?? "");
  const [maxValueM, setMaxValueM] = useState(sp.get("max_value_m") ?? "");
  const [minMinutes, setMinMinutes] = useState(sp.get("min_minutes") ?? "");
  const [minRating, setMinRating] = useState(sp.get("min_rating") ?? "");
  const [sortBy, setSortBy] = useState(sp.get("sort_by") ?? (sp.get("q") ? "relevance" : "rating"));
  const [page, setPage] = useState(Number(sp.get("page") ?? "1") || 1);

  // "Similar To Player" State (e.g. Messi in Egyptian Premier League under 24)
  const [similarRefInput, setSimilarRefInput] = useState(sp.get("similar_to") ?? "Lionel Messi");
  const [similarDataset, setSimilarDataset] = useState<"all" | "api_football" | "nextgen">("all");
  const [samePosOnly, setSamePosOnly] = useState<boolean>(true);
  const [similarResp, setSimilarResp] = useState<SimilarPlayersResponse | null>(null);
  const [similarError, setSimilarError] = useState<string | null>(null);
  const [similarLoading, setSimilarLoading] = useState(false);

  const [filters, setFilters] = useState<FilterOptions | null>(null);
  const [allLeaguesUnion, setAllLeaguesUnion] = useState<string[]>([]);
  const [data, setData] = useState<PlayerSearchResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [hydrated, setHydrated] = useState(false);

  // Hydrate saved filter preferences from cookies ONLY when URL has no explicit overrides
  useEffect(() => {
    const hasUrlParams = Array.from(sp.keys()).length > 0;
    if (!hasUrlParams) {
      const saved = loadJsonPref<SavedExplorerPrefs>("explorer_filters", {});
      if (saved.posGroup) setPosGroup(saved.posGroup);
      if (saved.league) setLeague(saved.league);
      if (saved.country) setCountry(saved.country);
      if (saved.tacticalRole) setTacticalRole(saved.tacticalRole);
      if (saved.minAge) setMinAge(saved.minAge);
      if (saved.maxAgeLocal) setMaxAgeLocal(saved.maxAgeLocal);
      if (saved.maxValueM) setMaxValueM(saved.maxValueM);
      if (saved.minMinutes) setMinMinutes(saved.minMinutes);
      if (saved.minRating) setMinRating(saved.minRating);
      if (saved.sortBy) setSortBy(saved.sortBy);
      if (saved.similarRefName) setSimilarRefInput(saved.similarRefName);
      if (saved.similarDataset) setSimilarDataset(saved.similarDataset);
      if (typeof saved.samePosOnly === "boolean") setSamePosOnly(saved.samePosOnly);
    }
    setHydrated(true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Save filter preferences to cookie whenever changed
  useEffect(() => {
    if (!hydrated) return;
    saveJsonPref<SavedExplorerPrefs>("explorer_filters", {
      posGroup,
      league,
      country,
      tacticalRole,
      minAge,
      maxAgeLocal,
      maxValueM,
      minMinutes,
      minRating,
      sortBy,
      similarRefName: similarRefInput,
      similarDataset,
      samePosOnly,
    });
  }, [
    hydrated,
    posGroup,
    league,
    country,
    tacticalRole,
    minAge,
    maxAgeLocal,
    maxValueM,
    minMinutes,
    minRating,
    sortBy,
    similarRefInput,
    similarDataset,
    samePosOnly,
  ]);

  useEffect(() => {
    const dsParam = sp.get("dataset");
    if (dsParam === "api_football" || dsParam === "nextgen") {
      setDatasetPool(dsParam);
    }
    const qUrl = sp.get("q") ?? "";
    if (qUrl !== appliedQuery) {
      setQueryInput(qUrl);
      setAppliedQuery(qUrl);
      if (qUrl.trim()) setSortBy("relevance");
    }
    if (sp.get("max_age")) setMaxAgeLocal(sp.get("max_age") ?? "");
    if (sp.get("max_value_m")) setMaxValueM(sp.get("max_value_m") ?? "");
    if (sp.get("league")) setLeague(sp.get("league") ?? "");
    if (sp.get("similar_to")) {
      setSimilarRefInput(sp.get("similar_to") ?? "");
      setMode("similar");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sp]);

  // Fetch filter options for active pool AND union leagues for "Similar To" mode
  useEffect(() => {
    getFilterOptions(datasetPool).then(setFilters).catch(() => {});
  }, [datasetPool]);

  useEffect(() => {
    Promise.all([getFilterOptions("api_football"), getFilterOptions("nextgen")])
      .then(([a, n]) => {
        const union = Array.from(new Set([...a.leagues, ...n.leagues])).sort();
        setAllLeaguesUnion(union);
      })
      .catch(() => {});
  }, []);

  const loadPlayers = useCallback(async () => {
    if (!hydrated || mode !== "browse") return;
    setLoading(true);
    try {
      const effMaxAge = maxAgeLocal ? Number(maxAgeLocal) : applyBarFilters ? maxAge : undefined;
      const effMaxValM = maxValueM ? Number(maxValueM) : applyBarFilters ? maxBudgetM : undefined;
      const resp = await searchPlayers({
        q: appliedQuery.trim() || undefined,
        dataset: datasetPool,
        position_group: posGroup || undefined,
        league: league || undefined,
        country: country || undefined,
        tactical_role: tacticalRole || undefined,
        min_age: minAge ? Number(minAge) : undefined,
        max_age: effMaxAge && Number.isFinite(effMaxAge) ? effMaxAge : undefined,
        max_value_eur: effMaxValM && Number.isFinite(effMaxValM) ? effMaxValM * 1_000_000 : undefined,
        min_minutes: minMinutes ? Number(minMinutes) : undefined,
        min_rating: minRating ? Number(minRating) : undefined,
        sort_by: sortBy,
        sort_dir: "desc",
        page,
        page_size: 24,
      });
      setData(resp);
    } finally {
      setLoading(false);
    }
  }, [
    hydrated,
    mode,
    appliedQuery,
    applyBarFilters,
    country,
    datasetPool,
    league,
    maxAge,
    maxAgeLocal,
    maxBudgetM,
    maxValueM,
    minAge,
    minMinutes,
    minRating,
    page,
    posGroup,
    sortBy,
    tacticalRole,
  ]);

  useEffect(() => {
    loadPlayers();
  }, [loadPlayers]);

  const runSimilarSearch = useCallback(async () => {
    const refName = similarRefInput.trim();
    if (!refName) return;
    setSimilarLoading(true);
    setSimilarError(null);
    try {
      const res = await findSimilarPlayers({
        player_name: refName,
        dataset: similarDataset,
        league: league || undefined,
        country: country || undefined,
        position_group: posGroup || undefined,
        tactical_role: tacticalRole || undefined,
        min_age: minAge ? Number(minAge) : undefined,
        max_age: maxAgeLocal ? Number(maxAgeLocal) : undefined,
        max_value_eur: maxValueM ? Number(maxValueM) * 1_000_000 : undefined,
        min_minutes: minMinutes ? Number(minMinutes) : 0,
        min_rating: minRating ? Number(minRating) : undefined,
        same_position_only: samePosOnly,
        limit: 18,
      });
      setSimilarResp(res);
    } catch (err) {
      setSimilarResp(null);
      setSimilarError(err instanceof Error ? err.message : "Failed to find similar players.");
    } finally {
      setSimilarLoading(false);
    }
  }, [
    similarRefInput,
    similarDataset,
    league,
    country,
    posGroup,
    tacticalRole,
    minAge,
    maxAgeLocal,
    maxValueM,
    minMinutes,
    minRating,
    samePosOnly,
  ]);

  useEffect(() => {
    if (hydrated && mode === "similar" && similarRefInput.trim()) {
      runSimilarSearch();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hydrated, mode, similarDataset, league, country, posGroup, tacticalRole, minAge, maxAgeLocal, maxValueM, minMinutes, minRating, samePosOnly]);

  function submitSearch(e: React.FormEvent) {
    e.preventDefault();
    if (mode === "similar") {
      runSimilarSearch();
      return;
    }
    setPage(1);
    setAppliedQuery(queryInput);
    if (queryInput.trim()) setSortBy("relevance");
    const params = new URLSearchParams();
    params.set("dataset", datasetPool);
    if (queryInput.trim()) params.set("q", queryInput.trim());
    if (league) params.set("league", league);
    if (posGroup) params.set("position_group", posGroup);
    if (maxAgeLocal) params.set("max_age", maxAgeLocal);
    if (maxValueM) params.set("max_value_m", maxValueM);
    router.replace(`/players?${params.toString()}`);
  }

  function clearFilters() {
    setQueryInput("");
    setAppliedQuery("");
    setPosGroup("");
    setLeague("");
    setCountry("");
    setTacticalRole("");
    setMinAge("");
    setMaxAgeLocal("");
    setMaxValueM("");
    setMinMinutes("");
    setMinRating("");
    setSortBy("rating");
    setPage(1);
    router.replace(`/players?dataset=${datasetPool}`);
  }

  const totalPages = data ? Math.max(1, Math.ceil(data.total / data.page_size)) : 1;
  const leagueList = mode === "similar" && similarDataset === "all" && allLeaguesUnion.length > 0 ? allLeaguesUnion : filters?.leagues ?? [];

  return (
    <div className="space-y-6 pb-20">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <span className="text-[10.5px] font-bold uppercase tracking-[0.18em] text-[var(--lime)]">
            {mode === "similar"
              ? isAr
                ? "محرك التشابه التكتيكي (Model 2) — فلترة بالدوري والسن والقيمة"
                : "Model 2 Filtered Style Twins · Cross-Dataset"
              : datasetPool === "api_football"
              ? dict.dsApiDesc
              : dict.dsNextDesc}
          </span>
          <h1 className="font-display mt-1 text-2xl font-bold text-[var(--ink)] sm:text-3xl">
            {mode === "similar"
              ? isAr
                ? "اكتشف شبيه أي لاعب بفلاتر الدوري والسن"
                : "Find Players Similar To Any Star"
              : isAr
              ? "مستكشف قاعدة بيانات اللاعبين"
              : "Player Database Explorer"}
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {/* Mode Switch: Browse Database vs Find Similar To Player */}
          <div className="flex items-center rounded-full border border-[var(--line-2)] bg-[var(--panel)] p-1 text-xs font-bold">
            <button
              type="button"
              onClick={() => setMode("browse")}
              className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 transition ${
                mode === "browse" ? "bg-[var(--lime)] text-[#080b12]" : "text-[var(--muted)] hover:text-[var(--ink)]"
              }`}
            >
              <Users className="h-3.5 w-3.5" />
              <span>{isAr ? "تصفح وفلترة" : "Browse & Filter"}</span>
            </button>
            <button
              type="button"
              onClick={() => setMode("similar")}
              className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 transition ${
                mode === "similar" ? "bg-[var(--violet)] text-white" : "text-[var(--muted)] hover:text-[var(--ink)]"
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" />
              <span>{isAr ? "لاعب مشابه لـ..." : "Similar To Player"}</span>
            </button>
          </div>

          {mode === "browse" && (
            <div className="flex items-center rounded-full border border-[var(--line)] bg-[var(--panel)] p-1 text-xs font-bold">
              {(["api_football", "nextgen"] as DatasetPoolKind[]).map((pool) => (
                <button
                  key={pool}
                  type="button"
                  onClick={() => {
                    setDatasetPool(pool);
                    setPage(1);
                  }}
                  className={`rounded-full px-3 py-1.5 transition ${
                    datasetPool === pool
                      ? pool === "api_football"
                        ? "bg-[var(--lime)] text-[#080b12]"
                        : "bg-[var(--cyan)] text-[#080b12]"
                      : "text-[var(--muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  {pool === "api_football" ? dict.dsApiShort : dict.dsNextShort}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Unified Smart Filter Console (Persisted in Site Cookies) */}
      <form onSubmit={submitSearch} className="ng-panel space-y-3.5 p-4 sm:p-5">
        <div className="grid gap-3 md:grid-cols-12">
          {mode === "browse" ? (
            <div className="relative md:col-span-5">
              <Search className="pointer-events-none absolute start-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--faint)]" />
              <input
                type="text"
                value={queryInput}
                onChange={(e) => setQueryInput(e.target.value)}
                placeholder={isAr ? "ابحث بالاسم أو النادي (مثال: Messi, Salah, Al Ahly)..." : "Search player name or club (accent-insensitive)..."}
                className="w-full rounded-full border border-[var(--line-2)] bg-[var(--panel-2)] py-2.5 pe-4 ps-10 text-xs text-[var(--ink)] placeholder-[var(--faint)] focus:border-[var(--lime)] focus:outline-none"
              />
            </div>
          ) : (
            <div className="relative md:col-span-5">
              <Sparkles className="pointer-events-none absolute start-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--violet)]" />
              <input
                type="text"
                value={similarRefInput}
                onChange={(e) => setSimilarRefInput(e.target.value)}
                placeholder={isAr ? "اسم اللاعب المرجعي (مثلاً: Lionel Messi, Mohamed Salah)..." : "Reference star (e.g. Lionel Messi, Mohamed Salah, Pedri)..."}
                className="w-full rounded-full border border-[rgba(139,123,255,0.45)] bg-[var(--panel-2)] py-2.5 pe-4 ps-10 text-xs text-[var(--ink)] placeholder-[var(--faint)] focus:border-[var(--violet)] focus:outline-none"
              />
            </div>
          )}

          {/* League Selector */}
          <div className="md:col-span-3">
            <select
              value={league}
              onChange={(e) => {
                setLeague(e.target.value);
                setPage(1);
              }}
              className="w-full rounded-full border border-[var(--line)] bg-[var(--panel-2)] px-3.5 py-2.5 text-xs text-[var(--ink)]"
            >
              <option value="">
                {isAr ? `كل الدوريات (${leagueList.length})` : `All Competitions (${leagueList.length})`}
              </option>
              {leagueList.map((lg) => (
                <option key={lg} value={lg}>
                  {lg}
                </option>
              ))}
            </select>
          </div>

          {/* Position Group */}
          <div className="md:col-span-2">
            <select
              value={posGroup}
              onChange={(e) => {
                setPosGroup(e.target.value);
                setPage(1);
              }}
              className="w-full rounded-full border border-[var(--line)] bg-[var(--panel-2)] px-3.5 py-2.5 text-xs text-[var(--ink)]"
            >
              <option value="">{isAr ? "كل المراكز" : "All Positions"}</option>
              {(filters?.position_groups ?? ["FW", "MF", "DF", "GK"]).map((pg) => (
                <option key={pg} value={pg}>
                  {pg}
                </option>
              ))}
            </select>
          </div>

          <div className="md:col-span-2">
            <button type="submit" className="ng-cta w-full rounded-full py-2.5 text-xs">
              {mode === "similar" ? (isAr ? "هات الشبيه" : "Find Twins") : isAr ? "بحث" : "Search"}
            </button>
          </div>
        </div>

        {/* Row 2: Tactical Role, Country, Age Min/Max, Value Max, Min Minutes, Min Rating */}
        <div className="grid gap-2.5 border-t border-[var(--line)] pt-3 sm:grid-cols-2 lg:grid-cols-7">
          <select
            value={tacticalRole}
            onChange={(e) => {
              setTacticalRole(e.target.value);
              setPage(1);
            }}
            className="rounded-xl border border-[var(--line)] bg-[var(--panel-2)] px-3 py-2 text-xs text-[var(--ink)]"
          >
            <option value="">{isAr ? "كل الأدوار التكتيكية" : "All 11 Tactical Roles"}</option>
            {(filters?.tactical_roles ?? []).map((r) => (
              <option key={r} value={r}>
                {r.replace(/_/g, " ")}
              </option>
            ))}
          </select>

          <input
            type="text"
            value={country}
            onChange={(e) => {
              setCountry(e.target.value);
              setPage(1);
            }}
            placeholder={isAr ? "الدولة (مثال: Egypt / Brazil)" : "Country (e.g. Egypt, Brazil)"}
            className="rounded-xl border border-[var(--line)] bg-[var(--panel-2)] px-3 py-2 text-xs text-[var(--ink)] placeholder-[var(--faint)]"
          />

          <input
            type="number"
            min={15}
            max={45}
            value={minAge}
            onChange={(e) => {
              setMinAge(e.target.value);
              setPage(1);
            }}
            placeholder={isAr ? "أقل سن" : "Min Age"}
            className="rounded-xl border border-[var(--line)] bg-[var(--panel-2)] px-3 py-2 text-xs text-[var(--ink)] placeholder-[var(--faint)] tabular-nums"
          />

          <input
            type="number"
            min={15}
            max={45}
            value={maxAgeLocal}
            onChange={(e) => {
              setMaxAgeLocal(e.target.value);
              setPage(1);
            }}
            placeholder={isAr ? "أقصى سن (مثال: 24)" : "Max Age (e.g. 24)"}
            className="rounded-xl border border-[var(--line)] bg-[var(--panel-2)] px-3 py-2 text-xs text-[var(--ink)] placeholder-[var(--faint)] tabular-nums"
          />

          <input
            type="number"
            min={0.1}
            step={0.5}
            value={maxValueM}
            onChange={(e) => {
              setMaxValueM(e.target.value);
              setPage(1);
            }}
            placeholder={isAr ? "أقصى قيمة €M (مثال: 5)" : "Max Value €M (e.g. 15)"}
            className="rounded-xl border border-[var(--line)] bg-[var(--panel-2)] px-3 py-2 text-xs text-[var(--ink)] placeholder-[var(--faint)] tabular-nums"
          />

          <input
            type="number"
            min={0}
            step={90}
            value={minMinutes}
            onChange={(e) => {
              setMinMinutes(e.target.value);
              setPage(1);
            }}
            placeholder={isAr ? "أقل دقائق (مثال: 300)" : "Min Minutes (e.g. 300)"}
            className="rounded-xl border border-[var(--line)] bg-[var(--panel-2)] px-3 py-2 text-xs text-[var(--ink)] placeholder-[var(--faint)] tabular-nums"
          />

          <input
            type="number"
            min={5}
            max={9.5}
            step={0.1}
            value={minRating}
            onChange={(e) => {
              setMinRating(e.target.value);
              setPage(1);
            }}
            placeholder={isAr ? "أقل تقييم (مثال: 6.8)" : "Min Rating (e.g. 6.8)"}
            className="rounded-xl border border-[var(--line)] bg-[var(--panel-2)] px-3 py-2 text-xs text-[var(--ink)] placeholder-[var(--faint)] tabular-nums"
          />
        </div>

        {/* Row 3: Quick Presets + Pool / Sort + Clear */}
        <div className="flex flex-wrap items-center justify-between gap-2.5 border-t border-[var(--line)] pt-3 text-xs">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="inline-flex items-center gap-1 text-[11px] font-bold text-[var(--faint)]">
              <Filter className="h-3 w-3" /> {isAr ? "اختصارات:" : "Quick:"}
            </span>
            <button
              type="button"
              onClick={() => {
                setMode("similar");
                setSimilarRefInput("Lionel Messi");
                setLeague("");
                setCountry("Egypt");
                setMaxAgeLocal("25");
                setSimilarDataset("all");
              }}
              className="rounded-full border border-[rgba(139,123,255,0.4)] bg-[rgba(139,123,255,0.1)] px-2.5 py-1 text-[11px] font-semibold text-[var(--violet)] hover:bg-[rgba(139,123,255,0.2)]"
            >
              {isAr ? "شبيه ميسي في الدوري المصري ≤25" : "Messi Twin · Egypt ≤25"}
            </button>
            <button
              type="button"
              onClick={() => {
                setMode("browse");
                setCountry("Egypt");
                setLeague("");
                setMaxAgeLocal("23");
                setPage(1);
              }}
              className="rounded-full border border-[var(--line)] bg-[var(--panel-2)] px-2.5 py-1 text-[11px] font-semibold text-[var(--ink)] hover:border-[var(--lime)]"
            >
              {isAr ? "مواهب الدوري المصري U23" : "Egypt League U23"}
            </button>
            <button
              type="button"
              onClick={() => {
                setMode("browse");
                setCountry("");
                setLeague("");
                setMaxAgeLocal("21");
                setMaxValueM("15");
                setMinMinutes("450");
                setSortBy("rating");
                setPage(1);
              }}
              className="rounded-full border border-[var(--line)] bg-[var(--panel-2)] px-2.5 py-1 text-[11px] font-semibold text-[var(--ink)] hover:border-[var(--lime)]"
            >
              {isAr ? "صفقات U21 أقل من €15M" : "U21 Bargains ≤€15M"}
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {mode === "similar" ? (
              <>
                <select
                  value={similarDataset}
                  onChange={(e) => setSimilarDataset(e.target.value as "all" | "api_football" | "nextgen")}
                  className="rounded-full border border-[var(--line)] bg-[var(--panel-2)] px-3 py-1.5 text-xs text-[var(--ink)]"
                >
                  <option value="all">{isAr ? "المصدر: API FB + NextGen" : "Pool: Both (API FB + NextGen)"}</option>
                  <option value="api_football">API FB (41/41)</option>
                  <option value="nextgen">NextGen (17.7k)</option>
                </select>
                <label className="inline-flex cursor-pointer items-center gap-1.5 text-[11px] text-[var(--muted)]">
                  <input
                    type="checkbox"
                    checked={samePosOnly}
                    onChange={(e) => setSamePosOnly(e.target.checked)}
                    className="accent-[var(--violet)]"
                  />
                  <span>{isAr ? "نفس المركز فقط" : "Same Pos Only"}</span>
                </label>
              </>
            ) : (
              <select
                value={sortBy}
                onChange={(e) => {
                  setSortBy(e.target.value);
                  setPage(1);
                }}
                className="rounded-full border border-[var(--line)] bg-[var(--panel-2)] px-3 py-1.5 text-xs text-[var(--ink)]"
              >
                <option value="relevance">Sort: Relevance</option>
                <option value="rating">Sort: Rating</option>
                <option value="minutes">Sort: Minutes</option>
                <option value="goals_p90">Sort: Goals / 90</option>
                <option value="assists_p90">Sort: Assists / 90</option>
                <option value="market_value_eur">Sort: Market Value</option>
                <option value="age">Sort: Age</option>
              </select>
            )}

            <button
              type="button"
              onClick={clearFilters}
              className="inline-flex items-center gap-1 rounded-full border border-[var(--line)] bg-[var(--panel-2)] px-3 py-1.5 text-[11px] font-semibold text-[var(--muted)] hover:text-[var(--ink)]"
            >
              <RotateCcw className="h-3 w-3" /> {isAr ? "مسح الفلاتر" : "Reset"}
            </button>
          </div>
        </div>
      </form>

      {/* RESULTS AREA */}
      {mode === "similar" ? (
        similarLoading ? (
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {Array.from({ length: 6 }).map((_, idx) => (
              <div key={idx} className="ng-panel ng-shimmer h-40" />
            ))}
          </div>
        ) : similarError ? (
          <div className="ng-panel border-[rgba(255,95,126,0.35)] p-6 text-center text-sm text-[var(--pink)]">
            {similarError}
          </div>
        ) : similarResp ? (
          <div className="space-y-4">
            <div className="ng-panel flex flex-wrap items-center justify-between gap-3 border-[rgba(139,123,255,0.35)] px-5 py-3.5 text-xs">
              <div className="flex items-center gap-3">
                <AvatarTile
                  name={similarResp.reference_player.name}
                  photoUrl={similarResp.reference_player.photo_url}
                  size="sm"
                />
                <div>
                  <div className="font-display font-bold text-[var(--ink)]">
                    {isAr ? "اللاعب المرجعي:" : "Reference:"} {similarResp.reference_player.name}{" "}
                    <span className="text-[var(--violet)]">
                      ({(similarResp.reference_role ?? similarResp.reference_player.position).replace(/_/g, " ")})
                    </span>
                  </div>
                  <div className="text-[11px] text-[var(--faint)]">
                    {similarResp.reference_player.team} · {similarResp.reference_player.league} ·{" "}
                    {similarResp.total_candidates_checked.toLocaleString("en-US")} {isAr ? "لاعب تم فحصهم" : "candidates evaluated"}
                  </div>
                </div>
              </div>
              <Link
                href={`/players/${similarResp.reference_player.player_id}`}
                className="rounded-full border border-[var(--line-2)] px-3 py-1 font-semibold text-[var(--cyan)] hover:border-[var(--cyan)]"
              >
                {isAr ? "افتح تقرير المرجع" : "Open Reference Report"}
              </Link>
            </div>

            {similarResp.items.length === 0 ? (
              <div className="ng-panel p-8 text-center text-sm text-[var(--muted)]">
                {isAr
                  ? "لا يوجد لاعبين مطابقين لكل هذه الفلاتر. جرب تخفيف السن أو اختيار كل الدوريات."
                  : "No similar players matched all active filters. Try relaxing Age, Value, or League filters."}
              </div>
            ) : (
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                {similarResp.items.map((tw, idx) => (
                  <Link
                    key={`${tw.player_id}-${idx}`}
                    href={`/players/${tw.player_id}`}
                    className="ng-panel ng-card-hover flex flex-col justify-between p-5"
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="flex min-w-0 items-center gap-3">
                        <AvatarTile name={tw.player_name} photoUrl={tw.photo_url} size="md" />
                        <div className="min-w-0">
                          <h2 className="font-display truncate text-base font-bold text-[var(--ink)]">
                            #{idx + 1} {tw.player_name}
                          </h2>
                          <p className="truncate text-xs text-[var(--faint)]">
                            {tw.teams_played} · {tw.league_name_clean}
                          </p>
                        </div>
                      </div>
                      <span className="shrink-0 rounded-full bg-[rgba(200,255,77,0.14)] px-2.5 py-0.5 text-xs font-extrabold text-[var(--lime)] tabular-nums">
                        {tw.cosine_similarity_score.toFixed(1)}%
                      </span>
                    </div>

                    <div className="mt-3 flex flex-wrap gap-1.5 text-[10.5px]">
                      <span className="rounded-md bg-[var(--panel-2)] px-2 py-0.5 text-[var(--ink)]">
                        {tw.primary_tactical_role.replace(/_/g, " ")}
                      </span>
                      {tw.dataset_source && (
                        <span className="rounded-md border border-[var(--line)] px-2 py-0.5 uppercase text-[var(--cyan)]">
                          {tw.dataset_source === "api_football" ? "API FB" : "NextGen"}
                        </span>
                      )}
                      {tw.games_rating !== null && (
                        <span className="rounded-md bg-[var(--panel-2)] px-2 py-0.5 font-bold text-[var(--lime)] tabular-nums">
                          ★ {tw.games_rating.toFixed(2)}
                        </span>
                      )}
                    </div>

                    <div className="mt-3 flex items-center justify-between border-t border-[var(--line)] pt-2.5 text-xs text-[var(--muted)] tabular-nums">
                      <span>
                        {tw.player_age ? `${Math.round(tw.player_age)}y` : "—"} · G/90 {tw.goals_p90 ?? "—"} · A/90{" "}
                        {tw.assists_p90 ?? "—"}
                      </span>
                      <span className="font-bold text-[var(--lime)]">
                        {tw.market_value_eur ? `€${(tw.market_value_eur / 1e6).toFixed(1)}M` : "—"}
                      </span>
                    </div>
                  </Link>
                ))}
              </div>
            )}
          </div>
        ) : null
      ) : loading ? (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {Array.from({ length: 6 }).map((_, idx) => (
            <div key={idx} className="ng-panel ng-shimmer h-40" />
          ))}
        </div>
      ) : data && data.items.length === 0 ? (
        <MissingPlayerFallback initialQuery={appliedQuery} context="not_found" />
      ) : (
        data && (
          <>
            <div className="flex items-center justify-between text-xs text-[var(--muted)]">
              <span className="tabular-nums">
                <strong className="text-[var(--ink)]">{data.total.toLocaleString("en-US")}</strong>{" "}
                {isAr ? "لاعب مطابق" : "players matched"}
              </span>
              <span className="text-[11px] text-[var(--faint)]">
                {isAr ? "الفلاتر محفوظة تلقائياً في الكوكيز" : "Filters auto-saved in cookies"}
              </span>
            </div>

            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {data.items.map((p, idx) => (
                <Link
                  key={p.player_id}
                  href={`/players/${p.player_id}`}
                  className="ng-panel ng-card-hover flex flex-col justify-between p-5"
                  style={{ animationDelay: `${idx * 20}ms` }}
                >
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex min-w-0 items-center gap-3">
                      <AvatarTile name={p.name} photoUrl={p.photo_url} size="md" />
                      <div className="min-w-0">
                        <h2 className="font-display truncate text-base font-bold text-[var(--ink)]">{p.name}</h2>
                        <p className="truncate text-xs text-[var(--faint)]">
                          {p.team} · {p.league}
                        </p>
                      </div>
                    </div>
                    <span className="rounded-full border border-[var(--line)] bg-[var(--panel-2)] px-2.5 py-0.5 text-[11px] font-bold text-[var(--lime)] tabular-nums">
                      {p.rating ? p.rating.toFixed(2) : p.position_group}
                    </span>
                  </div>

                  <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--line)] pt-3 text-xs text-[var(--muted)] tabular-nums">
                    <span>
                      {p.age ?? "?"}y · {p.position}
                    </span>
                    <span className="font-bold text-[var(--lime)]">
                      {p.market_value_eur ? `€${(p.market_value_eur / 1e6).toFixed(1)}M` : "N/A"}
                    </span>
                    <span className="inline-flex items-center gap-1 text-[var(--cyan)]">
                      Scout <ArrowRight className="h-3 w-3" />
                    </span>
                  </div>
                </Link>
              ))}
            </div>

            <div className="flex items-center justify-between text-xs text-[var(--muted)]">
              <span>
                Page <strong className="text-[var(--ink)]">{data.page}</strong> of{" "}
                <strong className="text-[var(--ink)]">{totalPages}</strong>
              </span>
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  className="inline-flex items-center gap-1 rounded-full border border-[var(--line)] bg-[var(--panel)] px-3.5 py-1.5 disabled:opacity-40"
                >
                  <ChevronLeft className="h-3.5 w-3.5" /> Prev
                </button>
                <button
                  type="button"
                  disabled={page >= totalPages}
                  onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                  className="inline-flex items-center gap-1 rounded-full border border-[var(--line)] bg-[var(--panel)] px-3.5 py-1.5 disabled:opacity-40"
                >
                  Next <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </>
        )
      )}
    </div>
  );
}

export default function PlayersPage() {
  return (
    <Suspense
      fallback={
        <div className="flex h-60 items-center justify-center">
          <Loader2 className="h-6 w-6 animate-spin text-[var(--lime)]" />
        </div>
      }
    >
      <ExplorerInner />
    </Suspense>
  );
}
