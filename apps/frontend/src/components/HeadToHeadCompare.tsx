"use client";

import React, { useEffect, useRef, useState } from "react";
import { ArrowLeftRight, Loader2, Search, Sparkles, X } from "lucide-react";
import { getPlayerReport, searchPlayers } from "@/lib/api";
import type { DatasetPoolKind, FullPlayerReport, PlayerSummary, RadarAxisItem } from "@/types/scouting";
import { DualRadarChart } from "./DualRadarChart";
import { AvatarTile } from "./AvatarTile";

function fmtNum(v: unknown, digits = 2): string {
  if (v === null || v === undefined || v === "") return "—";
  const n = Number(v);
  if (Number.isNaN(n)) return "—";
  return n.toFixed(digits);
}

function fmtEur(v: number | null | undefined): string {
  if (v === null || v === undefined) return "—";
  if (v >= 1_000_000) return `€${(v / 1_000_000).toFixed(1)}M`;
  if (v >= 1_000) return `€${(v / 1_000).toFixed(0)}k`;
  return `€${v.toFixed(0)}`;
}

export function HeadToHeadCompare({
  targetReport,
  lang = "en",
}: {
  targetReport: FullPlayerReport;
  lang?: "en" | "ar";
}) {
  const [pool, setPool] = useState<DatasetPoolKind>("api_football");
  const [query, setQuery] = useState("");
  const [suggestions, setSuggestions] = useState<PlayerSummary[]>([]);
  const [openDrop, setOpenDrop] = useState(false);
  const [searching, setSearching] = useState(false);
  const [loadingPeer, setLoadingPeer] = useState(false);
  const [peerReport, setPeerReport] = useState<FullPlayerReport | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const boxRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    function onOut(e: MouseEvent) {
      if (boxRef.current && !boxRef.current.contains(e.target as Node)) {
        setOpenDrop(false);
      }
    }
    document.addEventListener("mousedown", onOut);
    return () => document.removeEventListener("mousedown", onOut);
  }, []);

  useEffect(() => {
    const q = query.trim();
    if (q.length < 2) {
      setSuggestions([]);
      return;
    }
    const ctrl = new AbortController();
    const t = setTimeout(async () => {
      setSearching(true);
      try {
        const res = await searchPlayers(
          { q, dataset: pool, sort_by: "relevance", page: 1, page_size: 8 },
          ctrl.signal
        );
        setSuggestions(res.items);
        setOpenDrop(true);
      } catch {
        // ignore abort
      } finally {
        setSearching(false);
      }
    }, 220);
    return () => {
      clearTimeout(t);
      ctrl.abort();
    };
  }, [query, pool]);

  async function selectPeer(p: PlayerSummary) {
    setOpenDrop(false);
    setQuery(p.name);
    setLoadingPeer(true);
    setErr(null);
    try {
      const rep = await getPlayerReport(p.player_id);
      setPeerReport(rep);
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Failed to load player report");
    } finally {
      setLoadingPeer(false);
    }
  }

  // Build aligned 6-axis radar between Target and Selected Peer
  const radarAxes: RadarAxisItem[] = (() => {
    const base = targetReport.extras?.radar_axes || [];
    if (!peerReport) return base;
    const peerMap = new Map<string, number>();
    (peerReport.extras?.radar_axes || []).forEach((ax) => peerMap.set(ax.key, ax.him));
    return base.map((ax) => ({
      ...ax,
      twin: peerMap.has(ax.key) ? peerMap.get(ax.key)! : null,
    }));
  })();

  const metricRows: { key: string; label: string; targetVal: number | null; peerVal: number | null; digits?: number; suffix?: string }[] = peerReport
    ? [
        {
          key: "decision",
          label: lang === "ar" ? "درجة القرار (Decision)" : "Decision Score",
          targetVal: targetReport.models?.decision.decision_score ?? null,
          peerVal: peerReport.models?.decision.decision_score ?? null,
          digits: 1,
        },
        {
          key: "breakout",
          label: lang === "ar" ? "احتمالية الانفجار U23" : "Breakout Prob %",
          targetVal: targetReport.models?.u23_breakout.breakout_prob_pct ?? null,
          peerVal: peerReport.models?.u23_breakout.breakout_prob_pct ?? null,
          digits: 1,
          suffix: "%",
        },
        {
          key: "xrating",
          label: "xRating",
          targetVal: targetReport.models?.u23_breakout.x_rating ?? null,
          peerVal: peerReport.models?.u23_breakout.x_rating ?? null,
          digits: 2,
        },
        {
          key: "goals_p90",
          label: lang === "ar" ? "أهداف / 90" : "Goals / 90",
          targetVal: (targetReport.current_season_stats.goals_p90 as number | null) ?? null,
          peerVal: (peerReport.current_season_stats.goals_p90 as number | null) ?? null,
        },
        {
          key: "assists_p90",
          label: lang === "ar" ? "أسيست / 90" : "Assists / 90",
          targetVal: (targetReport.current_season_stats.assists_p90 as number | null) ?? null,
          peerVal: (peerReport.current_season_stats.assists_p90 as number | null) ?? null,
        },
        {
          key: "shots_p90",
          label: lang === "ar" ? "تسديدات / 90" : "Shots / 90",
          targetVal: (targetReport.current_season_stats.shots_p90 as number | null) ?? null,
          peerVal: (peerReport.current_season_stats.shots_p90 as number | null) ?? null,
        },
        {
          key: "passes_p90",
          label: lang === "ar" ? "تمريرات / 90" : "Passes / 90",
          targetVal: (targetReport.current_season_stats.passes_p90 as number | null) ?? null,
          peerVal: (peerReport.current_season_stats.passes_p90 as number | null) ?? null,
          digits: 1,
        },
        {
          key: "chances_created_p90",
          label: lang === "ar" ? "صناعة فرص / 90" : "Key Passes / 90",
          targetVal: (targetReport.current_season_stats.chances_created_p90 as number | null) ?? null,
          peerVal: (peerReport.current_season_stats.chances_created_p90 as number | null) ?? null,
        },
        {
          key: "dribbles_p90",
          label: lang === "ar" ? "مراوغات ناجحة / 90" : "Dribbles / 90",
          targetVal: (targetReport.current_season_stats.dribbles_p90 as number | null) ?? null,
          peerVal: (peerReport.current_season_stats.dribbles_p90 as number | null) ?? null,
        },
        {
          key: "tackles_p90",
          label: lang === "ar" ? "تاكلينج / 90" : "Tackles / 90",
          targetVal: (targetReport.current_season_stats.tackles_p90 as number | null) ?? null,
          peerVal: (peerReport.current_season_stats.tackles_p90 as number | null) ?? null,
        },
        {
          key: "interceptions_p90",
          label: lang === "ar" ? "اعتراضات / 90" : "Interceptions / 90",
          targetVal: (targetReport.current_season_stats.interceptions_p90 as number | null) ?? null,
          peerVal: (peerReport.current_season_stats.interceptions_p90 as number | null) ?? null,
        },
      ]
    : [];

  return (
    <section className="ng-panel p-5 sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-[rgba(63,216,255,0.12)] text-[var(--cyan)]">
            <ArrowLeftRight className="h-4 w-4" />
          </span>
          <div>
            <h3 className="font-display text-base font-bold text-[var(--ink)]">
              {lang === "ar" ? "مقارنة مباشرة مع API FB أو NextGen" : "Head-to-Head Compare vs API FB & NextGen"}
            </h3>
            <p className="text-xs text-[var(--muted)]">
              {lang === "ar"
                ? `قارن ${targetReport.player.name} مباشرة مع أي لاعب من قاعدة API FB أو NextGen`
                : `Benchmark ${targetReport.player.name} side-by-side against any player from API FB (41/41) or NextGen (17.7k)`}
            </p>
          </div>
        </div>

        {/* Pool Toggle + Search Input */}
        <div ref={boxRef} className="relative flex w-full flex-wrap items-center gap-2 sm:w-auto">
          <div className="flex rounded-full border border-[var(--line)] bg-[var(--panel-2)] p-0.5 text-[11px] font-bold">
            <button
              type="button"
              onClick={() => setPool("api_football")}
              className={`rounded-full px-2.5 py-1 transition ${
                pool === "api_football" ? "bg-[var(--lime)] text-[#080b12]" : "text-[var(--muted)] hover:text-[var(--ink)]"
              }`}
            >
              API FB
            </button>
            <button
              type="button"
              onClick={() => setPool("nextgen")}
              className={`rounded-full px-2.5 py-1 transition ${
                pool === "nextgen" ? "bg-[var(--cyan)] text-[#080b12]" : "text-[var(--muted)] hover:text-[var(--ink)]"
              }`}
            >
              NextGen
            </button>
          </div>

          <div className="relative flex-1 sm:w-64">
            <Search className="pointer-events-none absolute start-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--faint)]" />
            <input
              type="text"
              value={query}
              onFocus={() => suggestions.length > 0 && setOpenDrop(true)}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={lang === "ar" ? "ابحث عن لاعب للمقارنة..." : "Search player to compare..."}
              className="w-full rounded-full border border-[var(--line-2)] bg-[var(--panel-2)] py-1.5 pe-8 ps-8 text-xs text-[var(--ink)] placeholder-[var(--faint)] focus:border-[var(--cyan)] focus:outline-none"
            />
            {query && (
              <button
                type="button"
                onClick={() => {
                  setQuery("");
                  setPeerReport(null);
                  setSuggestions([]);
                }}
                className="absolute end-2.5 top-1/2 -translate-y-1/2 text-[var(--faint)] hover:text-[var(--ink)]"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}

            {openDrop && (
              <div className="ng-pop absolute end-0 top-full z-50 mt-1.5 max-h-64 w-full min-w-[260px] overflow-y-auto rounded-2xl border border-[var(--line-2)] bg-[var(--panel)] p-1 shadow-2xl">
                {searching ? (
                  <div className="flex items-center gap-2 px-3 py-2 text-xs text-[var(--muted)]">
                    <Loader2 className="h-3.5 w-3.5 animate-spin" /> Searching...
                  </div>
                ) : suggestions.length === 0 ? (
                  <div className="px-3 py-2 text-xs text-[var(--muted)]">No matching players in {pool === "api_football" ? "API FB" : "NextGen"}.</div>
                ) : (
                  suggestions.map((p) => (
                    <button
                      key={p.player_id}
                      type="button"
                      onClick={() => selectPeer(p)}
                      className="flex w-full items-center justify-between gap-2 rounded-xl px-2.5 py-2 text-start text-xs transition hover:bg-[var(--panel-2)]"
                    >
                      <div className="min-w-0">
                        <div className="truncate font-semibold text-[var(--ink)]">{p.name}</div>
                        <div className="truncate text-[10.5px] text-[var(--faint)]">
                          {p.team} · {p.league} · {p.age ?? "?"}y
                        </div>
                      </div>
                      <span className="shrink-0 rounded-full border border-[var(--line)] px-2 py-0.5 text-[10px] font-bold text-[var(--cyan)]">
                        {p.position_group}
                      </span>
                    </button>
                  ))
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      {err && <div className="mt-3 rounded-xl bg-[rgba(255,107,147,0.12)] px-3 py-2 text-xs text-[var(--pink)]">{err}</div>}

      {loadingPeer && (
        <div className="mt-5 flex items-center justify-center gap-2 py-8 text-xs text-[var(--muted)]">
          <Loader2 className="h-4 w-4 animate-spin text-[var(--cyan)]" /> Loading comparison report...
        </div>
      )}

      {!loadingPeer && !peerReport && (
        <div className="mt-4 flex items-center justify-between rounded-2xl border border-dashed border-[var(--line-2)] bg-[var(--panel-2)]/60 px-4 py-3.5 text-xs text-[var(--muted)]">
          <span className="inline-flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-[var(--lime)]" />
            {lang === "ar"
              ? "اكتب اسم أي لاعب من API FB أو NextGen فوق عشان تشوف رادار المقارنة وجدول الفروقات فوراً."
              : "Pick any player from API FB or NextGen above to unlock live Dual Radar & Per-90 Delta comparison."}
          </span>
        </div>
      )}

      {!loadingPeer && peerReport && (
        <div className="mt-5 grid gap-5 lg:grid-cols-12">
          {/* Left: Dual Radar */}
          <div className="ng-panel-sm flex flex-col justify-between p-4 lg:col-span-5">
            <div className="mb-3 grid grid-cols-2 gap-2 text-xs">
              <div className="rounded-xl border border-[rgba(200,255,77,0.3)] bg-[rgba(200,255,77,0.06)] p-2.5">
                <div className="text-[10px] font-bold uppercase tracking-wider text-[var(--lime)]">Target</div>
                <div className="mt-0.5 truncate font-display font-bold text-[var(--ink)]">{targetReport.player.name}</div>
                <div className="truncate text-[10.5px] text-[var(--muted)]">
                  {targetReport.models?.tactical_role.primary_role || targetReport.player.position} · {targetReport.player.age ?? "?"}y
                </div>
              </div>
              <div className="rounded-xl border border-[rgba(139,123,255,0.35)] bg-[rgba(139,123,255,0.08)] p-2.5">
                <div className="flex items-center justify-between gap-1">
                  <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--violet)]">
                    {peerReport.data_source === "api_football" ? "API FB" : "NextGen"}
                  </span>
                  <AvatarTile name={peerReport.player.name} photoUrl={peerReport.player.photo_url} size="sm" />
                </div>
                <div className="mt-0.5 truncate font-display font-bold text-[var(--ink)]">{peerReport.player.name}</div>
                <div className="truncate text-[10.5px] text-[var(--muted)]">
                  {peerReport.models?.tactical_role.primary_role || peerReport.player.position} · {fmtEur(peerReport.player.market_value_eur)}
                </div>
              </div>
            </div>

            <DualRadarChart
              axes={radarAxes}
              playerName={targetReport.player.name}
              twinName={peerReport.player.name}
            />
          </div>

          {/* Right: Head-to-Head Metrics Table */}
          <div className="ng-panel-sm overflow-x-auto p-4 lg:col-span-7">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-[var(--line)] text-[10.5px] uppercase tracking-wider text-[var(--faint)]">
                  <th className="py-2 text-start font-semibold">{lang === "ar" ? "المعيار" : "Metric"}</th>
                  <th className="py-2 text-end font-semibold text-[var(--lime)]">{targetReport.player.name}</th>
                  <th className="py-2 text-end font-semibold text-[var(--violet)]">{peerReport.player.name}</th>
                  <th className="py-2 text-end font-semibold">{lang === "ar" ? "الفرق" : "Delta"}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--line)]">
                {metricRows.map((row) => {
                  const d = row.digits ?? 2;
                  const suf = row.suffix ?? "";
                  const hasBoth = row.targetVal !== null && row.peerVal !== null;
                  const diff = hasBoth ? (row.targetVal as number) - (row.peerVal as number) : null;
                  return (
                    <tr key={row.key} className="transition hover:bg-[var(--panel)]/60">
                      <td className="py-2 font-medium text-[var(--muted)]">{row.label}</td>
                      <td className="py-2 text-end font-bold text-[var(--ink)] tabular-nums">
                        {row.targetVal !== null ? `${fmtNum(row.targetVal, d)}${suf}` : "—"}
                      </td>
                      <td className="py-2 text-end font-semibold text-[var(--muted)] tabular-nums">
                        {row.peerVal !== null ? `${fmtNum(row.peerVal, d)}${suf}` : "—"}
                      </td>
                      <td
                        className={`py-2 text-end font-bold tabular-nums ${
                          diff === null
                            ? "text-[var(--faint)]"
                            : diff > 0
                              ? "text-[var(--lime)]"
                              : diff < 0
                                ? "text-[var(--pink)]"
                                : "text-[var(--muted)]"
                        }`}
                      >
                        {diff === null ? "—" : `${diff > 0 ? "+" : ""}${diff.toFixed(d)}${suf}`}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
