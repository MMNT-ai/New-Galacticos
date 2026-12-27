"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  AlertTriangle,
  ArrowRight,
  Bot,
  ChevronDown,
  ChevronUp,
  Download,
  ExternalLink,
  Image as ImageIcon,
  Loader2,
  Printer,
  RefreshCw,
  Send,
  ShieldAlert,
  Sparkles,
  Star,
  Target,
  TrendingUp,
} from "lucide-react";
import { findSimilarPlayers, getAnalystReport, getFilterOptions, searchPlayers, sendAgentChat } from "@/lib/api";
import { DICT } from "@/lib/i18n";
import type { AgentChatMessage, AnalystMode, DatasetPoolKind, FullPlayerReport, PlayerSummary, StyleTwinItem } from "@/types/scouting";
import { useApp } from "./AppContext";
import { AvatarTile } from "./AvatarTile";
import { DualRadarChart } from "./DualRadarChart";
import { AgentMarkdown } from "./AgentMarkdown";

function fmtMoney(eur: number | null | undefined, naLabel: string): string {
  if (eur === null || eur === undefined || Number.isNaN(eur)) return naLabel;
  if (eur >= 1_000_000) return `€${(eur / 1_000_000).toFixed(1)}M`;
  if (eur >= 1_000) return `€${(eur / 1_000).toFixed(0)}K`;
  return `€${eur.toFixed(0)}`;
}

function fmtVal(v: number | string | null | undefined, naLabel: string, digits = 2): string {
  if (v === null || v === undefined || v === "") return naLabel;
  if (typeof v === "string") return v;
  if (Number.isNaN(v)) return naLabel;
  return v.toFixed(digits);
}

export function NewGalacticosReport({ report }: { report: FullPlayerReport }) {
  const router = useRouter();
  const { lang, analystMode, setAnalystMode, setDatasetPool, shortlist, toggleShortlist, isShortlisted, maxAge, maxBudgetM } = useApp();
  const dict = DICT[lang];
  const p = report.player;
  const models = report.models;
  const extras = report.extras;

  const [switchingDs, setSwitchingDs] = useState(false);

  const [twinTab, setTwinTab] = useState<"same" | "cross">("same");
  const [twinDataset, setTwinDataset] = useState<"all" | "api_football" | "nextgen">("all");
  const [twinLeague, setTwinLeague] = useState<string>("");
  const [twinMaxAge, setTwinMaxAge] = useState<string>("");
  const [twinMaxValM, setTwinMaxValM] = useState<string>("");
  const [allLeagues, setAllLeagues] = useState<string[]>([]);
  const [serverTwins, setServerTwins] = useState<StyleTwinItem[] | null>(null);
  const [twinsLoading, setTwinsLoading] = useState<boolean>(false);

  const [analystText, setAnalystText] = useState<string>("");
  const [analystProvider, setAnalystProvider] = useState<string>("offline_grounded_engine");
  const [analystLoading, setAnalystLoading] = useState<boolean>(false);

  const [question, setQuestion] = useState("");
  const [chatHistory, setChatHistory] = useState<
    { q: string; a: string; provider: string; players?: PlayerSummary[]; tools?: string[] }[]
  >([]);
  const [asking, setAsking] = useState(false);

  const [showNumbersDrawer, setShowNumbersDrawer] = useState(false);

  const saved = isShortlisted(p.player_id);

  useEffect(() => {
    Promise.all([getFilterOptions("api_football"), getFilterOptions("nextgen")])
      .then(([a, n]) => setAllLeagues(Array.from(new Set([...a.leagues, ...n.leagues])).sort()))
      .catch(() => {});
  }, []);

  // Server-side filtered Style Twins query whenever user selects League / Age / Value / Dataset pool
  const hasTwinFilter = Boolean(twinLeague || twinMaxAge || twinMaxValM || twinDataset !== "all");
  useEffect(() => {
    if (!models || !hasTwinFilter || !p.ml_supported || report.data_source === "custom_input" || report.data_source === "cv_video_extraction") {
      setServerTwins(null);
      return;
    }
    let active = true;
    setTwinsLoading(true);
    findSimilarPlayers({
      player_id: p.player_id,
      dataset: twinDataset,
      league: twinLeague || undefined,
      max_age: twinMaxAge ? Number(twinMaxAge) : undefined,
      max_value_eur: twinMaxValM ? Number(twinMaxValM) * 1_000_000 : undefined,
      same_position_only: twinTab === "same",
      limit: 10,
    })
      .then((res) => {
        if (active) setServerTwins(res.items);
      })
      .catch(() => {
        if (active) setServerTwins([]);
      })
      .finally(() => {
        if (active) setTwinsLoading(false);
      });
    return () => {
      active = false;
    };
  }, [models, hasTwinFilter, p.player_id, p.ml_supported, report.data_source, twinDataset, twinLeague, twinMaxAge, twinMaxValM, twinTab]);

  // Fetch written analyst report whenever player, analystMode, or EN/AR language switches
  useEffect(() => {
    let active = true;
    setAnalystLoading(true);
    getAnalystReport({
      report_snapshot: report,
      mode: analystMode,
      lang,
    })
      .then((res) => {
        if (!active) return;
        setAnalystText(res.text);
        setAnalystProvider(res.provider_used);
      })
      .catch(() => {
        if (!active) return;
        setAnalystText(dict.notAvailable);
      })
      .finally(() => {
        if (active) setAnalystLoading(false);
      });
    return () => {
      active = false;
    };
  }, [report, analystMode, lang, dict.notAvailable]);

  const rawTwins: StyleTwinItem[] = useMemo(() => {
    if (!models) return [];
    if (serverTwins !== null) return serverTwins;
    return twinTab === "same" ? models.style_matching.tactical_twins : models.style_matching.cross_position_twins;
  }, [models, twinTab, serverTwins]);

  const topTwin = models?.style_matching.tactical_twins[0] ?? null;

  async function handleSwitchDatasetView() {
    if (switchingDs) return;
    const targetPool: DatasetPoolKind = report.data_source === "api_football" ? "nextgen" : "api_football";
    setSwitchingDs(true);
    setDatasetPool(targetPool);
    try {
      const res = await searchPlayers({ q: p.name, dataset: targetPool, sort_by: "relevance", page_size: 1 });
      if (res.items.length > 0) {
        router.push(`/players/${res.items[0].player_id}`);
      } else {
        router.push(`/players?dataset=${targetPool}&q=${encodeURIComponent(p.name)}`);
      }
    } catch {
      router.push(`/players?dataset=${targetPool}&q=${encodeURIComponent(p.name)}`);
    } finally {
      setSwitchingDs(false);
    }
  }

  async function handleAsk(e: React.FormEvent) {
    e.preventDefault();
    const cleaned = question.trim();
    if (!cleaned || asking) return;
    setAsking(true);
    try {
      const historyMsgs: AgentChatMessage[] = [];
      chatHistory.slice(-5).forEach((item) => {
        historyMsgs.push({ role: "user", content: item.q });
        historyMsgs.push({ role: "assistant", content: item.a });
      });
      historyMsgs.push({ role: "user", content: cleaned });

      const res = await sendAgentChat({
        messages: historyMsgs,
        lang,
        active_player_id: report.data_source === "local_csv" || report.data_source === "api_football" ? p.player_id : null,
        active_dataset: report.data_source === "local_csv" ? "nextgen" : "api_football",
      });
      setChatHistory((prev) => [
        ...prev,
        {
          q: cleaned,
          a: res.reply,
          provider: res.provider_used,
          players: res.recommended_players,
          tools: res.tools_called.map((t) => t.tool),
        },
      ]);
      setQuestion("");
    } finally {
      setAsking(false);
    }
  }

  function handleDownloadJson() {
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `new_galacticos_${p.name.toLowerCase().replace(/[^a-z0-9]+/g, "_")}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function handleSharePng() {
    const W = 1080;
    const H = 1350;
    const canvas = document.createElement("canvas");
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const grad = ctx.createLinearGradient(0, 0, W, H);
    grad.addColorStop(0, "#070a12");
    grad.addColorStop(1, "#111a2c");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, W, H);

    ctx.strokeStyle = "rgba(200, 255, 77, 0.35)";
    ctx.lineWidth = 4;
    ctx.strokeRect(36, 36, W - 72, H - 72);

    ctx.fillStyle = "#c8ff4d";
    ctx.font = "bold 24px sans-serif";
    ctx.fillText("NEW GALÁCTICOS · AI SCOUTING BRIEF", 74, 98);

    ctx.fillStyle = "#eef2fa";
    ctx.font = "bold 56px sans-serif";
    ctx.fillText(p.name, 74, 178);

    ctx.fillStyle = "#8d97ad";
    ctx.font = "28px sans-serif";
    ctx.fillText(`${p.team} · ${p.league} · ${p.age ?? "?"}y · ${p.position}`, 74, 226);

    if (models) {
      ctx.fillStyle = "#0d1424";
      ctx.fillRect(74, 280, W - 148, 220);
      ctx.strokeStyle = "rgba(255,255,255,0.12)";
      ctx.strokeRect(74, 280, W - 148, 220);

      ctx.fillStyle = "#c8ff4d";
      ctx.font = "bold 26px sans-serif";
      ctx.fillText(`Primary Role: ${models.tactical_role.primary_role} (${models.tactical_role.primary_prob_pct.toFixed(1)}%)`, 104, 340);

      ctx.fillStyle = "#8b7bff";
      ctx.fillText(`Secondary Fit: ${models.tactical_role.secondary_role} (${models.tactical_role.secondary_prob_pct.toFixed(1)}%)`, 104, 392);

      ctx.fillStyle = "#3fd8ff";
      ctx.fillText(`Model 3 xRating: ${models.u23_breakout.x_rating.toFixed(2)}  |  Decision: ${models.decision.recommendation} (${models.decision.decision_score.toFixed(1)}/100)`, 104, 444);

      if (topTwin) {
        ctx.fillStyle = "#eef2fa";
        ctx.font = "bold 30px sans-serif";
        ctx.fillText("#1 WORLD STYLE TWIN", 74, 576);
        ctx.fillStyle = "#c8ff4d";
        ctx.font = "bold 42px sans-serif";
        ctx.fillText(`${topTwin.player_name} — ${topTwin.cosine_similarity_score.toFixed(1)}%`, 74, 634);
        ctx.fillStyle = "#8d97ad";
        ctx.font = "26px sans-serif";
        ctx.fillText(`${topTwin.teams_played} (${topTwin.league_name_clean})`, 74, 678);
      }
    }

    ctx.fillStyle = "#eef2fa";
    ctx.font = "24px sans-serif";
    const activeClipMins = typeof report.current_season_stats?.active_minutes === "number" ? report.current_season_stats.active_minutes : null;
    const minutesDisplay =
      p.minutes !== null
        ? p.minutes.toLocaleString("en-US")
        : activeClipMins !== null
          ? `${activeClipMins.toFixed(2)}m`
          : dict.notAvailable;
    const lines = [
      `Rating: ${p.rating?.toFixed(2) ?? "N/A"}   |   Minutes: ${minutesDisplay}   |   Value: ${fmtMoney(p.market_value_eur, "N/A")}`,
      `Goals/90: ${p.goals_p90?.toFixed(2) ?? "N/A"}   |   Assists/90: ${p.assists_p90?.toFixed(2) ?? "N/A"}   |   xG/90: ${p.xg_p90?.toFixed(2) ?? "N/A"}`,
    ];
    lines.forEach((ln, idx) => ctx.fillText(ln, 74, 780 + idx * 46));

    ctx.fillStyle = "#5d6779";
    ctx.font = "22px sans-serif";
    ctx.fillText(`Generated by New Galácticos · Source: ${report.source_label}`, 74, H - 72);

    const url = canvas.toDataURL("image/png");
    const a = document.createElement("a");
    a.href = url;
    a.download = `new_galacticos_${p.name.toLowerCase().replace(/[^a-z0-9]+/g, "_")}.png`;
    a.click();
  }

  const activeClipMinsTile =
    typeof report.current_season_stats?.active_minutes === "number" ? report.current_season_stats.active_minutes : null;
  const kpiTiles = [
    { label: dict.heroKpis.rating, val: fmtVal(p.rating, dict.notAvailable, 2) },
    {
      label: dict.heroKpis.minutes,
      val:
        p.minutes !== null
          ? p.minutes.toLocaleString("en-US")
          : activeClipMinsTile !== null
            ? `${activeClipMinsTile.toFixed(2)}m (clip)`
            : dict.notAvailable,
    },
    { label: dict.heroKpis.matches, val: p.appearances !== null ? String(p.appearances) : dict.notAvailable },
    { label: dict.heroKpis.value, val: fmtMoney(p.market_value_eur, dict.notAvailable) },
    { label: dict.heroKpis.height, val: p.height_cm ? `${p.height_cm.toFixed(0)} cm` : dict.notAvailable },
    { label: dict.heroKpis.foot, val: p.foot || dict.notAvailable },
    { label: dict.heroKpis.goals90, val: fmtVal(p.goals_p90, dict.notAvailable, 2) },
    { label: dict.heroKpis.assists90, val: fmtVal(p.assists_p90, dict.notAvailable, 2) },
  ];

  const tabModes: AnalystMode[] = ["blueprint", "twin", "bargain", "redflag"];

  return (
    <div className="space-y-6 pb-20">
      {/* 1. HERO SECTION */}
      <section className="ng-rise ng-panel p-6 sm:p-8">
        <div className="flex flex-col justify-between gap-6 lg:flex-row lg:items-center">
          <div className="flex items-start gap-5">
            <AvatarTile name={p.name} photoUrl={p.photo_url} size="xl" />
            <div>
              <div className="flex flex-wrap items-center gap-2 text-[11px] font-bold uppercase tracking-[0.14em]">
                <span className="rounded-full border border-[rgba(200,255,77,0.3)] bg-[rgba(200,255,77,0.08)] px-3 py-1 text-[var(--lime)]">
                  {report.data_source.replace(/_/g, " ")}
                </span>
                {models && (
                  <span className="rounded-full border border-[rgba(139,123,255,0.35)] bg-[rgba(139,123,255,0.1)] px-3 py-1 text-[var(--violet)]">
                    {models.tactical_role.primary_role.replace(/_/g, " ")}
                  </span>
                )}
                {(report.data_source === "local_csv" || report.data_source === "api_football") && (
                  <button
                    type="button"
                    onClick={handleSwitchDatasetView}
                    disabled={switchingDs}
                    className="no-print inline-flex items-center gap-1.5 rounded-full border border-[var(--line-2)] bg-[var(--panel-2)] px-3 py-1 text-[10.5px] font-bold normal-case tracking-normal text-[var(--cyan)] transition hover:border-[var(--cyan)]"
                  >
                    <RefreshCw className={`h-3 w-3 ${switchingDs ? "animate-spin" : ""}`} />
                    {report.data_source === "api_football" ? "Compare in NextGen (€M)" : "Switch to API Football (41/41 Full)"}
                  </button>
                )}
              </div>

              <h1 className="font-display mt-2.5 text-3xl font-bold tracking-tight text-[var(--ink)] sm:text-[42px] sm:leading-[1.08]">
                {p.name}
              </h1>

              <p className="mt-1.5 text-sm text-[var(--muted)]">
                <bdi dir="ltr">{p.age ?? "?"}</bdi>y · {p.team} · {p.league} · {p.position}
              </p>

              {extras && extras.style_phrases.length > 0 && (
                <div className="mt-3 flex flex-wrap gap-1.5">
                  {extras.style_phrases.map((ph) => (
                    <span
                      key={ph}
                      className="rounded-full border border-[var(--line)] bg-[var(--panel-2)] px-2.5 py-0.5 text-[11px] text-[var(--muted)]"
                    >
                      {ph}
                    </span>
                  ))}
                </div>
              )}

              {report.source_citations.length > 0 && (
                <div className="mt-2.5 flex flex-wrap gap-2">
                  {report.source_citations.map((c, idx) => (
                    <a
                      key={idx}
                      href={c.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1 rounded-full border border-[var(--line)] px-2.5 py-0.5 text-[11px] text-[var(--cyan)] hover:underline"
                    >
                      {c.publisher || c.title} <ExternalLink className="h-3 w-3" />
                    </a>
                  ))}
                </div>
              )}
            </div>
          </div>

          <div className="no-print flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={() => toggleShortlist(p)}
              className={`inline-flex items-center gap-1.5 rounded-full border px-4 py-2.5 text-xs font-bold transition ${
                saved
                  ? "border-[var(--lime)] bg-[rgba(200,255,77,0.12)] text-[var(--lime)]"
                  : "border-[var(--line-2)] bg-[var(--panel-2)] text-[var(--ink)]"
              }`}
            >
              <Star className="h-3.5 w-3.5" />
              {saved ? dict.savedShortlist : dict.addShortlist}
            </button>

            <button
              type="button"
              onClick={handleSharePng}
              className="inline-flex items-center gap-1.5 rounded-full border border-[var(--line-2)] bg-[var(--panel-2)] px-4 py-2.5 text-xs font-semibold text-[var(--ink)] hover:border-[var(--lime)]"
            >
              <ImageIcon className="h-3.5 w-3.5" /> {dict.sharePng}
            </button>

            <button
              type="button"
              onClick={handleDownloadJson}
              className="inline-flex items-center gap-1.5 rounded-full border border-[var(--line-2)] bg-[var(--panel-2)] px-4 py-2.5 text-xs font-semibold text-[var(--ink)] hover:border-[var(--lime)]"
            >
              <Download className="h-3.5 w-3.5" /> {dict.exportJson}
            </button>

            <button
              type="button"
              onClick={() => window.print()}
              className="ng-cta inline-flex items-center gap-1.5 rounded-full px-5 py-2.5 text-xs"
            >
              <Printer className="h-3.5 w-3.5" /> {dict.fullReportPdf}
            </button>
          </div>
        </div>
      </section>

      {/* 2. KPI STRIP */}
      <section className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-8">
        {kpiTiles.map((k) => (
          <div key={k.label} className="ng-panel-sm p-3.5">
            <div className="text-[10px] font-bold uppercase tracking-[0.12em] text-[var(--faint)]">{k.label}</div>
            <div className="font-display mt-1 text-base font-bold text-[var(--ink)] tabular-nums">
              <bdi dir="ltr">{k.val}</bdi>
            </div>
          </div>
        ))}
      </section>

      {/* Unsupported Role Banner for Goalkeepers */}
      {(!report.ml_supported || !models) && (
        <section className="ng-panel border-[var(--pink)] p-5">
          <div className="flex items-start gap-3 text-xs">
            <ShieldAlert className="h-5 w-5 shrink-0 text-[var(--pink)]" />
            <div>
              <h3 className="font-display font-bold text-[var(--ink)]">Outfield ML Suite Not Applied for Goalkeeper</h3>
              <p className="mt-1 text-[var(--muted)]">{report.ml_unsupported_reason}</p>
            </div>
          </div>
        </section>
      )}

      {/* MAIN GRID: LEFT (Sections 3-12) + RIGHT SIDEBAR (Section 13: Closest 5 + Breakout + Value + Risks) */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="space-y-6 lg:col-span-8">
          {/* 3 & 4. DUAL RADAR + HEAD-TO-HEAD WITH #1 TWIN */}
          {extras && (
            <section className="grid gap-6 md:grid-cols-2">
              <div className="ng-panel p-5">
                <h2 className="text-[11px] font-bold uppercase tracking-[0.14em] text-[var(--faint)]">
                  {dict.radarTitle}
                </h2>
                <div className="mt-3">
                  <DualRadarChart axes={extras.radar_axes} playerName={p.name} twinName={topTwin?.player_name} />
                </div>
              </div>

              <div className="ng-panel p-5">
                <h2 className="text-[11px] font-bold uppercase tracking-[0.14em] text-[var(--faint)]">
                  {dict.twinComparisonTitle}
                </h2>
                <p className="mt-1 text-xs text-[var(--muted)]">
                  <span className="font-bold text-[var(--lime)]">{p.name}</span> vs{" "}
                  {topTwin ? (
                    <Link
                      href={`/players/${topTwin.player_id}`}
                      className="font-bold text-[var(--violet)] underline decoration-dotted underline-offset-4 hover:text-[var(--ink)]"
                    >
                      {topTwin.player_name}
                    </Link>
                  ) : (
                    <span className="font-bold text-[var(--violet)]">{dict.notAvailable}</span>
                  )}
                </p>

                <div className="mt-4 space-y-3">
                  {extras.median_rows.slice(0, 6).map((row) => {
                    const maxV = Math.max(row.him || 0.01, row.twin || 0.01, row.median || 0.01, 0.01);
                    const himW = row.him !== null ? Math.min(100, (row.him / (maxV * 1.15)) * 100) : 0;
                    const twW = row.twin !== null ? Math.min(100, (row.twin / (maxV * 1.15)) * 100) : 0;
                    return (
                      <div key={row.key} className="space-y-1">
                        <div className="flex justify-between text-[11px]">
                          <span className="font-medium text-[var(--muted)]">{row.label}</span>
                          <span className="tabular-nums text-[var(--ink)]">
                            <span className="font-bold text-[var(--lime)]">{fmtVal(row.him, "N/A")}</span>
                            {" · "}
                            <span className="font-bold text-[var(--violet)]">{fmtVal(row.twin, "N/A")}</span>
                          </span>
                        </div>
                        <div className="grid grid-cols-2 gap-1.5">
                          <div className="h-1.5 overflow-hidden rounded-full bg-[var(--panel-2)]">
                            <div className="ng-bar-fill h-full rounded-full bg-[var(--lime)]" style={{ width: `${himW}%` }} />
                          </div>
                          <div className="h-1.5 overflow-hidden rounded-full bg-[var(--panel-2)]">
                            <div className="ng-bar-fill h-full rounded-full bg-[var(--violet)]" style={{ width: `${twW}%` }} />
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </section>
          )}

          {/* 5. THE FULL PICTURE: MEDIAN TABLE + 5 CLOSEST PHOTO STRIP */}
          {extras && (
            <section className="ng-panel p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-[11px] font-bold uppercase tracking-[0.14em] text-[var(--faint)]">
                  {dict.fullPictureTitle}
                </h2>
                <span className="text-[11px] text-[var(--muted)]">{extras.median_cohort_label}</span>
              </div>

              {models && models.style_matching.tactical_twins.length > 0 && (
                <div className="mt-4 flex gap-3 overflow-x-auto pb-2">
                  {models.style_matching.tactical_twins.map((tw) => (
                    <Link
                      key={tw.player_id}
                      href={`/players/${tw.player_id}`}
                      className="ng-card-hover flex min-w-[120px] flex-col items-center rounded-2xl border border-[var(--line)] bg-[var(--panel-2)] p-3 text-center transition"
                      title={`Open ${tw.player_name} profile`}
                    >
                      <AvatarTile name={tw.player_name} photoUrl={tw.photo_url} size="md" />
                      <span className="mt-2 line-clamp-1 text-xs font-bold text-[var(--ink)]">{tw.player_name}</span>
                      <span className="mt-0.5 text-[11px] font-extrabold text-[var(--lime)] tabular-nums">
                        <bdi dir="ltr">{tw.cosine_similarity_score.toFixed(1)}%</bdi>
                      </span>
                    </Link>
                  ))}
                </div>
              )}

              <div className="mt-4 overflow-x-auto">
                <table className="w-full border-collapse text-xs tabular-nums">
                  <thead>
                    <tr className="border-b border-[var(--line)] text-[10px] uppercase tracking-[0.12em] text-[var(--faint)]">
                      <th className="py-2 text-start">Metric</th>
                      <th className="py-2 text-end text-[var(--lime)]">{p.name}</th>
                      <th className="py-2 text-end text-[var(--violet)]">
                        {topTwin ? (
                          <Link href={`/players/${topTwin.player_id}`} className="underline decoration-dotted underline-offset-4 hover:text-[var(--ink)]">
                            {topTwin.player_name}
                          </Link>
                        ) : (
                          "Twin"
                        )}
                      </th>
                      <th className="py-2 text-end">Pos Median</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--line)]">
                    {extras.median_rows.map((r) => (
                      <tr key={r.key}>
                        <td className="py-2 text-[var(--muted)]">{r.label}</td>
                        <td className="py-2 text-end font-bold text-[var(--lime)]">{fmtVal(r.him, "N/A")}</td>
                        <td className="py-2 text-end font-semibold text-[var(--violet)]">{fmtVal(r.twin, "N/A")}</td>
                        <td className="py-2 text-end text-[var(--faint)]">{fmtVal(r.median, "N/A")}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* 6. WRITTEN ANALYST REPORT (4 ANALYST TABS WITH SHIMMER) */}
          <section className="ng-panel border-[rgba(63,216,255,0.22)] p-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2 text-[11px] font-bold uppercase tracking-[0.14em] text-[var(--cyan)]">
                <Sparkles className="h-4 w-4" />
                {dict.writtenAnalysisTitle}
              </div>
              <div className="flex flex-wrap gap-1.5">
                {tabModes.map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => setAnalystMode(m)}
                    className={`rounded-full px-3 py-1 text-[11px] font-bold transition ${
                      analystMode === m
                        ? "bg-[var(--lime)] text-[#080b12]"
                        : "border border-[var(--line)] text-[var(--muted)] hover:text-[var(--ink)]"
                    }`}
                  >
                    {dict.modes[m].title}
                  </button>
                ))}
              </div>
            </div>

            {analystLoading ? (
              <div className="mt-4 space-y-2">
                <div className="ng-shimmer h-3.5 w-full rounded" />
                <div className="ng-shimmer h-3.5 w-5/6 rounded" />
                <div className="ng-shimmer h-3.5 w-3/4 rounded" />
              </div>
            ) : (
              <p className="mt-4 text-sm leading-relaxed text-[var(--ink)]">{analystText}</p>
            )}
            <div className="mt-3 text-[10px] uppercase tracking-wider text-[var(--faint)]">
              Engine: {analystProvider}
            </div>
          </section>

          {/* 7. MODEL 1 ROLE & SECONDARY SUITABILITY + "THE MOVE TO TRY" */}
          {models && (
            <section className="grid gap-6 md:grid-cols-2">
              <div className="ng-panel p-5">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="text-[10px] font-bold uppercase tracking-[0.14em] text-[var(--faint)]">
                      {dict.roleModelTitle}
                    </div>
                    <h3 className="font-display mt-1 flex items-center gap-2 text-xl font-bold text-[var(--ink)]">
                      <Target className="h-4 w-4 text-[var(--lime)]" />
                      {models.tactical_role.primary_role.replace(/_/g, " ")}
                    </h3>
                  </div>
                  <span className="rounded-full bg-[rgba(200,255,77,0.14)] px-3 py-1 text-xs font-extrabold text-[var(--lime)] tabular-nums">
                    <bdi dir="ltr">{models.tactical_role.primary_prob_pct.toFixed(1)}%</bdi>
                  </span>
                </div>

                {/* Secondary Role Suitability (Clean suitability bars only) */}
                <div className="mt-4 space-y-2.5 border-t border-[var(--line)] pt-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-[10px] font-bold uppercase tracking-[0.14em] text-[var(--faint)]">
                      {dict.secondaryFitHeading}
                    </span>
                    <span className="text-[10px] text-[var(--faint)]">
                      {lang === "ar" ? "رأس تكيّف مستقل (لا يُجمع مع الأساسي)" : "Independent head (does not sum with primary)"}
                    </span>
                  </div>
                  {(models.tactical_role.secondary_role_probabilities && models.tactical_role.secondary_role_probabilities.length > 0
                    ? models.tactical_role.secondary_role_probabilities
                    : [
                        { role: models.tactical_role.secondary_role, probability_pct: models.tactical_role.secondary_prob_pct, position_group: models.tactical_role.position_group },
                        { role: models.tactical_role.third_role, probability_pct: models.tactical_role.third_prob_pct, position_group: models.tactical_role.position_group },
                      ]
                  ).map((rp, idx) => (
                    <div key={rp.role}>
                      <div className="flex justify-between text-xs">
                        <span className="text-[var(--ink)]">{rp.role.replace(/_/g, " ")}</span>
                        <span className="font-bold text-[var(--lime)] tabular-nums">
                          <bdi dir="ltr">{rp.probability_pct.toFixed(1)}%</bdi>
                        </span>
                      </div>
                      <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-[var(--panel-2)]">
                        <div
                          className="ng-bar-fill h-full rounded-full"
                          style={{
                            width: `${Math.min(100, Math.max(2, rp.probability_pct))}%`,
                            background: idx === 0 ? "var(--lime)" : "var(--cyan)",
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>

                <div className="mt-4 grid grid-cols-2 gap-1.5 border-t border-[var(--line)] pt-3 text-[11px]">
                  {Object.entries(models.tactical_role.member_predictions).map(([k, v]) => (
                    <div key={k} className="rounded-lg bg-[var(--panel-2)] px-2.5 py-1.5">
                      <span className="block text-[9.5px] text-[var(--faint)]">{k}</span>
                      <span className="font-semibold text-[var(--ink)]">{v.replace(/_/g, " ")}</span>
                    </div>
                  ))}
                </div>
              </div>

              {extras?.development_move && (
                <div className="ng-panel flex flex-col justify-between border-[rgba(139,123,255,0.28)] p-5">
                  <div>
                    <div className="text-[10px] font-bold uppercase tracking-[0.14em] text-[var(--violet)]">
                      {dict.moveToTryTitle}
                    </div>
                    <div className="mt-2 flex items-baseline justify-between gap-2">
                      <h3 className="font-display text-xl font-bold text-[var(--ink)]">
                        {extras.development_move.target_role.replace(/_/g, " ")}
                      </h3>
                      <span className="font-display text-lg font-extrabold text-[var(--violet)] tabular-nums">
                        <bdi dir="ltr">{extras.development_move.fit_pct.toFixed(1)}%</bdi>
                      </span>
                    </div>

                    <div className="mt-4 space-y-3 text-xs">
                      <div className="rounded-xl border border-[rgba(255,107,147,0.28)] bg-[rgba(255,107,147,0.06)] p-3">
                        <span className="block text-[10px] font-bold uppercase text-[var(--pink)]">Gaps Holding Back Role</span>
                        <span className="mt-1 block text-[var(--ink)]">{extras.development_move.lacks.join(" · ")}</span>
                      </div>
                      <div className="rounded-xl border border-[rgba(200,255,77,0.26)] bg-[rgba(200,255,77,0.05)] p-3">
                        <span className="block text-[10px] font-bold uppercase text-[var(--lime)]">Transferable Weapons</span>
                        <span className="mt-1 block text-[var(--ink)]">{extras.development_move.already_has.join(" · ")}</span>
                      </div>
                    </div>
                  </div>

                  {/* 10. What to work on */}
                  <p className="mt-4 border-t border-[var(--line)] pt-3 text-xs text-[var(--muted)]">
                    <strong className="text-[var(--ink)]">{dict.workOnTitle}:</strong> {extras.development_move.work_on_line}
                  </p>
                </div>
              )}
            </section>
          )}

          {/* 8 & 9. STRENGTHS (LIME) & WEAKNESSES (PINK) */}
          {extras && (
            <section className="grid gap-6 md:grid-cols-2">
              <div className="ng-panel p-5">
                <h2 className="text-[11px] font-bold uppercase tracking-[0.14em] text-[var(--lime)]">
                  {dict.strengthsTitle}
                </h2>
                <div className="mt-4 space-y-3">
                  {extras.strengths.length === 0 ? (
                    <p className="text-xs text-[var(--muted)]">Balanced baseline profile (limited on-ball events in sample).</p>
                  ) : (
                    extras.strengths.map((s) => (
                      <div key={s.key}>
                        <div className="flex justify-between text-xs">
                          <span className="font-medium text-[var(--ink)]">{s.label}</span>
                          <span className="tabular-nums text-[var(--muted)]">
                            <strong className="text-[var(--ink)]">{s.value}</strong> ·{" "}
                            <span className="font-bold text-[var(--lime)]">P{Math.round(s.percentile || 0)}</span>
                          </span>
                        </div>
                        <div className="mt-1 h-2 overflow-hidden rounded-full bg-[var(--panel-2)]">
                          <div className="ng-bar-fill h-full rounded-full bg-[var(--lime)]" style={{ width: `${Math.max(4, s.percentile || 0)}%` }} />
                        </div>
                      </div>
                    ))
                  )}
                </div>
              </div>

              <div className="ng-panel p-5">
                <h2 className="text-[11px] font-bold uppercase tracking-[0.14em] text-[var(--pink)]">
                  {dict.weaknessesTitle}
                </h2>
                <div className="mt-4 space-y-3">
                  {extras.weaknesses.length === 0 ? (
                    <p className="text-xs text-[var(--muted)]">Balanced metrics with no trailing percentiles.</p>
                  ) : (
                    extras.weaknesses.map((w) => (
                      <div key={w.key}>
                        <div className="flex justify-between text-xs">
                          <span className="font-medium text-[var(--ink)]">{w.label}</span>
                          <span className="tabular-nums text-[var(--muted)]">
                            <strong className="text-[var(--ink)]">{w.value}</strong> ·{" "}
                            <span className="font-bold text-[var(--pink)]">P{Math.round(w.percentile || 0)}</span>
                          </span>
                        </div>
                        <div className="mt-1 h-2 overflow-hidden rounded-full bg-[var(--panel-2)]">
                          <div className="ng-bar-fill h-full rounded-full bg-[var(--pink)]" style={{ width: `${Math.max(4, w.percentile || 0)}%` }} />
                        </div>
                      </div>
                    ))
                  )}
                </div>
              </div>
            </section>
          )}

          {/* 11. WHAT THE NUMBERS SAY & 41-FEATURE CONTRACT PROVENANCE */}
          <section className="ng-panel p-5">
            <button
              type="button"
              onClick={() => setShowNumbersDrawer((v) => !v)}
              className="flex w-full items-center justify-between text-start"
            >
              <div>
                <h2 className="font-display text-base font-bold text-[var(--ink)]">{dict.numbersTitle}</h2>
                <span className="text-xs text-[var(--muted)]">
                  Includes full 41-Feature Contract Provenance &amp; MNAR Imputation audit
                </span>
              </div>
              {showNumbersDrawer ? <ChevronUp className="h-4 w-4 text-[var(--lime)]" /> : <ChevronDown className="h-4 w-4 text-[var(--muted)]" />}
            </button>

            {showNumbersDrawer && (
              <div className="mt-4 space-y-4">
                <div className="max-h-72 overflow-auto rounded-xl border border-[var(--line)]">
                  <table className="w-full border-collapse text-xs tabular-nums">
                    <thead className="sticky top-0 bg-[var(--panel-2)] text-[10px] uppercase tracking-wider text-[var(--faint)]">
                      <tr>
                        <th className="px-3 py-2 text-start">ML Input Column (41)</th>
                        <th className="px-3 py-2 text-end">Value</th>
                        <th className="px-3 py-2 text-start">Provenance</th>
                        <th className="px-3 py-2 text-start">Note</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--line)]">
                      {report.feature_provenance.map((fp) => (
                        <tr key={fp.name}>
                          <td className="px-3 py-2 font-mono text-[11px] text-[var(--ink)]">{fp.name}</td>
                          <td className="px-3 py-2 text-end font-mono text-[var(--lime)]">
                            {fp.value === null ? "null" : typeof fp.value === "number" ? fp.value.toFixed(3) : String(fp.value)}
                          </td>
                          <td className="px-3 py-2 text-[10px] font-bold uppercase text-[var(--cyan)]">{fp.provenance}</td>
                          <td className="px-3 py-2 text-[11px] text-[var(--muted)]">{fp.note}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </section>

          {/* 12. INTERACTIVE SCOUTING AGENT MINI-CHAT FOR THIS PLAYER */}
          <section className="no-print ng-panel border-[rgba(63,216,255,0.22)] p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-[0.14em] text-[var(--cyan)]">
                <Bot className="h-4 w-4" />
                {dict.askTitle} · RAG &amp; Tools
              </h2>
              <Link
                href="/agent"
                className="inline-flex items-center gap-1 rounded-full border border-[var(--line-2)] px-2.5 py-1 text-[10.5px] font-bold text-[var(--cyan)] hover:border-[var(--cyan)]"
              >
                {lang === "ar" ? "افتح الوكيل الكامل" : "Open Full AI Agent"} <ArrowRight className="h-3 w-3" />
              </Link>
            </div>
            {chatHistory.length > 0 && (
              <div className="mt-3 space-y-2.5">
                {chatHistory.map((item, i) => (
                  <div key={i} className="space-y-2 rounded-xl border border-[var(--line)] bg-[var(--panel-2)] p-3 text-xs">
                    <div className="font-bold text-[var(--lime)]">Q: {item.q}</div>
                    {item.tools && item.tools.length > 0 && (
                      <div className="flex flex-wrap gap-1">
                        {item.tools.map((t, ti) => (
                          <span key={ti} className="rounded-full bg-[rgba(63,216,255,0.12)] px-2 py-0.5 text-[9.5px] font-bold text-[var(--cyan)]">
                            {t}
                          </span>
                        ))}
                      </div>
                    )}
                    <div className="text-[var(--ink)]">
                      <AgentMarkdown content={item.a} />
                    </div>
                    {item.players && item.players.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 pt-1">
                        {item.players.slice(0, 4).map((rp) => (
                          <Link
                            key={rp.player_id}
                            href={`/players/${rp.player_id}`}
                            className="rounded-full border border-[var(--line)] bg-[var(--panel)] px-2.5 py-0.5 text-[10.5px] font-semibold text-[var(--ink)] hover:border-[var(--lime)]"
                          >
                            {rp.name} ({rp.team})
                          </Link>
                        ))}
                      </div>
                    )}
                    <div className="text-[9.5px] uppercase text-[var(--faint)]">{item.provider}</div>
                  </div>
                ))}
              </div>
            )}
            <form onSubmit={handleAsk} className="mt-3 flex gap-2">
              <input
                type="text"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder={
                  lang === "ar"
                    ? `اسأل عن ${p.name}، أو اطلب شبيه له في الدوري المصري، أو قارنه بلاعب آخر...`
                    : `Ask about ${p.name}, find similar players in any league, or compare vs another player...`
                }
                className="flex-1 rounded-full border border-[var(--line-2)] bg-[var(--panel-2)] px-4 py-2 text-xs text-[var(--ink)] placeholder-[var(--faint)] focus:border-[var(--cyan)] focus:outline-none"
              />
              <button
                type="submit"
                disabled={asking}
                className="ng-cta inline-flex items-center gap-1.5 rounded-full px-4 py-2 text-xs"
              >
                {asking ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Send className="h-3.5 w-3.5" />} {dict.askSend}
              </button>
            </form>
          </section>
        </div>

        {/* 13. SIDE COLUMN: CLOSEST FIVE + MODEL 3 BREAKOUT + MARKET VALUE + RISK FLAGS */}
        <aside className="space-y-6 lg:col-span-4">
          {models && (
            <div className="ng-panel p-5">
              <div className="flex items-center justify-between gap-2">
                <h2 className="text-[11px] font-bold uppercase tracking-[0.14em] text-[var(--violet)]">
                  Model 2 · Style Twins
                </h2>
                <div className="flex gap-1 rounded-full border border-[var(--line)] bg-[var(--panel-2)] p-0.5 text-[10px]">
                  <button
                    type="button"
                    onClick={() => setTwinTab("same")}
                    className={`rounded-full px-2.5 py-0.5 font-bold ${twinTab === "same" ? "bg-[var(--violet)] text-white" : "text-[var(--muted)]"}`}
                  >
                    Same Pos
                  </button>
                  <button
                    type="button"
                    onClick={() => setTwinTab("cross")}
                    className={`rounded-full px-2.5 py-0.5 font-bold ${twinTab === "cross" ? "bg-[var(--violet)] text-white" : "text-[var(--muted)]"}`}
                  >
                    Cross Pos
                  </button>
                </div>
              </div>

              {/* Live Server-Side Twin Filters (League / Dataset / Age / Value) */}
              <div className="mt-3 space-y-2 rounded-xl border border-[var(--line)] bg-[var(--panel-2)] p-2.5 text-[11px]">
                <select
                  value={twinLeague}
                  onChange={(e) => setTwinLeague(e.target.value)}
                  className="w-full rounded-lg border border-[var(--line)] bg-[var(--panel)] px-2.5 py-1.5 text-[11px] text-[var(--ink)]"
                >
                  <option value="">{lang === "ar" ? "كل الدوريات (عالمي)" : "All Leagues (Global)"}</option>
                  {allLeagues.map((lg) => (
                    <option key={lg} value={lg}>
                      {lg}
                    </option>
                  ))}
                </select>
                <div className="grid grid-cols-3 gap-1.5">
                  <select
                    value={twinDataset}
                    onChange={(e) => setTwinDataset(e.target.value as "all" | "api_football" | "nextgen")}
                    className="rounded-lg border border-[var(--line)] bg-[var(--panel)] px-2 py-1 text-[10.5px] text-[var(--ink)]"
                  >
                    <option value="all">Both Pools</option>
                    <option value="api_football">API FB</option>
                    <option value="nextgen">NextGen</option>
                  </select>
                  <input
                    type="number"
                    min={16}
                    max={45}
                    value={twinMaxAge}
                    onChange={(e) => setTwinMaxAge(e.target.value)}
                    placeholder={lang === "ar" ? "أقصى سن" : "Max Age"}
                    className="rounded-lg border border-[var(--line)] bg-[var(--panel)] px-2 py-1 text-[10.5px] text-[var(--ink)] tabular-nums"
                  />
                  <input
                    type="number"
                    min={0.5}
                    step={0.5}
                    value={twinMaxValM}
                    onChange={(e) => setTwinMaxValM(e.target.value)}
                    placeholder="≤ €M"
                    className="rounded-lg border border-[var(--line)] bg-[var(--panel)] px-2 py-1 text-[10.5px] text-[var(--ink)] tabular-nums"
                  />
                </div>
                {hasTwinFilter && (
                  <button
                    type="button"
                    onClick={() => {
                      setTwinLeague("");
                      setTwinMaxAge("");
                      setTwinMaxValM("");
                      setTwinDataset("all");
                    }}
                    className="text-[10px] font-bold text-[var(--cyan)] hover:underline"
                  >
                    {lang === "ar" ? "مسح فلاتر الشبيه" : "Clear twin filters"}
                  </button>
                )}
              </div>

              <div className="mt-3 space-y-3">
                {twinsLoading ? (
                  <div className="flex items-center justify-center gap-2 py-6 text-xs text-[var(--muted)]">
                    <Loader2 className="h-4 w-4 animate-spin text-[var(--violet)]" />
                    <span>{lang === "ar" ? "جاري البحث في Model 2..." : "Searching Model 2 embeddings..."}</span>
                  </div>
                ) : rawTwins.length === 0 ? (
                  <p className="py-4 text-center text-xs text-[var(--muted)]">
                    {lang === "ar"
                      ? "لا يوجد شبيه مطابق لكل الفلاتر الحالية. جرب تخفيف السن أو الدوري."
                      : "No twins matched those filters. Try relaxing League, Age, or Value."}
                  </p>
                ) : (
                  rawTwins.map((tw, idx) => (
                    <Link
                      key={`${tw.player_id}-${idx}`}
                      href={`/players/${tw.player_id}`}
                      className="ng-panel-sm ng-card-hover group block p-3.5 transition"
                    >
                      <div className="flex items-center justify-between gap-2.5">
                        <div className="flex min-w-0 items-center gap-2.5">
                          <span className="font-display text-xs font-bold text-[var(--faint)]">#{idx + 1}</span>
                          <AvatarTile name={tw.player_name} photoUrl={tw.photo_url} size="sm" />
                          <div className="min-w-0">
                            <div className="truncate text-xs font-bold text-[var(--ink)] group-hover:text-[var(--lime)]">
                              {tw.player_name}
                            </div>
                            <div className="truncate text-[10.5px] text-[var(--faint)]">
                              {tw.teams_played} · {tw.league_name_clean}
                            </div>
                          </div>
                        </div>
                        <span className="shrink-0 whitespace-nowrap rounded-full bg-[rgba(200,255,77,0.12)] px-2.5 py-0.5 text-xs font-extrabold text-[var(--lime)] tabular-nums">
                          <bdi dir="ltr">{tw.cosine_similarity_score.toFixed(1)}%</bdi>
                        </span>
                      </div>

                      <div className="mt-2 flex flex-wrap items-center justify-between gap-1.5 text-[10px] text-[var(--muted)]">
                        <div className="flex flex-wrap gap-1.5">
                          <span className="rounded bg-[var(--panel)] px-1.5 py-0.5">{tw.primary_tactical_role.replace(/_/g, " ")}</span>
                          {tw.player_age !== null && <span>{tw.player_age.toFixed(0)}y</span>}
                          {tw.market_value_eur !== null && <span className="text-[var(--lime)]">{fmtMoney(tw.market_value_eur, "")}</span>}
                        </div>
                        <span className="inline-flex items-center gap-0.5 font-semibold text-[var(--cyan)] opacity-75 group-hover:opacity-100">
                          Open <ArrowRight className="h-3 w-3" />
                        </span>
                      </div>

                      {tw.style_phrases.length > 0 && (
                        <div className="mt-1.5 text-[10px] text-[var(--faint)]">
                          {tw.style_phrases.slice(0, 3).join(" · ")}
                        </div>
                      )}
                    </Link>
                  ))
                )}
              </div>
            </div>
          )}

          {/* Model 3 + Partnership Decision Score */}
          {models && (
            <div className="ng-panel p-5">
              <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-[0.14em] text-[var(--cyan)]">
                <TrendingUp className="h-4 w-4" />
                {dict.breakoutTitle}
              </div>

              <div className="mt-3 grid grid-cols-2 gap-2.5">
                <div className="ng-panel-sm p-3">
                  <div className="text-[10px] text-[var(--faint)]">Calibrated xRating</div>
                  <div className="font-display mt-0.5 text-2xl font-bold text-[var(--ink)] tabular-nums">
                    {models.u23_breakout.x_rating.toFixed(2)}
                  </div>
                  <div className="text-[10px] text-[var(--muted)]">Senior q80: {models.u23_breakout.senior_q80_cutoff.toFixed(2)}</div>
                </div>
                <div className="ng-panel-sm p-3">
                  <div className="text-[10px] text-[var(--faint)]">Breakout Prob</div>
                  <div className="font-display mt-0.5 text-2xl font-bold text-[var(--lime)] tabular-nums">
                    <bdi dir="ltr">{models.u23_breakout.breakout_prob_pct.toFixed(1)}%</bdi>
                  </div>
                  <div className="text-[10px] text-[var(--muted)]">Usage-Blind: {models.u23_breakout.usage_blind_prob_pct.toFixed(1)}%</div>
                </div>
              </div>

              <div className="mt-3 rounded-xl border border-[var(--line)] bg-[var(--panel-2)] p-3.5 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[var(--muted)]">Decision Index</span>
                  <span className="font-bold text-[var(--lime)]">{models.decision.recommendation} ({models.decision.decision_score.toFixed(1)}/100)</span>
                </div>
                <div className="mt-2 flex items-center justify-between text-[11px] text-[var(--faint)]">
                  <span>Sample Confidence</span>
                  <span className="font-bold text-[var(--ink)] tabular-nums">{models.decision.sample_confidence_pct.toFixed(1)}%</span>
                </div>
                <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-[var(--panel)]">
                  <div className="h-full rounded-full bg-[var(--cyan)]" style={{ width: `${models.decision.sample_confidence_pct}%` }} />
                </div>
              </div>
            </div>
          )}

          {/* Market Value Model + Risk Flags */}
          {extras && (
            <div className="ng-panel p-5 space-y-4">
              <div>
                <h3 className="text-[11px] font-bold uppercase tracking-[0.14em] text-[var(--lime)]">
                  {dict.valueModelTitle}
                </h3>
                <div className="mt-2 flex items-center justify-between">
                  <span className="font-display text-lg font-bold text-[var(--ink)]">{extras.value_model.verdict}</span>
                  {extras.value_model.cheap_rank !== null && (
                    <span className="rounded-full bg-[rgba(200,255,77,0.12)] px-2.5 py-0.5 text-xs font-bold text-[var(--lime)] tabular-nums">
                      Cheap Rank {extras.value_model.cheap_rank}/100
                    </span>
                  )}
                </div>
                <p className="mt-1 text-[11px] text-[var(--muted)]">
                  Output: P{Math.round(extras.value_model.output_pct || 50)} · Value Tier: P{Math.round(extras.value_model.value_pct || 50)} ({extras.value_model.peers_count} peers)
                </p>
              </div>

              <div className="border-t border-[var(--line)] pt-3">
                <h3 className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-[0.14em] text-[var(--pink)]">
                  <AlertTriangle className="h-3.5 w-3.5" />
                  {dict.riskFlagsTitle}
                </h3>
                <div className="mt-2 space-y-1.5">
                  {extras.risk_flags.length === 0 ? (
                    <p className="text-xs text-[var(--muted)]">Zero acute sample or league risk flags.</p>
                  ) : (
                    extras.risk_flags.map((rf, i) => (
                      <div key={i} className="flex items-center justify-between rounded-lg bg-[rgba(255,107,147,0.08)] px-3 py-1.5 text-xs">
                        <span className="text-[var(--ink)]">{rf.flag}</span>
                        <span className="font-bold text-[var(--pink)] tabular-nums">{rf.value}</span>
                      </div>
                    ))
                  )}
                </div>
              </div>
            </div>
          )}
        </aside>
      </div>

      {/* A4 Print Footer */}
      <div className="print-only-footer">
        <span>New Galácticos — Football Scouting &amp; AI Analytics</span>
        <span>Generated {new Date(report.generated_at_utc).toLocaleDateString()} · {report.source_label}</span>
      </div>
    </div>
  );
}
