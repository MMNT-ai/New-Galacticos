"use client";

import React, { useEffect, useRef, useState } from "react";
import Link from "next/link";
import {
  ArrowUp,
  ArrowUpRight,
  Bot,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Database,
  GitCompare,
  Loader2,
  Plus,
  RefreshCw,
  Search,
  Sparkles,
  Square,
  Users,
  Wrench,
} from "lucide-react";
import { sendAgentChat } from "@/lib/api";
import { loadJsonPref, saveJsonPref } from "@/lib/cookies";
import type {
  AgentChatMessage,
  AgentToolTrace,
  ComparePlayersResponse,
  PlayerSummary,
  StyleTwinItem,
} from "@/types/scouting";
import { useApp } from "@/components/AppContext";
import { AvatarTile } from "@/components/AvatarTile";
import { AgentMarkdown } from "@/components/AgentMarkdown";

interface ChatTurn {
  role: "user" | "assistant";
  content: string;
  provider?: string;
  tools?: AgentToolTrace[];
  players?: PlayerSummary[];
  similar?: StyleTwinItem[];
  comparison?: ComparePlayersResponse | null;
  ragSources?: string[];
  followups?: string[];
}

const STARTER_CARDS = {
  ar: [
    {
      icon: Sparkles,
      title: "شبيه ميسي في الدوري المصري",
      sub: "أقرب لاعبي الدوري المصري تحت 25 سنة بـ Model 2",
      prompt: "هات لاعب مشابه لميسي في الدوري المصري تحت 25 سنة",
    },
    {
      icon: GitCompare,
      title: "مقارنة مباشرة بين نجمين",
      sub: "Lamine Yamal vs Bukayo Saka بالأرقام و xRating",
      prompt: "قارن بين Lamine Yamal و Bukayo Saka",
    },
    {
      icon: Search,
      title: "مواهب الدوري المصري U23",
      sub: "أفضل أجنحة وصناع ألعاب تحت 23 سنة",
      prompt: "أفضل جناح أو صانع ألعاب تحت 23 سنة في الدوري المصري",
    },
    {
      icon: Users,
      title: "بناء تشكيلة بميزانية €40M",
      sub: "تشكيلة 4-3-3 متوازنة تحت 25 سنة",
      prompt: "اعمل تشكيلة 4-3-3 تحت 25 سنة بميزانية 40 مليون يورو",
    },
  ],
  en: [
    {
      icon: Sparkles,
      title: "Messi twin in Egypt ≤ 25",
      sub: "Model 2 cosine similarity filtered by league & age",
      prompt: "Find players similar to Messi in the Egyptian Premier League under 25",
    },
    {
      icon: GitCompare,
      title: "Compare Yamal vs Saka",
      sub: "Side-by-side ML roles, xRating, value & per-90 stats",
      prompt: "Compare Lamine Yamal vs Bukayo Saka",
    },
    {
      icon: Search,
      title: "U23 bargains under €15M",
      sub: "High-rating midfielders across API FB & NextGen",
      prompt: "Best U23 midfielder under €15M with high rating",
    },
    {
      icon: Users,
      title: "Build a €40M U23 4-3-3 XI",
      sub: "Data-driven starting eleven within transfer budget",
      prompt: "Build a €40M U23 4-3-3 Budget XI",
    },
  ],
};

function fmtMoney(eur: number | null | undefined): string {
  if (!eur || eur <= 0) return "—";
  if (eur >= 1_000_000) return `€${(eur / 1_000_000).toFixed(1)}M`;
  return `€${Math.round(eur / 1_000)}K`;
}

function fmtEngineLabel(provider: string | undefined, isAr: boolean): string {
  if (!provider) return "";
  if (provider.startsWith("grounded_offline")) {
    return isAr ? "محرك كشافة محلي موثّق (Local RAG + ML)" : "Grounded Local Engine (RAG + ML)";
  }
  return provider.replace(/^litellm:/, "");
}

function ToolTraceDisclosure({
  tools,
  ragSources,
  isAr,
}: {
  tools?: AgentToolTrace[];
  ragSources?: string[];
  isAr: boolean;
}) {
  const [open, setOpen] = useState(false);
  const toolCount = tools?.length ?? 0;
  const ragCount = ragSources?.length ?? 0;
  if (toolCount === 0 && ragCount === 0) return null;

  const label = isAr
    ? `تم استخدام ${toolCount > 0 ? `${toolCount} أداة` : ""}${toolCount > 0 && ragCount > 0 ? " + " : ""}${ragCount > 0 ? `${ragCount} مصدر RAG` : ""}`
    : `Used ${toolCount > 0 ? `${toolCount} tool${toolCount > 1 ? "s" : ""}` : ""}${toolCount > 0 && ragCount > 0 ? " · " : ""}${ragCount > 0 ? `${ragCount} RAG source${ragCount > 1 ? "s" : ""}` : ""}`;

  return (
    <div className="mb-2.5">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="inline-flex items-center gap-1.5 rounded-full border border-[var(--line)] bg-[var(--panel)] px-3 py-1 text-[11.5px] font-medium text-[var(--muted)] transition hover:border-[var(--line-2)] hover:text-[var(--ink)]"
      >
        <Wrench className="h-3 w-3 text-[var(--cyan)]" />
        <span>{label}</span>
        {tools && tools.length > 0 && (
          <span className="hidden text-[var(--faint)] sm:inline">
            · {tools.map((t) => t.tool.replace(/_/g, " ")).join(", ")}
          </span>
        )}
        {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
      </button>

      {open && (
        <div className="mt-2 space-y-1.5 rounded-xl border border-[var(--line)] bg-[var(--panel)]/80 p-3 text-xs">
          {tools?.map((tr, i) => (
            <div key={i} className="flex flex-col gap-0.5 border-b border-[var(--line)] pb-1.5 last:border-b-0 last:pb-0">
              <div className="flex items-center gap-1.5 font-mono text-[11px] font-semibold text-[var(--cyan)]">
                <Wrench className="h-3 w-3" />
                <span>{tr.tool}</span>
              </div>
              <div className="text-[11.5px] text-[var(--muted)]">{tr.summary}</div>
            </div>
          ))}
          {ragSources && ragSources.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 pt-1 text-[11px] text-[var(--violet)]">
              <Database className="h-3 w-3" />
              {ragSources.map((src, si) => (
                <span key={si} className="rounded-md bg-[var(--panel-2)] px-2 py-0.5 text-[10.5px]">
                  {src}
                </span>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default function AgentPage() {
  const { lang, datasetPool, aiStatus, setAiModalOpen } = useApp();
  const isAr = lang === "ar";

  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    const saved = loadJsonPref<ChatTurn[]>("agent_chat_history", []);
    if (Array.isArray(saved) && saved.length > 0) {
      setTurns(saved.slice(-24));
    }
  }, []);

  useEffect(() => {
    if (turns.length > 0) {
      saveJsonPref("agent_chat_history", turns.slice(-20));
    }
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns, sending]);

  // Auto-resize ChatGPT textarea cleanly
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [input]);

  async function submitPrompt(rawText?: string, overrideHistory?: ChatTurn[]) {
    const text = (rawText ?? input).trim();
    if (!text || sending) return;

    const baseTurns = overrideHistory ?? turns;
    const userTurn: ChatTurn = { role: "user", content: text };
    const nextTurns = [...baseTurns, userTurn];
    setTurns(nextTurns);
    if (!rawText) setInput("");
    setSending(true);

    const ctrl = new AbortController();
    abortRef.current = ctrl;

    try {
      const apiMessages: AgentChatMessage[] = nextTurns.slice(-14).map((t) => ({
        role: t.role,
        content: t.content,
      }));
      const res = await sendAgentChat(
        {
          messages: apiMessages,
          lang,
          active_dataset: datasetPool,
          max_tool_rounds: 4,
        },
        ctrl.signal
      );
      setTurns((prev) => [
        ...prev,
        {
          role: "assistant",
          content: res.reply,
          provider: res.provider_used,
          tools: res.tools_called,
          players: res.recommended_players,
          similar: res.similar_results,
          comparison: res.comparison,
          ragSources: res.rag_sources,
          followups: res.suggested_followups,
        },
      ]);
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        setTurns((prev) => [
          ...prev,
          {
            role: "assistant",
            content: isAr
              ? `حصل خطأ أثناء الاتصال بالوكيل: ${(err as Error)?.message || "خطأ غير معروف"}`
              : `Agent request failed: ${(err as Error)?.message || "Unknown error"}`,
          },
        ]);
      }
    } finally {
      setSending(false);
      abortRef.current = null;
    }
  }

  function handleRegenerate(assistantIdx: number) {
    if (sending || assistantIdx < 1) return;
    const prevUser = turns[assistantIdx - 1];
    if (!prevUser || prevUser.role !== "user") return;
    const trimmed = turns.slice(0, assistantIdx - 1);
    submitPrompt(prevUser.content, trimmed);
  }

  async function handleCopy(text: string, idx: number) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedIdx(idx);
      setTimeout(() => setCopiedIdx((cur) => (cur === idx ? null : cur)), 1800);
    } catch {
      // ignore clipboard errors
    }
  }

  function stopRun() {
    abortRef.current?.abort();
    setSending(false);
  }

  function clearChat() {
    abortRef.current?.abort();
    setTurns([]);
    saveJsonPref("agent_chat_history", []);
  }

  function onComposerKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submitPrompt();
    }
  }

  return (
    <div className="mx-auto flex min-h-[calc(100vh-110px)] max-w-3xl flex-col pb-6">
      {/* Slim ChatGPT-style Session Top Bar */}
      <div className="sticky top-[62px] z-20 mb-4 flex items-center justify-between gap-3 border-b border-[var(--line)] bg-[color:var(--bg)]/85 py-2.5 backdrop-blur-md">
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={() => setAiModalOpen(true)}
            className="inline-flex items-center gap-2 rounded-xl px-2.5 py-1.5 text-sm font-semibold text-[var(--ink)] transition hover:bg-[var(--panel-2)]"
            title={isAr ? "تغيير مزود وموديل الذكاء الاصطناعي" : "Configure AI model & provider"}
          >
            <span className="font-display font-bold">New Galácticos</span>
            <span className="text-xs font-medium text-[var(--muted)]">
              {aiStatus.configured ? aiStatus.model_name || aiStatus.provider : isAr ? "Local RAG" : "Local RAG"}
            </span>
            <ChevronDown className="h-3.5 w-3.5 text-[var(--faint)]" />
          </button>
          <span
            className={`hidden items-center gap-1 rounded-full px-2 py-0.5 text-[10.5px] font-semibold sm:inline-flex ${
              aiStatus.configured
                ? "bg-[rgba(200,255,77,0.12)] text-[var(--lime)]"
                : "bg-[rgba(63,216,255,0.12)] text-[var(--cyan)]"
            }`}
          >
            <span className={`h-1.5 w-1.5 rounded-full ${aiStatus.configured ? "bg-[var(--lime)]" : "bg-[var(--cyan)]"}`} />
            {aiStatus.configured ? "Live LLM" : isAr ? "بيانات موثّقة" : "Grounded Local"}
          </span>
        </div>

        <button
          type="button"
          onClick={clearChat}
          className="inline-flex items-center gap-1.5 rounded-full border border-[var(--line)] bg-[var(--panel)] px-3 py-1.5 text-xs font-semibold text-[var(--muted)] transition hover:border-[var(--line-2)] hover:text-[var(--ink)]"
        >
          <Plus className="h-3.5 w-3.5" />
          <span>{isAr ? "محادثة جديدة" : "New chat"}</span>
        </button>
      </div>

      {/* Main Scrollable Thread */}
      <div className="flex-1">
        {turns.length === 0 ? (
          <div className="flex min-h-[55vh] flex-col items-center justify-center py-10 text-center">
            <div className="mb-5 flex h-14 w-14 items-center justify-center rounded-2xl border border-[var(--line-2)] bg-gradient-to-br from-[rgba(200,255,77,0.16)] via-[rgba(63,216,255,0.12)] to-[rgba(139,123,255,0.16)] shadow-lg">
              <Bot className="h-7 w-7 text-[var(--ink)]" />
            </div>
            <h1 className="font-display text-2xl font-bold tracking-tight text-[var(--ink)] sm:text-3xl">
              {isAr ? "مين اللاعب اللي بتدور عليه النهاردة؟" : "Who are we scouting today?"}
            </h1>
            <p className="mt-2 max-w-lg text-sm text-[var(--muted)]">
              {isAr
                ? "اسألني عن شبيه أي نجم في أي دوري، قارن بين لاعبين بالأرقام الفعلية، أو ابني تشكيلة بميزانيتك."
                : "Ask for style twins filtered by league and age, run side-by-side comparisons, or build a budget XI grounded in our 24,757-player datasets."}
            </p>

            <div className="mt-8 grid w-full gap-3 text-start sm:grid-cols-2">
              {STARTER_CARDS[isAr ? "ar" : "en"].map((card) => {
                const Icon = card.icon;
                return (
                  <button
                    key={card.prompt}
                    type="button"
                    onClick={() => submitPrompt(card.prompt)}
                    className="group flex items-start gap-3 rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-4 transition hover:border-[var(--line-2)] hover:bg-[var(--panel-2)]"
                  >
                    <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-[var(--panel-2)] text-[var(--cyan)] group-hover:text-[var(--lime)]">
                      <Icon className="h-4 w-4" />
                    </div>
                    <div className="min-w-0">
                      <div className="text-sm font-semibold text-[var(--ink)]">{card.title}</div>
                      <div className="mt-0.5 text-xs text-[var(--faint)]">{card.sub}</div>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        ) : (
          <div className="space-y-7 pb-8">
            {turns.map((turn, idx) =>
              turn.role === "user" ? (
                /* ChatGPT-style User Message Pill */
                <div key={idx} className="flex justify-end">
                  <div className="max-w-[85%] rounded-3xl border border-[var(--line)] bg-[var(--panel-2)] px-5 py-3 text-[15px] leading-relaxed text-[var(--ink)] shadow-sm sm:max-w-[75%]">
                    {turn.content}
                  </div>
                </div>
              ) : (
                /* ChatGPT-style Clean Full-Width Assistant Turn */
                <div key={idx} className="flex items-start gap-3.5">
                  <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-[var(--line-2)] bg-[var(--panel)] text-[var(--lime)] shadow-sm">
                    <Sparkles className="h-4 w-4" />
                  </div>

                  <div className="min-w-0 flex-1">
                    {/* Collapsible Tool & RAG Trace Pill */}
                    <ToolTraceDisclosure tools={turn.tools} ragSources={turn.ragSources} isAr={isAr} />

                    {/* Rendered Markdown Prose */}
                    <AgentMarkdown content={turn.content} />

                    {/* Rich Interactive Style Twins Grid */}
                    {turn.similar && turn.similar.length > 0 && (
                      <div className="mt-4 grid gap-2.5 sm:grid-cols-2">
                        {turn.similar.slice(0, 8).map((tw, ti) => (
                          <Link
                            key={`${tw.player_id}-${ti}`}
                            href={`/players/${tw.player_id}`}
                            className="group relative flex flex-col justify-between overflow-hidden rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-3.5 transition hover:border-[var(--lime)]/60 hover:shadow-md"
                          >
                            <div className="flex items-start justify-between gap-2.5">
                              <div className="flex min-w-0 items-center gap-2.5">
                                <AvatarTile name={tw.player_name} photoUrl={tw.photo_url} size="sm" />
                                <div className="min-w-0">
                                  <div className="flex items-center gap-1 truncate text-[13.5px] font-bold text-[var(--ink)] group-hover:text-[var(--lime)]">
                                    <span className="truncate">{tw.player_name}</span>
                                    <ArrowUpRight className="h-3.5 w-3.5 shrink-0 opacity-0 transition group-hover:opacity-100" />
                                  </div>
                                  <div className="truncate text-[11px] text-[var(--faint)]">
                                    {tw.teams_played} · {tw.league_name_clean}
                                  </div>
                                </div>
                              </div>
                              <span className="shrink-0 rounded-full bg-[rgba(200,255,77,0.12)] px-2.5 py-0.5 text-xs font-extrabold text-[var(--lime)] tabular-nums">
                                {tw.cosine_similarity_score.toFixed(1)}%
                              </span>
                            </div>

                            {/* Similarity progress bar */}
                            <div className="mt-2.5 h-1 w-full overflow-hidden rounded-full bg-[var(--panel-2)]">
                              <div
                                className="h-full rounded-full bg-gradient-to-r from-[var(--cyan)] to-[var(--lime)]"
                                style={{ width: `${Math.min(100, Math.max(8, tw.cosine_similarity_score))}%` }}
                              />
                            </div>

                            <div className="mt-2.5 flex items-center justify-between text-[11px] text-[var(--muted)] tabular-nums">
                              <div className="flex items-center gap-2">
                                <span>{tw.player_age ? `${Math.round(tw.player_age)}y` : "—"}</span>
                                {tw.games_rating !== null && (
                                  <span className="font-semibold text-[var(--ink)]">★ {tw.games_rating.toFixed(2)}</span>
                                )}
                                {tw.goals_p90 !== null && tw.goals_p90 !== undefined && (
                                  <span>G {tw.goals_p90.toFixed(2)}</span>
                                )}
                                {tw.assists_p90 !== null && tw.assists_p90 !== undefined && (
                                  <span>A {tw.assists_p90.toFixed(2)}</span>
                                )}
                              </div>
                              <span className="font-semibold text-[var(--ink)]">{fmtMoney(tw.market_value_eur)}</span>
                            </div>
                          </Link>
                        ))}
                      </div>
                    )}

                    {/* Rich Side-by-Side Comparison Table */}
                    {turn.comparison && turn.comparison.players.length >= 2 && (
                      <div className="mt-4 overflow-x-auto rounded-2xl border border-[var(--line)] bg-[var(--panel)]">
                        <table className="w-full border-collapse text-xs tabular-nums">
                          <thead>
                            <tr className="border-b border-[var(--line)] bg-[var(--panel-2)] text-[11px] text-[var(--muted)]">
                              <th className="px-4 py-2.5 text-start font-semibold">{isAr ? "المقياس" : "Metric"}</th>
                              {turn.comparison.players.map((entry) => (
                                <th key={entry.player.player_id} className="px-3 py-2.5 text-end font-bold text-[var(--ink)]">
                                  <Link
                                    href={`/players/${entry.player.player_id}`}
                                    className="inline-flex items-center gap-1 hover:text-[var(--lime)]"
                                  >
                                    {entry.player.name}
                                    <ArrowUpRight className="h-3 w-3" />
                                  </Link>
                                </th>
                              ))}
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[var(--line)]">
                            <tr>
                              <td className="px-4 py-2 text-[var(--muted)]">{isAr ? "الدور التكتيكي" : "Tactical Role"}</td>
                              {turn.comparison.players.map((e) => (
                                <td key={e.player.player_id} className="px-3 py-2 text-end font-semibold text-[var(--ink)]">
                                  {(e.primary_role || "").replace(/_/g, " ")}
                                </td>
                              ))}
                            </tr>
                            <tr>
                              <td className="px-4 py-2 text-[var(--muted)]">Decision · xRating</td>
                              {turn.comparison.players.map((e) => (
                                <td key={e.player.player_id} className="px-3 py-2 text-end font-bold text-[var(--cyan)]">
                                  {e.decision_score ?? "—"} · {e.x_rating ?? "—"}
                                </td>
                              ))}
                            </tr>
                            <tr>
                              <td className="px-4 py-2 text-[var(--muted)]">{isAr ? "القيمة · السن" : "Value · Age"}</td>
                              {turn.comparison.players.map((e) => (
                                <td key={e.player.player_id} className="px-3 py-2 text-end text-[var(--ink)]">
                                  {fmtMoney(e.player.market_value_eur)} · {e.player.age ?? "—"}y
                                </td>
                              ))}
                            </tr>
                            {turn.comparison.metric_keys.slice(0, 7).map((mk) => (
                              <tr key={mk.key} className="hover:bg-[var(--panel-2)]/40">
                                <td className="px-4 py-2 text-[var(--muted)]">{mk.label}</td>
                                {turn.comparison!.players.map((e) => (
                                  <td key={e.player.player_id} className="px-3 py-2 text-end font-medium text-[var(--ink)]">
                                    {e.stats[mk.key] ?? "—"}
                                  </td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}

                    {/* Recommended Players Grid (when not already shown in similar/comparison) */}
                    {turn.players && turn.players.length > 0 && (!turn.similar || turn.similar.length === 0) && !turn.comparison && (
                      <div className="mt-4 grid gap-2.5 sm:grid-cols-2">
                        {turn.players.slice(0, 6).map((p) => (
                          <Link
                            key={p.player_id}
                            href={`/players/${p.player_id}`}
                            className="group flex items-center justify-between gap-2.5 rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-3 text-xs transition hover:border-[var(--lime)]/60"
                          >
                            <div className="flex min-w-0 items-center gap-2.5">
                              <AvatarTile name={p.name} photoUrl={p.photo_url} size="sm" />
                              <div className="min-w-0">
                                <div className="truncate font-bold text-[var(--ink)] group-hover:text-[var(--lime)]">{p.name}</div>
                                <div className="truncate text-[11px] text-[var(--faint)]">
                                  {p.team} · {p.league} · {p.age ?? "—"}y
                                </div>
                              </div>
                            </div>
                            <div className="shrink-0 text-end tabular-nums">
                              <div className="font-bold text-[var(--lime)]">{p.rating ? p.rating.toFixed(2) : p.position_group}</div>
                              <div className="text-[10.5px] text-[var(--muted)]">{fmtMoney(p.market_value_eur)}</div>
                            </div>
                          </Link>
                        ))}
                      </div>
                    )}

                    {/* ChatGPT-style Subtle Action Bar (Copy · Regenerate · Engine) */}
                    <div className="mt-3 flex flex-wrap items-center gap-1.5 text-[11px] text-[var(--faint)]">
                      <button
                        type="button"
                        onClick={() => handleCopy(turn.content, idx)}
                        className="inline-flex items-center gap-1 rounded-lg px-2 py-1 transition hover:bg-[var(--panel-2)] hover:text-[var(--ink)]"
                        title={isAr ? "نسخ الإجابة" : "Copy response"}
                      >
                        {copiedIdx === idx ? <Check className="h-3.5 w-3.5 text-[var(--lime)]" /> : <Copy className="h-3.5 w-3.5" />}
                        <span>{copiedIdx === idx ? (isAr ? "تم النسخ" : "Copied") : isAr ? "نسخ" : "Copy"}</span>
                      </button>

                      {idx > 0 && turns[idx - 1]?.role === "user" && (
                        <button
                          type="button"
                          disabled={sending}
                          onClick={() => handleRegenerate(idx)}
                          className="inline-flex items-center gap-1 rounded-lg px-2 py-1 transition hover:bg-[var(--panel-2)] hover:text-[var(--ink)] disabled:opacity-40"
                          title={isAr ? "إعادة التوليد" : "Regenerate"}
                        >
                          <RefreshCw className="h-3.5 w-3.5" />
                          <span>{isAr ? "إعادة" : "Retry"}</span>
                        </button>
                      )}

                      {turn.provider && (
                        <span className="ms-auto text-[10.5px] text-[var(--faint)]">
                          {fmtEngineLabel(turn.provider, isAr)}
                        </span>
                      )}
                    </div>

                    {/* Follow-up Suggestion Chips */}
                    {turn.followups && turn.followups.length > 0 && idx === turns.length - 1 && !sending && (
                      <div className="mt-3 flex flex-wrap gap-2">
                        {turn.followups.map((f) => (
                          <button
                            key={f}
                            type="button"
                            onClick={() => submitPrompt(f)}
                            className="rounded-full border border-[var(--line)] bg-[var(--panel)] px-3.5 py-1.5 text-xs font-medium text-[var(--ink)] transition hover:border-[var(--cyan)] hover:text-[var(--cyan)]"
                          >
                            {f}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              )
            )}

            {/* ChatGPT-style Thinking Indicator */}
            {sending && (
              <div className="flex items-start gap-3.5">
                <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-[var(--line-2)] bg-[var(--panel)] text-[var(--cyan)]">
                  <Loader2 className="h-4 w-4 animate-spin" />
                </div>
                <div className="pt-1.5 text-sm text-[var(--muted)]">
                  {isAr ? "جاري البحث في قاعدة البيانات وتشغيل نماذج الكشافة..." : "Searching scouting datasets & running ML models..."}
                </div>
              </div>
            )}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      {/* Floating ChatGPT-Style Bottom Composer */}
      <div className="sticky bottom-3 z-20 mt-auto pt-2">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            submitPrompt();
          }}
          className="rounded-3xl border border-[var(--line-2)] bg-[var(--panel)] p-2 shadow-[0_12px_36px_rgba(0,0,0,0.18)] transition focus-within:border-[var(--cyan)]/70"
        >
          <div className="flex items-end gap-2">
            <textarea
              ref={textareaRef}
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={onComposerKeyDown}
              placeholder={
                isAr
                  ? "اسأل أي سؤال كشافة... (مثلاً: لاعب مشابه لميسي في الدوري المصري تحت 24)"
                  : "Message New Galácticos Agent... (Enter to send, Shift+Enter for new line)"
              }
              className="max-h-40 min-h-[42px] flex-1 resize-none bg-transparent px-3.5 py-2.5 text-sm leading-relaxed text-[var(--ink)] placeholder-[var(--faint)] focus:outline-none"
            />
            {sending ? (
              <button
                type="button"
                onClick={stopRun}
                aria-label="Stop generating"
                className="mb-1 me-1 flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-[var(--ink)] text-[var(--bg)] transition hover:opacity-85"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
              </button>
            ) : (
              <button
                type="submit"
                disabled={!input.trim()}
                aria-label="Send message"
                className="mb-1 me-1 flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-[var(--ink)] text-[var(--bg)] transition hover:scale-105 disabled:opacity-25 disabled:hover:scale-100"
              >
                <ArrowUp className="h-4 w-4" />
              </button>
            )}
          </div>
        </form>
        <p className="mt-2 text-center text-[11px] text-[var(--faint)]">
          {isAr
            ? "جميع الإحصائيات والتشابهات مستخرجة مباشرة من API FB (7,033) + NextGen (17,724) والنماذج التكتيكية الثلاثة."
            : "All stats, similarities & comparisons are grounded directly in API FB (7,033), NextGen (17,724), and Models 1–3."}
        </p>
      </div>
    </div>
  );
}
