"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ArrowRight, DollarSign, GitCompare, ShieldAlert, Sparkles, UserCheck, Video } from "lucide-react";
import { getHealth } from "@/lib/api";
import { DICT } from "@/lib/i18n";
import type { AnalystMode, HealthResponse } from "@/types/scouting";
import { useApp } from "@/components/AppContext";
import { MissingPlayerFallback } from "@/components/MissingPlayerFallback";

export default function HomePage() {
  const { lang, setAnalystMode, datasetPool, setDatasetPool, maxAge, maxBudgetM } = useApp();
  const dict = DICT[lang];
  const router = useRouter();

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [showFallback, setShowFallback] = useState(false);

  useEffect(() => {
    getHealth().then(setHealth).catch(() => {});
  }, []);

  const activeStats =
    datasetPool === "nextgen"
      ? health?.datasets?.nextgen
      : health?.datasets?.api_football || health?.dataset;

  const cards: { mode: AnalystMode; icon: React.ComponentType<{ className?: string }> }[] = [
    { mode: "blueprint", icon: UserCheck },
    { mode: "twin", icon: GitCompare },
    { mode: "bargain", icon: DollarSign },
    { mode: "redflag", icon: ShieldAlert },
  ];

  function openModeExplorer(m: AnalystMode) {
    setAnalystMode(m);
    router.push(`/players?max_age=${maxAge}&max_value_m=${maxBudgetM}`);
  }

  return (
    <div className="space-y-12 pb-20">
      {/* Intro Hero matching Section 5 / index.html */}
      <section className="ng-rise flex min-h-[70vh] flex-col items-center justify-center py-8 text-center">
        <div className="inline-flex items-center gap-2.5 rounded-full border border-[var(--line)] bg-[rgba(255,255,255,0.03)] px-4 py-1.5 text-[10.5px] font-bold uppercase tracking-[0.2em] text-[var(--faint)]">
          <span className="ng-pulse" />
          <span>{dict.kicker}</span>
        </div>

        <h1 className="font-display mt-8 text-4xl font-bold leading-[1.03] tracking-tight text-[var(--ink)] sm:text-6xl lg:text-7xl">
          <span className="block">{dict.hero1}</span>
          <span className="ng-grad block">{dict.hero2}</span>
        </h1>

        <p className="mt-5 max-w-xl text-sm leading-relaxed text-[var(--muted)] sm:text-base">
          {dict.heroSub}
        </p>

        {/* Dataset Pool Selector Cards */}
        <div className="mt-6 flex flex-wrap items-center justify-center gap-2 rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-1.5 text-xs">
          <button
            type="button"
            onClick={() => setDatasetPool("api_football")}
            className={`rounded-xl px-4 py-2 text-start transition ${
              datasetPool === "api_football"
                ? "bg-[rgba(200,255,77,0.14)] text-[var(--lime)] ring-1 ring-[var(--lime)]"
                : "text-[var(--muted)] hover:text-[var(--ink)]"
            }`}
          >
            <div className="font-display font-bold">{dict.dsApiShort}</div>
            <div className="text-[10.5px] opacity-80">{dict.dsApiDesc}</div>
          </button>
          <button
            type="button"
            onClick={() => setDatasetPool("nextgen")}
            className={`rounded-xl px-4 py-2 text-start transition ${
              datasetPool === "nextgen"
                ? "bg-[rgba(63,216,255,0.14)] text-[var(--cyan)] ring-1 ring-[var(--cyan)]"
                : "text-[var(--muted)] hover:text-[var(--ink)]"
            }`}
          >
            <div className="font-display font-bold">{dict.dsNextShort}</div>
            <div className="text-[10.5px] opacity-80">{dict.dsNextDesc}</div>
          </button>
        </div>

        <div className="mt-7 flex flex-wrap items-center justify-center gap-3.5">
          <Link
            href={`/players?dataset=${datasetPool}&max_age=${maxAge}${datasetPool === "nextgen" ? `&max_value_m=${maxBudgetM}` : ""}`}
            className="ng-cta inline-flex items-center gap-2.5 rounded-full px-8 py-4 text-xs tracking-[0.12em]"
          >
            <span>{dict.startBtn}</span>
            <ArrowRight className="h-4 w-4" />
          </Link>

          <Link
            href="/analyze"
            className="inline-flex items-center gap-2 rounded-full border border-[var(--line-2)] bg-[var(--panel)] px-6 py-4 text-xs font-bold tracking-[0.08em] text-[var(--ink)] transition hover:border-[var(--lime)]"
          >
            <Video className="h-4 w-4 text-[var(--lime)]" />
            <span>{dict.cvStudioBtn}</span>
          </Link>
        </div>

        {/* Four Analyst Mode Cards */}
        <div className="mt-12 grid w-full gap-4 text-start sm:grid-cols-2 lg:grid-cols-4">
          {cards.map((c, idx) => {
            const Icon = c.icon;
            const info = dict.modes[c.mode];
            return (
              <button
                key={c.mode}
                type="button"
                onClick={() => openModeExplorer(c.mode)}
                className="ng-panel ng-card-hover p-5 text-start"
                style={{ animationDelay: `${idx * 40}ms` }}
              >
                <span className="inline-flex h-10 w-10 items-center justify-center rounded-xl border border-[var(--line)] bg-[var(--panel-2)] text-[var(--lime)]">
                  <Icon className="h-5 w-5" />
                </span>
                <div className="font-display mt-3 text-base font-bold text-[var(--ink)]">{info.title}</div>
                <p className="mt-1 text-xs leading-relaxed text-[var(--muted)]">{info.sub}</p>
              </button>
            );
          })}
        </div>

        {/* Live Dataset Chips */}
        <div className="mt-10 flex flex-wrap items-center justify-center gap-3">
          <div className="rounded-2xl border border-[var(--line)] bg-[var(--panel)] px-4 py-2.5 text-xs text-[var(--faint)]">
            <strong className="font-display me-1.5 text-sm text-[var(--ink)] tabular-nums">
              {activeStats ? activeStats.unique_players.toLocaleString("en-US") : datasetPool === "nextgen" ? "17,724" : "7,033"}
            </strong>
            Players
          </div>
          <div className="rounded-2xl border border-[var(--line)] bg-[var(--panel)] px-4 py-2.5 text-xs text-[var(--faint)]">
            <strong className="font-display me-1.5 text-sm text-[var(--ink)] tabular-nums">
              {activeStats ? activeStats.league_count : datasetPool === "nextgen" ? "54" : "36"}
            </strong>
            Competitions
          </div>
          <div className="rounded-2xl border border-[var(--line)] bg-[var(--panel)] px-4 py-2.5 text-xs text-[var(--faint)]">
            <strong className="font-display me-1.5 text-sm text-[var(--lime)] tabular-nums">
              {datasetPool === "api_football" ? "41 / 41 Full" : "20 / 41 + €M"}
            </strong>
            ML Schema
          </div>
          <div className="rounded-2xl border border-[var(--line)] bg-[var(--panel)] px-4 py-2.5 text-xs text-[var(--faint)]">
            <strong className="font-display me-1.5 text-sm text-[var(--cyan)]">
              {health?.gpu.cuda_available ? health.gpu.device_name || "CUDA GPU" : "CPU"}
            </strong>
            CV Engine
          </div>
        </div>
      </section>

      {/* Optional Direct Outside-CSV Fallback Section */}
      <section className="ng-panel p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-display flex items-center gap-2 text-base font-bold text-[var(--ink)]">
              <Sparkles className="h-4 w-4 text-[var(--lime)]" />
              Outside-CSV Player / Video Scouting Launcher
            </h2>
            <p className="mt-0.5 text-xs text-[var(--muted)]">
              Search locally first, analyze `.mp4` match footage via GPU, or fetch verified online stats with your AI API Key.
            </p>
          </div>
          <button
            type="button"
            onClick={() => setShowFallback((v) => !v)}
            className="rounded-full border border-[var(--line-2)] bg-[var(--panel-2)] px-4 py-2 text-xs font-bold text-[var(--lime)]"
          >
            {showFallback ? "Hide Panel" : "Open Launcher"}
          </button>
        </div>

        {showFallback && (
          <div className="mt-5">
            <MissingPlayerFallback context="direct_launcher" />
          </div>
        )}
      </section>
    </div>
  );
}
