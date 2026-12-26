"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { ArrowLeft, Check } from "lucide-react";
import { getPlayerReport } from "@/lib/api";
import type { FullPlayerReport } from "@/types/scouting";
import { NewGalacticosReport } from "@/components/NewGalacticosReport";

export default function PlayerReportPage() {
  const params = useParams<{ playerId: string }>();
  const playerId = params?.playerId;

  const [report, setReport] = useState<FullPlayerReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [stepIdx, setStepIdx] = useState(0);

  useEffect(() => {
    if (!playerId) return;
    let active = true;
    setLoading(true);
    setError(null);
    setStepIdx(1);

    const t1 = setTimeout(() => active && setStepIdx(2), 180);
    const t2 = setTimeout(() => active && setStepIdx(3), 360);

    getPlayerReport(playerId)
      .then((res) => {
        if (!active) return;
        setStepIdx(4);
        setReport(res);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to load player profile.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
      clearTimeout(t1);
      clearTimeout(t2);
    };
  }, [playerId]);

  const steps = [
    "Adapting 41-feature scouting contract & cohort percentiles",
    "Scoring Model 1 (Tactical Role & Secondary Suitability)",
    "Retrieving Model 2 Style Twins across 7,033 players & Model 3 U23 xRating",
    "Synthesizing Value Verdict, Radar & Analyst Profile",
  ];

  return (
    <div className="space-y-5">
      <div className="no-print">
        <Link
          href="/players"
          className="inline-flex items-center gap-1.5 text-xs font-bold text-[var(--muted)] hover:text-[var(--lime)]"
        >
          <ArrowLeft className="h-3.5 w-3.5" /> Back to Explorer
        </Link>
      </div>

      {loading ? (
        <div className="ng-panel max-w-xl p-6">
          <div className="flex items-center gap-3 text-[11px] font-bold uppercase tracking-[0.2em] text-[var(--faint)]">
            <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-[rgba(200,255,77,0.25)] border-t-[var(--lime)]" />
            <span>Running New Galácticos ML Suite</span>
          </div>
          <div className="mt-4 space-y-2.5 text-xs">
            {steps.map((lbl, idx) => {
              const done = stepIdx > idx + 1;
              const on = stepIdx >= idx + 1;
              return (
                <div key={lbl} className={`flex items-center gap-2.5 transition ${on ? "opacity-100" : "opacity-35"}`}>
                  <span
                    className={`flex h-4 w-4 items-center justify-center rounded-full border text-[9px] ${
                      done
                        ? "border-[var(--lime)] bg-[var(--lime)] text-[#080b12]"
                        : "border-[var(--line-2)] text-transparent"
                    }`}
                  >
                    <Check className="h-2.5 w-2.5" />
                  </span>
                  <span className={done ? "text-[var(--ink)]" : "text-[var(--muted)]"}>{lbl}</span>
                </div>
              );
            })}
          </div>
        </div>
      ) : error ? (
        <div className="ng-panel border-[var(--pink)] p-6 text-sm text-[var(--pink)]">{error}</div>
      ) : (
        report && <NewGalacticosReport report={report} />
      )}
    </div>
  );
}
