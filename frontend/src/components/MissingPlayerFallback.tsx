"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight, CheckCircle2, Globe, KeyRound, Loader2, SearchX, Sparkles, Video } from "lucide-react";
import { lookupPlayerViaGemini, searchPlayers } from "@/lib/api";
import type { FullPlayerReport, GeminiLookupResponse, PlayerSummary, PositionML } from "@/types/scouting";
import { useApp } from "./AppContext";
import { NewGalacticosReport } from "./NewGalacticosReport";

export function MissingPlayerFallback({
  initialQuery = "",
  context = "not_found",
}: {
  initialQuery?: string;
  context?: "not_found" | "direct_launcher";
}) {
  const { setAiModalOpen, aiStatus } = useApp();
  const [playerName, setPlayerName] = useState(initialQuery);
  const [clubHint, setClubHint] = useState("");
  const [positionHint, setPositionHint] = useState<"" | PositionML>("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<GeminiLookupResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [localHits, setLocalHits] = useState<PlayerSummary[]>([]);

  useEffect(() => {
    const cleaned = playerName.trim();
    if (cleaned.length < 3) {
      setLocalHits([]);
      return;
    }
    const ctrl = new AbortController();
    const t = setTimeout(() => {
      searchPlayers({ q: cleaned, sort_by: "relevance", page_size: 3 }, ctrl.signal)
        .then((res) => setLocalHits(res.items))
        .catch(() => {});
    }, 240);
    return () => {
      clearTimeout(t);
      ctrl.abort();
    };
  }, [playerName]);

  async function handleLookup(e: React.FormEvent) {
    e.preventDefault();
    const cleaned = playerName.trim();
    if (cleaned.length < 2) {
      setErrorMsg("Enter at least 2 characters.");
      return;
    }
    setLoading(true);
    setErrorMsg(null);
    setResult(null);
    try {
      const res = await lookupPlayerViaGemini({
        player_name: cleaned,
        club_hint: clubHint.trim() || undefined,
        position_hint: positionHint || undefined,
      });
      setResult(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Lookup failed.");
    } finally {
      setLoading(false);
    }
  }

  const videoHref = `/analyze${playerName.trim() ? `?player=${encodeURIComponent(playerName.trim())}` : ""}`;

  return (
    <div className="space-y-6">
      <div className="ng-panel p-6">
        <div className="flex items-start gap-3">
          <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[rgba(255,107,147,0.12)] text-[var(--pink)]">
            <SearchX className="h-5 w-5" />
          </span>
          <div>
            <h2 className="font-display text-lg font-bold text-[var(--ink)]">
              {context === "direct_launcher"
                ? "Outside-CSV & Direct Scouting Launcher"
                : "Player Not Found in Local Current-Season CSV"}
            </h2>
            <p className="mt-1 text-xs text-[var(--muted)]">
              Zero hallucination policy: resolve via offline match video tracking or verified grounded web lookup.
            </p>
          </div>
        </div>

        {localHits.length > 0 && (
          <div className="mt-4 rounded-2xl border border-[var(--lime)] bg-[rgba(200,255,77,0.06)] p-4">
            <div className="flex items-center gap-2 text-xs font-bold text-[var(--lime)]">
              <CheckCircle2 className="h-4 w-4" />
              Match Found Directly in Local 17,730-Row CSV
            </div>
            <div className="mt-2.5 flex flex-wrap gap-2">
              {localHits.map((m) => (
                <Link
                  key={m.player_id}
                  href={`/players/${m.player_id}`}
                  className="ng-cta inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs"
                >
                  {m.name} ({m.team})
                  <ArrowRight className="h-3.5 w-3.5" />
                </Link>
              ))}
            </div>
          </div>
        )}

        <div className="mt-5 grid gap-5 lg:grid-cols-2">
          <div className="ng-panel-sm flex flex-col justify-between p-5">
            <div>
              <div className="flex items-center justify-between text-xs">
                <span className="rounded-full bg-[rgba(200,255,77,0.12)] px-2.5 py-0.5 font-bold text-[var(--lime)]">
                  Option A · Offline GPU Video CV
                </span>
                <Video className="h-4 w-4 text-[var(--lime)]" />
              </div>
              <h3 className="font-display mt-3 text-base font-bold text-[var(--ink)]">Analyze Match Footage (.mp4)</h3>
              <p className="mt-1.5 text-xs text-[var(--muted)]">
                RF-DETR + ByteTrack tracks players frame-by-frame, extracts proximity events, maps all 41 columns, and evaluates all 3 ML models locally.
              </p>
            </div>
            <Link
              href={videoHref}
              className="ng-cta mt-5 inline-flex items-center justify-center gap-2 rounded-full px-4 py-2.5 text-xs"
            >
              Open CV Video Studio <ArrowRight className="h-4 w-4" />
            </Link>
          </div>

          <form onSubmit={handleLookup} className="ng-panel-sm flex flex-col justify-between p-5">
            <div>
              <div className="flex items-center justify-between text-xs">
                <span className="rounded-full bg-[rgba(63,216,255,0.12)] px-2.5 py-0.5 font-bold text-[var(--cyan)]">
                  Option B · Web Search Grounding (
                  {aiStatus.configured
                    ? aiStatus.verified === false
                      ? "Key Blocked"
                      : `${aiStatus.provider} Ready`
                    : "Key Needed"}
                  )
                </span>
                <Globe className="h-4 w-4 text-[var(--cyan)]" />
              </div>
              <h3 className="font-display mt-3 text-base font-bold text-[var(--ink)]">Fetch Verified Online Stats</h3>
              <div className="mt-3 grid gap-2 sm:grid-cols-3 text-xs">
                <input
                  type="text"
                  value={playerName}
                  onChange={(e) => setPlayerName(e.target.value)}
                  placeholder="Player name *"
                  className="sm:col-span-3 rounded-xl border border-[var(--line)] bg-[var(--panel)] px-3 py-2 text-[var(--ink)] focus:border-[var(--lime)] focus:outline-none"
                />
                <input
                  type="text"
                  value={clubHint}
                  onChange={(e) => setClubHint(e.target.value)}
                  placeholder="Club hint"
                  className="sm:col-span-2 rounded-xl border border-[var(--line)] bg-[var(--panel)] px-3 py-2 text-[var(--ink)] focus:outline-none"
                />
                <select
                  value={positionHint}
                  onChange={(e) => setPositionHint(e.target.value as "" | PositionML)}
                  className="rounded-xl border border-[var(--line)] bg-[var(--panel)] px-2 py-2 text-[var(--ink)]"
                >
                  <option value="">Auto Pos</option>
                  <option value="DEF">DEF</option>
                  <option value="MID">MID</option>
                  <option value="FWD">FWD</option>
                </select>
              </div>
            </div>

            <div className="mt-4 flex gap-2">
              <button
                type="submit"
                disabled={loading}
                className="flex-1 inline-flex items-center justify-center gap-2 rounded-full border border-[var(--cyan)] bg-[rgba(63,216,255,0.12)] px-4 py-2 text-xs font-bold text-[var(--cyan)] hover:bg-[rgba(63,216,255,0.2)]"
              >
                {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
                Search Verified Web Stats
              </button>
              <button
                type="button"
                onClick={() => setAiModalOpen(true)}
                className="inline-flex items-center gap-1 rounded-full border border-[var(--line)] px-3 py-2 text-xs text-[var(--muted)] hover:text-[var(--ink)]"
              >
                <KeyRound className="h-3.5 w-3.5" /> Key
              </button>
            </div>
          </form>
        </div>

        {errorMsg && <div className="mt-4 text-xs text-[var(--pink)]">{errorMsg}</div>}

        {result && result.status !== "found" && (
          <div className="mt-4 rounded-2xl border border-[var(--pink)] bg-[rgba(255,107,147,0.08)] p-4 text-xs text-[var(--ink)]">
            <div className="font-bold uppercase text-[var(--pink)]">{result.status.replace(/_/g, " ")}</div>
            <p className="mt-1 text-[var(--muted)]">{result.message}</p>
          </div>
        )}
      </div>

      {result && result.status === "found" && result.report && (
        <NewGalacticosReport report={result.report} />
      )}
    </div>
  );
}
