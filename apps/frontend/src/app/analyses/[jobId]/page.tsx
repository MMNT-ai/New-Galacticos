"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Clock,
  Cpu,
  Film,
  Loader2,
  PlayCircle,
  Sparkles,
  UserCheck,
} from "lucide-react";
import { assetUrl, cancelVideoJob, getVideoJob, getVideoReport, selectTrackAndRun } from "@/lib/api";
import type { VideoJobStatus, VideoReportResponse } from "@/types/scouting";
import { PitchHeatmap } from "@/components/PitchHeatmap";
import { NewGalacticosReport } from "@/components/NewGalacticosReport";

export default function VideoJobPage() {
  const params = useParams<{ jobId: string }>();
  const jobId = params?.jobId;

  const [job, setJob] = useState<VideoJobStatus | null>(null);
  const [report, setReport] = useState<VideoReportResponse | null>(null);
  const [videoView, setVideoView] = useState<"overlay" | "tactical_2d" | "side_by_side">("overlay");
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(null);
  const [useVlm, setUseVlm] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const pollStatus = useCallback(async () => {
    if (!jobId) return;
    try {
      const status = await getVideoJob(jobId);
      setJob(status);
      if (status.selected_track_id !== null) {
        setSelectedTrackId(status.selected_track_id);
      } else if (selectedTrackId === null && status.track_candidates.length > 0) {
        setSelectedTrackId(status.track_candidates[0].track_id);
      }
      if (status.status === "completed") {
        const full = await getVideoReport(jobId);
        setReport(full);
        if (full.side_by_side_video_url) {
          setVideoView("side_by_side");
        } else if (full.tactical_2d_video_url && !full.overlay_video_url) {
          setVideoView("tactical_2d");
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load job status.");
    }
  }, [jobId, selectedTrackId]);

  useEffect(() => {
    pollStatus();
  }, [pollStatus]);

  useEffect(() => {
    if (!job) return;
    if (job.status === "queued" || job.status === "preparing_preview" || job.status === "running") {
      const t = setTimeout(pollStatus, 2200);
      return () => clearTimeout(t);
    }
  }, [job, pollStatus]);

  async function confirmTrack() {
    if (!jobId || selectedTrackId === null) return;
    setSubmitting(true);
    setError(null);
    try {
      const next = await selectTrackAndRun(jobId, { track_id: selectedTrackId, use_vlm: useVlm });
      setJob(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to trigger Stage 2.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleCancel() {
    if (!jobId) return;
    setError(null);
    try {
      const next = await cancelVideoJob(jobId);
      setJob(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to cancel job.");
    }
  }

  return (
    <div className="space-y-6 pb-20">
      <div className="no-print flex flex-wrap items-center justify-between gap-4">
        <Link href="/analyze" className="inline-flex items-center gap-1.5 text-xs font-bold text-[var(--muted)] hover:text-[var(--lime)]">
          <ArrowLeft className="h-3.5 w-3.5" /> Back to CV Video Studio
        </Link>
        {job && (
          <div className="flex items-center gap-2">
            {(job.status === "queued" || job.status === "preparing_preview" || job.status === "running" || job.status === "awaiting_track_selection") && (
              <button
                type="button"
                onClick={handleCancel}
                className="rounded-full border border-[var(--pink)] px-3 py-1 text-[11px] font-bold uppercase text-[var(--pink)] transition hover:bg-[rgba(255,107,147,0.12)]"
              >
                Cancel Job
              </button>
            )}
            <span className="rounded-full bg-[rgba(200,255,77,0.12)] px-3 py-1 text-[11px] font-bold uppercase text-[var(--lime)]">
              Job #{job.job_id} · {job.status.replace(/_/g, " ")}
            </span>
          </div>
        )}
      </div>

      {error && <div className="ng-panel border-[var(--pink)] p-4 text-xs text-[var(--pink)]">{error}</div>}

      {!job ? (
        <div className="ng-panel flex h-60 items-center justify-center">
          <Loader2 className="h-6 w-6 animate-spin text-[var(--lime)]" />
        </div>
      ) : (
        <>
          <section className="ng-panel p-6">
            <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
              <div>
                <h1 className="font-display text-xl font-bold text-[var(--ink)]">
                  {job.player_name} <span className="text-sm font-normal text-[var(--muted)]">({job.position_group}) · {job.video_filename}</span>
                </h1>
                <p className="mt-1 flex items-center gap-2 text-xs text-[var(--muted)]">
                  {(job.status === "queued" || job.status === "preparing_preview" || job.status === "running") && (
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--lime)]" />
                  )}
                  {job.status === "completed" && <CheckCircle2 className="h-4 w-4 text-[var(--lime)]" />}
                  {job.status === "failed" && <AlertTriangle className="h-4 w-4 text-[var(--pink)]" />}
                  <span>{job.message}</span>
                </p>
              </div>
              <div className="flex flex-wrap gap-2 text-xs tabular-nums text-[var(--muted)]">
                <span className="inline-flex items-center gap-1 rounded-full border border-[var(--line)] bg-[var(--panel-2)] px-3 py-1">
                  <Clock className="h-3.5 w-3.5 text-[var(--lime)]" /> {job.duration_sec !== null ? `${job.duration_sec.toFixed(1)}s` : "..."}
                </span>
                <span className="inline-flex items-center gap-1 rounded-full border border-[var(--line)] bg-[var(--panel-2)] px-3 py-1">
                  <Film className="h-3.5 w-3.5 text-[var(--cyan)]" /> {job.n_frames ?? "..."} frames
                </span>
                <span className="inline-flex items-center gap-1 rounded-full border border-[var(--line)] bg-[var(--panel-2)] px-3 py-1">
                  <Cpu className="h-3.5 w-3.5 text-[var(--violet)]" /> Stage {job.stage_index}/{job.total_stages}
                </span>
              </div>
            </div>

            {job.progress_percent !== null && (
              <div className="mt-4">
                <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--panel-2)]">
                  <div className="ng-bar-fill h-full rounded-full bg-[var(--lime)]" style={{ width: `${Math.min(100, Math.max(2, job.progress_percent))}%` }} />
                </div>
              </div>
            )}

            {job.status === "failed" && job.error_message && (
              <div className="mt-4 rounded-xl border border-[var(--pink)] bg-[rgba(255,107,147,0.08)] p-3 text-xs text-[var(--pink)]">
                {job.error_message}
              </div>
            )}
          </section>

          {job.status === "awaiting_track_selection" && (
            <section className="ng-panel space-y-5 p-6">
              <div>
                <h2 className="font-display flex items-center gap-2 text-lg font-bold text-[var(--ink)]">
                  <UserCheck className="h-5 w-5 text-[var(--lime)]" />
                  Select Your Target Player Track ID
                </h2>
                <p className="mt-1 text-xs text-[var(--muted)]">
                  Inspect annotated frames and torso crops below, click the matching Track ID, and launch full tracking + 3 ML Models.
                </p>
              </div>

              {job.preview_frames.length > 0 && (
                <div className="grid gap-3 md:grid-cols-3">
                  {job.preview_frames.map((u, idx) => (
                    <div key={idx} className="overflow-hidden rounded-xl border border-[var(--line)]">
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img src={assetUrl(u)} alt={`Preview ${idx + 1}`} className="h-auto w-full object-cover" />
                    </div>
                  ))}
                </div>
              )}

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-6">
                {job.track_candidates.map((cand) => {
                  const selected = selectedTrackId === cand.track_id;
                  return (
                    <button
                      key={cand.track_id}
                      type="button"
                      onClick={() => setSelectedTrackId(cand.track_id)}
                      className={`flex flex-col items-center rounded-2xl border p-3 text-center transition ${
                        selected ? "border-[var(--lime)] bg-[rgba(200,255,77,0.08)]" : "border-[var(--line)] bg-[var(--panel-2)]"
                      }`}
                    >
                      {cand.crop_image_url ? (
                        // eslint-disable-next-line @next/next/no-img-element
                        <img src={assetUrl(cand.crop_image_url)} alt={`Track ${cand.track_id}`} className="h-24 w-20 rounded-xl object-cover" />
                      ) : (
                        <div className="flex h-24 w-20 items-center justify-center rounded-xl bg-[var(--panel)] text-xs text-[var(--faint)]">No crop</div>
                      )}
                      <div className="mt-2 flex items-center gap-1.5 text-xs font-bold text-[var(--ink)]">
                        {cand.team_colour_hex && <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: cand.team_colour_hex }} />}
                        Track #{cand.track_id}
                      </div>
                      <span className="text-[10px] text-[var(--faint)]">{cand.role_hint} · {cand.frames_visible}f</span>
                    </button>
                  );
                })}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--line)] pt-4">
                <label className="flex cursor-pointer items-center gap-2 text-xs text-[var(--muted)]">
                  <input type="checkbox" checked={useVlm} onChange={(e) => setUseVlm(e.target.checked)} className="accent-[var(--lime)]" />
                  <span>Refine ball-proximity windows with AI VLM (optional)</span>
                </label>

                <button
                  type="button"
                  disabled={selectedTrackId === null || submitting}
                  onClick={confirmTrack}
                  className="ng-cta inline-flex items-center gap-2 rounded-full px-6 py-2.5 text-xs disabled:opacity-50"
                >
                  {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : <PlayCircle className="h-4 w-4" />}
                  Run Full CV + 3 ML Models on Track #{selectedTrackId}
                </button>
              </div>
            </section>
          )}

          {job.status === "completed" && report && (
            <div className="space-y-8">
              <section className="grid gap-6 lg:grid-cols-12">
                <div className="ng-panel p-5 lg:col-span-6 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h2 className="font-display flex items-center gap-2 text-base font-bold text-[var(--ink)]">
                      <Film className="h-4 w-4 text-[var(--lime)]" />
                      {videoView === "side_by_side"
                        ? "Side-by-Side Broadcast + 2D Tactical"
                        : videoView === "tactical_2d"
                        ? "2D Tactical Pitch Replay"
                        : "Tracked H.264 Overlay Video"}
                    </h2>
                    <div className="flex flex-wrap items-center gap-1.5">
                      {report.overlay_video_url && (
                        <button
                          type="button"
                          onClick={() => setVideoView("overlay")}
                          className={`rounded-full px-2.5 py-0.5 text-[10px] font-bold transition ${
                            videoView === "overlay"
                              ? "bg-[var(--lime)] text-[#070a12]"
                              : "border border-[var(--line)] bg-[var(--panel-2)] text-[var(--muted)] hover:text-[var(--ink)]"
                          }`}
                        >
                          Broadcast
                        </button>
                      )}
                      {report.tactical_2d_video_url && (
                        <button
                          type="button"
                          onClick={() => setVideoView("tactical_2d")}
                          className={`rounded-full px-2.5 py-0.5 text-[10px] font-bold transition ${
                            videoView === "tactical_2d"
                              ? "bg-[var(--cyan)] text-[#070a12]"
                              : "border border-[var(--line)] bg-[var(--panel-2)] text-[var(--muted)] hover:text-[var(--ink)]"
                          }`}
                        >
                          2D Tactical
                        </button>
                      )}
                      {report.side_by_side_video_url && (
                        <button
                          type="button"
                          onClick={() => setVideoView("side_by_side")}
                          className={`rounded-full px-2.5 py-0.5 text-[10px] font-bold transition ${
                            videoView === "side_by_side"
                              ? "bg-[var(--violet)] text-white"
                              : "border border-[var(--line)] bg-[var(--panel-2)] text-[var(--muted)] hover:text-[var(--ink)]"
                          }`}
                        >
                          Side-by-Side
                        </button>
                      )}
                    </div>
                  </div>
                  {(() => {
                    const activeSrc =
                      videoView === "side_by_side" && report.side_by_side_video_url
                        ? report.side_by_side_video_url
                        : videoView === "tactical_2d" && report.tactical_2d_video_url
                        ? report.tactical_2d_video_url
                        : report.overlay_video_url || report.tactical_2d_video_url;
                    return activeSrc ? (
                      <video
                        key={activeSrc}
                        controls
                        preload="metadata"
                        src={assetUrl(activeSrc)}
                        className="w-full rounded-xl border border-[var(--line)] bg-black"
                      />
                    ) : (
                      <div className="flex h-56 items-center justify-center rounded-xl border border-dashed border-[var(--line)] text-xs text-[var(--faint)]">
                        Overlay unavailable
                      </div>
                    );
                  })()}

                  {report.tactical_summary && report.tactical_summary.tactical_2d_generated && (
                    <div className="rounded-xl border border-[var(--line)] bg-[var(--panel-2)] p-3.5 space-y-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                        <span className="font-bold text-[var(--ink)]">2D Tactical Layers (Voronoi · Def Lines · Shape · Trails · Sprints)</span>
                        <span className="text-[var(--faint)] tabular-nums">{report.tactical_summary.frames_rendered} frames</span>
                      </div>
                      {report.tactical_summary.home_space_control_pct !== null && report.tactical_summary.away_space_control_pct !== null && (
                        <div className="space-y-1">
                          <div className="flex justify-between text-[11px] font-semibold tabular-nums">
                            <span className="text-[var(--cyan)]">Home Space {report.tactical_summary.home_space_control_pct.toFixed(1)}%</span>
                            <span className="text-[var(--pink)]">Away Space {report.tactical_summary.away_space_control_pct.toFixed(1)}%</span>
                          </div>
                          <div className="flex h-2 w-full overflow-hidden rounded-full bg-[var(--panel)]">
                            <div className="bg-[var(--cyan)]" style={{ width: `${report.tactical_summary.home_space_control_pct}%` }} />
                            <div className="bg-[var(--pink)]" style={{ width: `${report.tactical_summary.away_space_control_pct}%` }} />
                          </div>
                        </div>
                      )}
                      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 text-[11px] tabular-nums">
                        <div className="rounded-lg bg-[var(--panel)] px-2.5 py-1.5">
                          <span className="block text-[9.5px] text-[var(--faint)]">Home Def Line</span>
                          <strong className="text-[var(--cyan)]">
                            {report.tactical_summary.home_defensive_line_m !== null ? `${report.tactical_summary.home_defensive_line_m.toFixed(1)}m` : "N/A"}
                          </strong>
                        </div>
                        <div className="rounded-lg bg-[var(--panel)] px-2.5 py-1.5">
                          <span className="block text-[9.5px] text-[var(--faint)]">Away Def Line</span>
                          <strong className="text-[var(--pink)]">
                            {report.tactical_summary.away_defensive_line_m !== null ? `${report.tactical_summary.away_defensive_line_m.toFixed(1)}m` : "N/A"}
                          </strong>
                        </div>
                        <div className="rounded-lg bg-[var(--panel)] px-2.5 py-1.5">
                          <span className="block text-[9.5px] text-[var(--faint)]">Home Shape (L×W)</span>
                          <strong className="text-[var(--ink)]">
                            {report.tactical_summary.home_shape_length_m !== null && report.tactical_summary.home_shape_width_m !== null
                              ? `${report.tactical_summary.home_shape_length_m.toFixed(0)}×${report.tactical_summary.home_shape_width_m.toFixed(0)}m`
                              : "N/A"}
                          </strong>
                        </div>
                        <div className="rounded-lg bg-[var(--panel)] px-2.5 py-1.5">
                          <span className="block text-[9.5px] text-[var(--faint)]">Convex Hull Area</span>
                          <strong className="text-[var(--lime)]">
                            {report.tactical_summary.home_hull_area_m2 !== null ? `${report.tactical_summary.home_hull_area_m2.toFixed(0)} m²` : "N/A"}
                          </strong>
                        </div>
                      </div>
                    </div>
                  )}
                </div>

                <div className="ng-panel p-5 lg:col-span-6">
                  <h2 className="font-display mb-3 flex items-center gap-2 text-base font-bold text-[var(--ink)]">
                    <Activity className="h-4 w-4 text-[var(--cyan)]" /> Physical Telemetry &amp; 2D Pitch Radar
                  </h2>
                  <div className="mb-4 grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-6 text-xs">
                    <div className="ng-panel-sm p-2.5">
                      <span className="block text-[10px] text-[var(--faint)]">Active Mins</span>
                      <strong className="text-[var(--ink)] tabular-nums">{report.telemetry.active_minutes.toFixed(2)}m</strong>
                    </div>
                    <div className="ng-panel-sm p-2.5">
                      <span className="block text-[10px] text-[var(--faint)]">Target Locked</span>
                      <strong className="text-[var(--lime)] tabular-nums">
                        {report.telemetry.target_visibility_pct != null ? `${report.telemetry.target_visibility_pct.toFixed(1)}%` : `${report.telemetry.usable_frame_coverage_pct.toFixed(1)}%`}
                      </strong>
                    </div>
                    <div className="ng-panel-sm p-2.5">
                      <span className="block text-[10px] text-[var(--faint)]">Pitch Calib</span>
                      <strong className="text-[var(--cyan)] tabular-nums">
                        {report.telemetry.calibration_valid_pct != null ? `${report.telemetry.calibration_valid_pct.toFixed(1)}%` : (report.telemetry.calibrated_pitch_metres ? "100%" : "0%")}
                      </strong>
                    </div>
                    <div className="ng-panel-sm p-2.5">
                      <span className="block text-[10px] text-[var(--faint)]">Top Speed</span>
                      <strong className="text-[var(--lime)] tabular-nums">{report.telemetry.top_speed_kmh !== null ? `${report.telemetry.top_speed_kmh.toFixed(1)} km/h` : "N/A"}</strong>
                    </div>
                    <div className="ng-panel-sm p-2.5">
                      <span className="block text-[10px] text-[var(--faint)]">Dist / 90</span>
                      <strong className="text-[var(--ink)] tabular-nums">{report.telemetry.distance_per90_km !== null ? `${report.telemetry.distance_per90_km.toFixed(1)} km` : "N/A"}</strong>
                    </div>
                    <div className="ng-panel-sm p-2.5">
                      <span className="block text-[10px] text-[var(--faint)]">Sprints / 90</span>
                      <strong className="text-[var(--ink)] tabular-nums">{report.telemetry.sprint_count_per90 !== null ? report.telemetry.sprint_count_per90.toFixed(1) : "N/A"}</strong>
                    </div>
                  </div>
                  <PitchHeatmap telemetry={report.telemetry} playerName={job.player_name} trackId={job.selected_track_id} />
                </div>
              </section>

              {report.tactical_summary && (report.tactical_summary.attack_map_url || (report.tactical_summary.pass_chains && report.tactical_summary.pass_chains.length > 0)) && (
                <section className="ng-panel p-5 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h2 className="font-display flex items-center gap-2 text-base font-bold text-[var(--ink)]">
                      <Film className="h-4 w-4 text-[var(--lime)]" /> Attack Buildup &amp; Pass Chains ({report.tactical_summary.pass_chains_count ?? report.tactical_summary.pass_chains?.length ?? 0} Sequences · Longest: {report.tactical_summary.longest_pass_chain ?? 0} Passes)
                    </h2>
                    {report.tactical_summary.attack_map_url && (
                      <a
                        href={assetUrl(report.tactical_summary.attack_map_url)}
                        download={`attack_map_${job.job_id}.png`}
                        className="rounded-full border border-[var(--line)] bg-[var(--panel-2)] px-3 py-1 text-[10.5px] font-bold text-[var(--lime)] transition hover:border-[var(--lime)]"
                      >
                        Download Attack Map PNG
                      </a>
                    )}
                  </div>
                  <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
                    {report.tactical_summary.attack_map_url && (
                      <div className="lg:col-span-7">
                        <img
                          src={assetUrl(report.tactical_summary.attack_map_url)}
                          alt="Attack buildup pass chain map"
                          className="w-full rounded-xl border border-[var(--line)] bg-[#0b1318]"
                        />
                      </div>
                    )}
                    <div className={`${report.tactical_summary.attack_map_url ? "lg:col-span-5" : "lg:col-span-12"} space-y-2.5 max-h-[520px] overflow-y-auto pr-1`}>
                      {(report.tactical_summary.pass_chains ?? []).map((chain) => {
                        const isHome = chain.team === "home";
                        const passSteps = chain.segments.filter((s) => s.type === "pass" || s.type === "shot");
                        return (
                          <div key={chain.chain_id} className="ng-panel-sm p-3.5 space-y-2">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <div className="flex items-center gap-2">
                                <span
                                  className={`rounded-full px-2 py-0.5 text-[9.5px] font-bold uppercase ${
                                    isHome ? "bg-[rgba(56,189,248,0.16)] text-[var(--cyan)]" : "bg-[rgba(244,63,94,0.16)] text-[var(--pink)]"
                                  }`}
                                >
                                  #{chain.chain_id} · {chain.team}
                                </span>
                                <span className="text-xs font-bold text-[var(--ink)] tabular-nums">
                                  {chain.passes_count} {chain.passes_count === 1 ? "pass" : "passes"} · {chain.total_distance_m.toFixed(1)} m
                                </span>
                              </div>
                              <span
                                className={`rounded px-1.5 py-0.5 text-[9.5px] font-semibold uppercase ${
                                  chain.ended_by === "shot"
                                    ? "bg-[rgba(200,255,77,0.16)] text-[var(--lime)]"
                                    : "bg-[var(--panel)] text-[var(--faint)]"
                                }`}
                              >
                                {chain.ended_by.replace(/_/g, " ")}
                              </span>
                            </div>
                            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[10.5px] text-[var(--muted)] tabular-nums">
                              <span>{chain.start_sec.toFixed(1)}s – {chain.end_sec.toFixed(1)}s</span>
                              <span className={chain.progressive_distance_m >= 0 ? "text-[var(--lime)]" : "text-[var(--pink)]"}>
                                Progressive: {chain.progressive_distance_m >= 0 ? "+" : ""}{chain.progressive_distance_m.toFixed(1)} m
                              </span>
                            </div>
                            {passSteps.length > 0 && (
                              <div className="flex flex-wrap gap-1.5 pt-0.5">
                                {passSteps.map((s, idx) => (
                                  <span
                                    key={idx}
                                    className={`rounded-md px-2 py-0.5 text-[10px] font-semibold tabular-nums ${
                                      s.type === "shot"
                                        ? "border border-[var(--pink)] text-[var(--pink)]"
                                        : "border border-[var(--line)] bg-[var(--panel)] text-[var(--ink)]"
                                    }`}
                                  >
                                    {s.type === "shot" ? "Shot" : `P${s.seq ?? idx + 1}`}: {s.length_m.toFixed(0)}m
                                  </span>
                                ))}
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </section>
              )}

              {report.tactical_summary && (report.tactical_summary.pass_network_url || (report.tactical_summary.all_players_stats && report.tactical_summary.all_players_stats.length > 0)) && (
                <section className="ng-panel p-5 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h2 className="font-display flex items-center gap-2 text-base font-bold text-[var(--ink)]">
                      <Activity className="h-4 w-4 text-[var(--cyan)]" /> Pass Network, Expected Threat (xT) &amp; All-22 Match Telemetry
                    </h2>
                    {report.tactical_summary.pass_network_url && (
                      <a
                        href={assetUrl(report.tactical_summary.pass_network_url)}
                        download={`pass_network_${job.job_id}.png`}
                        className="rounded-full border border-[var(--line)] bg-[var(--panel-2)] px-3 py-1 text-[10.5px] font-bold text-[var(--cyan)] transition hover:border-[var(--cyan)]"
                      >
                        Download Pass Network PNG
                      </a>
                    )}
                  </div>

                  <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 text-xs tabular-nums">
                    <div className="ng-panel-sm px-3 py-2">
                      <span className="block text-[10px] text-[var(--faint)]">Home xT Generated</span>
                      <strong className="text-sm text-[var(--cyan)]">
                        {report.tactical_summary.home_xt != null ? `+${report.tactical_summary.home_xt.toFixed(3)}` : "0.000"}
                      </strong>
                    </div>
                    <div className="ng-panel-sm px-3 py-2">
                      <span className="block text-[10px] text-[var(--faint)]">Away xT Generated</span>
                      <strong className="text-sm text-[var(--pink)]">
                        {report.tactical_summary.away_xt != null ? `+${report.tactical_summary.away_xt.toFixed(3)}` : "0.000"}
                      </strong>
                    </div>
                    <div className="ng-panel-sm px-3 py-2">
                      <span className="block text-[10px] text-[var(--faint)]">Progressive Passes</span>
                      <strong className="text-sm text-[var(--lime)]">{report.tactical_summary.progressive_passes_total ?? 0}</strong>
                    </div>
                    <div className="ng-panel-sm px-3 py-2">
                      <span className="block text-[10px] text-[var(--faint)]">Progressive Carries</span>
                      <strong className="text-sm text-[var(--ink)]">{report.tactical_summary.progressive_carries_total ?? 0}</strong>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
                    {report.tactical_summary.pass_network_url && (
                      <div className="lg:col-span-6">
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img
                          src={assetUrl(report.tactical_summary.pass_network_url)}
                          alt="Pass network and Expected Threat map"
                          className="w-full rounded-xl border border-[var(--line)] bg-[#0b1318]"
                        />
                      </div>
                    )}
                    <div className={`${report.tactical_summary.pass_network_url ? "lg:col-span-6" : "lg:col-span-12"} overflow-x-auto max-h-[460px] overflow-y-auto rounded-xl border border-[var(--line)]`}>
                      <table className="w-full text-left text-[11px] tabular-nums">
                        <thead className="sticky top-0 bg-[var(--panel-2)] text-[10px] uppercase text-[var(--faint)]">
                          <tr>
                            <th className="px-2.5 py-2">Player</th>
                            <th className="px-2 py-2">Team</th>
                            <th className="px-2 py-2">Dist (m)</th>
                            <th className="px-2 py-2">Top km/h</th>
                            <th className="px-2 py-2">Sprints</th>
                            <th className="px-2 py-2">Touches</th>
                            <th className="px-2 py-2">Pass</th>
                            <th className="px-2 py-2">Prog P</th>
                            <th className="px-2 py-2">Carries</th>
                            <th className="px-2.5 py-2 text-right">xT</th>
                          </tr>
                        </thead>
                        <tbody>
                          {(report.tactical_summary.all_players_stats ?? []).slice(0, 22).map((pl) => (
                            <tr
                              key={pl.track_id}
                              className={`border-t border-[var(--line)] ${
                                pl.is_target ? "bg-[rgba(200,255,77,0.10)] font-bold text-[var(--lime)]" : "text-[var(--ink)]"
                              }`}
                            >
                              <td className="px-2.5 py-1.5 whitespace-nowrap">
                                {pl.jersey_number != null ? `#${pl.jersey_number}` : `ID ${pl.track_id}`}
                                {pl.is_target ? " ★" : ""}
                              </td>
                              <td className="px-2 py-1.5 uppercase text-[10px]">
                                <span className={pl.team === "home" ? "text-[var(--cyan)]" : "text-[var(--pink)]"}>{pl.team}</span>
                              </td>
                              <td className="px-2 py-1.5">{pl.distance_m.toFixed(1)}</td>
                              <td className="px-2 py-1.5">{pl.top_speed_kmh.toFixed(1)}</td>
                              <td className="px-2 py-1.5">{pl.sprints}</td>
                              <td className="px-2 py-1.5">{pl.touches}</td>
                              <td className="px-2 py-1.5">{pl.passes_completed}</td>
                              <td className="px-2 py-1.5">{pl.progressive_passes}</td>
                              <td className="px-2 py-1.5">{pl.carries}</td>
                              <td className="px-2.5 py-1.5 text-right">{pl.xt_generated >= 0 ? `+${pl.xt_generated.toFixed(3)}` : pl.xt_generated.toFixed(3)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </section>
              )}

              <section className="ng-panel p-5 space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="font-display flex items-center gap-2 text-base font-bold text-[var(--ink)]">
                    <Sparkles className="h-4 w-4 text-[var(--lime)]" /> Full Player Event Breakdown &amp; Evidence ({report.event_evidence.length} Windows)
                  </h2>
                  <span className="text-[11px] text-[var(--faint)]">
                    {report.telemetry.calibrated_pitch_metres ? "Calibrated metric tracking active" : "Pixel heuristic mode"} · Goals/Fouls/Cards refine further when VLM is enabled
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 lg:grid-cols-6">
                  {[
                    ["Minutes Active", Number(report.raw_event_counts.minutes_played ?? 0).toFixed(2)],
                    ["Passes Total", report.raw_event_counts.passes_total ?? 0],
                    ["Key Passes", report.raw_event_counts.passes_key ?? 0],
                    ["Shots Total", report.raw_event_counts.shots_total ?? 0],
                    ["Shots On Target", report.raw_event_counts.shots_on ?? 0],
                    ["Goals / Assists", `${report.raw_event_counts.goals_total ?? 0} / ${report.raw_event_counts.goals_assists ?? 0}`],
                    ["Dribbles (Won/Att)", `${report.raw_event_counts.dribbles_success ?? 0}/${report.raw_event_counts.dribbles_attempts ?? 0}`],
                    ["Tackles", report.raw_event_counts.tackles_total ?? 0],
                    ["Interceptions / Blocks", `${report.raw_event_counts.tackles_interceptions ?? 0} / ${report.raw_event_counts.tackles_blocks ?? 0}`],
                    ["Duels (Won/Total)", `${report.raw_event_counts.duels_won ?? 0}/${report.raw_event_counts.duels_total ?? 0}`],
                    ["Fouls (Drn/Com)", `${report.raw_event_counts.fouls_drawn ?? 0}/${report.raw_event_counts.fouls_committed ?? 0}`],
                    ["Cards (Y/R)", `${report.raw_event_counts.cards_yellow ?? 0}/${report.raw_event_counts.cards_red ?? 0}`],
                    ["Team Passes Context", report.raw_event_counts.team_passes ?? 0],
                    ["Team Shots Context", report.raw_event_counts.team_shots ?? 0],
                    ["Top Speed (km/h)", Number(report.raw_event_counts.top_speed_kmh ?? 0).toFixed(1)],
                    ["Distance / 90 (km)", Number(report.raw_event_counts.distance_per90_km ?? 0).toFixed(1)],
                    ["Sprints / 90", Number(report.raw_event_counts.sprint_count_per90 ?? 0).toFixed(1)],
                  ].map(([label, val]) => {
                    const num = typeof val === "string" && val.includes("/") ? val.split("/").reduce((s, x) => s + Number(x), 0) : Number(val);
                    const active = num > 0;
                    return (
                      <div key={String(label)} className="ng-panel-sm px-3 py-2">
                        <span className="block text-[10px] text-[var(--faint)]">{label}</span>
                        <strong className={`text-sm tabular-nums ${active ? "text-[var(--lime)]" : "text-[var(--muted)]"}`}>
                          {val}
                        </strong>
                      </div>
                    );
                  })}
                </div>

                {report.event_evidence.length > 0 && (
                  <div className="space-y-2 border-t border-[var(--line)] pt-4">
                    <div className="text-xs font-semibold text-[var(--muted)]">Ball-Proximity Timeline Windows</div>
                    <div className="grid gap-2 md:grid-cols-2">
                      {report.event_evidence.map((ev) => (
                        <div key={ev.event_id} className="ng-panel-sm flex items-center justify-between gap-3 px-3 py-2 text-xs">
                          <div>
                            <div className="font-semibold text-[var(--ink)]">
                              {ev.start_sec.toFixed(1)}s – {ev.end_sec.toFixed(1)}s
                              <span className="ml-2 text-[10px] font-normal text-[var(--faint)]">frame #{ev.trigger_frame ?? "?"}</span>
                            </div>
                            <div className="text-[11px] text-[var(--muted)]">{ev.note}</div>
                          </div>
                          <div className="shrink-0 text-right">
                            {ev.min_distance_m !== null && (
                              <span className="block font-bold text-[var(--cyan)] tabular-nums">{ev.min_distance_m.toFixed(2)}m</span>
                            )}
                            <span className="text-[10px] uppercase text-[var(--faint)]">{ev.source.replace("heuristic_", "")}</span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </section>

              <NewGalacticosReport report={report.scouting_report} />
            </div>
          )}
        </>
      )}
    </div>
  );
}
