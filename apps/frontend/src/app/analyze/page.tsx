"use client";

import React, { Suspense, useEffect, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { ArrowRight, CheckCircle2, Cpu, FileVideo, FlaskConical, FolderOpen, Gauge, HardDrive, Loader2, MemoryStick, Sparkles, Trophy, UploadCloud, Video } from "lucide-react";
import {
  assetUrl,
  getHardwareProfile,
  getSampleVideoPresets,
  importOpenTracking,
  listVideoJobs,
  runVideoAbBenchmarkPath,
  runVideoAbBenchmarkUpload,
  startVideoPathAnalysis,
  startVideoUploadAnalysis,
  updateHardwareProfile,
} from "@/lib/api";
import { loadJsonPref, saveJsonPref } from "@/lib/cookies";
import type { DetectorBackend, HardwareProfileMode, HardwareProfileStatusResponse, OpenTrackingSource, PositionML, SamplePreset, VideoAbBenchmarkResponse, VideoJobStatus } from "@/types/scouting";

function AnalyzeContent() {
  const router = useRouter();
  const sp = useSearchParams();

  const [mode, setMode] = useState<"upload" | "path">("path");
  const [presets, setPresets] = useState<SamplePreset[]>([]);
  const [jobs, setJobs] = useState<VideoJobStatus[]>([]);

  const [file, setFile] = useState<File | null>(null);
  const [videoPath, setVideoPath] = useState("");
  const [calibrationPath, setCalibrationPath] = useState("");
  const [playerName, setPlayerName] = useState(sp.get("player") || "Scouted Trial Player");
  const [positionGroup, setPositionGroup] = useState<PositionML>("MID");
  const [playerAge, setPlayerAge] = useState("21");
  const [heightCm, setHeightCm] = useState("179");
  const [weightKg, setWeightKg] = useState("73");
  const [leaguePower, setLeaguePower] = useState("75.0");
  const [useVlm, setUseVlm] = useState(false);

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [hwStatus, setHwStatus] = useState<HardwareProfileStatusResponse | null>(null);
  const [savingHw, setSavingHw] = useState(false);
  const [abLoading, setAbLoading] = useState(false);
  const [abError, setAbError] = useState<string | null>(null);
  const [abResult, setAbResult] = useState<VideoAbBenchmarkResponse | null>(null);
  const [abFrameIdx, setAbFrameIdx] = useState(0);
  const [openLoading, setOpenLoading] = useState<OpenTrackingSource | null>(null);
  const [openError, setOpenError] = useState<string | null>(null);
  const [prefsHydrated, setPrefsHydrated] = useState(false);

  useEffect(() => {
    const saved = loadJsonPref<{
      mode?: "upload" | "path";
      playerName?: string;
      positionGroup?: PositionML;
      playerAge?: string;
      heightCm?: string;
      weightKg?: string;
      leaguePower?: string;
      useVlm?: boolean;
    }>("video_analyze_form", {});
    if (saved.mode === "upload" || saved.mode === "path") setMode(saved.mode);
    if (!sp.get("player") && saved.playerName) setPlayerName(saved.playerName);
    if (saved.positionGroup) setPositionGroup(saved.positionGroup);
    if (saved.playerAge) setPlayerAge(saved.playerAge);
    if (saved.heightCm) setHeightCm(saved.heightCm);
    if (saved.weightKg) setWeightKg(saved.weightKg);
    if (saved.leaguePower) setLeaguePower(saved.leaguePower);
    if (typeof saved.useVlm === "boolean") setUseVlm(saved.useVlm);
    setPrefsHydrated(true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!prefsHydrated) return;
    saveJsonPref("video_analyze_form", {
      mode,
      playerName,
      positionGroup,
      playerAge,
      heightCm,
      weightKg,
      leaguePower,
      useVlm,
    });
  }, [prefsHydrated, mode, playerName, positionGroup, playerAge, heightCm, weightKg, leaguePower, useVlm]);

  useEffect(() => {
    getHardwareProfile().then(setHwStatus).catch(() => {});
  }, []);

  async function handleOpenTrackingImport(source: OpenTrackingSource, matchId = 1, endS = 12) {
    setOpenLoading(source);
    setOpenError(null);
    try {
      const job = await importOpenTracking({
        source,
        match_id: matchId,
        start_s: 0,
        end_s: endS,
        player_name: source === "offline_demo" ? "Tactical Demo Midfielder #6" : `${source.toUpperCase()} Open Player`,
        position_group: positionGroup,
        player_age: Number(playerAge) || 22,
        height_cm: Number(heightCm) || 180,
        weight_kg: Number(weightKg) || 74,
        league_power_rating: Number(leaguePower) || 85,
      });
      router.push(`/analyses/${job.job_id}`);
    } catch (err) {
      setOpenError(err instanceof Error ? err.message : "Open tracking import failed.");
    } finally {
      setOpenLoading(null);
    }
  }

  async function pickHwMode(nextMode: HardwareProfileMode) {
    setSavingHw(true);
    try {
      const updated = await updateHardwareProfile({ profile_mode: nextMode });
      setHwStatus(updated);
    } finally {
      setSavingHw(false);
    }
  }

  async function pickDetector(nextDet: DetectorBackend) {
    setSavingHw(true);
    try {
      const updated = await updateHardwareProfile({ detector_backend: nextDet });
      setHwStatus(updated);
    } finally {
      setSavingHw(false);
    }
  }

  async function handleRunAbBenchmark() {
    setAbError(null);
    setAbLoading(true);
    try {
      let res: VideoAbBenchmarkResponse;
      if (mode === "upload") {
        if (!file) {
          setAbError("Select or drop a video clip above first to run A/B Detection Benchmark.");
          setAbLoading(false);
          return;
        }
        res = await runVideoAbBenchmarkUpload(file, 10);
      } else {
        if (!videoPath.trim()) {
          setAbError("Enter a local video path (or pick a preset clip) above first.");
          setAbLoading(false);
          return;
        }
        res = await runVideoAbBenchmarkPath({ video_path: videoPath.trim(), n_samples: 10 });
      }
      setAbResult(res);
      setAbFrameIdx(0);
    } catch (err) {
      setAbError(err instanceof Error ? err.message : "A/B Benchmark failed.");
    } finally {
      setAbLoading(false);
    }
  }

  useEffect(() => {
    getSampleVideoPresets()
      .then((res) => {
        setPresets(res.presets);
        if (res.presets.length > 0 && !videoPath) {
          const first = res.presets[0];
          setVideoPath(first.video_path);
          setCalibrationPath(first.calibration_path ?? "");
        }
      })
      .catch(() => {});
    listVideoJobs().then(setJobs).catch(() => {});
  }, [videoPath]);

  function applyPreset(preset: SamplePreset) {
    setMode("path");
    setVideoPath(preset.video_path);
    setCalibrationPath(preset.calibration_path ?? "");
    if (!sp.get("player")) setPlayerName(preset.default_player_name);
    setPositionGroup(preset.default_position_group);
    setPlayerAge(String(preset.default_age));
    setHeightCm(String(preset.default_height_cm));
    setWeightKg(String(preset.default_weight_kg));
    setLeaguePower(String(preset.default_league_power_rating));
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    if (!playerName.trim()) {
      setError("Enter target player name.");
      return;
    }
    setSubmitting(true);
    try {
      let created: VideoJobStatus;
      if (mode === "upload") {
        if (!file) {
          setError("Choose a match clip (.mp4, .mov, .mkv, .avi).");
          setSubmitting(false);
          return;
        }
        const fd = new FormData();
        fd.append("file", file);
        fd.append("player_name", playerName.trim());
        fd.append("position_group", positionGroup);
        fd.append("player_age", playerAge);
        fd.append("height_cm", heightCm);
        fd.append("weight_kg", weightKg);
        fd.append("league_power_rating", leaguePower);
        fd.append("use_vlm", String(useVlm));
        created = await startVideoUploadAnalysis(fd);
      } else {
        if (!videoPath.trim()) {
          setError("Provide a valid local server video path.");
          setSubmitting(false);
          return;
        }
        created = await startVideoPathAnalysis({
          video_path: videoPath.trim(),
          calibration_path: calibrationPath.trim() || null,
          player_name: playerName.trim(),
          position_group: positionGroup,
          player_age: Number(playerAge),
          height_cm: Number(heightCm),
          weight_kg: Number(weightKg),
          league_power_rating: Number(leaguePower),
          use_vlm: useVlm,
        });
      }
      router.push(`/analyses/${created.job_id}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to queue CV job.");
      setSubmitting(false);
    }
  }

  return (
    <div className="space-y-8 pb-20">
      <div>
        <span className="text-[10.5px] font-bold uppercase tracking-[0.18em] text-[var(--lime)]">
          RF-DETR Nano + ByteTrack + 41-Column ML Bridge
        </span>
        <h1 className="font-display mt-1 flex items-center gap-2.5 text-2xl font-bold text-[var(--ink)] sm:text-3xl">
          <Video className="h-6 w-6 text-[var(--lime)]" />
          New Galácticos CV Video Studio
        </h1>
        <p className="mt-1 text-xs text-[var(--muted)]">
          Stage 1 scans preview tracks and saves player portraits so you visually confirm your Track ID before running full GPU inference + all 3 ML models.
        </p>
      </div>

      {/* Live Hardware & Performance Profile Controller (GPU · RAM · CPU · SSD) */}
      {hwStatus && (
        <section className="ng-panel p-5">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-[rgba(63,216,255,0.12)] text-[var(--cyan)]">
                <Gauge className="h-5 w-5" />
              </span>
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="font-display text-sm font-bold text-[var(--ink)]">
                    Hardware Performance Profile
                  </h2>
                  <span className="rounded-full bg-[rgba(200,255,77,0.14)] px-2.5 py-0.5 text-[10px] font-bold uppercase text-[var(--lime)]">
                    Active: {hwStatus.resolved_tier}
                  </span>
                  <span className="rounded-full border border-[rgba(139,123,255,0.35)] bg-[rgba(139,123,255,0.1)] px-2 py-0.5 text-[10px] font-bold text-[var(--violet)]">
                    3-Layer Re-ID Lock ON
                  </span>
                </div>
                <p className="mt-0.5 text-[11.5px] text-[var(--muted)]">{hwStatus.tier_reason}</p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {/* Live Detector Switch: RF-DETR Nano vs YOLO Football vs RF-DETR SoccerNet */}
              <div className="flex items-center rounded-full border border-[var(--line-2)] bg-[var(--panel-2)] p-1 text-xs font-bold">
                <button
                  type="button"
                  disabled={savingHw}
                  onClick={() => pickDetector("rfdetr")}
                  className={`rounded-full px-3 py-1 transition ${
                    hwStatus.detector_backend === "rfdetr"
                      ? "bg-[var(--lime)] text-[#080b12]"
                      : "text-[var(--muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  RF-DETR
                </button>
                <button
                  type="button"
                  disabled={savingHw}
                  onClick={() => pickDetector("yolo")}
                  className={`rounded-full px-3 py-1 transition ${
                    hwStatus.detector_backend === "yolo"
                      ? "bg-[var(--cyan)] text-[#080b12]"
                      : "text-[var(--muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  YOLO (Football)
                </button>
                <button
                  type="button"
                  disabled={savingHw}
                  onClick={() => pickDetector("rfdetr_soccernet")}
                  className={`rounded-full px-3 py-1 transition ${
                    hwStatus.detector_backend === "rfdetr_soccernet"
                      ? "bg-[var(--violet)] text-white"
                      : "text-[var(--muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  SoccerNet DETR
                </button>
              </div>

              <div className="flex items-center rounded-full border border-[var(--line-2)] bg-[var(--panel-2)] p-1 text-xs font-bold">
                {(["auto", "low", "medium", "high"] as HardwareProfileMode[]).map((m) => {
                  const active = hwStatus.profile_mode === m;
                  return (
                    <button
                      key={m}
                      type="button"
                      disabled={savingHw}
                      onClick={() => pickHwMode(m)}
                      className={`rounded-full px-3.5 py-1 uppercase transition ${
                        active
                          ? m === "high"
                            ? "bg-[var(--lime)] text-[#080b12]"
                            : m === "medium"
                              ? "bg-[var(--cyan)] text-[#080b12]"
                              : m === "low"
                                ? "bg-[var(--violet)] text-white"
                                : "bg-[var(--ink)] text-[var(--bg)]"
                          : "text-[var(--muted)] hover:text-[var(--ink)]"
                      }`}
                    >
                      {m}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          <div className="mt-4 grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4 text-xs">
            <div className="ng-panel-sm flex items-center gap-2.5 p-3">
              <Sparkles className="h-4 w-4 shrink-0 text-[var(--lime)]" />
              <div className="min-w-0">
                <div className="text-[10px] font-semibold uppercase text-[var(--faint)]">GPU · VRAM</div>
                <div className="truncate font-bold text-[var(--ink)]">
                  {hwStatus.hardware.gpu.device_name || "CPU Only"}
                </div>
                <div className="text-[10.5px] text-[var(--muted)] tabular-nums">
                  {hwStatus.hardware.gpu.vram_total_gb} GB VRAM · Est. {hwStatus.cv_plan.estimated_vram_gb} GB
                </div>
              </div>
            </div>

            <div className="ng-panel-sm flex items-center gap-2.5 p-3">
              <MemoryStick className="h-4 w-4 shrink-0 text-[var(--cyan)]" />
              <div className="min-w-0">
                <div className="text-[10px] font-semibold uppercase text-[var(--faint)]">RAM · Chunk Buffer</div>
                <div className="font-bold text-[var(--ink)] tabular-nums">
                  {hwStatus.hardware.ram.available_gb} / {hwStatus.hardware.ram.total_gb} GB Free
                </div>
                <div className="text-[10.5px] text-[var(--muted)] tabular-nums">
                  ~{hwStatus.cv_plan.estimated_ram_chunk_gb} GB/chunk · ≤{hwStatus.cv_plan.work_max_width}px
                </div>
              </div>
            </div>

            <div className="ng-panel-sm flex items-center gap-2.5 p-3">
              <Cpu className="h-4 w-4 shrink-0 text-[var(--violet)]" />
              <div className="min-w-0">
                <div className="text-[10px] font-semibold uppercase text-[var(--faint)]">CPU · Inference Plan</div>
                <div className="font-bold text-[var(--ink)] tabular-nums">
                  {hwStatus.cv_plan.cpu_threads} / {hwStatus.hardware.cpu.logical_cores} Threads
                </div>
                <div className="text-[10.5px] text-[var(--muted)] tabular-nums">
                  Res {hwStatus.cv_plan.resolution} · Batch {hwStatus.cv_plan.batch_size} · {hwStatus.cv_plan.target_fps_medium} FPS
                </div>
              </div>
            </div>

            <div className="ng-panel-sm flex items-center gap-2.5 p-3">
              <HardDrive className="h-4 w-4 shrink-0 text-[var(--pink)]" />
              <div className="min-w-0">
                <div className="text-[10px] font-semibold uppercase text-[var(--faint)]">SSD · Overlay Output</div>
                <div className="font-bold text-[var(--ink)] tabular-nums">
                  {hwStatus.hardware.ssd.free_gb} GB Free
                </div>
                <div className="text-[10.5px] text-[var(--muted)] tabular-nums">
                  {hwStatus.cv_plan.chunk_duration_sec}s chunks · {hwStatus.cv_plan.overlay_max_width}px CRF {hwStatus.cv_plan.overlay_crf}
                </div>
              </div>
            </div>
          </div>
        </section>
      )}

      {presets.length > 0 && (
        <section className="ng-panel border-[rgba(200,255,77,0.28)] p-4">
          <div className="flex items-center gap-2 text-xs font-bold text-[var(--lime)]">
            <Sparkles className="h-4 w-4" />
            Ready Local Match Clips Detected
          </div>
          <div className="mt-2.5 flex flex-wrap gap-2">
            {presets.map((pr, idx) => (
              <button
                key={idx}
                type="button"
                onClick={() => applyPreset(pr)}
                className="rounded-full border border-[var(--line-2)] bg-[var(--panel-2)] px-4 py-1.5 text-xs font-semibold text-[var(--ink)] hover:border-[var(--lime)]"
              >
                {pr.label}
              </button>
            ))}
          </div>
        </section>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        <form onSubmit={handleSubmit} className="ng-panel space-y-5 p-6 lg:col-span-8">
          <div className="inline-flex rounded-full border border-[var(--line)] bg-[var(--panel-2)] p-1 text-xs">
            <button
              type="button"
              onClick={() => setMode("path")}
              className={`inline-flex items-center gap-1.5 rounded-full px-4 py-1.5 font-bold ${
                mode === "path" ? "bg-[var(--lime)] text-[#080b12]" : "text-[var(--muted)]"
              }`}
            >
              <FolderOpen className="h-3.5 w-3.5" /> Local Server Path
            </button>
            <button
              type="button"
              onClick={() => setMode("upload")}
              className={`inline-flex items-center gap-1.5 rounded-full px-4 py-1.5 font-bold ${
                mode === "upload" ? "bg-[var(--lime)] text-[#080b12]" : "text-[var(--muted)]"
              }`}
            >
              <UploadCloud className="h-3.5 w-3.5" /> Upload Video File
            </button>
          </div>

          {mode === "upload" ? (
            <label className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-[var(--line-2)] bg-[var(--panel-2)] p-8 text-center hover:border-[var(--lime)]">
              <UploadCloud className="h-8 w-8 text-[var(--lime)]" />
              <span className="mt-2 text-sm font-bold text-[var(--ink)]">
                {file ? file.name : "Drop or select MP4 / MOV / MKV clip"}
              </span>
              <span className="mt-1 text-xs text-[var(--muted)]">
                {file ? `${(file.size / (1024 * 1024)).toFixed(2)} MB` : "Magic-byte verified prior to GPU queue"}
              </span>
              <input
                type="file"
                accept=".mp4,.mov,.avi,.mkv,video/*"
                className="hidden"
                onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              />
            </label>
          ) : (
            <div className="space-y-3 text-xs">
              <div>
                <label className="mb-1 block font-semibold text-[var(--muted)]">Local Video File Path *</label>
                <input
                  type="text"
                  value={videoPath}
                  onChange={(e) => setVideoPath(e.target.value)}
                  className="w-full rounded-xl border border-[var(--line-2)] bg-[var(--panel-2)] px-3.5 py-2.5 font-mono text-[var(--ink)] focus:border-[var(--lime)] focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block font-semibold text-[var(--muted)]">Optional Pitch Calibration JSON</label>
                <input
                  type="text"
                  value={calibrationPath}
                  onChange={(e) => setCalibrationPath(e.target.value)}
                  placeholder="Optional — omit for Uncalibrated Long-Clip Mode"
                  className="w-full rounded-xl border border-[var(--line-2)] bg-[var(--panel-2)] px-3.5 py-2.5 font-mono text-[var(--ink)] focus:outline-none"
                />
              </div>
            </div>
          )}

          <div className="grid gap-3 border-t border-[var(--line)] pt-4 sm:grid-cols-3 text-xs">
            <div className="sm:col-span-2">
              <label className="mb-1 block font-semibold text-[var(--muted)]">Target Player Name *</label>
              <input
                type="text"
                value={playerName}
                onChange={(e) => setPlayerName(e.target.value)}
                className="w-full rounded-xl border border-[var(--line)] bg-[var(--panel-2)] px-3 py-2 text-[var(--ink)]"
              />
            </div>
            <div>
              <label className="mb-1 block font-semibold text-[var(--muted)]">Position Group</label>
              <select
                value={positionGroup}
                onChange={(e) => setPositionGroup(e.target.value as PositionML)}
                className="w-full rounded-xl border border-[var(--line)] bg-[var(--panel-2)] px-3 py-2 text-[var(--ink)]"
              >
                <option value="DEF">DEF</option>
                <option value="MID">MID</option>
                <option value="FWD">FWD</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block font-semibold text-[var(--muted)]">Age</label>
              <input type="number" step="0.5" value={playerAge} onChange={(e) => setPlayerAge(e.target.value)} className="w-full rounded-xl border border-[var(--line)] bg-[var(--panel-2)] px-3 py-2 text-[var(--ink)] tabular-nums" />
            </div>
            <div>
              <label className="mb-1 block font-semibold text-[var(--muted)]">Height (cm)</label>
              <input type="number" value={heightCm} onChange={(e) => setHeightCm(e.target.value)} className="w-full rounded-xl border border-[var(--line)] bg-[var(--panel-2)] px-3 py-2 text-[var(--ink)] tabular-nums" />
            </div>
            <div>
              <label className="mb-1 block font-semibold text-[var(--muted)]">Weight (kg)</label>
              <input type="number" value={weightKg} onChange={(e) => setWeightKg(e.target.value)} className="w-full rounded-xl border border-[var(--line)] bg-[var(--panel-2)] px-3 py-2 text-[var(--ink)] tabular-nums" />
            </div>
            <div>
              <label className="mb-1 block font-semibold text-[var(--muted)]">League Power (40-100)</label>
              <input type="number" value={leaguePower} onChange={(e) => setLeaguePower(e.target.value)} className="w-full rounded-xl border border-[var(--line)] bg-[var(--panel-2)] px-3 py-2 text-[var(--ink)] tabular-nums" />
            </div>
            <label className="sm:col-span-2 flex cursor-pointer items-center gap-2 rounded-xl border border-[var(--line)] bg-[var(--panel-2)] px-3 py-2">
              <input type="checkbox" checked={useVlm} onChange={(e) => setUseVlm(e.target.checked)} className="accent-[var(--lime)]" />
              <span className="text-[11px] text-[var(--muted)]">Optional VLM Event Refinement (when AI key is set)</span>
            </label>
          </div>

          {error && <div className="text-xs text-[var(--pink)]">{error}</div>}

          <div className="flex flex-wrap gap-3">
            <button type="submit" disabled={submitting} className="ng-cta inline-flex flex-1 items-center justify-center gap-2 rounded-full py-3 text-xs">
              {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : <FileVideo className="h-4 w-4" />}
              {submitting
                ? "Queueing Stage 1 Preview..."
                : `Generate Track Preview (${hwStatus?.detector_backend === "yolo" ? "YOLO Football" : "RF-DETR"})`}
            </button>
            <button
              type="button"
              disabled={abLoading}
              onClick={handleRunAbBenchmark}
              className="inline-flex items-center justify-center gap-2 rounded-full border border-[var(--cyan)] bg-[rgba(63,216,255,0.1)] px-5 py-3 text-xs font-bold text-[var(--cyan)] transition hover:bg-[rgba(63,216,255,0.18)]"
            >
              {abLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <FlaskConical className="h-4 w-4" />}
              {abLoading ? "Running A/B GPU Test..." : "A/B Test: RF-DETR vs YOLO"}
            </button>
          </div>
        </form>

        <aside className="space-y-5 lg:col-span-4">
          <div className="ng-panel p-5 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h2 className="font-display text-base font-bold text-[var(--ink)]">Open Tracking Import</h2>
              <span className="rounded-full bg-[rgba(63,216,255,0.14)] px-2.5 py-0.5 text-[10px] font-bold uppercase text-[var(--cyan)]">
                Zero GPU · 2D Tactical
              </span>
            </div>
            <p className="text-xs text-[var(--muted)]">
              Instant calibrated 2D Pitch Replay (Voronoi Space Control · Defensive Lines · Convex Hull · Trails · Sprints) + all 3 ML Models.
            </p>
            <div className="grid gap-2">
              <button
                type="button"
                disabled={openLoading !== null}
                onClick={() => handleOpenTrackingImport("offline_demo", 0, 12)}
                className="flex items-center justify-between rounded-xl border border-[var(--lime)] bg-[rgba(200,255,77,0.1)] px-3.5 py-2.5 text-left text-xs font-bold text-[var(--ink)] transition hover:bg-[rgba(200,255,77,0.18)] disabled:opacity-50"
              >
                <span>Instant Offline Tactical Demo (22 Players · 12s)</span>
                {openLoading === "offline_demo" ? <Loader2 className="h-4 w-4 animate-spin text-[var(--lime)]" /> : <ArrowRight className="h-4 w-4 text-[var(--lime)]" />}
              </button>
              <button
                type="button"
                disabled={openLoading !== null}
                onClick={() => handleOpenTrackingImport("metrica", 1, 20)}
                className="flex items-center justify-between rounded-xl border border-[var(--line)] bg-[var(--panel-2)] px-3.5 py-2.5 text-left text-xs font-semibold text-[var(--ink)] transition hover:border-[var(--cyan)] disabled:opacity-50"
              >
                <span>Metrica Sports Open Data (Game 1 · 20s)</span>
                {openLoading === "metrica" ? <Loader2 className="h-4 w-4 animate-spin text-[var(--cyan)]" /> : <ArrowRight className="h-4 w-4 text-[var(--cyan)]" />}
              </button>
              <button
                type="button"
                disabled={openLoading !== null}
                onClick={() => handleOpenTrackingImport("skillcorner", 1925299, 20)}
                className="flex items-center justify-between rounded-xl border border-[var(--line)] bg-[var(--panel-2)] px-3.5 py-2.5 text-left text-xs font-semibold text-[var(--ink)] transition hover:border-[var(--violet)] disabled:opacity-50"
              >
                <span>SkillCorner Open Data (Match #1925299 · kloppy)</span>
                {openLoading === "skillcorner" ? <Loader2 className="h-4 w-4 animate-spin text-[var(--violet)]" /> : <ArrowRight className="h-4 w-4 text-[var(--violet)]" />}
              </button>
            </div>
            {openError && <div className="text-[11px] text-[var(--pink)]">{openError}</div>}
          </div>

          <div className="ng-panel p-5">
            <h2 className="font-display text-base font-bold text-[var(--ink)]">Recent CV Jobs</h2>
            <p className="mt-1 text-xs text-[var(--muted)]">
              Serialized GPU queue · {hwStatus?.hardware.gpu.device_name || "Auto GPU"} ({hwStatus?.detector_backend?.toUpperCase() || "YOLO"}).
            </p>
            <div className="mt-4 space-y-2.5">
              {jobs.length === 0 ? (
                <p className="text-xs text-[var(--faint)]">No video jobs queued yet.</p>
              ) : (
                jobs.map((j) => (
                  <Link
                    key={j.job_id}
                    href={`/analyses/${j.job_id}`}
                    className="ng-panel-sm ng-card-hover block p-3"
                  >
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="truncate font-bold text-[var(--ink)]">{j.player_name}</span>
                      <span className="inline-flex items-center gap-1 rounded-full bg-[rgba(200,255,77,0.12)] px-2 py-0.5 text-[10px] font-bold uppercase text-[var(--lime)]">
                        {j.status === "completed" && <CheckCircle2 className="h-3 w-3" />}
                        {j.status.replace(/_/g, " ")}
                      </span>
                    </div>
                    <div className="mt-1 flex items-center justify-between text-[11px] text-[var(--faint)]">
                      <span className="truncate">{j.video_filename}</span>
                      <ArrowRight className="h-3 w-3 shrink-0" />
                    </div>
                  </Link>
                ))
              )}
            </div>
          </div>
        </aside>
      </div>
      {/* Interactive A/B Detection Benchmark Results (RF-DETR Nano vs YOLO11n) */}
      {(abError || abResult) && (
        <section className="ng-panel space-y-5 p-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-[rgba(63,216,255,0.14)] text-[var(--cyan)]">
                <FlaskConical className="h-5 w-5" />
              </span>
              <div>
                <h2 className="font-display text-lg font-bold text-[var(--ink)]">
                  A/B Detection Lab · RF-DETR Nano vs Roboflow Football YOLO
                </h2>
                {abResult && (
                  <p className="text-xs text-[var(--muted)]">
                    {abResult.video_filename} · {abResult.rfdetr.frames_tested} identical frames @ {abResult.resolution}px (batch {abResult.batch_size}) · Mean Player IoU Agreement: {(abResult.mean_player_iou_agreement * 100).toFixed(1)}%
                  </p>
                )}
              </div>
            </div>

            {abResult && hwStatus && (
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <button
                  type="button"
                  onClick={() => pickDetector("rfdetr")}
                  className={`rounded-full px-3.5 py-1.5 font-bold transition ${
                    hwStatus.detector_backend === "rfdetr"
                      ? "bg-[var(--lime)] text-[#080b12]"
                      : "border border-[var(--lime)] text-[var(--lime)] hover:bg-[rgba(200,255,77,0.1)]"
                  }`}
                >
                  {hwStatus.detector_backend === "rfdetr" ? "✓ Active: RF-DETR" : "Switch to RF-DETR"}
                </button>
                <button
                  type="button"
                  onClick={() => pickDetector("yolo")}
                  className={`rounded-full px-3.5 py-1.5 font-bold transition ${
                    hwStatus.detector_backend === "yolo"
                      ? "bg-[var(--cyan)] text-[#080b12]"
                      : "border border-[var(--cyan)] text-[var(--cyan)] hover:bg-[rgba(63,216,255,0.1)]"
                  }`}
                >
                  {hwStatus.detector_backend === "yolo" ? "✓ Active: YOLO (Football)" : "Switch to YOLO (Football)"}
                </button>
              </div>
            )}
          </div>

          {abError && (
            <div className="rounded-xl bg-[rgba(255,107,147,0.12)] px-4 py-2.5 text-xs text-[var(--pink)]">
              {abError}
            </div>
          )}

          {abResult && (
            <>
              {/* Head-to-Head Metrics Table */}
              <div className="grid gap-3 md:grid-cols-3 text-xs">
                <div className="ng-panel-sm p-4">
                  <div className="flex items-center justify-between text-[10.5px] font-bold uppercase text-[var(--faint)]">
                    <span>Inference Speed</span>
                    <span className="inline-flex items-center gap-1 text-[var(--lime)]">
                      <Trophy className="h-3 w-3" /> {abResult.winners.speed.toUpperCase()} ({abResult.winners.speed_multiplier}x)
                    </span>
                  </div>
                  <div className="mt-2.5 flex items-baseline justify-between tabular-nums">
                    <div>
                      <div className="text-[10px] text-[var(--lime)]">RF-DETR Nano</div>
                      <div className="font-display text-xl font-bold text-[var(--ink)]">{abResult.rfdetr.effective_fps} FPS</div>
                      <div className="text-[10.5px] text-[var(--muted)]">{abResult.rfdetr.avg_ms_per_frame} ms/frame</div>
                    </div>
                    <div className="text-end">
                      <div className="text-[10px] text-[var(--cyan)]">{abResult.yolo.label}</div>
                      <div className="font-display text-xl font-bold text-[var(--ink)]">{abResult.yolo.effective_fps} FPS</div>
                      <div className="text-[10.5px] text-[var(--muted)]">{abResult.yolo.avg_ms_per_frame} ms/frame</div>
                    </div>
                  </div>
                </div>

                <div className="ng-panel-sm p-4">
                  <div className="flex items-center justify-between text-[10.5px] font-bold uppercase text-[var(--faint)]">
                    <span>Player Recall / Frame</span>
                    <span className="inline-flex items-center gap-1 text-[var(--cyan)]">
                      <Trophy className="h-3 w-3" /> {abResult.winners.player_recall.toUpperCase()}
                    </span>
                  </div>
                  <div className="mt-2.5 flex items-baseline justify-between tabular-nums">
                    <div>
                      <div className="text-[10px] text-[var(--lime)]">RF-DETR Nano</div>
                      <div className="font-display text-xl font-bold text-[var(--ink)]">{abResult.rfdetr.avg_players_per_frame}</div>
                      <div className="text-[10.5px] text-[var(--muted)]">Conf {(abResult.rfdetr.avg_player_confidence * 100).toFixed(1)}%</div>
                    </div>
                    <div className="text-end">
                      <div className="text-[10px] text-[var(--cyan)]">{abResult.yolo.label}</div>
                      <div className="font-display text-xl font-bold text-[var(--ink)]">{abResult.yolo.avg_players_per_frame}</div>
                      <div className="text-[10.5px] text-[var(--muted)]">Conf {(abResult.yolo.avg_player_confidence * 100).toFixed(1)}%</div>
                    </div>
                  </div>
                </div>

                <div className="ng-panel-sm p-4">
                  <div className="flex items-center justify-between text-[10.5px] font-bold uppercase text-[var(--faint)]">
                    <span>Ball Detection Rate</span>
                    <span className="inline-flex items-center gap-1 text-[var(--violet)]">
                      <Trophy className="h-3 w-3" /> {abResult.winners.ball_detection.toUpperCase()}
                    </span>
                  </div>
                  <div className="mt-2.5 flex items-baseline justify-between tabular-nums">
                    <div>
                      <div className="text-[10px] text-[var(--lime)]">RF-DETR Nano</div>
                      <div className="font-display text-xl font-bold text-[var(--ink)]">{abResult.rfdetr.ball_detection_rate_pct}%</div>
                      <div className="text-[10.5px] text-[var(--muted)]">{abResult.rfdetr.ball_frames_detected}/{abResult.rfdetr.frames_tested} frames</div>
                    </div>
                    <div className="text-end">
                      <div className="text-[10px] text-[var(--cyan)]">{abResult.yolo.label}</div>
                      <div className="font-display text-xl font-bold text-[var(--ink)]">{abResult.yolo.ball_detection_rate_pct}%</div>
                      <div className="text-[10.5px] text-[var(--muted)]">{abResult.yolo.ball_frames_detected}/{abResult.yolo.frames_tested} frames</div>
                    </div>
                  </div>
                </div>
              </div>

              {/* Side-by-Side Visual Frame Inspector */}
              {abResult.sample_frames.length > 0 && (
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-bold text-[var(--muted)]">
                      Visual Box Comparison (Same Match Frame)
                    </span>
                    <div className="flex flex-wrap gap-1.5">
                      {abResult.sample_frames.map((sf, idx) => (
                        <button
                          key={sf.frame_index}
                          type="button"
                          onClick={() => setAbFrameIdx(idx)}
                          className={`rounded-full px-3 py-1 text-[11px] font-bold tabular-nums transition ${
                            abFrameIdx === idx
                              ? "bg-[var(--lime)] text-[#080b12]"
                              : "border border-[var(--line)] bg-[var(--panel-2)] text-[var(--muted)] hover:text-[var(--ink)]"
                          }`}
                        >
                          #{idx + 1} · {sf.timestamp_sec}s
                        </button>
                      ))}
                    </div>
                  </div>

                  {(() => {
                    const cur = abResult.sample_frames[Math.min(abFrameIdx, abResult.sample_frames.length - 1)];
                    return (
                      <div className="grid gap-4 lg:grid-cols-2">
                        <div className="ng-panel-sm overflow-hidden p-2.5">
                          <div className="mb-2 flex items-center justify-between text-xs font-bold">
                            <span className="text-[var(--lime)]">A · RF-DETR Nano</span>
                            <span className="text-[var(--muted)] tabular-nums">
                              {cur.rfdetr_players} players · {cur.rfdetr_ball} ball
                            </span>
                          </div>
                          <img
                            src={assetUrl(cur.rfdetr_image_url)}
                            alt="RF-DETR detection overlay"
                            className="w-full rounded-xl border border-[var(--line)] object-cover"
                          />
                        </div>
                        <div className="ng-panel-sm overflow-hidden p-2.5">
                          <div className="mb-2 flex items-center justify-between text-xs font-bold">
                            <span className="text-[var(--cyan)]">B · {abResult.yolo.label}</span>
                            <span className="text-[var(--muted)] tabular-nums">
                              {cur.yolo_players} players · {cur.yolo_ball} ball
                            </span>
                          </div>
                          <img
                            src={assetUrl(cur.yolo_image_url)}
                            alt="YOLO11 detection overlay"
                            className="w-full rounded-xl border border-[var(--line)] object-cover"
                          />
                        </div>
                      </div>
                    );
                  })()}
                </div>
              )}
            </>
          )}
        </section>
      )}
    </div>
  );
}

export default function AnalyzePage() {
  return (
    <Suspense fallback={<div className="flex h-60 items-center justify-center"><Loader2 className="h-6 w-6 animate-spin text-[var(--lime)]" /></div>}>
      <AnalyzeContent />
    </Suspense>
  );
}
