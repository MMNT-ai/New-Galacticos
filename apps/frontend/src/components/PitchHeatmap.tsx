"use client";

import React from "react";
import type { PhysicalTelemetrySummary } from "@/types/scouting";

export function PitchHeatmap({
  telemetry,
  playerName,
  trackId,
}: {
  telemetry: PhysicalTelemetrySummary;
  playerName: string;
  trackId: number | null;
}) {
  if (!telemetry.calibrated_pitch_metres || telemetry.heatmap_points_m.length === 0) {
    return (
      <div className="flex h-56 flex-col items-center justify-center rounded-2xl border border-dashed border-[var(--line-2)] bg-[var(--panel-2)] p-6 text-center">
        <p className="font-display text-xs font-bold text-[var(--ink)]">
          2D Metric Pitch Heatmap Unavailable (Uncalibrated Camera)
        </p>
        <p className="mt-1.5 max-w-md text-[11px] text-[var(--muted)]">
          {telemetry.calibration_note} Supply a pitch calibration JSON for 105m &times; 68m coordinates and km/h kinematics.
        </p>
      </div>
    );
  }

  return (
    <div>
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--muted)]">
        <span>
          Target: <strong className="text-[var(--ink)]">{playerName}</strong> (Track #{trackId})
        </span>
        <span>
          105m &times; 68m · {telemetry.observed_duration_sec}s · Coverage {telemetry.usable_frame_coverage_pct}%
        </span>
      </div>
      <svg viewBox="0 0 105 68" className="w-full rounded-xl border border-[var(--line-2)] shadow-inner">
        <rect x={0} y={0} width={105} height={68} fill="#0b1f18" />
        {Array.from({ length: 10 }, (_, idx) => (
          <rect
            key={idx}
            x={idx * 10.5}
            y={0}
            width={10.5}
            height={68}
            fill={idx % 2 === 0 ? "rgba(255,255,255,0.03)" : "transparent"}
          />
        ))}
        <g fill="none" stroke="rgba(255,255,255,0.5)" strokeWidth={0.4}>
          <rect x={0} y={0} width={105} height={68} />
          <line x1={52.5} y1={0} x2={52.5} y2={68} />
          <circle cx={52.5} cy={34} r={9.15} />
          <rect x={0} y={13.84} width={16.5} height={40.32} />
          <rect x={88.5} y={13.84} width={16.5} height={40.32} />
        </g>
        {(() => {
          const pts = telemetry.heatmap_points_m;
          const segments: Array<Array<number[]>> = [];
          let cur: Array<number[]> = [];
          for (const pt of pts) {
            if (pt.length < 2) continue;
            if (cur.length > 0) {
              const prev = cur[cur.length - 1];
              const d = Math.hypot(pt[0] - prev[0], pt[1] - prev[1]);
              if (d > 14.0) {
                if (cur.length > 1) segments.push(cur);
                cur = [pt];
                continue;
              }
            }
            cur.push(pt);
          }
          if (cur.length > 1) segments.push(cur);
          return segments.map((seg, sIdx) => (
            <polyline
              key={sIdx}
              fill="none"
              stroke="rgba(63, 216, 255, 0.58)"
              strokeWidth={0.6}
              points={seg.map(([x, y]) => `${x},${y}`).join(" ")}
            />
          ));
        })()}
        {telemetry.heatmap_points_m.map(([x, y], idx) => (
          <circle key={idx} cx={x} cy={y} r={1.8} fill="rgba(200, 255, 77, 0.35)" stroke="rgba(200, 255, 77, 0.7)" strokeWidth={0.22} />
        ))}
      </svg>
    </div>
  );
}
