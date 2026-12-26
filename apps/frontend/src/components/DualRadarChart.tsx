"use client";

import React from "react";
import type { RadarAxisItem } from "@/types/scouting";

export function DualRadarChart({
  axes,
  playerName,
  twinName,
}: {
  axes: RadarAxisItem[];
  playerName: string;
  twinName?: string | null;
}) {
  if (!axes || axes.length === 0) {
    return (
      <div className="flex h-64 items-center justify-center rounded-2xl border border-dashed border-[var(--line-2)] text-xs text-[var(--muted)]">
        Percentile radar not available for this sample.
      </div>
    );
  }

  const size = 290;
  const cx = size / 2;
  const cy = size / 2;
  const maxR = 94;
  const n = axes.length;

  const pointAt = (i: number, pct: number) => {
    const angle = (Math.PI * 2 * i) / n - Math.PI / 2;
    const r = (Math.max(4, Math.min(100, pct)) / 100) * maxR;
    return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)] as const;
  };

  const himPoints = axes.map((a, i) => pointAt(i, a.him).join(",")).join(" ");
  const hasTwin = axes.some((a) => a.twin !== null && a.twin !== undefined);
  const twinPoints = hasTwin
    ? axes.map((a, i) => pointAt(i, a.twin ?? 50).join(",")).join(" ")
    : "";

  return (
    <div className="flex flex-col items-center">
      <svg
        viewBox={`0 0 ${size} ${size}`}
        className="w-full max-w-[290px]"
        role="img"
        aria-label={`Radar chart comparing ${playerName}${twinName ? ` vs ${twinName}` : ""}`}
      >
        {[25, 50, 75, 100].map((ring) => {
          const pts = Array.from({ length: n }, (_, i) => pointAt(i, ring).join(",")).join(" ");
          return (
            <polygon
              key={ring}
              points={pts}
              fill="none"
              stroke="var(--line-2)"
              strokeDasharray={ring === 50 ? "3 3" : undefined}
              strokeWidth={1}
            />
          );
        })}

        {axes.map((ax, i) => {
          const [x2, y2] = pointAt(i, 100);
          const angle = (Math.PI * 2 * i) / n - Math.PI / 2;
          const lx = cx + (maxR + 24) * Math.cos(angle);
          const ly = cy + (maxR + 19) * Math.sin(angle);
          return (
            <g key={ax.key}>
              <line x1={cx} y1={cy} x2={x2} y2={y2} stroke="var(--line)" strokeWidth={1} />
              <text
                x={lx}
                y={ly}
                textAnchor="middle"
                dominantBaseline="middle"
                fill="var(--muted)"
                style={{ fontSize: "9.5px", fontWeight: 600 }}
              >
                {ax.label}
              </text>
            </g>
          );
        })}

        {hasTwin && (
          <polygon
            points={twinPoints}
            fill="rgba(139, 123, 255, 0.14)"
            stroke="var(--violet)"
            strokeWidth={1.7}
            strokeDasharray="4 3"
          />
        )}

        <polygon
          points={himPoints}
          fill="rgba(200, 255, 77, 0.18)"
          stroke="var(--lime)"
          strokeWidth={2}
        />

        {axes.map((ax, i) => {
          const [px, py] = pointAt(i, ax.him);
          return <circle key={ax.key} cx={px} cy={py} r={3.2} fill="var(--lime)" />;
        })}
      </svg>

      <div className="mt-2 flex flex-wrap items-center justify-center gap-4 text-[11px] text-[var(--muted)]">
        <span className="inline-flex items-center gap-1.5">
          <i className="inline-block h-2.5 w-2.5 rounded-sm bg-[var(--lime)]" />
          {playerName}
        </span>
        {hasTwin && twinName && (
          <span className="inline-flex items-center gap-1.5">
            <i className="inline-block h-2.5 w-2.5 rounded-sm bg-[var(--violet)]" />
            {twinName}
          </span>
        )}
      </div>
    </div>
  );
}
