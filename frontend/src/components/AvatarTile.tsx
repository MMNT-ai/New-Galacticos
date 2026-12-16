"use client";

import React, { useState } from "react";

function getInitials(name: string): string {
  const parts = (name || "").trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return "NG";
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase();
}

export function AvatarTile({
  name,
  photoUrl,
  size = "lg",
}: {
  name: string;
  photoUrl?: string | null;
  size?: "sm" | "md" | "lg" | "xl";
}) {
  const [broken, setBroken] = useState(false);

  const dims =
    size === "xl"
      ? "h-24 w-24 rounded-[20px] text-2xl"
      : size === "lg"
      ? "h-16 w-16 rounded-2xl text-lg"
      : size === "md"
      ? "h-12 w-12 rounded-xl text-sm"
      : "h-9 w-9 rounded-lg text-xs";

  if (photoUrl && !broken) {
    return (
      <div
        className={`relative shrink-0 overflow-hidden border border-[var(--line-2)] bg-[var(--panel-2)] ${dims}`}
      >
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={photoUrl}
          alt={name}
          onError={() => setBroken(true)}
          className="h-full w-full object-cover object-top"
        />
      </div>
    );
  }

  return (
    <span
      className={`font-display flex shrink-0 items-center justify-center border border-[var(--line-2)] bg-[var(--panel-2)] font-bold tracking-tight text-[var(--lime)] ${dims}`}
      aria-label={name}
    >
      {getInitials(name)}
    </span>
  );
}
