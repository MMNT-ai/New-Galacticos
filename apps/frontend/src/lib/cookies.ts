"use client";

/**
 * Persistent site preferences backed by first-party browser cookies (180-day TTL, SameSite=Lax)
 * with automatic localStorage sync for larger structured form/chat state.
 */

const DEFAULT_MAX_AGE_SEC = 60 * 60 * 24 * 180; // 180 days
const COOKIE_PREFIX = "ng_";

export function setCookie(name: string, value: string, maxAgeSec: number = DEFAULT_MAX_AGE_SEC): void {
  if (typeof document === "undefined") return;
  try {
    const key = name.startsWith(COOKIE_PREFIX) ? name : `${COOKIE_PREFIX}${name}`;
    document.cookie = `${encodeURIComponent(key)}=${encodeURIComponent(value)}; path=/; max-age=${maxAgeSec}; SameSite=Lax`;
  } catch {
    // ignore cookie errors in restricted contexts
  }
}

export function getCookie(name: string): string | null {
  if (typeof document === "undefined") return null;
  try {
    const key = name.startsWith(COOKIE_PREFIX) ? name : `${COOKIE_PREFIX}${name}`;
    const target = `${encodeURIComponent(key)}=`;
    const parts = document.cookie.split(";");
    for (const raw of parts) {
      const trimmed = raw.trim();
      if (trimmed.startsWith(target)) {
        return decodeURIComponent(trimmed.slice(target.length));
      }
    }
  } catch {
    // ignore
  }
  return null;
}

export function deleteCookie(name: string): void {
  if (typeof document === "undefined") return;
  try {
    const key = name.startsWith(COOKIE_PREFIX) ? name : `${COOKIE_PREFIX}${name}`;
    document.cookie = `${encodeURIComponent(key)}=; path=/; max-age=0; SameSite=Lax`;
  } catch {
    // ignore
  }
}

/** Save a primitive preference in BOTH a cookie and localStorage. */
export function savePref(name: string, value: string): void {
  const key = name.startsWith(COOKIE_PREFIX) ? name : `${COOKIE_PREFIX}${name}`;
  setCookie(key, value);
  if (typeof window !== "undefined") {
    try {
      window.localStorage.setItem(key, value);
    } catch {
      // ignore
    }
  }
}

/** Read a primitive preference (cookie first, then localStorage fallback). */
export function loadPref(name: string, fallback: string = ""): string {
  const key = name.startsWith(COOKIE_PREFIX) ? name : `${COOKIE_PREFIX}${name}`;
  const fromCookie = getCookie(key);
  if (fromCookie !== null && fromCookie !== "") return fromCookie;
  if (typeof window !== "undefined") {
    try {
      const fromLs = window.localStorage.getItem(key);
      if (fromLs !== null && fromLs !== "") {
        // Backfill cookie so server/browser stay in sync
        setCookie(key, fromLs);
        return fromLs;
      }
    } catch {
      // ignore
    }
  }
  return fallback;
}

/** Save a structured JSON preference (stored in cookie if compact <= 2KB + always in localStorage). */
export function saveJsonPref<T>(name: string, value: T): void {
  const key = name.startsWith(COOKIE_PREFIX) ? name : `${COOKIE_PREFIX}${name}`;
  try {
    const serialized = JSON.stringify(value);
    if (serialized.length <= 2000) {
      setCookie(key, serialized);
    }
    if (typeof window !== "undefined") {
      window.localStorage.setItem(key, serialized);
    }
  } catch {
    // ignore
  }
}

/** Load a structured JSON preference cleanly with type-safe fallback. */
export function loadJsonPref<T>(name: string, fallback: T): T {
  const key = name.startsWith(COOKIE_PREFIX) ? name : `${COOKIE_PREFIX}${name}`;
  const raw =
    getCookie(key) ??
    (typeof window !== "undefined" ? window.localStorage.getItem(key) : null);
  if (!raw) return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

/** Clear all New Galácticos site cookies & stored preferences. */
export function clearAllPrefs(): void {
  if (typeof document !== "undefined") {
    const parts = document.cookie.split(";");
    for (const raw of parts) {
      const eq = raw.indexOf("=");
      if (eq > 0) {
        const k = decodeURIComponent(raw.slice(0, eq).trim());
        if (k.startsWith(COOKIE_PREFIX)) {
          deleteCookie(k);
        }
      }
    }
  }
  if (typeof window !== "undefined") {
    try {
      const toRemove: string[] = [];
      for (let i = 0; i < window.localStorage.length; i++) {
        const k = window.localStorage.key(i);
        if (k && k.startsWith(COOKIE_PREFIX)) toRemove.push(k);
      }
      toRemove.forEach((k) => window.localStorage.removeItem(k));
    } catch {
      // ignore
    }
  }
}
