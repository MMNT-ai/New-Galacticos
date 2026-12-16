"use client";

import React, { createContext, useContext, useEffect, useState } from "react";
import type { AiConfigStatusResponse, AnalystMode, DatasetPoolKind, PlayerSummary } from "@/types/scouting";
import type { Lang } from "@/lib/i18n";
import { getAiConfig } from "@/lib/api";
import { clearAllPrefs, loadJsonPref, loadPref, saveJsonPref, savePref } from "@/lib/cookies";

type Theme = "dark" | "light";

interface AppContextValue {
  theme: Theme;
  toggleTheme: () => void;
  lang: Lang;
  toggleLang: () => void;
  analystMode: AnalystMode;
  setAnalystMode: (m: AnalystMode) => void;
  datasetPool: DatasetPoolKind;
  setDatasetPool: (d: DatasetPoolKind) => void;
  maxAge: number;
  setMaxAge: (a: number) => void;
  maxBudgetM: number;
  setMaxBudgetM: (v: number) => void;
  applyBarFilters: boolean;
  setApplyBarFilters: (v: boolean) => void;
  shortlist: PlayerSummary[];
  toggleShortlist: (p: PlayerSummary) => void;
  isShortlisted: (pid: number) => boolean;
  aiStatus: AiConfigStatusResponse;
  setAiStatus: (s: AiConfigStatusResponse) => void;
  aiModalOpen: boolean;
  setAiModalOpen: (v: boolean) => void;
  xiModalOpen: boolean;
  setXiModalOpen: (v: boolean) => void;
  shortlistModalOpen: boolean;
  setShortlistModalOpen: (v: boolean) => void;
  resetPreferences: () => void;
}

const Ctx = createContext<AppContextValue | null>(null);

export function AppProvider({ children }: { children: React.ReactNode }) {
  const [theme, setTheme] = useState<Theme>("dark");
  const [lang, setLang] = useState<Lang>("en");
  const [analystMode, setAnalystModeState] = useState<AnalystMode>("blueprint");
  const [datasetPool, setDatasetPoolState] = useState<DatasetPoolKind>("api_football");
  const [maxAge, setMaxAgeState] = useState<number>(25);
  const [maxBudgetM, setMaxBudgetMState] = useState<number>(30);
  const [applyBarFilters, setApplyBarFiltersState] = useState<boolean>(false);
  const [shortlist, setShortlist] = useState<PlayerSummary[]>([]);
  const [aiStatus, setAiStatus] = useState<AiConfigStatusResponse>({
    configured: false,
    provider: "none",
    masked_key: null,
    base_url: null,
    model_name: null,
    source: "none",
  });
  const [aiModalOpen, setAiModalOpen] = useState(false);
  const [xiModalOpen, setXiModalOpen] = useState(false);
  const [shortlistModalOpen, setShortlistModalOpen] = useState(false);

  useEffect(() => {
    const savedTheme = loadPref("theme", "dark");
    const t: Theme = savedTheme === "light" ? "light" : "dark";
    setTheme(t);
    document.documentElement.setAttribute("data-theme", t);

    const savedLang = loadPref("lang", "en");
    const l: Lang = savedLang === "ar" ? "ar" : "en";
    setLang(l);
    document.documentElement.setAttribute("lang", l);
    document.documentElement.setAttribute("dir", l === "ar" ? "rtl" : "ltr");

    const savedPool = loadPref("dataset_pool", "api_football");
    if (savedPool === "nextgen" || savedPool === "api_football") {
      setDatasetPoolState(savedPool);
    }

    const savedMode = loadPref("analyst_mode", "blueprint");
    if (savedMode === "blueprint" || savedMode === "twin" || savedMode === "bargain" || savedMode === "redflag") {
      setAnalystModeState(savedMode);
    }

    const savedAge = Number(loadPref("max_age", "25"));
    if (Number.isFinite(savedAge) && savedAge >= 16 && savedAge <= 45) {
      setMaxAgeState(savedAge);
    }

    const savedBudget = Number(loadPref("max_budget_m", "30"));
    if (Number.isFinite(savedBudget) && savedBudget >= 1 && savedBudget <= 300) {
      setMaxBudgetMState(savedBudget);
    }

    const savedApply = loadPref("apply_bar_filters", "false");
    setApplyBarFiltersState(savedApply === "true");

    const savedList = loadJsonPref<PlayerSummary[]>("shortlist", []);
    if (Array.isArray(savedList)) setShortlist(savedList);

    getAiConfig().then(setAiStatus).catch(() => {});
  }, []);

  const toggleTheme = () => {
    setTheme((prev) => {
      const next: Theme = prev === "dark" ? "light" : "dark";
      savePref("theme", next);
      document.documentElement.setAttribute("data-theme", next);
      return next;
    });
  };

  const toggleLang = () => {
    setLang((prev) => {
      const next: Lang = prev === "en" ? "ar" : "en";
      savePref("lang", next);
      document.documentElement.setAttribute("lang", next);
      document.documentElement.setAttribute("dir", next === "ar" ? "rtl" : "ltr");
      return next;
    });
  };

  const setAnalystMode = (m: AnalystMode) => {
    setAnalystModeState(m);
    savePref("analyst_mode", m);
  };

  const setDatasetPool = (d: DatasetPoolKind) => {
    setDatasetPoolState(d);
    savePref("dataset_pool", d);
  };

  const setMaxAge = (a: number) => {
    const clean = Math.max(16, Math.min(45, Math.round(a) || 25));
    setMaxAgeState(clean);
    savePref("max_age", String(clean));
  };

  const setMaxBudgetM = (v: number) => {
    const clean = Math.max(1, Math.min(300, Math.round(v) || 30));
    setMaxBudgetMState(clean);
    savePref("max_budget_m", String(clean));
  };

  const setApplyBarFilters = (v: boolean) => {
    setApplyBarFiltersState(v);
    savePref("apply_bar_filters", v ? "true" : "false");
  };

  const toggleShortlist = (p: PlayerSummary) => {
    setShortlist((prev) => {
      const exists = prev.some((x) => x.player_id === p.player_id);
      const next = exists ? prev.filter((x) => x.player_id !== p.player_id) : [p, ...prev];
      saveJsonPref("shortlist", next);
      return next;
    });
  };

  const isShortlisted = (pid: number) => shortlist.some((x) => x.player_id === pid);

  const resetPreferences = () => {
    clearAllPrefs();
    setTheme("dark");
    document.documentElement.setAttribute("data-theme", "dark");
    setLang("en");
    document.documentElement.setAttribute("lang", "en");
    document.documentElement.setAttribute("dir", "ltr");
    setAnalystModeState("blueprint");
    setDatasetPoolState("api_football");
    setMaxAgeState(25);
    setMaxBudgetMState(30);
    setApplyBarFiltersState(false);
    setShortlist([]);
  };

  return (
    <Ctx.Provider
      value={{
        theme,
        toggleTheme,
        lang,
        toggleLang,
        analystMode,
        setAnalystMode,
        datasetPool,
        setDatasetPool,
        maxAge,
        setMaxAge,
        maxBudgetM,
        setMaxBudgetM,
        applyBarFilters,
        setApplyBarFilters,
        shortlist,
        toggleShortlist,
        isShortlisted,
        aiStatus,
        setAiStatus,
        aiModalOpen,
        setAiModalOpen,
        xiModalOpen,
        setXiModalOpen,
        shortlistModalOpen,
        setShortlistModalOpen,
        resetPreferences,
      }}
    >
      {children}
    </Ctx.Provider>
  );
}

export function useApp() {
  const ctx = useContext(Ctx);
  if (!ctx) throw new Error("useApp must be used inside AppProvider");
  return ctx;
}
