# Presentation Brief & Design System — New Galácticos (DEPI)

## Working Title
**New Galácticos** — From Scouting by Chance to Scouting with Clarity

## Purpose & Audience
- **Setting:** DEPI Graduation Presentation (Ministry of Communications & Information Technology — MCIT Egypt).
- **Narrative Approach:** Storytelling first (real-world human scouting problem -> turning point -> solution -> evidence -> impact), co-created step by step.
- **Language:** Clean, concise English slides paired with Egyptian Arabic speaker notes for natural delivery.
- **Authors / Presenters:** Khaled Rabbah & Mohamed Mostafa.

## Approved Light Visual Design System (from `frontend/src/app/globals.css`)
- **Slide Dimensions:** Widescreen 16:9 (`13.333 in × 7.500 in`).
- **Canvas Background:** `#F4F5F9` (Slide 1 seamless hero match) / `#F5F7FB` (interior light canvas).
- **Card Surface:** `#FFFFFF` with `1 pt` subtle border `#E3E8F1`.
- **Primary Ink:** `#10172A` | **Secondary Ink:** `#5B6579`.
- **Brand Primary Accent (Pitch Green):** `#5F9C00` (soft tint `#EEF6E2`).
- **Secondary Accent (AI Violet):** `#6B5CE0` (soft tint `#F1EFFD`).
- **Alert / Pain Accent:** `#D93A6B` (soft tint `#FDF0F4`).
- **Typography:** `Segoe UI` (guaranteed native Windows/PowerPoint rendering with clean hierarchy).

## Storyboard Progress (Act I — Problem & Turning Point)
| Slide | Title | Role in Story | Status |
|---|---|---|---|
| 01 | New Galácticos — Cover & The Scout's Dilemma | Hook audience with DEPI/MCIT branding, Nano Banana visual, and 3 opening questions | Approved |
| 02 | Why Traditional Scouting Leaves Talent to Chance | Unpack the 4 real-world pain points (luck, repeat trips, blind spots, wasted time) | Approved |
| 03 | Now It's Our Turn: Enter New Galácticos | Introduce who we are and the shift from Chance to Clarity (zero tech jargon yet) | Approved |
| 04 | First Step: Real Facts — The Data Hunt & Raw Reality | Gathering from scratch (2024 historical foreshadowing + Scraping + API-Football) + 3 raw data shocks | Updated for Review |
| 05 | Not Every Useful Column Belongs in ML | Separating Product Identity (UI) from Pure On-Pitch Signal (ML) — Where the Real Project Began | Approved |
| 06 | Three ML/DL Notebooks & Why 2024 Historical Data | Reveal 2024 back-testing motive + summarize the 3 core ML/DL notebooks | Approved |
| 07 | Notebook 1 Deep Dive: Tactical Role Classifier | 11 roles table + OOF soft-voting weights & holdout chart | Rendered for Review |
| 08 | Notebook 2 Deep Dive: Playing Style Matching | Real 2-D UMAP of 7,033 players + 43-D space & retrieval metrics (no Same-Pos@5 100%) | Rendered for Review |
| 09 | Notebook 3 Deep Dive: Zero-Shot U23 Breakout | Unseen U23 metrics + Confidence Saturation curve + Season vs Video comparison | Rendered for Review |
| 10 | Verified Out-of-Sample Results & Why Our Models Excelled | Summary KPIs (`85.1%` Top-1, `97.3%` Role Overlap@5, `0.943` U23 AUC) + 4 reasons | Approved |
| 11 | Wait — Who Has 41 Stats Ready for an Unknown Player? | 41-feature paradox -> entering CV + Roboflow ~70% shortcut + Nano Banana detection visual | Approved |
| 12 | A Match Isn't One Photo — Locking One Player Across Every Second | Video identity challenge -> ByteTrack + Visual Lock -> Speed/Events -> 41 ML features | Approved |
| 13 | No Scout Works Inside a Black Terminal — One Unified Platform | Moving from CLI/cmd scripts to one local Next.js + FastAPI workstation | Approved |
| 14 | Enough Slides — Let's Open the Website! (Live Demo) | Comic icebreaker + Run Terminals (`:8010` / `:3010`) + Clickable Hyperlink (`http://localhost:3010`) | Rendered for Review |
