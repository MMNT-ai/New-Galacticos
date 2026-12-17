# Preface and Authors' Note

**Authors:** Khaled Rabbah & Mohamed Mostafa  
**Edition:** Volume I — Second Revision (`v2.0.0`, December 2026)

---

## Why We Built New Galacticos

Modern football generates more data than any single scouting desk can watch, yet most tools available to clubs, students, and independent analysts still sit in two separate worlds. On one side are spreadsheet portals rich in transfer fees and basic goal totals, but blind to how a player actually occupies space or links play. On the other side are academic computer vision repositories that draw bounding boxes on ten-second clips, then stall or lose the player the moment a broadcast camera pans across the halfway line.

We built **New Galacticos** to bridge that divide on hardware an engineer or university student can actually own. Every architectural choice in this monograph came out of concrete engineering trade-offs rather than theory on a whiteboard:

- Keeping all three tabular ML/DL ensembles on CPU so they answer in milliseconds without fighting a 4 GB or 6 GB laptop GPU running YOLO, RF-DETR, and SigLIP.
- Preserving `None` / `NaN` for unattempted actions under Missing Not at Random (MNAR) rules rather than hiding missingness behind convenient zeros.
- Blending optical-flow homographies forward and backward between validated 32-keypoint anchors after watching raw forward propagation invent `35 km/h` sprints on a 30-second Bundesliga broadcast.
- Constraining our conversational scouting agent to seven statically checked local tools and a local bilingual TF-IDF index so no language model can fabricate a single per-90 metric.

This volume was written as both a **production engineering manual** and a **teaching textbook**. If you are a student opening a sports analytics codebase for the first time, start with the intuition and worked numerical examples. If you are a professor, reviewer, or senior engineer auditing the system, every equation, dataset count, endpoint schema, screenshot, and regression test in these pages is traced directly back to source code and executed commands.

We also chose to document our own mistakes honestly. Part 11 records six real defects we hit in development—from misreading API-Football's flattened `goals.assists` column across 2,804 players to Windows NTFS `WinError 5` locking crashes during five-minute video runs—because real engineering is learned fastest where assumptions break.

---

## About the Authors

**Khaled Rabbah** and **Mohamed Mostafa** are two software, machine learning, and computer vision engineers who designed, built, debugged, and documented the New Galacticos platform end to end.

- **Khaled Rabbah** — AI, Machine Learning, Computer Vision & Full-Stack Systems Engineering. Worked across machine learning, deep learning, computer vision, and full-stack systems integration — leading platform architecture (Next.js 15 / FastAPI), bilingual TF-IDF RAG and allowlisted 7-tool agency, LiteLLM multi-provider routing, hardware-aware CV runtime optimizations (5s SigLIP ReID, bidirectional homography stabilization, Windows NTFS concurrency), automated regression testing, and this technical monograph.
- **Mohamed Mostafa** — Machine Learning, Deep Learning, Computer Vision & Football Domain Architecture. Led football tactical modeling and pitch-network domain design alongside core ML/DL and CV development — designing the 36-league data curation pipeline, the 41-feature MNAR contract, Models 1–3 (PLR role classification, 43-D style-matching metric space, and zero-shot U23 breakout detection), and the core pitch-replay video analytics framework.

---

## Closing Note & Colophon

Football analytics is never finished. Cameras move faster, squads turn over every window, and every model reflects the limits of the data it was trained on. Our goal with Volume I of the **New Galacticos Technical Monograph** is to leave a transparent, reproducible baseline that students can study, engineers can extend, and reviewers can verify line by line.

- **Repository:** https://github.com/MMNT-ai/New-Galacticos
- **Verification Baseline:** 25/25 automated `pytest` tests passing · 31 live OpenAPI 3.1 routes · 7 live captured application screens
- **Typesetting & Figures:** Compiled from source-controlled Markdown, KaTeX mathematical typesetting, Mermaid vector diagrams, 220-DPI Matplotlib scientific plots, and live browser captures.
