# Chapter 1 — The Engineering Journey: Ideas, Dead Ends, and Breakthroughs

Every mature AI system begins as an optimistic prototype that collides with messy reality. When engineers only publish clean final architectures, students miss the most valuable half of the craft: **how to reason when your first model leaks data, your dataset schema lies about column names, your GPU runs out of memory on a five-minute clip, and your tracking algorithm confuses two teammates wearing the same shirt.**

This chapter tells the true chronological story of how **New Galácticos** evolved from a single Jupyter notebook (`ML.ipynb`) into a full-stack scouting intelligence and broadcast computer vision workstation engineered by **Khaled Rabbah** and **Mohamed Mostafa**.

---

## 1. Phase I — Leaving the Monolith Notebook Behind

The earliest version of the project lived inside a single exploratory notebook (`ML Project/legacy_notebooks/ML.ipynb`) covering `7,033` outfield players pulled from API-Football across `36` domestic leagues. Almost immediately, three structural bugs surfaced that forced us to rethink the entire ML pipeline:

1. **Corrupted Biometrics and Impossible Percentages:** Auditing raw records exposed `3` players whose ages had been parsed as calendar year `2025.0`, plus ratios such as `dribble_success_pct` reaching `385.7%` whenever partial season transfers mis-aligned numerator and denominator feeds.
2. **Duplicate Pipeline Code and Leakage Risk:** Three separate modeling notebooks (Role Classification, Style Matching, and U23 Breakout) originally duplicated their own scaling and imputation cells. Any bug fix applied to one notebook left the other two silently out of sync.
3. **The Missing-Zero Trap (MNAR):** In raw football spreadsheets, unattempted actions appear as `NaN` rather than `0.0` — for instance, `non_penalty_conversion_pct` was absent in `1,462` of `7,033` records (`tackles_blocks_per90` absent in `1,256`). Treating `NaN` as random missingness (MCAR) and filling with a position median turns a defender who took zero shots into an average finisher; filling percentages blindly with zero turns a midfielder who never shot into a 0% marksman.

> **Engineering Intuition — Separate the Shared Truth Once:** Rather than letting three notebooks drift apart, we extracted all sanitization, percentage clamping (`[0.0, 100.0]`), semantic MNAR handling (`PositionGroupImputer`), and within-position quantile ranking into a single Python module (`ML Project/src/preprocessing.py`) executed ahead of every notebook and reused byte-for-byte by the FastAPI server (`backend/app/services/ml_service.py`). Every future feature bug had only one home to fix.

---

## 2. Phase II — Why We Refused to Merge Two Incompatible Datasets

Midway through building the UI, we acquired a second rich dataset: the **NextGen 2025/26** catalog (`17,730` squad rows / `17,724` unique players across `49` competition names and `54` league-country pairs, including `321` Egyptian Premier League players and goalkeepers). Crucially, NextGen contained current-season transfer market valuations (`market_value_eur`, median `EUR 0.50M`), `xg_p90`, `xa_p90`, and `physical_score` — signals absent from API-Football.

Our first temptation was naive: *"Join the two CSVs on player name and train one mega-model."* We quickly rejected that idea for two engineering reasons:

- **Schema Asymmetry:** API-Football has `41/41` dense tactical and team-share features (such as `team_passes_share_pct` and `ball_retention_under_pressure_proxy`) but omits transfer fees. NextGen covers nearly `2.5x` as many players globally and carries live market values, yet omits `weight_kg`, `duels_total_per90`, and team-share numerators. Forcing an inner join would discard ~`10,700` NextGen players; forcing imputation before merging would fabricate statistics across seasons.
- **League Name Collisions:** Even simple metadata proved treacherous — in NextGen, both England and Egypt carry the exact string `league = "Premier League"`, distinguished only by `country = "ENG"` (`980` rows) versus `country = "EGY"` (`321` rows).

The breakthrough was adopting a **Dual-Pool Runtime Architecture** (`PlayerCSVRepository`): users switch live between **API FB (41/41)** for calibrated tactical truth and **NextGen (17.7k)** for market discovery, Budget XI building, and valuation audits, while cross-pool style matching adapts missing NextGen columns as explicit `None`/`NaN` (`unavailable_imputed`) into the trained preprocessing graph.

---

## 3. Phase III — Bringing Broadcast Video to Consumer Laptops

Models 1–3 only reach half their potential when restricted to pre-tabulated end-of-season CSVs. Scouts constantly evaluate trialists, academy prospects, and unindexed leagues from raw `.mp4` match footage (`sample_videos/08fd33_0.mp4`, `brazil_vs_france_part_01.mp4`). Building `pitch-replay/` and integrating it into `cv_service.py` confronted four hard physical and hardware realities:

### 3.1 The 5-Minute Stalling Problem and 60-Second Chunking
When we first fed the `5`-minute `brazil_vs_france_part_01.mp4` (`303.64 s`) clip to our detector on a **4 GB NVIDIA Quadro T2000** laptop, decoding all frames and accumulating overlay buffers exhausted RAM/VRAM and stalled mid-run. Even more frustrating, a second workstation used a stronger **6 GB NVIDIA GeForce RTX 3050** with `16 GB` RAM — hardcoded batch sizes either under-utilized the RTX 3050 or crashed the Quadro T2000.

**Solution:** Two paired mechanisms solved both machines cleanly:
1. **Sequential 60-Second Chunking (`CHUNK_DURATION_SEC = 60.0`):** Long clips (`> 45 s`) split sequentially into 1-minute chunks, pipe annotated frames straight to FFmpeg H.264 (`-preset ultrafast`), accumulate compact per-chunk event telemetry (`chunks_summary.json`), call `gc.collect()` + `torch.cuda.empty_cache()` after each chunk, and normalize totals once at the end (`* 90.0 / total_active_minutes`). A full `303.64 s` broadcast completed reliably in `466.55 s` (~7.8 min) on the 4 GB T2000 (`overlay.mp4 = 84.29 MB`).
2. **Hardware Telemetry Auto-Tiering (`hardware_profile.py`):** Live CUDA/RAM/CPU/SSD probing resolves `Low / Medium / High` execution budgets dynamically (adjusting detector resolution `512 / 640 / 768`, batch size `2 / 4 / 6 / 8`, frame width caps, and x264 CRF) while letting analysts override tiers manually or benchmark **YOLO vs. RF-DETR** live via A/B selection (`detector_ab.py`).

### 3.2 Losing the Target Player Across Chunks and Broadcast Cuts
Solving memory fragmentation exposed the hardest vision bug of the entire project: once Chunk 1 ended or a broadcast cut zoomed onto a manager, ByteTrack reset its Kalman IDs in Chunk 2 and lost the selected player.

- *Idea 1 (Rejected / Insufficient):* Stitch the last decoded frame of Chunk `k` onto the first frame of Chunk `k+1`. This preserved raw ByteTrack IDs only when the target stayed uninterrupted across the exact cut boundary — it failed completely whenever a broadcast cut, camera whip-pan, or player occlusion occurred inside a chunk.
- *Idea 2 (Implemented Breakthrough):* We kept a `1.0–1.5 s` chunk frame overlap **plus** engineered a **3-Layer Identity Gallery** (`target_reid.py`):
  1. Grass-masked upper-torso HSV histograms and median CIELAB color vectors.
  2. **Local FP16 SigLIP Vision-Language Embeddings** extracted from the selected player's initial crop and re-audited every `5.0 seconds` (`SIGLIP_AUDIT_INTERVAL`) as well as on every candidate stitch.
  3. **Team Lock Exclusion:** Exclude `goalkeeper` and `referee` boxes before running `k=2` CIELAB jersey clustering, pin the target's team centroid across every chunk, and strictly count dribbles only past **opponents** rather than teammates.

### 3.3 The Phantom 35.49 km/h Sprint Bug
Early calibrated runs on the 30-second Bundesliga clip (`08fd33_0.mp4`) reported an implausible `35.49 km/h` top sprint and `15.41 km/90`. Tracing projected coordinates frame-by-frame revealed two compounding causes:
- Running 32-keypoint homography detection (`calibration`) only every `0.5 s` and propagating between anchors using forward-only optical flow accumulated `0.3–0.5 m` of drift before snapping back sharply at each new keypoint anchor.
- Differentiating across single `1/15 s` steps multiplied `0.16 m` pixel jitter by `15x`!

**Solution (`pitch_calib.py`):** We replaced one-way propagation with **bidirectional anchor blending** (propagating forward from anchor $t_L$ and backward from $t_R$, then blending linearly across $[0,1]$), smoothed trajectories strictly inside continuous visible tracks using a 3-point median + `0.48 s` rolling mean, applied a `0.04 m` stationary deadband, and measured velocity over `0.28 s` finite chords using the 98.5th percentile. Peak speed settled immediately at a physically realistic `27.9 km/h`.

### 3.4 Concurrency on Windows NTFS (`WinError 5`)
On Linux, `os.replace()` swaps `status.json` cleanly even while another process reads it. On Windows 11 NTFS, however, React polling `GET /api/jobs/{job_id}` every second collided with background GPU writes and crashed long runs with `PermissionError: [WinError 5]`. Wrapping writes inside an in-memory `threading.RLock` status cache (`cv_worker.py`) with a 15-attempt backoff + direct-write fallback eliminated contention with zero slowdown.

---

## 4. Phase IV — Taming LLMs Without Losing Statistical Integrity

When we integrated language models into `/agent` and `/studio`, we hit every modern LLM reliability failure firsthand:
- Hand-rolled `urllib` Gemini calls hardcoded short deadlines that threw HTTP `400 INVALID_ARGUMENT` (`"Manually set deadline 8s is too short"`).
- Free OpenRouter and NVIDIA NIM reasoning models (such as `kimi-k3.1-pro` and `deepseek-r1`) routinely timed out at `35 s` because chain-of-thought reasoning took `60–110 s`.
- Asking an LLM directly *"Find players like Messi in Egypt"* without grounding produced plausible-sounding fictional statistics or hallucinated ratings.
- Sending `"اهلا"` (`hello`) in Arabic while ASCII normalization stripped non-Latin characters reduced the query to `""` and accidentally matched row `#0` (**Agustín Cardozo**)!

The final architecture turned these failures into strict invariants:
1. **LiteLLM Router + Live Model Combobox (`llm_router.py`):** Unified 10 providers behind one adapter with dynamic timeout scaling (`>= 120 s` for reasoning models) and a live searchable `/models` dropdown so users see immediately which models exist or have been deprecated.
2. **Allowlisted 7-Tool Agency + Local Bilingual RAG (`conversational_agent.py`, `scouting_rag.py`):** Instead of trusting the LLM with raw math or open SQL, the agent can *only* invoke seven validated Python tools backed by our Local TF-IDF index and Models 1–3 — with an identical deterministic offline engine when zero API key is active.

> **Checkpoint for Students:** Think through every phase above using one question: *Was the breakthrough a bigger neural network, or a cleaner system boundary?* Across MNAR imputation, dual datasets, 60-second CV chunking, bidirectional homography blending, Windows `RLock` caching, and tool-constrained agents, every major leap came from respecting the physics of data, geometry, and hardware rather than stacking complexity blindly.
