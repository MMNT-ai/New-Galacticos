# Chapter 7 — Modern AI Engineering: Conversational Scouting Agency, Local RAG, and Hardware-Aware Computer Vision

The previous chapters established our mathematical models and dataset contracts. This chapter examines the **contemporary AI systems engineering layer** (2024–2026) that turns static models into an interactive, reliable scouting workstation: multi-provider LLM orchestration with **LiteLLM**, bilingual **Local TF-IDF RAG**, a strictly allowlisted **7-Tool Scouting Agency**, **Transformer vs. CNN detector A/B benchmarking**, **Vision-Language ReID (SigLIP)**, and **hardware-adaptive compute scheduling**.

---

## 1. Why Modern AI Systems Fail in Production (and How We Constrained Ours)

When building with Large Language Models and Vision-Language Models, raw capability is rarely the bottleneck — **interface reliability, latency asymmetry, and hallucination control** are. Early prototypes taught us four harsh operational lessons:

1. **Provider Fragmentation:** Free-tier endpoints (Gemini, Groq, NVIDIA NIM, OpenRouter, Cerebras) differ subtly in model prefixes, JSON schema adherence, deprecated model IDs, and timeout semantics.
2. **Reasoning Model Latency Skew:** Standard chat models reply in `1–4 seconds`, whereas chain-of-thought reasoning models (`kimi-k3.1-pro`, `deepseek-r1`, `qwen3`, `o1`/`o3`) routinely spend `45–110 seconds` thinking before emitting their first token. A uniform `35 s` HTTP timeout silently breaks reasoning models while succeeding on fast Flash models.
3. **Numeric Hallucination in Sports Analytics:** Left unconstrained, every frontier LLM will occasionally invent plausible per-90 numbers for an unfamiliar Egyptian Premier League midfielder or cite outdated transfer fees from pre-training weights.
4. **GPU Memory Contention:** Running an embedding vector database or a heavy LLM simultaneously alongside RF-DETR/YOLOv8 + SigLIP on a `4 GB` or `6 GB` laptop GPU triggers immediate `CUDA OutOfMemoryError`.

---

## 2. Unified Multi-Provider AI Hub (`llm_router.py` & `config.py`)

Rather than writing and maintaining ten fragile SDK clients, `llm_router.py` standardizes ten providers (`Gemini`, `Groq`, `OpenRouter`, `NVIDIA NIM`, `Cerebras`, `Mistral`, `SambaNova`, `HuggingFace`, `Ollama Local`, `OpenAI`) behind a single **LiteLLM completion gateway**:

- **Zero-Friction Key Prefix Auto-Detection (`config.py`):** Pasting an API key automatically infers provider defaults (`AIza...` -> Gemini, `gsk_...` -> Groq, `sk-or-...` -> OpenRouter, `nvapi-...` -> NVIDIA NIM, `sk-...` -> OpenAI) and triggers a live round-trip verification test before persisting state in RAM (`_runtime_ai_key`). Keys are never echoed back in full (`mask_secret`) and never written to frontend cookies.
- **Live `/models` Discovery Combobox (`Modals.tsx`):** Because free-tier catalogs retire older models weekly, clicking refresh queries the active provider's live `/models` endpoint so the analyst picks from verified, currently hosted IDs instead of guessing string names.
- **Reasoning-Aware Adaptive Timeouts (`is_slow_reasoning_model`):** Inspecting substrings (`kimi`, `moonshot`, `deepseek-r`, `-r1`, `qwq`, `thinking`, `qwen3`, `o1`/`o3`/`o4`) elevates `timeout >= 120 s` automatically and enables `drop_params=True` so provider-specific OpenAI flags never cause HTTP `400` rejections.

---

## 3. Bilingual Local Hybrid RAG (`scouting_rag.py`)

> **Engineering Intuition — Why Sublinear TF-IDF Beat Heavy Dense Embeddings Here:** Many tutorials default reflexively to downloading a 1 GB dense embedding model + running a standalone vector server. On a 4–6 GB GPU workstation already reserved for broadcast CV, a dense RAG daemon wastes precious VRAM and slows startup. Because our corpus consists of structured methodology documentation (`CURATED_KNOWLEDGE_CHUNKS` + `docs/`) plus `~24,757` structured player strings containing exact club names, leagues, and numeric roles, **sublinear `(1, 2)`-gram TF-IDF cosine retrieval** compiles the entire index in `< 0.6 seconds` on CPU with exact lexical recall!

### How `ScoutingRAGIndex` Handles Arabic + English Queries
When an analyst types *"عايز لاعب شبه ميسي في الدوري المصري تحت 24 سنة"*, raw keyword overlap would miss English CSV tokens (`Lionel Messi`, `Premier League (Egypt)`, `EGY`). Before computing sparse inner product $\mathbf{v}_q^\top \mathbf{v}_d$, `_expand_query_bilingual()` appends canonical catalog expansions (`"الدوري المصري" -> "egypt egy premier league"`, `"مهاجم" -> "fwd attacker"`, `"صانع العاب" -> "playmaker advanced_playmaker_10"`) and `normalize_text()` strips diacritics safely — while explicitly guarding against the `CASE-005` defect where pure Arabic phrases collapsed to `""`.

---

## 4. The Allowlisted 7-Tool Scouting Agency (`conversational_agent.py`)

To achieve **ChatGPT-grade conversational ergonomics** without surrendering mathematical truth, `run_scouting_agent_chat()` orchestrates a bounded **multi-round ReAct / function-calling loop** (`max_rounds = 4`):

```mermaid
flowchart TD
    Q["User Prompt (English or Arabic)"] --> C{"Conversational Greeting<br/>or Analytical Query?"}
    C -- "Casual Greeting" --> G["Direct Natural Reply (0 Tool Calls)"]
    C -- "Scouting / Analytics" --> L["LiteLLM Router + 7 Allowlisted Tools"]
    L -- "Tool Call Emitted" --> T["Execute Verified Python Tool<br/>(Model 1-3 / Dual-Pool / TF-IDF RAG / ESPN)"]
    T --> R["Return Grounded Tool Result + Trace Pill"]
    R --> L
    L -- "No API Key / 429 Quota" --> O["Offline Deterministic Engine (Identical 7 Tools)"]
    O --> F["Structured Cards, Tables & AgentMarkdown UI"]
    L -- "Final Answer" --> F
```

Three design safeguards make this architecture production-trustworthy:
1. **Static Allowlist Over Arbitrary Code Execution:** Unlike open Text-to-SQL or Pandas-REPL agents that invite prompt injection and divide-by-zero crashes, the LLM can only request one of the seven typed Pydantic/JSON functions above. Every metric returned originates from CPU ML bundles or verified CSVs.
2. **Collapsible Transparent Tool Traces (`AgentToolTrace`):** The `/agent` workspace displays every invoked tool chip, compact structured player cards, head-to-head tables, and follow-up suggestion pills (`Compare X vs Y`, `Show full scouting report`) cleanly without exposing raw markdown artifacts.
3. **100% Deterministic Offline Parity:** If an analyst works on a plane with zero API key, or if a free provider throws HTTP `429` mid-session, our deterministic bilingual intent parser routes the exact same Arabic/English queries through the same seven local tools and stamps the engine badge transparently (`Grounded Local Engine (RAG + ML)` vs. `Live LLM`).

---

## 5. Contemporary Computer Vision & Hardware Scheduling (`detector_ab.py`, `target_reid.py`, `hardware_profile.py`)

Alongside the LLM agency, the Computer Vision studio integrates three modern 2023–2025 architectures tuned carefully for consumer hardware:

| Component | Modern Technique Used | Why We Chose It & Practical Engineering Lesson |
|---|---|---|
| **Object Detection (A/B)** | **RF-DETR Nano** (Roboflow Real-Time Detection Transformer, `res=640`, no NMS) **vs. Football-Trained YOLOv8** (`ultralytics`, Roboflow Sports weights) | Giving analysts an interactive A/B toggle (`detector_ab.py`) lets teams benchmark Transformer global attention against single-stage CNN precision on their exact broadcast angle. Note: RF-DETR strictly requires `resolution % 32 == 0` and omits `.optimize_for_inference()` in `rfdetr >= 1.4`. |
| **Visual Re-Identification** | **Google SigLIP (FP16)** Vision Encoder + **CIELAB/HSV Torso Histograms** (`target_reid.py`) | Motion-only ByteTrack fails across broadcast cuts and multi-second occlusions. Running **SigLIP every 5.0 seconds** and on candidate tracklet stitches keeps overhead low while anchoring target identity mathematically via cosine similarity ($\mathbf{e}_{\text{cand}}^\top \mathbf{e}_{\text{anchor}}$) and EMA gallery drift control (`0.85 / 0.15`). |
| **Pitch Calibration** | **32-Keypoint Pitch Homography Model** + Masked Optical Flow + Bidirectional Blending (`pitch_calib.py`) | Detects canonical FIFA pitch intersections automatically without manual corner clicking, validating every RANSAC matrix with a `<= 3.5 m` Leave-One-Out Cross-Validation gate before blending left/right anchors. |

### Exact Hardware Budget Equations (`hardware_profile.py`)
To adapt dynamically between a **4 GB NVIDIA Quadro T2000**, a **6 GB RTX 3050**, or an **8 GB+ desktop card**, `compute_cv_plan()` computes peak memory requirements analytically before launching any chunk:

$$\text{VRAM}_{\text{peak}} \approx 0.45\text{ GB} + B \cdot \left(\frac{R}{640}\right)^2 \cdot 0.36\text{ GB}$$

$$\text{RAM}_{\text{chunk}} \approx \frac{(T_{\text{chunk}} + T_{\text{overlap}}) \cdot f_{\text{eff}} \cdot W_{\text{work}} \cdot \left(\frac{9}{16} W_{\text{work}}\right) \cdot 3\text{ bytes}}{1024^3}$$

where $B \in \{2,4,6,8\}$ is batch size, $R \in \{512, 640, 768\}$ is detector input resolution, $T_{\text{chunk}} \in \{45, 60\}\text{ s}$, $T_{\text{overlap}} \in \{1.0, 1.5\}\text{ s}$, $f_{\text{eff}}$ is effective sampled framerate (`8–20 fps`), and $W_{\text{work}} \in \{960, 1280, 1440\}$ caps decoded frame width in RAM (saving `55–85%` host memory vs. raw 1080p/4K frames with zero drop in normalized detector precision).

| Profile Tier | Target Hardware Envelope | Detector Input / Batch | Chunk / Overlap | Sample FPS (`45–600s` / `>600s`) | Work / Overlay Width & CRF |
|---|---|---:|---:|---:|---:|
| **`low`** | `< 3.5 GB` VRAM or CPU / `< 8 GB` RAM | `512 px` / `B=1–4` | `45 s` / `1.0 s` | `10` / `8 fps` | `960 px` / `640 px`, CRF `30` |
| **`medium`** | `3.5–5.5 GB` VRAM (Quadro T2000 `4 GB`), `8+ GB` RAM | `640 px` / `B=4–6` | `60 s` / `1.0 s` | `15` / `10 fps` | `1280 px` / `854 px`, CRF `28` |
| **`high`** | `>= 5.5 GB` VRAM (RTX 3050 `6 GB` / `8 GB+`), `14+ GB` RAM | `640–768 px` / `B=8` | `60 s` / `1.5 s` | `20` / `12 fps` | `1280–1440 px` / `960 px`, CRF `26` |

---

> **Checkpoint for Students & Practitioners:** Notice how every modern technique here (**LiteLLM**, **TF-IDF RAG**, **Tool Calling**, **RF-DETR**, **SigLIP**) earns its place through **system engineering trade-offs**, never hype. Next time you design an AI system, ask: *(1) Which model runs on CPU vs. GPU? (2) What happens on a 120-second reasoning timeout or HTTP 429? (3) Can an unconstrained LLM fabricate a number, and how does an allowlisted tool schema stop it?*
