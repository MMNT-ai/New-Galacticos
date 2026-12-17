# Modern AI Engineering: Conversational Scouting Agency, Local RAG, and Hardware-Aware Computer Vision

The previous chapter established our mathematical formulations across Models 1–3 and video kinematics. This chapter shifts to the **contemporary AI systems layer**: multi-provider LLM orchestration via **LiteLLM**, bilingual **Local TF-IDF RAG**, a statically allowlisted **7-Tool Scouting Agency**, **Transformer vs. CNN detector A/B benchmarking**, **Vision-Language ReID (SigLIP)**, and **hardware-adaptive GPU/RAM scheduling**.

Every design is presented through three distinct lenses: general systems engineering principles, the upstream library or model behavior (`litellm`, `rfdetr`, `ultralytics`, `google/siglip-base-patch16-224`, `scikit-learn`), and our measured implementation inside New Galacticos.

---

## 1. Operational Failure Modes That Shaped the Design

Prototype testing on free cloud endpoints and 4 GB / 6 GB laptop GPUs exposed four recurring operational failures before architectural guardrails were put in place:

1. **Provider Fragmentation:** Free-tier endpoints (Gemini, Groq, NVIDIA NIM, OpenRouter, Cerebras) diverge on model name prefixes, supported sampling flags (`drop_params`), deprecation cadences, and HTTP timeout behavior.
2. **Reasoning Model Latency Skew:** Non-thinking chat models answer in `1–4 seconds`, whereas chain-of-thought reasoning models (`kimi-k3.1-pro`, `deepseek-r1`, `qwen3`, `o1`/`o3`) routinely spend `45–110 seconds` deliberating before emitting a first token. Applying one uniform `35 s` HTTP timeout drops reasoning models mid-thought while passing quick Flash checks.
3. **Unconstrained Numeric Fabrication:** Left without deterministic tools, frontier LLMs invent plausible per-90 figures for lesser-known Egyptian Premier League midfielders or quote stale transfer values from pretraining weights.
4. **GPU Memory Contention:** Co-locating an in-VRAM embedding server or local LLM alongside broadcast object detectors and SigLIP on a `4 GB` NVIDIA Quadro T2000 triggers `CUDA OutOfMemoryError` mid-chunk.

---

## 2. Unified Multi-Provider AI Hub (`llm_router.py` & `config.py`)

Rather than maintaining ten divergent SDK wrappers, `llm_router.py` routes ten providers (`Gemini`, `Groq`, `OpenRouter`, `NVIDIA NIM`, `Cerebras`, `Mistral`, `SambaNova`, `HuggingFace`, `Ollama Local`, `OpenAI`) behind a single **LiteLLM completion gateway**:

- **Key-Prefix Auto-Detection (`config.py`):** Pasting an API key infers provider defaults (`AIza...` $\to$ Gemini, `gsk_...` $\to$ Groq, `sk-or-...` $\to$ OpenRouter, `nvapi-...` $\to$ NVIDIA NIM, `sk-...` $\to$ OpenAI) and triggers a live connectivity verification probe before updating in-memory state (`_runtime_ai_key`). Secrets are masked via `mask_secret` on readback and are never persisted in browser cookies.
- **Live `/models` Discovery Combobox (`Modals.tsx`):** Because free provider catalogs rotate hosted IDs weekly, refreshing pulls live available model names directly from the active provider's `/models` endpoint rather than forcing exact string memorization.
- **Adaptive Reasoning Timeouts (`is_slow_reasoning_model`):** Substring matching (`kimi`, `moonshot`, `deepseek-r`, `-r1`, `qwq`, `thinking`, `qwen3`, `o1`/`o3`/`o4`) automatically raises the gateway timeout so long reasoning chains finish without false errors, while enabling `drop_params=True` prevents HTTP `400` failures on strict OpenAI-compatible relays.

---

## 3. Bilingual Local Sublinear RAG (`scouting_rag.py`)

> **Decision Narrative — Sublinear Sparse TF-IDF vs. Dense Vector Server:**
> **Context:** We needed bilingual methodology retrieval plus name/role lookup over `~24,757` player strings on laptops whose GPU VRAM (`4–6 GB`) is reserved for video CV. **Options Considered:** (A) `sentence-transformers` dense encoder + Qdrant/Chroma service; (B) `scikit-learn` `(1, 2)`-gram sublinear TF-IDF (`8,000` doc terms / `35,000` player terms) built in CPU RAM at startup. **Trade-Off & Revisit Trigger:** Sparse TF-IDF captures exact club names, leagues, and role labels in `< 0.6 s` build time with `0 MB` VRAM, whereas dense retrieval requires GPU/RAM headroom and risks fuzzy near-miss substitutions on player surnames. **We will revisit Option A** only when hosting unstructured multi-page scouting prose exceeds ~100k documents on a dedicated GPU host.

### Worked Bilingual Sublinear TF-IDF Example
When an analyst queries *"عايز لاعب شبه ميسي في الدوري المصري تحت 24 سنة"*, raw character matching against English CSVs finds zero overlap. First, `_expand_query_bilingual()` maps Arabic football tokens onto canonical catalog strings (`"الدوري المصري"` $\to$ `Egypt EGY Premier League`) while `normalize_text()` preserves non-empty checks so empty strings never silently match row `0` (`CASE-005`).

Now take a tiny `N = 4` player index where `"Premier League (Egypt)"` appears in `df = 1` document (`df("egypt") = 1`) and `"Messi"` appears `tf = 3` times in one scout card vs `tf = 1` in another:

1. **Sublinear Term Frequency:** Using Equation `(17)` from Chapter 4 (`sublinear_tf=True`), `tf = 3` becomes $1 + \ln(3) = 2.0986$, whereas `tf = 1` becomes $1 + \ln(1) = 1.0000$ — preventing word repetition from linearizing rank inflation.
2. **Smooth IDF:** Rare token `"egypt"` (`df = 1`) gets $\ln((1+4)/(1+1)) + 1 = 1.9163$, whereas common token `"midfielder"` (`df = 3`) drops to $\ln((1+4)/(1+3)) + 1 = 1.2231$. Exact league filters dominate generic position words deterministically.

---

## 4. The Allowlisted 7-Tool Scouting Agency (`conversational_agent.py`)

To pair natural conversational ergonomics with strict numeric grounding, `run_scouting_agent_chat()` drives a bounded **multi-round function-calling loop** across `7` Pydantic-typed local tools (`AGENT_TOOLS_SCHEMA`):

![Modern AI Layer: Allowlisted 7-Tool Scouting Agent and TF-IDF RAG](../assets/diagrams-rendered/fig10_scouting_agent_fti_rag.png)

*Figure 5.1: Execution flow across bilingual input normalization, LiteLLM / deterministic fallback routing, seven statically allowlisted tools (`_execute_tool`), sparse TF-IDF RAG, and grounded UI payloads.*

### Annotated Allowlist Dispatcher (`backend/app/services/conversational_agent.py#L330-366`)
```python
    """Run an allowlisted agent tool safely and return (human_summary, json_payload)."""
    if name == "find_similar_players":
        pid = args.get("player_id")
        pname = args.get("player_name")
        if not pid and not pname and active_player_id:
            pid = active_player_id
        if pname:
            pname = _normalize_arabic_player_alias(str(pname))
        ref = repo.resolve_player(player_id=pid, player_name=pname, dataset="all")
        if ref is None:
            return f"Player not found: {pname or pid}", {"error": f"Reference player '{pname or pid}' not found in API Football or NextGen datasets."}
        if not ref.ml_supported:
            return f"{ref.name} is a goalkeeper (outside outfield ML models).", {"error": f"{ref.name} is a GK; outfield Model 2 covers DEF/MID/FWD."}
        rep = report_builder(ref.player_id)
        items, ref_role, checked = ml.find_similar_players(
            rep.ml_feature_vector_41,
            repo=repo,
            exclude_name=ref.name,
            exclude_player_id=ref.player_id,
            dataset=dataset,
            league=args.get("league"),
            country=args.get("country"),
            position_group=args.get("position_group"),
            tactical_role=args.get("tactical_role"),
            min_age=args.get("min_age"),
            max_age=args.get("max_age"),
            max_value_eur=max_val_eur,
            min_minutes=int(args.get("min_minutes") or 0),
            same_position_only=bool(args.get("same_position_only", True)),
            limit=min(15, max(1, int(args.get("limit") or 8))),
        )
```

Three architectural guarantees separate this agency from unconstrained Text-to-SQL bots:
1. **Static Function Allowlist:** Only `find_similar_players`, `search_players`, `get_player_profile`, `compare_players`, `build_budget_xi`, `rag_scouting_search`, and `web_scout_player` can run—never arbitrary Python or SQL execution.
2. **External Lookup Strict Validation:** `web_scout_player` and live web look-ups must satisfy strict Pydantic `GroundedPlayerStats` schemas (`gemini_lookup.py` / `espn_soccer.py`) before any derived rate enters Model 1–3.
3. **Zero-Key Offline Parity:** When an external provider returns HTTP `429` or no key is set, the deterministic bilingual parser executes the identical seven local tools and stamps responses `GROUNDED_OFFLINE_AGENT` rather than masking failure as LLM output.

---

## 5. Contemporary Computer Vision & Hardware Scheduling (`detector_ab.py`, `target_reid.py`, `hardware_profile.py`)

Alongside conversational agency, the CV pipeline integrates three 2023–2025 architectures bounded explicitly to `4–6 GB` laptop GPUs:

![ByteTrack, Camera CMC, 5-Zone ReID, and 5s SigLIP Flow](../assets/diagrams-rendered/fig08_reid_bytetrack_siglip_flow.png)

*Figure 5.2: Sequential execution pipeline inside each 60-second video chunk: detector A/B selection, pitch-masked affine CMC, ByteTrack two-stage association, and 5-zone/SigLIP identity verification.*

| Component | Upstream Architecture | Verified Implementation & Constraint Notes |
|---|---|---|
| **Object Detection (A/B)** | **RF-DETR Nano** (Transformer, NMS-free, `res=640`) vs. **Roboflow Football YOLOv8** (`ultralytics`) | Interactive studio toggle (`detector_ab.py`). Verified quirk: `rfdetr >= 1.4` requires `resolution % 32 == 0` and omits `.optimize_for_inference()`. |
| **Visual Re-Identification** | **Google SigLIP** (`siglip-base-patch16-224`, `768-D`) + **5-Zone HSV/CIELAB** (`target_reid.py`) | Motion-only ByteTrack breaks across cuts. Uses strict `Delta E_Lab <= 34.0` kit gate, `alpha = 0.20` (`0.80 / 0.20`) EMA updates, and `5.0 s` periodic SigLIP checks. |
| **Pitch Calibration** | **YOLOv8-Pose 32-Keypoint FIFA Model** + Optical Flow (`pitch_calib.py`) | Runs batched keypoint detection only at `~2 Hz` (`anchor_interval_sec = 0.5`), rejecting any RANSAC fit whose LOOCV reprojection error exceeds `max_loocv_m = 2.8 m` before bidirectional blending. |

### Exact Hardware Memory Model (`hardware_profile.py`)
Before processing chunk 1 on a `4 GB Quadro T2000` or `6 GB RTX 3050`, `compute_cv_plan()` sizes peak detector VRAM and decoded host RAM from explicit resolution and framerate parameters:

$$
\text{VRAM}_{\text{peak}} \approx 0.45\text{ GB} + B \cdot \left(\frac{R}{640}\right)^2 \cdot 0.36\text{ GB}, \qquad
\text{RAM}_{\text{chunk}} \approx \frac{(T_{\text{chunk}} + T_{\text{overlap}}) \cdot f_{\text{eff}} \cdot W_{\text{work}} \cdot \left(\frac{9}{16} W_{\text{work}}\right) \cdot 3}{1024^3}\text{ GiB} \tag{18}
$$

| Profile Tier | Target Hardware Envelope | Detector Input / Batch | Chunk / Overlap | Sample FPS (`45–600s` / `>600s`) | Work / Overlay Width & CRF |
|---|---|---:|---:|---:|---:|
| **`low`** | `< 3.5 GB` VRAM or CPU / `< 8 GB` RAM | `512 px` / `B=1–4` | `45 s` / `1.0 s` | `10` / `8 fps` | `960 px` / `640 px`, CRF `30` |
| **`medium`** | `3.5–5.5 GB` VRAM (Quadro T2000 `4 GB`), `8+ GB` RAM | `640 px` / `B=4–6` | `60 s` / `1.0 s` | `15` / `10 fps` | `1280 px` / `854 px`, CRF `28` |
| **`high`** | `>= 5.5 GB` VRAM (RTX 3050 `6 GB` / `8 GB+`), `14+ GB` RAM | `640–768 px` / `B=8` | `60 s` / `1.5 s` | `20` / `12 fps` | `1280–1440 px` / `960 px`, CRF `26` |

---

## 6. What Has Not Been Measured & Checkpoint Exercises

> **Unknowns & Measurement Gaps:** Formal end-to-end **IDF1 / HOTA identity switch counts** against external multi-camera SoccerNet tracking ground truth have **not** been benchmarked locally (local verification tested stitch continuity and team-lock invariants on `08fd33_0.mp4` and `brazil_vs_france_part_01.mp4`). Similarly, **live cloud LLM accuracy across all 10 external providers** varies with third-party quota and hosted checkpoint revisions.

1. **Memory Budget Calculation:** Using Equation `(18)`, verify peak VRAM and decoded RGB chunk RAM for the `medium` profile (`B=4, R=640, T_chunk=60s, T_overlap=1.0s, f_eff=15, W_work=1280`). Contrast that host RAM against holding raw `1920x1080` uncompressed frames across an uninterrupted 5-minute clip (`4,500` frames).
2. **Allowlist Threat Exercise:** Inspect `_execute_tool()` in `backend/app/services/conversational_agent.py`. Explain why an adversarial prompt inside a player club name cannot execute Python code even if the configured LLM obeys the prompt injection.
