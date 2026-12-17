# Chapter 5 — Conversational AI Scouting Agency & Local Hybrid RAG

> **Status:** `Implemented` · Verified against commit `b63b4ae`  
> **Primary Source Files:** [`backend/app/services/scouting_rag.py`](../backend/app/services/scouting_rag.py), [`backend/app/services/conversational_agent.py`](../backend/app/services/conversational_agent.py), [`backend/app/services/llm_router.py`](../backend/app/services/llm_router.py), [`frontend/src/app/agent/page.tsx`](../frontend/src/app/agent/page.tsx), [`frontend/src/components/AgentMarkdown.tsx`](../frontend/src/components/AgentMarkdown.tsx)

---

## 5.1 Why Vanilla LLMs Fail at Football Scouting (and How RAG + Tool Calling Fixes It)

If you ask a standard LLM *"Give me a player similar to Lionel Messi in the Egyptian Premier League under age 25 with exact goals/90 and rating"*, it suffers from **three fatal failures**:
1. **Stale Parametric Knowledge:** The LLM does not know 2025/26 Egyptian Premier League squads or current per-90 stats.
2. **Numerical Hallucination:** LLMs predict plausible-sounding numbers (`0.42 goals/90`, `7.18 rating`) that do not exist in any real database.
3. **No Geometric Similarity Space:** Text transformers cannot run our trained 43-D Hybrid Metric Autoencoder (`Model 2`) inside their weights.

**New Galácticos** turns the LLM into a **tool-augmented Scouting Agency** grounded in our local datasets, our 3 ML models, and our **Local Bilingual Hybrid RAG Index**:

![New Galácticos Conversational AI Scouting Agency: Local RAG + 7 Allowlisted Tools](figures/09_rag_and_agent_tool_loop.png)

---

## 5.2 Local Bilingual TF-IDF RAG Engine (`scouting_rag.py`)

### Mathematical Formulation
To keep startup fast (`< 0.6 s`) and memory tiny with zero external vector database overhead, `ScoutingRAGIndex` builds two sublinear n-gram (`1..2`) TF-IDF sparse matrices over:
1. **Knowledge & Methodology Chunks:** Curated model cards + chunked sections of `docs/` (`ML_MODELS_REFERENCE.md`, `ARCHITECTURE.md`, `CV_PIPELINE_AND_OPERATIONS.md`).
2. **Unified Player Profiles:** All 7,033 API FB + high-signal NextGen player records (`name`, `team`, `league`, `country`, `position`, `age`, `u23` tag, `value €M`, `rating`).

For term $t$ in document $d$ across corpus size $N$ with document frequency $\text{df}(t)$:
$$\text{tf}_{\text{sub}}(t, d) = \begin{cases} 1 + \ln \text{tf}(t, d) & \text{if } \text{tf}(t, d) > 0 \\ 0 & \text{otherwise} \end{cases}, \qquad \text{idf}(t) = \ln\!\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$$
Every document vector $\mathbf{v}_d$ is $\ell_2$-normalized ($\|\mathbf{v}_d\|_2 = 1$), so retrieval is an exact sparse inner product:
$$\text{score}(q, d) = \frac{\mathbf{v}_q^\top \mathbf{v}_d}{\|\mathbf{v}_q\|_2 \|\mathbf{v}_d\|_2} \in [0, 1]$$

### Bilingual Arabic ↔ English Query Expansion
Because player records and documentation are stored primarily in Latin characters while users often ask in Arabic (*"لاعب مشابه لميسي في الدوري المصري تحت 24"*), `_expand_query_bilingual()` and `PlayerCSVRepository.expand_geo_aliases()` expand Arabic scouting terms (`المصري` → `Egypt EGY Premier League`, `جناح` → `FWD FW winger LW RW`, `ميسي` → `Lionel Messi`, etc.) before vectorizing!

---

## 5.3 Multi-Turn LiteLLM Tool-Calling Loop & 7 Allowlisted Tools

`run_scouting_agent_chat()` orchestrates up to `max_tool_rounds = 4` turns via **LiteLLM** (`llm_router.py`), supporting **10 providers** out of the box (Gemini Free, Groq Free, NVIDIA NIM, OpenRouter, Cerebras Free, Mistral Free, SambaNova Free, HuggingFace Free, Local Ollama, and OpenAI) with automatic timeout scaling for slow reasoning models (`kimi`, `deepseek-r1`, `qwen3`, `o1`/`o3`).

| Tool Name | Purpose & Grounded Data Source | Key Validated Arguments |
|---|---|---|
| `find_similar_players` | Runs **Model 2** cosine similarity with server-side filters across API FB + NextGen | `player_name`/`player_id`, `dataset`, `league`, `country`, `min_age`, `max_age`, `max_value_m`, `tactical_role` |
| `search_players` | Structured search & sorting over 7,033 API FB or 17,724 NextGen players | `q`, `dataset`, `league`, `country`, `position_group`, `tactical_role`, `max_age`, `max_value_m`, `min_rating` |
| `get_player_profile` | Executes full Models 1–3 + Decision Score + 41-feature audit for one player | `player_id` or `player_name`, `dataset` |
| `compare_players` | Builds structured 2–4 player head-to-head comparison (stats, roles, xRating, €M) | `player_names` or `player_ids` |
| `build_budget_xi` | Constructs an optimal Starting XI under budget, age, and optional league/country | `formation` (`4-3-3`, `4-2-3-1`, `3-4-3`), `budget_m`, `max_age`, `league`, `country` |
| `rag_scouting_search` | Retrieves grounded methodology chunks & semantic player matches from `ScoutingRAGIndex` | `query`, `top_k` |
| `web_scout_player` | Live ESPN Soccer API fallback when a player is absent/outdated in local CSVs | `player_name`, `club_hint` |

### Graceful Fallback Architecture (Zero Downtime)
1. **Tool-Calling Fallback:** If a configured external LLM model rejects the `tools` parameter (e.g., an endpoint without native function calling), the agent retries once as a direct chat completion enriched with pre-fetched RAG snippets.
2. **Deterministic Offline Grounded Agent:** If no external API key is configured — or an external API returns `429 Quota Exceeded` or times out — `_run_offline_deterministic_agent()` parses Arabic/English intents (greetings, similarity queries, comparisons, Budget XI, filtered searches, RAG methodology) and runs the **exact same 7 verified backend tools**, guaranteeing 100% grounded answers even completely offline!

---

## 5.4 ChatGPT-Grade Conversational UX (`agent/page.tsx` & `AgentMarkdown.tsx`)

The frontend `/agent` workspace delivers a clean, distraction-free conversational experience:
- **Zero Raw Markdown:** Custom XSS-safe `<AgentMarkdown />` renders headings, bold text, inline metric pills, ordered/unordered lists, blockquotes, fenced code blocks, and Markdown tables.
- **Collapsible Tool Disclosure:** Every assistant turn collapses executed tools into an interactive pill (*"Used 1 tool · find similar players ▾"*), expanding on click to show exact tool trace summaries and RAG sources.
- **Rich Structured Widgets Below Prose:** Ranked player similarity cards (with visual similarity progress bar, photo, rating, G/90, A/90, €M), interactive side-by-side comparison tables, Copy/Retry action bar, clickable follow-up chips, and a floating multi-line composer (`Enter` to send, `Shift+Enter` for newline).

---

**Next Chapter →** [Chapter 6 — Real Engineering Case Studies & Blameless Postmortems](06-engineering-case-studies-and-postmortems.md)
