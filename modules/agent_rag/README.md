# `modules/agent_rag/` — Conversational AI Agent, Local RAG & LLM Router

Organized step-by-step in execution order (single source of truth; `services/` contains only thin compatibility aliases):

| Stage | Folder / File | What It Does |
| :--- | :--- | :--- |
| **01** | `step_01_llm_provider_routing/` | `llm_router.py` (unified LiteLLM multi-provider router + failover) & `ai_assistant.py` (scout/coach/executive reports). |
| **02** | `step_02_tool_calling_and_agent_loop/` | `agent/` (`prompts`, `nlp_utils`, `tools`, `offline_engine`, `orchestrator`) & `scouting_agent.py`. |
| **03** | `step_03_local_rag_engine/` | `scouting_rag.py` (zero-cost sublinear TF-IDF Hybrid RAG over docs & players). |
| **04** | `step_04_live_web_scouting_and_grounding/` | `espn_soccer.py` (ESPN live API + Transfermarkt/Wiki) & `lookup/` (`schema`, `feature_mapper`, `web_lookup`). |
| **Guide** | `Agent_and_RAG_Complete_Walkthrough.ipynb` | End-to-end interactive walkthrough notebook covering all 4 stages. |
