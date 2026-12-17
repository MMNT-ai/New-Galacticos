# New Galacticos Technical Documentation

**Document ID:** `NG-DOC-2.0`  
**System Version:** `2.0.0` (verified against repository state following commit `b63b4ae`)  
**Verification Date:** `2026-12-17`  
**Primary Sources:** `backend/app/`, `frontend/src/`, `ML Project/`, `pitch-replay/`, `.env.example`, `requirements.txt`, `frontend/package.json`

This directory contains the engineering specification, architectural description, mathematical reference, API contract, operational runbooks, and verification records for the **New Galacticos** football scouting and broadcast video analytics platform. Every quantitative figure, endpoint path, schema field, and test result recorded here was verified directly against the repository files and live local services. Items that cannot be confirmed from the repository are marked `Assumption`, `Unknown`, or `Not applicable`.

---

## Documentation Map

| Section | Directory / File | Contents |
|---|---|---|
| **00. Project Overview** | [00-project-overview/preface-and-authors.md](00-project-overview/preface-and-authors.md) | Preface, authors' note (Khaled Rabbah & Mohamed Mostafa), and colophon |
| | [00-project-overview/project-story-and-evolution.md](00-project-overview/project-story-and-evolution.md) | Engineering journey: ideas, dead ends, bugs encountered, and architectural breakthroughs |
| | [00-project-overview/business-and-market-strategy.md](00-project-overview/business-and-market-strategy.md) | Football recruitment economics, transfer ROI, competitive comparison, and deployment tiers |
| | [00-project-overview/executive-summary.md](00-project-overview/executive-summary.md) | System purpose, core capabilities, technology inventory, and evidence ledger |
| | [00-project-overview/scope-and-glossary.md](00-project-overview/scope-and-glossary.md) | Scope boundaries, explicit exclusions, constraints, and technical glossary |
| **01. Requirements** | [01-requirements/requirements-specification.md](01-requirements/requirements-specification.md) | Functional (`FR-*`) and non-functional (`NFR-*`) requirements, primary use cases |
| | [01-requirements/traceability-matrix.md](01-requirements/traceability-matrix.md) | Requirement-to-module-to-test traceability matrix |
| **02. Architecture** | [02-architecture/arc42.md](02-architecture/arc42.md) | Tailored arc42 architecture description (context, building blocks, quality, risks) |
| | [02-architecture/c4-and-runtime-views.md](02-architecture/c4-and-runtime-views.md) | C4 context/container views, async CV state machine, sequence and deployment views |
| | [02-architecture/decisions/architecture-decision-records.md](02-architecture/decisions/architecture-decision-records.md) | Architectural Decision Records (`ADR-001` through `ADR-006`) |
| **03. Design & Algorithms** | [03-design/module-design.md](03-design/module-design.md) | Complete module inventory with verified line counts and dependency contracts |
| | [03-design/ml-and-cv-mathematics.md](03-design/ml-and-cv-mathematics.md) | Mathematical formulations for Models 1-3, Decision Engine, CV geometry, and RAG |
| | [03-design/agent-and-modern-ai-stack.md](03-design/agent-and-modern-ai-stack.md) | Modern AI systems: LiteLLM hub, Local bilingual RAG, 7-tool agency, SigLIP ReID & GPU budgets |
| **04. API Contracts** | [04-api/openapi.yaml](04-api/openapi.yaml) | Exported OpenAPI 3.1 specification (31 routes, 61 schemas from live FastAPI) |
| | [04-api/api-guide.md](04-api/api-guide.md) | Endpoint reference, request/response conventions, error handling, and examples |
| **05. Data Architecture** | [05-data/data-model-and-datasets.md](05-data/data-model-and-datasets.md) | Dual-pool dataset cards, entity relationships, and storage lifecycle |
| | [05-data/feature-contract-and-mnar.md](05-data/feature-contract-and-mnar.md) | Exact 41-feature ML schema, formulas, MNAR rules, and worked calculation |
| **06. UI / UX** | [06-ui-ux/user-journeys.md](06-ui-ux/user-journeys.md) | End-to-end user journeys, state persistence, RTL/LTR and accessibility notes |
| | [06-ui-ux/screen-catalogue.md](06-ui-ux/screen-catalogue.md) | Live application screen catalogue with captured screenshots |
| **07. Security & Risk** | [07-security/security-and-threat-model.md](07-security/security-and-threat-model.md) | Trust boundaries, STRIDE threat analysis, secret isolation, upload validation |
| | [07-security/risk-register.md](07-security/risk-register.md) | Active technical, operational, licensing, and model risks |
| **08. Testing & Quality** | [08-testing/test-strategy-and-evidence.md](08-testing/test-strategy-and-evidence.md) | Test architecture, exact executed commands, 25/25 verified outcomes, and warnings |
| **09. Operations** | [09-operations/local-development-and-config.md](09-operations/local-development-and-config.md) | Environment setup, verified configuration variable table, hardware tiers |
| | [09-operations/runbooks.md](09-operations/runbooks.md) | Startup, shutdown, GPU recovery, job inspection, and incident procedures |
| **10. User & Student Guides** | [10-guides/tutorials-and-labs.md](10-guides/tutorials-and-labs.md) | Step-by-step reproducible engineering labs and API walkthroughs |
| | [10-guides/troubleshooting-and-faq.md](10-guides/troubleshooting-and-faq.md) | Verified diagnostic procedures and frequently asked engineering questions |
| **11. Governance** | [11-governance/engineering-case-studies.md](11-governance/engineering-case-studies.md) | Documented production defects (`CASE-001` through `CASE-006`) and fixes |
| | [11-governance/roadmap-and-debt.md](11-governance/roadmap-and-debt.md) | Known gaps, technical debt, dependency warnings, and open questions |
| | [11-governance/quality-audit-and-coverage.md](11-governance/quality-audit-and-coverage.md) | Coverage matrix, 10-dimension quality assessment, bibliography, and source map |
| | [11-governance/references-and-bibliography.md](11-governance/references-and-bibliography.md) | Complete academic papers, sports CV benchmarks, and AI engineering bibliography |
| **Assets** | [assets/figure-register.md](assets/figure-register.md) | Index of editable Mermaid sources, rendered figures, and live screenshots |

---

## Printable Monograph Edition

The full documentation set is also compiled into a single paginated reference document:

- [New_Galacticos_Complete_Technical_Reference.pdf](New_Galacticos_Complete_Technical_Reference.pdf)

---

## Reading Paths by Role

- **Software Engineer onboarding to the repository:** Read `00-project-overview/executive-summary.md`, `02-architecture/arc42.md`, `03-design/module-design.md`, and `09-operations/local-development-and-config.md`.
- **ML / Data Science practitioner or reviewer:** Read `05-data/feature-contract-and-mnar.md`, `03-design/ml-and-cv-mathematics.md`, `08-testing/test-strategy-and-evidence.md`, and `11-governance/engineering-case-studies.md`.
- **Computer Vision engineer or student:** Read `02-architecture/c4-and-runtime-views.md`, `03-design/ml-and-cv-mathematics.md` (Section 4), `06-ui-ux/screen-catalogue.md`, and `11-governance/engineering-case-studies.md` (`CASE-002` through `CASE-004`).
- **Academic reviewer or technical auditor:** Read the Evidence Ledger in `00-project-overview/executive-summary.md`, `01-requirements/traceability-matrix.md`, `07-security/security-and-threat-model.md`, and `11-governance/quality-audit-and-coverage.md`.
