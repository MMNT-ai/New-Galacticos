# Roadmap, Technical Debt, and Open Questions

## 1. Tracked Technical Debt (`Verified`)

| Debt ID | Component | Observed Evidence | Recommended Action |
|---|---|---|---|
| `TD-01` | `ML Project/artifacts/` | `scikit-learn 1.9.0` vs `1.9.1` unpickle `InconsistentVersionWarning` during `pytest`. | Re-export preprocessing transformers on a pinned `scikit-learn` minor version during next scheduled retraining. |
| `TD-02` | `backend/app/services/cv_service.py:438` | `FutureWarning`: `supervision.ByteTrack` deprecated since `v0.28.0` and removed in `v0.31.0`. | Migrate tracking initialization to the replacement `trackers` package before lifting `<0.31.0` upper bound. |
| `TD-03` | `frontend/` | No automated Jest/Vitest component tests or Playwright browser E2E test suite exists in `frontend/package.json`. | Add smoke E2E specs verifying Explorer filtering, `/agent` rendering, and cookie persistence. |
| `TD-04` | `backend/data/jobs/` | Completed CV job directories have no automated disk quota or TTL cleanup policy. | Add an opt-in retention cleanup endpoint or background sweeper when disk free space drops below threshold. |
| `TD-05` | `backend/app/main.py` | No containerization (`Dockerfile` / `docker-compose.yml`) or CI workflow (`.github/workflows/`) exists in the repository. | Add a GitHub Actions workflow running `pytest` + `npm run build` on pull requests. |

---

## 2. Candidate Future Enhancements (Not Implemented — Roadmap Only)

- **Goalkeeper ML Suite:** Train a dedicated goalkeeper role classifier and shot-stopping model on GK-specific metrics (`saves_per90`, `psxg_minus_ga`, `sweeper_actions`) rather than routing GKs around outfield models.
- **Multi-Player Full-Match CV Aggregation:** Extend `cv_service.py` from single-target track scouting to team-wide 22-player tactical pass-network and pressing-intensity extraction.
- **Multi-User Authentication Layer:** Introduce OAuth2 / JWT middleware and disable arbitrary local-path ingestion (`analyze-path`) if the platform transitions from single-workstation local deployment to a hosted club server.

---

## 3. Open Questions Register (`Unknown`)

1. **Commercial Data Licensing (`OQ-01`):** Upstream redistribution terms for the API-Football derived CSV and NextGen CSV have not been formally reviewed for commercial SaaS resale.
2. **Ultralytics AGPL-3.0 Compliance (`OQ-02`):** If distributed as a closed-source networked service, confirm whether to purchase an Ultralytics commercial license or standardize strictly on Apache-2.0 detectors (`RF-DETR`).
3. **Code Coverage Baseline (`OQ-03`):** Exact line and branch coverage percentage across `backend/app/` and `pitch-replay/` has not yet been measured with `pytest-cov`.
4. **WCAG 2.1 AA Accessibility Verification (`OQ-04`):** Keyboard focus ordering and screen-reader labels across interactive SVG charts (`DualRadarChart`, `PitchHeatmap`) have not yet been audited with assistive technology.
