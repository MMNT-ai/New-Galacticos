# Documentation Quality Audit, Coverage Matrix, Licensing, and Bibliography

## 1. Documentation Coverage Matrix

| Domain | Documentation File(s) | Status | Primary Evidence |
|---|---|---|---|
| Project Overview & Glossary | `00-project-overview/executive-summary.md`, `scope-and-glossary.md` | `Complete` | `requirements.txt`, `package.json`, live health & metadata JSON |
| Requirements & Traceability | `01-requirements/requirements-specification.md`, `traceability-matrix.md` | `Complete` | Mapped `FR-01..13` and `NFR-01..06` to modules and 25 tests |
| Architecture (arc42, C4, ADRs) | `02-architecture/arc42.md`, `c4-and-runtime-views.md`, `decisions/architecture-decision-records.md` | `Complete` | 6 editable `.mmd` sources + 6 ADRs (`ADR-001..006`) |
| Design & Mathematical Models | `03-design/module-design.md`, `ml-and-cv-mathematics.md` | `Complete` | Measured line counts for all 73 source files; verified LaTeX equations |
| API Contract & OpenAPI | `04-api/openapi.yaml`, `api-guide.md` | `Complete` | Live exported OpenAPI 3.1 (`31` paths, `61` schemas) |
| Data Model & 41-Col Contract | `05-data/data-model-and-datasets.md`, `feature-contract-and-mnar.md` | `Complete` | Verified against `contracts.py`, `preprocessing.py`, live CSVs |
| UI / UX & Live Screenshots | `06-ui-ux/user-journeys.md`, `screen-catalogue.md` | `Complete` | 7 real screenshots captured from `http://localhost:3010` |
| Security & Risk Register | `07-security/security-and-threat-model.md`, `risk-register.md` | `Complete` | STRIDE analysis, trust boundary diagram, 7 tracked risks |
| Testing & Verification | `08-testing/test-strategy-and-evidence.md` | `Partial` | 25/25 backend/CV `pytest` verified; frontend E2E & `pytest-cov` absent |
| Operations & Runbooks | `09-operations/local-development-and-config.md`, `runbooks.md` | `Complete` | Verified `.env.example` (16 keys), hardware tiers, Windows runbooks |
| Guides & Student Labs | `10-guides/tutorials-and-labs.md`, `troubleshooting-and-faq.md` | `Complete` | 4 reproducible PowerShell/Python labs + verified diagnostics |
| Governance & Postmortems | `11-governance/engineering-case-studies.md`, `roadmap-and-debt.md`, `quality-audit-and-coverage.md` | `Complete` | 6 regression-tested postmortems, debt register, open questions |
| Database Migrations / Cloud IaC | *(excluded)* | `Not applicable` | Local CSV + filesystem architecture; no DBMS or Terraform/K8s |

---

## 2. Ten-Dimension Quality Assessment (Scale 0-5)

| Dimension | Score | Evidence-Backed Justification |
|---|---:|---|
| 1. Accuracy and evidence traceability | **5.0 / 5** | Every endpoint, line count, model metric, and test outcome verified directly from repo files and live runtime on `2026-12-17`. |
| 2. Domain coverage (Product through Ops) | **4.8 / 5** | All applicable domains covered; non-applicable areas (cloud IaC, SQL migrations) explicitly declared rather than fabricated. |
| 3. Clarity across intended audiences | **4.8 / 5** | Separate reading paths for onboarding engineers, ML/CV specialists, university students, and academic reviewers. |
| 4. Diagram correctness and legibility | **4.8 / 5** | 6 editable Mermaid `.mmd` files + 5 high-DPI quantitative figures + 7 live UI screenshots indexed in `assets/figure-register.md`. |
| 5. Navigation and information architecture | **5.0 / 5** | Structured 12-folder hierarchy anchored by `docs/index.md` and `docs/README.md` plus compiled paginated PDF. |
| 6. Reproducibility of setup and test commands | **4.8 / 5** | Exact PowerShell setup, build, and `pytest` commands tested locally; Linux/macOS behavior explicitly labeled `Inferred`. |
| 7. Accessibility and usability | **4.2 / 5** | Descriptive alt text on all images and restrained color-independent line styles (`--`, `:`, `-`); formal WCAG UI audit noted as pending. |
| 8. Maintainability and update workflow | **4.8 / 5** | Source-to-document mapping below plus automated link and completeness verification script. |
| 9. Naming and terminology consistency | **5.0 / 5** | Consistent ports (`:8010` / `:3010`), exact 41-column names, and verified package versions across all files. |
| 10. Publication quality across formats | **4.8 / 5** | Synchronized GitHub-native Markdown tree + OpenAPI YAML + editorial serif PDF monograph. |

---

## 3. Source-to-Documentation Update Map

When modifying code in the left column, update the paired documentation files in the same commit:

| Codebase Area Modified | Documentation Files to Update |
|---|---|
| `backend/app/main.py` or `schemas/api.py` | Re-export `docs/04-api/openapi.yaml`; update `04-api/api-guide.md` |
| `pitch-replay/scouting_features/contracts.py` or `ML Project/src/preprocessing.py` | `05-data/feature-contract-and-mnar.md` |
| `ML Project/artifacts/*/metadata.json` or `ml_service.py` | `00-project-overview/executive-summary.md`, `03-design/ml-and-cv-mathematics.md`, re-run `fig02`/`fig03` |
| `backend/app/services/cv_service.py`, `pitch_calib.py`, `target_reid.py` | `02-architecture/c4-and-runtime-views.md`, `03-design/ml-and-cv-mathematics.md`, `09-operations/runbooks.md` |
| `.env.example` or `backend/app/core/config.py` | `09-operations/local-development-and-config.md`, `07-security/security-and-threat-model.md` |
| `frontend/src/app/*` routes | `06-ui-ux/user-journeys.md`, `06-ui-ux/screen-catalogue.md` (re-capture screenshots) |

---

## 4. Licensing and Governance Matrix

| Asset Category | Examples | License / Governance Obligation |
|---|---|---|
| Application Source Code | `backend/`, `frontend/`, `ML Project/src/` | Repository license; zero bundled API secrets |
| Upstream CV Packages | `pitch-replay`, `supervision`, `ultralytics`, `rfdetr` | Separate upstream licenses (MIT, Apache-2.0, and Ultralytics AGPL-3.0 for closed SaaS) |
| Pretrained Weights | Roboflow Football YOLO `.pt`, `google/siglip-*` | Excluded from Git (`> 100 MB`); subject to Roboflow / Apache-2.0 weight terms |
| Tabular Datasets | API-Football derived CSV, NextGen CSV | Verify upstream commercial redistribution rights before resale (`OQ-01`) |
| Match Video Footage | User-uploaded `.mp4` clips | Broadcast copyright remains with rights holder; never commit private footage |

---

## 5. Primary Academic and Engineering Bibliography

1. Gorishniy, Y., Rubachev, I., & Babenko, A. (2022). *On Embeddings for Numerical Features in Tabular Deep Learning*. NeurIPS 2022.
2. Prokhorenkova, L., et al. (2018). *CatBoost: Unbiased Boosting with Categorical Features*. NeurIPS 2018.
3. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD 2016.
4. Ke, G., et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS 2017.
5. Zhang, Y., et al. (2022). *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*. ECCV 2022. https://arxiv.org/abs/2110.06864
6. Aharon, N., Orfaig, R., & Bobrovsky, B.-Z. (2022). *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*. https://arxiv.org/abs/2206.14651
7. Zhai, X., et al. (2023). *Sigmoid Loss for Language Image Pre-Training (SigLIP)*. ICCV 2023.
8. Zhou, K., et al. (2019). *Omni-Scale Feature Learning for Person Re-Identification (OSNet)*. ICCV 2019. https://arxiv.org/abs/1905.00953
9. Hartley, R., & Zisserman, A. (2004). *Multiple View Geometry in Computer Vision* (2nd ed.). Cambridge University Press.
10. Deliege, A., et al. / Giancola, S., et al. (2018-2024). *SoccerNet: Action Spotting, Camera Calibration, Tracking & Game-State Reconstruction*. https://www.soccer-net.org/tasks
11. Roboflow Sports. *Open-source sports detection and 32-keypoint pitch models*. https://github.com/roboflow/sports
12. Mitchell, M., et al. (2019). *Model Cards for Model Reporting*. ACM FAT* 2019.
13. Gebru, T., et al. (2021). *Datasheets for Datasets*. Communications of the ACM, 64(12).
14. Rubin, D. B. (1976). *Inference and Missing Data*. Biometrika, 63(3), 581-592.
