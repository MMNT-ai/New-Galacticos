# Chapter 3 — The 3 Production ML/DL Models & Partnership Decision Engine

> **Status:** `Implemented` · Verified against commit `b63b4ae`  
> **Primary Source Files:** [`ML Project/src/dl_models.py`](../ML%20Project/src/dl_models.py), [`ML Project/src/inference.py`](../ML%20Project/src/inference.py), [`backend/app/services/ml_service.py`](../backend/app/services/ml_service.py), [`backend/app/services/scouting_extras.py`](../backend/app/services/scouting_extras.py)

---

## 3.1 Big Picture: Three Questions Every Sporting Director Asks

When evaluating a football player, a club needs three distinct scientific answers — and a single model cannot answer all three cleanly:

1. **Model 1 — Tactical Role Classifier:** *"HOW does this player actually play on the pitch?"* (11 outfield tactical archetypes, plus secondary positional adaptability).
2. **Model 2 — Playing Style Matching:** *"WHO plays most similarly to this player?"* (43-D Hybrid Cosine Similarity across 7,033 API FB + 17,724 NextGen players, filterable by league, country, age, and transfer value).
3. **Model 3 — Age-Blind U23 Breakout & xRating:** *"HOW GOOD is this player's output relative to Senior elite standards — even before they turn 23?"*
4. **Partnership Decision Engine:** Combines tactical clarity, league-adjusted upside, optional calibrated CV physical telemetry, and a sample-size confidence saturation curve into a transparent verdict (`Strong Fit` / `Monitor` / `Pass`).

---

## 3.2 Model 1 — Tactical Role Classifier (`tactical_role_classifier`)

### Plain-Language Intuition
Two players can both be listed as `"MF"` (Midfielder) on a match sheet yet play completely opposite games: N'Golo Kanté (`Defensive_Destroyer`) vs Kevin De Bruyne (`Playmaker`). Model 1 classifies every outfield player into **11 fine-grained roles** strictly constrained within their position group:

- **FWD (4 roles):** `Goal_Threat_Winger`, `Complete_Forward`, `Target_Poacher`, `Creative_Winger`
- **MID (4 roles):** `Playmaker`, `Box_to_Box_Midfielder`, `Deep_Lying_Playmaker`, `Defensive_Destroyer`
- **DEF (3 roles):** `Attacking_Fullback`, `Ball_Playing_Defender`, `Traditional_Defender`

![Model 1 Soft-Voting Ensemble Weights and Verified Holdout Performance](figures/03_model1_tactical_role_ensemble.png)

### Mathematical Architecture

#### 1. Periodic Linear-ReLU (PLR) Deep Tabular Network (`PLRMultiTaskRoleNet`)
Standard MLPs struggle on tabular data because linear layers fail to capture sharp high-frequency thresholds (e.g., `passes_key_per90 > 2.0`). Following Gorishniy et al. (NeurIPS 2022), each scalar feature $x_j \in [-3.5, 3.5]$ is mapped through learnable sinusoidal frequencies $\mathbf{c}_j \in \mathbb{R}^{k}$:
$$\phi_{\text{PLR}}(x_j) = \text{ReLU}\!\left(W_j \begin{bmatrix} \sin(2\pi \mathbf{c}_j x_j) \\ \cos(2\pi \mathbf{c}_j x_j) \end{bmatrix} + \mathbf{b}_j\right)$$
Concatenated with a learned position embedding $e(\text{pos})$, the backbone outputs **two multi-task heads**:
- **Primary Head** $\mathbf{l}^{(1)} \in \mathbb{R}^{11}$: primary tactical role logits.
- **Secondary Adaptability Head** $\mathbf{l}^{(2)} \in \mathbb{R}^{11}$: predicts the strongest alternative role (masking out the argmax primary role).

#### 2. Positional Masking & Soft-Voting Ensemble
Because a Center Back cannot legitimately be classified as a `Target_Poacher`, invalid roles for the player's position $g \in \{\text{DEF}, \text{MID}, \text{FWD}\}$ are masked to zero and renormalized:
$$p_m(r \mid x, g) = \frac{\mathbb{I}[\text{pos}(r)=g]\,\hat{p}_m(r \mid x)}{\sum_{r': \text{pos}(r')=g} \hat{p}_m(r' \mid x)}$$

The final probability vector blends 4 diverse learners using OOF-optimized log-loss weights:
$$\mathbf{p}_{\text{ens}}^{(1)} = 0.4232\,\mathbf{p}_{\text{CatBoost}} + 0.3311\,\mathbf{p}_{\text{XGBoost}} + 0.2381\,\mathbf{p}_{\text{PLRNet}} + 0.0076\,\mathbf{p}_{\text{LightGBM}}$$
And the secondary role adaptability distribution combines the neural adaptability head with the ensemble primary probabilities:
$$\mathbf{p}_{\text{ens}}^{(2)} = 0.65\,\mathbf{p}_{\text{PLR}}^{(2)} + 0.35\,\mathbf{p}_{\text{ens}}^{(1)}$$

### Model Card — `tactical_role_classifier`
| Property | Verified Value (`ML Project/artifacts/tactical_role_classifier/metadata.json`) |
|---|---|
| **Training Cohort** | `master_players_outfield_clean.csv` ($n = 7{,}033$ outfield players, 36 leagues) |
| **Holdout Evaluation ($n = 1{,}055$)** | **Top-1 Acc = 85.12%**, **Top-2 Acc = 98.58%**, **Macro-F1 = 0.8274**, **Secondary Match = 70.14%**, **Log-Loss = 0.3474** |
| **Runtime & Latency** | CPU inference `< 12 ms` per player (`0 MB` GPU VRAM) |
| **Limitations** | Strictly covers outfield positions (`DEF`/`MID`/`FWD`). Goalkeepers (`GK`) are explicitly routed around Model 1 with a clear UI disclaimer. |

---

## 3.3 Model 2 — Playing Style Matching & Filtered Retrieval (`playing_style_matching`)

### Plain-Language Intuition
Suppose a scout wants a *"younger, affordable player in the Egyptian Premier League whose playing style resembles Lionel Messi."* Comparing raw stats directly fails because passes (60/90) would numerically drown out goals (0.6/90), and correlated stats (`shots_total` and `shots_on`) would double-count shooting.

Model 2 learns a **decorrelated 32-dimensional geometric space** using a **Denoising Metric Autoencoder** (`dae_arch` for cross-position pure style + `metric_arch` for position-aware tactical matching), then fuses it with the **Hellinger feature map** of Model 1's role probabilities!

![Model 2 Real 2D UMAP Tactical Embedding Space of 7,033 Outfield Players](figures/04_model2_style_embedding_space.png)

### Mathematical Formulation

1. **Metric & Pure Autoencoder Encodings:**
   Given Gaussianized semantic features $\mathbf{x}_{\text{gauss}} \in [-3.5, 3.5]^d$ and one-hot position vector $\mathbf{o}_{\text{pos}} \in \{0,1\}^3$:
   $$\mathbf{z}_{\text{pure}} = \frac{f_{\text{DAE}}(\mathbf{x}_{\text{gauss}})}{\|f_{\text{DAE}}(\mathbf{x}_{\text{gauss}})\|_2} \in \mathbb{S}^{31}, \qquad \mathbf{z}_{\text{metric}} = \frac{f_{\text{Metric}}([\mathbf{x}_{\text{gauss}};\, 1.2\,\mathbf{o}_{\text{pos}}])}{\|f_{\text{Metric}}(\cdot)\|_2} \in \mathbb{S}^{31}$$

2. **Hellinger Role Embedding ($\mathbb{R}^{11}$):**
   Taking the square root of Model 1's probability simplex maps discrete probability distributions onto the positive orthant of the unit sphere where Euclidean inner product equals the **Bhattacharyya coefficient** (Hellinger affinity):
   $$\mathbf{r}_{\text{Hell}} = \frac{\sqrt{\mathbf{p}_{\text{ens}}^{(1)}}}{\|\sqrt{\mathbf{p}_{\text{ens}}^{(1)}}\|_2} \in \mathbb{S}^{10}$$

3. **43-D Hybrid Tactical Vector & Similarity Score ($\in [0, 100]$):**
   $$\mathbf{z}_{\text{tac}} = \text{normalize}\!\left(\big[\,0.80\,\mathbf{z}_{\text{metric}};\; 0.60\,\mathbf{r}_{\text{Hell}}\,\big]\right) \in \mathbb{S}^{42}$$
   For any query player $q$ and candidate player $c$:
   $$\text{Sim}(q, c) = \text{clip}\!\left(\frac{\mathbf{z}_q^\top \mathbf{z}_c + 1}{2} \times 100,\; 0,\; 100\right)$$

4. **Server-Side Filtered Cross-Pool Similarity (`ml_service.py::find_similar_players`):**
   - For **API Football (7,033 players):** scans `Z_tactical_full` (43-D) with exact geo-alias expansion (`"Egypt"` $\leftrightarrow$ `"EGY"` $\leftrightarrow$ `"Premier League (Egypt)"` $\leftrightarrow$ `"الدوري المصري"`), age bounds, market value cap, and tactical role filter.
   - For **NextGen (17,724 players):** lazily computes and caches batched `Z_metric` and `Z_pure` embeddings once (`~0.4 s` on CPU), then evaluates any filtered cohort in **`< 5 ms`** via vectorized matrix-vector product $\mathbf{Z}_{\text{filtered}}\,\mathbf{z}_q$!

### Worked Numerical Example
If Lionel Messi's unit vector $\mathbf{z}_q$ and an Egyptian Premier League forward's vector $\mathbf{z}_c$ have inner product $\mathbf{z}_q^\top \mathbf{z}_c = 0.884$:
$$\text{Sim}(q, c) = \frac{0.884 + 1}{2} \times 100 = \mathbf{94.2\%}$$
*(Important caveat taught to students: cosine similarity measures **statistical footprint shape**, not overall elite quality equivalence!)*

### Model Card — `playing_style_matching`
| Property | Verified Value (`ML Project/artifacts/playing_style_matching/metadata.json`) |
|---|---|
| **Architecture** | 32-D Denoising Metric Autoencoder + 11-D Hellinger Role Posteriors = 43-D Hybrid Vector |
| **Verified OOS Benchmarks** | **Same-Pos@5 = 100.0%**, **Role Overlap@5 = 97.25%**, **Same-Role@5 = 81.95%**, **Silhouette = 0.5154** |
| **Cross-Position Discovery** | Uses $\mathbf{z}_{\text{pure}}$ (position-stripped) to discover e.g. an Attacking Fullback who shares a Creative Winger's statistical footprint |

---

## 3.4 Model 3 — Age-Blind Zero-Shot U23 Breakout Detector & xRating

### Plain-Language Intuition: Avoiding Age Leakage
If you train a youth scouting model directly on young players using `age` as an input, the model cheats by memorizing *"famous 18-year-olds at Barcelona get high ratings."*

Model 3 uses a scientifically rigorous **Zero-Shot Transfer Protocol**:
1. **Train STRICTLY on Senior Players ($\text{Age} > 23$, $n = 5{,}510$)** without passing `age` as a feature!
2. Define the binary target $y_{\text{elite}} = \mathbb{I}[\text{games\_rating} \ge q_{80}(\text{pos})]$ using Senior 80th-percentile performance cutoffs:
   - **DEF:** `7.038` · **FWD:** `7.097` · **MID:** `7.107`
3. **Evaluate ZERO-SHOT on completely unseen U23 prospects ($\text{Age} \le 23$, $n = 1{,}457$)**!
   - A 19-year-old who already produces a Senior top-20% statistical footprint earns a high Breakout Probability and high `xRating` purely on merit!

![Model 3 Zero-Shot U23 Evaluation and Sample Confidence Saturation Curve](figures/05_model3_u23_breakout_calibration.png)

### Mathematical Formulation

1. **Multi-Task Ensemble + Platt Logit Calibration:**
   Four models (`PLRBreakoutMultiTaskNet`, CatBoost, LightGBM, XGBoost) produce raw breakout probabilities $p_k$ and expected ratings $\hat{r}_k$. The weighted blend $p_{\text{raw}} = \sum_k w_k p_k$ is calibrated via logistic regression on the log-odds (logit) scale to minimize Expected Calibration Error ($\text{ECE} = 0.014$):
   $$\text{logit}(p) = \ln\!\left(\frac{p}{1 - p}\right), \qquad p_{\text{cal}} = \sigma\!\left(\beta_0 + \beta_1\,\text{logit}(p_{\text{raw}})\right)$$

2. **Usage-Blind Path for Video Clips (`is_video_sample=True`):**
   Full-season records include `start_rate_pct` and `minutes_per_appearance`, which do **not** exist for a 30-second or 5-minute video clip! When analyzing video, `ml_service.py` automatically switches to the dedicated **Usage-Blind ensemble** (`0.5 * cat_impact + 0.5 * lgb_impact`, verified U23 **ROC-AUC = 0.9208**) so video scouting never relies on imputed season-usage columns.

3. **League Strength Post-Adjustment:**
   $$S_{\text{power}} = \text{clip}\!\left(p_{\text{eff}} \times \frac{\text{league\_power\_rating}}{95.0} \times 100,\; 0,\; 100\right)$$

### Model Card — `u23_breakout_detector`
| Property | Verified Value (`ML Project/artifacts/u23_breakout_detector/metadata.json`) |
|---|---|
| **Train / Test Split** | Trained on Seniors ($\text{Age} > 23$, $n = 5{,}510$); evaluated zero-shot on unseen U23 ($n = 1{,}457$) |
| **Classification Metrics** | **ROC-AUC = 0.9434** (Usage-Blind = **0.9208**), **PR-AUC = 0.7622**, **Brier = 0.0526**, **ECE = 0.014** |
| **Regression (`xRating`)** | **RMSE = 0.1081**, **$R^2 = 0.7316$** |
| **Senior q80 Cutoffs** | `DEF = 7.038`, `FWD = 7.097`, `MID = 7.107` |

---

## 3.5 Partnership Decision Engine (`ml_service.py::_compute_decision`)

A 30-second highlight clip and a 2,700-minute league season must **never** carry the same certainty. The Decision Engine models statistical coverage explicitly using an exponential saturation curve:

$$C_{\text{season}}(m) = \text{clip}\!\left(22 + 74\big(1 - e^{-m/900}\big),\; 20,\; 96\right), \qquad C_{\text{video}}(m) = \text{clip}\!\left(12 + 73\big(1 - e^{-m/12}\big),\; 12,\; 85\right)$$

1. **Tactical Fit:** $T = \text{clip}(0.65\,p_{\text{primary}} + 0.35\,\min(100, 1.8\,p_{\text{secondary}}), 0, 100)$.
2. **Upside Score:** $U = \text{clip}(0.55\,S_{\text{power}} + 0.45\,\text{rating\_norm} + \text{age\_bonus}, 0, 100)$, where $\text{age\_bonus} = +6$ if $\text{Age} \le 21$, $+3$ if $\text{Age} \le 23$, else $0$.
3. **Optional Calibrated Physical Telemetry Score** (included **only** when pitch-calibrated metres exist):
   $$P_{\text{phys}} = 0.55 \cdot \min\!\left(100, \frac{d_{90}}{11.5}\cdot 100\right) + 0.45 \cdot \min\!\left(100, \frac{v_{\max}}{32.0}\cdot 100\right)$$
4. **Confidence-Damped Decision Score** (pulls small samples toward neutral `50.0`):
   $$w_c = 0.45 + 0.55\,\frac{C}{100}, \qquad D_{\text{final}} = 50 + (D_{\text{raw}} - 50)\,w_c$$
   - **`Strong Fit`**: $D_{\text{final}} \ge 68.0$ **and** $C \ge 45.0\%$
   - **`Monitor`**: $D_{\text{final}} \ge 48.0$ (or high score with insufficient minutes)
   - **`Pass`**: $D_{\text{final}} < 48.0$

---

**Next Chapter →** [Chapter 4 — Sports Computer Vision Textbook & Mathematical Reference](04-computer-vision-textbook-and-math.md)
