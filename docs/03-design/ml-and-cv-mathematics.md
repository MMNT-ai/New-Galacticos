# Machine Learning, Computer Vision, and Retrieval Mathematics

This chapter documents the exact mathematical formulations implemented in `ML Project/src/`, `backend/app/services/ml_service.py`, `pitch_calib.py`, `target_reid.py`, `cv_service.py`, and `scouting_rag.py`. Every symbol is accompanied by its domain, physical unit (where applicable), and edge-case behavior.

---

## 1. Model 1: Tactical Role Classifier (`tactical_role_classifier`)

Model 1 assigns an outfield player into one of 11 exact tactical roles (verified from `ML Project/artifacts/tactical_role_classifier/metadata.json`) partitioned by position group:
- `FWD` (4 roles): `Wide_Forward_Dribbler`, `Deep_Lying_Forward`, `Poacher_Finisher`, `Target_Man`.
- `MID` (4 roles): `Advanced_Playmaker_10`, `Box_To_Box_Midfielder`, `Deep_Lying_Playmaker_Regista`, `Ball_Winning_Destroyer`.
- `DEF` (3 roles): `Attacking_Fullback_Wingback`, `Ball_Playing_Defender`, `Stopper_Defender`.

### 1.1 Periodic Linear-ReLU (PLR) Encoding
Following Gorishniy et al. (NeurIPS 2022), each standardized scalar feature $x_j \in [-3.5, 3.5]$ passes through $k$ learnable sinusoidal frequencies $\mathbf{c}_j \in \mathbb{R}^k$ before entering the residual tabular backbone in `PLRMultiTaskRoleNet`:

$$
\phi_{\text{PLR}}(x_j) = \operatorname{ReLU}\!\left(W_j \begin{bmatrix} \sin(2\pi \mathbf{c}_j x_j) \\ \cos(2\pi \mathbf{c}_j x_j) \end{bmatrix} + \mathbf{b}_j\right)
$$

Concatenated with a learned position embedding $e(\text{pos})$, the network outputs a primary logit vector $\mathbf{l}^{(1)} \in \mathbb{R}^{11}$ and a secondary adaptability head $\mathbf{l}^{(2)} \in \mathbb{R}^{11}$.

### 1.2 Position-Constrained Soft Voting
For learner $m \in \{\text{CatBoost}, \text{XGBoost}, \text{PLRNet}, \text{LightGBM}\}$ and player position group $g \in \{\text{DEF}, \text{MID}, \text{FWD}\}$, invalid cross-position roles are masked to zero and renormalized:

$$
p_m(r \mid x, g) = \frac{\mathbb{I}[\operatorname{pos}(r) = g]\,\hat{p}_m(r \mid x)}{\sum_{r' : \operatorname{pos}(r') = g} \hat{p}_m(r' \mid x)}
$$

Out-of-fold log-loss optimization yields the ensemble primary and secondary distributions:

$$
\mathbf{p}_{\text{ens}}^{(1)} = 0.4232\,\mathbf{p}_{\text{CatBoost}} + 0.3311\,\mathbf{p}_{\text{XGBoost}} + 0.2381\,\mathbf{p}_{\text{PLRNet}} + 0.0076\,\mathbf{p}_{\text{LightGBM}}
$$

$$
\mathbf{p}_{\text{ens}}^{(2)} = 0.65\,\mathbf{p}_{\text{PLR}}^{(2)} + 0.35\,\mathbf{p}_{\text{ens}}^{(1)}
$$

---

## 2. Model 2: Playing Style Matching (`playing_style_matching`)

Model 2 constructs a decorrelated unit-norm tactical representation combining deep metric autoencoding with Model 1 role posteriors. Given Gaussianized input $\mathbf{x}_{\text{gauss}} \in [-3.5, 3.5]^d$ and one-hot position vector $\mathbf{o}_{\text{pos}} \in \{0,1\}^3$:

$$
\mathbf{z}_{\text{pure}} = \frac{f_{\text{DAE}}(\mathbf{x}_{\text{gauss}})}{\|f_{\text{DAE}}(\mathbf{x}_{\text{gauss}})\|_2} \in \mathbb{S}^{31}, \qquad
\mathbf{z}_{\text{metric}} = \frac{f_{\text{Metric}}([\mathbf{x}_{\text{gauss}};\; 1.2\,\mathbf{o}_{\text{pos}}])}{\|f_{\text{Metric}}(\cdot)\|_2} \in \mathbb{S}^{31}
$$

Applying the Hellinger feature map to $\mathbf{p}_{\text{ens}}^{(1)}$ maps the 11-class probability simplex onto the positive orthant of $\mathbb{S}^{10}$, where Euclidean inner products equal the Bhattacharyya coefficient:

$$
\mathbf{r}_{\text{Hell}} = \frac{\sqrt{\mathbf{p}_{\text{ens}}^{(1)}}}{\|\sqrt{\mathbf{p}_{\text{ens}}^{(1)}}\|_2} \in \mathbb{S}^{10}, \qquad
\mathbf{z}_{\text{tac}} = \operatorname{normalize}\!\left(\big[\,0.80\,\mathbf{z}_{\text{metric}};\; 0.60\,\mathbf{r}_{\text{Hell}}\,\big]\right) \in \mathbb{S}^{42}
$$

For query vector $\mathbf{z}_q$ and candidate $\mathbf{z}_c$, cosine similarity maps linearly to a percentage scale in $[0, 100]$:

$$
\operatorname{Sim}(q, c) = \operatorname{clip}\!\left(\frac{\mathbf{z}_q^\top \mathbf{z}_c + 1}{2} \times 100,\; 0,\; 100\right)
$$

When `same_position_only=True`, retrieval searches $\mathbf{z}_{\text{tac}} \in \mathbb{S}^{42}$ (API-Football) or $\mathbf{z}_{\text{metric}} \in \mathbb{S}^{31}$ (NextGen). When `same_position_only=False`, retrieval switches to position-stripped $\mathbf{z}_{\text{pure}}$ to surface cross-position style matches. Note that cosine similarity measures statistical profile shape rather than absolute league-adjusted player quality.

![Model 2 2D UMAP Embedding Space and Retrieval Metrics](../assets/diagrams-rendered/fig03_model2_umap_space.png)

*Figure 3.1: (a) 2D UMAP projection of the 7,033-player 43-D hybrid tactical embedding space with Lionel Messi highlighted as a query vector; (b) verified out-of-sample retrieval quality metrics.*

---

## 3. Model 3: Zero-Shot U23 Breakout Detector and Decision Engine

### 3.1 Age-Blind Training and Platt Calibration
To prevent age leakage, Model 3 is trained exclusively on senior players ($\text{Age} > 23$, $n = 5,510$) without passing age as an input feature. The binary elite target is defined against senior 80th-percentile match rating cutoffs (`DEF = 7.038`, `FWD = 7.097`, `MID = 7.107`):

$$
y_{\text{elite}} = \mathbb{I}\!\left[\text{games\_rating} \ge q_{80}(\text{pos})\right]
$$

Raw ensemble probabilities $p_{\text{raw}} = \sum_k w_k p_k$ from `PLRBreakoutMultiTaskNet`, CatBoost, LightGBM, and XGBoost are calibrated on the log-odds scale via Platt scaling to minimize Expected Calibration Error (`ECE = 0.014` on unseen U23 holdout $n = 1,457$):

$$
\operatorname{logit}(p) = \ln\!\left(\frac{p}{1 - p}\right), \qquad p_{\text{cal}} = \sigma\!\left(\beta_0 + \beta_1 \operatorname{logit}(p_{\text{raw}})\right)
$$

For short video clips (`is_video_sample=True`), where season-level usage columns (`start_rate_pct`, `minutes_per_appearance`) do not exist, `ml_service.py` automatically routes inference to the Usage-Blind ensemble (`0.5 * cat_impact + 0.5 * lgb_impact`, verified U23 ROC-AUC `0.9208`). League strength post-adjustment scales effective probability by competition tier:

$$
S_{\text{power}} = \operatorname{clip}\!\left(p_{\text{eff}} \times \frac{\text{league\_power\_rating}}{95.0} \times 100,\; 0,\; 100\right)
$$

### 3.2 Sample Confidence Saturation and Partnership Verdict
To prevent small sample sizes (such as a 30-second video clip or 150 season minutes) from producing overconfident recruitment verdicts, `ml_service.py::_compute_decision` applies an exponential saturation curve:

$$
C_{\text{season}}(m) = \operatorname{clip}\!\left(22 + 74(1 - e^{-m/900}),\; 20,\; 96\right)
$$

$$
C_{\text{video}}(m) = \operatorname{clip}\!\left(12 + 73(1 - e^{-m/12}),\; 12,\; 85\right)
$$

Tactical fit $T$, league-adjusted upside $U$, and optional pitch-calibrated physical score $P_{\text{phys}}$ combine into $D_{\text{raw}}$, which is damped toward neutral `50.0` according to sample coverage $C$:

$$
P_{\text{phys}} = 0.55 \min\!\left(100, \frac{d_{90}}{11.5}\cdot 100\right) + 0.45 \min\!\left(100, \frac{v_{\max}}{32.0}\cdot 100\right)
$$

$$
w_c = 0.45 + 0.55\,\frac{C}{100}, \qquad D_{\text{final}} = 50 + (D_{\text{raw}} - 50)\,w_c
$$

Final verdicts follow deterministic thresholds: `Strong Fit` requires $D_{\text{final}} \ge 68.0$ and $C \ge 45.0\%$; `Monitor` applies when $D_{\text{final}} \ge 48.0$ (or when high score lacks minimum minutes); `Pass` applies when $D_{\text{final}} < 48.0$.

![Model 1 and Model 3 Benchmarks and Confidence Saturation Curve](../assets/diagrams-rendered/fig02_ml_benchmarks_and_confidence.png)

*Figure 3.2: (a) Model 1 soft-voting ensemble weights; (b) verified out-of-sample holdout metrics across Models 1 and 3; (c) Decision Engine sample confidence saturation curves for season data and observed video minutes.*

---

## 4. Broadcast Computer Vision Geometry, Tracking, and Kinematics

### 4.1 Planar Projective Homography and Bidirectional Blending
Modeling the pitch surface as the $Z = 0$ plane with FIFA dimensions $L = 105.0\text{ m}$ ($X \in [-52.5, +52.5]$) and $W = 68.0\text{ m}$ ($Y \in [-34.0, +34.0]$), a pinhole camera with intrinsics $K \in \mathbb{R}^{3\times 3}$ and extrinsics $[R \mid \mathbf{t}]$ maps ground coordinates to pixels via a projective homography:

$$
s \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = K \begin{bmatrix} \mathbf{r}_1 & \mathbf{r}_2 & \mathbf{t} \end{bmatrix} \begin{bmatrix} X \\ Y \\ 1 \end{bmatrix}, \qquad
\begin{bmatrix} \tilde{X} \\ \tilde{Y} \\ \tilde{w} \end{bmatrix} = H \begin{bmatrix} u_{\text{foot}} \\ v_{\text{foot}} \\ 1 \end{bmatrix}, \qquad
X = \frac{\tilde{X}}{\tilde{w}},\;\; Y = \frac{\tilde{Y}}{\tilde{w}}
$$

where $(u_{\text{foot}}, v_{\text{foot}}) = \left(\frac{x_1+x_2}{2},\, y_2\right)$ is the bottom-center pixel of the bounding box. In `pitch_calib.py`, `fit_homography()` estimates $H$ from Roboflow's 32 canonical pitch keypoints via RANSAC (requiring $\ge 4$ non-collinear correspondences) and rejects any anchor whose Leave-One-Out Cross-Validation (LOOCV) reprojection error exceeds `3.5 m`.

Between ~2 Hz keypoint anchors, player boxes are masked out and background optical flow estimates frame-to-frame motion $M_{t \to t+1}$ so $H_{t+1} = H_t M_{t \to t+1}^{-1}$. To remove anchor-boundary discontinuities, each continuous camera segment propagates both forward from left anchor $t_L$ and backward from right anchor $t_R$, aligns signs ($\langle H_{\text{fwd}}, H_{\text{bwd}} \rangle \ge 0$), and blends linearly:

$$
\alpha(t) = \frac{t - t_L}{t_R - t_L} \in [0,1], \qquad
H_{\text{blend}}(t) = \frac{(1 - \alpha)H_{\text{fwd}}(t) + \alpha H_{\text{bwd}}(t)}{\big[(1 - \alpha)H_{\text{fwd}}(t) + \alpha H_{\text{bwd}}(t)\big]_{3,3}}
$$

![32-Keypoint Pitch Frame and Bidirectional Anchor Homography Blending](../assets/diagrams-rendered/fig04_pitch_homography_blending.png)

*Figure 3.3: (a) Canonical 32-keypoint FIFA pitch coordinate system (`roboflow_pitch_coords_32`); (b) elimination of 0.42 m optical-flow drift discontinuity using bidirectional homography blending.*

### 4.2 Kalman State Estimation, ByteTrack, and 3-Layer Visual ReID
Each ByteTrack object maintains an 8-dimensional constant-velocity state $\mathbf{x}_k = [c_x, c_y, a, h, \dot{c}_x, \dot{c}_y, \dot{a}, \dot{h}]^\top$ with standard linear predict/update steps:

$$
\hat{\mathbf{x}}_{k \mid k-1} = F \hat{\mathbf{x}}_{k-1 \mid k-1}, \qquad
P_{k \mid k-1} = F P_{k-1 \mid k-1} F^\top + Q
$$

$$
K_k = P_{k \mid k-1} H_m^\top \!\left(H_m P_{k \mid k-1} H_m^\top + R\right)^{-1}, \qquad
\hat{\mathbf{x}}_{k \mid k} = \hat{\mathbf{x}}_{k \mid k-1} + K_k(\mathbf{z}_k - H_m \hat{\mathbf{x}}_{k \mid k-1})
$$

Association runs in two Hungarian assignment stages (`track_activation_threshold=0.20`, `lost_track_buffer=3.5 s`, `minimum_matching_threshold=0.92`): Stage 1 pairs active tracks with high-confidence boxes using IoU cost $C_{ij} = 1 - \operatorname{IoU}(b_i^{\text{pred}}, d_j^{\text{high}})$, and Stage 2 recovers occluded tracks against low-confidence detections.

Because motion tracking resets after broadcast cuts or extended occlusions, `target_reid.py` adds a 3-layer appearance gallery: (1) grass-masked upper-torso HSV histograms and median CIELAB color vectors ($y \in [18\%, 55\%], x \in [22\%, 78\%]$); (2) local FP16 SigLIP vision embeddings audited every `5.0 s` and on every candidate stitch ($\mathbf{e}_{\text{cand}}^\top \mathbf{e}_{\text{anchor}}$); and (3) Exponential Moving Average gallery updates ($\mathbf{e}_{\text{EMA}} \leftarrow 0.85\,\mathbf{e}_{\text{EMA}} + 0.15\,\mathbf{e}_t$) triggered only on high-confidence matches. Across chunks, outfield players (strictly excluding `goalkeeper` and `referee` classes) are clustered into $k=2$ CIELAB teams and the target's team assignment is locked via:

$$
\operatorname{team}(\text{target}) = \arg\min_{c \in \{0,1\}} \left\|\mathbf{lab}_{\text{anchor}} - \boldsymbol{\mu}_c\right\|_2
$$

### 4.3 Kinematics Signal Filtering and Calibrated Event Geometry
Differentiating raw 15 fps projected positions amplifies $\sigma = 0.16\text{ m}$ homography jitter by $15\times$ (producing `12.2 km/h` speed while stationary). `pitch_calib.py::compute_chunk_metric_kinematics` applies four sequential filters strictly inside continuous visible runs:
1. Teleport rejection dropping neighbor jumps exceeding physiological limit $v_{\max} = 12.0\text{ m/s}$ (`43.2 km/h`).
2. 3-point centered median filter followed by a centered rolling mean (`~0.48 s` window).
3. Distance integration with a `0.04 m` stationary deadband:

$$
D_{\text{chunk}} = \sum_i d_i \cdot \mathbb{I}\!\left[d_i \ge 0.04\text{ m} \;\wedge\; \frac{d_i}{\Delta t_i} \le 12.0\text{ m/s}\right], \qquad
d_{90} = \frac{D_{\text{total}}}{1000} \cdot \frac{90.0}{m_{\text{active}}}
$$

4. Finite-chord velocity over $\Delta t_c \approx 0.28\text{ s}$ using the 98.5th percentile for peak speed (when $\ge 15$ samples exist) and counting sprints sustained at $v(t) \ge 7.0\text{ m/s}$ (`25.2 km/h`) for $\ge 0.45\text{ s}$ with a `1.0 s` cooldown.

![Kinematics Noise Attenuation and Cumulative Distance Integration](../assets/diagrams-rendered/fig05_kinematics_filtering.png)

*Figure 3.4: Comparison of raw 1-frame differentiation against the 4-stage filtered chord velocity and deadband distance estimator.*

For shot geometry in `cv_service.py`, a ball velocity spike $\ge 14.0\text{ m/s}$ in the attacking half ($\operatorname{sign}\cdot x_0 \ge 12.0\text{ m}$) is projected linearly to the goal line $x = \operatorname{sign}\cdot 52.5\text{ m}$:

$$
t_{\text{goal}} = \frac{\operatorname{sign}\cdot 52.5 - x_0}{v_x} > 0, \qquad y_{\text{goal}} = \left|y_0 + v_y t_{\text{goal}}\right|
$$

Events with $y_{\text{goal}} \le 11.5\text{ m}$ register as shots; events within FIFA's half-goal width ($y_{\text{goal}} \le 3.66\text{ m}$) register as shots on target.

---

## 5. Local Bilingual Sublinear TF-IDF Retrieval (`scouting_rag.py`)

`ScoutingRAGIndex` builds two sparse n-gram (`1..2`) TF-IDF matrices (methodology chunks + unified dual-pool player profiles) at startup in `< 0.6 s`. For term $t$ in document $d$ across corpus size $N$:

$$
\operatorname{tf}_{\text{sub}}(t, d) =
\begin{cases}
1 + \ln \operatorname{tf}(t, d) & \text{if } \operatorname{tf}(t, d) > 0 \\
0 & \text{otherwise}
\end{cases}, \qquad
\operatorname{idf}(t) = \ln\!\left(\frac{1 + N}{1 + \operatorname{df}(t)}\right) + 1
$$

Each document vector $\mathbf{v}_d$ is $\ell_2$-normalized so query scoring reduces to an exact sparse inner product $\operatorname{score}(q, d) = \mathbf{v}_q^\top \mathbf{v}_d \in [0, 1]$ after `_expand_query_bilingual()` expands Arabic football terms (such as `"الدوري المصري"` $\to$ `Egypt EGY Premier League`) into canonical catalog tokens.
