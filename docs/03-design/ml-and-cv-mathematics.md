# Machine Learning, Computer Vision, and Retrieval Mathematics

This chapter derives the exact mathematical models implemented across `ML Project/src/`, `backend/app/services/ml_service.py`, `backend/app/services/pitch_calib.py`, `backend/app/services/target_reid.py`, `backend/app/services/cv_service.py`, and `backend/app/services/scouting_rag.py`. Every equation is paired with three layers kept explicitly separate: general mathematical theory, the upstream library or paper convention it draws from, and the exact verified parameterization running in New Galacticos.

To make the formulas runnable rather than decorative, each section follows the same arc: the operational failure that forced the design, physical intuition (including where an analogy breaks down), formal definitions, a small worked numerical calculation, annotated repository code, known failure modes, and checkpoint exercises.

---

## 0. Notation and Units Convention

| Symbol | Space / Shape | Physical Unit or Bounds | Code Definition |
|---|---|---|---|
| $\mathbf{x}_{\text{raw}}$ | $\mathbb{R}^{41}$ (with NaN flags) | Mixed (`cm`, `kg`, `per90`, `%`) | `ML_INPUT_COLUMNS_41` |
| $\mathbf{x}_{\text{gauss}}$ | $[-3.5, 3.5]^d$ | Dimensionless quantiles | `ML Project/src/preprocessing.py#L215` |
| $\mathbf{c}_j, W_j, \mathbf{b}_j$ | $\mathbb{R}^{12},\; \mathbb{R}^{6\times 24},\; \mathbb{R}^6$ | Learned Fourier weights | `PeriodicEmbeddings` (`dl_models.py#L41`) |
| $\mathbf{p}_{\text{ens}}^{(1)}, \mathbf{p}_{\text{ens}}^{(2)}$ | $\Delta^{10} \subset [0,1]^{11}$ | Probability simplex (`11` roles) | `ml_service.py` soft vote |
| $\mathbf{z}_{\text{metric}}, \mathbf{z}_{\text{pure}}$ | $\mathbb{S}^{31} \subset \mathbb{R}^{32}$ | Unit $\ell_2$ hypersphere | `_MetricAutoencoderArch.encode()` |
| $\mathbf{r}_{\text{Hell}}, \mathbf{z}_{\text{tac}}$ | $\mathbb{S}^{10},\; \mathbb{S}^{42}$ | Unit $\ell_2$ hypersphere | `ml_service.py#L251-252` |
| $(u, v)$ vs. $(X, Y)$ | $\mathbb{R}^2$ px vs. $\mathbb{R}^2$ m | Pixels top-left vs. metres center | `pitch_calib.py` & `coords_32` |
| $H_t$ | $\mathbb{P}\mathbb{R}^{3\times 3}$ | Image px $\mapsto$ pitch metres | `AutoPitchCalibrator` (`pitch_calib.py#L64`) |
| $\mathbf{x}_k$ (Kalman) | $\mathbb{R}^8$ | $[c_x, c_y, a, h, \dot{c}_x, \dot{c}_y, \dot{a}, \dot{h}]^\top$ | `sv.ByteTrack` internal state |
| $\mathbf{v}_d$ (RAG) | $\mathbb{S}^{V-1}$ sparse | Sublinear TF-IDF weights | `ScoutingRAGIndex` (`scouting_rag.py`) |

> **Warning — Coordinate Origin Shift Between Detection and Pitch Kinematics:** Raw detector bounding boxes live in broadcast image coordinates where $(0, 0)$ sits at the top-left corner and $y$ increases downward. Calibrated FIFA pitch coordinates place $(0, 0)$ at the center spot spanning $X \in [-52.5, +52.5]\text{ m}$ and $Y \in [-34.0, +34.0]\text{ m}$. Never mix raw pixel box centers $(c_x, c_y)$ into homography projection without first selecting the player's ground contact **footpoint** $(u_{\text{foot}}, v_{\text{foot}}) = \big((x_1+x_2)/2,\; y_2\big)$, because a player torso rises `0.8–1.0 m` above the $Z = 0$ pitch plane.

---

## 1. Model 1: Tactical Role Classifier (`tactical_role_classifier`)

### The Problem and Intuition
A coarse squad sheet lists both Jude Bellingham and Declan Rice as `"Midfielder"`, yet recruiting one as a straight swap for the other breaks a tactical shape within twenty minutes. Tree ensembles (`CatBoost`, `XGBoost`, `LightGBM`) separate axis-aligned thresholds rapidly (`passes_key_per90 > 1.8`), while smooth MLPs often blur sharp tactical regime boundaries across tabular inputs. Conversely, tree models cannot emit a joint 64-D continuous bottleneck usable for downstream multi-task secondary role scoring.

Combining both families via out-of-fold probability blending gives us sharp split boundaries alongside smooth neural embeddings. **Where the analogy stops:** unlike image CNNs whose translation invariance matches 2-D spatial patches, tabular per-90 columns have arbitrary units and heavy skew, so passing raw numbers directly into linear layers lets single extreme 90-minute outliers (`shots_total_per90 = 12.0`) saturate activations unless features first pass through clipped normal quantile transforms and periodic Fourier mappings.

### Formal Definition and Exact Architecture
Model 1 assigns an outfield player into one of 11 exact tactical roles (`ML Project/artifacts/tactical_role_classifier/metadata.json`) partitioned cleanly by position group:
- `FWD` (4 roles): `Wide_Forward_Dribbler`, `Deep_Lying_Forward`, `Poacher_Finisher`, `Target_Man`.
- `MID` (4 roles): `Advanced_Playmaker_10`, `Box_To_Box_Midfielder`, `Deep_Lying_Playmaker_Regista`, `Ball_Winning_Destroyer`.
- `DEF` (3 roles): `Attacking_Fullback_Wingback`, `Ball_Playing_Defender`, `Stopper_Defender`.

Following Gorishniy et al. (NeurIPS 2022) on tabular periodic embeddings (`PLR`), each Gaussianized scalar feature $x_j \in [-3.5, 3.5]$ is mapped into $K = 12$ learnable frequencies (`sigma = 0.4`, projected to $d_{\text{out}} = 6$ with `SiLU` nonlinearity — verified in `ML Project/src/dl_models.py#L41-60`, not plain `ReLU`):

$$
\phi_{\text{PLR}}(x_j) = \operatorname{SiLU}\!\left(W_j \begin{bmatrix} \sin(2\pi \mathbf{c}_j x_j) \\ \cos(2\pi \mathbf{c}_j x_j) \end{bmatrix} + \mathbf{b}_j\right) \in \mathbb{R}^6 \tag{1}
$$

The concatenated vector $\big[\phi_{\text{PLR}}(x_1), \dots, \phi_{\text{PLR}}(x_F),\; \mathbf{x}_{\text{num}},\; e(\text{pos})\big]$ with a 16-D position embedding passes through three pre-norm `ResidualBlock(256)` layers (`dropout = 0.22`) into a `64-D` bottleneck feeding both a primary role head $\mathbf{l}^{(1)} \in \mathbb{R}^{11}$ and a secondary adaptability head $\mathbf{l}^{(2)} \in \mathbb{R}^{11}$.

![Model 1 PLR Multi-Task Neural & GBDT Soft-Voting Pipeline](../assets/diagrams-rendered/fig06_plr_multitask_architecture.png)

*Figure 4.1: Verified end-to-end tensor dataflow across preprocessing (`PositionGroupImputer` + `WithinPositionQuantileTransformer`), `PeriodicEmbeddings` (`12` frequencies, `d_out=6`), `3x ResidualBlock(256)`, and out-of-fold soft voting across all four learners.*

> **Definition 4.1 (Position-Constrained Soft Voting):** For learner $m \in \{\text{CatBoost}, \text{XGBoost}, \text{PLRNet}, \text{LightGBM}\}$ and known position group $g \in \{\text{DEF}, \text{MID}, \text{FWD}\}$, illegal cross-position roles are masked to zero before renormalization via `mask_and_renormalize()`:
> $$p_m(r \mid x, g) = \frac{\mathbb{I}[\operatorname{pos}(r) = g]\,\hat{p}_m(r \mid x)}{\sum_{r' : \operatorname{pos}(r') = g} \hat{p}_m(r' \mid x)} \tag{2}$$

Out-of-fold log-loss optimization yields the verified ensemble primary and secondary distributions:

$$
\mathbf{p}_{\text{ens}}^{(1)} = 0.4232\,\mathbf{p}_{\text{CatBoost}} + 0.3311\,\mathbf{p}_{\text{XGBoost}} + 0.2381\,\mathbf{p}_{\text{PLRNet}} + 0.0076\,\mathbf{p}_{\text{LightGBM}} \tag{3}
$$

$$
\mathbf{p}_{\text{ens}}^{(2)} = 0.65\,\mathbf{p}_{\text{PLR}}^{(2)} + 0.35\,\mathbf{p}_{\text{ens}}^{(1)} \tag{4}
$$

### Worked Numerical Walkthrough
Suppose a midfielder (`MID`, legal indices 4–7) receives unmasked `PLRNet` logits whose exponentiated softmax gives `0.40` on `Box_To_Box_Midfielder`, `0.30` on `Advanced_Playmaker_10`, `0.10` on `Deep_Lying_Playmaker_Regista`, `0.05` on `Ball_Winning_Destroyer`, and `0.15` leaked mass on `Wide_Forward_Dribbler` (`FWD`). Equation `(2)` zeros the `0.15` `FWD` probability and divides the remaining four `MID` probabilities by their sum $0.40 + 0.30 + 0.10 + 0.05 = 0.85$:

- $p_{\text{PLR}}(\text{Box\_To\_Box\_Midfielder}) = 0.40 / 0.85 = 0.4706$
- $p_{\text{PLR}}(\text{Advanced\_Playmaker\_10}) = 0.30 / 0.85 = 0.3529$

Multiplying `0.2381` against this renormalized `PLRNet` vector and summing with masked `CatBoost`, `XGBoost`, and `LightGBM` predictions guarantees $\sum_r p_{\text{ens}}^{(1)}(r) = 1.0000$ without ever assigning a midfielder a striker label.

### Annotated Repository Implementation
Excerpt verified directly from `ML Project/src/dl_models.py#L41-118`:

```python
class PeriodicEmbeddings(nn.Module):
    def __init__(self, n_features: int, n_frequencies: int = 16, d_out: int = 8, sigma: float = 0.5):
        super().__init__()
        self.coefficients = nn.Parameter(torch.randn(n_features, n_frequencies) * sigma)
        self.linear = nn.Parameter(torch.randn(n_features, 2 * n_frequencies, d_out) * (1.0 / math.sqrt(2 * n_frequencies)))
        self.bias = nn.Parameter(torch.zeros(n_features, d_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = 2.0 * math.pi * x.unsqueeze(-1) * self.coefficients.unsqueeze(0)
        trig = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (B, F, 2K)
        out = torch.einsum("bfk,fkd->bfd", trig, self.linear) + self.bias.unsqueeze(0)
        return F.silu(out).flatten(start_dim=1)  # (B, F * d_out)
```

Notice lines `56–59`: frequencies `self.coefficients` are initialized with scale `sigma = 0.4` inside `_MultiTaskRoleArchitecture` (`n_frequencies=12`, `d_out=6`), so each scalar `x_j` becomes `24` trig terms projected independently per feature via Einstein summation (`bfk,fkd->bfd`) rather than mixing features prematurely before the residual blocks. **Holdout benchmark (`n = 1,055` unseen rows):** `Top-1 Acc = 0.8512`, `Top-2 Acc = 0.9858`, `Macro-F1 = 0.8274`, `Log-Loss = 0.3474`.

---

## 2. Model 2: Playing Style Matching on $\mathbb{S}^{42}$ (`playing_style_matching`)

### The Problem and Intuition
Measuring Euclidean distance directly on 41 raw per-90 features fails for two reasons: (1) noisy high-variance columns like total passes (`15..95`) dominate low-variance efficiency columns like key passes (`0..3`), and (2) players who share identical per-90 shooting output can fulfill completely different tactical instructions. Model 2 resolves both by mapping continuous statistical style onto an $\ell_2$-normalized `32-D` metric autoencoder sphere (`SupCon + Reconstruction + Barlow-style covariance decorrelation`) and fusing it orthogonally with the **Hellinger square-root embedding** of Model 1's `11-D` tactical role posterior.

### Formal Metric Definition and Exact Pythagorean Norm
Given Gaussianized input $\mathbf{x}_{\text{gauss}} \in [-3.5, 3.5]^d$ and one-hot position vector $\mathbf{o}_{\text{pos}} \in \{0,1\}^3$:

$$
\mathbf{z}_{\text{pure}} = \frac{f_{\text{DAE}}(\mathbf{x}_{\text{gauss}})}{\|f_{\text{DAE}}(\mathbf{x}_{\text{gauss}})\|_2} \in \mathbb{S}^{31}, \qquad
\mathbf{z}_{\text{metric}} = \frac{f_{\text{Metric}}([\mathbf{x}_{\text{gauss}};\; 1.2\,\mathbf{o}_{\text{pos}}])}{\|f_{\text{Metric}}(\cdot)\|_2} \in \mathbb{S}^{31} \tag{5}
$$

> **Theorem 4.1 (Hellinger Simplex Mapping & Exact Orthogonal Fusion):** Applying entrywise square roots to the discrete role distribution $\mathbf{p}_{\text{ens}}^{(1)} \in \Delta^{10}$ maps every probability vector onto the positive orthant of $\mathbb{S}^{10}$, so Euclidean inner products reproduce the statistical Bhattacharyya coefficient $\sum_r \sqrt{p_r q_r}$ (`ml_service.py#L251-252`):
> $$\mathbf{r}_{\text{Hell}} = \frac{\sqrt{\mathbf{p}_{\text{ens}}^{(1)}}}{\|\sqrt{\mathbf{p}_{\text{ens}}^{(1)}}\|_2} \in \mathbb{S}^{10}, \qquad \mathbf{z}_{\text{tac}} = \operatorname{normalize}\!\left(\big[\,0.80\,\mathbf{z}_{\text{metric}};\; 0.60\,\mathbf{r}_{\text{Hell}}\,\big]\right) \in \mathbb{S}^{42} \tag{6}$$
> Because $\mathbf{z}_{\text{metric}} \in \mathbb{R}^{32}$ and $\mathbf{r}_{\text{Hell}} \in \mathbb{R}^{11}$ are unit vectors occupying orthogonal coordinates of $\mathbb{R}^{43}$ and $0.80^2 + 0.60^2 = 0.64 + 0.36 = 1.00$, the stacked vector already lies strictly on the unit hypersphere $\mathbb{S}^{42}$ before post-normalization, meaning `64%` of total similarity variance comes from continuous metric shape and `36%` from probabilistic tactical role identity.

![Model 2 Geometric Subspace Fusion on Unit Sphere](../assets/diagrams-rendered/fig07_hellinger_hypersphere_metric.png)

*Figure 4.2: Geometric interpretation of Model 2: orthogonal concatenation of unit-norm `32-D` Autoencoder vectors with `11-D` Hellinger role simplex embeddings onto `S^42`.*

Cosine similarity maps linearly to `[0, 100]` (`ml_service.py#L303`):

$$
\operatorname{Sim}(q, c) = \operatorname{clip}\!\left(\frac{\mathbf{z}_q^\top \mathbf{z}_c + 1}{2} \times 100,\; 0,\; 100\right) \tag{7}
$$

When `same_position_only=True`, retrieval searches $\mathbf{z}_{\text{tac}} \in \mathbb{S}^{42}$ (API-Football) or $\mathbf{z}_{\text{metric}} \in \mathbb{S}^{31}$ (NextGen). When `same_position_only=False`, retrieval switches to position-stripped $\mathbf{z}_{\text{pure}}$ to surface cross-position style twins. **Known limit (crucial in scouting interpretation):** high cosine similarity measures statistical profile shape, not absolute league-adjusted talent; a `94.2%` style twin in a second-tier league replicates *how* a star plays, not necessarily *at the same match quality*.

![Model 2 2D UMAP Embedding Space and Retrieval Metrics](../assets/diagrams-rendered/fig03_model2_umap_space.png)

*Figure 4.3: (a) Real 2-D UMAP projection of all 7,033 API-Football players in the saved `playing_style_matching/model.joblib` bundle with Lionel Messi marked; (b) verified out-of-sample retrieval metrics (`Same-Pos@5 = 1.0000`, `Same-Role@5 = 0.8195`, `Role Overlap@5 = 0.9725`, `Silhouette = 0.5154`).*

### Annotated Repository Implementation
Excerpt verified from `backend/app/services/ml_service.py#L247-253`:

```python
with torch.no_grad():
    z_pure_q = self.dae_arch.encode(torch.from_numpy(x_gauss)).numpy()
    z_metric_q = self.metric_arch.encode(torch.from_numpy(x_metric_in)).numpy()

r_hellinger_q = normalize(np.sqrt(np.clip(ens_p1.reshape(1, -1), 0.0, 1.0)))
z_tactical_q = normalize(np.hstack([z_metric_q * 0.80, r_hellinger_q * 0.60])).astype(np.float32)[0]
```

---

## 3. Model 3: Zero-Shot U23 Breakout Detector & Decision Engine (`u23_breakout_detector`)

### 3.1 Age-Blind Training, Platt Calibration, and Usage-Blind Fallback
Training a "wonderkid" detector with chronological age inside the feature matrix creates trivial leakage: classifiers simply memorize young players in elite academies without learning repeatable on-pitch dominance. Model 3 eliminates age leakage by training exclusively on **senior players** ($\text{Age} > 23$, $n = 5,510$) and evaluating completely zero-shot on unseen **U23 prospects** ($n = 1,457$). The binary elite label is anchored to senior 80th-percentile match rating cutoffs (`DEF = 7.038`, `FWD = 7.097`, `MID = 7.107`):

$$
y_{\text{elite}} = \mathbb{I}\!\left[\text{games\_rating} \ge q_{80}(\text{pos})\right] \tag{8}
$$

Raw ensemble probabilities $p_{\text{raw}}$ are mapped via log-odds Platt scaling (verified U23 holdout: `ROC-AUC = 0.9434`, `PR-AUC = 0.7622`, `Brier = 0.0526`, `ECE = 0.014`, `xRating RMSE = 0.1081`, `R² = 0.7316`):

$$
\operatorname{logit}(p) = \ln\!\left(\frac{p}{1 - p}\right), \qquad p_{\text{cal}} = \sigma\!\left(\beta_0 + \beta_1 \operatorname{logit}(p_{\text{raw}})\right) \tag{9}
$$

For broadcast video runs (`is_video_sample=True`), season appearance rates (`start_rate_pct`, `minutes_per_appearance`) are absent; `ml_service.py` routes those clips to the Usage-Blind ensemble (`0.5 * cat_impact + 0.5 * lgb_impact`, verified U23 `ROC-AUC = 0.9208`), then scales effective upside by competition strength:

$$
S_{\text{power}} = \operatorname{clip}\!\left(p_{\text{eff}} \times \frac{\text{league\_power\_rating}}{95.0} \times 100,\; 0,\; 100\right) \tag{10}
$$

### 3.2 Sample Confidence Saturation and Final Verdict
A striker scoring twice in 30 minutes projects `6.0 goals/90`—mathematically true yet useless for a multi-million transfer decision. `ml_service.py::_compute_decision()` damps extreme small-sample scores smoothly toward neutral `50.0`:

$$
C_{\text{season}}(m) = \operatorname{clip}\!\left(22 + 74(1 - e^{-m/900}),\; 20,\; 96\right), \qquad
C_{\text{video}}(m) = \operatorname{clip}\!\left(12 + 73(1 - e^{-m/12}),\; 12,\; 85\right) \tag{11}
$$

$$
w_c = 0.45 + 0.55\,\frac{C}{100}, \qquad D_{\text{final}} = 50 + (D_{\text{raw}} - 50)\,w_c \tag{12}
$$

#### Worked Small-Sample Comparison
Consider a trialist with an enthusiastic raw score $D_{\text{raw}} = 82.0$:
- Observed across $m = 0.5\text{ min}$ of video (`C_video(0.5) = 14.98%`): $w_c = 0.45 + 0.55(0.1498) = 0.5324$, pulling $D_{\text{final}} = 50 + 32(0.5324) = 67.0$ and yielding **`Monitor`** (since $C < 45.0\%$).
- Observed across $m = 1,800\text{ season minutes}$ (`C_season(1800) = 86.0%`): $w_c = 0.45 + 0.55(0.86) = 0.923$, yielding $D_{\text{final}} = 50 + 32(0.923) = 79.5$ and earning **`Strong Fit`** ($D_{\text{final}} \ge 68.0$ and $C \ge 45.0\%$).

![Model 1 and Model 3 Benchmarks and Confidence Saturation Curve](../assets/diagrams-rendered/fig02_ml_benchmarks_and_confidence.png)

*Figure 4.4: (a) Model 1 soft-voting ensemble weights; (b) verified out-of-sample holdout metrics across Models 1 and 3; (c) Decision Engine sample confidence saturation curves separating single-clip trials from full-season evaluations.*

---

## 4. Broadcast Computer Vision Geometry, Tracking, and Kinematics

### 4.1 Projective Pitch Homography and Bidirectional Flow Blending
Modeling the turf as the $Z = 0$ plane with FIFA dimensions $L = 105.0\text{ m}$ ($X \in [-52.5, +52.5]$) and $W = 68.0\text{ m}$ ($Y \in [-34.0, +34.0]$), a pinhole broadcast camera with intrinsics $K \in \mathbb{R}^{3\times 3}$ and extrinsics $[R \mid \mathbf{t}]$ maps metric pitch coordinates to pixels via a `3x3` projective homography $H$:

$$
s \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = K \begin{bmatrix} \mathbf{r}_1 & \mathbf{r}_2 & \mathbf{t} \end{bmatrix} \begin{bmatrix} X \\ Y \\ 1 \end{bmatrix}, \qquad
\begin{bmatrix} \tilde{X} \\ \tilde{Y} \\ \tilde{w} \end{bmatrix} = H \begin{bmatrix} u_{\text{foot}} \\ v_{\text{foot}} \\ 1 \end{bmatrix}, \qquad
X = \frac{\tilde{X}}{\tilde{w}},\;\; Y = \frac{\tilde{Y}}{\tilde{w}} \tag{13}
$$

In `backend/app/services/pitch_calib.py#L64-205`, `AutoPitchCalibrator` evaluates a 32-keypoint pitch detector only at sparse `~2 Hz` anchor intervals (`anchor_interval_sec = 0.5`), fits $H$ via RANSAC (`>= 4` keypoints above `min_conf = 0.48`), and enforces a Leave-One-Out Cross-Validation ceiling `max_loocv_m = 2.8 m` alongside field-of-view polygon coherence before accepting any anchor matrix.

![Coordinate Conventions and Bidirectional Homography Propagation](../assets/diagrams-rendered/fig09_pixel_to_pitch_coordinate_conventions.png)

*Figure 4.5: Image `(u, v)` to metric pitch `(X, Y)` projective coordinate mapping alongside bidirectional forward/backward optical-flow propagation between validated `2 Hz` anchors.*

Forward-only optical flow accumulates drift (`~0.42 m` over `0.5 s`), causing synthetic velocity spikes whenever a new keypoint anchor resets position (`CASE-002`). Within each continuous camera segment (never crossing scene cuts, max bridge `1.25 s`), we propagate both forward from left anchor $t_L$ and backward from right anchor $t_R$, align projective matrix signs ($\langle H_{\text{fwd}}, H_{\text{bwd}} \rangle \ge 0$), and interpolate linearly (`pitch_calib.py#L224-280`):

$$
\alpha(t) = \frac{t - t_L}{t_R - t_L} \in [0,1], \qquad
H_{\text{blend}}(t) = \frac{(1 - \alpha)H_{\text{fwd}}(t) + \alpha H_{\text{bwd}}(t)}{\big[(1 - \alpha)H_{\text{fwd}}(t) + \alpha H_{\text{bwd}}(t)\big]_{3,3}} \tag{14}
$$

#### Annotated Anchor & Propagation Loop (`pitch_calib.py#L190-255`)
```python
good = cf >= self.min_conf
if int(good.sum()) < 4:
    continue
fit = fit_homography(xy[good], coords_32[good], ransac_px=ransac_px)
if not np.isnan(fit.residual_m) and fit.residual_m > self.max_loocv_m:  # 2.8 m LOOCV gate
    continue
```

![32-Keypoint Pitch Frame and Bidirectional Anchor Homography Blending](../assets/diagrams-rendered/fig04_pitch_homography_blending.png)

*Figure 4.6: (a) Canonical 32-keypoint FIFA pitch coordinate map (`roboflow_pitch_coords_32`); (b) measured attenuation of `0.42 m` optical-flow boundary drift under bidirectional anchor blending.*

### 4.2 Kalman State Estimation, ByteTrack, and 5-Zone + SigLIP Target Lock
Each ByteTrack object tracks an 8-dimensional constant-velocity state $\mathbf{x}_k = [c_x, c_y, a, h, \dot{c}_x, \dot{c}_y, \dot{a}, \dot{h}]^\top$ with standard linear predict/update steps warped each frame by grass-masked affine Camera Motion Compensation (`estimate_pitch_cmc()`):

$$
\hat{\mathbf{x}}_{k \mid k-1} = F \hat{\mathbf{x}}_{k-1 \mid k-1}, \qquad
K_k = P_{k \mid k-1} H_m^\top \!\left(H_m P_{k \mid k-1} H_m^\top + R\right)^{-1} \tag{15}
$$

Two-stage Hungarian association (`track_activation_threshold=0.20`, `lost_track_buffer=3.5 s`, `minimum_matching_threshold=0.92`) pairs high-confidence detections first and recovers partially occluded tracks in Stage 2. When broadcast cuts or long occlusions break kinematic continuity, `backend/app/services/target_reid.py#L61-147` applies a multi-layer identity gate before stitching any tracklet or crossing `60 s` chunk boundaries:

1. **5-Zone Appearance Similarity:** Compares grass-masked HSV histograms across Head, Torso, Shorts, Boots, and Lower body plus bounding geometry (`0.35` torso + `0.22` shorts + `0.15` boots + `0.14` head + `0.14` shape), gated strictly by median torso CIELAB color distance ($\|\mathbf{lab}_{\text{ref}} - \mathbf{lab}_{\text{cand}}\|_2 > 34.0 \implies \text{sim} = 0.0$).
2. **Exponential Moving Average Gallery (`alpha = 0.20`):** `merge_reid_ema()` updates descriptors as $0.80\,\mathbf{v}_{\text{old}} + 0.20\,\mathbf{v}_{\text{new}}$ strictly on verified matches so wrong players never poison the anchor template.
3. **Periodic 5.0-Second SigLIP Audit:** `google/siglip-base-patch16-224` (`768-D` normalized crop vector) verifies the active target every `5.0 s` and resolves ambiguous stitches across chunks and replay cuts.

![ByteTrack, Camera CMC, 5-Zone ReID, and 5s SigLIP Identity Flow](../assets/diagrams-rendered/fig08_reid_bytetrack_siglip_flow.png)

*Figure 4.7: Full broadcast identity continuity stack separating fast frame-level Kalman+CMC association from semantic `5.0 s` SigLIP verification and chunk-boundary stitching.*

> **Annotated 5-Zone ReID Gate (`backend/app/services/target_reid.py#L114-146`):** Notice the hard opponent-kit cutoff on line 119: even if aspect ratio and boots look identical, exceeding `34.0` CIELAB units immediately forces similarity to zero before computing HSV cosine similarity (`0.35 * t_score + 0.22 * sh_score + 0.15 * bt_score + 0.14 * h_score + 0.14 * s_geom`).

### 4.3 Kinematics Signal Filtering and Shot Geometry
Differentiating raw `15 fps` projected positions amplifies $\sigma = 0.16\text{ m}$ homography noise by $15\times$ (`12.2 km/h` while standing still). `pitch_calib.py::compute_chunk_metric_kinematics` runs four sequential filters strictly inside continuous visible runs:
1. Reject neighbor jumps exceeding $v_{\max} = 12.0\text{ m/s}$ (`43.2 km/h`).
2. Apply a 3-point centered median filter followed by a centered rolling mean (`~0.48 s` window).
3. Integrate displacement with a `0.04 m` stationary deadband:

$$
D_{\text{chunk}} = \sum_i d_i \cdot \mathbb{I}\!\left[d_i \ge 0.04\text{ m} \;\wedge\; \frac{d_i}{\Delta t_i} \le 12.0\text{ m/s}\right], \qquad
d_{90} = \frac{D_{\text{total}}}{1000} \cdot \frac{90.0}{m_{\text{active}}} \tag{16}
$$

4. Evaluate finite-chord velocity over $\Delta t_c \approx 0.28\text{ s}$, taking the 98.5th percentile for peak sprint speed (`>= 15` valid frames) and counting sprints sustained at $v(t) \ge 7.0\text{ m/s}$ (`25.2 km/h`) for $\ge 0.45\text{ s}$ with a `1.0 s` cooldown.

![Kinematics Noise Attenuation and Cumulative Distance Integration](../assets/diagrams-rendered/fig05_kinematics_filtering.png)

*Figure 4.8: Effect of 4-stage spatial-temporal filtering: elimination of `12+ km/h` static jitter and false `>35 km/h` spikes while preserving true sprint accelerations.*

---

## 5. Local Bilingual Sublinear TF-IDF Retrieval (`scouting_rag.py`)

Given methodology documents and `~24,757` player strings containing exact club names, leagues, and numeric traits, `ScoutingRAGIndex` computes two sparse n-gram (`1..2`) matrices on CPU in `< 0.6 s` without reserving GPU VRAM. For term $t$ in document $d$ across corpus size $N$:

$$
\operatorname{tf}_{\text{sub}}(t, d) =
\begin{cases}
1 + \ln \operatorname{tf}(t, d) & \text{if } \operatorname{tf}(t, d) > 0 \\
0 & \text{otherwise}
\end{cases}, \qquad
\operatorname{idf}(t) = \ln\!\left(\frac{1 + N}{1 + \operatorname{df}(t)}\right) + 1 \tag{17}
$$

Each document vector $\mathbf{v}_d$ is $\ell_2$-normalized so query retrieval reduces to a sparse dot product $\mathbf{v}_q^\top \mathbf{v}_d \in [0, 1]$ after `_expand_query_bilingual()` appends canonical tokens for Arabic scouting terms (`"الدوري المصري"` $\to$ `Egypt EGY Premier League`).

---

## 6. Checkpoint Exercises (Student & Reviewer Verification)

1. **Hellinger Sensitivity Exercise:** Using Equation `(6)`, compute $\operatorname{Sim}(q, c)$ in `[0, 100]` between two midfielders whose normalized `32-D` metric embeddings satisfy $\mathbf{z}_{\text{metric},q}^\top \mathbf{z}_{\text{metric},c} = 0.90$, if both place `0.81` probability on `Advanced_Playmaker_10` vs. one placing `0.81` on `Ball_Winning_Destroyer` (remainder orthogonal). Confirm manually why the `0.36` Hellinger subspace weight prevents cross-archetype false twins even when raw passing volume is high.
2. **LOOCV Gate Calculation:** Inspect `pitch_calib.py#L194-200`. What happens to speed and distance integration inside a `3.0 s` broadcast pan if an anchor frame yields only `3` confident pitch keypoints or `fit.residual_m = 3.1 m`? Trace why `max_bridge_s = 1.25 s` bounds optical-flow drift instead of extrapolating blindly across the entire pan.
3. **Zero-Divide / MNAR Audit:** Verify from `ML Project/src/preprocessing.py#L165-177` how `PositionGroupImputer` distinguishes `shots_total_per90 = NaN` from `shot_on_target_pct = NaN`, and check the result against `pytest backend/tests/test_new_galacticos_api.py -v`.
