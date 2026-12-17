# Chapter 4 — Sports Computer Vision Textbook & Mathematical Reference

> **Status:** `Implemented` · Verified against commit `b63b4ae`  
> **Primary Source Files:** [`backend/app/services/cv_service.py`](../backend/app/services/cv_service.py), [`backend/app/services/pitch_calib.py`](../backend/app/services/pitch_calib.py), [`backend/app/services/target_reid.py`](../backend/app/services/target_reid.py), [`backend/app/services/detector_ab.py`](../backend/app/services/detector_ab.py), [`pitch-replay/src/pitch_replay/extract/`](../pitch-replay/src/pitch_replay/extract/)

---

## 4.1 Why Football Broadcast Video Is One of the Hardest Problems in CV

To a beginner, tracking a football player looks easy — *"just draw boxes around people!"* In a real TV broadcast, **six simultaneous phenomena** break naive trackers:
1. **Continuous Camera Pan/Tilt/Zoom (PTZ):** Even a stationary player moves across pixels when the camera pans.
2. **Hard Broadcast Cuts & Slow-Motion Replays:** Camera angle jumps instantaneously to a close-up, resetting every local Track ID.
3. **Dense Crowd Occlusions:** During corners or tackles, 4 players in identical team kits overlap into a single blob.
4. **Perspective Foreshortening:** A 50-pixel move near the bottom touchline might be `1.8 metres`, while the exact same 50 pixels on the far touchline is `4.6 metres`!
5. **Tiny High-Speed Ball:** The football is only `8–16 px` wide, motion-blurred at `25+ m/s`, and easily confused with white socks or the penalty spot.
6. **Airborne Ball Ambiguity:** Planar homography assumes points lie on the grass ($Z = 0$); a lofted cross 10 metres in the air projects onto the wrong ground spot!

This chapter teaches the exact **geometry, linear algebra, probability, and signal processing** that New Galácticos uses to solve each problem cleanly.

---

## 4.2 Coordinate Systems & Projective Homography ($H \in \mathbb{R}^{3\times 3}$)

### Intuition: Flat Plane to Camera Plane
A football pitch is a known flat rectangle: **length $L = 105.0\text{ m}$** ($X \in [-52.5, +52.5]$), **width $W = 68.0\text{ m}$** ($Y \in [-34.0, +34.0]$), with all ground points lying on $Z = 0$.

Under the pinhole camera model with intrinsics $K \in \mathbb{R}^{3\times 3}$ and extrinsics $[R \mid \mathbf{t}]$, a 3D world point $\mathbf{P} = [X, Y, 0, 1]^\top$ projects to pixel $\mathbf{u} = [u, v, 1]^\top$ via:
$$s \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = K \begin{bmatrix} \mathbf{r}_1 & \mathbf{r}_2 & \mathbf{r}_3 & \mathbf{t} \end{bmatrix} \begin{bmatrix} X \\ Y \\ 0 \\ 1 \end{bmatrix} = \underbrace{K \begin{bmatrix} \mathbf{r}_1 & \mathbf{r}_2 & \mathbf{t} \end{bmatrix}}_{H_{\text{pitch}\to\text{img}} \in \mathbb{R}^{3\times 3}} \begin{bmatrix} X \\ Y \\ 1 \end{bmatrix}$$

Because $H$ is invertible (up to a non-zero scale factor $s$, leaving **8 degrees of freedom**), we invert it to map any player's **footpoint** $(u_{\text{foot}}, v_{\text{foot}}) = (\frac{x_1 + x_2}{2},\, y_2)$ from pixels directly into **pitch metres**:
$$\begin{bmatrix} \tilde{X} \\ \tilde{Y} \\ \tilde{w} \end{bmatrix} = H \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}, \qquad X = \frac{\tilde{X}}{\tilde{w}}\;[\text{m}], \quad Y = \frac{\tilde{Y}}{\tilde{w}}\;[\text{m}]$$

![Roboflow 32-Keypoint Pitch Coordinate System and Bidirectional Homography Blending](figures/06_cv_homography_and_pitch_32kp.png)

### Direct Linear Transform (DLT), RANSAC & LOOCV Quality Gate
- **Minimum correspondences:** Each matched keypoint $(u_i, v_i) \leftrightarrow (X_i, Y_i)$ gives **2 linear equations** in the 8 unknowns of $H$, so at least **4 non-collinear keypoints** are required.
- **Roboflow 32-Keypoint Detector (`football-pitch-detection.pt`):** Detects 32 canonical pitch landmarks (`roboflow_pitch_coords_32` in `auto_pitch.py`, e.g., `#0` left corner `(-52.5, -34.0)`, `#8` left penalty spot `(-41.5, 0.0)`, `#13/#16` halfway touchlines `(0, ±34.0)`).
- **RANSAC + Leave-One-Out Cross-Validation (LOOCV):** In `pitch_calib.py`, `fit_homography()` runs OpenCV RANSAC (`ransac_px` scaled to frame width) and computes the **LOOCV residual** (fitting $H$ without keypoint $i$, projecting $i$, and measuring Euclidean error in metres). Any anchor frame with $\text{LOOCV} > 3.5\text{ m}$ or degenerate `visible_polygon` is rejected!

### Bidirectional Anchor Homography Blending (`pitch_calib.py`)
Running the keypoint detector only on **~2 Hz anchor frames** saves 85% GPU time, with fast masked optical flow (`_fast_pitch_homography_step`, masking out player boxes so moving players don't corrupt background motion) bridging frames between anchors:
$$H_{t+1} = H_t \, M_{t\to t+1}^{-1}$$

**Why Forward-Only Propagation Fails (See [CASE-002](06-engineering-case-studies-and-postmortems.md#case-002-homography-step-jump-speed-inflation)):** Optical flow accumulates slight drift over `0.5 s` (~0.3–0.5 m). When the next anchor resets $H$, every player's projected position jumps instantaneously by `0.4 m` in `1/15 s`, creating a fake **$22\text{ km/h}$ velocity spike**!

**Our Solution — Bidirectional Linear Blending:** Inside every continuous camera segment, we propagate both **forward** from left anchor $t_L$ ($H_{\text{fwd}}$) and **backward** from right anchor $t_R$ ($H_{\text{bwd}}$), align projective sign ($\langle H_{\text{fwd}}, H_{\text{bwd}} \rangle \ge 0$), and smoothly blend:
$$\alpha(t) = \frac{t - t_L}{t_R - t_L} \in [0, 1], \qquad H_{\text{blend}}(t) = \frac{(1 - \alpha) H_{\text{fwd}}(t) + \alpha H_{\text{bwd}}(t)}{\big[(1 - \alpha) H_{\text{fwd}}(t) + \alpha H_{\text{bwd}}(t)\big]_{3,3}}$$
This guarantees $C^0$ continuity at every anchor boundary!

---

## 4.3 Object Detection: Football-Trained YOLO vs RF-DETR (`detector_ab.py`)

### Core Metrics (IoU, NMS, mAP)
For two axis-aligned bounding boxes $A = (x_1^A, y_1^A, x_2^A, y_2^A)$ and $B$:
$$\text{IoU}(A, B) = \frac{\text{Area}(A \cap B)}{\text{Area}(A) + \text{Area}(B) - \text{Area}(A \cap B)} \in [0, 1]$$

| Detector Backend | Architecture | Training Domain | Key Trade-off in New Galácticos |
|---|---|---|---|
| **Roboflow Football YOLO** (`yolo`) | Single-stage anchor-free CNN + NMS | Fine-tuned specifically on football (`player`, `goalkeeper`, `referee`, `ball`) | Fast on 4–6 GB GPUs; natively separates `goalkeeper` & `referee` from outfield players! |
| **RF-DETR Nano** (`rfdetr`) | End-to-end Vision Transformer (Hungarian bipartite loss, no NMS) | General COCO + sports transfer | Strong on crowded occlusions; resolution must be divisible by `32` (`640`, `768`, `960`). |

Users can compare both backends live on any match clip via the **A/B Detection Benchmark** (`POST /api/video/ab-benchmark`) measuring FPS, player recall, and ball detection rate.

---

## 4.4 Multi-Object Tracking: Kalman Filter, Hungarian Assignment & ByteTrack

### 1. Constant-Velocity Kalman Filter
Each tracked player $i$ maintains an 8-dimensional state vector $\mathbf{x}_k = [c_x, c_y, a, h, \dot{c}_x, \dot{c}_y, \dot{a}, \dot{h}]^\top$ (box center, aspect ratio, height, and their frame-to-frame velocities):
- **Predict Step:** $\hat{\mathbf{x}}_{k|k-1} = F \hat{\mathbf{x}}_{k-1|k-1}$, $\quad P_{k|k-1} = F P_{k-1|k-1} F^\top + Q$
- **Update Step (when matched to detection $\mathbf{z}_k$):**
  $$K_k = P_{k|k-1} H_m^\top \big(H_m P_{k|k-1} H_m^\top + R\big)^{-1}, \qquad \hat{\mathbf{x}}_{k|k} = \hat{\mathbf{x}}_{k|k-1} + K_k(\mathbf{z}_k - H_m \hat{\mathbf{x}}_{k|k-1})$$

### 2. ByteTrack Two-Stage Hungarian Association (Zhang et al., ECCV 2022)
Standard trackers discard detections with confidence `< 0.5`, causing players to vanish the instant they are partially occluded. **ByteTrack** keeps low-confidence detections (`0.20–0.50`) and solves the linear assignment problem $\min_{\pi} \sum_i C_{i,\pi(i)}$ in **two stages**:
1. **Stage 1:** Match active tracks against **high-confidence** detections using IoU cost $C_{ij} = 1 - \text{IoU}(b_i^{\text{pred}}, d_j^{\text{high}})$.
2. **Stage 2:** Match **remaining unmatched tracks** against **low-confidence** detections — recovering occluded players without spawning false-positive ghost tracks!
3. **Configuration in `cv_service.py`:** `track_activation_threshold=0.20`, `lost_track_buffer=3.5 s`, `minimum_matching_threshold=0.92`.

---

## 4.5 Visual Re-Identification & Cross-Chunk Tracklet Stitching (`target_reid.py`)

ByteTrack is **motion-only** — after a 4-second occlusion or a broadcast camera cut, ByteTrack assigns a brand-new Track ID (`#13 → #41` or `#13 → #142`). New Galácticos solves identity persistence with a **3-Layer Hybrid ReID Gallery**:

![3-Layer Target Identity Persistence: ByteTrack, 5-Second SigLIP Audit, and Cross-Chunk Stitching](figures/07_tracking_bytetrack_reid_stitching.png)

1. **Torso-Focused Color Descriptors (HSV + CIELAB):**
   Crops the player's upper torso (`y ∈ [18%, 55%]`, `x ∈ [22%, 78%]`), masks out green grass pixels, and extracts a normalized HSV histogram + median CIELAB color vector $\mathbf{L}^* \mathbf{a}^* \mathbf{b}^*$ (perceptually uniform Euclidean color distance $\Delta E$).
2. **SigLIP Vision Transformer Embeddings (`siglip_vision_fp16`, 5-Second Audit):**
   Runs local FP16 SigLIP vision encoder every `5.0 s` (and on every candidate stitch) to produce $\ell_2$-normalized appearance vectors $\mathbf{e} \in \mathbb{S}^{d-1}$, scored via cosine similarity $\mathbf{e}_{\text{cand}}^\top \mathbf{e}_{\text{anchor}}$.
3. **EMA Gallery Update & Single-Frame Occlusion Immunity:**
   The target anchor updates smoothly via Exponential Moving Average ONLY on high-confidence matches ($\mathbf{e}_{\text{EMA}} \leftarrow 0.85\,\mathbf{e}_{\text{EMA}} + 0.15\,\mathbf{e}_t$) so a 1-frame occlusion can NEVER poison the gallery or wipe out clean frames!
4. **Team Jersey Locking Across Chunks (`cv_service.py`):**
   Outfield players (strictly **excluding** `goalkeeper` and `referee` classes!) are clustered into 2 teams using CIELAB KMeans (`k=2`). Even if the target player was stitched onto a new ID in Chunk 2, `target_team` is locked by finding the nearest KMeans centroid to `anchor_gallery.primary_desc["torso_lab"]`:
   $$\text{team}(\text{target}) = \arg\min_{c \in \{0, 1\}} \big\|\,\mathbf{lab}_{\text{anchor}} - \boldsymbol{\mu}_c\,\big\|_2$$

---

## 4.6 Physical Kinematics Filtering & Event Recognition

### Why Raw Frame-to-Frame $d/dt$ Lies
If a player stands still while homography jitters by $\sigma = 0.16\text{ m}$ at $15\text{ fps}$, raw 1-frame velocity is:
$$v_{\text{raw}} \approx \frac{\sqrt{2}\cdot 0.16}{1/15} \approx 3.4\text{ m/s} = 12.2\text{ km/h (while standing still!)}$$
Over 90 minutes, that noise alone would hallucinate `+18 km` of fake running!

![Kinematics Smoothing Comparison (Raw Jitter vs Filtered Chord Speed) and Calibrated Event Rules](figures/08_kinematics_smoothing_and_events.png)

### Our 4-Stage Physically Valid Kinematics Pipeline (`pitch_calib.py::compute_chunk_metric_kinematics`)
1. **Teleport Outlier Rejection:** Drop any sample whose immediate neighbor speed exceeds human physiological limit $v_{\max} = 12.0\text{ m/s}$ ($43.2\text{ km/h}$).
2. **Median + Centered Mean Coordinate Filter** (strictly within continuous runs — never smoothing across occlusion gaps!):
   - 3-point centered median filter (kills isolated 1-frame homography glitches) followed by centered rolling mean (`~0.48 s` window).
3. **Distance Integration with Stationary Deadband:**
   $$D_{\text{chunk}} = \sum_{i} d_i \cdot \mathbb{I}\!\left[d_i \ge 0.04\text{ m} \;\land\; \frac{d_i}{\Delta t_i} \le 12.0\text{ m/s}\right], \qquad d_{90} = \frac{D_{\text{total}}}{1000} \cdot \frac{90.0}{m_{\text{active}}}$$
4. **0.28-Second Chord Velocity & Sprint Episodes:**
   Speed is computed across a finite chord $\Delta t_c \approx 0.28\text{ s}$ (instead of single-frame `dt`) and peak speed uses the **98.5th percentile** (when $\ge 15$ samples). A **sprint episode** requires $v(t) \ge 7.0\text{ m/s}$ ($25.2\text{ km/h}$) sustained for $\ge 0.45\text{ s}$ with a `1.0 s` cooldown.

### Calibrated Ball Filtering & Match Event Rules (`cv_service.py`)
- **Static False-Positive Ball Rejection:** Any stationary ball cluster persisting $> 1.0\text{ s}$ without moving (e.g., penalty spot or corner flag) is stripped before possession attribution.
- **Possession with 1-Frame Debounce:** Nearest player within `2.5 m` (calibrated pitch metres, or `2.3 × median_player_height` px fallback); single-frame flickers `A → B → A` within `≤ 0.35 s` are collapsed to `A`.
- **Passes & Key Passes:** Same-team possession transfer within `≤ 4.0 s`. Counts as a **Key Pass** if followed by a shot within `4.0 s` **OR** received inside the opponent's penalty box ($\text{sign} \cdot x_r \ge 36.0\text{ m}$ and $|y_r| \le 20.16\text{ m}$).
- **Opponent-Only Dribbles:** Carry displacement $\ge 2.0\text{ m}$ within `2.5 m` of an actual **opponent** (`team != target_team`). If dispossessed by that opponent within `0.45 s`, records a failed dribble attempt (`attempts += 1`, `success += 0`).
- **Calibrated Shots & On-Target Projection:** Ball velocity spike $\ge 14.0\text{ m/s}$ in attacking half ($\text{sign} \cdot x_0 \ge 12.0\text{ m}$) projected linearly to the goal line $x = \text{sign} \cdot 52.5\text{ m}$:
  $$t_{\text{goal}} = \frac{\text{sign}\cdot 52.5 - x_0}{v_x} > 0, \qquad y_{\text{goal}} = |y_0 + v_y t_{\text{goal}}|$$
  - Shot: $y_{\text{goal}} \le 11.5\text{ m}$ · **Shot on Target:** $y_{\text{goal}} \le 3.66\text{ m}$ (official FIFA half-goal width!).

### Worked Numerical Example (Shot On-Target Geometry)
Suppose a right-attacking forward strikes the ball at $(x_0, y_0) = (34.5\text{ m}, 4.0\text{ m})$ with velocity $(v_x, v_y) = (18.0\text{ m/s}, -2.5\text{ m/s})$:
1. Speed: $v = \sqrt{18.0^2 + (-2.5)^2} = \sqrt{330.25} = \mathbf{18.17\text{ m/s}} \ge 14.0\text{ m/s}$ ✓
2. Time to goal line ($+52.5\text{ m}$): $t_{\text{goal}} = (52.5 - 34.5) / 18.0 = \mathbf{1.0\text{ s}} > 0$ ✓
3. Crossing offset: $y_{\text{goal}} = |4.0 + (-2.5)(1.0)| = \mathbf{1.5\text{ m}} \le 3.66\text{ m} \implies$ **Shot on Target!** ✓

---

**Next Chapter →** [Chapter 5 — Conversational AI Scouting Agency & Local Hybrid RAG](05-ai-scouting-agent-and-rag.md)
