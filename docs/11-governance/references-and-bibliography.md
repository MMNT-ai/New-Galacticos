# Chapter 12 — References, Literature, and Further Reading

Every model, mathematical equation, architecture pattern, and engineering discipline in **New Galácticos** stands on peer-reviewed machine learning research, sports computer vision benchmarks, software architecture standards, and practitioner handbooks.

---

## 1. Machine Learning, Tabular Deep Learning, and Calibration

1. **Gorishniy, Y., Rubachev, I., & Babenko, A. (2022).** *On Embeddings for Numerical Features in Tabular Deep Learning.* Advances in Neural Information Processing Systems (**NeurIPS 2022**). — Primary mathematical foundation for the Periodic Linear-ReLU (`PLR`) sinusoidal embeddings in `PLRMultiTaskRoleNet` and `PLRBreakoutMultiTaskNet`.
2. **Zbontar, J., Jing, L., Misra, I., LeCun, Y., & Deny, S. (2021).** *Barlow Twins: Self-Supervised Learning via Redundancy Reduction.* International Conference on Machine Learning (**ICML 2021**). — Cross-correlation redundancy-reduction penalty used inside Model 2's `DenoisingMetricAutoencoder`.
3. **Khosla, P., et al. (2020).** *Supervised Contrastive Learning.* Advances in Neural Information Processing Systems (**NeurIPS 2020**). — Contrastive objective aligning players sharing verified tactical roles inside Model 2's 32-D metric latent space.
4. **Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018).** *CatBoost: Unbiased Boosting with Categorical Features.* **NeurIPS 2018** — Ordered boosting backbone in Models 1 and 3 (`42.32%` primary weight in Model 1).
5. **Chen, T., & Guestrin, C. (2016).** *XGBoost: A Scalable Tree Boosting System.* **ACM SIGKDD 2016** — Second-highest ensemble contributor in Model 1 (`33.11%`) and Model 3 (`25.0%`).
6. **Ke, G., et al. (2017).** *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* **NeurIPS 2017** — Tree-based ensemble component (`cat_impact` + `lgb_impact` Usage-Blind video path).
7. **Platt, J. C. (1999).** *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods.* MIT Press. — Log-odds logistic calibration achieving `ECE = 0.014` on Model 3's unseen U23 holdout set.
8. **McInnes, L., Healy, J., & Melville, J. (2018).** *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction.* arXiv:1802.03426. — Nonlinear 2-D manifold projection powering our 7,033-player tactical embedding map.
9. **Little, R. J. A., & Rubin, D. B. (2019).** *Statistical Analysis with Missing Data* (3rd ed.). Wiley. — Formal taxonomy (`MCAR` / `MAR` / `MNAR`) justifying semantic `PositionGroupImputer` handling instead of blind median or zero imputation.

---

## 2. Computer Vision, Multi-Object Tracking, and Sports Kinematics

10. **Carion, N., Massa, F., Synnaeve, G., Usunier, N., Kirillov, A., & Zagoruyko, S. (2020).** *End-to-End Object Detection with Transformers (DETR).* **ECCV 2020**, and **Roboflow RF-DETR Architecture (2025)** (`github.com/roboflow/rf-detr`). — End-to-end NMS-free real-time transformer detector (`RFDetrDetector`, `res=640`).
11. **Roboflow Sports Team (2024–2025).** *Roboflow Sports: Football Player Detection, Pitch Keypoints, and Ball Tracking.* `github.com/roboflow/sports`. — Canonical 32-keypoint FIFA pitch coordinate specification (`roboflow_pitch_coords_32`) and football-domain YOLOv8 detector weights used in our A/B pipeline.
12. **Zhang, Y., Sun, P., Jiang, Y., Yu, D., Weng, F., Yuan, Z., Luo, P., Liu, W., & Wang, X. (2022).** *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* **ECCV 2022**. — Two-stage Hungarian IoU assignment with high- and low-confidence recovery (`lost_track_buffer=3.5 s`).
13. **Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023).** *Sigmoid Loss for Language Image Pre-Training (SigLIP).* **ICCV 2023**. — Local FP16 visual representation backbone powering 5-second ReID auditing and cross-chunk player identity locking.
14. **Fischler, M. A., & Bolles, R. C. (1981).** *Random Sample Consensus (RANSAC): A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography.* Communications of the ACM. — Outlier-resistant planar homography estimation (`H`) gated by `<= 2.8 m` LOOCV error.
15. **Lucas, B. D., & Kanade, T. (1981).** *An Iterative Image Registration Technique with an Application to Stereo Vision.* **IJCAI 1981**. — Masked background optical flow frame-to-frame camera motion propagation between pitch anchors.
16. **Savitzky, A., & Golay, M. J. E. (1964) & Welch, G. / Bishop, G. (1995).** *Smoothing and Differentiation of Data* (`Analytical Chemistry`) & *An Introduction to the Kalman Filter* (UNC-Chapel Hill). — Mathematical foundations behind ByteTrack motion prediction and finite-chord kinematics noise attenuation.

---

## 3. Retrieval, LLM Agents, and Software Engineering Standards

17. **Huyen, C. (2022).** *Designing Machine Learning Systems: An Iterative Process for Production-Ready Applications.* O'Reilly Media. — Guiding engineering reference for training-serving skew prevention, data validation, and feedback-driven iteration.
18. **Huyen, C. (2024).** *AI Engineering: Building Applications with Foundation Models.* O'Reilly Media. — Practical discipline for tool-calling guardrails, prompt evaluation, latency engineering, and anti-hallucination verification.
19. **Géron, A. (2022).** *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.) / *PyTorch Edition*. O'Reilly Media. — Reference patterns for Scikit-Learn custom transformers (`BaseEstimator`, `TransformerMixin`) and PyTorch training loops.
20. **Alammar, J., & Grootendorst, M. (2024).** *Hands-On Large Language Models: Language Understanding and Generation.* O'Reilly Media. — Retrieval-augmented generation (`RAG`), sublinear TF-IDF lexical retrieval, and function-calling agent patterns.
21. **Iusztin, P., & Labonne, M. (2024).** *LLM Engineer's Handbook.* Packt Publishing. — Production LLM routing, prompt versioning, and structured tool orchestration practices.
22. **Schick, T., et al. (2023).** *Toolformer: Language Models Can Teach Themselves to Use Tools.* arXiv:2302.04761, and **Yao, S., et al. (2023).** *ReAct: Synergizing Reasoning and Acting in Language Models.* **ICLR 2023**. — Theoretical basis for bounded multi-round tool execution in `conversational_agent.py`.
23. **Salton, G., & Buckley, C. (1988).** *Term-Weighting Approaches in Automatic Text Retrieval.* Information Processing & Management. — Sublinear TF-IDF + L2 cosine normalization formula used in `ScoutingRAGIndex`.
24. **ISO/IEC/IEEE 42010:2022, arc42 Template (`arc42.org`), Brown, S. (C4 Model), Procida, D. (Diátaxis), & OpenAPI Specification 3.1.0.** — Structural software architecture and technical documentation standards governing Volume I.
25. **Mitchell, M., et al. (2019) & Gebru, T., et al. (2021).** *Model Cards for Model Reporting* (**ACM FAT 2019**) & *Datasheets for Datasets* (**Communications of the ACM**). — Evidence and transparency conventions applied across Parts 04, 06, and 09.
