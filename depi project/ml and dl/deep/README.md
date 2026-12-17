# Deep Learning Architectures (`ml and dl/deep/`)

Contains the exact PyTorch neural network architectures (`dl_models.py`) trained and ensembled in New Galácticos:
1. **`PLRMultiTaskRoleNet`** (Model 1): Periodic Linear-ReLU (Fourier) tabular embeddings + multi-task primary/secondary role heads (`23.8%` OOF soft-voting weight).
2. **`DenoisingMetricAutoencoder`** (Model 2): 32-D tactical style bottleneck trained with reconstruction + supervised contrastive (SupCon) + decorrelation losses.
3. **`PLRBreakoutMultiTaskNet`** (Model 3): Zero-shot senior-trained multi-task network predicting calibrated breakout probability + expected rating (`xRating`).
