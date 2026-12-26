"""Deep learning tabular models (PyTorch CUDA) and pretrained tabular foundation model helpers.

Includes:
- `PLRMultiTaskRoleNet`: Periodic Numerical Embeddings (PLR) + Residual backbone with
  position-masked softmax and multi-task primary/secondary role heads.
- `TacticalMetricAutoencoder`: Denoising + decorrelated + SupCon deep metric learner for
  playing-style similarity retrieval.
- `PLRBreakoutMultiTaskNet`: Joint elite-classification + continuous expected rating (xRating)
  deep tabular network for U23 scouting.
- `get_device`, `seed_everything`, and safe wrappers for pretrained `TabICL` / `TabPFN`.
"""

from __future__ import annotations

import copy
import math
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_gpu: bool = True) -> torch.device:
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class PeriodicEmbeddings(nn.Module):
    """Periodic / Fourier numerical feature embeddings (Gorishniy et al., NeurIPS 2022).

    Maps each scalar feature x_j into [sin(2*pi*c*x_j), cos(2*pi*c*x_j)] followed by a
    per-feature linear projection + SiLU. Helps neural nets capture sharp tabular thresholds.
    """

    def __init__(self, n_features: int, n_frequencies: int = 16, d_out: int = 8, sigma: float = 0.5):
        super().__init__()
        self.coefficients = nn.Parameter(torch.randn(n_features, n_frequencies) * sigma)
        self.linear = nn.Parameter(torch.randn(n_features, 2 * n_frequencies, d_out) * (1.0 / math.sqrt(2 * n_frequencies)))
        self.bias = nn.Parameter(torch.zeros(n_features, d_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F) -> angles: (B, F, K)
        angles = 2.0 * math.pi * x.unsqueeze(-1) * self.coefficients.unsqueeze(0)
        trig = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (B, F, 2K)
        out = torch.einsum("bfk,fkd->bfd", trig, self.linear) + self.bias.unsqueeze(0)
        return F.silu(out).flatten(start_dim=1)  # (B, F * d_out)


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.20):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout * 0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class _MultiTaskRoleArchitecture(nn.Module):
    def __init__(
        self,
        n_num: int,
        n_classes: int,
        n_pos: int = 3,
        hidden_dim: int = 256,
        embed_dim: int = 64,
        n_blocks: int = 3,
        dropout: float = 0.22,
    ):
        super().__init__()
        self.plr = PeriodicEmbeddings(n_num, n_frequencies=12, d_out=6, sigma=0.4)
        self.pos_emb = nn.Embedding(n_pos, 16)
        in_dim = n_num * 6 + n_num + 16  # PLR + raw skip + position embedding

        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)])
        self.bottleneck = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, embed_dim),
            nn.SiLU(),
        )
        self.primary_head = nn.Linear(embed_dim, n_classes)
        self.secondary_head = nn.Linear(embed_dim, n_classes)

    def encode(self, x_num: torch.Tensor, pos_idx: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.plr(x_num), x_num, self.pos_emb(pos_idx)], dim=-1)
        h = self.input_proj(h)
        for blk in self.blocks:
            h = blk(h)
        return self.bottleneck(h)

    def forward(self, x_num: torch.Tensor, pos_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self.encode(x_num, pos_idx)
        return self.primary_head(emb), self.secondary_head(emb), emb


class PLRMultiTaskRoleNet:
    """Position-masked Multi-Task Tabular Deep Network for Primary & Secondary Tactical Roles.

    Uses `y_secondary` strictly as an auxiliary training target on training folds only (never
    as an input feature), learning a shared 64-D tactical representation.
    """

    def __init__(
        self,
        class_names: list[str] | np.ndarray,
        role_to_pos: dict[str, str],
        hidden_dim: int = 256,
        embed_dim: int = 64,
        n_blocks: int = 3,
        dropout: float = 0.22,
        lr: float = 1.5e-3,
        weight_decay: float = 2e-4,
        batch_size: int = 128,
        epochs: int = 80,
        patience: int = 12,
        secondary_loss_weight: float = 0.45,
        label_smoothing: float = 0.03,
        seed: int = 42,
        prefer_gpu: bool = True,
    ):
        self.class_names = list(class_names)
        self.role_to_pos = dict(role_to_pos)
        self.pos_vocab = ["DEF", "MID", "FWD"]
        self.pos_to_id = {p: i for i, p in enumerate(self.pos_vocab)}
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim
        self.n_blocks = n_blocks
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.secondary_loss_weight = secondary_loss_weight
        self.label_smoothing = label_smoothing
        self.seed = seed
        self.device = get_device(prefer_gpu)

        # Precompute binary mask (3 positions x n_classes): True where role belongs to position
        mask = np.zeros((len(self.pos_vocab), len(self.class_names)), dtype=bool)
        for p_idx, p_name in enumerate(self.pos_vocab):
            for c_idx, c_name in enumerate(self.class_names):
                if self.role_to_pos[c_name] == p_name:
                    mask[p_idx, c_idx] = True
        self.pos_role_mask_np = mask
        self.model_: _MultiTaskRoleArchitecture | None = None
        self.history_: dict[str, list[float]] = {}

    def _encode_pos(self, pos_groups: np.ndarray) -> np.ndarray:
        return np.array([self.pos_to_id[str(p)] for p in pos_groups], dtype=np.int64)

    def fit(
        self,
        X_num: np.ndarray,
        y_primary: np.ndarray,
        pos_groups: np.ndarray,
        y_secondary: np.ndarray | None = None,
        val_fraction: float = 0.12,
    ) -> "PLRMultiTaskRoleNet":
        seed_everything(self.seed)
        X_num = np.asarray(X_num, dtype=np.float32)
        y_primary = np.asarray(y_primary, dtype=np.int64)
        pos_ids = self._encode_pos(pos_groups)
        has_sec = y_secondary is not None
        y_sec = np.asarray(y_secondary, dtype=np.int64) if has_sec else np.zeros_like(y_primary)

        # Internal stratified split strictly inside the passed training fold for early stopping
        rng = np.random.default_rng(self.seed)
        val_idx_list, tr_idx_list = [], []
        for cls in np.unique(y_primary):
            cls_idx = np.where(y_primary == cls)[0]
            rng.shuffle(cls_idx)
            n_val = max(1, int(round(len(cls_idx) * val_fraction)))
            val_idx_list.append(cls_idx[:n_val])
            tr_idx_list.append(cls_idx[n_val:])
        tr_idx = np.concatenate(tr_idx_list)
        val_idx = np.concatenate(val_idx_list)

        # Mild inverse-sqrt class weights to help minority roles (e.g. Box_To_Box_Midfielder)
        counts = np.bincount(y_primary[tr_idx], minlength=len(self.class_names)).astype(np.float32)
        weights = np.where(counts > 0, (counts.mean() / np.maximum(counts, 1.0)) ** 0.35, 1.0)
        weights_t = torch.tensor(weights, dtype=torch.float32, device=self.device)
        mask_table = torch.tensor(self.pos_role_mask_np, dtype=torch.bool, device=self.device)

        self.model_ = _MultiTaskRoleArchitecture(
            n_num=X_num.shape[1],
            n_classes=len(self.class_names),
            n_pos=len(self.pos_vocab),
            hidden_dim=self.hidden_dim,
            embed_dim=self.embed_dim,
            n_blocks=self.n_blocks,
            dropout=self.dropout,
        ).to(self.device)

        tr_ds = TensorDataset(
            torch.from_numpy(X_num[tr_idx]),
            torch.from_numpy(pos_ids[tr_idx]),
            torch.from_numpy(y_primary[tr_idx]),
            torch.from_numpy(y_sec[tr_idx]),
        )
        tr_loader = DataLoader(tr_ds, batch_size=self.batch_size, shuffle=True)

        X_val_t = torch.from_numpy(X_num[val_idx]).to(self.device)
        p_val_t = torch.from_numpy(pos_ids[val_idx]).to(self.device)
        y1_val_t = torch.from_numpy(y_primary[val_idx]).to(self.device)
        y2_val_t = torch.from_numpy(y_sec[val_idx]).to(self.device)

        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs, eta_min=1e-5)

        best_val_loss = float("inf")
        best_state = copy.deepcopy(self.model_.state_dict())
        bad_epochs = 0
        self.history_ = {"train_loss": [], "val_loss": []}

        for _ in range(self.epochs):
            self.model_.train()
            tr_losses = []
            for bx, bp, by1, by2 in tr_loader:
                bx, bp, by1, by2 = bx.to(self.device), bp.to(self.device), by1.to(self.device), by2.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                l1, l2, _ = self.model_(bx, bp)

                valid_mask = mask_table[bp]
                l1_masked = l1.masked_fill(~valid_mask, -1e9)
                loss_primary = F.cross_entropy(l1_masked, by1, weight=weights_t, label_smoothing=self.label_smoothing)

                loss = loss_primary
                if has_sec:
                    # Mask invalid positions AND the true primary role so the secondary head learns pure #2 ranking
                    sec_mask = valid_mask.clone()
                    sec_mask[torch.arange(len(by1), device=self.device), by1] = False
                    l2_masked = l2.masked_fill(~sec_mask, -1e9)
                    loss_sec = F.cross_entropy(l2_masked, by2, label_smoothing=self.label_smoothing)
                    loss = loss_primary + self.secondary_loss_weight * loss_sec

                if torch.isnan(loss) or torch.isinf(loss):
                    raise RuntimeError("NaN/Inf loss encountered during PLRMultiTaskRoleNet training.")

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 2.0)
                optimizer.step()
                tr_losses.append(float(loss.item()))

            scheduler.step()

            # Validation monitoring on un-smoothed log-loss
            self.model_.eval()
            with torch.no_grad():
                vl1, vl2, _ = self.model_(X_val_t, p_val_t)
                vmask = mask_table[p_val_t]
                vloss = float(F.cross_entropy(vl1.masked_fill(~vmask, -1e9), y1_val_t).item())
                if has_sec:
                    vsec_mask = vmask.clone()
                    vsec_mask[torch.arange(len(y1_val_t), device=self.device), y1_val_t] = False
                    vloss += 0.35 * float(F.cross_entropy(vl2.masked_fill(~vsec_mask, -1e9), y2_val_t).item())

            self.history_["train_loss"].append(float(np.mean(tr_losses)))
            self.history_["val_loss"].append(vloss)

            if vloss < best_val_loss - 1e-4:
                best_val_loss = vloss
                best_state = copy.deepcopy(self.model_.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def predict_all(self, X_num: np.ndarray, pos_groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (primary_proba, secondary_proba, 64D_embeddings)."""
        assert self.model_ is not None
        self.model_.eval()
        X_t = torch.from_numpy(np.asarray(X_num, dtype=np.float32)).to(self.device)
        p_t = torch.from_numpy(self._encode_pos(pos_groups)).to(self.device)
        mask_table = torch.tensor(self.pos_role_mask_np, dtype=torch.bool, device=self.device)

        with torch.no_grad():
            l1, l2, emb = self.model_(X_t, p_t)
            vmask = mask_table[p_t]
            p1 = F.softmax(l1.masked_fill(~vmask, -1e9), dim=-1)
            # Exclude predicted #1 role when ranking secondary probabilities
            top1 = torch.argmax(p1, dim=-1)
            sec_mask = vmask.clone()
            sec_mask[torch.arange(len(top1), device=self.device), top1] = False
            p2 = F.softmax(l2.masked_fill(~sec_mask, -1e9), dim=-1)

        return p1.cpu().numpy(), p2.cpu().numpy(), emb.cpu().numpy()

    def predict_proba(self, X_num: np.ndarray, pos_groups: np.ndarray) -> np.ndarray:
        p1, _, _ = self.predict_all(X_num, pos_groups)
        return p1


class _MetricAutoencoderArch(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 192, embed_dim: int = 32, dropout: float = 0.15):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, embed_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, in_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return F.normalize(z, p=2, dim=-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_raw = self.encoder(x)
        z_norm = F.normalize(z_raw, p=2, dim=-1)
        recon = self.decoder(z_norm)
        return z_norm, recon


def _supcon_loss(z: torch.Tensor, labels: torch.Tensor, temperature: float = 0.15) -> torch.Tensor:
    """Supervised contrastive loss on L2-normalized embeddings."""
    sim = torch.matmul(z, z.T) / temperature
    n = z.shape[0]
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, -1e9)

    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~self_mask)
    has_pos = pos_mask.any(dim=1)
    if not has_pos.any():
        return torch.tensor(0.0, device=z.device)

    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1) / pos_mask.float().sum(dim=1).clamp(min=1.0)
    return -mean_log_pos[has_pos].mean()


def _covariance_decorrelation_loss(z: torch.Tensor) -> torch.Tensor:
    """Penalize off-diagonal covariance across embedding dimensions (Barlow-Twins style)."""
    z_centered = z - z.mean(dim=0, keepdim=True)
    cov = (z_centered.T @ z_centered) / max(1, z.shape[0] - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return (off_diag ** 2).mean()


class TacticalMetricAutoencoder:
    """Deep Metric Learning + Denoising Autoencoder for Football Playing-Style Similarity.

    Balances three objectives:
    1. Denoising reconstruction (preserves true numerical stats so twins match statistically).
    2. Off-diagonal covariance decorrelation (fixes collinearity double-counting in Cosine Sim).
    3. Optional Supervised Contrastive loss on training tactical roles (structures the manifold).
    """

    def __init__(
        self,
        embed_dim: int = 32,
        hidden_dim: int = 192,
        mask_prob: float = 0.15,
        supcon_weight: float = 0.20,
        decorr_weight: float = 1.5,
        lr: float = 2e-3,
        batch_size: int = 192,
        epochs: int = 90,
        seed: int = 42,
        prefer_gpu: bool = True,
    ):
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.mask_prob = mask_prob
        self.supcon_weight = supcon_weight
        self.decorr_weight = decorr_weight
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.seed = seed
        self.device = get_device(prefer_gpu)
        self.model_: _MetricAutoencoderArch | None = None
        self.history_: dict[str, list[float]] = {}

    def fit(self, X: np.ndarray, role_labels: np.ndarray | None = None) -> "TacticalMetricAutoencoder":
        seed_everything(self.seed)
        X = np.asarray(X, dtype=np.float32)
        has_labels = role_labels is not None and self.supcon_weight > 0.0
        y = np.asarray(role_labels, dtype=np.int64) if has_labels else np.zeros(len(X), dtype=np.int64)

        self.model_ = _MetricAutoencoderArch(
            in_dim=X.shape[1],
            hidden_dim=self.hidden_dim,
            embed_dim=self.embed_dim,
        ).to(self.device)

        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, drop_last=False)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=1e-5)

        self.history_ = {"total": [], "recon": [], "supcon": []}
        self.model_.train()
        for _ in range(self.epochs):
            tot_l, rec_l, sup_l = [], [], []
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                # Denoising corruption: randomly zero out a fraction of features
                if self.mask_prob > 0:
                    keep = (torch.rand_like(bx) > self.mask_prob).float()
                    bx_noisy = bx * keep
                else:
                    bx_noisy = bx

                opt.zero_grad(set_to_none=True)
                z, recon = self.model_(bx_noisy)
                loss_recon = F.mse_loss(recon, bx)
                loss_decorr = _covariance_decorrelation_loss(z)
                loss_sup = _supcon_loss(z, by) if has_labels and len(by) > 4 else torch.tensor(0.0, device=self.device)
                loss = loss_recon + self.decorr_weight * loss_decorr + self.supcon_weight * loss_sup
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 2.0)
                opt.step()

                tot_l.append(float(loss.item()))
                rec_l.append(float(loss_recon.item()))
                sup_l.append(float(loss_sup.item()))
            sched.step()
            self.history_["total"].append(float(np.mean(tot_l)))
            self.history_["recon"].append(float(np.mean(rec_l)))
            self.history_["supcon"].append(float(np.mean(sup_l)))

        self.model_.eval()
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        self.model_.eval()
        X_t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(self.device)
        with torch.no_grad():
            z = self.model_.encode(X_t)
        return z.cpu().numpy()


class _BreakoutMultiTaskArch(nn.Module):
    def __init__(self, n_num: int, n_pos: int = 3, hidden_dim: int = 192, n_blocks: int = 3, dropout: float = 0.25):
        super().__init__()
        self.plr = PeriodicEmbeddings(n_num, n_frequencies=10, d_out=6, sigma=0.4)
        self.pos_emb = nn.Embedding(n_pos, 12)
        in_dim = n_num * 6 + n_num + 12

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.cls_head = nn.Linear(hidden_dim, 1)
        self.reg_head = nn.Linear(hidden_dim, 1)

    def forward(self, x_num: torch.Tensor, pos_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.cat([self.plr(x_num), x_num, self.pos_emb(pos_idx)], dim=-1)
        h = self.in_proj(h)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        return self.cls_head(h).squeeze(-1), self.reg_head(h).squeeze(-1)


class PLRBreakoutMultiTaskNet:
    """Multi-Task Deep Tabular Network predicting BOTH Elite Probability AND Expected Rating (xRating).

    Joint regression on continuous `games_rating` acts as an informative regularizer so borderline
    players near the 80th-percentile cutoff aren't forced into brittle binary boundaries.
    """

    def __init__(
        self,
        hidden_dim: int = 192,
        n_blocks: int = 3,
        dropout: float = 0.25,
        lr: float = 1.2e-3,
        weight_decay: float = 3e-4,
        batch_size: int = 128,
        epochs: int = 75,
        patience: int = 12,
        reg_loss_weight: float = 1.2,
        seed: int = 42,
        prefer_gpu: bool = True,
    ):
        self.pos_vocab = ["DEF", "MID", "FWD"]
        self.pos_to_id = {p: i for i, p in enumerate(self.pos_vocab)}
        self.hidden_dim = hidden_dim
        self.n_blocks = n_blocks
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.reg_loss_weight = reg_loss_weight
        self.seed = seed
        self.device = get_device(prefer_gpu)
        self.model_: _BreakoutMultiTaskArch | None = None
        self.y_reg_mean_: float = 6.85
        self.y_reg_std_: float = 0.25
        self.history_: dict[str, list[float]] = {}

    def _encode_pos(self, pos_groups: np.ndarray) -> np.ndarray:
        return np.array([self.pos_to_id[str(p)] for p in pos_groups], dtype=np.int64)

    def fit(
        self,
        X_num: np.ndarray,
        y_bin: np.ndarray,
        y_rating: np.ndarray,
        pos_groups: np.ndarray,
        val_fraction: float = 0.12,
    ) -> "PLRBreakoutMultiTaskNet":
        seed_everything(self.seed)
        X_num = np.asarray(X_num, dtype=np.float32)
        y_bin = np.asarray(y_bin, dtype=np.float32)
        y_rating = np.asarray(y_rating, dtype=np.float32)
        pos_ids = self._encode_pos(pos_groups)

        # Stratified internal validation split for early stopping
        rng = np.random.default_rng(self.seed)
        tr_idx_list, val_idx_list = [], []
        for cls in [0, 1]:
            c_idx = np.where(y_bin == cls)[0]
            rng.shuffle(c_idx)
            nv = max(1, int(round(len(c_idx) * val_fraction)))
            val_idx_list.append(c_idx[:nv])
            tr_idx_list.append(c_idx[nv:])
        tr_idx = np.concatenate(tr_idx_list)
        val_idx = np.concatenate(val_idx_list)

        self.y_reg_mean_ = float(y_rating[tr_idx].mean())
        self.y_reg_std_ = float(max(y_rating[tr_idx].std(), 1e-4))
        y_reg_norm = (y_rating - self.y_reg_mean_) / self.y_reg_std_

        self.model_ = _BreakoutMultiTaskArch(
            n_num=X_num.shape[1],
            n_pos=len(self.pos_vocab),
            hidden_dim=self.hidden_dim,
            n_blocks=self.n_blocks,
            dropout=self.dropout,
        ).to(self.device)

        tr_ds = TensorDataset(
            torch.from_numpy(X_num[tr_idx]),
            torch.from_numpy(pos_ids[tr_idx]),
            torch.from_numpy(y_bin[tr_idx]),
            torch.from_numpy(y_reg_norm[tr_idx]),
        )
        tr_loader = DataLoader(tr_ds, batch_size=self.batch_size, shuffle=True)

        Xv = torch.from_numpy(X_num[val_idx]).to(self.device)
        pv = torch.from_numpy(pos_ids[val_idx]).to(self.device)
        y1v = torch.from_numpy(y_bin[val_idx]).to(self.device)
        y2v = torch.from_numpy(y_reg_norm[val_idx]).to(self.device)

        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=1e-5)

        best_val = float("inf")
        best_state = copy.deepcopy(self.model_.state_dict())
        bad = 0
        self.history_ = {"train_loss": [], "val_loss": []}

        for _ in range(self.epochs):
            self.model_.train()
            losses = []
            for bx, bp, by_b, by_r in tr_loader:
                bx, bp, by_b, by_r = bx.to(self.device), bp.to(self.device), by_b.to(self.device), by_r.to(self.device)
                opt.zero_grad(set_to_none=True)
                logit, r_pred = self.model_(bx, bp)
                loss = F.binary_cross_entropy_with_logits(logit, by_b) + self.reg_loss_weight * F.smooth_l1_loss(r_pred, by_r)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 2.0)
                opt.step()
                losses.append(float(loss.item()))
            sched.step()

            self.model_.eval()
            with torch.no_grad():
                vl, vr = self.model_(Xv, pv)
                vloss = float(
                    F.binary_cross_entropy_with_logits(vl, y1v).item()
                    + self.reg_loss_weight * F.smooth_l1_loss(vr, y2v).item()
                )
            self.history_["train_loss"].append(float(np.mean(losses)))
            self.history_["val_loss"].append(vloss)

            if vloss < best_val - 1e-4:
                best_val = vloss
                best_state = copy.deepcopy(self.model_.state_dict())
                bad = 0
            else:
                bad += 1
                if bad >= self.patience:
                    break

        self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def predict_both(self, X_num: np.ndarray, pos_groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (elite_probabilities, predicted_expected_rating)."""
        assert self.model_ is not None
        self.model_.eval()
        Xt = torch.from_numpy(np.asarray(X_num, dtype=np.float32)).to(self.device)
        pt = torch.from_numpy(self._encode_pos(pos_groups)).to(self.device)
        with torch.no_grad():
            logit, r_norm = self.model_(Xt, pt)
            prob = torch.sigmoid(logit).cpu().numpy()
            xrating = r_norm.cpu().numpy() * self.y_reg_std_ + self.y_reg_mean_
        return prob, xrating


def build_pretrained_tabular_classifier(
    prefer: str = "tabicl",
    n_estimators: int = 8,
    batch_size: int = 4,
    random_state: int = 42,
    prefer_gpu: bool = True,
) -> tuple[str, Any]:
    """Instantiate a pretrained deep-learning Tabular Foundation Model (TabICLv2 or TabPFN).

    Returns `(model_label, estimator)`.
    """
    device_str = "cuda" if (prefer_gpu and torch.cuda.is_available()) else "cpu"

    if prefer == "tabicl":
        from tabicl import TabICLClassifier

        clf = TabICLClassifier(
            n_estimators=n_estimators,
            batch_size=batch_size,
            device=device_str,
            random_state=random_state,
            verbose=False,
        )
        return f"TabICLv2 (Pretrained Transformer, {device_str.upper()})", clf

    if prefer == "tabpfn":
        from tabpfn import TabPFNClassifier

        clf = TabPFNClassifier(
            device=device_str,
            random_state=random_state,
        )
        return f"TabPFN (Pretrained Transformer, {device_str.upper()})", clf

    raise ValueError(f"Unknown pretrained tabular preference: {prefer}")


def build_pretrained_tabular_regressor(
    n_estimators: int = 8,
    batch_size: int = 4,
    random_state: int = 42,
    prefer_gpu: bool = True,
) -> tuple[str, Any]:
    """Instantiate pretrained TabICLv2 Regressor for continuous tabular targets (e.g. xRating)."""
    from tabicl import TabICLRegressor

    device_str = "cuda" if (prefer_gpu and torch.cuda.is_available()) else "cpu"
    reg = TabICLRegressor(
        n_estimators=n_estimators,
        batch_size=batch_size,
        device=device_str,
        random_state=random_state,
        verbose=False,
    )
    return f"TabICLv2 Regressor ({device_str.upper()})", reg
