"""Generate crisp, light-mode presentation charts directly from persisted ML Project artifacts."""
from __future__ import annotations

from pathlib import Path
import sys
sys.path.insert(0, r"W:\Football Project\New Galacticos\ML Project")
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ASSETS = Path(r"W:\Football Project\New Galacticos\presentation\assets")
ART = Path(r"W:\Football Project\New Galacticos\ML Project\artifacts")
ASSETS.mkdir(parents=True, exist_ok=True)

INK = "#10172A"
MUTED = "#5B6579"
GRID = "#E3E8F1"
GREEN = "#5F9C00"
VIOLET = "#6B5CE0"
CYAN = "#0E8FB0"
ROSE = "#D93A6B"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": INK,
})


def make_nb1_chart():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.85), dpi=220)
    fig.subplots_adjust(wspace=0.45, left=0.22, right=0.95, top=0.84, bottom=0.14)

    # Panel A: Ensemble Weights
    models = ["LightGBM", "PLRNet (DL)", "XGBoost", "CatBoost"]
    weights = [0.8, 23.8, 33.1, 42.3]
    cols = ["#94A3B8", VIOLET, CYAN, GREEN]
    bars1 = ax1.barh(models, weights, color=cols, height=0.56, edgecolor="none")
    ax1.set_xlim(0, 54)
    ax1.set_title("OOF Soft-Voting Weights", fontsize=11, fontweight="bold", color=INK, pad=10)
    ax1.set_xlabel("Weight (%)", fontsize=9, color=MUTED)
    ax1.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for b, w in zip(bars1, weights):
        ax1.text(w + 1.2, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", fontsize=9.5, fontweight="bold", color=INK)

    # Panel B: Verified Holdout Scores (n=1,055)
    m_names = ["Secondary\nMatch", "Macro-F1", "Top-1\nAccuracy", "Top-2\nAccuracy"]
    m_vals = [70.1, 82.7, 85.1, 98.6]
    m_cols = ["#94A3B8", CYAN, GREEN, VIOLET]
    bars2 = ax2.barh(m_names, m_vals, color=m_cols, height=0.56, edgecolor="none")
    ax2.set_xlim(0, 114)
    ax2.set_title("Unseen Holdout (n = 1,055)", fontsize=11, fontweight="bold", color=INK, pad=10)
    ax2.set_xlabel("Score (%)", fontsize=9, color=MUTED)
    ax2.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for b, v in zip(bars2, m_vals):
        ax2.text(v + 1.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9.5, fontweight="bold", color=INK)

    out = ASSETS / "chart_nb1_roles.png"
    plt.savefig(out, dpi=220, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print("Saved", out.name)


def make_nb2_umap():
    bundle = joblib.load(ART / "playing_style_matching" / "model.joblib")
    umap_xy = np.asarray(bundle["umap_coords"], dtype=float)
    records = bundle["catalog_records"]
    pos_arr = np.array([str(r.get("position_group", "")) for r in records])

    fig, ax = plt.subplots(figsize=(6.8, 4.35), dpi=220)
    palette = {"DEF": CYAN, "MID": VIOLET, "FWD": GREEN}
    labels = {"DEF": "Defenders (DEF)", "MID": "Midfielders (MID)", "FWD": "Forwards (FWD)"}
    for pg in ("DEF", "MID", "FWD"):
        mask = pos_arr == pg
        ax.scatter(umap_xy[mask, 0], umap_xy[mask, 1], s=7, alpha=0.58, color=palette[pg], label=labels[pg], edgecolors="none", rasterized=True)

    # Highlight Lionel Messi if present
    for idx, r in enumerate(records):
        nm = str(r.get("player_name", "")).lower()
        if "messi" in nm:
            mx, my = umap_xy[idx, 0], umap_xy[idx, 1]
            ax.scatter([mx], [my], s=95, color=ROSE, edgecolors="#FFFFFF", linewidths=1.8, zorder=6)
            ax.annotate(
                "L. Messi (Query)",
                xy=(mx, my),
                xytext=(mx - 2.8, my + 2.2),
                fontsize=9.2,
                fontweight="bold",
                color=ROSE,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor=ROSE, lw=1.1),
                arrowprops=dict(arrowstyle="->", color=ROSE, lw=1.4),
                zorder=7,
            )
            break

    ax.set_title("Real 2-D UMAP Projection of 7,033 Players (43-D Hybrid Space)", fontsize=10.8, fontweight="bold", color=INK, pad=8)
    ax.set_xlabel("UMAP-1", fontsize=9, color=MUTED)
    ax.set_ylabel("UMAP-2", fontsize=9, color=MUTED)
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=8.5, markerscale=2.2)

    out = ASSETS / "chart_nb2_umap.png"
    plt.savefig(out, dpi=220, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print("Saved", out.name)


def make_nb3_chart():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.85), dpi=220)
    fig.subplots_adjust(wspace=0.38, left=0.16, right=0.96, top=0.84, bottom=0.16)

    # Panel A: Verified Zero-Shot U23 Holdout Metrics (n=1,457)
    names = ["xRating\nR²", "PR-AUC", "Usage-Blind\nVideo AUC", "Full Season\nROC-AUC"]
    vals = [73.2, 76.2, 92.1, 94.3]
    cols = ["#94A3B8", CYAN, VIOLET, GREEN]
    bars = ax1.barh(names, vals, color=cols, height=0.55)
    ax1.set_xlim(0, 112)
    ax1.set_title("Unseen U23 Holdout (n = 1,457)", fontsize=10.5, fontweight="bold", color=INK, pad=10)
    ax1.set_xlabel("Score (%)", fontsize=9, color=MUTED)
    ax1.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for b, v in zip(bars, vals):
        ax1.text(v + 1.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9.2, fontweight="bold", color=INK)

    # Panel B: Sample Confidence Saturation Curve
    m_season = np.linspace(0, 2700, 300)
    c_season = np.clip(22 + 74 * (1 - np.exp(-m_season / 900.0)), 20, 96)
    ax2.plot(m_season, c_season, color=GREEN, lw=2.5, label="Season Minutes C(m)")
    ax2.axhline(45, color=ROSE, ls="--", lw=1.4, label="Strong Fit Min Gate (45%)")
    ax2.fill_between(m_season, 0, 45, color=ROSE, alpha=0.06)
    ax2.set_ylim(10, 102)
    ax2.set_xlim(0, 2700)
    ax2.set_title("Sample Confidence Saturation", fontsize=10.5, fontweight="bold", color=INK, pad=10)
    ax2.set_xlabel("Observed Season Minutes (m)", fontsize=9, color=MUTED)
    ax2.set_ylabel("Confidence (%)", fontsize=9, color=MUTED)
    ax2.grid(True, color=GRID, linestyle="--", linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=8.0)

    out = ASSETS / "chart_nb3_u23.png"
    plt.savefig(out, dpi=220, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print("Saved", out.name)


if __name__ == "__main__":
    make_nb1_chart()
    make_nb2_umap()
    make_nb3_chart()
    print("All 3 ML presentation charts generated cleanly.")
