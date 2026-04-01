"""
Results Visualisation
---------------------
Generates publication-quality figures from the saved evaluation arrays.

Figures produced
  1. training_curve.png      — train vs val loss over epochs
  2. parity_plots.png        — predicted vs true for all 5 targets
  3. error_distribution.png  — residual histograms per target
  4. baseline_comparison.png — R² bar chart: surrogate vs physics baseline
  5. soc_trajectory.png      — example SOC prediction over a 2-h episode
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

RES_DIR = Path(__file__).parent
TARGETS = ["T_fluid_out", "T_solid", "SOC", "Q_rate_kW", "efficiency"]
LABELS  = ["T_fluid_out (°C)", "T_solid (°C)", "SOC (–)", "Q_rate (kW)", "Efficiency (–)"]

STYLE = {
    "figure.dpi"      : 150,
    "axes.spines.top" : False,
    "axes.spines.right": False,
    "font.family"     : "sans-serif",
    "axes.titlesize"  : 11,
    "axes.labelsize"  : 10,
    "xtick.labelsize" : 9,
    "ytick.labelsize" : 9,
}
plt.rcParams.update(STYLE)

BLUE   = "#2563EB"
ORANGE = "#EA580C"
GREEN  = "#16A34A"
GRAY   = "#6B7280"


def fig1_training_curve():
    hist = pd.read_csv(RES_DIR / "training_history.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hist["train_loss"], color=BLUE,   label="Train loss",      lw=1.8)
    ax.plot(hist["val_loss"],   color=ORANGE, label="Validation loss", lw=1.8, ls="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Huber loss (normalised)")
    ax.set_title("Training Convergence")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RES_DIR / "training_curve.png")
    plt.close(fig)
    print("  ✓ training_curve.png")


def fig2_parity_plots():
    y_true = np.load(RES_DIR / "y_true.npy")
    y_pred = np.load(RES_DIR / "y_pred.npy")

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    for i, (ax, lbl) in enumerate(zip(axes, LABELS)):
        yt, yp = y_true[:, i], y_pred[:, i]
        lim = [min(yt.min(), yp.min()), max(yt.max(), yp.max())]
        ax.scatter(yt, yp, s=4, alpha=0.25, color=BLUE, rasterized=True)
        ax.plot(lim, lim, color=GRAY, lw=1.2, ls="--")
        r2 = 1 - np.var(yt - yp) / np.var(yt)
        ax.set_title(f"{lbl}\nR² = {r2:.4f}")
        ax.set_xlabel("True")
        ax.set_ylabel("Predicted")
    fig.suptitle("Surrogate Model — Parity Plots (test set)", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(RES_DIR / "parity_plots.png", bbox_inches="tight")
    plt.close(fig)
    print("  ✓ parity_plots.png")


def fig3_error_distribution():
    y_true = np.load(RES_DIR / "y_true.npy")
    y_pred = np.load(RES_DIR / "y_pred.npy")
    residuals = y_pred - y_true

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    for i, (ax, lbl) in enumerate(zip(axes, LABELS)):
        ax.hist(residuals[:, i], bins=60, color=BLUE, alpha=0.75, edgecolor="none")
        ax.axvline(0, color=ORANGE, lw=1.5, ls="--")
        ax.set_title(lbl)
        ax.set_xlabel("Residual (pred − true)")
        ax.set_ylabel("Count")
    fig.suptitle("Residual Distributions — Surrogate Model", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(RES_DIR / "error_distribution.png", bbox_inches="tight")
    plt.close(fig)
    print("  ✓ error_distribution.png")


def fig4_baseline_comparison():
    with open(RES_DIR / "metrics.json") as f:
        m = json.load(f)

    tgts     = TARGETS
    r2_surr  = [m["surrogate"][t]["R2"]  for t in tgts]
    r2_base  = [m["baseline"][t]["R2"]   for t in tgts]

    x   = np.arange(len(tgts))
    w   = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w/2, r2_surr, w, color=BLUE,   label="Neural surrogate", zorder=3)
    ax.bar(x + w/2, r2_base, w, color=ORANGE, label="Physics baseline", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, rotation=15, ha="right")
    ax.set_ylabel("R²  (higher is better)")
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, color=GRAY, ls=":", lw=1)
    ax.set_title("Surrogate vs Physics Baseline — R² Comparison")
    ax.legend()
    ax.yaxis.grid(True, alpha=0.4, zorder=0)
    fig.tight_layout()
    fig.savefig(RES_DIR / "baseline_comparison.png")
    plt.close(fig)
    print("  ✓ baseline_comparison.png")


def fig5_soc_trajectory():
    """Plot predicted vs true SOC for a handful of test episodes."""
    y_true = np.load(RES_DIR / "y_true.npy")
    y_pred = np.load(RES_DIR / "y_pred.npy")
    SOC_IDX = TARGETS.index("SOC")

    n_episodes = len(y_true) // 120
    rng = np.random.default_rng(7)
    chosen = rng.choice(n_episodes, size=5, replace=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    t = np.arange(120) * 1          # minutes

    for k, ep in enumerate(chosen):
        sl = slice(ep * 120, (ep + 1) * 120)
        color = plt.cm.tab10(k)
        ax.plot(t, y_true[sl, SOC_IDX], color=color, lw=1.8,
                label=f"True ep {ep}" if k == 0 else "_nolegend_")
        ax.plot(t, y_pred[sl, SOC_IDX], color=color, lw=1.2, ls="--",
                label=f"Pred ep {ep}" if k == 0 else "_nolegend_")

    # custom legend
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color="black", lw=1.8, label="True SOC"),
        Line2D([0], [0], color="black", lw=1.2, ls="--", label="Predicted SOC"),
    ]
    ax.legend(handles=handles)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("State of Charge  (–)")
    ax.set_title("SOC Trajectory — Surrogate Predictions vs Ground Truth (5 episodes)")
    fig.tight_layout()
    fig.savefig(RES_DIR / "soc_trajectory.png")
    plt.close(fig)
    print("  ✓ soc_trajectory.png")


if __name__ == "__main__":
    print("Generating figures …")
    fig1_training_curve()
    fig2_parity_plots()
    fig3_error_distribution()
    fig4_baseline_comparison()
    fig5_soc_trajectory()
    print("Done — all figures saved to", RES_DIR)