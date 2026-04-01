import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RES_DIR = Path(__file__).parent

FEATURES = ["T_in", "mdot", "T_amb", "UA_loss", "capacity", "mode", "step"]
TARGETS  = ["T_fluid_out", "T_solid", "SOC", "Q_rate_kW", "efficiency"]

BLUE   = "#2563EB"
ORANGE = "#EA580C"

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "sans-serif",
})


class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim, dim), nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.block(x))


class TESSurrogate(nn.Module):
    def __init__(self, n_in, n_out, hidden=256, n_blocks=4, dropout=0.1):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(n_in, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.trunk = nn.Sequential(*[ResidualBlock(hidden, dropout) for _ in range(n_blocks)])
        self.heads = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(n_out)])

    def forward(self, x):
        h = self.trunk(self.stem(x))
        return torch.cat([head(h) for head in self.heads], dim=1)


def load_model_and_scalers():
    df = pd.read_csv(DATA_DIR / "tes_dataset.csv")
    n_episodes = len(df) // 120
    ep_idx = np.arange(n_episodes)
    tr_ep, _ = train_test_split(ep_idx, test_size=0.30, random_state=42)
    rows = np.concatenate([np.arange(e * 120, (e + 1) * 120) for e in tr_ep])
    tr = df.iloc[rows]

    scaler_X = StandardScaler().fit(tr[FEATURES])
    scaler_y = StandardScaler().fit(tr[TARGETS])

    model = TESSurrogate(len(FEATURES), len(TARGETS))
    model.load_state_dict(torch.load(MODEL_DIR / "tes_surrogate.pt", map_location="cpu"))
    model.eval()

    return model, scaler_X, scaler_y


def gradient_sensitivity(model, scaler_X, scaler_y):
    """
    Compute input gradient sensitivity: how much does each input feature
    affect each output, averaged over a grid of operating points.
    This is the ML analogue of a partial derivative — dOutput/dInput.
    """
    baseline = {
        "T_in": 70.0, "mdot": 1.0, "T_amb": 20.0,
        "UA_loss": 100.0, "capacity": 2.5, "mode": 1.0, "step": 0.5
    }

    rng = np.random.default_rng(0)
    n_samples = 500
    points = []
    for _ in range(n_samples):
        pt = {
            "T_in": rng.uniform(30, 90),
            "mdot": rng.uniform(0.1, 1.8),
            "T_amb": rng.uniform(8, 30),
            "UA_loss": rng.uniform(20, 180),
            "capacity": rng.uniform(0.7, 4.5),
            "mode": float(rng.choice([1, -1])),
            "step": rng.uniform(0.1, 0.9),
        }
        points.append([pt[f] for f in FEATURES])

    X = torch.tensor(scaler_X.transform(np.array(points)), dtype=torch.float32, requires_grad=True)
    y = model(X)

    sensitivities = np.zeros((len(TARGETS), len(FEATURES)))
    for i in range(len(TARGETS)):
        if X.grad is not None:
            X.grad.zero_()
        y[:, i].sum().backward(retain_graph=True)
        grad = X.grad.detach().numpy()
        sensitivities[i] = np.abs(grad).mean(axis=0)

    # normalise per target so heatmap is readable
    sensitivities = sensitivities / (sensitivities.sum(axis=1, keepdims=True) + 1e-8)
    return sensitivities


def one_at_a_time_sweep(model, scaler_X, scaler_y):
    """
    Sweep each input independently while holding others at baseline.
    Shows how each feature drives each output — the 'varying conditions' analysis.
    """
    baseline = np.array([70.0, 1.0, 20.0, 100.0, 2.5, 1.0, 0.5])
    sweep_ranges = {
        "T_in":     np.linspace(25, 92, 60),
        "mdot":     np.linspace(0.05, 1.9, 60),
        "UA_loss":  np.linspace(10, 195, 60),
        "capacity": np.linspace(0.5, 4.9, 60),
    }

    results = {}
    for feat, vals in sweep_ranges.items():
        feat_idx = FEATURES.index(feat)
        X_sweep = np.tile(baseline, (len(vals), 1))
        X_sweep[:, feat_idx] = vals
        X_t = torch.tensor(scaler_X.transform(X_sweep), dtype=torch.float32)
        with torch.no_grad():
            y_s = model(X_t).numpy()
        y_phys = scaler_y.inverse_transform(y_s)
        results[feat] = (vals, y_phys)

    return results


def plot_sensitivity_heatmap(sensitivities):
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(sensitivities, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(FEATURES)))
    ax.set_xticklabels(FEATURES, rotation=30, ha="right")
    ax.set_yticks(range(len(TARGETS)))
    ax.set_yticklabels(TARGETS)
    for i in range(len(TARGETS)):
        for j in range(len(FEATURES)):
            ax.text(j, i, f"{sensitivities[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if sensitivities[i, j] > 0.3 else "black")
    fig.colorbar(im, ax=ax, label="Normalised sensitivity")
    ax.set_title("Input Sensitivity — Gradient-based (averaged over operating space)")
    fig.tight_layout()
    fig.savefig(RES_DIR / "sensitivity_heatmap.png", bbox_inches="tight")
    plt.close(fig)
    print("  sensitivity_heatmap.png")


def plot_oat_sweeps(sweep_results):
    feat_labels = {"T_in": "Inlet Temp (°C)", "mdot": "Mass Flow (kg/s)",
                   "UA_loss": "UA_loss (W/K)", "capacity": "Capacity scale"}
    target_idx = {"T_fluid_out": 0, "SOC": 2, "Q_rate_kW": 3}
    colors = [BLUE, ORANGE, "#16A34A"]

    fig, axes = plt.subplots(len(sweep_results), len(target_idx), figsize=(14, 10))

    for row, (feat, (vals, preds)) in enumerate(sweep_results.items()):
        for col, (tgt, tidx) in enumerate(target_idx.items()):
            ax = axes[row][col]
            ax.plot(vals, preds[:, tidx], color=colors[col], lw=2)
            ax.set_xlabel(feat_labels[feat], fontsize=9)
            ax.set_ylabel(tgt, fontsize=9)
            if row == 0:
                ax.set_title(tgt, fontsize=10, fontweight="bold")

    fig.suptitle("One-at-a-Time Sensitivity — Surrogate Predictions Across Operating Conditions",
                 fontsize=11, y=1.01)
    fig.tight_layout()
    fig.savefig(RES_DIR / "sensitivity_sweeps.png", bbox_inches="tight")
    plt.close(fig)
    print("  sensitivity_sweeps.png")


def plot_generalization(model, scaler_X, scaler_y):
    """
    Test surrogate on operating conditions outside training distribution.
    Demonstrates generalization across 'varying scales and conditions'.
    """
    df = pd.read_csv(DATA_DIR / "tes_dataset.csv")
    n_episodes = len(df) // 120
    tr_ep, tmp = train_test_split(np.arange(n_episodes), test_size=0.30, random_state=42)
    _, te_ep = train_test_split(tmp, test_size=0.50, random_state=42)
    rows = np.concatenate([np.arange(e * 120, (e + 1) * 120) for e in te_ep])
    te = df.iloc[rows]

    # define OOD as extreme capacity (small tanks + large tanks)
    in_dist  = te[(te["capacity"] >= 1.0) & (te["capacity"] <= 4.0)]
    ood_low  = te[te["capacity"] < 1.0]
    ood_high = te[te["capacity"] > 4.0]

    from sklearn.metrics import r2_score
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    splits = [("In-distribution\n(capacity 1–4)", in_dist),
              ("OOD: small tank\n(capacity < 1)", ood_low),
              ("OOD: large tank\n(capacity > 4)", ood_high)]

    SOC_IDX = TARGETS.index("SOC")
    for ax, (label, split) in zip(axes, splits):
        if len(split) == 0:
            ax.set_title(f"{label}\n(no samples)")
            continue
        X = torch.tensor(scaler_X.transform(split[FEATURES]), dtype=torch.float32)
        with torch.no_grad():
            y_pred = scaler_y.inverse_transform(model(X).numpy())
        y_true = split[TARGETS].values
        r2 = r2_score(y_true[:, SOC_IDX], y_pred[:, SOC_IDX])
        ax.scatter(y_true[:, SOC_IDX], y_pred[:, SOC_IDX], s=5, alpha=0.3, color=BLUE)
        lim = [0, 1]
        ax.plot(lim, lim, color="gray", ls="--", lw=1.2)
        ax.set_title(f"{label}\nSOC  R²={r2:.3f}")
        ax.set_xlabel("True SOC")
        ax.set_ylabel("Predicted SOC")

    fig.suptitle("Generalization to Unseen Tank Scales", fontsize=11)
    fig.tight_layout()
    fig.savefig(RES_DIR / "generalization.png", bbox_inches="tight")
    plt.close(fig)
    print("  generalization.png")


if __name__ == "__main__":
    print("Loading model...")
    model, scaler_X, scaler_y = load_model_and_scalers()

    print("Running sensitivity analysis...")
    sensitivities = gradient_sensitivity(model, scaler_X, scaler_y)
    sweep_results = one_at_a_time_sweep(model, scaler_X, scaler_y)

    print("Generating figures...")
    plot_sensitivity_heatmap(sensitivities)
    plot_oat_sweeps(sweep_results)
    plot_generalization(model, scaler_X, scaler_y)

    print("Done.")