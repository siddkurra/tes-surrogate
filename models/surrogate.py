"""
TES Surrogate Model
-------------------
A multi-output feed-forward neural network that maps TES operating
conditions → thermal performance targets.

Architecture choices
  • Residual blocks  — helps gradients flow in deeper nets
  • LayerNorm        — more stable than BatchNorm for regression
  • Multi-task head  — one shared trunk, separate output heads per target
    (T_fluid_out, T_solid, SOC, Q_rate_kW, efficiency)

Validation strategy
  • 70 / 15 / 15  train / val / test split (episode-level, not row-level,
    to prevent data leakage)
  • R², MAE, and RMSE reported per target
  • Physics-based baseline (linear interpolation) included for comparison
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ── config ────────────────────────────────────────────────────────────────────
FEATURES = ["T_in", "mdot", "T_amb", "UA_loss", "capacity", "mode", "step"]
TARGETS  = ["T_fluid_out", "T_solid", "SOC", "Q_rate_kW", "efficiency"]

HIDDEN   = 256
N_BLOCKS = 4
DROPOUT  = 0.10
LR       = 3e-4
EPOCHS   = 150
BATCH    = 512
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"

ROOT      = Path(__file__).parent.parent
DATA_DIR  = ROOT / "data"
MODEL_DIR = ROOT / "models"
RES_DIR   = ROOT / "results"
for d in (MODEL_DIR, RES_DIR):
    d.mkdir(exist_ok=True)


# ── model definition ──────────────────────────────────────────────────────────
class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.block(x))


class TESSurrogate(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden: int, n_blocks: int, dropout: float):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.trunk = nn.Sequential(
            *[ResidualBlock(hidden, dropout) for _ in range(n_blocks)]
        )
        # separate head per target for better multi-task learning
        self.heads = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(n_out)])

    def forward(self, x):
        h = self.trunk(self.stem(x))
        return torch.cat([head(h) for head in self.heads], dim=1)


# ── data loading ──────────────────────────────────────────────────────────────
def load_data():
    df = pd.read_csv(DATA_DIR / "tes_dataset.csv")

    # episode-level split to prevent leakage (120 rows per episode)
    n_episodes = len(df) // 120
    ep_idx     = np.arange(n_episodes)
    tr_ep, tmp = train_test_split(ep_idx, test_size=0.30, random_state=42)
    va_ep, te_ep = train_test_split(tmp,  test_size=0.50, random_state=42)

    def ep_mask(eps):
        rows = np.concatenate([np.arange(e*120, (e+1)*120) for e in eps])
        return df.iloc[rows]

    tr, va, te = ep_mask(tr_ep), ep_mask(va_ep), ep_mask(te_ep)

    scaler_X = StandardScaler().fit(tr[FEATURES])
    scaler_y = StandardScaler().fit(tr[TARGETS])

    def to_tensors(split):
        X = torch.tensor(scaler_X.transform(split[FEATURES]), dtype=torch.float32)
        y = torch.tensor(scaler_y.transform(split[TARGETS]),  dtype=torch.float32)
        return X, y

    return (*to_tensors(tr), *to_tensors(va), *to_tensors(te),
            scaler_X, scaler_y, te)


# ── physics baseline ──────────────────────────────────────────────────────────
def physics_baseline(df: pd.DataFrame) -> np.ndarray:
    """
    Naïve effectiveness model: assumes fixed ε = 0.6, no dynamics.
    Used to quantify how much the surrogate adds over simple physics.
    """
    eps    = 0.6
    C_f    = df["mdot"] * 4186.0
    T_s_approx = df["T_amb"] + 0.5 * (df["T_in"] - df["T_amb"])

    T_out  = df["T_in"] + df["mode"] * eps * (T_s_approx - df["T_in"])
    Q_kw   = C_f * np.abs(df["T_in"] - T_out) / 1000.0
    SOC    = np.clip(0.5 + df["mode"] * df["step"] * 0.4, 0, 1)
    eff    = np.clip(Q_kw / (C_f * np.abs(df["T_in"] - df["T_amb"]) / 1000 + 1e-6), 0, 1)

    return np.stack([T_out, T_s_approx, SOC, Q_kw, eff], axis=1)


# ── training loop ─────────────────────────────────────────────────────────────
def train():
    print(f"Device: {DEVICE}")
    (X_tr, y_tr, X_va, y_va, X_te, y_te,
     scaler_X, scaler_y, te_df) = load_data()

    loader_tr = DataLoader(TensorDataset(X_tr, y_tr), batch_size=BATCH, shuffle=True)
    loader_va = DataLoader(TensorDataset(X_va, y_va), batch_size=2048)

    model = TESSurrogate(len(FEATURES), len(TARGETS), HIDDEN, N_BLOCKS, DROPOUT).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.HuberLoss()

    history = {"train_loss": [], "val_loss": []}
    best_val, best_state = float("inf"), None
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in loader_tr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item() * len(xb)
        tr_loss /= len(X_tr)

        model.eval()
        with torch.no_grad():
            va_loss = loss_fn(
                model(X_va.to(DEVICE)), y_va.to(DEVICE)
            ).item()

        sched.step()
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)

        if va_loss < best_val:
            best_val   = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - t0
            print(f"  Epoch {epoch:3d}/{EPOCHS}  "
                  f"train={tr_loss:.4f}  val={va_loss:.4f}  "
                  f"lr={sched.get_last_lr()[0]:.2e}  "
                  f"time={elapsed:.1f}s")

    # ── evaluation ────────────────────────────────────────────────────────────
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        y_pred_s = model(X_te.to(DEVICE)).cpu().numpy()

    y_pred = scaler_y.inverse_transform(y_pred_s)
    y_true = scaler_y.inverse_transform(y_te.numpy())

    print("\n── Surrogate model performance on test set ──────────────────")
    metrics = {}
    for i, tgt in enumerate(TARGETS):
        r2   = r2_score(y_true[:, i], y_pred[:, i])
        mae  = mean_absolute_error(y_true[:, i], y_pred[:, i])
        rmse = mean_squared_error(y_true[:, i], y_pred[:, i]) ** 0.5
        metrics[tgt] = {"R2": r2, "MAE": mae, "RMSE": rmse}
        print(f"  {tgt:15s}  R²={r2:.4f}  MAE={mae:.4f}  RMSE={rmse:.4f}")

    # physics baseline comparison
    base_pred = physics_baseline(te_df)
    print("\n── Physics baseline performance ─────────────────────────────")
    base_metrics = {}
    for i, tgt in enumerate(TARGETS):
        r2   = r2_score(y_true[:, i], base_pred[:, i])
        mae  = mean_absolute_error(y_true[:, i], base_pred[:, i])
        rmse = mean_squared_error(y_true[:, i], base_pred[:, i]) ** 0.5
        base_metrics[tgt] = {"R2": r2, "MAE": mae, "RMSE": rmse}
        print(f"  {tgt:15s}  R²={r2:.4f}  MAE={mae:.4f}  RMSE={rmse:.4f}")

    # ── save artefacts ────────────────────────────────────────────────────────
    torch.save(best_state, MODEL_DIR / "tes_surrogate.pt")
    np.save(RES_DIR / "y_true.npy",  y_true)
    np.save(RES_DIR / "y_pred.npy",  y_pred)
    np.save(RES_DIR / "y_base.npy",  base_pred)
    with open(RES_DIR / "metrics.json", "w") as f:
        json.dump({"surrogate": metrics, "baseline": base_metrics}, f, indent=2)
    pd.DataFrame(history).to_csv(RES_DIR / "training_history.csv", index=False)
    print(f"\nSaved model → {MODEL_DIR / 'tes_surrogate.pt'}")
    print(f"Saved results → {RES_DIR}")


if __name__ == "__main__":
    train()
