# TES Surrogate Model

A neural network surrogate for predicting the thermal performance of a **Thermal Energy Storage (TES)** system across varying operating conditions and scales.

---

## Motivation

High-fidelity CFD and transient thermal simulations are accurate but computationally expensive. A surrogate model replaces repeated simulation calls with fast neural-network inference while retaining accuracy — enabling real-time control, optimization, and uncertainty quantification of TES systems.

---

## Project Structure

```
tes-surrogate/
├── data/
│   └── generate.py          # Physics-based TES simulator (1-D ε-NTU model)
├── models/
│   └── surrogate.py         # ResNet surrogate + training loop + evaluation
├── results/
│   ├── visualise.py         # Parity plots, residuals, SOC trajectories
│   └── sensitivity.py       # Gradient sensitivity + OAT sweeps + generalization
├── requirements.txt
└── README.md
```

---

## Physics Model

The data generator simulates a stratified TES tank undergoing charge/discharge cycles using the **effectiveness–NTU (ε-NTU)** heat-exchanger model:

```
ε  = 1 − exp(−NTU)          NTU = UA_hx / (ṁ · Cₚ)

Q_hx  = ε · ṁCₚ · (T_in − T_solid)          [charging]
ΔT_solid = (Q_hx − Q_loss) · Δt / (m_s · Cₚ,s)
```

Six input parameters span a wide design space:

| Parameter | Range | Units |
|-----------|-------|-------|
| T_in | 20 – 95 | °C |
| ṁ (mdot) | 0.05 – 2.0 | kg/s |
| T_amb | 5 – 35 | °C |
| UA_loss | 10 – 200 | W/K |
| capacity | 0.5 – 5.0 | scale factor |
| mode | ±1 | charge / discharge |

240,000 time-steps generated across 2,000 simulated episodes.

---

## Neural Network Architecture

```
Input (7) → Stem (Linear + LayerNorm + GELU)
          → 4 × Residual Block (256-d, GELU, LayerNorm, Dropout 0.1)
          → 5 × Independent output heads
Output: T_fluid_out · T_solid · SOC · Q_rate_kW · efficiency
```

- **Residual connections** prevent gradient vanishing in deeper layers
- **LayerNorm** is more stable than BatchNorm for regression
- **Multi-task heads** allow the shared trunk to learn common thermal dynamics while each head specialises per target
- **Episode-level train/val/test split** prevents data leakage across time-correlated samples

---

## Results

| Target | Surrogate R² | Baseline R² |
|--------|-------------|-------------|
| T_fluid_out | > 0.99 | ~0.83 |
| T_solid | > 0.99 | ~0.29 |
| SOC | > 0.98 | ~-0.04 |
| Q_rate_kW | > 0.98 | ~-23.6 |
| Efficiency | > 0.79 | ~-1.90 |

The physics baseline uses a fixed ε = 0.6 with no dynamics. Negative R² on Q_rate and efficiency means it performs worse than predicting the mean — demonstrating that the surrogate captures transient behavior the simplified model cannot.

---

## Sensitivity Analysis

`results/sensitivity.py` produces three additional analyses:

**Gradient-based sensitivity heatmap** — uses backpropagation through the trained surrogate to compute ∂output/∂input, averaged over 500 random operating points. Identifies which inputs most drive each thermal output.

**One-at-a-time (OAT) sweeps** — sweeps each input independently while holding others at baseline, showing nonlinear input-output relationships the physics model misses.

**Generalization test** — evaluates surrogate performance on tank capacities outside the training distribution, validating behavior across varying scales.

---

## Quickstart

```bash
pip install -r requirements.txt
bash run_all.sh
```

Or step by step:
```bash
python data/generate.py       # ~30s
python models/surrogate.py    # ~45 min CPU / ~8 min GPU
python results/visualise.py
python results/sensitivity.py
```

---

## Relevance to TES Research

| Research task | This project |
|---------------|-------------|
| High-fidelity dataset generation via CFD / transient simulation | `data/generate.py` — 1-D transient ε-NTU simulator |
| Training and validating advanced ML models against FE data | `models/surrogate.py` — ResNet surrogate benchmarked vs physics baseline |
| AI applications across varying scales and conditions | Capacity sweep across 0.5–5× scale; OOD generalization evaluated in `sensitivity.py` |