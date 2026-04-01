# TES Surrogate Model

Built this as a side project to explore using ML for thermal energy storage (TES) systems — specifically replacing expensive physics simulations with a fast neural network surrogate.

The idea: a real TES system (think molten salt tanks in solar plants, or chilled water storage in buildings) is governed by heat transfer equations that are slow to simulate at scale. Instead of running a full simulation every time you want to predict system behavior, you train a neural net on simulation data and use that for fast inference.

## What's in here

**`data/generate.py`** — Physics simulator built on the ε-NTU heat exchanger model. Simulates a tank charging and discharging over 2-hour episodes, tracking fluid outlet temperature, storage medium temperature, state of charge, heat transfer rate, and thermal efficiency. Generates 240k timesteps across 2,000 episodes with randomized operating conditions (flow rate, tank size, inlet temp, heat loss, etc.).

**`models/surrogate.py`** — Multi-output residual neural network (PyTorch) that learns to map operating conditions → thermal performance. Uses episode-level train/val/test splits to prevent leakage across time-correlated samples. Benchmarks against a naive fixed-effectiveness physics baseline to quantify what the ML model actually adds.

**`results/visualise.py`** — Parity plots, residual distributions, training curve, SOC trajectory predictions, and surrogate vs baseline R² comparison.

**`results/sensitivity.py`** — Gradient-based sensitivity analysis (backprop through the trained model), one-at-a-time parameter sweeps across the operating space, and a generalization test on tank scales outside the training distribution.

## Quickstart

```bash
pip install -r requirements.txt
python data/generate.py
python models/surrogate.py
python results/visualise.py
python results/sensitivity.py
```