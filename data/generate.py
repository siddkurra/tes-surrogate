"""
TES Data Generator
------------------
Simulates a stratified thermal energy storage (TES) tank undergoing
charge / discharge cycles.  The governing equations follow a 1-D
plug-flow / effectiveness-NTU model that is standard in the TES literature.

State variables per time-step
  - T_fluid   : bulk fluid temperature leaving the tank  [°C]
  - T_solid   : mean storage-medium temperature          [°C]
  - SOC       : state of charge  (0 = empty, 1 = full)   [-]
  - Q_rate    : instantaneous heat-transfer rate         [kW]
  - efficiency: instantaneous thermal efficiency         [-]

Inputs (features)
  - T_in      : fluid inlet temperature                  [°C]
  - mdot      : mass flow rate                           [kg/s]
  - T_amb     : ambient temperature                      [°C]
  - UA_loss   : overall heat-loss conductance            [W/K]
  - capacity  : tank thermal capacity scale factor       [-]  (varies scale)
  - mode      : +1 = charging, -1 = discharging

The dataset intentionally spans a wide range of operating conditions
so the surrogate must generalise (matches the "varying scales and
conditions" requirement in the job description).
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ── reproducibility ──────────────────────────────────────────────────────────
RNG = np.random.default_rng(42)

# ── physical constants ────────────────────────────────────────────────────────
CP_FLUID   = 4186.0   # J/(kg·K)  water
CP_SOLID   = 900.0    # J/(kg·K)  representative PCM / rock bed
RHO_SOLID  = 2200.0   # kg/m³
DT         = 60.0     # time-step  [s]  (1 min)
N_STEPS    = 120      # steps per episode  (2-hour window)

def simulate_episode(
    T_in: float,
    mdot: float,
    T_amb: float,
    UA_loss: float,
    capacity: float,
    mode: int,
    T_solid_init: float | None = None,
    noise_std: float = 0.3,
) -> pd.DataFrame:
    """
    Simulate one charge or discharge episode and return a time-series
    DataFrame of shape (N_STEPS, n_features + n_targets).
    """
    # derived geometry
    m_solid = capacity * 500.0          # [kg]  scale factor drives tank size
    UA_hx   = capacity * 800.0          # [W/K] heat-exchanger conductance

    # initial conditions
    if T_solid_init is None:
        T_solid_init = T_amb + RNG.uniform(-5, 5)
    T_solid = T_solid_init
    SOC     = 0.5 if mode == 1 else 0.5   # start mid-way for both modes

    records = []
    for step in range(N_STEPS):
        # ε-NTU effectiveness for a single-pass HX
        C_fluid = mdot * CP_FLUID          # [W/K]
        NTU     = UA_hx / C_fluid
        eps     = 1.0 - np.exp(-NTU)      # counter-flow, C_min = C_fluid

        # heat transfer between fluid and solid
        if mode == 1:   # charging: fluid hotter than solid
            dT_driving = T_in - T_solid
        else:           # discharging: solid hotter than fluid
            dT_driving = T_solid - T_in

        Q_hx   = eps * C_fluid * max(dT_driving, 0.0)   # [W]

        # heat loss to ambient
        Q_loss = UA_loss * (T_solid - T_amb)             # [W]

        # solid temperature update  (energy balance)
        dT_solid = (mode * Q_hx - Q_loss) * DT / (m_solid * CP_SOLID)
        T_solid  = np.clip(T_solid + dT_solid, T_amb - 5, T_in + 5)

        # fluid outlet temperature
        T_fluid_out = T_in + mode * eps * (T_solid - T_in)

        # SOC update  (normalised to capacity)
        E_max   = m_solid * CP_SOLID * 40.0              # ref ΔT = 40 K
        dSOC    = mode * Q_hx * DT / E_max
        SOC     = float(np.clip(SOC + dSOC, 0.0, 1.0))

        # efficiency
        Q_ideal   = C_fluid * abs(T_in - T_amb)
        efficiency = float(np.clip(Q_hx / (Q_ideal + 1e-6), 0.0, 1.0))

        # add small Gaussian noise to mimic sensor / simulation variability
        records.append({
            # ── inputs ──────────────────────────────────────
            "T_in"      : T_in,
            "mdot"      : mdot,
            "T_amb"     : T_amb,
            "UA_loss"   : UA_loss,
            "capacity"  : capacity,
            "mode"      : float(mode),
            "step"      : step / N_STEPS,          # normalised time
            # ── targets ─────────────────────────────────────
            "T_fluid_out": T_fluid_out + RNG.normal(0, noise_std),
            "T_solid"    : T_solid     + RNG.normal(0, noise_std),
            "SOC"        : SOC,
            "Q_rate_kW"  : Q_hx / 1000.0,
            "efficiency" : efficiency,
        })

    return pd.DataFrame(records)


def generate_dataset(n_episodes: int = 2000) -> pd.DataFrame:
    """
    Generate a diverse dataset by sampling operating conditions uniformly
    across the design space.
    """
    frames = []
    for _ in range(n_episodes):
        params = dict(
            T_in     = RNG.uniform(20,  95),    # °C
            mdot     = RNG.uniform(0.05, 2.0),  # kg/s
            T_amb    = RNG.uniform(5,   35),    # °C
            UA_loss  = RNG.uniform(10, 200),    # W/K
            capacity = RNG.uniform(0.5,  5.0),  # scale factor
            mode     = RNG.choice([1, -1]),
        )
        frames.append(simulate_episode(**params))

    df = pd.concat(frames, ignore_index=True)
    return df


if __name__ == "__main__":
    print("Generating dataset …")
    df = generate_dataset(n_episodes=2000)
    out = Path(__file__).parent / "tes_dataset.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} rows → {out}")
    print(df.describe().T.to_string())
