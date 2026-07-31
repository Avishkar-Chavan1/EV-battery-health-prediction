"""
generate_data.py
-----------------
Generates a synthetic EV battery operational + degradation dataset.

Real fleet telemetry from OEMs/pack manufacturers is proprietary, so this
script builds a physically-plausible synthetic dataset instead: battery
capacity fades with cycle count, internal resistance rises with age and
temperature, and State of Health (SoH) is derived from these using
relationships consistent with published Li-ion aging literature (roughly
linear-to-superlinear capacity fade, resistance growth accelerated by
heat and deep discharge). Gaussian noise is added to every column to
mimic sensor/measurement noise.

Run:
    python generate_data.py
Produces:
    ev_battery_data.csv  (n_samples rows)
"""

import numpy as np
import pandas as pd

RNG_SEED = 42
N_SAMPLES = 6000


def generate(n_samples: int = N_SAMPLES, seed: int = RNG_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    cycle_number = rng.integers(1, 1500, size=n_samples)
    ambient_temp_c = rng.normal(28, 8, size=n_samples).clip(-10, 50)
    depth_of_discharge_pct = rng.uniform(20, 100, size=n_samples)
    charge_rate_c = rng.uniform(0.3, 2.0, size=n_samples)  # C-rate
    avg_voltage_v = rng.normal(3.7, 0.15, size=n_samples).clip(3.0, 4.2)
    avg_current_a = rng.normal(40, 15, size=n_samples).clip(1, 120)

    # capacity fade grows with cycles, heat, DoD and fast charging
    capacity_fade_pct = (
        0.018 * cycle_number
        + 0.05 * np.clip(ambient_temp_c - 25, 0, None) * (cycle_number / 500)
        + 0.02 * depth_of_discharge_pct * (cycle_number / 500)
        + 1.2 * charge_rate_c
        + rng.normal(0, 2.5, size=n_samples)
    ).clip(0, 45)

    # internal resistance rises with age, heat and fade
    internal_resistance_mohm = (
        18
        + 0.02 * cycle_number
        + 0.35 * np.clip(ambient_temp_c - 25, 0, None)
        + 0.9 * capacity_fade_pct
        + rng.normal(0, 3, size=n_samples)
    ).clip(15, 150)

    charge_time_min = (45 + 0.5 * internal_resistance_mohm + rng.normal(0, 5, n_samples)).clip(20, 180)
    discharge_time_min = (60 - 0.3 * capacity_fade_pct + rng.normal(0, 6, n_samples)).clip(10, 120)

    # State of Health: 100 - fade, minus a resistance penalty, plus noise
    soh_pct = (100 - capacity_fade_pct - 0.1 * (internal_resistance_mohm - 20)).clip(40, 100)
    soh_pct += rng.normal(0, 2.0, size=n_samples)
    soh_pct = soh_pct.clip(40, 100)

    def label(soh):
        if soh >= 85:
            return "Healthy"
        elif soh >= 70:
            return "Moderate"
        else:
            return "Critical"

    health_status = np.array([label(s) for s in soh_pct])

    df = pd.DataFrame(
        {
            "cycle_number": cycle_number,
            "ambient_temp_c": ambient_temp_c.round(2),
            "depth_of_discharge_pct": depth_of_discharge_pct.round(2),
            "charge_rate_c": charge_rate_c.round(2),
            "avg_voltage_v": avg_voltage_v.round(3),
            "avg_current_a": avg_current_a.round(2),
            "charge_time_min": charge_time_min.round(1),
            "discharge_time_min": discharge_time_min.round(1),
            "capacity_fade_pct": capacity_fade_pct.round(2),
            "internal_resistance_mohm": internal_resistance_mohm.round(2),
            "soh_pct": soh_pct.round(2),
            "health_status": health_status,
        }
    )
    return df


if __name__ == "__main__":
    df = generate()
    df.to_csv("ev_battery_data.csv", index=False)
    print(f"Wrote {len(df)} rows to ev_battery_data.csv")
    print(df["health_status"].value_counts())
