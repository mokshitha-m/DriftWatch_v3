"""
Data sources for DriftWatch's Live Monitor.

* StreamSimulator : generates production-like batches from the same
                    distributions used in generate_datasets.py, with a
                    controllable drift "strength" (0 = reference, 1 = the
                    project's High-Drift scenario).
* ReplaySource    : replays an uploaded CSV row-by-row as if it were arriving
                    in real time.
"""

import numpy as np
import pandas as pd

REGIONS = ["North", "South", "East", "West"]
BASE_REGION_P = np.array([0.25, 0.25, 0.25, 0.25])
HIGH_REGION_P = np.array([0.05, 0.75, 0.10, 0.10])
BASE_PLAN_P = np.array([0.6, 0.4])      # Basic, Premium
HIGH_PLAN_P = np.array([0.1, 0.9])

PATTERNS = [
    "Stable",
    "Sudden shift",
    "Gradual drift",
    "Recurring (seasonal)",
    "Manual (slider)",
]


def strength_at(pattern, step, onset=40, ramp=60, period=90, manual=0.0):
    """Drift strength in [0, 1] for a given step and pattern."""
    if pattern == "Stable":
        return 0.0
    if pattern == "Sudden shift":
        return 1.0 if step >= onset else 0.0
    if pattern == "Gradual drift":
        return float(np.clip((step - onset) / max(ramp, 1), 0.0, 1.0))
    if pattern == "Recurring (seasonal)":
        return float(0.5 * (1 - np.cos(2 * np.pi * step / max(period, 2))))
    return float(np.clip(manual, 0.0, 1.0))


class StreamSimulator:
    """Generates batches whose distribution moves toward the High-Drift scenario."""

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)

    def next_batch(self, n, strength=0.0, missing_rate=0.0):
        s = float(np.clip(strength, 0.0, 1.0))

        age = self.rng.normal(30 + 10 * s, 5, n)
        spend = self.rng.normal(2000 + 900 * s, 400, n)
        sessions = self.rng.normal(20 + 12 * s, 5, n)

        plan_p = (1 - s) * BASE_PLAN_P + s * HIGH_PLAN_P
        region_p = (1 - s) * BASE_REGION_P + s * HIGH_REGION_P

        df = pd.DataFrame({
            "age": age.clip(18, 65).round(0).astype(int),
            "monthly_spend": spend.clip(100, 5000).round(2),
            "sessions": sessions.clip(1, 60).round(0).astype(int),
            "plan_type": self.rng.choice(["Basic", "Premium"], n, p=plan_p),
            "region": self.rng.choice(REGIONS, n, p=region_p),
        })

        # Simulated upstream pipeline fault: spend values go missing.
        if missing_rate > 0:
            mask = self.rng.random(n) < missing_rate
            df.loc[mask, "monthly_spend"] = np.nan

        return df


class ReplaySource:
    """Replays a DataFrame in order, batch by batch."""

    def __init__(self, df):
        self.df = df.reset_index(drop=True)
        self.pos = 0

    @property
    def done(self):
        return self.pos >= len(self.df)

    @property
    def progress(self):
        return min(1.0, self.pos / max(len(self.df), 1))

    def next_batch(self, n):
        batch = self.df.iloc[self.pos:self.pos + n]
        self.pos += n
        return batch
