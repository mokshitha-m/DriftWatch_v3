"""
Demo traffic with a real model, so drift can be linked to performance.

A logistic-regression "churn" model is trained on stable data. As drift strength rises the
*inputs* shift (covariate drift) and the *relationship* between inputs and outcome changes
(concept drift), so accuracy genuinely degrades. True labels arrive later, like in production.
"""

import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from stream_simulator import StreamSimulator, strength_at

FEATURES = ["age", "monthly_spend", "sessions", "plan_type", "region"]


def _design(df):
    return np.c_[(df["sessions"] - 20) / 5, (df["monthly_spend"].fillna(2000) - 2000) / 400,
                 (df["age"] - 30) / 5, (df["plan_type"] == "Basic").astype(float)]


def true_probability(df, strength):
    """Concept drift: the effect of 'sessions' flips sign as strength goes 0 -> 1."""
    w_sessions = -1.0 + 1.6 * strength
    logit = (w_sessions * (df["sessions"] - 20) / 5
             + 0.5 * (df["monthly_spend"].fillna(2000) - 2000) / 400
             + 0.4 * (df["plan_type"] == "Basic").astype(float) - 0.2)
    return 1 / (1 + np.exp(-logit))


class DemoTraffic:
    def __init__(self, seed=42, id_prefix=None):
        self.id_prefix = id_prefix if id_prefix is not None else f"{int(time.time())}-"
        self.sim = StreamSimulator(seed)
        self.rng = np.random.default_rng(seed + 1)
        train = self.sim.next_batch(5000, 0.0)
        y = (self.rng.random(len(train)) < true_probability(train, 0.0)).astype(int)
        self.model = LogisticRegression(max_iter=500).fit(_design(train), y)
        self.counter = 0
        self.pending = []   # (due_step, ids, labels)
        self.step = 0

    def _score(self, df):
        return self.model.predict(_design(df)).astype(int)

    def reference_frame(self, n=1000):
        """Reference data including the model's predictions (for prediction-drift monitoring)."""
        df = self.sim.next_batch(n, 0.0)
        df["prediction"] = self._score(df)
        return df

    def next_batch(self, n, strength, missing_rate=0.0, label_lag=3):
        """Features + _id + prediction. True labels are queued to arrive `label_lag` batches later."""
        self.step += 1
        df = self.sim.next_batch(n, strength, missing_rate)
        ids = [f"{self.id_prefix}r{self.counter + i}" for i in range(n)]
        self.counter += n
        labels = (self.rng.random(n) < true_probability(df, strength)).astype(int)
        df["prediction"] = self._score(df)
        df.insert(0, "_id", ids)
        self.pending.append((self.step + label_lag, ids, labels.tolist()))
        return df

    def due_labels(self):
        """Labels whose delay has elapsed -> (ids, labels)."""
        ids, labels, keep = [], [], []
        for due, i, l in self.pending:
            if due <= self.step:
                ids += i
                labels += l
            else:
                keep.append((due, i, l))
        self.pending = keep
        return ids, labels


def demo_config(**overrides):
    cfg = {"prediction_column": "prediction", "id_column": "_id", "window_size": 500, "min_rows": 300,
           "multivariate_every": 3, "performance_baseline_n": 150, "performance_window": 300}
    cfg.update(overrides)
    return cfg


def run_demo(client, monitor_id, traffic, pattern="Gradual drift", batches=60, batch_size=50,
             onset=20, ramp=30, label_lag=3, missing=0.0, on_step=None):
    """Push simulated batches (and delayed labels) to a running service."""
    for i in range(1, batches + 1):
        strength = strength_at(pattern, i, onset=onset, ramp=ramp)
        batch = traffic.next_batch(batch_size, strength, missing, label_lag)
        result = client.ingest(monitor_id, batch)
        ids, labels = traffic.due_labels()
        if ids:
            client.send_labels(monitor_id, ids, labels)
        if on_step:
            on_step(i, strength, result)
