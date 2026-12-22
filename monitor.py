"""
Stateful real-time monitor.

Keeps a rolling window of recent rows, re-runs drift detection after every
batch, records a history for charts, and raises alerts on:
    * severity escalation / recovery per feature
    * a rising PSI trend projected to hit High drift soon (early warning)
    * a missing-value spike in the incoming data
"""

from datetime import datetime

import numpy as np
import pandas as pd

from drift_detection import detect_drift, stability_score, trend_forecast

SEVERITY_RANK = {"Low": 0, "Medium": 1, "High": 2}


class DriftMonitor:
    def __init__(self, reference, window_size=500, min_rows=300, max_history=400,
                 psi_medium=0.10, psi_high=0.25, alpha=0.05,
                 missing_threshold=0.05, trend_alerts=True):
        self.psi_medium = float(psi_medium)
        self.psi_high = float(psi_high)
        self.alpha = float(alpha)
        self.missing_threshold = float(missing_threshold)
        self.trend_alerts = bool(trend_alerts)
        self._next_id = 1
        self.reference = reference.reset_index(drop=True)
        self.window_size = int(window_size)
        self.min_rows = int(min(min_rows, window_size))
        self.max_history = int(max_history)

        self.window = reference.iloc[0:0].copy()
        self.rows_seen = 0
        self.step = 0

        self.history = []          # one dict per processed batch
        self.alerts = []           # newest last
        self.latest = None         # latest detect_drift() DataFrame

        self._prev_severity = {}
        self._forecast_active = set()
        self._missing_active = False

    # ------------------------------------------------------------------
    @property
    def ready(self):
        return len(self.window) >= self.min_rows

    @property
    def history_df(self):
        return pd.DataFrame(self.history)

    @property
    def alerts_df(self):
        return pd.DataFrame(self.alerts)

    def feature_names(self):
        return list(self.reference.columns)

    # ------------------------------------------------------------------
    def ingest(self, batch, strength=None):
        """Add a batch, re-evaluate drift, update history and alerts."""
        if batch is None or len(batch) == 0:
            return
        self.step += 1
        self.rows_seen += len(batch)

        self.window = pd.concat([self.window, batch], ignore_index=True).tail(
            self.window_size
        )

        missing_rate = float(batch.isnull().mean().max())
        record = {
            "step": self.step,
            "time": datetime.now(),
            "rows_seen": self.rows_seen,
            "window_rows": len(self.window),
            "injected_strength": strength,
            "batch_missing_rate": missing_rate,
        }

        if self.ready:
            results = detect_drift(self.reference, self.window,
                                   self.psi_medium, self.psi_high, self.alpha)
            self.latest = results
            record["stability"] = stability_score(results, self.psi_medium, self.psi_high)
            worst = results.loc[results["PSI"].idxmax()]
            record["worst_psi"] = float(worst["PSI"])
            record["worst_feature"] = worst["Feature"]
            record["avg_psi"] = float(results["PSI"].mean())
            for _, row in results.iterrows():
                record[f"psi::{row['Feature']}"] = float(row["PSI"])
                record[f"sev::{row['Feature']}"] = row["Severity"]
            self.history.append(record)
            self._raise_alerts(results)
        else:
            self.history.append(record)

        self.history = self.history[-self.max_history:]
        self.alerts = self.alerts[-200:]

    # ------------------------------------------------------------------
    def _log(self, level, feature, message, psi=None, kind="drift"):
        self._next_id += 1
        self.alerts.append({
            "id": self._next_id - 1,
            "time": datetime.now(),
            "step": self.step,
            "level": level,          # critical | warning | info | resolved
            "feature": feature,
            "message": message,
            "psi": psi,
            "kind": kind,            # drift | trend | quality
        })

    def _raise_alerts(self, results):
        hist = self.history_df
        escalated_now = set()

        for _, row in results.iterrows():
            feature, severity, psi = row["Feature"], row["Severity"], float(row["PSI"])
            previous = self._prev_severity.get(feature, "Low")

            if SEVERITY_RANK[severity] > SEVERITY_RANK[previous]:
                escalated_now.add(feature)
                level = "critical" if severity == "High" else "warning"
                self._log(
                    level, feature,
                    f"{feature} escalated {previous} → {severity} (PSI {psi:.3f})",
                    psi,
                )
            elif SEVERITY_RANK[severity] < SEVERITY_RANK[previous]:
                level = "resolved" if severity == "Low" else "info"
                self._log(
                    level, feature,
                    f"{feature} improved {previous} → {severity} (PSI {psi:.3f})",
                    psi,
                )
            self._prev_severity[feature] = severity

            # Early-warning: rising trend that would reach High soon
            col = f"psi::{feature}"
            if self.trend_alerts and col in hist.columns and severity != "High":
                fc = trend_forecast(hist[col].dropna().values, high=self.psi_high)
                if fc["steps_to_high"] is not None:
                    if feature not in self._forecast_active:
                        self._forecast_active.add(feature)
                        if feature in escalated_now:
                            continue  # escalation alert already covers this tick
                        self._log(
                            "warning", feature,
                            f"{feature} is trending up — projected to reach High "
                            f"drift in ~{fc['steps_to_high']} steps",
                            psi,
                            kind="trend",
                        )
                else:
                    self._forecast_active.discard(feature)
            else:
                self._forecast_active.discard(feature)

        # Data-quality alert (missing values in the current window)
        window_missing = float(self.window.isnull().mean().max())
        if window_missing > self.missing_threshold and not self._missing_active:
            self._missing_active = True
            worst_col = self.window.isnull().mean().idxmax()
            self._log(
                "warning", worst_col,
                f"Missing values in {worst_col}: {window_missing:.1%} of the "
                f"current window",
                kind="quality",
            )
        elif window_missing <= self.missing_threshold and self._missing_active:
            self._missing_active = False
            self._log("resolved", "data quality", "Missing-value rate back to normal",
                      kind="quality")

    # ------------------------------------------------------------------
    def add_alert(self, level, feature, message, psi=None, kind="custom"):
        """Public hook for components outside the monitor (multivariate, stale feed, performance)."""
        self._log(level, feature, message, psi, kind)

    def export_state(self):
        """Small JSON-serialisable snapshot so a service can resume after a restart."""
        return {
            "step": self.step, "rows_seen": self.rows_seen, "next_id": self._next_id,
            "prev_severity": self._prev_severity,
            "forecast_active": sorted(self._forecast_active),
            "missing_active": self._missing_active,
        }

    def restore_state(self, state, window, history, alerts):
        self.step = int(state.get("step", 0))
        self.rows_seen = int(state.get("rows_seen", 0))
        self._next_id = int(state.get("next_id", 1))
        self._prev_severity = dict(state.get("prev_severity", {}))
        self._forecast_active = set(state.get("forecast_active", []))
        self._missing_active = bool(state.get("missing_active", False))
        self.window = window.tail(self.window_size).reset_index(drop=True)
        self.history = list(history)[-self.max_history:]
        self.alerts = list(alerts)[-200:]
        self.latest = None
        if self.ready:
            self.latest = detect_drift(self.reference, self.window,
                                       self.psi_medium, self.psi_high, self.alpha)

    # ------------------------------------------------------------------
    def severity_matrix(self):
        """Feature x step PSI matrix (for the heat-strip chart)."""
        hist = self.history_df
        cols = [c for c in hist.columns if c.startswith("psi::")]
        if not cols:
            return None
        matrix = hist.set_index("step")[cols].dropna(how="all").T
        matrix.index = [c.replace("psi::", "") for c in matrix.index]
        return matrix
