import unittest

import numpy as np
import pandas as pd

from drift_detection import (classify_drift, detect_drift, holm_correction, numerical_psi,
                             categorical_psi, stability_score, trend_forecast)
from monitor import DriftMonitor
from multivariate import correlation_shift, domain_classifier_drift
from performance import compute_performance, degradation
from stream_simulator import StreamSimulator, strength_at


def make_ref(n=1000, seed=0):
    return StreamSimulator(seed).next_batch(n, 0.0)


class TestDriftDetection(unittest.TestCase):
    def test_identical_distributions_have_negligible_psi(self):
        ref = make_ref(2000, 1)
        cur = make_ref(2000, 2)
        self.assertLess(numerical_psi(ref["age"], cur["age"]), 0.05)
        self.assertLess(categorical_psi(ref["region"], cur["region"]), 0.05)

    def test_strong_shift_is_high_severity(self):
        ref, cur = make_ref(1000, 1), StreamSimulator(2).next_batch(1000, 1.0)
        res = detect_drift(ref, cur).set_index("Feature")
        self.assertEqual(res.loc["sessions", "Severity"], "High")
        self.assertTrue(res["Statistical Drift"].any())

    def test_holm_correction_matches_hand_calculation(self):
        adj = holm_correction([0.01, 0.04, 0.03])
        np.testing.assert_allclose(adj, [0.03, 0.06, 0.06])

    def test_holm_handles_nan(self):
        adj = holm_correction([0.01, np.nan])
        self.assertAlmostEqual(adj[0], 0.01)
        self.assertTrue(np.isnan(adj[1]))

    def test_thresholds_are_configurable(self):
        self.assertEqual(classify_drift(0.12), "Medium")
        self.assertEqual(classify_drift(0.12, medium=0.2, high=0.4), "Low")
        self.assertEqual(classify_drift(0.12, medium=0.05, high=0.1), "High")

    def test_stability_score_is_monotonic_and_bounded(self):
        scores = [stability_score(pd.DataFrame({"PSI": [p]})) for p in (0, 0.05, 0.1, 0.2, 0.25, 0.4, 0.8)]
        self.assertEqual(scores[0], 100.0)
        self.assertEqual(scores[-1], 0.0)
        self.assertTrue(all(a >= b for a, b in zip(scores, scores[1:])))

    def test_trend_forecast(self):
        self.assertIsNotNone(trend_forecast([0.02, 0.05, 0.08, 0.11, 0.14, 0.17])["steps_to_high"])
        self.assertIsNone(trend_forecast([0.05] * 8)["steps_to_high"])
        self.assertIsNone(trend_forecast([0.3, 0.31, 0.32, 0.33])["steps_to_high"])  # already High


class TestMonitor(unittest.TestCase):
    def run_stream(self, pattern, steps=100, seed=1, **kw):
        ref = make_ref(1000, 0)
        mon = DriftMonitor(ref, 500, 300, **kw)
        sim = StreamSimulator(seed)
        for i in range(1, steps + 1):
            s = strength_at(pattern, i, onset=30)
            mon.ingest(sim.next_batch(50, s), s)
        return mon

    def test_stable_stream_raises_no_critical_alerts(self):
        mon = self.run_stream("Stable")
        self.assertFalse([a for a in mon.alerts if a["level"] == "critical"])

    def test_sudden_shift_is_detected_quickly(self):
        mon = self.run_stream("Sudden shift")
        first = min(a["step"] for a in mon.alerts if a["kind"] == "drift" and a["level"] in ("warning", "critical"))
        self.assertLessEqual(first - 30, 5)

    def test_alert_ids_unique_and_increasing(self):
        ids = [a["id"] for a in self.run_stream("Sudden shift").alerts]
        self.assertEqual(ids, sorted(set(ids)))
        self.assertEqual(ids[0], 1)

    def test_trend_alerts_can_be_disabled(self):
        on = self.run_stream("Gradual drift", 120)
        off = self.run_stream("Gradual drift", 120, trend_alerts=False)
        self.assertGreater(sum(a["kind"] == "trend" for a in on.alerts), 0)
        self.assertEqual(sum(a["kind"] == "trend" for a in off.alerts), 0)

    def test_missing_value_alert(self):
        ref = make_ref(1000, 0)
        mon = DriftMonitor(ref, 500, 300)
        sim = StreamSimulator(3)
        for i in range(12):
            mon.ingest(sim.next_batch(50, 0.0, missing_rate=0.3))
        self.assertTrue([a for a in mon.alerts if a["kind"] == "quality"])

    def test_state_roundtrip(self):
        mon = self.run_stream("Sudden shift", 60)
        fresh = DriftMonitor(mon.reference, 500, 300)
        fresh.restore_state(mon.export_state(), mon.window, mon.history, mon.alerts)
        self.assertEqual(fresh.step, mon.step)
        self.assertEqual(fresh._prev_severity, mon._prev_severity)
        self.assertIsNotNone(fresh.latest)


class TestMultivariateAndPerformance(unittest.TestCase):
    @staticmethod
    def correlated(n, seed, broken=False):
        rng = np.random.default_rng(seed)
        x1 = rng.normal(0, 1, n)
        x2 = rng.normal(0, 1, n) if broken else 0.8 * x1 + 0.6 * rng.normal(0, 1, n)
        return pd.DataFrame({"x1": x1, "x2": x2})

    def test_relationship_break_invisible_to_univariate_but_caught_by_classifier(self):
        ref, cur = self.correlated(1000, 0), self.correlated(1000, 1, broken=True)
        univariate = detect_drift(ref, cur)
        self.assertTrue((univariate["Severity"] == "Low").all())
        self.assertGreaterEqual(domain_classifier_drift(ref, cur)["auc"], 0.65)
        self.assertLess(correlation_shift(ref, cur).iloc[0]["Change"], -0.5)

    def test_no_drift_gives_chance_level_auc(self):
        aucs = [domain_classifier_drift(self.correlated(800, s), self.correlated(800, s + 50), seed=s)["auc"]
                for s in range(3)]
        self.assertLess(max(aucs), 0.58)

    def test_performance_metrics_and_degradation(self):
        m = compute_performance("classification", [1, 0, 1, 1], [1, 0, 0, 1])
        self.assertAlmostEqual(m["accuracy"], 0.75)
        r = compute_performance("regression", [1.0, 2.0], [1.5, 2.5])
        self.assertAlmostEqual(r["mae"], 0.5)
        self.assertTrue(degradation("classification", {"accuracy": 0.9}, {"accuracy": 0.7})[0])
        self.assertFalse(degradation("classification", {"accuracy": 0.9}, {"accuracy": 0.88})[0])
        self.assertTrue(degradation("regression", {"mae": 1.0}, {"mae": 1.5})[0])


if __name__ == "__main__":
    unittest.main()
