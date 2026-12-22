import time
import unittest

from server.notifiers import Notifier, format_payload


def alert(level="warning", kind="drift", feature="age"):
    return {"monitor_id": "m1", "monitor_name": "Churn", "id": 1, "level": level, "kind": kind,
            "feature": feature, "message": "msg", "psi": 0.3, "step": 5, "ts": time.time()}


class TestNotifierRules(unittest.TestCase):
    def setUp(self):
        self.n = Notifier()

    def test_no_webhook_means_no_send(self):
        self.assertFalse(self.n.should_send({}, alert()))

    def test_min_level_filter(self):
        cfg = {"webhook_url": "http://x", "webhook_min_level": "critical"}
        self.assertFalse(self.n.should_send(cfg, alert("warning")))
        self.assertTrue(self.n.should_send(cfg, alert("critical")))
        self.assertFalse(self.n.should_send({**cfg, "webhook_min_level": "warning"}, alert("info")))

    def test_resolved_only_when_enabled(self):
        cfg = {"webhook_url": "http://x"}
        self.assertFalse(self.n.should_send(cfg, alert("resolved")))
        self.assertTrue(self.n.should_send({**cfg, "notify_resolved": True}, alert("resolved")))

    def test_cooldown_blocks_repeats_but_never_critical(self):
        cfg = {"webhook_url": "http://x", "alert_cooldown_sec": 600}
        self.assertTrue(self.n.submit(cfg, alert("warning")))          # first goes through
        self.assertFalse(self.n.submit(cfg, alert("warning")))         # repeat suppressed
        self.assertTrue(self.n.submit(cfg, alert("critical")))         # critical bypasses cooldown
        self.assertTrue(self.n.submit(cfg, alert("warning", feature="spend")))   # different feature
        for key in list(self.n._last_sent):                            # simulate cooldown expiry
            self.n._last_sent[key] -= 1000
        self.assertTrue(self.n.submit(cfg, alert("warning")))

    def test_payload_formats(self):
        self.assertIn("Churn", format_payload("slack", alert())["text"])
        self.assertEqual(format_payload("json", alert())["alert"]["kind"], "drift")


if __name__ == "__main__":
    unittest.main()
