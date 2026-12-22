"""Integration tests: boot the real HTTP service (uvicorn in a thread) and talk to it over HTTP."""

import json
import shutil
import socket
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

import requests
import uvicorn

from client import DriftWatchClient, DriftWatchError
from demo_traffic import DemoTraffic, demo_config, run_demo
from server.api import create_app
from stream_simulator import StreamSimulator


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServerThread:
    def __init__(self, data_dir, api_key=None, heartbeat=0.3):
        self.port = free_port()
        app = create_app(data_dir=data_dir, api_key=api_key, heartbeat_interval=heartbeat,
                         notifier_kwargs={"backoff": 0.05, "retries": 3, "timeout": 2})
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port,
                                                    log_level="critical"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.url = f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        self.thread.start()
        for _ in range(100):
            if self.server.started:
                return self
            time.sleep(0.05)
        raise RuntimeError("server did not start")

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=10)


class WebhookReceiver:
    """Local HTTP endpoint that records posted JSON; optionally fails the first N requests."""
    def __init__(self, fail_first=0):
        outer = self
        self.payloads, self.requests_seen, self.fail_first = [], 0, fail_first

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.requests_seen += 1
                if outer.requests_seen <= outer.fail_first:
                    self.send_response(500)
                else:
                    outer.payloads.append(json.loads(body))
                    self.send_response(200)
                self.end_headers()

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/hook"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def wait_for(self, n, timeout=5):
        end = time.time() + timeout
        while time.time() < end and len(self.payloads) < n:
            time.sleep(0.05)
        return len(self.payloads) >= n


def reference(n=1000):
    return StreamSimulator(0).next_batch(n, 0.0)


def feed(client, mid, strengths, seed=5, n=100):
    sim, last = StreamSimulator(seed), None
    for s in strengths:
        last = client.ingest(mid, sim.next_batch(n, s))
    return last


FAST = {"multivariate_every": 0}


class ServiceTestCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)


class TestApi(ServiceTestCase):
    def test_health_and_api_key(self):
        with ServerThread(self.dir, api_key="secret") as srv:
            self.assertEqual(requests.get(srv.url + "/health").status_code, 200)   # public
            self.assertEqual(requests.get(srv.url + "/monitors").status_code, 401)
            self.assertEqual(requests.get(srv.url + "/monitors", headers={"X-API-Key": "nope"}).status_code, 401)
            ok = requests.get(srv.url + "/monitors", headers={"X-API-Key": "secret"})
            self.assertEqual(ok.status_code, 200)

    def test_input_validation(self):
        with ServerThread(self.dir) as srv:
            c = DriftWatchClient(srv.url)
            with self.assertRaises(DriftWatchError) as e:
                c.create_monitor("x", reference(), {"nonsense": 1})
            self.assertEqual(e.exception.status, 422)
            with self.assertRaises(DriftWatchError) as e:
                c.create_monitor("x", reference(), {"psi_medium": 0.3, "psi_high": 0.2})
            self.assertEqual(e.exception.status, 422)
            with self.assertRaises(DriftWatchError) as e:
                c.create_monitor("x", reference(50))
            self.assertEqual(e.exception.status, 422)
            with self.assertRaises(DriftWatchError) as e:
                c.create_monitor("x", reference(), {"webhook_url": "ftp://bad"})
            self.assertEqual(e.exception.status, 422)
            m = c.create_monitor("ok", reference(), FAST)
            with self.assertRaises(DriftWatchError) as e:
                c.ingest(m["id"], reference(10).drop(columns=["region"]))
            self.assertEqual(e.exception.status, 422)
            with self.assertRaises(DriftWatchError) as e:
                c.get_monitor("doesnotexist")
            self.assertEqual(e.exception.status, 404)
            bad = requests.post(srv.url + f"/monitors/{m['id']}/ingest", data="{not json")
            self.assertEqual(bad.status_code, 400)

    def test_ingest_detects_drift_and_exposes_history_and_alerts(self):
        with ServerThread(self.dir) as srv:
            c = DriftWatchClient(srv.url)
            m = c.create_monitor("t", reference(), FAST)
            self.assertFalse(m["ready"])
            feed(c, m["id"], [0.0] * 6)
            self.assertEqual(c.get_monitor(m["id"])["alerts_total"], 0)
            last = feed(c, m["id"], [1.0] * 6, seed=9)
            self.assertTrue(last["ready"])
            self.assertLess(last["stability"], 34)
            alerts = c.alerts(m["id"])
            self.assertTrue([a for a in alerts if a["level"] == "critical" and a["kind"] == "drift"])
            self.assertEqual(c.alerts(m["id"], since_id=alerts[-1]["id"]), [])
            hist = c.history(m["id"])
            self.assertEqual(len(hist), 12)
            self.assertIn("psi::sessions", hist[-1])
            self.assertEqual(len(c.list_monitors()), 1)

    def test_non_numeric_values_are_coerced_and_flagged(self):
        with ServerThread(self.dir) as srv:
            c = DriftWatchClient(srv.url)
            m = c.create_monitor("t", reference(), FAST)
            sim = StreamSimulator(3)
            for _ in range(8):
                b = sim.next_batch(100, 0.0)
                b["monthly_spend"] = b["monthly_spend"].astype(object)
                b.loc[b.index[:40], "monthly_spend"] = "N/A"
                c.ingest(m["id"], b)
            self.assertTrue([a for a in c.alerts(m["id"]) if a["kind"] == "quality"])

    def test_delete_monitor(self):
        with ServerThread(self.dir) as srv:
            c = DriftWatchClient(srv.url)
            m = c.create_monitor("t", reference(), FAST)
            c.delete_monitor(m["id"])
            self.assertEqual(c.list_monitors(), [])
            with self.assertRaises(DriftWatchError):
                c.get_monitor(m["id"])


class TestMultivariateAndPerformanceOverApi(ServiceTestCase):
    def test_multivariate_alert_over_api(self):
        with ServerThread(self.dir) as srv:
            c = DriftWatchClient(srv.url)
            m = c.create_monitor("t", reference(), {"multivariate_every": 4})
            feed(c, m["id"], [0.0] * 4)
            feed(c, m["id"], [1.0] * 8, seed=11)
            st = c.get_monitor(m["id"])
            self.assertIsNotNone(st["multivariate"])
            self.assertEqual(st["multivariate"]["severity"], "High")
            self.assertTrue([a for a in c.alerts(m["id"]) if a["kind"] == "multivariate"])

    def test_late_labels_drive_performance_tracking_and_alert(self):
        with ServerThread(self.dir) as srv:
            c = DriftWatchClient(srv.url)
            traffic = DemoTraffic()
            m = c.create_monitor("model", traffic.reference_frame(1000), demo_config(multivariate_every=0))
            run_demo(c, m["id"], traffic, "Gradual drift", batches=50, batch_size=50, onset=10, ramp=20)
            perf = c.performance(m["id"])
            self.assertGreater(len(perf), 5)
            self.assertGreater(perf[0]["accuracy"], perf[-1]["accuracy"] + 0.1)      # genuinely degrades
            status = c.get_monitor(m["id"])
            self.assertIsNotNone(status["performance_baseline"])
            kinds = {a["kind"] for a in c.alerts(m["id"])}
            self.assertIn("performance", kinds)
            self.assertIn("drift", kinds)
            # prediction drift is tracked like a feature
            self.assertIn("psi::prediction", c.history(m["id"])[-1])

    def test_unknown_label_ids_are_reported_not_fatal(self):
        with ServerThread(self.dir) as srv:
            c = DriftWatchClient(srv.url)
            traffic = DemoTraffic()
            m = c.create_monitor("model", traffic.reference_frame(1000), demo_config(multivariate_every=0))
            res = c.send_labels(m["id"], ["ghost1", "ghost2"], [1, 0])
            self.assertEqual(res["updated"], 0)
            self.assertEqual(res["unknown_ids"], 2)


class TestAlertDelivery(ServiceTestCase):
    def test_webhook_receives_slack_formatted_alerts_and_marks_delivered(self):
        hook = WebhookReceiver()
        self.addCleanup(hook.close)
        with ServerThread(self.dir) as srv:
            c = DriftWatchClient(srv.url)
            m = c.create_monitor("Churn", reference(), {**FAST, "webhook_url": hook.url})
            feed(c, m["id"], [0.0] * 6 + [1.0] * 4, seed=7)
            self.assertTrue(hook.wait_for(1))
            self.assertIn("text", hook.payloads[0])
            self.assertIn("Churn", hook.payloads[0]["text"])
            time.sleep(0.3)
            self.assertTrue(any(a["delivered"] for a in c.alerts(m["id"])))
            self.assertTrue(c.test_alert(m["id"])["delivered"])

    def test_json_format_and_min_level_filter(self):
        hook = WebhookReceiver()
        self.addCleanup(hook.close)
        with ServerThread(self.dir) as srv:
            c = DriftWatchClient(srv.url)
            m = c.create_monitor("t", reference(), {**FAST, "webhook_url": hook.url, "webhook_format": "json",
                                                    "webhook_min_level": "critical"})
            feed(c, m["id"], [0.0] * 6 + [1.0] * 4, seed=7)
            self.assertTrue(hook.wait_for(1))
            time.sleep(0.5)
            self.assertTrue(all(p["alert"]["level"] == "critical" for p in hook.payloads))

    def test_retries_when_webhook_fails_then_succeeds(self):
        hook = WebhookReceiver(fail_first=2)
        self.addCleanup(hook.close)
        with ServerThread(self.dir) as srv:
            c = DriftWatchClient(srv.url)
            m = c.create_monitor("t", reference(), {**FAST, "webhook_url": hook.url})
            feed(c, m["id"], [0.0] * 6 + [1.0] * 3, seed=7)
            self.assertTrue(hook.wait_for(1, timeout=6))
            self.assertGreaterEqual(hook.requests_seen, 3)

    def test_unreachable_webhook_reports_failure_without_breaking_ingest(self):
        with ServerThread(self.dir) as srv:
            c = DriftWatchClient(srv.url)
            m = c.create_monitor("t", reference(), {**FAST, "webhook_url": f"http://127.0.0.1:{free_port()}/x"})
            self.assertFalse(c.test_alert(m["id"])["delivered"])
            last = feed(c, m["id"], [0.0] * 6 + [1.0] * 3, seed=7)    # ingest still works
            self.assertTrue(last["ready"])


class TestHeartbeatAndRestart(ServiceTestCase):
    def test_stale_feed_alert_and_recovery(self):
        with ServerThread(self.dir, heartbeat=0.3) as srv:
            c = DriftWatchClient(srv.url)
            m = c.create_monitor("t", reference(), {**FAST, "stale_after_sec": 1})
            feed(c, m["id"], [0.0] * 2)
            time.sleep(2.2)
            stale = [a for a in c.alerts(m["id"]) if a["kind"] == "stale"]
            self.assertEqual(len(stale), 1)                       # fired once, not repeatedly
            self.assertEqual(stale[0]["level"], "warning")
            self.assertTrue(c.get_monitor(m["id"])["stale"])
            feed(c, m["id"], [0.0])
            recovered = [a for a in c.alerts(m["id"]) if a["kind"] == "stale"]
            self.assertEqual(recovered[-1]["level"], "resolved")
            self.assertFalse(c.get_monitor(m["id"])["stale"])

    def test_state_survives_restart_without_renotifying(self):
        hook = WebhookReceiver()
        self.addCleanup(hook.close)
        cfg = {**FAST, "webhook_url": hook.url}
        with ServerThread(self.dir) as srv:
            c = DriftWatchClient(srv.url)
            m = c.create_monitor("persist", reference(), cfg)
            feed(c, m["id"], [0.0] * 6 + [1.0] * 6, seed=7)
            before = c.get_monitor(m["id"])
            n_alerts = len(c.alerts(m["id"]))
            hook.wait_for(1)
            time.sleep(0.5)
            sent_before = len(hook.payloads)
        with ServerThread(self.dir) as srv2:                      # new process-equivalent, same data dir
            c2 = DriftWatchClient(srv2.url)
            after = c2.get_monitor(m["id"])
            self.assertEqual(after["step"], before["step"])
            self.assertEqual(after["rows_seen"], before["rows_seen"])
            self.assertAlmostEqual(after["stability"], before["stability"], places=3)
            self.assertEqual(len(c2.alerts(m["id"])), n_alerts)
            self.assertEqual(len(c2.history(m["id"])), 12)
            resumed = feed(c2, m["id"], [1.0], seed=21)
            self.assertEqual(resumed["step"], before["step"] + 1)
            ids = [a["id"] for a in c2.alerts(m["id"])]
            self.assertEqual(ids, sorted(set(ids)))               # alert ids keep increasing
            time.sleep(0.5)
            self.assertEqual(len([p for p in hook.payloads if "escalated" in p["text"]]),
                             len([p for p in hook.payloads[:sent_before] if "escalated" in p["text"]]))


if __name__ == "__main__":
    unittest.main()
