"""
Alert delivery. A background thread sends alerts to a webhook (Slack-compatible or plain JSON),
retrying with backoff and skipping repeats inside a per-monitor cooldown window.
"""

import json
import logging
import queue
import threading
import time
import urllib.error
import urllib.request

log = logging.getLogger("driftwatch.notifier")

LEVEL_PRIORITY = {"critical": 3, "warning": 2, "info": 1, "resolved": 1}
EMOJI = {"critical": "🚨", "warning": "⚠️", "info": "ℹ️", "resolved": "✅"}


def format_payload(fmt, alert):
    """alert: dict with monitor_name, level, message, kind, feature, step, ts, ..."""
    if fmt == "slack":
        text = f"{EMOJI.get(alert['level'], '•')} *{alert['monitor_name']}* — {alert['message']}"
        return {"text": text}
    return {"source": "driftwatch", "alert": alert}


def post_json(url, payload, timeout=5):
    """POST JSON using only the standard library. Returns (ok, detail)."""
    data = json.dumps(payload, default=str).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                 method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300, f"HTTP {resp.status}"
    except urllib.error.HTTPError as exc:
        exc.close()
        return False, f"HTTP {exc.code}"
    except Exception as exc:  # network errors, timeouts, bad URLs
        return False, f"{type(exc).__name__}: {exc}"


class Notifier:
    def __init__(self, on_delivered=None, retries=3, backoff=0.5, timeout=5):
        self._queue = queue.Queue()
        self._on_delivered = on_delivered          # callback(monitor_id, seq)
        self._retries = retries
        self._backoff = backoff
        self._timeout = timeout
        self._last_sent = {}                       # (monitor, kind, feature) -> timestamp
        self._thread = None
        self._stop = threading.Event()
        self.sent = 0
        self.failed = 0

    # ---- lifecycle ---------------------------------------------------------
    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="dw-notifier", daemon=True)
        self._thread.start()

    def stop(self, drain_seconds=2.0):
        deadline = time.time() + drain_seconds
        while not self._queue.empty() and time.time() < deadline:
            time.sleep(0.05)
        self._stop.set()
        self._queue.put(None)
        if self._thread:
            self._thread.join(timeout=3)

    # ---- public API ----------------------------------------------------------
    def should_send(self, config, alert):
        if not config.get("webhook_url"):
            return False
        if alert["level"] == "resolved" and not config.get("notify_resolved"):
            return False
        threshold = LEVEL_PRIORITY.get(config.get("webhook_min_level", "warning"), 2)
        if LEVEL_PRIORITY.get(alert["level"], 0) < threshold and alert["level"] != "resolved":
            return False
        cooldown = float(config.get("alert_cooldown_sec", 0) or 0)
        if cooldown > 0 and alert["level"] != "critical":
            key = (alert["monitor_id"], alert["kind"], alert.get("feature"))
            last = self._last_sent.get(key)
            if last is not None and time.time() - last < cooldown:
                return False
        return True

    def submit(self, config, alert):
        """Queue an alert for delivery if the monitor's rules say it should be sent."""
        if self.should_send(config, alert):
            key = (alert["monitor_id"], alert["kind"], alert.get("feature"))
            self._last_sent[key] = time.time()
            self._queue.put((config, alert))
            return True
        return False

    def send_sync(self, config, alert):
        """Deliver immediately (used by the test-alert endpoint). Returns (ok, detail)."""
        url = config.get("webhook_url")
        if not url:
            return False, "No webhook_url configured"
        return post_json(url, format_payload(config.get("webhook_format", "slack"), alert),
                         self._timeout)

    # ---- worker ------------------------------------------------------------------
    def _run(self):
        while not self._stop.is_set():
            item = self._queue.get()
            if item is None:
                break
            config, alert = item
            ok, detail = False, ""
            for attempt in range(self._retries):
                ok, detail = self.send_sync(config, alert)
                if ok:
                    break
                time.sleep(self._backoff * (2 ** attempt))
            if ok:
                self.sent += 1
                if self._on_delivered:
                    try:
                        self._on_delivered(alert["monitor_id"], alert["id"])
                    except Exception:
                        log.exception("delivered-callback failed")
            else:
                self.failed += 1
                log.warning("alert delivery failed for %s: %s", alert["monitor_id"], detail)
