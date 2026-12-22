"""
Service layer: one MonitorRuntime per monitor (rolling window, drift detection, multivariate checks,
delayed-label performance tracking, stale-feed heartbeat) plus a MonitorService that owns persistence.
"""

import io
import json
import math
import shutil
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from monitor import DriftMonitor
from multivariate import domain_classifier_drift
from performance import PRIMARY, compute_performance, degradation

from .db import Database
from .notifiers import Notifier

DEFAULT_CONFIG = {
    "window_size": 500, "min_rows": 300,
    "psi_medium": 0.10, "psi_high": 0.25, "alpha": 0.05,
    "missing_threshold_pct": 5, "trend_alerts": True,
    "id_column": "_id", "prediction_column": None, "label_column": None, "task": "classification",
    "multivariate_every": 5, "multivariate_medium": 0.60, "multivariate_high": 0.70,
    "performance_window": 300, "performance_baseline_n": 150, "performance_tolerance": 0.10,
    "webhook_url": None, "webhook_format": "slack", "webhook_min_level": "warning",
    "notify_resolved": False, "alert_cooldown_sec": 0, "stale_after_sec": 0,
}
SEVERITY_RANK = {"Low": 0, "Medium": 1, "High": 2, "Unknown": 0}
MAX_INGEST_ROWS = 5000
MAX_REFERENCE_ROWS = 100_000


class ServiceError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def to_jsonable(obj):
    """Recursively convert numpy/pandas/datetime values; NaN/inf become None."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (datetime, pd.Timestamp)):
        return obj.isoformat()
    if isinstance(obj, pd.DataFrame):
        return to_jsonable(obj.to_dict(orient="records"))
    return obj


def validate_config(user_config):
    unknown = set(user_config) - set(DEFAULT_CONFIG)
    if unknown:
        raise ServiceError(f"Unknown config keys: {sorted(unknown)}", 422)
    cfg = {**DEFAULT_CONFIG, **user_config}

    def num(key, lo, hi, integer=False):
        v = cfg[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (lo <= v <= hi):
            raise ServiceError(f"{key} must be a number between {lo} and {hi}", 422)
        cfg[key] = int(v) if integer else float(v)

    num("window_size", 100, 5000, True)
    num("min_rows", 50, 5000, True)
    if cfg["min_rows"] > cfg["window_size"]:
        raise ServiceError("min_rows cannot exceed window_size", 422)
    num("psi_medium", 0.001, 1.0)
    num("psi_high", 0.002, 2.0)
    if cfg["psi_medium"] >= cfg["psi_high"]:
        raise ServiceError("psi_medium must be lower than psi_high", 422)
    num("alpha", 0.0001, 0.5)
    num("missing_threshold_pct", 0, 100)
    num("multivariate_every", 0, 1000, True)
    num("multivariate_medium", 0.5, 1.0)
    num("multivariate_high", 0.5, 1.0)
    num("performance_window", 20, 100_000, True)
    num("performance_baseline_n", 20, 100_000, True)
    num("performance_tolerance", 0.0, 1.0)
    num("alert_cooldown_sec", 0, 86_400)
    num("stale_after_sec", 0, 604_800)
    if cfg["task"] not in PRIMARY:
        raise ServiceError("task must be 'classification' or 'regression'", 422)
    if cfg["webhook_format"] not in ("slack", "json"):
        raise ServiceError("webhook_format must be 'slack' or 'json'", 422)
    if cfg["webhook_min_level"] not in ("critical", "warning", "info"):
        raise ServiceError("webhook_min_level must be critical, warning or info", 422)
    url = cfg["webhook_url"]
    if url is not None and not (isinstance(url, str) and url.startswith(("http://", "https://"))):
        raise ServiceError("webhook_url must start with http:// or https://", 422)
    return cfg


class MonitorRuntime:
    def __init__(self, monitor_id, name, config, reference, service):
        self.id, self.name, self.config, self.svc = monitor_id, name, config, service
        self.lock = threading.RLock()

        id_col, label, pred = config["id_column"], config["label_column"], config["prediction_column"]
        self.columns = [c for c in reference.columns if c not in {id_col, label}]
        if pred and pred not in self.columns:
            raise ServiceError(f"prediction_column '{pred}' not found in the reference data", 422)
        self.feature_cols = [c for c in self.columns if c != pred]
        if not self.feature_cols:
            raise ServiceError("Reference data has no feature columns", 422)
        self.reference = reference[self.columns].reset_index(drop=True)
        self.numeric_cols = [c for c in self.columns if pd.api.types.is_numeric_dtype(self.reference[c])]

        self.monitor = DriftMonitor(
            self.reference, window_size=config["window_size"],
            min_rows=min(config["min_rows"], config["window_size"]),
            psi_medium=config["psi_medium"], psi_high=config["psi_high"], alpha=config["alpha"],
            missing_threshold=config["missing_threshold_pct"] / 100.0,
            trend_alerts=config["trend_alerts"])

        self.last_ingest_at = None
        self.stale_active = False
        self.mv_prev = "Low"
        self.last_mv = None
        self.perf_baseline = None
        self.perf_degraded = False
        self._persisted_alert = 0

    # ------------------------------------------------------------------ helpers
    def _coerce(self, df):
        missing = [c for c in self.columns if c not in df.columns]
        if missing:
            raise ServiceError(f"Rows are missing required columns: {missing}", 422)
        batch = df[self.columns].copy()
        for c in self.numeric_cols:
            batch[c] = pd.to_numeric(batch[c], errors="coerce")   # bad values become NaN, then flagged
        return batch

    def _alert_payload(self, a):
        return {"monitor_id": self.id, "monitor_name": self.name, "id": a["id"], "level": a["level"],
                "kind": a["kind"], "feature": a["feature"], "message": a["message"], "psi": a["psi"],
                "step": a["step"], "ts": a["time"].timestamp()}

    def _flush_alerts(self):
        """Persist new alerts and hand them to the notifier."""
        new = [a for a in self.monitor.alerts if a["id"] > self._persisted_alert]
        for a in new:
            payload = self._alert_payload(a)
            self.svc.db.save_alert(self.id, payload)
            self.svc.notifier.submit(self.config, payload)
        if new:
            self._persisted_alert = max(a["id"] for a in new)
        return new

    def _persist(self):
        mon, db = self.monitor, self.svc.db
        if mon.history:
            rec = dict(mon.history[-1])
            rec["time"] = rec["time"].isoformat()
            db.save_history(self.id, rec["step"], time.time(), to_jsonable(rec))
        mon.window.to_csv(self.svc.monitor_dir(self.id) / "window.csv", index=False)
        state = {"monitor": mon.export_state(),
                 "runtime": {"mv_prev": self.mv_prev, "last_mv": to_jsonable(self.last_mv),
                             "perf_baseline": self.perf_baseline, "perf_degraded": self.perf_degraded,
                             "stale_active": self.stale_active,
                             "persisted_alert": self._persisted_alert}}
        db.save_state(self.id, to_jsonable(state), self.last_ingest_at)

    # ------------------------------------------------------------------ multivariate
    def _run_multivariate(self):
        cfg, mon = self.config, self.monitor
        every = cfg["multivariate_every"]
        if not every or not mon.ready or mon.step % every != 0:
            return
        res = domain_classifier_drift(self.reference, mon.window, features=self.feature_cols,
                                      medium=cfg["multivariate_medium"], high=cfg["multivariate_high"])
        if not np.isfinite(res["auc"]):
            return
        top = res["importances"]["Feature"].head(3).tolist()
        self.last_mv = {"auc": res["auc"], "auc_std": res["auc_std"], "severity": res["severity"],
                        "top_features": top, "step": mon.step}
        if mon.history:
            mon.history[-1].update({"mv_auc": res["auc"], "mv_severity": res["severity"], "mv_top": top})

        sev = res["severity"]
        if SEVERITY_RANK[sev] > SEVERITY_RANK[self.mv_prev]:
            mon.add_alert("critical" if sev == "High" else "warning", "multivariate",
                          f"Multivariate drift ({sev}): a classifier can tell current data from the "
                          f"reference (AUC {res['auc']:.2f}). Top contributors: {', '.join(top)}",
                          kind="multivariate")
        elif SEVERITY_RANK[sev] < SEVERITY_RANK[self.mv_prev] and sev == "Low":
            mon.add_alert("resolved", "multivariate",
                          f"Multivariate drift cleared (AUC {res['auc']:.2f})", kind="multivariate")
        self.mv_prev = sev

    # ------------------------------------------------------------------ performance
    def _update_performance(self):
        cfg, db = self.config, self.svc.db
        if not cfg["prediction_column"]:
            return None
        total = db.labeled_count(self.id)
        if total < 30:
            return None
        y_true, y_pred = db.labeled_recent(self.id, cfg["performance_window"])
        task = cfg["task"]
        try:
            metrics = compute_performance(task, y_true, y_pred)
        except ValueError as exc:
            raise ServiceError(f"Could not compute {task} metrics from labels: {exc}", 422)
        db.save_performance(self.id, len(y_true), metrics)

        if self.perf_baseline is None and total >= cfg["performance_baseline_n"]:
            bt, bp = db.labeled_first(self.id, cfg["performance_baseline_n"])
            self.perf_baseline = compute_performance(task, bt, bp)

        if self.perf_baseline:
            tol = cfg["performance_tolerance"]
            degraded, change = degradation(task, self.perf_baseline, metrics, tol)
            metric = PRIMARY[task][0]
            if degraded and not self.perf_degraded:
                self.monitor.add_alert(
                    "critical" if change > 2 * tol else "warning", "model performance",
                    f"Model {metric} degraded {change:.0%} vs baseline "
                    f"({self.perf_baseline[metric]:.3f} → {metrics[metric]:.3f})", kind="performance")
            elif not degraded and self.perf_degraded:
                self.monitor.add_alert("resolved", "model performance",
                                       f"Model {metric} recovered ({metrics[metric]:.3f})",
                                       kind="performance")
            self.perf_degraded = degraded
        return {"metrics": metrics, "baseline": self.perf_baseline, "n": len(y_true)}

    # ------------------------------------------------------------------ public operations
    def ingest(self, rows):
        if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
            raise ServiceError("'rows' must be a non-empty list of objects", 422)
        if len(rows) > MAX_INGEST_ROWS:
            raise ServiceError(f"At most {MAX_INGEST_ROWS} rows per request", 413)
        df = pd.DataFrame(rows)
        cfg = self.config
        id_col, label_col, pred_col = cfg["id_column"], cfg["label_column"], cfg["prediction_column"]

        with self.lock:
            batch = self._coerce(df)
            had_labels = False
            if pred_col and id_col in df.columns and pred_col in df.columns:
                labels = [None] * len(df)
                if label_col and label_col in df.columns:
                    labels = [None if (v is None or (isinstance(v, float) and math.isnan(v))) else v
                              for v in df[label_col].tolist()]
                    had_labels = any(v is not None for v in labels)
                self.svc.db.save_predictions(
                    self.id, list(zip(df[id_col].astype(str), df[pred_col].tolist(), labels)))

            before = self.monitor.alerts[-1]["id"] if self.monitor.alerts else 0
            self.last_ingest_at = time.time()
            if self.stale_active:
                self.stale_active = False
                self.monitor.add_alert("resolved", "data feed", "Data feed recovered", kind="stale")
            self.monitor.ingest(batch)
            self._run_multivariate()
            perf = self._update_performance() if had_labels else None
            new = [a for a in self._flush_alerts() if a["id"] > before]
            self._persist()
            return self._summary(new, perf)

    def apply_labels(self, pairs):
        with self.lock:
            updated = self.svc.db.set_labels(self.id, pairs)
            perf = self._update_performance() if updated else None
            new = self._flush_alerts()
            self._persist()
            return {"updated": updated, "unknown_ids": len(pairs) - updated,
                    "performance": perf, "new_alerts": [self._alert_view(a) for a in new]}

    def check_stale(self, now=None):
        now = now or time.time()
        stale_after = self.config["stale_after_sec"]
        with self.lock:
            if (stale_after and self.last_ingest_at and not self.stale_active
                    and now - self.last_ingest_at > stale_after):
                self.stale_active = True
                minutes = (now - self.last_ingest_at) / 60
                self.monitor.add_alert("warning", "data feed",
                                       f"No data received for {minutes:.1f} min", kind="stale")
                self._flush_alerts()
                self._persist()
                return True
        return False

    # ------------------------------------------------------------------ views
    @staticmethod
    def _alert_view(a):
        return {"id": a["id"], "level": a["level"], "kind": a["kind"], "feature": a["feature"],
                "message": a["message"], "psi": a["psi"], "step": a["step"],
                "ts": a["time"].timestamp()}

    def _latest_scored(self):
        for rec in reversed(self.monitor.history):
            if rec.get("stability") is not None:
                return rec
        return None

    def _summary(self, new_alerts, perf=None):
        rec = self._latest_scored()
        return to_jsonable({
            "step": self.monitor.step, "ready": self.monitor.ready,
            "rows_in_window": len(self.monitor.window),
            "stability": rec["stability"] if rec else None,
            "worst_feature": rec["worst_feature"] if rec else None,
            "worst_psi": rec["worst_psi"] if rec else None,
            "new_alerts": [self._alert_view(a) for a in new_alerts],
            "multivariate": self.last_mv, "performance": perf,
        })

    def status(self):
        rec = self._latest_scored()
        perf = self.svc.db.get_performance(self.id, 1)
        results = self.monitor.latest
        return to_jsonable({
            "id": self.id, "name": self.name, "config": self.config,
            "step": self.monitor.step, "rows_seen": self.monitor.rows_seen, "ready": self.monitor.ready,
            "stability": rec["stability"] if rec else None,
            "worst_feature": rec["worst_feature"] if rec else None,
            "worst_psi": rec["worst_psi"] if rec else None,
            "features": ([{"feature": r["Feature"], "psi": r["PSI"], "severity": r["Severity"]}
                          for _, r in results.iterrows()] if results is not None else []),
            "multivariate": self.last_mv,
            "performance": perf[-1] if perf else None, "performance_baseline": self.perf_baseline,
            "last_ingest_at": self.last_ingest_at, "stale": self.stale_active,
            "alerts_total": len(self.svc.db.get_alerts(self.id, 0, 100000)),
            "columns": self.columns, "prediction_column": self.config["prediction_column"],
        })


class MonitorService:
    def __init__(self, data_dir, notifier_kwargs=None):
        self.data_dir = Path(data_dir)
        (self.data_dir / "monitors").mkdir(parents=True, exist_ok=True)
        self.db = Database(self.data_dir / "driftwatch.db")
        self.notifier = Notifier(on_delivered=self.db.mark_delivered, **(notifier_kwargs or {}))
        self.monitors = {}
        self._lock = threading.RLock()

    def monitor_dir(self, monitor_id):
        path = self.data_dir / "monitors" / monitor_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    # ---- lifecycle -----------------------------------------------------------------
    def start(self):
        self.notifier.start()
        self.load_all()

    def stop(self):
        self.notifier.stop()
        self.db.close()

    def load_all(self):
        for row in self.db.list_monitors():
            try:
                self._load(row)
            except Exception as exc:  # one broken monitor must not stop the service
                print(f"[driftwatch] could not restore monitor {row['id']}: {exc}")

    def _load(self, row):
        mid = row["id"]
        config = json.loads(row["config"])
        reference = pd.read_csv(self.monitor_dir(mid) / "reference.csv")
        rt = MonitorRuntime(mid, row["name"], config, reference, self)
        state = json.loads(row["state"] or "{}")
        window_path = self.monitor_dir(mid) / "window.csv"
        window = pd.read_csv(window_path) if window_path.exists() else rt.reference.iloc[0:0]
        history = self.db.get_history(mid, 400)
        for rec in history:
            rec["time"] = datetime.fromisoformat(rec["time"])
        alerts = [{"id": a["id"], "time": datetime.fromtimestamp(a["ts"]), "step": a["step"],
                   "level": a["level"], "feature": a["feature"], "message": a["message"],
                   "psi": a["psi"], "kind": a["kind"]}
                  for a in self.db.get_alerts(mid, 0, 100000)][-200:]
        if state:
            rt.monitor.restore_state(state.get("monitor", {}), window, history, alerts)
            r = state.get("runtime", {})
            rt.mv_prev = r.get("mv_prev", "Low")
            rt.last_mv = r.get("last_mv")
            rt.perf_baseline = r.get("perf_baseline")
            rt.perf_degraded = r.get("perf_degraded", False)
            rt.stale_active = r.get("stale_active", False)
            rt._persisted_alert = r.get("persisted_alert", 0)
        rt.last_ingest_at = row["last_ingest_at"]
        self.monitors[mid] = rt

    # ---- operations ----------------------------------------------------------------
    def create_monitor(self, name, reference, user_config):
        if not name or not isinstance(name, str):
            raise ServiceError("'name' is required", 422)
        config = validate_config(user_config or {})
        if reference is None or reference.empty:
            raise ServiceError("Reference data is empty", 422)
        if len(reference) > MAX_REFERENCE_ROWS:
            raise ServiceError(f"Reference data is limited to {MAX_REFERENCE_ROWS} rows", 413)
        if len(reference) < 100:
            raise ServiceError("Reference data needs at least 100 rows", 422)
        mid = uuid.uuid4().hex[:10]
        rt = MonitorRuntime(mid, name, config, reference, self)   # validates columns before saving
        reference.to_csv(self.monitor_dir(mid) / "reference.csv", index=False)
        self.db.create_monitor(mid, name, config)
        with self._lock:
            self.monitors[mid] = rt
        return rt

    def get(self, monitor_id):
        rt = self.monitors.get(monitor_id)
        if rt is None:
            raise ServiceError(f"Monitor '{monitor_id}' not found", 404)
        return rt

    def delete(self, monitor_id):
        self.get(monitor_id)
        with self._lock:
            self.monitors.pop(monitor_id, None)
        self.db.delete_monitor(monitor_id)
        shutil.rmtree(self.data_dir / "monitors" / monitor_id, ignore_errors=True)

    def summaries(self):
        out = []
        for rt in list(self.monitors.values()):
            s = rt.status()
            out.append({k: s[k] for k in ("id", "name", "step", "rows_seen", "ready", "stability",
                                          "worst_feature", "worst_psi", "last_ingest_at", "stale",
                                          "alerts_total")})
        return out

    def check_all_stale(self):
        return [rt.id for rt in list(self.monitors.values()) if rt.check_stale()]

    def history(self, monitor_id, limit):
        self.get(monitor_id)
        return self.db.get_history(monitor_id, limit)


def read_reference(payload):
    """Build a DataFrame from a request payload ('reference' rows or 'reference_csv' text)."""
    if payload.get("reference_csv"):
        try:
            return pd.read_csv(io.StringIO(payload["reference_csv"]))
        except Exception as exc:
            raise ServiceError(f"Could not parse reference_csv: {exc}", 422)
    rows = payload.get("reference")
    if isinstance(rows, list) and rows and all(isinstance(r, dict) for r in rows):
        return pd.DataFrame(rows)
    raise ServiceError("Provide 'reference' (list of row objects) or 'reference_csv' (CSV text)", 422)
