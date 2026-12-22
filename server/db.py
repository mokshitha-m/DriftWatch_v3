"""SQLite persistence (stdlib only). One connection guarded by a lock; fine for a single-node service."""

import json
import sqlite3
import threading
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS monitors(
    id TEXT PRIMARY KEY, name TEXT NOT NULL, config TEXT NOT NULL, state TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL, last_ingest_at REAL
);
CREATE TABLE IF NOT EXISTS history(
    monitor_id TEXT NOT NULL, step INTEGER NOT NULL, ts REAL NOT NULL, record TEXT NOT NULL,
    PRIMARY KEY(monitor_id, step)
);
CREATE TABLE IF NOT EXISTS alerts(
    monitor_id TEXT NOT NULL, seq INTEGER NOT NULL, ts REAL NOT NULL, level TEXT NOT NULL,
    kind TEXT NOT NULL, feature TEXT, message TEXT NOT NULL, psi REAL, step INTEGER,
    delivered INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(monitor_id, seq)
);
CREATE TABLE IF NOT EXISTS predictions(
    monitor_id TEXT NOT NULL, row_id TEXT NOT NULL, ts REAL NOT NULL, prediction TEXT, label TEXT,
    labeled_at REAL, PRIMARY KEY(monitor_id, row_id)
);
CREATE INDEX IF NOT EXISTS idx_pred_labeled ON predictions(monitor_id, labeled_at);
CREATE TABLE IF NOT EXISTS performance(
    monitor_id TEXT NOT NULL, ts REAL NOT NULL, n INTEGER NOT NULL, metrics TEXT NOT NULL
);
"""


class Database:
    def __init__(self, path):
        self.path = str(path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self):
        with self._lock:
            self._conn.close()

    def _exec(self, sql, params=()):
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur

    def _query(self, sql, params=()):
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    # ---- monitors --------------------------------------------------------
    def create_monitor(self, monitor_id, name, config):
        self._exec("INSERT INTO monitors(id,name,config,created_at) VALUES(?,?,?,?)",
                   (monitor_id, name, json.dumps(config), time.time()))

    def list_monitors(self):
        return self._query("SELECT * FROM monitors ORDER BY created_at")

    def get_monitor(self, monitor_id):
        rows = self._query("SELECT * FROM monitors WHERE id=?", (monitor_id,))
        return rows[0] if rows else None

    def save_state(self, monitor_id, state, last_ingest_at):
        self._exec("UPDATE monitors SET state=?, last_ingest_at=? WHERE id=?",
                   (json.dumps(state), last_ingest_at, monitor_id))

    def delete_monitor(self, monitor_id):
        with self._lock:
            for table in ("history", "alerts", "predictions", "performance"):
                self._conn.execute(f"DELETE FROM {table} WHERE monitor_id=?", (monitor_id,))
            self._conn.execute("DELETE FROM monitors WHERE id=?", (monitor_id,))
            self._conn.commit()

    # ---- history ---------------------------------------------------------
    def save_history(self, monitor_id, step, ts, record):
        self._exec("INSERT OR REPLACE INTO history(monitor_id,step,ts,record) VALUES(?,?,?,?)",
                   (monitor_id, step, ts, json.dumps(record, default=str)))

    def get_history(self, monitor_id, limit=400):
        rows = self._query("SELECT record FROM history WHERE monitor_id=? ORDER BY step DESC LIMIT ?",
                           (monitor_id, limit))
        return [json.loads(r["record"]) for r in reversed(rows)]

    # ---- alerts ----------------------------------------------------------
    def save_alert(self, monitor_id, alert):
        self._exec(
            "INSERT OR IGNORE INTO alerts(monitor_id,seq,ts,level,kind,feature,message,psi,step) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (monitor_id, alert["id"], alert["ts"], alert["level"], alert["kind"], alert["feature"],
             alert["message"], alert["psi"], alert["step"]))

    def mark_delivered(self, monitor_id, seq):
        self._exec("UPDATE alerts SET delivered=1 WHERE monitor_id=? AND seq=?", (monitor_id, seq))

    def get_alerts(self, monitor_id, since_id=0, limit=200):
        return self._query(
            "SELECT seq AS id, ts, level, kind, feature, message, psi, step, delivered FROM alerts "
            "WHERE monitor_id=? AND seq>? ORDER BY seq LIMIT ?", (monitor_id, since_id, limit))

    # ---- predictions / labels ---------------------------------------------
    def save_predictions(self, monitor_id, items):
        """items: [(row_id, prediction, label_or_None)] — keeps an existing label if present."""
        now = time.time()
        with self._lock:
            for row_id, pred, label in items:
                self._conn.execute(
                    "INSERT INTO predictions(monitor_id,row_id,ts,prediction,label,labeled_at) "
                    "VALUES(?,?,?,?,?,?) ON CONFLICT(monitor_id,row_id) DO UPDATE SET "
                    "prediction=excluded.prediction",
                    (monitor_id, str(row_id), now, None if pred is None else str(pred),
                     None if label is None else str(label), now if label is not None else None))
            self._conn.commit()

    def set_labels(self, monitor_id, pairs):
        """pairs: [(row_id, label)] -> number of known predictions that received a label."""
        now = time.time()
        updated = 0
        with self._lock:
            for row_id, label in pairs:
                cur = self._conn.execute(
                    "UPDATE predictions SET label=?, labeled_at=? WHERE monitor_id=? AND row_id=?",
                    (str(label), now, monitor_id, str(row_id)))
                updated += cur.rowcount
            self._conn.commit()
        return updated

    def labeled_recent(self, monitor_id, limit):
        rows = self._query(
            "SELECT label, prediction FROM predictions WHERE monitor_id=? AND label IS NOT NULL "
            "AND prediction IS NOT NULL ORDER BY labeled_at DESC, rowid DESC LIMIT ?", (monitor_id, limit))
        return [r["label"] for r in rows], [r["prediction"] for r in rows]

    def labeled_count(self, monitor_id):
        return self._query("SELECT COUNT(*) AS n FROM predictions WHERE monitor_id=? AND label IS NOT NULL",
                           (monitor_id,))[0]["n"]

    def labeled_first(self, monitor_id, limit):
        rows = self._query(
            "SELECT label, prediction FROM predictions WHERE monitor_id=? AND label IS NOT NULL "
            "AND prediction IS NOT NULL ORDER BY labeled_at ASC, rowid ASC LIMIT ?", (monitor_id, limit))
        return [r["label"] for r in rows], [r["prediction"] for r in rows]

    def save_performance(self, monitor_id, n, metrics):
        self._exec("INSERT INTO performance(monitor_id,ts,n,metrics) VALUES(?,?,?,?)",
                   (monitor_id, time.time(), n, json.dumps(metrics)))

    def get_performance(self, monitor_id, limit=200):
        rows = self._query("SELECT ts, n, metrics FROM performance WHERE monitor_id=? "
                           "ORDER BY ts DESC LIMIT ?", (monitor_id, limit))
        return [{"ts": r["ts"], "n": r["n"], **json.loads(r["metrics"])} for r in reversed(rows)]
