# DriftWatch v3 – Data Drift Monitoring with an Always-On Service

DriftWatch compares incoming data with a trusted reference, measures *how much* each feature (and the data as a
whole) has shifted, tracks what that does to a model's performance, and alerts you — through a dashboard and
through webhooks — even when no browser is open.

```
 your apps ──POST /ingest──►  DriftWatch service  ──► SQLite (history, alerts, labels)
 (any language)               (python -m server)  ──► Slack / webhook alerts
                                   ▲  ▲
                    dashboard ─────┘  └───── background heartbeat (stale-feed alerts)
                  (streamlit run app.py)
```

## What's in v3

| Capability | Details |
|---|---|
| **Monitoring service** | Starlette HTTP API + SQLite. Runs independently of the dashboard; state survives restarts. |
| **Ingest API** | `POST /monitors/{id}/ingest` with JSON rows from any system. API-key auth via `DRIFTWATCH_API_KEY`. |
| **Multivariate drift** | Domain-classifier test (cross-validated AUC, ≈0.5 = no drift) catches *relationship* changes that per-feature tests miss. |
| **Prediction drift & performance** | Monitor the model's output column; send true labels later and track accuracy / F1 (or MAE / RMSE) against a learned baseline. |
| **Alerts** | Escalation / recovery, PSI trend early-warning, missing values, multivariate drift, performance drop, **stale data feed**. Slack-compatible or JSON webhooks with retries, cooldown, level filter. |
| **Dashboard** | v2.1 app plus a **Monitors** page that live-refreshes from the service. |
| **Evidence** | 35 automated tests and an evaluation harness (false-alarm rate, detection delay) — see `results/evaluation_summary.md`. |

Everything from v2 is kept (Live Monitor, Batch Analysis, Feature Explorer, Data Quality, Alert Center, Settings).

## Quick start (Windows PowerShell, virtual environment active)

```powershell
pip install -r requirements.txt

# Terminal 1 – the always-on service
python -m server --port 8000

# Terminal 2 – the dashboard
python -m streamlit run app.py

# Terminal 3 – optional: stream demo traffic with a real model into a new monitor
python scripts/send_demo_traffic.py --batches 80 --interval 0.5
```
Or run `./start_all.ps1` to start the service and dashboard together.
Open **Monitors** in the dashboard — or create a monitor there and use **Send demo traffic**.

Service options: `--host`, `--port`, `--data-dir` (default `./data`). Set `DRIFTWATCH_API_KEY` to require
an `X-API-Key` header on every endpoint except `/health`.

## Sending your own data

```python
import requests
base, mid = "http://127.0.0.1:8000", "<monitor id>"

# create once (reference = your healthy baseline data)
requests.post(f"{base}/monitors", json={
    "name": "Churn model", "reference": reference_rows,        # or "reference_csv": "<csv text>"
    "config": {"prediction_column": "prediction", "webhook_url": "https://hooks.slack.com/..."}})

# every batch (include an "_id" and the prediction column to enable late labels)
requests.post(f"{base}/monitors/{mid}/ingest", json={"rows": rows})

# later, when the true outcomes are known
requests.post(f"{base}/monitors/{mid}/labels", json={"labels": [{"id": "row-1", "label": 1}]})
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, version, notification counters |
| `POST /monitors` · `GET /monitors` · `GET/DELETE /monitors/{id}` | manage monitors |
| `POST /monitors/{id}/ingest` | rows in → drift result and new alerts out |
| `POST /monitors/{id}/labels` | delayed ground truth → performance tracking |
| `GET /monitors/{id}/history · /alerts · /performance` | stored results |
| `POST /monitors/{id}/test-alert` | send a test notification to the webhook |

Monitor `config` keys (all optional): `window_size`, `min_rows`, `psi_medium`, `psi_high`, `alpha`,
`missing_threshold_pct`, `trend_alerts`, `id_column`, `prediction_column`, `label_column`, `task`
(`classification`/`regression`), `multivariate_every`, `multivariate_medium/high`, `performance_window`,
`performance_baseline_n`, `performance_tolerance`, `webhook_url`, `webhook_format` (`slack`/`json`),
`webhook_min_level`, `notify_resolved`, `alert_cooldown_sec`, `stale_after_sec`.

## Tests and evaluation

```powershell
python -m unittest discover -s tests -t .       # 35 tests, ~1 min (boots the real service)
python evaluate.py --seeds 30                   # false-alarm rate + detection delay, a few minutes
python evaluate.py --seeds 30 --resume --budget 240   # run in chunks if you prefer
```
`evaluate.py` writes `results/evaluation_trials.csv` and `results/evaluation_summary.md`. The shipped summary
was produced with 10 seeds on synthetic data; use 30+ for your report.

## Project structure

```text
app.py                 dashboard (Streamlit multi-page app)
server/                monitoring service: api.py, service.py, db.py, notifiers.py, __main__.py
client.py              Python client for the service
drift_detection.py     KS / Chi-square / PSI / JS / Holm / stability score / trend forecast
multivariate.py        domain-classifier drift and correlation shift
performance.py         classification / regression metrics and degradation check
monitor.py             rolling-window monitor and alert rules (shared by dashboard and service)
demo_traffic.py        demo model + drifting traffic with delayed labels
evaluate.py            evaluation harness
tests/                 unit and integration tests
scripts/               send_demo_traffic.py
datasets/ · assets/ · results/ · data/ (service storage)
```

## Design notes and limitations

* **Why a separate service?** Streamlit re-runs a script per user session; it cannot receive data from other
  systems, keep state when the browser closes, or run background checks. The service does those jobs and the
  dashboard becomes a client.
* **Starlette, not FastAPI**: Starlette and Uvicorn already ship with Streamlit, so there are no new heavy
  dependencies. The API is small enough that the difference is only auto-generated docs.
* **Single node.** One process, SQLite with a lock, reference/window files on local disk. Fine for tens of
  monitors; for scale use PostgreSQL and a queue (see ROADMAP).
* **Webhooks are server-side requests to a URL you supply.** Keep the service private or set an API key; do not
  expose it to untrusted users (server-side request forgery).
* **Multivariate AUC bands (0.60 / 0.70) are heuristics**, like the PSI thresholds. Tune them on your own data.
* **Performance tracking assumes labels can be matched by `_id`.** The baseline is learned from the first
  `performance_baseline_n` labelled rows, so a model already degraded when labels first arrive is not flagged.
* **Evaluation uses synthetic drift.** Real data adds seasonality and noise; tune thresholds accordingly.
* Email alerts are not implemented yet (webhooks only).
