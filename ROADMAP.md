# DriftWatch – Roadmap

## Done in v3
* Always-on monitoring service (Starlette + SQLite), ingest API, API-key auth, restart recovery
* Webhook alerts (Slack-compatible / JSON) with retries, cooldown and level filter; stale-feed heartbeat
* Multivariate drift (domain classifier, correlation shift)
* Prediction drift and late-label performance tracking with a learned baseline
* Unit + integration tests (35) and an evaluation harness (false-alarm rate, detection delay)

## Next (highest value first)
| Idea | Effort |
|---|---|
| Email alerts (SMTP) and alert acknowledgement/snooze stored in the service | S–M |
| Dashboard: multivariate "why" panel (correlation shift + top contributors) and per-monitor alert filters | S |
| Threshold calibration: suggest PSI thresholds from a monitor's own stable history | M |
| Docker image + docker-compose (service + dashboard) and GitHub Actions CI | S |
| PostgreSQL backend and a job queue for many monitors | M–L |
| Prometheus `/metrics` endpoint so Grafana can chart and alert on DriftWatch | S–M |
| Sequential detectors (ADWIN, Page–Hinkley) as an alternative to windowed PSI | M |
| Seasonality-aware baselines (compare with the same weekday/hour) | L |
| Per-user accounts and roles; React front end if the dashboard outgrows Streamlit | L |

## Earlier ideas still open
* Schema drift checks (new columns/categories, type changes)
* Explainability: example rows from the drifted region, LLM-written incident summaries
* Retraining recommendation when drift and performance drop co-occur
