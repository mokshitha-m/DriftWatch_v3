# DriftWatch evaluation

* Seeds per configuration: **10** · batch size: **50** rows · drift starts at batch **30**
* PSI thresholds: Medium 0.1, High 0.25 · alerts counted: drift escalations (warning/critical)
* Data: synthetic streams from `stream_simulator.py` (same generator as the demo scenarios); the reference sample is re-drawn for every seed.

## 1. False alarms on stable data

Share of runs that raised at least one drift alert although nothing changed.

| window | runs | false_alarm_rate_pct | alerts_per_100_batches |
|---|---|---|---|
| 300 | 10 | 80 | 1.30 |
| 500 | 10 | 0 | 0 |
| 800 | 10 | 0 | 0 |

## 2. Detection of a sudden shift, by drift strength

Strength 1.0 equals the project's High-Drift scenario; 0.1 is a very small shift. Delay is measured in batches after the shift (1 batch = 50 rows).

| drift_strength | window | runs | detection_rate_pct | median_delay_batches | p90_delay_batches | pre_onset_false_alarm_pct |
|---|---|---|---|---|---|---|
| 0.10 | 300 | 10 | 100 | 5 | 10.30 | 40 |
| 0.10 | 500 | 10 | 90 | 9 | 20.40 | 0 |
| 0.10 | 800 | 10 | 90 | 21 | 30.80 | 0 |
| 0.25 | 300 | 10 | 100 | 1 | 2 | 40 |
| 0.25 | 500 | 10 | 100 | 3 | 4.10 | 0 |
| 0.25 | 800 | 10 | 100 | 6 | 8 | 0 |
| 0.50 | 300 | 10 | 100 | 0 | 1 | 40 |
| 0.50 | 500 | 10 | 100 | 1 | 2 | 0 |
| 0.50 | 800 | 10 | 100 | 3 | 4 | 0 |
| 1 | 300 | 10 | 100 | 0 | 0 | 40 |
| 1 | 500 | 10 | 100 | 0 | 1 | 0 |
| 1 | 800 | 10 | 100 | 1 | 1.10 | 0 |

## 3. Gradual drift (ramps from 0 to full strength over 40 batches)

*Strength at first alert* is how far the drift had progressed when the monitor first warned. The **trend alert** forecasts reaching *High* drift, so its lead time is measured against the first High escalation (positive = the forecast fired earlier). Delays are in batches.

| window | runs | detection_rate_pct | median_delay_to_first_alert | median_strength_at_first_alert | median_delay_to_High | trend_alert_before_High_pct | median_trend_lead_batches |
|---|---|---|---|---|---|---|---|
| 300 | 10 | 100 | 6 | 0.15 | 10 | 90 | 3 |
| 500 | 10 | 100 | 9 | 0.23 | 13 | 80 | 2 |
| 800 | 10 | 100 | 12.50 | 0.31 | 16 | 100 | 2.50 |

## How to read this

* With 10 seeds per configuration, a rate of 0% means 'none observed', not 'impossible'. Use `--seeds 30` or more for tighter estimates.
* Smaller windows react faster but have a higher PSI noise floor, so expect more false alarms.
* Results describe synthetic data with known drift; real data adds seasonality and noise, so re-run with thresholds tuned on your own history.
