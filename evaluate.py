"""
Evaluate DriftWatch: false-alarm rate and detection speed across many random seeds.

    python evaluate.py --seeds 30            # full run (a few minutes)
    python evaluate.py --seeds 5 --quick     # smoke run

Writes results/evaluation_trials.csv and results/evaluation_summary.md
"""

import argparse
import itertools
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from monitor import DriftMonitor
from stream_simulator import StreamSimulator, strength_at

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
BATCH = 50
ONSET = 30


def strength(kind, level, step):
    if kind == "Stable":
        return 0.0
    if kind == "Constant shift":                       # step change to a fixed drift level
        return level if step >= ONSET else 0.0
    return strength_at("Gradual drift", step, onset=ONSET, ramp=40)


def run_trial(job):
    kind, level, window, seed, steps, psi_medium, psi_high = job
    reference = StreamSimulator(10_000 + seed).next_batch(1000, 0.0)
    mon = DriftMonitor(reference, window, min_rows=min(300, window),
                       psi_medium=psi_medium, psi_high=psi_high)
    sim = StreamSimulator(seed)
    for step in range(1, steps + 1):
        s = strength(kind, level, step)
        mon.ingest(sim.next_batch(BATCH, s), s)

    hits = [a for a in mon.alerts if a["kind"] == "drift" and a["level"] in ("warning", "critical")]
    trend = [a for a in mon.alerts if a["kind"] == "trend"]
    row = {"kind": kind, "level": level, "window": window, "seed": seed, "steps": steps,
           "alerts_total": len(hits)}
    if kind == "Stable":
        row.update(false_alarm=bool(hits), alerts_per_100_batches=100 * len(hits) / steps)
    else:
        pre = [a for a in hits if a["step"] < ONSET]
        post = [a for a in hits if a["step"] >= ONSET]
        row.update(false_alarm_pre_onset=bool(pre), detected=bool(post))
        if post:
            first = min(a["step"] for a in post)
            hist = {h["step"]: h for h in mon.history}
            row.update(delay_batches=first - ONSET, delay_rows=(first - ONSET) * BATCH,
                       strength_at_detection=float(hist[first]["injected_strength"]))
        high = [a for a in post if a["level"] == "critical"]
        first_trend = [a["step"] for a in trend if a["step"] >= ONSET]
        if high:
            row["first_high_delay_batches"] = min(a["step"] for a in high) - ONSET
        if high and first_trend:
            # positive = the trend alert fired before the first High escalation
            row["trend_lead_before_high_batches"] = min(a["step"] for a in high) - min(first_trend)
        row["trend_alert_fired"] = bool(first_trend)
    return row


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else (f"{v:g}" if isinstance(v, float) and float(v).is_integer()
                                              else f"{v:.2f}" if isinstance(v, float) else str(v))
                                       for v in r) + " |")
    return "\n".join(lines)


def summarize(trials, seeds, psi_medium, psi_high):
    out = ["# DriftWatch evaluation", "",
           f"* Seeds per configuration: **{seeds}** · batch size: **{BATCH}** rows · drift starts at batch **{ONSET}**",
           f"* PSI thresholds: Medium {psi_medium:g}, High {psi_high:g} · alerts counted: drift escalations "
           "(warning/critical)",
           "* Data: synthetic streams from `stream_simulator.py` (same generator as the demo scenarios); "
           "the reference sample is re-drawn for every seed.", ""]

    stable = trials[trials["kind"] == "Stable"]
    if len(stable):
        g = stable.groupby("window").agg(runs=("seed", "count"),
                                         false_alarm_rate_pct=("false_alarm", lambda x: 100 * x.mean()),
                                         alerts_per_100_batches=("alerts_per_100_batches", "mean")).reset_index()
        out += ["## 1. False alarms on stable data", "",
                "Share of runs that raised at least one drift alert although nothing changed.", "", md_table(g), ""]

    const = trials[trials["kind"] == "Constant shift"]
    if len(const):
        g = const.groupby(["level", "window"]).agg(
            runs=("seed", "count"), detection_rate_pct=("detected", lambda x: 100 * x.mean()),
            median_delay_batches=("delay_batches", "median"),
            p90_delay_batches=("delay_batches", lambda x: x.quantile(0.9)),
            pre_onset_false_alarm_pct=("false_alarm_pre_onset", lambda x: 100 * x.mean())).reset_index()
        g = g.rename(columns={"level": "drift_strength"})
        out += ["## 2. Detection of a sudden shift, by drift strength", "",
                "Strength 1.0 equals the project's High-Drift scenario; 0.1 is a very small shift. "
                "Delay is measured in batches after the shift (1 batch = 50 rows).", "", md_table(g), ""]

    grad = trials[trials["kind"] == "Gradual drift"]
    if len(grad):
        def led(x):
            x = x.dropna()
            return 100 * (x > 0).sum() / max(len(x), 1) if len(x) else float("nan")
        g = grad.groupby("window").agg(
            runs=("seed", "count"), detection_rate_pct=("detected", lambda x: 100 * x.mean()),
            median_delay_to_first_alert=("delay_batches", "median"),
            median_strength_at_first_alert=("strength_at_detection", "median"),
            median_delay_to_High=("first_high_delay_batches", "median"),
            trend_alert_before_High_pct=("trend_lead_before_high_batches", led),
            median_trend_lead_batches=("trend_lead_before_high_batches", "median")).reset_index()
        out += ["## 3. Gradual drift (ramps from 0 to full strength over 40 batches)", "",
                "*Strength at first alert* is how far the drift had progressed when the monitor first warned. "
                "The **trend alert** forecasts reaching *High* drift, so its lead time is measured against the "
                "first High escalation (positive = the forecast fired earlier). Delays are in batches.", "",
                md_table(g), ""]

    out += ["## How to read this", "",
            f"* With {seeds} seeds per configuration, a rate of 0% means 'none observed', not 'impossible'. "
            "Use `--seeds 30` or more for tighter estimates.",
            "* Smaller windows react faster but have a higher PSI noise floor, so expect more false alarms.",
            "* Results describe synthetic data with known drift; real data adds seasonality and noise, so "
            "re-run with thresholds tuned on your own history.", ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--psi-medium", type=float, default=0.10)
    ap.add_argument("--psi-high", type=float, default=0.25)
    ap.add_argument("--quick", action="store_true", help="fewer configurations")
    ap.add_argument("--resume", action="store_true", help="continue a previous run (skips finished trials)")
    ap.add_argument("--budget", type=float, default=0, help="stop after this many seconds (use with --resume)")
    args = ap.parse_args()

    windows = [500] if args.quick else [300, 500, 800]
    levels = [0.25, 1.0] if args.quick else [0.1, 0.25, 0.5, 1.0]
    jobs = []
    for seed, w in itertools.product(range(args.seeds), windows):
        jobs.append(("Stable", 0.0, w, seed, 100, args.psi_medium, args.psi_high))
        jobs.append(("Gradual drift", 1.0, w, seed, 100, args.psi_medium, args.psi_high))
        for lvl in levels:
            jobs.append(("Constant shift", lvl, w, seed, 70, args.psi_medium, args.psi_high))

    trials_path = os.path.join(RESULTS, "evaluation_trials.csv")
    os.makedirs(RESULTS, exist_ok=True)
    rows, done = [], set()
    if args.resume and os.path.exists(trials_path):
        rows = pd.read_csv(trials_path).to_dict("records")
        done = {(r["kind"], float(r["level"]), int(r["window"]), int(r["seed"])) for r in rows}
    todo = [j for j in jobs if (j[0], float(j[1]), j[2], j[3]) not in done]
    print(f"{len(jobs)} trials planned, {len(done)} already done, running {len(todo)} "
          f"on {args.workers} worker(s)...", flush=True)

    start = time.time()
    interrupted = False
    with Pool(args.workers) as pool:
        for n, row in enumerate(pool.imap_unordered(run_trial, todo, chunksize=1), 1):
            rows.append(row)
            if n % 5 == 0:
                pd.DataFrame(rows).to_csv(trials_path, index=False)
            if args.budget and time.time() - start > args.budget:
                interrupted = True
                pool.terminate()
                break
    trials = pd.DataFrame(rows)
    trials.to_csv(trials_path, index=False)

    if interrupted:
        print(f"Time budget reached: {len(trials)}/{len(jobs)} trials saved. "
              "Re-run with --resume to continue.")
        return
    report = summarize(trials, args.seeds, args.psi_medium, args.psi_high)
    with open(os.path.join(RESULTS, "evaluation_summary.md"), "w", encoding="utf-8") as fh:
        fh.write(report)
    print(report)
    print(f"\nDone in {time.time() - start:.0f}s -> results/evaluation_summary.md")


if __name__ == "__main__":
    main()
