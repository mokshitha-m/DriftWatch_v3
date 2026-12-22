import functools
import os
import time
from datetime import datetime

import pandas as pd
import streamlit as st
from pathlib import Path

import charts
import ui_theme as ui
from client import DriftWatchClient, DriftWatchError
from demo_traffic import FEATURES as DEMO_FEATURES
from demo_traffic import DemoTraffic, demo_config, run_demo
from data_validation import validate_datasets
from drift_detection import detect_drift, psi_breakdown, stability_score
from monitor import DriftMonitor
from reporting import build_report_html, summarize
from settings import DEFAULTS as SETTING_DEFAULTS
from settings import load_settings, save_settings, validate_settings
from stream_simulator import PATTERNS, ReplaySource, StreamSimulator, strength_at

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
BASE = Path(__file__).parent
ASSETS = BASE / "assets"
SCENARIO_DIR = BASE / "datasets" / "scenarios"
VERSION = "v3.0"

st.set_page_config(page_title="DriftWatch", page_icon="📊", layout="wide")
ui.inject_css()
st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "icon.svg"), size="large")

SCENARIOS = {
    "No Drift": "no_drift.csv",
    "Low Drift": "low_drift.csv",
    "Medium Drift": "medium_drift.csv",
    "High Drift": "high_drift.csv",
    "Numerical Drift": "numerical_drift.csv",
    "Categorical Drift": "categorical_drift.csv",
}

# ---- settings (persisted to settings.json) ---------------------------------
if "settings" not in st.session_state:
    st.session_state["settings"] = load_settings()
S = st.session_state["settings"]

# ---- widget defaults --------------------------------------------------------
# Streamlit forgets a widget's value when the widget isn't drawn on a page.
# Seeding defaults here (and re-assigning each run) keeps settings alive while
# the user visits other pages. Widgets below therefore take no `value=` argument.
_window_default = int(min(1000, max(200, round(S["default_window"] / 100) * 100)))
DEFAULTS = {
    "batch_mode": "Built-in scenarios", "batch_scenario": "No Drift",
    "live_source": "Simulated stream", "live_pattern": "Gradual drift",
    "live_manual": 0.0, "live_onset": 40, "live_ramp": 60, "live_batch": 50,
    "live_window": _window_default, "live_speed": 1.0, "live_missing": 0,
    "live_running": False,
}
for _key, _default in DEFAULTS.items():
    st.session_state[_key] = st.session_state.get(_key, _default)
for _key in ("explorer_feature", "live_feature", "mon_choice"):   # option lists vary, no default
    if _key in st.session_state:
        st.session_state[_key] = st.session_state[_key]

if st.session_state.get("flash"):
    st.toast(st.session_state.pop("flash"), icon="✅")


@st.cache_data(show_spinner=False)
def load_csv(path):
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def run_detection(reference, current, psi_medium, psi_high, alpha):
    return detect_drift(reference, current, psi_medium, psi_high, alpha)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def streaming_now():
    """Streaming only runs while the Live Monitor page is open."""
    return bool(st.session_state.get("live_running")) and st.session_state.get("_page") == "live"


def unread_alerts():
    mon = st.session_state.get("monitor")
    if mon is None:
        return 0, False
    ack = st.session_state.get("ack_id", 0)
    fresh = [a for a in mon.alerts if a["id"] > ack and a["level"] in ("critical", "warning")]
    return len(fresh), any(a["level"] == "critical" for a in fresh)


def header_chips():
    chips = []
    count, critical = unread_alerts()
    if count:
        chips.append(ui.pill("alert-bad" if critical else "alert-warn",
                             f"🔔 {count} unread alert{'s' if count != 1 else ''}"))
    elif st.session_state.get("monitor") is not None:
        chips.append(ui.pill("ok", "✓ All clear"))
    return "".join(chips)


def page_header(title, subtitle, crumb, chips=True):
    ui.hero(title, subtitle, header_chips() if chips else "", crumb)


def severity_counts(results):
    return (int((results["Severity"] == "High").sum()),
            int((results["Severity"] == "Medium").sum()),
            int((results["Severity"] == "Low").sum()))


def score_tone(score):
    return "good" if score >= 66.7 else "warn" if score >= 33.3 else "bad"


def latest_live_score(mon):
    if mon is None or mon.latest is None:
        return None
    hist = mon.history_df
    hist = hist[hist["stability"].notna()]
    return float(hist.iloc[-1]["stability"]) if len(hist) else None


def launch_demo():
    st.session_state.update({
        "live_source": "Simulated stream", "live_pattern": "Gradual drift",
        "live_onset": 40, "live_ramp": 60, "live_running": True, "live_sig": None,
    })
    st.switch_page(PAGE_LIVE)


def batch_context():
    """Dataset picker + validation + detection. Returns a dict or None."""
    with st.expander("📂 Dataset selection", expanded=True):
        mode = st.radio(
            "Input method", ["Built-in scenarios", "Upload your own datasets"],
            horizontal=True, key="batch_mode",
        )
        if mode == "Built-in scenarios":
            name = st.selectbox("Drift scenario", list(SCENARIOS), key="batch_scenario")
            reference = load_csv(SCENARIO_DIR / "reference_1000.csv")
            current = load_csv(SCENARIO_DIR / SCENARIOS[name])
            label = f"Scenario: {name}"
        else:
            c1, c2 = st.columns(2)
            ref_file = c1.file_uploader("Reference dataset", type=["csv"], key="up_ref")
            cur_file = c2.file_uploader("Current dataset", type=["csv"], key="up_cur")
            try:
                if ref_file is not None:
                    st.session_state["_up_ref_df"] = pd.read_csv(ref_file)
                if cur_file is not None:
                    st.session_state["_up_cur_df"] = pd.read_csv(cur_file)
            except Exception as exc:
                st.error(f"Could not read the CSV: {exc}")
            reference = st.session_state.get("_up_ref_df")
            current = st.session_state.get("_up_cur_df")
            label = "Uploaded datasets"

    if reference is None or current is None:
        ui.empty_state("📂", "Add your two datasets to begin",
                       "Upload a reference CSV (your healthy baseline) and a current CSV "
                       "with the same columns, or switch to a built-in scenario.")
        return None

    validation = validate_datasets(reference, current)
    if not validation["valid"]:
        st.error("Dataset validation failed.")
        for err in validation["errors"]:
            st.error(err)
        return None

    results = run_detection(reference, current, S["psi_medium"], S["psi_high"], S["alpha"])
    if results.empty:
        st.warning("No features available for drift analysis.")
        return None

    high, medium, low = severity_counts(results)
    st.session_state["last_batch"] = {
        "label": label, "high": high, "medium": medium, "low": low,
        "score": stability_score(results, S["psi_medium"], S["psi_high"]),
    }
    return {"ref": reference, "cur": current, "label": label,
            "results": results, "validation": validation}


def safe(fn):
    """Run a page; show a readable error instead of crashing the app."""
    @functools.wraps(fn)
    def wrapper():
        try:
            fn()
        except Exception as exc:
            st.error(f"Something went wrong on this page: {exc}")
            st.exception(exc)
    return wrapper


# ---------------------------------------------------------------------------
# PAGE: Home
# ---------------------------------------------------------------------------
def page_home():
    page_header("Home", "Your data health at a glance", "Monitor")

    st.markdown(
        '<div class="banner"><h2>Catch silent data changes before they break your decisions</h2>'
        '<p>Models and reports are built on yesterday\'s data. When the data they see in production '
        'quietly changes — a new customer mix, a broken sensor, a pipeline bug — they keep running '
        'but become wrong. DriftWatch compares incoming data with a trusted baseline, measures how '
        'big the shift is, and alerts you early.</p></div>',
        unsafe_allow_html=True,
    )
    st.write("")
    b1, b2, b3, _ = st.columns([1.1, 1.1, 1.1, 3])
    if b1.button("▶ Launch live demo", type="primary"):
        launch_demo()
    b2.page_link(PAGE_BATCH, label="Analyze datasets", icon=":material/analytics:")
    b3.page_link(PAGE_SETTINGS, label="Tune thresholds", icon=":material/tune:")
    st.write("")

    # ---- snapshot cards ---------------------------------------------------
    mon = st.session_state.get("monitor")
    last = st.session_state.get("last_batch")
    score = latest_live_score(mon)
    count, critical = unread_alerts()

    if mon is None:
        live_card = ("Live monitor", "Not started", "launch the demo to see it work", "neutral")
    elif streaming_now():
        live_card = ("Live monitor", "Streaming", f"batch #{mon.step} · {mon.rows_seen:,} rows", "good")
    else:
        live_card = ("Live monitor", "Paused", "streaming runs while the Live Monitor page is open", "neutral")

    score_card = (("Live stability", f"{score:.0f}/100", "latest rolling-window score", score_tone(score))
                  if score is not None else ("Live stability", "—", "no live data yet", "neutral"))
    batch_card = (("Latest batch analysis", f"{last['high']} High · {last['medium']} Medium",
                   last["label"], "bad" if last["high"] else "warn" if last["medium"] else "good")
                  if last else ("Latest batch analysis", "—", "no dataset analysed yet", "neutral"))
    alert_card = ("Unread alerts", str(count),
                  "critical alerts present" if critical else "all caught up" if not count else "warnings to review",
                  "bad" if critical else "warn" if count else "good")
    ui.kpi_row([live_card, score_card, batch_card, alert_card])
    st.write("")

    c1, c2 = st.columns([2, 3])
    with c1.container(border=True):
        ui.section("Live stability")
        if score is not None:
            ui.show(charts.stability_gauge(score), key="home_gauge", height=230, legend=False)
            worst = mon.latest.loc[mon.latest["PSI"].idxmax()]
            st.caption(f"Most drifted feature: **{worst['Feature']}** (PSI {worst['PSI']:.3f})")
        else:
            ui.empty_state("📡", "No live data yet",
                           "Launch the demo to stream simulated data and watch drift get detected.")
    with c2.container(border=True):
        ui.section("Recent alerts")
        if mon is not None and mon.alerts:
            st.markdown(ui.alert_feed(mon.alerts, 5, st.session_state.get("ack_id", 0)),
                        unsafe_allow_html=True)
            st.page_link(PAGE_ALERTS, label="Open Alert Center", icon=":material/notifications:")
        else:
            ui.empty_state("🔔", "No alerts yet",
                           "Alerts appear here when a feature escalates, trends toward high drift, "
                           "or data quality drops.")

    st.write("")
    ui.section("How DriftWatch works")
    ui.pipeline()
    st.write("")

    ui.section("Get started in three steps")
    s1, s2, s3 = st.columns(3)
    s1.markdown(ui.step_card(1, "Watch it live", "Open Live Monitor, pick a drift pattern and switch on Live. "
                                                  "See how quickly the first alert fires."), unsafe_allow_html=True)
    s2.markdown(ui.step_card(2, "Analyze your data", "Upload a reference and a current CSV in Batch Analysis, "
                                                      "then dig into any feature in Feature Explorer."), unsafe_allow_html=True)
    s3.markdown(ui.step_card(3, "Make it yours", "Set your own PSI thresholds, significance level and alert "
                                                  "rules in Settings."), unsafe_allow_html=True)

    with st.expander("What is data drift, and why does it matter?"):
        st.markdown(
            """
**Data drift** means the data your system sees now no longer looks like the data it was built on.

- **Why it happens:** a changing customer mix, seasonality, a product or policy change, a broken sensor, a bug in an upstream pipeline.
- **Why it matters:** a model can keep producing confident outputs while quietly getting worse. Drift is an early, label-free warning — you often learn about it long before accuracy numbers arrive.
- **What DriftWatch measures:** *whether* the distribution changed (KS / Chi-square tests) and *how much* (PSI), per feature.
- **What it does not prove:** drift is a signal to investigate, not proof that a model is wrong.
            """
        )


# ---------------------------------------------------------------------------
# PAGE: Live Monitor
# ---------------------------------------------------------------------------
def live_controls():
    """Draw controls and (re)create the monitor when the setup changes."""
    with st.container(border=True):
        top = st.columns([1.4, 1, 1, 1])
        source = top[0].radio("Data source", ["Simulated stream", "Replay CSV"],
                              horizontal=True, key="live_source")
        top[1].slider("Batch size (rows / tick)", min_value=10, max_value=200, step=10, key="live_batch")
        top[2].slider("Rolling window (rows)", min_value=200, max_value=1000, step=100, key="live_window")
        top[3].slider("Refresh every (sec)", min_value=0.5, max_value=5.0, step=0.5, key="live_speed")

        if source == "Simulated stream":
            row = st.columns([1.4, 1, 1, 1])
            pattern = row[0].selectbox("Drift pattern", PATTERNS, key="live_pattern")
            if pattern in ("Sudden shift", "Gradual drift"):
                row[1].slider("Drift starts at batch #", min_value=10, max_value=150, key="live_onset")
            if pattern == "Gradual drift":
                row[2].slider("Ramp length (batches)", min_value=10, max_value=150, key="live_ramp")
            if pattern == "Manual (slider)":
                row[1].slider("Drift strength", min_value=0.0, max_value=1.0, step=0.05, key="live_manual")
            row[3].slider("Simulate missing values", min_value=0, max_value=30, step=5,
                          format="%d%%", key="live_missing")
        else:
            upload = st.file_uploader(
                "Current data to replay (CSV with the same columns as the reference)",
                type=["csv"], key="live_file")
            if upload is not None and st.session_state.get("_replay_name") != upload.name:
                st.session_state["_replay_df"] = pd.read_csv(upload)
                st.session_state["_replay_name"] = upload.name
            if st.session_state.get("_replay_df") is None:
                st.caption("No file yet — try datasets/scenarios/stream_demo.csv "
                           "(stable first, then drifting).")

        b1, b2, b3 = st.columns([1, 1, 4])
        b1.toggle("▶ Live", key="live_running")
        reset = b2.button("↺ Reset")
        window = st.session_state.get("live_window", 500)
        floor = 9 * (1 / 1000 + 1 / window)
        b3.caption(
            f"Smaller windows react faster but are noisier: with {window} rows, PSI on "
            f"perfectly stable data typically sits around {floor:.2f} (approx.). "
            f"Alert thresholds come from Settings (Medium {S['psi_medium']:g}, High {S['psi_high']:g})."
        )

    # ---- (re)create monitor if setup changed --------------------------------
    replay = source == "Replay CSV"
    sig = (source, int(window), st.session_state.get("_replay_name") if replay else None,
           S["psi_medium"], S["psi_high"], S["alpha"], S["min_rows"],
           S["missing_threshold_pct"], S["trend_alerts"])
    if reset:
        st.session_state["live_sig"] = None

    if st.session_state.get("live_sig") != sig or "monitor" not in st.session_state:
        reference = load_csv(SCENARIO_DIR / "reference_1000.csv")
        if replay:
            df = st.session_state.get("_replay_df")
            if df is None:
                st.session_state.pop("monitor", None)
                return None
            if set(df.columns) != set(reference.columns):
                st.error("Replay file columns must match: " + ", ".join(reference.columns))
                st.session_state.pop("monitor", None)
                return None
            st.session_state["live_src"] = ReplaySource(df[reference.columns])
        else:
            st.session_state["live_src"] = StreamSimulator(seed=42)
        st.session_state["monitor"] = DriftMonitor(
            reference, window_size=window, min_rows=min(S["min_rows"], window),
            psi_medium=S["psi_medium"], psi_high=S["psi_high"], alpha=S["alpha"],
            missing_threshold=S["missing_threshold_pct"] / 100.0,
            trend_alerts=S["trend_alerts"],
        )
        st.session_state["live_sig"] = sig
        st.session_state["replay_finished"] = False
        st.session_state["toast_id"] = 0
        st.session_state["ack_id"] = 0

    return st.session_state["monitor"]


def live_tick(mon):
    """Produce one batch from the active source and feed the monitor."""
    ss = st.session_state
    size = ss.get("live_batch", 50)
    src = ss["live_src"]

    if isinstance(src, ReplaySource):
        if src.done:
            ss["replay_finished"] = True
            return
        mon.ingest(src.next_batch(size), None)
        if src.done:
            ss["replay_finished"] = True
    else:
        strength = strength_at(
            ss.get("live_pattern", PATTERNS[2]), mon.step + 1,
            onset=ss.get("live_onset", 40), ramp=ss.get("live_ramp", 60),
            manual=ss.get("live_manual", 0.0),
        )
        missing = ss.get("live_missing", 0) / 100.0
        mon.ingest(src.next_batch(size, strength, missing), strength)


def toast_new_alerts(mon):
    """Pop up the newest warning/critical alerts (max 3 per refresh)."""
    last_id = st.session_state.get("toast_id", 0)
    fresh = [a for a in mon.alerts if a["id"] > last_id]
    if not fresh:
        return
    st.session_state["toast_id"] = fresh[-1]["id"]
    if not S["toast_alerts"]:
        return
    shown = 0
    for a in fresh:
        if a["level"] in ("critical", "warning") and shown < 3:
            st.toast(a["message"], icon="🚨" if a["level"] == "critical" else "⚠️")
            shown += 1


def first_alert_info(mon):
    """(injection_step, steps_to_first_alert, strength_at_alert) for simulated drift."""
    hist = mon.history_df
    if "injected_strength" not in hist.columns:
        return None, None, None
    injected = hist[hist["injected_strength"].fillna(0) >= 0.05]
    if injected.empty:
        return None, None, None
    start = int(injected.iloc[0]["step"])
    alerts = mon.alerts_df
    if alerts.empty:
        return start, None, None
    hits = alerts[(alerts["step"] >= start) & (alerts["kind"] == "drift")
                  & alerts["level"].isin(["warning", "critical"])]
    if hits.empty:
        return start, None, None
    step = int(hits.iloc[0]["step"])
    row = hist[hist["step"] == step].iloc[0]
    return start, step - start, float(row["injected_strength"])


def live_panel():
    mon = st.session_state.get("monitor")
    if mon is None:
        ui.empty_state("📡", "Choose a data source",
                       "For Replay CSV, upload a file above. For a simulated stream, just switch on Live.")
        return

    running = st.session_state.get("live_running", False)
    finished = st.session_state.get("replay_finished", False)
    if running and not finished:
        live_tick(mon)
        toast_new_alerts(mon)

    # ---- status line --------------------------------------------------------
    if finished:
        status = ui.pill("done", "REPLAY COMPLETE")
    elif mon.step > 0 and not mon.ready:
        status = ui.pill("warm", f"WARMING UP · {len(mon.window)}/{mon.min_rows} rows")
    elif running:
        status = ui.pill("live", "LIVE")
    else:
        status = ui.pill("paused", "PAUSED")
    st.markdown(f'<div style="margin:2px 0 12px 0">{status}</div>', unsafe_allow_html=True)

    if mon.latest is None:
        ui.empty_state("▶", "Ready when you are",
                       f"Switch on Live to start streaming. The monitor needs {mon.min_rows} rows in its "
                       "window before the first drift analysis.")
        return

    hist = mon.history_df
    hist = hist[hist["stability"].notna()]
    results = mon.latest
    score = float(hist.iloc[-1]["stability"])
    high, medium, low = severity_counts(results)
    worst = results.loc[results["PSI"].idxmax()]
    features = mon.feature_names()

    # ---- KPI row -----------------------------------------------------------
    score_text = "Healthy" if score >= 66.7 else "Degrading" if score >= 33.3 else "Critical"
    worst_tone = {"Low": "good", "Medium": "warn", "High": "bad"}[worst["Severity"]]
    drifting = high + medium
    start, delay, at_strength = first_alert_info(mon)
    if start is None:
        first_card = ("First alert", "—", "no drift injected yet", "neutral")
    elif delay is None:
        first_card = ("First alert", "—", "drift injected, no alert yet", "warn")
    else:
        first_card = ("First alert", f"+{delay} batch" + ("" if delay == 1 else "es"),
                      f"caught at {at_strength:.0%} of full drift strength", "info")

    ui.kpi_row([
        ("Stability score", f"{score:.0f}/100", score_text, score_tone(score)),
        ("Most drifted feature", str(worst["Feature"]),
         f"PSI {worst['PSI']:.3f} · {worst['Severity']}", worst_tone),
        ("Features drifting", f"{drifting} / {len(results)}", f"{high} High · {medium} Medium",
         "bad" if high else "warn" if medium else "good"),
        ("Rows processed", f"{mon.rows_seen:,}",
         f"batch #{mon.step} · window {len(mon.window)} rows", "info"),
        first_card,
    ])
    st.write("")

    # ---- timeline + gauge --------------------------------------------------
    c1, c2 = st.columns([3, 1])
    with c1.container(border=True):
        ui.section("Rolling PSI by feature",
                   "Population Stability Index of the live window vs the reference")
        ui.show(charts.psi_timeline(hist, features, injection_step=start,
                                    medium=mon.psi_medium, high=mon.psi_high),
                key="live_timeline", height=360)
    with c2.container(border=True):
        ui.section("Stability score")
        ui.show(charts.stability_gauge(score), key="live_gauge", height=250, legend=False)
        st.caption("100 = stable · driven by the worst feature's PSI")

    # ---- heat strip + alert feed ------------------------------------------
    c3, c4 = st.columns([3, 2])
    with c3.container(border=True):
        ui.section("Drift heat strip",
                   "Each cell is one feature at one batch — green is stable, red is high drift")
        matrix = mon.severity_matrix()
        if matrix is not None:
            ui.show(charts.psi_heatstrip(matrix, mon.psi_medium, mon.psi_high), key="live_heat",
                    height=max(200, 46 * len(features) + 70), legend=False)
    with c4.container(border=True):
        ui.section("Live alert feed")
        st.markdown(ui.alert_feed(mon.alerts, 8), unsafe_allow_html=True)

    # ---- live distribution -------------------------------------------------
    with st.container(border=True):
        head = st.columns([3, 1])
        with head[0]:
            ui.section("Live distribution vs reference")
        feature = head[1].selectbox("Feature", features, key="live_feature",
                                    label_visibility="collapsed")
        row = results[results["Feature"] == feature].iloc[0]
        st.markdown(
            f'{ui.badge(row["Severity"])} &nbsp; PSI <b>{row["PSI"]:.3f}</b> &nbsp;·&nbsp; '
            f'JS divergence <b>{row["JS Divergence"]:.3f}</b>',
            unsafe_allow_html=True,
        )
        ui.show(charts.distribution_compare(mon.reference, mon.window, feature,
                                            "Reference", "Live window"),
                key="live_dist", height=300)

    with st.expander("Latest feature results"):
        st.dataframe(results, hide_index=True, width="stretch")


def page_live():
    page_header("Live Monitor", "Real-time drift detection on a rolling window of incoming data",
                "Monitor", chips=False)
    mon = live_controls()
    if mon is None:
        return
    with st.expander("ⓘ How to read this page"):
        st.markdown(
            """
- **Stability score** — one 0–100 number driven by your most-drifted feature (100 = stable).
- **Rolling PSI** — how far each feature's recent data has moved from the reference. The shaded bands are your Medium and High thresholds.
- **Heat strip** — the same information as a grid, so you can spot *which* feature moved *when*.
- **Alerts** — fired when a feature escalates, when its trend is projected to reach High soon, or when missing values spike.
- **First alert** — for simulated drift, how many batches after the drift began the monitor first warned you.
            """
        )
    interval = st.session_state.get("live_speed", 1.0)
    active = st.session_state.get("live_running", False) and not st.session_state.get(
        "replay_finished", False)
    st.fragment(live_panel, run_every=interval if active else None)()


# ---------------------------------------------------------------------------
# PAGE: Batch Analysis
# ---------------------------------------------------------------------------
def page_batch():
    page_header("Batch Analysis", "Compare a current dataset against its reference", "Analyze")
    ctx = batch_context()
    if ctx is None:
        return
    results = ctx["results"]
    high, medium, low = severity_counts(results)
    score = stability_score(results, S["psi_medium"], S["psi_high"])

    ui.kpi_row([
        ("Features monitored", len(results), f"{ctx['label']}", "info"),
        ("High drift", high, f"PSI ≥ {S['psi_high']:g}", "bad" if high else "good"),
        ("Medium drift", medium, f"PSI {S['psi_medium']:g} – {S['psi_high']:g}",
         "warn" if medium else "good"),
        ("Stability score", f"{score:.0f}/100", "worst-feature based", score_tone(score)),
        ("Records", f"{len(ctx['ref']):,} / {len(ctx['cur']):,}", "reference / current", "neutral"),
    ])
    st.write("")
    ui.insight(summarize(results))
    st.write("")

    c1, c2 = st.columns([3, 2])
    with c1.container(border=True):
        ui.section("Drift magnitude by feature",
                   f"Dotted lines mark your Medium ({S['psi_medium']:g}) and High ({S['psi_high']:g}) thresholds")
        ui.show(charts.psi_bars(results, S["psi_medium"], S["psi_high"]),
                key="batch_psi", height=320, legend=False)
    with c2.container(border=True):
        ui.section("Severity mix")
        ui.show(charts.severity_donut(results), key="batch_donut", height=320, legend=False)

    ui.section("Feature monitoring results")
    order = ["Feature", "Type", "PSI", "Severity", "JS Divergence", "Mean Shift (σ)",
             "KS Statistic", "Chi-Square", "P-Value", "Adjusted P-Value", "Statistical Drift"]
    table = results[[c for c in order if c in results.columns]]
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "PSI": st.column_config.ProgressColumn("PSI", min_value=0.0, max_value=0.5, format="%.3f"),
            "JS Divergence": st.column_config.NumberColumn(format="%.3f"),
            "Mean Shift (σ)": st.column_config.NumberColumn(format="%.2f"),
            "KS Statistic": st.column_config.NumberColumn(format="%.3f"),
            "Chi-Square": st.column_config.NumberColumn(format="%.1f"),
            "P-Value": st.column_config.NumberColumn(format="%.4g"),
            "Adjusted P-Value": st.column_config.NumberColumn(format="%.4g"),
        },
    )


# ---------------------------------------------------------------------------
# PAGE: Feature Explorer
# ---------------------------------------------------------------------------
def page_explorer():
    page_header("Feature Explorer", "Understand exactly how one feature has changed", "Analyze")
    ctx = batch_context()
    if ctx is None:
        return
    results, ref, cur = ctx["results"], ctx["ref"], ctx["cur"]

    options = results["Feature"].tolist()
    if st.session_state.get("explorer_feature") not in options:
        st.session_state.pop("explorer_feature", None)   # stale after switching datasets
    feature = st.selectbox("Feature", options, key="explorer_feature")
    row = results[results["Feature"] == feature].iloc[0]
    is_numeric = row["Type"] == "Numerical"
    tone = {"Low": "good", "Medium": "warn", "High": "bad"}[row["Severity"]]

    cards = [
        ("PSI", f"{row['PSI']:.3f}", row["Severity"] + " drift", tone),
        ("JS divergence", f"{row['JS Divergence']:.3f}", "0 = identical, 1 = disjoint", "info"),
        ("Adjusted p-value", f"{row['Adjusted P-Value']:.3g}", "Holm–Bonferroni",
         "bad" if row["Statistical Drift"] else "good"),
    ]
    if is_numeric:
        cards.append(("Mean shift", f"{row['Mean Shift (σ)']:+.2f} σ", "in reference std. devs", "info"))
        cards.append(("KS statistic", f"{row['KS Statistic']:.3f}", "max CDF gap", "info"))
    else:
        cards.append(("Chi-square", f"{row['Chi-Square']:.1f}", "category counts test", "info"))
        cards.append(("Low expected counts", "Yes" if row["Low Expected Counts"] else "No",
                      "test reliability", "warn" if row["Low Expected Counts"] else "good"))
    ui.kpi_row(cards)
    st.write("")

    breakdown = psi_breakdown(ref, cur, feature)
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        ui.section("Distribution comparison")
        ui.show(charts.distribution_compare(ref, cur, feature), key="exp_dist", height=330)
    with c2.container(border=True):
        if is_numeric:
            ui.section("Cumulative distribution",
                       "The biggest vertical gap between the curves is the KS statistic")
            ui.show(charts.ecdf_compare(ref, cur, feature, row["KS Statistic"]),
                    key="exp_ecdf", height=330)
        else:
            ui.section("Where the shift comes from", "PSI contribution per category")
            ui.show(charts.contribution_bars(breakdown), key="exp_contrib", height=330, legend=False)

    bd_config = {
        "Reference %": st.column_config.NumberColumn(format="%.1f"),
        "Current %": st.column_config.NumberColumn(format="%.1f"),
        "PSI Contribution": st.column_config.NumberColumn(format="%.4f"),
    }
    if is_numeric:
        d1, d2 = st.columns(2)
        with d1.container(border=True):
            ui.section("Where the shift comes from", "PSI contribution per reference-decile bin")
            ui.show(charts.contribution_bars(breakdown), key="exp_contrib", height=300, legend=False)
        with d2.container(border=True):
            ui.section("Bin breakdown")
            st.dataframe(breakdown, hide_index=True, width="stretch", height=300,
                         column_config=bd_config)
    else:
        ui.section("Category breakdown")
        st.dataframe(breakdown, hide_index=True, width="stretch", column_config=bd_config)

    top = breakdown.loc[breakdown["PSI Contribution"].idxmax()]
    msg = (f"Largest contribution: **{top['Bin']}** — {top['Reference %']:.1f}% of reference rows "
           f"vs {top['Current %']:.1f}% of current rows.")
    if row["Severity"] == "High":
        st.error("High drift. " + msg + " Investigate what changed upstream for this feature.")
    elif row["Severity"] == "Medium":
        st.warning("Moderate drift. " + msg + " Keep monitoring this feature.")
    else:
        st.success("Distribution is relatively stable. " + msg)


# ---------------------------------------------------------------------------
# PAGE: Data Quality
# ---------------------------------------------------------------------------
def page_quality():
    page_header("Data Quality", "Completeness, duplicates and schema checks for both datasets", "Analyze")
    ctx = batch_context()
    if ctx is None:
        return
    ref, cur, validation = ctx["ref"], ctx["cur"], ctx["validation"]

    for warning in validation["warnings"]:
        st.warning(warning)

    cur_missing = int(cur.isnull().sum().sum())
    cur_dupes = int(cur.duplicated().sum())
    ui.kpi_row([
        ("Reference rows", f"{len(ref):,}", f"{len(ref.columns)} columns", "info"),
        ("Current rows", f"{len(cur):,}", f"{len(cur.columns)} columns", "info"),
        ("Missing (current)", f"{cur_missing:,}", f"reference: {int(ref.isnull().sum().sum()):,}",
         "warn" if cur_missing else "good"),
        ("Duplicates (current)", f"{cur_dupes:,}", f"reference: {int(ref.duplicated().sum()):,}",
         "warn" if cur_dupes else "good"),
    ])
    st.write("")

    c1, c2 = st.columns([3, 2])
    with c1.container(border=True):
        ui.section("Missing values by feature")
        ui.show(charts.missing_bars(ref, cur), key="dq_missing", height=300)
    with c2.container(border=True):
        ui.section("Column data types")
        types = pd.DataFrame({
            "Feature": ref.columns,
            "Reference": ref.dtypes.astype(str).values,
            "Current": cur.dtypes.astype(str).values,
        })
        st.dataframe(types, hide_index=True, width="stretch", height=300)

    ui.section("Numerical summary: reference vs current")
    rows = []
    for col in validation["numerical_columns"]:
        rows.append({
            "Feature": col,
            "Mean (ref)": ref[col].mean(), "Mean (cur)": cur[col].mean(),
            "Std (ref)": ref[col].std(), "Std (cur)": cur[col].std(),
            "Min (ref)": ref[col].min(), "Min (cur)": cur[col].min(),
            "Max (ref)": ref[col].max(), "Max (cur)": cur[col].max(),
        })
    if rows:
        st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# PAGE: Alert Center
# ---------------------------------------------------------------------------
def page_alerts():
    page_header("Alert Center", "Review alerts, mark them as read and export results", "Manage")
    mon = st.session_state.get("monitor")
    ctx = None

    tab_live, tab_batch, tab_export = st.tabs(["Live alerts", "Batch findings", "Export"])

    with tab_live:
        if mon is None or not mon.alerts:
            ui.empty_state("🔔", "No live alerts yet",
                           "Start the Live Monitor — alerts show up here as drift is detected.")
        else:
            f1, f2, f3 = st.columns([2, 2, 1])
            levels = f1.multiselect("Level", ["critical", "warning", "info", "resolved"],
                                    default=["critical", "warning", "info", "resolved"],
                                    key="alert_levels")
            feats = sorted({a["feature"] for a in mon.alerts})
            chosen = f2.multiselect("Feature", feats, default=feats)
            f3.write("")
            if f3.button("✓ Mark all read"):
                st.session_state["ack_id"] = max(a["id"] for a in mon.alerts)
                st.rerun()

            shown = [a for a in mon.alerts if a["level"] in levels and a["feature"] in chosen]
            count, _ = unread_alerts()
            st.caption(f"{len(shown)} of {len(mon.alerts)} alerts shown · {count} unread")
            st.markdown(ui.alert_feed(shown, 100, st.session_state.get("ack_id", 0)),
                        unsafe_allow_html=True)

    with tab_batch:
        ctx = batch_context()
        if ctx is not None:
            for _, r in ctx["results"].sort_values("PSI", ascending=False).iterrows():
                text = f"**{r['Feature']}** — {r['Severity']} drift (PSI {r['PSI']:.3f})"
                if r["Severity"] == "High":
                    st.error(text, icon="🚨")
                elif r["Severity"] == "Medium":
                    st.warning(text, icon="⚠️")
                else:
                    st.success(text, icon="✅")

    with tab_export:
        last = st.session_state.get("last_batch")
        if ctx is None and last is None and (mon is None or not mon.history):
            ui.empty_state("📥", "Nothing to export yet",
                           "Analyze a dataset or run the Live Monitor first.")
        if ctx is not None:
            c1, c2 = st.columns(2)
            c1.download_button("📥 Drift results (CSV)", ctx["results"].to_csv(index=False),
                               "DriftWatch_Report.csv", "text/csv")
            c2.download_button(
                "📄 Shareable report (HTML)",
                build_report_html(ctx["results"], len(ctx["ref"]), len(ctx["cur"]), ctx["label"],
                                  S["psi_medium"], S["psi_high"], S["alpha"]),
                "DriftWatch_Report.html", "text/html")
        elif last is not None:
            st.caption("Open the **Batch findings** tab once to enable the batch exports.")
        if mon is not None and mon.history:
            c3, c4 = st.columns(2)
            c3.download_button("📥 Live history (CSV)", mon.history_df.to_csv(index=False),
                               "DriftWatch_Live_History.csv", "text/csv")
            if mon.alerts:
                c4.download_button("📥 Live alerts (CSV)", mon.alerts_df.to_csv(index=False),
                                   "DriftWatch_Live_Alerts.csv", "text/csv")


# ---------------------------------------------------------------------------
# PAGE: Settings
# ---------------------------------------------------------------------------
def page_settings():
    page_header("Settings", "Tune how drift is classified and when you get alerted", "Manage")

    ui.insight(
        "The default PSI thresholds (0.10 and 0.25) are a widely used rule of thumb from credit-risk "
        "practice, not a law of nature. Stricter thresholds catch drift earlier but raise more false "
        "alarms; looser ones do the opposite. Changing them restarts the Live Monitor so results stay consistent."
    )
    st.write("")

    with st.form("settings_form"):
        st.markdown("**Drift classification**")
        c1, c2, c3 = st.columns(3)
        psi_medium = c1.number_input("Medium drift threshold (PSI)", min_value=0.01, max_value=0.50,
                                     value=float(S["psi_medium"]), step=0.01, format="%.2f")
        psi_high = c2.number_input("High drift threshold (PSI)", min_value=0.02, max_value=1.00,
                                   value=float(S["psi_high"]), step=0.01, format="%.2f")
        alpha = c3.number_input("Significance level (α)", min_value=0.001, max_value=0.100,
                                value=float(S["alpha"]), step=0.001, format="%.3f")

        st.markdown("**Live monitor**")
        d1, d2, d3 = st.columns(3)
        default_window = d1.number_input("Default rolling window (rows)", min_value=200, max_value=1000,
                                         value=int(S["default_window"]), step=100)
        min_rows = d2.number_input("Rows before first analysis", min_value=100, max_value=1000,
                                   value=int(S["min_rows"]), step=50)
        missing_pct = d3.number_input("Missing-value alert above (%)", min_value=1, max_value=50,
                                      value=int(S["missing_threshold_pct"]), step=1)

        st.markdown("**Alerts**")
        e1, e2 = st.columns(2)
        trend_alerts = e1.toggle("Early-warning alerts from PSI trend", value=bool(S["trend_alerts"]))
        toast_alerts = e2.toggle("Pop-up notifications for new live alerts", value=bool(S["toast_alerts"]))

        st.markdown("**Monitoring service**")
        service_url = st.text_input("Service URL", value=str(S["service_url"]),
                                    help="Where `python -m server` is running.")
        service_key = st.text_input("API key (kept for this session only, never written to disk)",
                                    value=st.session_state.get("service_key", ""), type="password")

        submitted = st.form_submit_button("Save settings", type="primary")

    if submitted:
        new = {
            "psi_medium": float(psi_medium), "psi_high": float(psi_high), "alpha": float(alpha),
            "default_window": int(default_window), "min_rows": int(min_rows),
            "missing_threshold_pct": int(missing_pct),
            "trend_alerts": bool(trend_alerts), "toast_alerts": bool(toast_alerts),
            "service_url": service_url.strip().rstrip("/"),
        }
        st.session_state["service_key"] = service_key
        problems = validate_settings(new)
        if problems:
            for p in problems:
                st.error(p)
        else:
            S.update(new)
            st.session_state["live_window"] = int(min(1000, max(200, default_window)))
            saved = save_settings(S)
            st.session_state["flash"] = ("Settings saved" if saved
                                         else "Settings applied for this session (could not write settings.json)")
            st.rerun()

    if st.button("Restore defaults"):
        S.update(SETTING_DEFAULTS)
        save_settings(S)
        st.session_state["live_window"] = int(SETTING_DEFAULTS["default_window"])
        st.session_state["flash"] = "Defaults restored"
        st.rerun()


# ---------------------------------------------------------------------------
# PAGE: Monitors (always-on service)
# ---------------------------------------------------------------------------
def service_client():
    key = st.session_state.get("service_key") or os.environ.get("DRIFTWATCH_API_KEY")
    return DriftWatchClient(S["service_url"], key, timeout=20)


def age_text(ts):
    if not ts:
        return "never"
    delta = max(0, time.time() - ts)
    if delta < 60:
        return f"{delta:.0f}s ago"
    return f"{delta / 60:.0f}m ago" if delta < 3600 else f"{delta / 3600:.1f}h ago"


def create_monitor_form(client):
    with st.form("create_monitor"):
        name = st.text_input("Monitor name", value="Churn model (demo)")
        source = st.radio("Reference data",
                          ["Demo churn model (with predictions)", "Built-in stable dataset", "Upload CSV"],
                          horizontal=True)
        upload = st.file_uploader("Reference CSV (only for 'Upload CSV')", type=["csv"])
        c1, c2, c3 = st.columns(3)
        window = c1.number_input("Rolling window (rows)", min_value=200, max_value=2000,
                                 value=int(S["default_window"]), step=100)
        stale_min = c2.number_input("Alert if no data for (minutes, 0 = off)", min_value=0, max_value=1440,
                                    value=0, step=5)
        pred_col = c3.text_input("Prediction column (optional)", value="",
                                 help="Enables prediction-drift tracking and late-label performance.")
        webhook = st.text_input("Slack-compatible webhook URL (optional)",
                                help="Alerts at or above 'warning' are posted here.")
        submitted = st.form_submit_button("Create monitor", type="primary")

    if not submitted:
        return
    config = {
        "window_size": int(window), "min_rows": min(S["min_rows"], int(window)),
        "psi_medium": S["psi_medium"], "psi_high": S["psi_high"], "alpha": S["alpha"],
        "missing_threshold_pct": S["missing_threshold_pct"], "trend_alerts": S["trend_alerts"],
        "stale_after_sec": int(stale_min) * 60, "webhook_url": webhook.strip() or None,
    }
    try:
        if source.startswith("Demo"):
            reference = DemoTraffic().reference_frame(1000)
            config = demo_config(**config)
        elif source.startswith("Built-in"):
            reference = load_csv(SCENARIO_DIR / "reference_1000.csv")
        else:
            if upload is None:
                st.error("Choose a CSV file to upload.")
                return
            reference = pd.read_csv(upload)
        if pred_col.strip() and not source.startswith("Demo"):
            config["prediction_column"] = pred_col.strip()
        created = client.create_monitor(name.strip() or "Unnamed monitor", reference, config)
    except DriftWatchError as exc:
        st.error(f"Could not create the monitor: {exc}")
        return
    st.session_state["flash"] = f"Monitor '{created['name']}' created"
    st.session_state["mon_choice"] = f"{created['name']}  ·  {created['id']}"
    st.rerun()


def alerts_for_feed(api_alerts):
    return [{"id": a["id"], "level": a["level"], "message": a["message"], "step": a["step"],
             "time": datetime.fromtimestamp(a["ts"])} for a in api_alerts]


def monitor_detail(client, mid):
    try:
        status = client.get_monitor(mid)
        hist = client.history(mid, 400)
        api_alerts = client.alerts(mid, 0, 200)
        perf = client.performance(mid, 200)
    except DriftWatchError as exc:
        st.error(f"Lost contact with the service: {exc}")
        return

    cfg = status["config"]
    hist_df = pd.DataFrame(hist)
    scored = hist_df[hist_df["stability"].notna()] if "stability" in hist_df.columns else hist_df.iloc[0:0]

    # ---- KPI row ----------------------------------------------------------
    stability = status["stability"]
    mv = status["multivariate"]
    task = cfg["task"]
    metric = "accuracy" if task == "classification" else "mae"
    latest_perf = status["performance"]
    base = status["performance_baseline"]

    cards = [
        ("Stability score", "—" if stability is None else f"{stability:.0f}/100",
         "warming up" if stability is None else ("Healthy" if stability >= 66.7 else
                                                 "Degrading" if stability >= 33.3 else "Critical"),
         "neutral" if stability is None else score_tone(stability)),
        ("Most drifted feature", status["worst_feature"] or "—",
         "" if status["worst_psi"] is None else f"PSI {status['worst_psi']:.3f}", "info"),
        ("Multivariate drift", "—" if not mv else f"AUC {mv['auc']:.2f}",
         "runs every few batches" if not mv else f"{mv['severity']} · {', '.join(mv['top_features'][:2])}",
         "neutral" if not mv else {"Low": "good", "Medium": "warn", "High": "bad"}[mv["severity"]]),
    ]
    if cfg["prediction_column"]:
        if latest_perf:
            sub = f"baseline {base[metric]:.3f}" if base else "learning baseline"
            tone = "info"
            if base and metric in latest_perf:
                drop = (base[metric] - latest_perf[metric]) / base[metric] if metric == "accuracy" else \
                    (latest_perf[metric] - base[metric]) / base[metric]
                tone = "bad" if drop > 2 * cfg["performance_tolerance"] else \
                    "warn" if drop > cfg["performance_tolerance"] else "good"
            cards.append((f"Model {metric}", f"{latest_perf[metric]:.3f}", sub, tone))
        else:
            cards.append((f"Model {metric}", "—", "waiting for labels", "neutral"))
    cards.append(("Last data received", age_text(status["last_ingest_at"]),
                  "FEED STALE" if status["stale"] else f"{status['rows_seen']:,} rows total",
                  "bad" if status["stale"] else "info"))
    cards.append(("Alerts", status["alerts_total"], f"{status['step']} batches processed", "neutral"))
    ui.kpi_row(cards)
    st.write("")

    if stability is None:
        ui.empty_state("📥", "Waiting for data",
                       f"Send at least {cfg['min_rows']} rows to this monitor (see 'Connect your app' below, "
                       "or use 'Send demo traffic').")
    else:
        features = status["columns"]
        c1, c2 = st.columns([3, 1])
        with c1.container(border=True):
            ui.section("Rolling PSI by feature",
                       "Prediction drift appears as the 'prediction' line when a prediction column is set")
            ui.show(charts.psi_timeline(scored, features, None, cfg["psi_medium"], cfg["psi_high"]),
                    key="mon_timeline", height=340)
        with c2.container(border=True):
            ui.section("Stability score")
            ui.show(charts.stability_gauge(stability), key="mon_gauge", height=240, legend=False)

        c3, c4 = st.columns([3, 2])
        with c3.container(border=True):
            ui.section("Drift heat strip")
            cols = [c for c in scored.columns if c.startswith("psi::")]
            matrix = scored.set_index("step")[cols].astype(float).T
            matrix.index = [c.replace("psi::", "") for c in matrix.index]
            ui.show(charts.psi_heatstrip(matrix, cfg["psi_medium"], cfg["psi_high"]), key="mon_heat",
                    height=max(200, 46 * len(features) + 70), legend=False)
        with c4.container(border=True):
            ui.section("Alerts (stored in the service)")
            st.markdown(ui.alert_feed(alerts_for_feed(api_alerts), 8), unsafe_allow_html=True)

        extra = []
        if "mv_auc" in scored.columns and scored["mv_auc"].notna().any():
            extra.append("mv")
        if perf and metric in pd.DataFrame(perf).columns:
            extra.append("perf")
        if extra:
            cols_extra = st.columns(len(extra))
            for col, kind in zip(cols_extra, extra):
                with col.container(border=True):
                    if kind == "mv":
                        ui.section("Multivariate drift (AUC)",
                                   "0.5 = current data is indistinguishable from the reference")
                        ui.show(charts.auc_timeline(scored, cfg["multivariate_medium"], cfg["multivariate_high"]),
                                key="mon_auc", height=280, legend=False)
                    else:
                        ui.section(f"Model {metric} on recent labelled rows",
                                   "True labels arrive after predictions, so this lags the drift")
                        ui.show(charts.performance_timeline(pd.DataFrame(perf), metric,
                                                            base[metric] if base else None),
                                key="mon_perf", height=280, legend=False)

    # ---- tools ------------------------------------------------------------
    with st.expander("🔌 Connect your app"):
        base_url = S["service_url"]
        st.markdown("Send batches of rows as JSON. Add `_id` and the prediction column to enable late labels.")
        st.code(f"""curl -X POST {base_url}/monitors/{mid}/ingest \\
  -H "Content-Type: application/json" -H "X-API-Key: $DRIFTWATCH_API_KEY" \\
  -d '{{"rows": [{{"age": 31, "monthly_spend": 2100.5, "sessions": 22, "plan_type": "Basic", "region": "North"}}]}}'""",
                language="bash")
        st.code(f"""import requests
requests.post("{base_url}/monitors/{mid}/ingest",
              json={{"rows": rows}},                      # list of dicts with your feature columns
              headers={{"X-API-Key": API_KEY}})           # only if the service has an API key
# later, when the true outcomes are known:
requests.post("{base_url}/monitors/{mid}/labels",
              json={{"labels": [{{"id": "row-1", "label": 1}}]}}, headers={{"X-API-Key": API_KEY}})""",
                language="python")

    with st.expander("🧪 Send demo traffic"):
        is_demo = (cfg["prediction_column"] == "prediction"
                   and set(status["columns"]) == set(DEMO_FEATURES + ["prediction"]))
        if not is_demo:
            st.caption("Demo traffic works with the demo churn monitor (create one with the first reference option).")
        else:
            d1, d2, d3 = st.columns(3)
            pattern = d1.selectbox("Drift pattern", ["Stable", "Sudden shift", "Gradual drift",
                                                     "Recurring (seasonal)"], index=2, key="mon_demo_pattern")
            n_batches = d2.slider("Batches to send", 10, 100, 40, step=10, key="mon_demo_batches")
            d3.write("")
            if d3.button("▶ Send", key="mon_demo_send"):
                traffic = DemoTraffic()
                bar = st.progress(0.0, text="Sending…")

                def tick(i, strength, result):
                    bar.progress(i / n_batches, text=f"Batch {i}/{n_batches} · drift {strength:.0%}")

                try:
                    run_demo(client, mid, traffic, pattern, n_batches, 50, onset=10, ramp=20, on_step=tick)
                    st.toast("Demo traffic sent", icon="✅")
                except DriftWatchError as exc:
                    st.error(f"Sending failed: {exc}")

    with st.expander("⚙️ Monitor settings"):
        st.json({k: v for k, v in cfg.items() if v is not None})
        t1, t2 = st.columns(2)
        if t1.button("Send test notification", key="mon_test_alert"):
            if not cfg["webhook_url"]:
                t1.info("No webhook is set for this monitor. Add a Slack-compatible URL when "
                        "creating a monitor to receive alerts.")
            else:
                try:
                    res = client.test_alert(mid)
                    (t1.success if res["delivered"] else t1.error)(
                        f"Webhook {'delivered' if res['delivered'] else 'failed'}: {res['detail']}")
                except DriftWatchError as exc:
                    t1.error(str(exc))
        confirm = t2.checkbox("Confirm delete", key="mon_confirm_delete")
        if t2.button("🗑 Delete monitor", key="mon_delete", disabled=not confirm):
            client.delete_monitor(mid)
            st.session_state.pop("mon_choice", None)
            st.session_state["flash"] = "Monitor deleted"
            st.rerun()


def page_monitors():
    page_header("Monitors", "Always-on monitors that keep running in the DriftWatch service", "Monitor")
    client = service_client()
    try:
        info = client.health()
        monitors = client.list_monitors()
    except DriftWatchError as exc:
        if exc.status == 401:
            st.warning("The service requires an API key. Enter it in Settings (kept for this session only) "
                       "or set DRIFTWATCH_API_KEY before starting the dashboard.")
            st.page_link(PAGE_SETTINGS, label="Open Settings", icon=":material/tune:")
        else:
            ui.empty_state("🔌", "Monitoring service not reachable",
                           f"Start it in a terminal, then refresh this page. Looking at {S['service_url']}")
            st.code("python -m server --port 8000", language="powershell")
            st.caption("The service keeps monitors running, stores history and alerts, and accepts data from "
                       "other systems — even when this dashboard is closed.")
            st.page_link(PAGE_SETTINGS, label="Change service URL", icon=":material/tune:")
        return

    st.markdown(ui.pill("ok", f"● Connected · service v{info['version']} · {len(monitors)} monitor(s)"),
                unsafe_allow_html=True)
    st.write("")
    with st.expander("➕ Create a monitor", expanded=not monitors):
        create_monitor_form(client)
    if not monitors:
        ui.empty_state("📡", "No monitors yet",
                       "Create one above. The demo option sets up a churn model so you can see drift, "
                       "performance and alerts end to end.")
        return

    labels = {f"{m['name']}  ·  {m['id']}": m["id"] for m in monitors}
    if st.session_state.get("mon_choice") not in labels:
        st.session_state.pop("mon_choice", None)
    choice = st.selectbox("Monitor", list(labels), key="mon_choice")
    st.fragment(monitor_detail, run_every=5)(client, labels[choice])


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
PAGE_HOME = st.Page(safe(page_home), title="Home", icon=":material/home:", url_path="home", default=True)
PAGE_LIVE = st.Page(safe(page_live), title="Live Monitor", icon=":material/monitor_heart:", url_path="live")
PAGE_MONITORS = st.Page(safe(page_monitors), title="Monitors", icon=":material/dns:", url_path="monitors")
PAGE_BATCH = st.Page(safe(page_batch), title="Batch Analysis", icon=":material/analytics:", url_path="batch")
PAGE_EXPLORER = st.Page(safe(page_explorer), title="Feature Explorer", icon=":material/travel_explore:",
                        url_path="explorer")
PAGE_QUALITY = st.Page(safe(page_quality), title="Data Quality", icon=":material/fact_check:",
                       url_path="quality")
PAGE_ALERTS = st.Page(safe(page_alerts), title="Alert Center", icon=":material/notifications:",
                      url_path="alerts")
PAGE_SETTINGS = st.Page(safe(page_settings), title="Settings", icon=":material/tune:", url_path="settings")

nav = st.navigation({
    "Monitor": [PAGE_HOME, PAGE_LIVE, PAGE_MONITORS],
    "Analyze": [PAGE_BATCH, PAGE_EXPLORER, PAGE_QUALITY],
    "Manage": [PAGE_ALERTS, PAGE_SETTINGS],
})
st.session_state["_page"] = nav.url_path
if nav.url_path != "live":
    st.session_state["live_running"] = False   # streaming only runs while the Live page is open

with st.sidebar:
    st.divider()
    count, critical = unread_alerts()
    on_live = nav.url_path == "live"
    live_text = ("🟢 Streaming" if streaming_now()
                 else "⏸ Paused" if st.session_state.get("monitor") is not None else "⚪ Idle")
    cards = f'<div class="side-card"><div class="side-label">Live stream</div><b>{live_text}</b></div>'
    if not on_live:   # the live page has its own always-fresh alert feed
        cards += (f'<div class="side-card"><div class="side-label">Unread alerts</div>'
                  f'<b>{"🔴" if critical else "🟠" if count else "🟢"} {count}</b></div>')
    cards += (f'<div class="side-card"><div class="side-label">Thresholds</div>'
              f'Medium ≥ <b>{S["psi_medium"]:g}</b> · High ≥ <b>{S["psi_high"]:g}</b><br>'
              f'α = <b>{S["alpha"]:g}</b></div>')
    st.markdown(cards, unsafe_allow_html=True)
    st.caption(f"DriftWatch {VERSION}")

nav.run()
