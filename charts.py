"""Plotly figure builders for DriftWatch (pure functions: data in, figure out)."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ui_theme import COLORS, FEATURE_PALETTE, SEVERITY_COLORS

REF_COLOR = "#38bdf8"   # reference = blue
CUR_COLOR = "#fb7185"   # current   = coral


def psi_timeline(hist, features, injection_step=None, medium=0.10, high=0.25):
    """Rolling PSI per feature with Low / Medium / High bands."""
    cols = [f"psi::{f}" for f in features if f"psi::{f}" in hist.columns]
    values = hist[cols].to_numpy(dtype=float) if cols else np.array([0.0])
    top = float(np.nanmax(values)) if np.isfinite(values).any() else 0.0
    ymax = max(high * 1.4, top * 1.15)

    fig = go.Figure()
    fig.add_hrect(y0=medium, y1=high, fillcolor=COLORS["medium"], opacity=0.07, line_width=0)
    fig.add_hrect(y0=high, y1=ymax, fillcolor=COLORS["high"], opacity=0.07, line_width=0)

    for i, feature in enumerate(features):
        col = f"psi::{feature}"
        if col not in hist.columns:
            continue
        fig.add_trace(go.Scatter(
            x=hist["step"], y=hist[col], mode="lines", name=feature,
            line=dict(width=2.2, color=FEATURE_PALETTE[i % len(FEATURE_PALETTE)]),
            hovertemplate=f"{feature}<br>batch %{{x}}<br>PSI %{{y:.3f}}<extra></extra>",
        ))

    fig.add_hline(y=medium, line_dash="dot", line_color=COLORS["medium"],
                  annotation_text=f"Medium {medium:g}", annotation_position="top left",
                  annotation_font_color=COLORS["medium"])
    fig.add_hline(y=high, line_dash="dot", line_color=COLORS["high"],
                  annotation_text=f"High {high:g}", annotation_position="top left",
                  annotation_font_color=COLORS["high"])

    if injection_step is not None:
        fig.add_vline(x=injection_step, line_dash="dash", line_color="#cbd5e1",
                      annotation_text="drift injected", annotation_position="top right",
                      annotation_font_color="#cbd5e1")

    fig.update_yaxes(range=[0, ymax], title="PSI")
    fig.update_xaxes(title="Batch #")
    return fig


def stability_gauge(score):
    color = COLORS["low"] if score >= 66.7 else COLORS["medium"] if score >= 33.3 else COLORS["high"]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"font": {"size": 46, "color": "#ffffff"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#475569"},
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 33.3], "color": "rgba(239,68,68,0.20)"},
                {"range": [33.3, 66.7], "color": "rgba(245,158,11,0.20)"},
                {"range": [66.7, 100], "color": "rgba(34,197,94,0.20)"},
            ],
        },
    ))
    return fig


def psi_heatstrip(matrix, medium=0.10, high=0.25):
    """Feature x batch PSI heat strip; colour stops follow the configured thresholds."""
    zmax = max(0.4, high * 1.6)
    mid = (medium + high) / 2
    fig = go.Figure(go.Heatmap(
        z=matrix.values, x=matrix.columns, y=matrix.index,
        zmin=0, zmax=zmax, xgap=1, ygap=3,
        colorscale=[[0.0, "#14532d"], [0.8 * medium / zmax, "#16a34a"],
                    [medium / zmax, "#facc15"], [mid / zmax, "#f97316"],
                    [high / zmax, "#ef4444"], [1.0, "#7f1d1d"]],
        colorbar=dict(title="PSI", thickness=10, len=0.9),
        hovertemplate="batch %{x}<br>%{y}: PSI %{z:.3f}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Batch #")
    return fig


def distribution_compare(reference, current, feature, ref_label="Reference", cur_label="Current"):
    """Overlaid histogram (numerical) or grouped proportions (categorical)."""
    fig = go.Figure()

    if pd.api.types.is_numeric_dtype(reference[feature]):
        ref = reference[feature].dropna()
        cur = current[feature].dropna()
        lo = float(min(ref.min(), cur.min())) if len(cur) else float(ref.min())
        hi = float(max(ref.max(), cur.max())) if len(cur) else float(ref.max())
        size = (hi - lo) / 30 if hi > lo else 1
        bins = dict(start=lo, end=hi, size=size)
        fig.add_trace(go.Histogram(x=ref, name=ref_label, xbins=bins, histnorm="probability density",
                                   marker_color=REF_COLOR, opacity=0.6))
        fig.add_trace(go.Histogram(x=cur, name=cur_label, xbins=bins, histnorm="probability density",
                                   marker_color=CUR_COLOR, opacity=0.6))
        fig.update_layout(barmode="overlay")
        fig.update_xaxes(title=feature)
        fig.update_yaxes(title="Density")
    else:
        categories = sorted(set(reference[feature].dropna().unique()) |
                            set(current[feature].dropna().unique()), key=str)
        ref_p = reference[feature].value_counts(normalize=True).reindex(categories, fill_value=0) * 100
        cur_p = current[feature].value_counts(normalize=True).reindex(categories, fill_value=0) * 100
        fig.add_trace(go.Bar(x=[str(c) for c in categories], y=ref_p.values, name=ref_label,
                             marker_color=REF_COLOR))
        fig.add_trace(go.Bar(x=[str(c) for c in categories], y=cur_p.values, name=cur_label,
                             marker_color=CUR_COLOR))
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="Share of rows (%)")
    return fig


def ecdf_compare(reference, current, feature, ks_stat=None):
    """Empirical CDFs: the largest vertical gap is the KS statistic."""
    fig = go.Figure()
    for label, series, color in (("Reference", reference[feature].dropna(), REF_COLOR),
                                 ("Current", current[feature].dropna(), CUR_COLOR)):
        x = np.sort(series.values)
        y = np.arange(1, len(x) + 1) / max(len(x), 1)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=label,
                                 line=dict(color=color, width=2.2, shape="hv")))
    if ks_stat is not None and np.isfinite(ks_stat):
        fig.add_annotation(xref="paper", yref="paper", x=0.98, y=0.06, showarrow=False,
                           text=f"KS statistic = {ks_stat:.3f}", font=dict(color="#e2e8f0"),
                           bgcolor="rgba(14,22,38,0.85)", bordercolor="#1f2c47")
    fig.update_xaxes(title=feature)
    fig.update_yaxes(title="Cumulative share")
    return fig


def psi_bars(results, medium=0.10, high=0.25):
    """Horizontal PSI bars per feature, coloured by severity."""
    data = results.sort_values("PSI")
    fig = go.Figure(go.Bar(
        x=data["PSI"], y=data["Feature"], orientation="h",
        marker_color=[SEVERITY_COLORS[s] for s in data["Severity"]],
        text=[f"{v:.3f}" for v in data["PSI"]], textposition="outside",
        hovertemplate="%{y}<br>PSI %{x:.4f}<extra></extra>",
    ))
    fig.add_vline(x=medium, line_dash="dot", line_color=COLORS["medium"])
    fig.add_vline(x=high, line_dash="dot", line_color=COLORS["high"])
    fig.update_xaxes(title="PSI", range=[0, max(high * 1.4, float(data["PSI"].max()) * 1.2)])
    return fig


def severity_donut(results):
    counts = results["Severity"].value_counts()
    labels = ["High", "Medium", "Low"]
    values = [int(counts.get(s, 0)) for s in labels]
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.65, sort=False,
        marker=dict(colors=[SEVERITY_COLORS[s] for s in labels],
                    line=dict(color="#0b1120", width=3)),
        textinfo="value", textfont=dict(size=14, color="#ffffff"),
    ))
    fig.add_annotation(text=f"<b>{sum(values)}</b><br>features", x=0.5, y=0.5,
                       showarrow=False, font=dict(size=15, color="#e2e8f0"))
    return fig


def contribution_bars(breakdown):
    fig = go.Figure(go.Bar(
        x=breakdown["Bin"], y=breakdown["PSI Contribution"], marker_color=CUR_COLOR,
        hovertemplate="%{x}<br>contribution %{y:.4f}<extra></extra>",
    ))
    fig.update_xaxes(tickangle=-30)
    fig.update_yaxes(title="PSI contribution")
    return fig


def missing_bars(reference, current):
    features = list(reference.columns)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=features, y=reference.isnull().mean().values * 100,
                         name="Reference", marker_color=REF_COLOR))
    fig.add_trace(go.Bar(x=features, y=current.isnull().mean().values * 100,
                         name="Current", marker_color=CUR_COLOR))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="Missing (%)")
    return fig


def auc_timeline(scored, medium=0.60, high=0.70):
    """Multivariate drift: cross-validated AUC of the reference-vs-current classifier over time."""
    d = scored[scored["mv_auc"].notna()]
    fig = go.Figure()
    fig.add_hrect(y0=medium, y1=high, fillcolor=COLORS["medium"], opacity=0.07, line_width=0)
    fig.add_hrect(y0=high, y1=1.0, fillcolor=COLORS["high"], opacity=0.07, line_width=0)
    fig.add_trace(go.Scatter(x=d["step"], y=d["mv_auc"], mode="lines+markers", name="AUC",
                             line=dict(color="#a78bfa", width=2.4),
                             hovertemplate="batch %{x}<br>AUC %{y:.3f}<extra></extra>"))
    fig.add_hline(y=0.5, line_dash="dot", line_color="#64748b", annotation_text="0.5 = indistinguishable",
                  annotation_position="bottom left", annotation_font_color="#8fa3bf")
    fig.update_yaxes(range=[0.4, 1.0], title="Classifier AUC")
    fig.update_xaxes(title="Batch #")
    return fig


def performance_timeline(perf, metric, baseline=None):
    """Model performance on the most recent labelled rows, with the learned baseline."""
    x = pd.to_datetime(perf["ts"], unit="s")
    fig = go.Figure(go.Scatter(x=x, y=perf[metric], mode="lines+markers", name=metric,
                               line=dict(color="#34d399", width=2.4),
                               hovertemplate="%{x|%H:%M:%S}<br>" + metric + " %{y:.3f}<extra></extra>"))
    if baseline is not None:
        fig.add_hline(y=baseline, line_dash="dot", line_color="#cbd5e1",
                      annotation_text=f"baseline {baseline:.3f}", annotation_position="top left",
                      annotation_font_color="#cbd5e1")
    fig.update_yaxes(title=metric)
    fig.update_xaxes(title="Time labels arrived")
    return fig
