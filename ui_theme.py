"""Look-and-feel for DriftWatch: CSS, KPI cards, badges, alert feed, Plotly styling."""

import html

import streamlit as st

COLORS = {
    "bg": "#0b1120",
    "panel": "#111a2e",
    "border": "#1f2c47",
    "text": "#e2e8f0",
    "muted": "#8fa3bf",
    "accent": "#38bdf8",
    "low": "#22c55e",
    "medium": "#f59e0b",
    "high": "#ef4444",
}
SEVERITY_COLORS = {"Low": COLORS["low"], "Medium": COLORS["medium"], "High": COLORS["high"]}
FEATURE_PALETTE = ["#38bdf8", "#a78bfa", "#34d399", "#fb923c", "#f472b6", "#facc15", "#60a5fa"]

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, .stApp { font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 85% -10%, #14233f 0%, #0b1120 55%); color: #e2e8f0; }
[data-testid="stMainBlockContainer"], .block-container { padding-top: 1.6rem; max-width: 1400px; }
[data-testid="stSidebar"] { background: #0e1626; border-right: 1px solid #1f2c47; }
[data-testid="stHeader"] { background: transparent; }
h1, h2, h3, h4 { color: #f1f5f9; letter-spacing: -0.01em; }

/* ---------- hero ---------- */
.dw-hero { display:flex; justify-content:space-between; align-items:flex-end; gap:16px;
           margin-bottom: 1.1rem; padding-bottom: 0.9rem; border-bottom: 1px solid #1f2c47; }
.dw-hero h1 { margin:0; font-size: 1.85rem; font-weight: 700; }
.dw-hero p  { margin:2px 0 0 0; color:#8fa3bf; font-size: 0.95rem; }

/* ---------- pills ---------- */
.pill { display:inline-block; padding: 4px 12px; border-radius: 999px; font-size: 0.78rem;
        font-weight: 600; letter-spacing: .04em; border:1px solid transparent; white-space:nowrap; }
.pill-live   { background: rgba(34,197,94,.12);  color:#4ade80; border-color: rgba(34,197,94,.35); }
.pill-paused { background: rgba(148,163,184,.12); color:#cbd5e1; border-color: rgba(148,163,184,.3); }
.pill-warm   { background: rgba(56,189,248,.12); color:#7dd3fc; border-color: rgba(56,189,248,.35); }
.pill-done   { background: rgba(167,139,250,.12); color:#c4b5fd; border-color: rgba(167,139,250,.35); }
.pill-live::before { content:""; display:inline-block; width:8px; height:8px; margin-right:7px;
        border-radius:50%; background:#22c55e; animation: dwpulse 1.4s infinite; }
@keyframes dwpulse { 0%{box-shadow:0 0 0 0 rgba(34,197,94,.6);} 70%{box-shadow:0 0 0 8px rgba(34,197,94,0);} 100%{box-shadow:0 0 0 0 rgba(34,197,94,0);} }

/* ---------- KPI cards ---------- */
.kpi { background: linear-gradient(180deg, #131f38 0%, #101a30 100%); border:1px solid #1f2c47;
       border-radius: 14px; padding: 16px 18px; height: 100%; position: relative; overflow: hidden; }
.kpi::before { content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background:#38bdf8; }
.kpi-good::before { background:#22c55e; } .kpi-warn::before { background:#f59e0b; }
.kpi-bad::before  { background:#ef4444; } .kpi-neutral::before { background:#475569; }
.kpi-label { color:#8fa3bf; font-size:.74rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase; }
.kpi-value { color:#fff; font-size:1.95rem; font-weight:700; line-height:1.15; margin-top:4px; }
.kpi-sub   { color:#8fa3bf; font-size:.8rem; margin-top:2px; min-height:1.1em; }

/* ---------- severity badges ---------- */
.badge { padding:2px 10px; border-radius:6px; font-size:.75rem; font-weight:600; }
.badge-Low    { background:rgba(34,197,94,.15);  color:#4ade80; }
.badge-Medium { background:rgba(245,158,11,.15); color:#fbbf24; }
.badge-High   { background:rgba(239,68,68,.15);  color:#f87171; }

/* ---------- alert feed ---------- */
.feed { display:flex; flex-direction:column; gap:8px; max-height: 330px; overflow-y:auto; padding-right:4px; }
.feed-item { display:flex; gap:10px; align-items:flex-start; background:#101a30; border:1px solid #1f2c47;
             border-radius:10px; padding:9px 12px; }
.feed-dot { width:9px; height:9px; border-radius:50%; margin-top:6px; flex:0 0 9px; }
.lvl-critical .feed-dot { background:#ef4444; } .lvl-warning .feed-dot { background:#f59e0b; }
.lvl-info .feed-dot { background:#38bdf8; }     .lvl-resolved .feed-dot { background:#22c55e; }
.lvl-critical { border-color: rgba(239,68,68,.35); }
.feed-msg  { color:#e2e8f0; font-size:.86rem; line-height:1.35; }
.feed-meta { color:#7186a3; font-size:.72rem; margin-top:1px; }
.feed-empty { color:#7186a3; font-size:.88rem; padding:18px 4px; }

/* ---------- misc ---------- */
.insight { background:rgba(56,189,248,.07); border:1px solid rgba(56,189,248,.28); border-radius:12px;
           padding:14px 18px; color:#dbeafe; font-size:.93rem; line-height:1.55; }
.section-title { font-size:1.02rem; font-weight:600; color:#f1f5f9; margin: 4px 0 8px 0; }
.section-sub { color:#8fa3bf; font-size:.82rem; margin-top:-6px; margin-bottom:8px; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color:#1f2c47 !important; border-radius:14px !important; background: rgba(17,26,46,.55); }
[data-testid="stMetric"] { background:#101a30; border:1px solid #1f2c47; border-radius:12px; padding:12px 16px; }
[data-testid="stDataFrame"] { border:1px solid #1f2c47; border-radius:12px; overflow:hidden; }
.stDownloadButton button, .stButton button { border-radius:10px; font-weight:600; }

/* ---------- app bar / breadcrumb ---------- */
.crumb { color:#6f86a8; font-size:.78rem; letter-spacing:.06em; text-transform:uppercase; margin-bottom:2px; }
.crumb b { color:#38bdf8; font-weight:600; }
.chips { display:flex; gap:8px; flex-wrap:wrap; justify-content:flex-end; }
.pill-alert-bad  { background: rgba(239,68,68,.14); color:#fca5a5; border-color: rgba(239,68,68,.4); }
.pill-alert-warn { background: rgba(245,158,11,.14); color:#fcd34d; border-color: rgba(245,158,11,.4); }
.pill-ok         { background: rgba(34,197,94,.12); color:#86efac; border-color: rgba(34,197,94,.3); }

/* ---------- empty states ---------- */
.empty { text-align:center; padding: 34px 20px; border:1px dashed #2a3d5f; border-radius:14px;
         background: rgba(16,26,48,.5); }
.empty .ico { font-size: 2.2rem; margin-bottom: 6px; }
.empty .t { color:#f1f5f9; font-weight:600; font-size:1.05rem; }
.empty .d { color:#8fa3bf; font-size:.9rem; margin-top:4px; max-width:520px; margin-left:auto; margin-right:auto; }

/* ---------- step cards ---------- */
.step { background:#101a30; border:1px solid #1f2c47; border-radius:14px; padding:16px 18px; height:100%; }
.step .n { width:28px; height:28px; border-radius:50%; background:rgba(56,189,248,.15); color:#38bdf8;
           font-weight:700; display:flex; align-items:center; justify-content:center; margin-bottom:8px; }
.step .t { color:#f1f5f9; font-weight:600; }
.step .d { color:#8fa3bf; font-size:.86rem; margin-top:3px; line-height:1.45; }

/* ---------- pipeline diagram ---------- */
.pipe { display:flex; align-items:stretch; gap:6px; flex-wrap:wrap; }
.pipe .node { flex:1 1 130px; background:#101a30; border:1px solid #1f2c47; border-radius:12px; padding:12px 14px; }
.pipe .node b { color:#e2e8f0; font-size:.88rem; display:block; }
.pipe .node span { color:#8fa3bf; font-size:.76rem; line-height:1.35; display:block; margin-top:2px; }
.pipe .arrow { color:#38bdf8; align-self:center; font-size:1.2rem; }

/* ---------- hero banner ---------- */
.banner { background: linear-gradient(120deg, rgba(56,189,248,.14), rgba(167,139,250,.10) 60%, rgba(251,113,133,.08));
          border:1px solid #27406a; border-radius:16px; padding:22px 26px; }
.banner h2 { margin:0 0 4px 0; font-size:1.35rem; }
.banner p  { margin:0; color:#b6c6dd; font-size:.95rem; line-height:1.55; max-width: 760px; }
.tag-new { background:rgba(56,189,248,.18); color:#7dd3fc; font-size:.65rem; font-weight:700; letter-spacing:.06em;
           padding:1px 7px; border-radius:5px; margin-left:8px; vertical-align:middle; }

/* ---------- sidebar polish ---------- */
[data-testid="stSidebarNav"] a { border-radius:10px; }
.side-card { background:#101a30; border:1px solid #1f2c47; border-radius:12px; padding:10px 12px; margin-bottom:8px;
             font-size:.82rem; color:#b6c6dd; }
.side-card b { color:#f1f5f9; }
.side-label { color:#6f86a8; font-size:.68rem; font-weight:600; letter-spacing:.09em; text-transform:uppercase; margin-bottom:3px; }
</style>
"""


def inject_css():
    st.markdown(_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------
def hero(title, subtitle, right_html="", crumb=None):
    crumb_html = (f'<div class="crumb">DriftWatch &nbsp;›&nbsp; <b>{html.escape(crumb)}</b></div>'
                  if crumb else "")
    st.markdown(
        f'<div class="dw-hero"><div>{crumb_html}<h1>{html.escape(title)}</h1>'
        f'<p>{html.escape(subtitle)}</p></div><div class="chips">{right_html}</div></div>',
        unsafe_allow_html=True,
    )


def pill(kind, text):
    return f'<span class="pill pill-{kind}">{html.escape(text)}</span>'


def kpi(label, value, sub="", tone="info"):
    return (
        f'<div class="kpi kpi-{tone}"><div class="kpi-label">{html.escape(str(label))}</div>'
        f'<div class="kpi-value">{html.escape(str(value))}</div>'
        f'<div class="kpi-sub">{html.escape(str(sub))}</div></div>'
    )


def kpi_row(cards):
    """cards: list of (label, value, sub, tone)."""
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        col.markdown(kpi(*card), unsafe_allow_html=True)


def badge(severity):
    return f'<span class="badge badge-{severity}">{severity}</span>'


def section(title, sub=None):
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>', unsafe_allow_html=True)
    if sub:
        st.markdown(f'<div class="section-sub">{html.escape(sub)}</div>', unsafe_allow_html=True)


def insight(text_html):
    st.markdown(f'<div class="insight">{text_html}</div>', unsafe_allow_html=True)


def alert_feed(alerts, limit=10, ack_id=None):
    """alerts: list of dict (see DriftMonitor._log), newest last.
    With ack_id, alerts newer than that id are tagged NEW."""
    if not alerts:
        return '<div class="feed-empty">No alerts yet — the stream looks stable.</div>'
    items = []
    for a in list(reversed(alerts))[:limit]:
        new = ack_id is not None and a.get("id", 0) > ack_id
        tag = '<span class="tag-new">NEW</span>' if new else ""
        items.append(
            f'<div class="feed-item lvl-{a["level"]}"><div class="feed-dot"></div><div>'
            f'<div class="feed-msg">{html.escape(a["message"])}{tag}</div>'
            f'<div class="feed-meta">batch {a["step"]} · {a["time"].strftime("%H:%M:%S")} · '
            f'{html.escape(a["level"])}</div></div></div>'
        )
    return f'<div class="feed">{"".join(items)}</div>'


def empty_state(icon, title, text):
    st.markdown(
        f'<div class="empty"><div class="ico">{icon}</div>'
        f'<div class="t">{html.escape(title)}</div><div class="d">{html.escape(text)}</div></div>',
        unsafe_allow_html=True,
    )


def step_card(number, title, text):
    return (f'<div class="step"><div class="n">{number}</div>'
            f'<div class="t">{html.escape(title)}</div><div class="d">{html.escape(text)}</div></div>')


def pipeline():
    nodes = [
        ("Reference data", "The healthy baseline your model or report was built on"),
        ("Incoming window", "The most recent rows, compared on every refresh"),
        ("Statistical tests", "KS (numbers) and Chi-square (categories), corrected for multiple tests"),
        ("PSI severity", "How big is the shift? Low, Medium or High"),
        ("Alerts", "Escalations, early warnings and data-quality issues"),
    ]
    parts = []
    for i, (t, d) in enumerate(nodes):
        parts.append(f'<div class="node"><b>{html.escape(t)}</b><span>{html.escape(d)}</span></div>')
        if i < len(nodes) - 1:
            parts.append('<div class="arrow">→</div>')
    st.markdown(f'<div class="pipe">{"".join(parts)}</div>', unsafe_allow_html=True)


def style_fig(fig, height=340, legend=True):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=36, b=10),
        font=dict(family="Inter, system-ui, sans-serif", color="#cbd5e1", size=12),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#0e1626", font_size=12),
    )
    fig.update_xaxes(gridcolor="#1a2640", zeroline=False, linecolor="#1f2c47")
    fig.update_yaxes(gridcolor="#1a2640", zeroline=False, linecolor="#1f2c47")
    return fig


def show(fig, key, height=340, legend=True):
    st.plotly_chart(
        style_fig(fig, height, legend), theme=None, width="stretch", key=key
    )
