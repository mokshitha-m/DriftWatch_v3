"""Plain-English summaries and a standalone, shareable HTML drift report."""

import html
from datetime import datetime

import pandas as pd


def summarize(results):
    """One-paragraph plain-English summary of a detect_drift() result (HTML-safe text)."""
    total = len(results)
    high = results[results["Severity"] == "High"]
    medium = results[results["Severity"] == "Medium"]
    stat = int(results["Statistical Drift"].sum())

    if total == 0:
        return "No features were available for analysis."

    worst = results.loc[results["PSI"].idxmax()]
    parts = [
        f"<b>{len(high)}</b> of {total} features show <b>High</b> drift and "
        f"<b>{len(medium)}</b> show <b>Medium</b> drift (PSI-based).",
        f"The largest shift is in <b>{html.escape(str(worst['Feature']))}</b> "
        f"(PSI {worst['PSI']:.3f}).",
        f"After Holm–Bonferroni correction, statistical tests flag <b>{stat}</b> of {total} features.",
    ]
    if stat > len(high) + len(medium):
        parts.append(
            "Some features are statistically significant but small in magnitude — "
            "with large samples, tiny shifts become significant, so use PSI to judge impact."
        )
    return " ".join(parts)


def build_report_html(results, ref_rows, cur_rows, label,
                      psi_medium=0.10, psi_high=0.25, alpha=0.05):
    """Self-contained HTML report (no external assets)."""
    display = results.copy()
    for col in display.select_dtypes(include="number").columns:
        display[col] = display[col].round(4)

    table = display.to_html(index=False, border=0, classes="t", escape=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    summary = summarize(results)

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>DriftWatch Report</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:32px auto;color:#1e293b;padding:0 16px}}
h1{{margin-bottom:0}} .sub{{color:#64748b;margin-top:4px}}
.box{{background:#eff6ff;border:1px solid #bfdbfe;border-radius:10px;padding:14px 18px;margin:18px 0}}
table.t{{border-collapse:collapse;width:100%;font-size:13px}}
table.t th{{background:#0f172a;color:#fff;text-align:left;padding:8px}}
table.t td{{border-bottom:1px solid #e2e8f0;padding:7px 8px}}
.note{{color:#475569;font-size:13px;margin-top:20px}}
</style></head><body>
<h1>DriftWatch – Drift Report</h1>
<div class="sub">Generated {now} · Source: {html.escape(label)} ·
Reference rows: {ref_rows:,} · Current rows: {cur_rows:,}</div>
<div class="box">{summary}</div>
<h3>Feature results</h3>
{table}
<p class="note"><b>Method.</b> KS test (numerical) and Chi-square test (categorical), Holm–Bonferroni
corrected (α = {alpha:g}); PSI severity: &lt;{psi_medium:g} Low, {psi_medium:g}–&lt;{psi_high:g} Medium,
≥{psi_high:g} High.<br>
<b>Caution.</b> Statistical significance is not the same as practical importance, and detected data drift
does not by itself prove that model performance has degraded.</p>
</body></html>"""
