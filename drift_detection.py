"""
DriftWatch drift-detection engine.

Original features (unchanged output columns):
    KS test / Chi-square test, PSI, Holm-Bonferroni correction, severity.

Added in v2:
    * Jensen-Shannon divergence (bounded 0-1, symmetric)
    * Mean shift in reference standard deviations (numerical features)
    * psi_breakdown(): per-bin PSI contributions for the Feature Explorer
    * stability_score(): single 0-100 health number for dashboards
    * trend_forecast(): linear-trend early warning on a PSI history
"""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency
from scipy.spatial.distance import jensenshannon

EPSILON = 0.000001
PSI_MEDIUM = 0.10
PSI_HIGH = 0.25


# --------------------------------------------------------------------------
# Severity + multiple-testing correction
# --------------------------------------------------------------------------
def classify_drift(psi, medium=PSI_MEDIUM, high=PSI_HIGH):
    """Classify drift severity using PSI thresholds."""
    if psi < medium:
        return "Low"
    elif psi < high:
        return "Medium"
    return "High"


def holm_correction(p_values):
    """Apply Holm-Bonferroni correction to multiple p-values."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p_values), np.nan)

    valid_indices = np.where(np.isfinite(p_values))[0]
    if len(valid_indices) == 0:
        return adjusted

    valid_p = p_values[valid_indices]
    sorted_indices = np.argsort(valid_p)
    sorted_p = valid_p[sorted_indices]
    m = len(sorted_p)

    adjusted_sorted = np.maximum.accumulate((m - np.arange(m)) * sorted_p)
    adjusted_sorted = np.clip(adjusted_sorted, 0, 1)

    adjusted[valid_indices[sorted_indices]] = adjusted_sorted
    return adjusted


# --------------------------------------------------------------------------
# Binning helpers (shared by PSI, JS divergence and the breakdown table)
# --------------------------------------------------------------------------
def _smooth(pct):
    pct = pct + EPSILON
    return pct / pct.sum()


def _numerical_proportions(reference, current):
    """Reference-decile bins -> (labels, ref_pct, cur_pct) or None."""
    reference = reference.dropna()
    current = current.dropna()
    if reference.empty or current.empty:
        return None

    bins = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))
    if len(bins) < 2:
        value = reference.iloc[0]
        bins = np.array([-np.inf, value, np.inf])
    else:
        bins[0] = -np.inf
        bins[-1] = np.inf

    ref_bins = pd.cut(reference, bins=bins, include_lowest=True)
    cur_bins = pd.cut(current, bins=bins, include_lowest=True)

    ref_counts = ref_bins.value_counts().sort_index()
    cur_counts = cur_bins.value_counts().reindex(ref_counts.index, fill_value=0)

    ref_pct = _smooth(ref_counts / len(reference))
    cur_pct = _smooth(cur_counts / len(current))
    labels = [str(i) for i in ref_counts.index]
    return labels, ref_pct.values, cur_pct.values


def _categorical_proportions(reference, current):
    reference = reference.dropna()
    current = current.dropna()
    if reference.empty or current.empty:
        return None

    categories = sorted(set(reference.unique()) | set(current.unique()), key=str)
    ref_counts = reference.value_counts().reindex(categories, fill_value=0)
    cur_counts = current.value_counts().reindex(categories, fill_value=0)

    ref_pct = _smooth(ref_counts / len(reference))
    cur_pct = _smooth(cur_counts / len(current))
    return [str(c) for c in categories], ref_pct.values, cur_pct.values


def _psi_value(ref_pct, cur_pct):
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def numerical_psi(reference, current):
    props = _numerical_proportions(reference, current)
    if props is None:
        return np.nan
    return _psi_value(props[1], props[2])


def categorical_psi(reference, current):
    props = _categorical_proportions(reference, current)
    if props is None:
        return np.nan
    return _psi_value(props[1], props[2])


def js_divergence(ref_pct, cur_pct):
    """Jensen-Shannon divergence in [0, 1] (base-2)."""
    return float(jensenshannon(ref_pct, cur_pct, base=2) ** 2)


def psi_breakdown(reference, current, column):
    """Per-bin / per-category PSI contribution table for one feature."""
    is_numeric = pd.api.types.is_numeric_dtype(reference[column])
    props = (
        _numerical_proportions(reference[column], current[column])
        if is_numeric
        else _categorical_proportions(reference[column], current[column])
    )
    if props is None:
        return pd.DataFrame(columns=["Bin", "Reference %", "Current %", "PSI Contribution"])

    labels, ref_pct, cur_pct = props
    contribution = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    return pd.DataFrame({
        "Bin": labels,
        "Reference %": ref_pct * 100,
        "Current %": cur_pct * 100,
        "PSI Contribution": contribution,
    })


# --------------------------------------------------------------------------
# Main detection function
# --------------------------------------------------------------------------
def detect_drift(reference, current, psi_medium=PSI_MEDIUM, psi_high=PSI_HIGH, alpha=0.05):
    """Run KS / Chi-square + PSI per feature. Thresholds and alpha are configurable."""
    results = []

    numerical = reference.select_dtypes(include="number").columns
    categorical = reference.select_dtypes(exclude="number").columns

    for column in numerical:
        ref = reference[column].dropna()
        cur = current[column].dropna()
        if ref.empty or cur.empty:
            continue

        ks_stat, p_value = ks_2samp(ref, cur)
        props = _numerical_proportions(reference[column], current[column])
        psi = _psi_value(props[1], props[2])
        ref_std = ref.std(ddof=0)
        shift = (cur.mean() - ref.mean()) / ref_std if ref_std > 0 else np.nan

        results.append({
            "Feature": column,
            "Type": "Numerical",
            "KS Statistic": ks_stat,
            "P-Value": p_value,
            "PSI": psi,
            "JS Divergence": js_divergence(props[1], props[2]),
            "Mean Shift (σ)": shift,
            "Severity": classify_drift(psi, psi_medium, psi_high),
            "Statistical Drift": p_value < alpha,
        })

    for column in categorical:
        ref = reference[column].dropna()
        cur = current[column].dropna()
        if ref.empty or cur.empty:
            continue

        categories = sorted(set(ref.unique()) | set(cur.unique()), key=str)
        if len(categories) < 2:
            continue

        ref_counts = ref.value_counts().reindex(categories, fill_value=0)
        cur_counts = cur.value_counts().reindex(categories, fill_value=0)
        contingency_table = np.array([ref_counts.values, cur_counts.values])

        chi_stat, p_value, _, expected = chi2_contingency(
            contingency_table, correction=False
        )
        props = _categorical_proportions(reference[column], current[column])
        psi = _psi_value(props[1], props[2])

        results.append({
            "Feature": column,
            "Type": "Categorical",
            "Chi-Square": chi_stat,
            "P-Value": p_value,
            "PSI": psi,
            "JS Divergence": js_divergence(props[1], props[2]),
            "Severity": classify_drift(psi, psi_medium, psi_high),
            "Statistical Drift": p_value < alpha,
            "Low Expected Counts": bool((expected < 5).any()),
        })

    results_df = pd.DataFrame(results)

    if not results_df.empty:
        results_df["Adjusted P-Value"] = holm_correction(results_df["P-Value"].values)
        results_df["Statistical Drift"] = results_df["Adjusted P-Value"] < alpha

    return results_df


# --------------------------------------------------------------------------
# Dashboard helpers
# --------------------------------------------------------------------------
def stability_score(results_df, psi_medium=PSI_MEDIUM, psi_high=PSI_HIGH):
    """
    0-100 health score (100 = perfectly stable), driven by the worst feature.
    Piecewise-linear so it lines up with the severity bands:
        PSI 0 .. medium            (Low)    -> 100 .. 67
        PSI medium .. high         (Medium) ->  67 .. 33
        PSI high .. 2 x high       (High)   ->  33 ..  0   (saturates)
    """
    if results_df is None or results_df.empty:
        return 100.0
    worst = float(results_df["PSI"].max())
    if worst <= psi_medium:
        score = 100.0 - (worst / psi_medium) * 33.3
    elif worst <= psi_high:
        score = 66.7 - ((worst - psi_medium) / (psi_high - psi_medium)) * 33.4
    else:
        score = 33.3 - min(1.0, (worst - psi_high) / psi_high) * 33.3
    return round(max(0.0, score), 1)


def trend_forecast(psi_history, horizon=10, lookback=8, high=PSI_HIGH):
    """
    Fit a straight line to the last `lookback` PSI points.
    Returns dict(slope, steps_to_high) where steps_to_high is None if the
    trend is flat/falling or PSI is already >= the High threshold.
    """
    values = np.asarray(psi_history, dtype=float)
    values = values[np.isfinite(values)][-lookback:]
    if len(values) < 4:
        return {"slope": 0.0, "steps_to_high": None}

    x = np.arange(len(values))
    slope, intercept = np.polyfit(x, values, 1)
    current = values[-1]

    if current >= high or slope <= 1e-4:
        return {"slope": float(slope), "steps_to_high": None}

    steps = (high - current) / slope
    return {
        "slope": float(slope),
        "steps_to_high": int(np.ceil(steps)) if steps <= horizon else None,
    }
