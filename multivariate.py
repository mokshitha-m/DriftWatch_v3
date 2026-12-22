"""
Multivariate drift: features can each look stable while their *relationships* change.

* domain_classifier_drift : train a classifier to tell reference rows from current rows.
                            Cross-validated ROC AUC ~0.5 means "indistinguishable" (no drift);
                            AUC near 1.0 means the two datasets are easy to separate.
* correlation_shift       : which numeric feature pairs changed their correlation the most.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

# Heuristic AUC bands (no standard exists; documented as tunable defaults).
AUC_MEDIUM = 0.60
AUC_HIGH = 0.70


def classify_auc(auc, medium=AUC_MEDIUM, high=AUC_HIGH):
    if auc < medium:
        return "Low"
    if auc < high:
        return "Medium"
    return "High"


def _prepare(reference, current, features):
    both = pd.concat([reference[features], current[features]], ignore_index=True)
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(both[c])]
    categorical = [c for c in features if c not in numeric]
    for c in numeric:
        both[c] = both[c].fillna(both[c].median())
    for c in categorical:
        both[c] = both[c].astype(str).fillna("missing")
    X = pd.get_dummies(both, columns=categorical, dtype=float)
    return X, categorical


def domain_classifier_drift(reference, current, features=None, max_rows=1500,
                            n_splits=5, seed=0, medium=AUC_MEDIUM, high=AUC_HIGH):
    """Cross-validated AUC of 'is this row from the current data?'. Returns a dict."""
    features = list(features) if features is not None else list(reference.columns)
    n = min(len(reference), len(current), max_rows)
    if n < 50:
        return {"auc": float("nan"), "auc_std": float("nan"), "severity": "Unknown",
                "importances": pd.DataFrame(columns=["Feature", "Importance"]), "n_per_class": n}

    rng = np.random.default_rng(seed)
    ref = reference.iloc[rng.choice(len(reference), n, replace=False)]
    cur = current.iloc[rng.choice(len(current), n, replace=False)]

    X, categorical = _prepare(ref, cur, features)
    y = np.r_[np.zeros(n), np.ones(n)]

    aucs = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train, test in skf.split(X, y):
        model = RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                       random_state=seed, n_jobs=1)
        model.fit(X.iloc[train], y[train])
        aucs.append(roc_auc_score(y[test], model.predict_proba(X.iloc[test])[:, 1]))

    final = RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                   random_state=seed, n_jobs=1).fit(X, y)
    imp = pd.Series(final.feature_importances_, index=X.columns)
    rolled = {}
    for col, value in imp.items():
        origin = next((c for c in categorical if col.startswith(c + "_")), col)
        rolled[origin] = rolled.get(origin, 0.0) + float(value)
    importances = (pd.DataFrame({"Feature": list(rolled), "Importance": list(rolled.values())})
                   .sort_values("Importance", ascending=False).reset_index(drop=True))

    auc = float(np.mean(aucs))
    return {"auc": auc, "auc_std": float(np.std(aucs)), "severity": classify_auc(auc, medium, high),
            "importances": importances, "n_per_class": n}


def correlation_shift(reference, current, features=None, top=10):
    """Pairs of numeric features whose Pearson correlation changed the most."""
    features = list(features) if features is not None else list(reference.columns)
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(reference[c])]
    if len(numeric) < 2:
        return pd.DataFrame(columns=["Pair", "Reference corr", "Current corr", "Change"])
    ref_c = reference[numeric].corr()
    cur_c = current[numeric].corr()
    rows = []
    for i, a in enumerate(numeric):
        for b in numeric[i + 1:]:
            r, c = ref_c.loc[a, b], cur_c.loc[a, b]
            if np.isfinite(r) and np.isfinite(c):
                rows.append({"Pair": f"{a} – {b}", "Reference corr": r,
                             "Current corr": c, "Change": c - r})
    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=["Pair", "Reference corr", "Current corr", "Change"])
    return out.reindex(out["Change"].abs().sort_values(ascending=False).index).head(top).reset_index(drop=True)
