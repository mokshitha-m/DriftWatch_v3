"""Model-performance tracking for delayed labels (classification and regression)."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error


def compute_performance(task, y_true, y_pred):
    """Return a dict of metrics. task: 'classification' | 'regression'."""
    if len(y_true) == 0:
        return {}
    if task == "regression":
        yt = np.asarray(y_true, dtype=float)
        yp = np.asarray(y_pred, dtype=float)
        return {"mae": float(mean_absolute_error(yt, yp)),
                "rmse": float(np.sqrt(mean_squared_error(yt, yp)))}
    yt = np.asarray([str(v) for v in y_true])
    yp = np.asarray([str(v) for v in y_pred])
    return {"accuracy": float(accuracy_score(yt, yp)),
            "f1_macro": float(f1_score(yt, yp, average="macro", zero_division=0))}


# Which metric is "the" headline metric, and in which direction is worse.
PRIMARY = {"classification": ("accuracy", "higher_is_better"),
           "regression": ("mae", "lower_is_better")}


def degradation(task, baseline, current, tolerance=0.10):
    """
    Relative degradation of the headline metric vs a baseline.
    Returns (degraded: bool, relative_change: float) where relative_change > 0 means worse.
    """
    metric, direction = PRIMARY[task]
    if metric not in baseline or metric not in current or baseline[metric] == 0:
        return False, 0.0
    if direction == "higher_is_better":
        change = (baseline[metric] - current[metric]) / baseline[metric]
    else:
        change = (current[metric] - baseline[metric]) / baseline[metric]
    return change > tolerance, float(change)
