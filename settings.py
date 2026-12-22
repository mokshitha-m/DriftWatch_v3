"""User-configurable settings, persisted to settings.json next to the app."""

import json
from pathlib import Path

SETTINGS_PATH = Path(__file__).parent / "settings.json"

DEFAULTS = {
    "psi_medium": 0.10,          # PSI at which drift becomes "Medium"
    "psi_high": 0.25,            # PSI at which drift becomes "High"
    "alpha": 0.05,               # significance level for KS / Chi-square (after Holm correction)
    "default_window": 500,       # rolling window size for the Live Monitor (rows)
    "min_rows": 300,             # rows needed before the first live analysis
    "missing_threshold_pct": 5,  # raise a data-quality alert above this % missing
    "trend_alerts": True,        # early-warning alerts from PSI trend
    "toast_alerts": True,        # pop-up notifications for new live alerts
    "service_url": "http://127.0.0.1:8000",   # DriftWatch monitoring service (python -m server)
}


def load_settings():
    settings = dict(DEFAULTS)
    try:
        if SETTINGS_PATH.exists():
            stored = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            for key, default in DEFAULTS.items():
                if key in stored and isinstance(stored[key], type(default)):
                    settings[key] = stored[key]
                elif key in stored and isinstance(default, float) and isinstance(stored[key], int):
                    settings[key] = float(stored[key])
    except (OSError, ValueError):
        pass  # fall back to defaults if the file is missing or corrupt
    return settings


def validate_settings(settings):
    """Return a list of human-readable problems (empty list = valid)."""
    problems = []
    if settings["psi_medium"] >= settings["psi_high"]:
        problems.append("The Medium threshold must be lower than the High threshold.")
    if settings["min_rows"] > settings["default_window"]:
        problems.append("Minimum rows cannot exceed the rolling window size.")
    if not str(settings["service_url"]).startswith(("http://", "https://")):
        problems.append("The service URL must start with http:// or https://.")
    return problems


def save_settings(settings):
    try:
        SETTINGS_PATH.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        return True
    except OSError:
        return False
