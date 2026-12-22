import pandas as pd
from pathlib import Path
from drift_detection import detect_drift

# Dataset folder
DATASET_DIR = Path("datasets/scenarios")

# Load reference dataset
reference = pd.read_csv(DATASET_DIR / "reference_1000.csv")

# Test scenarios
scenarios = [
    "no_drift",
    "low_drift",
    "medium_drift",
    "high_drift",
    "numerical_drift",
    "categorical_drift"
]

print("\n========== DRIFTWATCH SCENARIO TESTING ==========\n")

for scenario in scenarios:

    current = pd.read_csv(DATASET_DIR / f"{scenario}.csv")

    results = detect_drift(reference, current)

    print(f"\nSCENARIO: {scenario.upper()}")
    print("-" * 60)

    print(
        results[
    [
        "Feature",
        "Type",
        "PSI",
        "Severity",
        "P-Value",
        "Adjusted P-Value",
        "Statistical Drift"
    ]
]
        .to_string(index=False)
    )

print("\n========== TESTING COMPLETED ==========")