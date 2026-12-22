import numpy as np
import pandas as pd
from pathlib import Path

# Make the experiments reproducible
np.random.seed(42)

# Dataset location
DATASET_DIR = Path("datasets/scenarios")
DATASET_DIR.mkdir(parents=True, exist_ok=True)

# Number of records
ROWS = 1000


def generate_reference_data():
    """Generate the baseline reference dataset."""

    data = {
        "age": np.random.normal(30, 5, ROWS),
        "monthly_spend": np.random.normal(2000, 400, ROWS),
        "sessions": np.random.normal(20, 5, ROWS),
        "plan_type": np.random.choice(
            ["Basic", "Premium"], ROWS, p=[0.6, 0.4]
        ),
        "region": np.random.choice(
            ["North", "South", "East", "West"],
            ROWS,
            p=[0.25, 0.25, 0.25, 0.25]
        )
    }

    df = pd.DataFrame(data)

    # Keep values realistic and readable
    df["age"] = df["age"].clip(18, 65).round(0).astype(int)
    df["monthly_spend"] = df["monthly_spend"].clip(100, 5000).round(2)
    df["sessions"] = df["sessions"].clip(1, 60).round(0).astype(int)

    return df


def generate_current_data(reference, scenario):
    """Generate a current dataset for a selected drift scenario."""

    current = reference.copy()

    if scenario == "no_drift":
        current = generate_reference_data()

    elif scenario == "low_drift":
        current["monthly_spend"] += 40
        current["plan_type"] = np.random.choice(
            ["Basic", "Premium"], ROWS, p=[0.55, 0.45]
        )

    elif scenario == "medium_drift":
    
        current["monthly_spend"] += 180
        current["plan_type"] = np.random.choice(
            ["Basic", "Premium"], ROWS, p=[0.4, 0.6]
        )

    elif scenario == "high_drift":
        current["age"] += 10
        current["monthly_spend"] += 900
        current["sessions"] += 12
        current["plan_type"] = np.random.choice(
            ["Basic", "Premium"], ROWS, p=[0.1, 0.9]
        )
        current["region"] = np.random.choice(
            ["North", "South", "East", "West"],
            ROWS,
            p=[0.05, 0.75, 0.1, 0.1]
        )

    elif scenario == "numerical_drift":
        current["age"] += 7
        current["monthly_spend"] += 600
        current["sessions"] += 8

    elif scenario == "categorical_drift":
        current["plan_type"] = np.random.choice(
            ["Basic", "Premium"], ROWS, p=[0.15, 0.85]
        )
        current["region"] = np.random.choice(
            ["North", "South", "East", "West"],
            ROWS,
            p=[0.1, 0.6, 0.2, 0.1]
        )

    # Keep numerical values within reasonable ranges
    current["age"] = current["age"].clip(18, 65).round(0).astype(int)
    current["monthly_spend"] = current["monthly_spend"].clip(100, 5000).round(2)
    current["sessions"] = current["sessions"].clip(1, 60).round(0).astype(int)

    return current


def main():
    scenarios = [
        "no_drift",
        "low_drift",
        "medium_drift",
        "high_drift",
        "numerical_drift",
        "categorical_drift"
    ]

    # Generate and save the common reference dataset
    reference = generate_reference_data()
    reference.to_csv(DATASET_DIR / "reference_1000.csv", index=False)

    print("Reference dataset generated:", reference.shape)

    # Generate all six current datasets
    for scenario in scenarios:
        current = generate_current_data(reference, scenario)

        file_path = DATASET_DIR / f"{scenario}.csv"
        current.to_csv(file_path, index=False)

        print(f"{scenario}.csv generated:", current.shape)

    print("\nAll datasets generated successfully!")


if __name__ == "__main__":
    main()