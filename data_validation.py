import pandas as pd


def validate_datasets(reference, current):

    errors = []
    warnings = []

    # Check whether datasets are empty
    if reference.empty or current.empty:
        errors.append("One or both datasets are empty.")

    # Check duplicate column names
    if not reference.columns.is_unique or not current.columns.is_unique:
        errors.append("Duplicate column names found.")

    # Check whether columns match
    if set(reference.columns) != set(current.columns):
        errors.append("Dataset columns do not match.")

    if errors:
        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings
        }

    # Check data types
    for column in reference.columns:
        ref_numeric = pd.api.types.is_numeric_dtype(reference[column])
        cur_numeric = pd.api.types.is_numeric_dtype(current[column])

        if ref_numeric != cur_numeric:
            errors.append(f"Data type mismatch in column: {column}")

    if errors:
        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings
        }

    # Identify numerical and categorical columns
    numerical_columns = reference.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = reference.select_dtypes(
        exclude="number"
    ).columns.tolist()

    # Check missing values
    reference_missing = reference.isnull().sum().to_dict()
    current_missing = current.isnull().sum().to_dict()

    if reference.isnull().values.any():
        warnings.append("Missing values found in reference dataset.")

    if current.isnull().values.any():
        warnings.append("Missing values found in current dataset.")

    # Check duplicate rows
    reference_duplicates = int(reference.duplicated().sum())
    current_duplicates = int(current.duplicated().sum())

    if reference_duplicates > 0 or current_duplicates > 0:
        warnings.append("Duplicate rows found in datasets.")

    return {
        "valid": True,
        "errors": [],
        "warnings": warnings,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "reference_missing": reference_missing,
        "current_missing": current_missing,
        "reference_duplicates": reference_duplicates,
        "current_duplicates": current_duplicates
    }