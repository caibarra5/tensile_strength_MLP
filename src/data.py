from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "tensile_stress_strain_clean.csv"
)

NUMERIC_PREDICTORS = [
    "strain_percent",
    "temperature_C",
    "crosshead_speed_m_per_s",
    "thickness_mm",
]

CATEGORICAL_PREDICTORS = [
    "material",
    "orientation_deg",
    "geometry",
]

FEATURE_COLUMNS = NUMERIC_PREDICTORS + CATEGORICAL_PREDICTORS
TARGET_COLUMN = "stress_MPa"
GROUP_COLUMN = "test_series_id"

ID_COLUMNS = [
    "test_series_id",
    "curve_id",
    "specimen_id",
    "point_index",
]

REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN] + ID_COLUMNS


def load_dataset(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the processed tensile-test CSV and check its required columns."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"The dataset is empty: {path}")

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    return df


def prepare_model_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Separate model features, stress target, grouping labels, and IDs."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    groups = df[GROUP_COLUMN].copy()
    identifiers = df[ID_COLUMNS].copy()

    checked_columns = FEATURE_COLUMNS + [TARGET_COLUMN, GROUP_COLUMN]
    missing_values = df[checked_columns].isna().sum()
    missing_values = missing_values[missing_values > 0]

    if not missing_values.empty:
        raise ValueError(
            "Missing values found in model data:\n"
            f"{missing_values.to_string()}"
        )

    return X, y, groups, identifiers