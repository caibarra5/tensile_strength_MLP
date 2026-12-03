from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "tensile_stress_strain_clean.csv"
)

METRIC_FILES = [
    ("linear_regression", "test",
     "results/metrics/linear_regression_test_metrics.csv"),
    ("random_forest", "validation",
     "results/metrics/random_forest_best_validation_metrics.csv"),
    ("random_forest", "test",
     "results/metrics/random_forest_test_metrics.csv"),
    ("mlp", "validation",
     "results/metrics/mlp_best_validation_metrics.csv"),
    ("mlp", "test",
     "results/metrics/mlp_test_metrics.csv"),
]

PREDICTION_FILES = [
    ("random_forest", "validation",
     "validation/random_forest_validation_predictions.csv"),
    ("mlp", "validation",
     "validation/mlp_validation_predictions.csv"),
    ("linear_regression", "test",
     "results/predictions/test/linear_regression_test_predictions.csv"),
    ("random_forest", "test",
     "results/predictions/test/random_forest_test_predictions.csv"),
    ("mlp", "test",
     "results/predictions/test/mlp_test_predictions.csv"),
]

ACTUAL_COLUMN_CANDIDATES = [
    "actual_stress_MPa",
    "y_true",
    "actual",
    "true_stress_MPa",
]

PREDICTED_COLUMN_CANDIDATES = [
    "predicted_stress_MPa",
    "y_pred",
    "predicted",
    "prediction",
]


def find_column(columns, candidates, description):
    for column in candidates:
        if column in columns:
            return column

    raise ValueError(
        f"Could not find the {description} column. "
        f"Available columns: {list(columns)}"
    )


def main():
    metric_frames = []

    for model, split, relative_path in METRIC_FILES:
        path = PROJECT_ROOT / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Missing metrics file: {path}")

        frame = pd.read_csv(path)
        frame["model"] = model
        frame["split"] = split
        metric_frames.append(frame)

    metrics = pd.concat(metric_frames, ignore_index=True)
    metrics_path = PROJECT_ROOT / "results" / "metrics" / "model_comparison.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(metrics_path, index=False)

    if not CLEAN_DATA_PATH.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {CLEAN_DATA_PATH}")

    clean = pd.read_csv(CLEAN_DATA_PATH)

    if not {"curve_id", "point_index", "strain_percent"}.issubset(clean.columns):
        raise ValueError(
            "Cleaned CSV must contain curve_id, point_index, and strain_percent."
        )

    curve_points = clean[
        ["curve_id", "point_index", "strain_percent"]
    ].drop_duplicates(["curve_id", "point_index"])

    prediction_frames = {"validation": [], "test": []}

    for model, split, relative_path in PREDICTION_FILES:
        path = PROJECT_ROOT / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Missing prediction file: {path}")

        frame = pd.read_csv(path)
        actual_column = find_column(
            frame.columns, ACTUAL_COLUMN_CANDIDATES, "actual stress"
        )
        predicted_column = find_column(
            frame.columns, PREDICTED_COLUMN_CANDIDATES, "predicted stress"
        )

        frame = frame.rename(
            columns={
                actual_column: "actual_stress_MPa",
                predicted_column: "predicted_stress_MPa",
            }
        )
        frame["model"] = model
        frame["split"] = split

        if not {"curve_id", "point_index"}.issubset(frame.columns):
            raise ValueError(
                f"{path} must contain curve_id and point_index."
            )

        if "strain_percent" not in frame.columns:
            frame = frame.merge(
                curve_points,
                on=["curve_id", "point_index"],
                how="left",
                validate="many_to_one",
            )

        if frame["strain_percent"].isna().any():
            raise ValueError(
                f"Could not match every prediction in {path} to strain values."
            )

        frame["residual_MPa"] = (
            frame["actual_stress_MPa"] - frame["predicted_stress_MPa"]
        )
        prediction_frames[split].append(frame)

    for split, frames in prediction_frames.items():
        combined = pd.concat(frames, ignore_index=True)
        output_path = (
            PROJECT_ROOT
            / "results"
            / "predictions"
            / split
            / f"all_models_{split}_predictions.csv"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(output_path, index=False)
        print(f"Saved {split} predictions: {output_path}")

    print(f"Saved combined metrics: {metrics_path}")


if __name__ == "__main__":
    main()