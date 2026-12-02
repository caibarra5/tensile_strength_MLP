from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_dataset, prepare_model_data
from src.evaluation import evaluate_predictions
from src.preprocessing import make_preprocessor
from src.splitting import make_grouped_splits


def main():
    df = load_dataset()
    X, y, groups, identifiers = prepare_model_data(df)

    # Keep all rows from each test series together.
    splits = make_grouped_splits(groups)
    train_idx = splits["train"]
    test_idx = splits["test"]

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]
    test_identifiers = identifiers.iloc[test_idx].reset_index(drop=True)

    model = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(scale_numeric=True)),
            ("regressor", LinearRegression(fit_intercept=True)),
        ]
    )

    model.fit(X_train, y_train)
    test_predictions = model.predict(X_test)

    metrics, predictions = evaluate_predictions(
        model_name="linear_regression",
        y_true=y_test,
        y_pred=test_predictions,
        identifiers=test_identifiers,
        split="test",
    )

    model_path = PROJECT_ROOT / "results" / "models" / "linear_regression.joblib"
    metrics_path = (
        PROJECT_ROOT
        / "results"
        / "metrics"
        / "linear_regression_test_metrics.csv"
    )
    predictions_path = (
        PROJECT_ROOT
        / "results"
        / "predictions"
        / "test"
        / "linear_regression_test_predictions.csv"
    )

    for path in (model_path, metrics_path, predictions_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    predictions.to_csv(predictions_path, index=False)

    print("Linear regression test metrics:")
    print(f"  RMSE: {metrics['RMSE_MPa']:.3f} MPa")
    print(f"  MAE:  {metrics['MAE_MPa']:.3f} MPa")
    print(f"  R²:   {metrics['R2']:.4f}")
    print(f"Saved model:       {model_path}")
    print(f"Saved metrics:     {metrics_path}")
    print(f"Saved predictions: {predictions_path}")


if __name__ == "__main__":
    main()