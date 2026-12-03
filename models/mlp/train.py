from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.model_selection import ParameterGrid
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_dataset, prepare_model_data
from src.evaluation import evaluate_predictions
from src.preprocessing import make_preprocessor
from src.splitting import RANDOM_SEED, make_grouped_splits
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler


PARAM_GRID = {
    "hidden_layer_sizes": [(64,), (64, 32), (128, 64)],
    "alpha": [0.0001, 0.01],
    "learning_rate_init": [0.001, 0.0001],
}


def make_model(params):
    pipeline = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(scale_numeric=True)),
            (
                "regressor",
                MLPRegressor(
                    **params,
                    activation="relu",
                    solver="adam",
                    batch_size=256,
                    max_iter=2000,
                    early_stopping=False,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )

    return TransformedTargetRegressor(
        regressor=pipeline,
        transformer=StandardScaler(),
    )


def main():
    df = load_dataset()
    X, y, groups, identifiers = prepare_model_data(df)

    # Reuse the same seed and grouped split used by the other models.
    splits = make_grouped_splits(groups)

    train_idx = splits["train"]
    validation_idx = splits["validation"]
    test_idx = splits["test"]

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    X_validation = X.iloc[validation_idx]
    y_validation = y.iloc[validation_idx]
    validation_identifiers = (
        identifiers.iloc[validation_idx].reset_index(drop=True)
    )

    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]
    test_identifiers = identifiers.iloc[test_idx].reset_index(drop=True)

    tuning_results = []
    best_model = None
    best_params = None
    best_validation_metrics = None
    best_validation_predictions = None

    for params in ParameterGrid(PARAM_GRID):
        model = make_model(params)
        model.fit(X_train, y_train)

        validation_predictions = model.predict(X_validation)
        validation_metrics, prediction_data = evaluate_predictions(
            model_name="mlp",
            y_true=y_validation,
            y_pred=validation_predictions,
            identifiers=validation_identifiers,
            split="validation",
        )

        tuning_results.append({**params, **validation_metrics})

        if (
            best_validation_metrics is None
            or validation_metrics["RMSE_MPa"]
            < best_validation_metrics["RMSE_MPa"]
        ):
            best_model = model
            best_params = params
            best_validation_metrics = validation_metrics
            best_validation_predictions = prediction_data

    # Evaluate the selected configuration on the held-out test set.
    test_predictions = best_model.predict(X_test)
    test_metrics, test_prediction_data = evaluate_predictions(
        model_name="mlp",
        y_true=y_test,
        y_pred=test_predictions,
        identifiers=test_identifiers,
        split="test",
    )

    model_path = PROJECT_ROOT / "results" / "models" / "mlp.joblib"
    tuning_metrics_path = (
        PROJECT_ROOT / "results" / "metrics" / "mlp_validation_tuning.csv"
    )
    best_validation_metrics_path = (
        PROJECT_ROOT
        / "results"
        / "metrics"
        / "mlp_best_validation_metrics.csv"
    )
    test_metrics_path = (
        PROJECT_ROOT / "results" / "metrics" / "mlp_test_metrics.csv"
    )
    validation_predictions_path = (
        PROJECT_ROOT / "validation" / "mlp_validation_predictions.csv"
    )
    test_predictions_path = (
        PROJECT_ROOT
        / "results"
        / "predictions"
        / "test"
        / "mlp_test_predictions.csv"
    )

    output_paths = [
        model_path,
        tuning_metrics_path,
        best_validation_metrics_path,
        test_metrics_path,
        validation_predictions_path,
        test_predictions_path,
    ]
    for path in output_paths:
        path.parent.mkdir(parents=True, exist_ok=True)

    tuning_results_df = (
        pd.DataFrame(tuning_results)
        .sort_values("RMSE_MPa")
        .reset_index(drop=True)
    )
    tuning_results_df.to_csv(tuning_metrics_path, index=False)
    pd.DataFrame([best_validation_metrics]).to_csv(
        best_validation_metrics_path, index=False
    )
    pd.DataFrame([test_metrics]).to_csv(test_metrics_path, index=False)

    best_validation_predictions.to_csv(
        validation_predictions_path, index=False
    )
    test_prediction_data.to_csv(test_predictions_path, index=False)
    joblib.dump(best_model, model_path)

    print("Best MLP parameters:")
    print(best_params)
    print("Best validation metrics:")
    print(
        f"  RMSE: {best_validation_metrics['RMSE_MPa']:.3f} MPa\n"
        f"  MAE:  {best_validation_metrics['MAE_MPa']:.3f} MPa\n"
        f"  R²:   {best_validation_metrics['R2']:.4f}"
    )
    print("Test metrics:")
    print(
        f"  RMSE: {test_metrics['RMSE_MPa']:.3f} MPa\n"
        f"  MAE:  {test_metrics['MAE_MPa']:.3f} MPa\n"
        f"  R²:   {test_metrics['R2']:.4f}"
    )
    print(f"Saved model:                 {model_path}")
    print(f"Saved validation predictions: {validation_predictions_path}")
    print(f"Saved test predictions:       {test_predictions_path}")


if __name__ == "__main__":
    main()