import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_predictions(
    model_name,
    y_true,
    y_pred,
    identifiers=None,
    split="test",
):
    """Return regression metrics and a row-level prediction table.

    Stress values are expected to be in MPa.
    """
    actual = np.asarray(y_true).reshape(-1)
    predicted = np.asarray(y_pred).reshape(-1)

    if len(actual) != len(predicted):
        raise ValueError("y_true and y_pred must have the same length.")
    if len(actual) == 0:
        raise ValueError("Cannot evaluate an empty set of predictions.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted values must all be finite.")

    metrics = {
        "model": model_name,
        "split": split,
        "n_observations": len(actual),
        "RMSE_MPa": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAE_MPa": float(mean_absolute_error(actual, predicted)),
        "R2": float(r2_score(actual, predicted)),
    }

    predictions = pd.DataFrame({
        "model": model_name,
        "split": split,
        "actual_stress_MPa": actual,
        "predicted_stress_MPa": predicted,
    })

    if identifiers is not None:
        identifiers = pd.DataFrame(identifiers).reset_index(drop=True)

        if len(identifiers) != len(predictions):
            raise ValueError("identifiers must have the same number of rows as predictions.")

        predictions = pd.concat([identifiers, predictions], axis=1)

    return metrics, predictions