from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = PROJECT_ROOT / "results" / "metrics" / "model_comparison.csv"
TEST_PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "results"
    / "predictions"
    / "test"
    / "all_models_test_predictions.csv"
)
VALIDATION_PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "results"
    / "predictions"
    / "validation"
    / "all_models_validation_predictions.csv"
)

FIGURES_ROOT = PROJECT_ROOT / "results" / "figures"
TEST_FIGURES = FIGURES_ROOT / "test"
VALIDATION_FIGURES = FIGURES_ROOT / "validation"


def plot_metrics(metrics):
    metric_columns = [
        ("RMSE_MPa", "RMSE (MPa)"),
        ("MAE_MPa", "MAE (MPa)"),
        ("R2", "R²"),
    ]
    available = [
        (column, label)
        for column, label in metric_columns
        if column in metrics.columns
    ]

    if not available:
        raise ValueError(
            "No expected metric columns found. "
            f"Available columns: {list(metrics.columns)}"
        )

    fig, axes = plt.subplots(1, len(available), figsize=(6 * len(available), 5))
    if len(available) == 1:
        axes = [axes]

    for ax, (column, label) in zip(axes, available):
        for split in ("validation", "test"):
            subset = metrics.loc[metrics["split"] == split]
            if subset.empty:
                continue
            ax.bar(
                [f"{model}\n{split}" for model in subset["model"]],
                subset[column],
                label=split,
            )

        ax.set_title(label)
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Model performance")
    fig.tight_layout()
    fig.savefig(FIGURES_ROOT / "model_metrics.png", dpi=160)
    plt.close(fig)


def plot_prediction_diagnostics(predictions, split, output_dir):
    models = sorted(predictions["model"].unique())
    if not models:
        return

    actual = predictions["actual_stress_MPa"]
    predicted = predictions["predicted_stress_MPa"]
    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())

    # Actual versus predicted
    fig, axes = plt.subplots(
        1, len(models), figsize=(5 * len(models), 5), squeeze=False
    )
    for ax, model in zip(axes[0], models):
        subset = predictions.loc[predictions["model"] == model]
        ax.scatter(
            subset["actual_stress_MPa"],
            subset["predicted_stress_MPa"],
            alpha=0.45,
            s=14,
        )
        ax.plot([low, high], [low, high], "k--", linewidth=1)
        ax.set_title(model.replace("_", " ").title())
        ax.set_xlabel("Actual stress (MPa)")
        ax.set_ylabel("Predicted stress (MPa)")
        ax.grid(alpha=0.3)

    fig.suptitle(f"{split.title()}: actual vs. predicted stress")
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted.png", dpi=160)
    plt.close(fig)

    # Residuals versus predicted stress
    fig, axes = plt.subplots(
        1, len(models), figsize=(5 * len(models), 5), squeeze=False
    )
    for ax, model in zip(axes[0], models):
        subset = predictions.loc[predictions["model"] == model]
        ax.scatter(
            subset["predicted_stress_MPa"],
            subset["residual_MPa"],
            alpha=0.45,
            s=14,
        )
        ax.axhline(0, color="black", linestyle="--", linewidth=1)
        ax.set_title(model.replace("_", " ").title())
        ax.set_xlabel("Predicted stress (MPa)")
        ax.set_ylabel("Actual − predicted (MPa)")
        ax.grid(alpha=0.3)

    fig.suptitle(f"{split.title()}: residuals")
    fig.tight_layout()
    fig.savefig(output_dir / "residuals.png", dpi=160)
    plt.close(fig)


def plot_test_curves(predictions):
    # Select up to three curves with the most measurement points.
    curve_sizes = predictions.groupby("curve_id").size().sort_values(
        ascending=False
    )
    curve_ids = curve_sizes.head(3).index.tolist()
    if not curve_ids:
        return

    fig, axes = plt.subplots(
        len(curve_ids), 1, figsize=(9, 4 * len(curve_ids)), squeeze=False
    )

    for ax, curve_id in zip(axes[:, 0], curve_ids):
        curve = predictions.loc[predictions["curve_id"] == curve_id]

        actual = (
            curve.sort_values("point_index")
            .drop_duplicates("point_index")
        )
        ax.plot(
            actual["strain_percent"],
            actual["actual_stress_MPa"],
            color="black",
            linewidth=2,
            label="Measured",
        )

        for model in sorted(curve["model"].unique()):
            model_curve = curve.loc[curve["model"] == model].sort_values(
                "point_index"
            )
            ax.plot(
                model_curve["strain_percent"],
                model_curve["predicted_stress_MPa"],
                alpha=0.85,
                label=model.replace("_", " ").title(),
            )

        ax.set_title(f"Test stress–strain curve: {curve_id}")
        ax.set_xlabel("Strain (%)")
        ax.set_ylabel("Stress (MPa)")
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(TEST_FIGURES / "stress_strain_curves.png", dpi=160)
    plt.close(fig)


def main():
    for directory in (FIGURES_ROOT, TEST_FIGURES, VALIDATION_FIGURES):
        directory.mkdir(parents=True, exist_ok=True)

    if not METRICS_PATH.is_file() or not TEST_PREDICTIONS_PATH.is_file():
        raise FileNotFoundError(
            "Run `python src/collect_results.py` first to create the combined files."
        )

    metrics = pd.read_csv(METRICS_PATH)
    test_predictions = pd.read_csv(TEST_PREDICTIONS_PATH)

    plot_metrics(metrics)
    plot_prediction_diagnostics(test_predictions, "test", TEST_FIGURES)
    plot_test_curves(test_predictions)

    if VALIDATION_PREDICTIONS_PATH.is_file():
        validation_predictions = pd.read_csv(VALIDATION_PREDICTIONS_PATH)
        plot_prediction_diagnostics(
            validation_predictions, "validation", VALIDATION_FIGURES
        )

    print(f"Saved figures under: {FIGURES_ROOT}")


if __name__ == "__main__":
    main()