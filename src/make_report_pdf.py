from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.image import imread


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_PATH = RESULTS_DIR / "metrics" / "model_comparison.csv"
OUTPUT_PATH = RESULTS_DIR / "report" / "model_results.pdf"

TUNING_FILES = {
    "Random Forest validation tuning": (
        RESULTS_DIR / "metrics" / "random_forest_validation_tuning.csv"
    ),
    "MLP validation tuning": (
        RESULTS_DIR / "metrics" / "mlp_validation_tuning.csv"
    ),
}


def format_value(value):
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def add_table_page(pdf, title, dataframe, max_rows=25):
    """Add a dataframe as one or more readable PDF table pages."""
    if dataframe.empty:
        return

    for start in range(0, len(dataframe), max_rows):
        page_data = dataframe.iloc[start : start + max_rows].copy()
        page_data = page_data.apply(lambda column: column.map(format_value))

        fig, ax = plt.subplots(figsize=(11.7, 8.3))
        ax.axis("off")
        ax.set_title(title, fontsize=16, pad=18)

        table = ax.table(
            cellText=page_data.values,
            colLabels=page_data.columns,
            cellLoc="center",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.5)

        fig.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)


def add_image_page(pdf, image_path):
    image = imread(image_path)

    fig, ax = plt.subplots(figsize=(11.7, 8.3))
    ax.imshow(image)
    ax.axis("off")
    ax.set_title(image_path.relative_to(FIGURES_DIR).as_posix(), fontsize=14, pad=12)

    fig.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def main():
    if not METRICS_PATH.is_file():
        raise FileNotFoundError(
            f"Metrics file not found: {METRICS_PATH}\n"
            "Run `python src/collect_results.py` first."
        )

    metrics = pd.read_csv(METRICS_PATH)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(OUTPUT_PATH) as pdf:
        # Cover page
        fig, ax = plt.subplots(figsize=(11.7, 8.3))
        ax.axis("off")
        ax.text(
            0.5,
            0.62,
            "Tensile Stress Prediction",
            ha="center",
            va="center",
            fontsize=25,
            weight="bold",
        )
        ax.text(
            0.5,
            0.49,
            "Model results, validation tuning, and plots",
            ha="center",
            va="center",
            fontsize=16,
        )
        ax.text(
            0.5,
            0.36,
            "Linear Regression · Random Forest · MLP",
            ha="center",
            va="center",
            fontsize=13,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Overall validation and test metrics
        preferred_columns = [
            "model",
            "split",
            "RMSE_MPa",
            "MAE_MPa",
            "R2",
        ]
        metric_columns = [
            column for column in preferred_columns if column in metrics.columns
        ]
        if metric_columns:
            metric_table = metrics[metric_columns].copy()
            add_table_page(pdf, "Validation and Test Metrics", metric_table)

        # Full hyperparameter search results, sorted by validation RMSE
        for title, path in TUNING_FILES.items():
            if not path.is_file():
                print(f"Skipping missing tuning file: {path}")
                continue

            tuning = pd.read_csv(path)
            if "RMSE_MPa" in tuning.columns:
                tuning = tuning.sort_values("RMSE_MPa")

            add_table_page(pdf, title, tuning, max_rows=25)

        # Include every generated PNG figure
        figures = sorted(FIGURES_DIR.rglob("*.png")) if FIGURES_DIR.exists() else []
        if not figures:
            print(f"No PNG figures found under {FIGURES_DIR}")

        for image_path in figures:
            add_image_page(pdf, image_path)

    print(f"Created PDF report: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()