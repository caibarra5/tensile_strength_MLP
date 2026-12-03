from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parent

STEPS = [
    ("Extract source data", "src/extract_data.py"),
    ("Clean and screen data", "src/clean_data.py"),
    ("Train linear regression", "models/linear_regression/train.py"),
    ("Tune and train random forest", "models/random_forest/train.py"),
    ("Tune and train MLP", "models/mlp/train.py"),
    ("Collect metrics and predictions", "src/collect_results.py"),
    ("Create plots", "src/plot_results.py"),
    ("Create PDF report", "src/make_report_pdf.py"),
]


def main():
    for description, script in STEPS:
        script_path = PROJECT_ROOT / script
        if not script_path.is_file():
            raise FileNotFoundError(f"Required script not found: {script_path}")

        print(f"\n=== {description} ===", flush=True)
        try:
            subprocess.run(
                [sys.executable, str(script_path)],
                cwd=PROJECT_ROOT,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise SystemExit(
                f"\nPipeline stopped: {script} exited with code {exc.returncode}."
            ) from exc

    print("\nPipeline completed successfully.", flush=True)


if __name__ == "__main__":
    main()