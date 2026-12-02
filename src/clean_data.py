#!/usr/bin/env python3
"""Create a provisional dataset excluding audited problematic test series."""

from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path("data/processed/tensile_stress_strain_tidy.csv")
OUTPUT_PATH = Path("data/processed/tensile_stress_strain_clean.csv")

# Series flagged by source-workbook formula and value-range audits.
EXCLUDED_SERIES = {
    "TS21", "TS22", "TS23", "TS25", "TS26", "TS27",
    "TS29", "TS30", "TS31", "TS33", "TS34", "TS35",
    "TS37", "TS38", "TS39", "TS41", "TS42", "TS43",
}

NUMERIC_COLUMNS = [
    "temperature_C",
    "crosshead_speed_m_per_s",
    "orientation_deg",
    "thickness_mm",
    "point_index",
    "strain_percent",
    "stress_MPa",
]


def main():
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Input CSV not found: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)

    required = {"test_series_id", "curve_id", "material", *NUMERIC_COLUMNS}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Input CSV is missing columns: {missing}")

    numeric = df[NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce")
    finite_rows = np.isfinite(numeric.to_numpy(dtype=float)).all(axis=1)

    if not finite_rows.all():
        raise ValueError(
            f"{(~finite_rows).sum():,} rows have missing or non-finite "
            "model values. Review them before cleaning."
        )

    excluded = df["test_series_id"].isin(EXCLUDED_SERIES)
    clean = df.loc[~excluded].copy()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(OUTPUT_PATH, index=False)

    print(f"Input rows: {len(df):,}")
    print(f"Excluded rows: {excluded.sum():,}")
    print(f"Retained rows: {len(clean):,}")
    print(f"Excluded series: {sorted(EXCLUDED_SERIES)}")
    print(f"Retained test series: {clean['test_series_id'].nunique():,}")
    print(f"Retained curves: {clean['curve_id'].nunique():,}")
    print("\nRetained rows by material:")
    print(clean["material"].value_counts())
    print(f"\nWrote provisional dataset to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()