#!/usr/bin/env python3
"""Converts the processed TRR285 Excel files into a tidy CSV.

The script reads the Excel workbooks directly from
TRR285-processed_data.zip; it does not unpack the archive to disk.

Run from the repository root:
    python src/extract_data.py

Optional paths:
    python src/extract_data.py --archive data/raw/TRR285-processed_data.zip \
        --output data/processed/tensile_stress_strain_tidy.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Any, Iterable
from zipfile import ZipFile

try:
    from openpyxl import load_workbook
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: openpyxl. Install it with `pip install openpyxl`."
    ) from exc


OUTPUT_COLUMNS = [
    "test_series_id",
    "curve_id",
    "specimen_id",
    "material",
    "temperature_C",
    "crosshead_speed_m_per_s",
    "orientation_deg",
    "thickness_mm",
    "geometry",
    "point_index",
    "strain_percent",
    "stress_MPa",
    "displacement_mm",
    "force_kN",
]


def parse_workbook_metadata(filename: str) -> dict[str, Any]:
    """Read material and test conditions encoded in a workbook filename."""
    name = Path(filename).name
    match = re.match(
        r"(?P<series>TS\d+)_EX(?P<experiment>\d+)-(?P<material>.+?)\.xlsx$",
        name,
        flags=re.IGNORECASE,
    )
    if not match:
        raise ValueError(f"Cannot parse test-series and material from {name!r}")

    stem = name[:-5]
    material = match.group("material").split("-", maxsplit=1)[0]
    geometry_match = re.search(r"-(SEP\d+|DIN\d+)-", stem, flags=re.IGNORECASE)
    thickness_match = re.search(r"-(\d+(?:,\d+)?)mm-", stem)
    orientation_match = re.search(r"-(\d+)°-", stem)
    speed_match = re.search(r"-(\d+(?:,\d+)?)(mm_min|m_s)-", stem)
    temperature_match = re.search(r"-(\d+)°C", stem)

    missing = [
        label
        for label, found in (
            ("geometry", geometry_match),
            ("thickness", thickness_match),
            ("orientation", orientation_match),
            ("crosshead speed", speed_match),
            ("temperature", temperature_match),
        )
        if found is None
    ]
    if missing:
        raise ValueError(f"Cannot parse {', '.join(missing)} from {name!r}")

    speed_value = float(speed_match.group(1).replace(",", "."))
    speed_unit = speed_match.group(2)
    speed_m_per_s = speed_value / 60_000 if speed_unit == "mm_min" else speed_value

    return {
        "test_series_id": match.group("series").upper(),
        "experiment_id": int(match.group("experiment")),
        "material": material,
        "temperature_C": int(temperature_match.group(1)),
        "crosshead_speed_m_per_s": speed_m_per_s,
        "orientation_deg": int(orientation_match.group(1)),
        "thickness_mm": float(thickness_match.group(1).replace(",", ".")),
        "geometry": geometry_match.group(1).upper(),
    }


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def find_measurement_blocks(header_row: Iterable[Any]) -> list[int]:
    """Return column starts for displacement, force, stress, and strain."""
    headers = list(header_row)
    blocks = []

    for start in range(max(0, len(headers) - 3)):
        if (
            headers[start] == "Weg s"
            and headers[start + 1] == "Kraft F"
            and headers[start + 2] == "Spannung σ"
            and headers[start + 3] == "Dehnung ε"
        ):
            blocks.append(start)

    return blocks


def write_archive_as_csv(archive_path: Path, output_path: Path) -> int:
    """Write tidy measurement rows and return the number of output records."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0

    with ZipFile(archive_path) as archive, output_path.open(
        "w", newline="", encoding="utf-8"
    ) as output_file:
        writer = csv.DictWriter(output_file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()

        workbook_names = sorted(
            (name for name in archive.namelist() if name.lower().endswith(".xlsx")),
            key=lambda name: (
                int(re.search(r"TS(\d+)", Path(name).name).group(1)),
                name,
            ),
        )
        if not workbook_names:
            raise ValueError(f"No .xlsx workbooks found in {archive_path}")

        for workbook_name in workbook_names:
            metadata = parse_workbook_metadata(workbook_name)

            with archive.open(workbook_name) as workbook_file:
                workbook = load_workbook(
                    workbook_file,
                    read_only=True,
                    data_only=True,
                )

                try:
                    sheet = None
                    blocks = []

                    # Some workbooks have a summary sheet before the data sheet.
                    # Select the first sheet containing the expected measurement columns.
                    for candidate_sheet in workbook.worksheets:
                        rows = candidate_sheet.iter_rows(values_only=True)
                        next(rows, None)  # specimen labels
                        header_row = next(rows, ())
                        next(rows, None)  # units row

                        candidate_blocks = find_measurement_blocks(header_row)

                        if candidate_blocks:
                            sheet = candidate_sheet
                            blocks = candidate_blocks
                            break

                    if sheet is None:
                        raise ValueError(
                            "No stress-strain data blocks found in any sheet of "
                            f"{workbook_name}"
                        )

                    curves: list[list[tuple[Any, Any, Any, Any]]] = [
                        [] for _ in blocks
                    ]

                    # `rows` is positioned at the data rows of the selected sheet.
                    for data_row in rows:
                        for block_index, start in enumerate(blocks):
                            values = data_row[start : start + 4]

                            if len(values) < 4 or not all(
                                is_number(value) for value in values
                            ):
                                continue

                            curves[block_index].append(tuple(values))

                    unique_curves = []
                    seen_traces = set()

                    for curve_points in curves:
                        trace_signature = tuple(curve_points)

                        if not trace_signature or trace_signature in seen_traces:
                            continue

                        seen_traces.add(trace_signature)
                        unique_curves.append(curve_points)

                    for curve_number, curve_points in enumerate(
                        unique_curves, start=1
                    ):
                        curve_id = (
                            f"{metadata['test_series_id']}_EX"
                            f"{metadata['experiment_id']:02d}_S{curve_number}"
                        )

                        for point_index, (
                            displacement,
                            force,
                            stress,
                            strain,
                        ) in enumerate(curve_points):
                            writer.writerow(
                                {
                                    **{
                                        key: value
                                        for key, value in metadata.items()
                                        if key != "experiment_id"
                                    },
                                    "curve_id": curve_id,
                                    "specimen_id": curve_number,
                                    "point_index": point_index,
                                    "strain_percent": strain,
                                    "stress_MPa": stress,
                                    "displacement_mm": displacement,
                                    "force_kN": force,
                                }
                            )
                            row_count += 1

                finally:
                    workbook.close()

    return row_count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("data/raw/TRR285-processed_data.zip"),
        help="Processed TRR285 ZIP archive (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/tensile_stress_strain_tidy.csv"),
        help="Destination CSV (default: %(default)s)",
    )
    args = parser.parse_args()

    if not args.archive.is_file():
        parser.error(f"Archive not found: {args.archive}")

    try:
        rows = write_archive_as_csv(args.archive, args.output)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {rows:,} measurement rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())