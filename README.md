## Project Overview

This project uses uniaxial tensile-test data for HCT590X steel and EN AW-6014 aluminum in T4 and T6 tempers. Each record represents a measurement along a material’s stress–strain curve and includes the test conditions, such as temperature, crosshead speed, orientation, thickness, and specimen geometry. The goal is to predict stress from strain and those material and test conditions. A tuned MLP will be compared with a linear regression baseline and another model. Model performance will be evaluated using RMSE, MAE, and R². The dataset is available from [Zenodo](https://zenodo.org/records/21993433).

## Preparing the Data

Place the downloaded archive at `data/raw/TRR285-processed_data.zip`. Then run the extraction script to create the tidy CSV:

```bash
python -m pip install openpyxl
python src/extract_data.py \
  --archive data/raw/TRR285-processed_data.zip \
  --output data/processed/tensile_stress_strain_tidy.csv
```
The script has the paths shown already in the code, but can be overwitten if desired with command line agruments.

In the extracted CSV, each row represents one measurement point on one specimen’s stress–strain curve, with the curve’s material and test-condition details included.

## Data and Prediction Task

Each CSV row is one measurement point. `test_series_id` groups tests under the same conditions, `curve_id` identifies a specimen’s stress–strain curve, `specimen_id` is a replicate label reused across test series, and `point_index` orders points within a curve. These fields organize the data but are not model inputs.

Within a curve, test conditions stay fixed as strain changes and stress responds. The seven planned predictors are strain, material, temperature, crosshead speed, orientation, thickness, and geometry. The target is stress. Displacement and force are recorded but are not planned predictors.

