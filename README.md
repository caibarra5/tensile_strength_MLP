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

## Understanding the Curves and Prediction Task

Each `curve_id` identifies the measurements from one specimen tested under a particular set of conditions. To describe or plot a curve, we group the rows by `curve_id` and view stress as strain changes. Within that curve, the material and test conditions remain fixed; strain varies across measurement points, and the measured stress changes in response.

Each curve is therefore a slice through a broader relationship between strain, material, and test conditions. The predictors are strain, material and temper, temperature, crosshead speed, specimen orientation, thickness, and specimen geometry (7 predictors). The target is stress. The `curve_id` identifies which measurements belong together; it is used for grouping, not as a predictor.