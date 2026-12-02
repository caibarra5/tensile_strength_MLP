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

## Dataset File

The generated `data/processed/tensile_stress_strain_tidy.csv` file is excluded from GitHub to keep the repository size manageable. It is created locally from the processed source archive, which is available from [Zenodo](https://zenodo.org/records/21993433).

Download `TRR285-processed_data.zip` into `data/raw/`, then run the extraction script:

```bash
python -m pip install openpyxl
python src/extract_data.py

## Data and Prediction Task

Each CSV row is one measurement point. `test_series_id` groups tests under the same conditions, `curve_id` identifies a specimen’s stress–strain curve, `specimen_id` is a replicate label reused across test series, and `point_index` orders points within a curve. These fields organize the data but are not model inputs.

Within a curve, test conditions stay fixed as strain changes and stress responds. The seven planned predictors are strain, material, temperature, crosshead speed, orientation, thickness, and geometry. The target is stress. Displacement and force are recorded but are not planned predictors.

## Modeling and Evaluation

We will compare three regression models: linear regression as a baseline, a tuned multilayer perceptron (MLP), and a Random Forest regressor. Each model will use the same seven predictors—strain, material, temperature, crosshead speed, specimen orientation, thickness, and geometry—to predict stress. Identifiers such as `test_series_id`, `curve_id`, and `specimen_id` will be used to group and track observations, not as predictors.

We will use a training, validation, and test split, with a fixed random seed of 42. The split will keep all curves from a `test_series_id` in the same partition, so the test set measures performance on unseen test series. All models will use the same partitions. Training data will fit each model, validation data will guide model selection and tuning, and the test set will be reserved for final evaluation.

Preprocessing will be fit on the training data within each model’s pipeline. Material, geometry, and orientation will be encoded as categorical predictors. Numeric predictors will be standardized for the MLP and linear regression; scaling is not needed for the Random Forest.

We will compare final test-set performance using RMSE and MAE in MPa, and R-squared. Predictions will be evaluated in MPa and saved with the model name and observation identifiers.