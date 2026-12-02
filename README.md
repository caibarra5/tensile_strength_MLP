## Project Overview

This project uses uniaxial tensile-test data for HCT590X steel and EN AW-6014 aluminum in T4 and T6 tempers. Each record represents a measurement along a material’s stress–strain curve and includes the test conditions, such as temperature, crosshead speed, orientation, thickness, and specimen geometry. The goal is to predict stress from strain and those material and test conditions. A tuned MLP will be compared with a linear regression baseline and another model. Model performance will be evaluated using RMSE, MAE, and R². The dataset is available from [Zenodo](https://zenodo.org/records/21993433).

## Project Goal and Modeling Approach

The goal is to predict stress from strain, material, and tensile-test conditions using the available data. We will train one global model across the materials and test conditions in the dataset, rather than a separate model for each material or test series. Each CSV row is one measurement point: the predictors are strain, material, temperature, crosshead speed, specimen orientation, thickness, and geometry; the target is stress. To produce a predicted stress–strain curve, we provide a range of strain values while holding the material and test conditions fixed.

We will compare three regression models:

- **Linear regression** is the baseline. It fits one additive linear relationship between the predictors and stress.
- **Random Forest regression** averages predictions from an ensemble of decision trees, allowing it to model nonlinear patterns and interactions.
- **MLP regression** uses a feed-forward neural network to learn nonlinear relationships between the predictors and stress.

The test set will contain held-out test series, allowing us to assess how well the models generalize to series they did not train on.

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
```



## Data and Prediction Task

Each CSV row is one measurement point. `test_series_id` groups tests under the same conditions, `curve_id` identifies a specimen’s stress–strain curve, `specimen_id` is a replicate label reused across test series, and `point_index` orders points within a curve. These fields organize the data but are not model inputs.

Within a curve, test conditions stay fixed as strain changes and stress responds. The seven planned predictors are strain, material, temperature, crosshead speed, orientation, thickness, and geometry. The target is stress. Displacement and force are recorded but are not planned predictors.

## Data Cleaning

The extracted CSV contained implausible stress and strain values in 18 test series. Workbook checks found incorrect formulas in some affected series and implausible stored values in others. Rather than removing individual measurement points or alter recorded values, the cleaning script excluded these entire test series:

`TS21`, `TS22`, `TS23`, `TS25`, `TS26`, `TS27`, `TS29`, `TS30`, `TS31`, `TS33`, `TS34`, `TS35`, `TS37`, `TS38`, `TS39`, `TS41`, `TS42`, and `TS43`.

The script reads `data/processed/tensile_stress_strain_tidy.csv` and writes the screened subset to `data/processed/tensile_stress_strain_clean.csv`. The original extracted CSV is left unchanged.

The cleaned CSV contains **26,551 measurement rows**, **99 curves**, and **25 test series**:

| Material | Rows |
| --- | ---: |
| HCT590X | 19,016 |
| AW6014_T4 | 5,500 |
| AW6014_T6 | 2,035 |

Validation of the cleaned data found no missing or non-finite numeric values, duplicate curve-point pairs, inconsistent metadata within curves, or retained rows outside the screening bounds. The maximum-strain TS16 curve was also inspected; its strain increases smoothly, with a near-zero-stress tail after the apparent failure point, so it was retained without an arbitrary strain cutoff.

This is a screened subset, not the complete dataset. Model results apply only to the retained test series and conditions.

## Modeling and Evaluation

We will compare three regression models: linear regression as a baseline, a tuned multilayer perceptron (MLP), and a Random Forest regressor. Each model will use the same seven predictors—strain, material, temperature, crosshead speed, specimen orientation, thickness, and geometry—to predict stress. Identifiers such as `test_series_id`, `curve_id`, and `specimen_id` will be used to group and track observations, not as predictors.

We will use a training, validation, and test split, with a fixed random seed of 42. The split will keep all curves from a `test_series_id` in the same partition, so the test set measures performance on unseen test series. All models will use the same partitions. Training data will fit each model, validation data will guide model selection and tuning, and the test set will be reserved for final evaluation.

Preprocessing will be fit on the training data within each model’s pipeline. Material, geometry, and orientation will be encoded as categorical predictors. Numeric predictors will be standardized for the MLP and linear regression; scaling is not needed for the Random Forest.

We will compare final test-set performance using RMSE and MAE in MPa, and R-squared. Predictions will be evaluated in MPa and saved with the model name and observation identifiers.

## Data Splits

We divide the data into training, validation, and test sets using a fixed random seed of 42. Splitting is grouped by `test_series_id`, so all measurements and curves from a test series stay together in the same set. This prevents measurements from the same experimental series from appearing in both training and evaluation data.

The split targets approximately 70% of the test series for training, 15% for validation, and 15% for testing. These percentages apply to the number of series, not necessarily the number of measurement rows, because series contain different numbers of observations.

The training set fits each model, the validation set guides model selection and hyperparameter tuning, and the test set is reserved for final evaluation.

## Models Architectures and Hyperparameter Tuning
| Model | Architecture | Preprocessing | Hyperparameters tuned on validation data |
|---|---|---|---|
| Linear regression | Ordinary least-squares linear model; serves as the baseline. | Standardize numeric predictors; one-hot encode categorical predictors. | None for ordinary least squares; We keep the intercept enabled. |
| Random Forest regressor | Ensemble of decision trees; averages their predictions. | One-hot encode categorical predictors; We leave numeric predictors unscaled. | `n_estimators`: 100 or 300; `max_depth`: `None` or 20; `min_samples_leaf`: 1 or 5; `max_features`: 1.0 or `"sqrt"`. |
| MLP regressor | Fully connected network with one or two ReLU hidden layers and one linear output predicting stress. Candidate hidden-layer sizes: `(64,)`, `(64, 32)`, `(128, 64)`. | Standardize numeric predictors; one-hot encode categorical predictors. | `hidden_layer_sizes`; `alpha`: 0.0001 or 0.01; `learning_rate_init`: 0.001 or 0.0001. We use Adam and seed 42; we use the project validation set rather than built-in early stopping. |

All models use the same grouped train/validation/test split. Validation RMSE selects the model settings; validation MAE and R² are also recorded. Final performance is reported on the held-out test set, with stress predictions in MPa.