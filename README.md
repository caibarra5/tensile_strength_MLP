## Project Overview

This project uses uniaxial tensile-test data for HCT590X steel and EN AW-6014 aluminum in T4 and T6 tempers. Each record represents a measurement along a material’s stress–strain curve and includes test conditions such as temperature, crosshead speed, orientation, thickness, and specimen geometry. The goal is to predict stress from strain and those material and test conditions using one global model across the retained data. A tuned MLP will be compared with a linear regression baseline and a Random Forest regressor. Model performance will be evaluated using RMSE, MAE, and R². The dataset is available from [Zenodo](https://zenodo.org/records/21993433).


## Project Goal and Modeling Approach

The goal is to predict stress from strain, material, and tensile-test conditions using the available data. We will train one global model across the retained materials and test conditions, rather than a separate model for each material or test series. Each CSV row is one measurement point: the predictors are strain, material, temperature, crosshead speed, specimen orientation, thickness, and geometry; the target is stress. To produce a predicted stress–strain curve, we provide a range of strain values while holding the material and test conditions fixed.

We will compare three regression models:

- **Linear regression** is the baseline. It fits one additive linear relationship between the predictors and stress.
- **Random Forest regression** averages predictions from an ensemble of decision trees, allowing it to model nonlinear patterns and interactions.
- **MLP regression** uses a feed-forward neural network to learn nonlinear relationships between the predictors and stress.

The test set holds out entire test series, allowing us to assess model performance on experimental series not used for training.

## Preparing the Data

Place the downloaded archive at `data/raw/TRR285-processed_data.zip`. Install the extraction dependency and run the extraction script to create the tidy CSV:

```bash
python -m pip install openpyxl
python src/extract_data.py \
  --archive data/raw/TRR285-processed_data.zip \
  --output data/processed/tensile_stress_strain_tidy.csv
```

The script has default paths, which can be overridden with command-line arguments. After extraction, create the screened subset used for modeling:

```bash
python src/clean_data.py
```

In the extracted CSV, each row represents one measurement point on one specimen’s stress–strain curve, with the curve’s material and test-condition details included.

## Dataset Files

The extraction script creates `data/processed/tensile_stress_strain_tidy.csv` locally from the processed source archive. The cleaning script reads that file and creates `data/processed/tensile_stress_strain_clean.csv`, which is the dataset used to train and evaluate the models. Both generated CSV files are excluded from GitHub to keep the repository size manageable.

The tidy CSV contains 64,834 rows from 43 test series. The cleaned CSV contains 26,551 rows from 25 retained test series. To recreate the files, download `TRR285-processed_data.zip` from [Zenodo](https://zenodo.org/records/21993433) into `data/raw/`, then run the extraction and cleaning scripts described above.

## Data and Prediction Task

Each CSV row is one measurement point. `test_series_id` groups tests under the same test conditions, `curve_id` identifies a specimen’s stress–strain curve, `specimen_id` is a replicate label reused across test series, and `point_index` orders points within a curve. These fields organize the data but are not model inputs.

Within a curve, test conditions stay fixed as strain changes and stress responds. The seven planned predictors are strain, material, temperature, crosshead speed, orientation, thickness, and geometry. The target is stress. Displacement and force are recorded but are not planned predictors.

## Data Cleaning

The extracted CSV contained implausible stress and strain values in 18 test series. Workbook checks found incorrect formulas in some affected series and implausible stored values in others. Rather than remove individual measurement points or alter recorded values, the cleaning script excludes these entire test series:

`TS21`, `TS22`, `TS23`, `TS25`, `TS26`, `TS27`, `TS29`, `TS30`, `TS31`, `TS33`, `TS34`, `TS35`, `TS37`, `TS38`, `TS39`, `TS41`, `TS42`, and `TS43`.

The cleaned CSV contains **26,551 measurement rows**, **99 curves**, and **25 test series**:

| Material | Rows |
| --- | ---: |
| HCT590X | 19,016 |
| AW6014_T4 | 5,500 |
| AW6014_T6 | 2,035 |

Validation of the retained data found no missing or non-finite numeric values, duplicate curve-point pairs, inconsistent metadata within curves, or rows outside the broad screening bounds of −100 to 2,000 MPa for stress and −1% to 100% for strain. The first seven measurement rows checked in retained source workbooks contained no stress or strain formulas.

The maximum-strain TS16 curve was also inspected. Its strain increases smoothly, followed by a near-zero-stress tail after the apparent failure point; the curve was retained without an arbitrary strain cutoff.

This is a screened subset, not the complete dataset. Model results apply only to the 25 retained test series and their conditions.

### Materials in the Modeling Data

The retained data include HCT590X, a dual-phase steel, and EN AW-6014 aluminum in T4 and T6 tempers. The MLP uses `material` as a categorical predictor, allowing one global model to learn across all three material categories while accounting for their different stress–strain responses.

## Modeling and Evaluation

We compare linear regression as a baseline, a tuned multilayer perceptron (MLP), and a Random Forest regressor. Each model uses the same seven predictors—strain, material, temperature, crosshead speed, specimen orientation, thickness, and geometry—to predict stress. Identifiers such as `test_series_id`, `curve_id`, and `specimen_id` are used to group and track observations, not as predictors.

We use a training, validation, and test split with a fixed random seed of 42. The split keeps all curves from a `test_series_id` in the same partition, so the test set measures performance on unseen test series. All models use the same partitions. Training data fits each model, validation data guides hyperparameter selection for the Random Forest and MLP, and the held-out test set is reserved for final evaluation. Linear regression has no tuned hyperparameters and is fit on the training partition; it does not use the validation partition.

Preprocessing is fit on the training data within each model’s pipeline. Material, geometry, and orientation are one-hot encoded. Numeric predictors are standardized for linear regression and the MLP; the Random Forest uses unscaled numeric predictors. The MLP also standardizes the stress target during training, which helps its optimizer train on a more manageable scale. Predictions are converted back to MPa before validation and test metrics are calculated.

Final test-set performance is compared using RMSE and MAE in MPa and R². Predictions are evaluated in MPa and saved with the model name and observation identifiers.

## Data Splits

The cleaned dataset contains 25 `test_series_id` groups. We split by `test_series_id` using a fixed random seed of 42, so measurements from a test series stay together in one partition. With the current 15% test and 15% validation settings, the split contains **17 training series, 4 validation series, and 4 test series**. These percentages apply to the number of series, not the number of rows, because series contain different numbers of measurements.

The training set fits each model, the validation set guides model selection and hyperparameter tuning for the Random Forest and MLP, and the test set is reserved for final evaluation. The validation groups are not used to fit the linear regression model.

## Model Architectures and Hyperparameter Tuning

| Model | Architecture | Preprocessing | Hyperparameters tuned on validation data |
|---|---|---|---|
| Linear regression | Ordinary least-squares linear model; serves as the baseline. | Standardize numeric predictors; one-hot encode categorical predictors. | None. The intercept is enabled. |
| Random Forest regressor | Ensemble of decision trees; averages their predictions. | One-hot encode categorical predictors; leave numeric predictors unscaled. | `n_estimators`: 100 or 300; `max_depth`: `None` or 20; `min_samples_leaf`: 1 or 5; `max_features`: 1.0 or `"sqrt"`. |
| MLP regressor | Fully connected network with one or two ReLU hidden layers and a linear output predicting stress. | Standardize numeric predictors and the stress target; one-hot encode categorical predictors. Predictions are converted back to MPa for evaluation. | `hidden_layer_sizes`: `(64,)`, `(64, 32)`, or `(128, 64)`; `alpha`: 0.0001 or 0.01; `learning_rate_init`: 0.001 or 0.0001. |

The Random Forest grid contains 16 combinations. The MLP grid contains 12 combinations. Both use validation RMSE to select hyperparameters; validation MAE and R² are also recorded.

The current MLP training settings are Adam, batch size 256, `max_iter=1000`, `early_stopping=False`, and random seed 42. `max_iter` is a fixed training limit, not a tuned hyperparameter. Some MLP configurations still reach this limit without converging, so the current MLP results are provisional until convergence is resolved.

## Running the Full Pipeline

Place the source archive at `data/raw/TRR285-processed_data.zip`. Install the project’s Python dependencies, then run the pipeline from the repository root:

```bash
python run_pipeline.py
```

The script extracts the source data, creates the screened dataset, trains the three models, collects their metrics and predictions, generates plots, and creates a PDF report. It retrains the models and overwrites generated results, so the MLP tuning step may take several minutes.

The pipeline expects `src/data.py` to load `data/processed/tensile_stress_strain_clean.csv`.

### Generated Results

- The tidy and screened CSV files are saved under `data/processed/`.
- Trained models are saved under `results/models/`.
- Validation and test metrics and predictions are saved under `results/`.
- Figures are saved under `results/figures/`.
- The combined report is saved as `results/report/model_results.pdf`.

### What to Look For

Use `results/metrics/model_comparison.csv` to compare the models on the held-out test set. Lower RMSE and MAE indicate smaller prediction errors; RMSE gives larger errors more influence. Higher R² indicates that predictions account for more variation in measured stress.

Validation results guide hyperparameter selection. Use the test results for the final model comparison, rather than selecting a model based on test performance.

In the plots, compare predicted stress with measured stress, check whether residuals are centered around zero without a clear pattern, and inspect whether predicted stress–strain curves follow the measured curves. Large residuals or curves that diverge substantially point to cases where the model performs poorly.

The pipeline depends on these scripts also being in place: `src/collect_results.py`, `src/plot_results.py`, and `src/make_report_pdf.py`.