# Multi-city rainfall forecasting with explainable AI

This repository contains the training, evaluation and explainable-AI workflow
for daily rainfall forecasting across four Indian cities:

- Bengaluru
- Delhi
- Kolkata
- Mumbai

The workflow compares conventional benchmarks and machine-learning models with
FC-LSTM and TimeDistributed-CNN ConvLSTM architectures. It also evaluates how
rainfall history and atmospheric predictors influence the neural-model
forecasts.

## Repository structure

```text
.
├── 01_train_models.py
├── 02_run_xai.py
├── 03_generate_publication_figures.py
└── README.md
```

| Script | Purpose |
|---|---|
| `01_train_models.py` | Prepares the four-city datasets, trains the benchmark and neural models, evaluates them and saves the trained models and performance tables. |
| `02_run_xai.py` | Loads the best validation-seed FC-LSTM and ConvLSTM models and applies the explainability analyses. |
| `03_generate_publication_figures.py` | Reads the saved numerical outputs and produces the final main-text and supplementary figures without retraining the models. |

## Analytical workflow

1. Convert each city dataset into daily latitude–longitude grids.
2. Retain the common atmospheric predictor set available across all four
   cities.
3. Construct seven-day input sequences to predict rainfall on the following
   day.
4. Fit benchmark, machine-learning and neural-network models.
5. Select the neural models using validation-period performance.
6. Apply explainability methods to the held-out test data.
7. Generate publication-ready figures from the saved numerical results.

## Models

The training script includes:

- climatology and time-series benchmarks;
- ridge regression;
- Extra Trees regression;
- CNN-only model;
- fully connected LSTM (FC-LSTM); and
- TimeDistributed-CNN ConvLSTM.

The XAI stage focuses on the FC-LSTM and TimeDistributed-CNN ConvLSTM models
trained with rainfall history and atmospheric predictors.

## Predictor set

The common atmospheric predictor set contains:

- evaporation rate;
- relative humidity;
- surface pressure;
- total cloud cover;
- zonal wind component;
- meridional wind component; and
- wind speed.

The `RAIN_HIST_ATM` specification additionally includes log-transformed
rainfall history. Normalised grid-coordinate channels can also be included.
Convective and large-scale rain-rate variables are excluded from the predictor
set to prevent target leakage.

## Temporal design

The scripts use the following fixed temporal split:

| Subset | Years |
|---|---|
| Training | 1998–2014 |
| Validation | 2015–2017 |
| Testing | 2018–2020 |

Only June–September observations are retained. Input sequences are not allowed
to cross annual boundaries or contain missing dates.

## Explainability methods

The second-stage script implements:

- grouped permutation importance;
- temporal occlusion;
- high-rainfall spatial-cell occlusion; and
- Grad-CAM for the ConvLSTM model.

The final plotting script visualises the saved XAI results at the native ERA5
grid-cell resolution without spatial interpolation.

## Data requirements

The raw and processed datasets are not included in this repository. Each city
CSV must contain:

- `time`;
- `latitude`;
- `longitude`;
- `total_precipitation`; and
- all common atmospheric predictors listed above.

Every date must contain a complete and consistent latitude–longitude grid. Edit
the paths in the settings section at the beginning of each script before
running the workflow.

The publication-figure script additionally requires one city-boundary file for
each city. It accepts common vector formats, including GeoJSON, Shapefile and
GeoPackage files, as well as ZIP archives containing vector data.

## Software

The workflow was designed for Google Colab with Python 3 and uses:

```text
numpy
pandas
scikit-learn
tensorflow
matplotlib
geopandas
shapely
pyogrio
```

Install the geospatial packages in Colab when necessary:

```python
!pip install -q geopandas pyogrio shapely
```

## Running the workflow

Run the scripts sequentially:

```python
%run /content/01_train_models.py
%run /content/02_run_xai.py
%run /content/03_generate_publication_figures.py
```

Before running:

1. mount Google Drive;
2. upload the four processed city datasets;
3. update the input and output paths in each script;
4. confirm the precipitation unit specified by `PRECIP_UNIT`; and
5. check the clean-output options described below.

## Important warning

In the original training script, `FORCE_CLEAN_OUTPUT = True` deletes the
configured Stage 1 output directory before training. Similarly,
`FORCE_CLEAN_STAGE2_XAI = True` removes previous Stage 2 XAI outputs.

Verify that `OUT_DIR` points to the intended project-output directory before
using either option. Set the corresponding option to `False` when previous
outputs must be retained.

## Main outputs

The workflow produces:

- trained neural-model files and a model registry;
- validation and test performance tables;
- high-rainfall classification metrics;
- unit, grid, feature and leakage audits;
- prediction and spatial-diagnostic files;
- XAI summary tables and native-grid arrays; and
- publication-ready PDF figures.

## Reproducibility notes

- Atmospheric-feature scaling is fitted using the training data only.
- Multiple neural-network seeds are evaluated during model training.
- The XAI stage selects models using validation-period rainfall-amount RMSE,
  not test-period performance.
- The figure-generation stage reads existing numerical outputs and does not
  retrain models or rerun XAI.

## Author

Tanmay Ghosh

