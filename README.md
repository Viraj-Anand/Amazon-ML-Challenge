# Amazon-ML-Challenge

[![tests](https://github.com/Viraj-Anand/Amazon-ML-Challenge/actions/workflows/tests.yml/badge.svg)](https://github.com/Viraj-Anand/Amazon-ML-Challenge/actions/workflows/tests.yml)

My team's attempt at the Amazon ML Challenge: predict how long an Amazon product is (`PRODUCT_LENGTH`) from its listing data. The modelling code lives in [train.ipynb](train.ipynb). The reusable helpers live in [ml_challenge.py](ml_challenge.py), and their tests are in `test_ml_challenge.py`, `test_ml_edge_cases.py` and `test_ml_heavy.py`.

## Contents

- [The data](#the-data)
- [What the notebook does](#what-the-notebook-does)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Limitations and next steps](#limitations-and-next-steps)
- [Development](#development)

## The data

`train.csv` has one row per product with `PRODUCT_ID`, `TITLE`, `BULLET_POINTS`, `DESCRIPTION`, `PRODUCT_TYPE_ID` and the target `PRODUCT_LENGTH`. `test.csv` has the same columns without the length. **The data files are not in this repo**, so the notebook and the CLI examples below need you to supply your own copies.

## What the notebook does

1. Drops `PRODUCT_ID`, `TITLE`, `BULLET_POINTS` and `DESCRIPTION`. My notes from the time say the text columns did not relate directly to the target. This leaves **one input, `PRODUCT_TYPE_ID`**.
2. Keeps only the products whose length is between the 10th and 90th percentile, so the shortest and longest 10% are removed.
3. Splits the rows 80% / 20% for training and validation (`random_state=42`) and scales the input with scikit-learn's `RobustScaler`.
4. Trains a small dense network: layers of 128, 256, 256 and 128 units with ReLU, then one output. Adam optimiser, mean squared error (MSE) loss, mean absolute error (MAE) as a metric, 20 epochs.

The notebook also finds outliers with the interquartile range (IQR) method and plots them, but the model is trained on the percentile-trimmed data from step 2, not on that cleaned data.

## Installation

```bash
pip install -r requirements.txt
```

The package list is numpy, pandas, matplotlib, seaborn, scikit-learn and TensorFlow. The stdlib helpers in `ml_challenge.py` need none of them: the heavy libraries are imported only inside the functions that use them, so importing the module never fails because they are missing. The author ran the notebook on Python 3.9; CI runs on Python 3.12.

## Usage

### Command line

The baseline needs only the standard library.

```bash
# Write a submission: PRODUCT_ID, PRODUCT_LENGTH for every row of test.csv
python ml_challenge.py baseline train.csv test.csv submission.csv

# Score the same baseline on a labelled file (needs PRODUCT_LENGTH)
python ml_challenge.py score train.csv labelled.csv
```

With no arguments, `python ml_challenge.py` runs a tiny built-in demo.

### Python API

```python
import ml_challenge as mc

# Load a CSV as a list of dicts (strings; UTF-8 with or without a BOM)
train = mc.load_rows("train.csv")
test = mc.load_rows("test.csv")

# Keep the middle 80% of lengths (strict percentile bounds)
trimmed = mc.trim_percentiles(train, lower=0.1, upper=0.9)

# Median-by-type baseline: one prediction per test row, in order
preds = mc.median_by_type_predictions(trimmed, test)

# Types in test that never appear in train (they get the overall median)
unseen = mc.product_types_missing_from_train(train, test)

# Write a validated submission file
mc.save_submission("submission.csv", [r["PRODUCT_ID"] for r in test], preds)
```

Scoring:

```python
mc.mape([10, 20], [12, 18])            # 0.15  (mean of 0.2 and 0.1)
mc.challenge_score([10, 20], [12, 18])  # 85.0  = clamp(100 * (1 - 0.15), 0, 100)

mc.detect_outliers_iqr([1, 2, 3, 4, 100])  # [100.0]
```

Checking a submission against truth:

```python
mc.load_submission("submission.csv")               # raises ValueError on bad rows
mc.compute_mae("submission.csv", "truth.csv")      # matches rows by PRODUCT_ID
```

### Neural network helpers

These need the optional packages from `requirements.txt`. They are not run in CI (see [Development](#development)).

```python
import ml_challenge as mc

scaler, X_train_s, X_test_s = mc.scale_data(X_train, X_test)  # fit on train only
model = mc.build_model(input_dim=X_train_s.shape[1])
history = mc.train_model(model, X_train_s, y_train, X_val_s, y_val, epochs=20)
mae, mape_frac, score = mc.evaluate_model(model, X_test_s, y_test)
preds = mc.predict(model, scaler, X_test)
```

## Results

Two sets of numbers are reported here, and they come from different places.

**From the author's notebook run** (`train.ipynb`, not reproducible from this repo because the data is not included):

| Measure | Value |
|---|---|
| Training loss (MSE) after epoch 20 | 920.1 |
| Validation loss (MSE) after epoch 20 | 880.5 |
| MAE, training rows | about 25.7 |
| MAE, validation rows | about 25.6 |
| Challenge score, 20% held-out part of the trimmed training data | **96.27** |

The 96.27 is **not a leaderboard score**. It is measured on data with the shortest and longest 10% removed, so it is probably higher than the score on the full range. The notebook does not save a submission file.

**Tests:** run `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -rs`. The variable is needed on machines where an unrelated installed pytest plugin fails to import (on the author's machine, `libvcs`); without it, pytest stops at startup before running any test. Without TensorFlow (the CI setup) all tests pass except the TensorFlow test in `test_ml_heavy.py`, which is skipped, and `-rs` prints the reason. The exact counts and output from the latest measured run are in [PROGRESS.md](PROGRESS.md#measured-results). CI ([tests.yml](.github/workflows/tests.yml)) runs `ruff check .` and `pytest -q` on Python 3.12, which has not been verified locally yet. Install `requirements.txt` to run the TensorFlow tests too.

I have not produced a baseline score on the full data, so I cannot give a number for how much the network adds over the median-by-type baseline.

## Limitations and next steps

- With one input, the network mostly learns "the usual length for this product type". The median-by-type baseline does the same thing with no training.
- The notebook fits the scaler again on `test.csv` instead of reusing the one fitted on the training rows. That is a mistake; `scale_data` fits on training rows only.
- My notes say we also tried random forest, linear regression and XGBoost. That code is not in this repo.
- Next steps: use the text columns (for example TF-IDF of the title and description), keep the full range of lengths, reuse the training scaler, and compare every model against the median-by-type baseline.

## Development

```bash
ruff check .
python -m pytest -q
```

Settings are in `pyproject.toml`. CI ([.github/workflows/tests.yml](.github/workflows/tests.yml)) runs both commands on Python 3.12 with numpy, pandas, scikit-learn, pytest and ruff installed.
